const GTAO_SLICES: u32 = 2u;
const GTAO_STEPS: u32 = 2u;
const GTAO_RADIUS: f32 = 2.0;

fn gtao_sky_luma(normal: vec3<f32>) -> f32 {
    let an = abs(normal);
    let idx = select(select(select(5, 4, normal.z >= 0.0), select(1, 0, normal.x >= 0.0), an.x >= an.z),
        select(3, 2, normal.y >= 0.0), an.y >= an.x && an.y >= an.z);
    let irradiance = textureLoad(cloud_aux, SKYLIGHT_CUBE_ORIGIN + vec2<i32>(idx, 0), 0).rgb;
    return dot(irradiance, frame.luminance);
}

struct GtaoDirResult {
    bitmask: u32,
    max_cos: f32,
}

// EGSR 2023 Visibility Bitmask AO (Therrien & Levesque) with cosine-weighted
// 32-sector hemisphere encoding, finite voxel thickness, radiance/translucency-aware
// foliage occlusion, and horizon silhouette openness (ambient_sss).
fn gtao_bitmask_dir(center: vec3<f32>, toward_eye: vec3<f32>, tangent: vec3<f32>,
    normal: vec3<f32>, cos_gamma: f32, sin_gamma: f32, uv: vec2<f32>, step_uv: vec2<f32>,
    size: vec2<f32>, radius: f32, thickness: f32, jitter: f32, steps: u32,
    ref_rad: f32, check_radiance: bool) -> GtaoDirResult {
    let step_pixels = length(step_uv * size);
    if step_pixels < 0.18 {
        return GtaoDirResult(0u, 0.0);
    }
    var bitmask = 0u;
    var max_cos = -1.0;
    let f_steps = f32(steps);
    let inv_steps = 1.0 / f_steps;
    let base_off = 1.0 / step_pixels;
    let radius2 = radius * radius;
    let inv_size = 1.0 / size;
    for (var tap = 0u; tap < GTAO_STEPS; tap += 1u) {
        if tap >= steps {
            break;
        }
        // Sample densely near the receiver so narrow grass blades reliably occlude the ground.
        let t = (f32(tap) + jitter) * inv_steps;
        let sample_uv = uv + step_uv * (t * t * f_steps + base_off);
        if any(sample_uv <= vec2(0.0)) || any(sample_uv >= vec2(1.0)) {
            break;
        }
        let cell = vec2<i32>(sample_uv * size);
        let depth = textureLoad(opaque_depth, cell, 0);
        if depth > 0.0 {
            let sample_center = (vec2<f32>(cell) + 0.5) * inv_size;
            let separation = view_position_unjittered(sample_center, depth) - center;
            let squared = dot(separation, separation);
            if squared > 0.0001 && squared < radius2 {
                let dist = sqrt(squared);
                let falloff = smoothstep(0.68 * radius, radius, dist);
                let s_v = dot(separation, toward_eye);
                let height = dot(normal, separation);
                // Track highest tangent-plane horizon cosine (view-angle invariant):
                // 0.0 on any flat plane (even oblique walls), negative only on true convex
                // silhouette rims / open-sky foliage fringes.
                max_cos = max(max_cos, mix(height / dist, -1.0, falloff));
                // Reject samples below the surface normal bias for hemisphere occlusion.
                if height > 0.012 && height * height > 0.000225 * squared {
                    // Exact algebraic equivalence to sin(clamp(atan2(s_t, s_v) - gamma, -pi/2, pi/2))
                    // without any atan2() or sin() calls. Since toward_eye is orthogonal to tangent,
                    // back_sep = separation - toward_eye * thickness only shifts s_v by -thickness.
                    let s_t = dot(separation, tangent);
                    let sn_f = s_v * cos_gamma + s_t * sin_gamma;
                    let sp_f = s_t * cos_gamma - s_v * sin_gamma;
                    let sin_f = select(select(-1.0, 1.0, sp_f >= 0.0),
                        sp_f * inverseSqrt(max(sn_f * sn_f + sp_f * sp_f, 1e-12)), sn_f > 0.0);
                    let bv = s_v - thickness;
                    let sn_b = bv * cos_gamma + s_t * sin_gamma;
                    let sp_b = s_t * cos_gamma - bv * sin_gamma;
                    let sin_b = select(select(-1.0, 1.0, sp_b >= 0.0),
                        sp_b * inverseSqrt(max(sn_b * sn_b + sp_b * sp_b, 1e-12)), sn_b > 0.0);
                    let u_f = 0.5 + 0.5 * sin_f;
                    let u_b = 0.5 + 0.5 * sin_b;
                    let lo = min(u_f, u_b);
                    let hi = max(u_f, u_b);
                    // Radiance- & translucency-aware occlusion referenced to local sky radiance
                    // (albedo-independent): backlit glowing foliage and bright light-emitting
                    // surfaces replace occluded sky rather than stamping black concrete AO collars,
                    // while dark unlit leaves, stone walls, and caves retain full occlusion.
                    var occ_opacity = 1.0;
                    if check_radiance {
                        let occ_surf = surface_at(cell);
                        let occ_col = max(textureLoad(scene_color, cell, 0).rgb, vec3(0.0));
                        let occ_luma = dot(occ_col, frame.luminance);
                        let occ_rel = occ_luma / ref_rad;
                        occ_opacity = mix(1.0, 0.22, smoothstep(1.15, 4.0, occ_rel));
                        if occ_surf.present && surface_is_foliage(u32(occ_surf.data)) {
                            occ_opacity = mix(0.55, 0.0, smoothstep(0.14, 0.65, occ_rel));
                        }
                    }
                    let span = (hi - lo) * (1.0 - falloff) * occ_opacity;
                    if span > 0.004 {
                        let mid = 0.5 * (lo + hi);
                        let a = clamp(mid - 0.5 * span, 0.0, 1.0);
                        let b = clamp(mid + 0.5 * span, 0.0, 1.0);
                        let start_bit = u32(clamp(floor(a * 32.0), 0.0, 31.0));
                        let bit_count = u32(clamp(ceil((b - a) * 32.0), 0.0, 32.0 - f32(start_bit)));
                        if bit_count > 0u {
                            let mask = select(((1u << bit_count) - 1u) << start_bit, 0xffffffffu, bit_count >= 32u);
                            bitmask |= mask;
                        }
                    }
                }
            }
        }
    }
    return GtaoDirResult(bitmask, max_cos);
}

// Bend Studio / UE5-style near-field Screen-Space Contact Shadows (SSCS) with
// finite surface-thickness slabs: catches fine grass blades, fences, rails, stairs,
// and block steps inside 0..28 blocks where the 1024 shadow map cannot resolve them.
fn near_contact_shadow(position: vec3<f32>, normal: vec3<f32>, distance: f32,
    world_to_clip: mat4x4<f32>, size: vec2<f32>, jitter: f32) -> f32 {
    let light = frame.light_direction;
    if dot(normal, light) <= 0.02 || light.y <= 0.025 || distance >= 22.0 {
        return 0.0;
    }
    let dist_fade = 1.0 - smoothstep(14.0, 22.0, distance);
    let max_world_len = mix(0.65, 1.35, clamp(distance / 22.0, 0.0, 1.0));
    let origin_world = position + normal * clamp(0.028 + distance * 0.0022, 0.028, 0.095);
    let clip0 = world_to_clip * vec4(origin_world, 1.0);
    if clip0.w <= 0.01 {
        return 0.0;
    }
    var clip1 = world_to_clip * vec4(origin_world + light * max_world_len, 1.0);
    if clip1.w < 0.05 {
        let clip_t = (clip0.w - 0.05) / max(clip0.w - clip1.w, 1e-5);
        clip1 = mix(clip0, clip1, clamp(clip_t, 0.0, 1.0));
    }
    let ndc0 = clip0.xyz / clip0.w;
    let ndc1 = clip1.xyz / clip1.w;
    let origin_screen = vec3(0.5 + (ndc0.xy + frame.jitter) * vec2(0.5, -0.5), ndc0.z);
    let end_screen = vec3(0.5 + (ndc1.xy + frame.jitter) * vec2(0.5, -0.5), ndc1.z);
    var delta = end_screen - origin_screen;
    let screen_len = length(delta.xy);
    if screen_len <= 1e-5 {
        return 0.0;
    }
    // Cap screen-space travel so grazing rays stay cache-coherent and local.
    if screen_len > 0.065 {
        delta *= 0.065 / screen_len;
    }
    let min_bias = clamp(0.032 + distance * 0.0032, 0.032, 0.14);
    let slab_thickness = clamp(0.18 + distance * 0.016, 0.18, 0.58);
    var blocked = 0.0;
    const STEPS: u32 = 4u;
    for (var i = 0u; i < STEPS; i += 1u) {
        let t = (f32(i) + 0.35 + 0.65 * jitter) / f32(STEPS);
        let probe = origin_screen + delta * t;
        if any(probe.xy <= vec2(0.0)) || any(probe.xy >= vec2(1.0)) || probe.z <= 0.0 || probe.z >= 1.0 {
            break;
        }
        let cell = clamp(vec2<i32>(probe.xy * size), vec2(0), vec2<i32>(size) - 1);
        let sample_depth = textureLoad(opaque_depth, cell, 0);
        if sample_depth > probe.z {
            let dz = linear_z(probe.z) - linear_z(sample_depth);
            if dz > min_bias && dz < slab_thickness {
                let edge = min(probe.xy, 1.0 - probe.xy);
                let edge_fade = smoothstep(0.0, 0.03, min(edge.x, edge.y));
                let slab_fade = smoothstep(min_bias, min_bias * 2.0, dz)
                    * (1.0 - smoothstep(0.55 * slab_thickness, slab_thickness, dz));
                let ray_fade = 1.0 - smoothstep(0.65, 1.0, t);
                blocked = max(blocked, edge_fade * slab_fade * ray_fade);
                if blocked >= 0.95 {
                    break;
                }
            }
        }
    }
    return blocked * dist_fade * 0.72;
}

// Unified cascade handoff weight for Tier 2 (Hi-Z SSRT) and Tier 3 (Decima Heightfield).
// Keeps 0..96m 100% driven by the artifact-free 2048x2048 3D shadow map, then ramps in
// smoothly across the 114..140m shadow-map fade zone so distant shadows take over seamlessly.
fn distant_shadow_weight(position: vec3<f32>, distance: f32) -> f32 {
    if !pack_shadow_active() {
        return 1.0;
    }
    if distance < SHADOW_ASSIST_START {
        return 0.0;
    }
    let assist = smoothstep(SHADOW_ASSIST_START, SHADOW_FADE_START, distance) * 0.25;
    let p = pack_shadow_position(position);
    var edge_fade = 1.0;
    if p.z > 0.0 && p.z < 1.0 {
        edge_fade = pack_shadow_edge_fade(position, p);
    }
    return max(assist, smoothstep(0.02, 0.35, edge_fade));
}

// Tier 2: Hi-Z accelerated screen-space raytraced distant shadows (96..512m).
// Uses local thickness bounds (6..22m) and strict foreground rejection (sample_z > ray_z * 0.82)
// so foreground trees/cliffs across a ravine NEVER cast fake screen-space occlusion halos.
fn half_distant_shadow(position: vec3<f32>, normal: vec3<f32>, distance: f32,
    uv: vec2<f32>, center_depth: f32, world_to_clip: mat4x4<f32>, size: vec2<f32>,
    jitter: f32, fade: f32, is_foliage: bool) -> f32 {
    let light = frame.light_direction;
    if fade <= 0.001 || (!is_foliage && dot(normal, light) <= 0.0) || light.y <= 0.0005 {
        return 0.0;
    }

    // Small temporal cone jitter creates soft distant shadow penumbras under TAA.
    let j2 = fract(jitter * 7.2389 + 0.37);
    let angle = jitter * TAU;
    let cone_r = 0.012 * sqrt(j2);
    let light_t = normalize(cross(select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(light.y) > 0.95), light));
    let light_b = cross(light, light_t);
    let ray_dir = normalize(light + (light_t * cos(angle) + light_b * sin(angle)) * cone_r);

    // Strictly outward normal-biased world origin so vertical cliff walls never self-intersect
    // (bias upward on back-facing foliage so backlit leaf cubes don't push into their own crown).
    let bias_dir = select(normal, vec3(0.0, 1.0, 0.0), is_foliage && dot(normal, light) <= 0.0);
    let origin_world = position + bias_dir * clamp(distance * 0.0018, 0.14, 0.55);
    let clip0 = world_to_clip * vec4(origin_world, 1.0);
    if clip0.w <= 0.01 {
        return 0.0;
    }
    var clip1 = world_to_clip * vec4(origin_world + ray_dir * max(1.0, distance * 0.025), 1.0);
    if clip1.w < 0.05 {
        let clip_t = (clip0.w - 0.05) / max(clip0.w - clip1.w, 1e-5);
        clip1 = mix(clip0, clip1, clamp(clip_t, 0.0, 1.0));
    }
    let ndc0 = clip0.xyz / clip0.w;
    let ndc1 = clip1.xyz / clip1.w;
    let ray_origin_screen = vec3(0.5 + ndc0.xy * vec2(0.5, -0.5), ndc0.z);
    let p1_screen = vec3(0.5 + ndc1.xy * vec2(0.5, -0.5), ndc1.z);
    let delta_screen = p1_screen - ray_origin_screen;
    let delta_len = length(delta_screen);
    if delta_len <= 1e-6 {
        return 0.0;
    }
    let ray_dir_screen = delta_screen / delta_len;

    let inv_dir = 1.0 / max(abs(ray_dir_screen), vec3(1e-6));
    let bound = select(vec3(0.0), vec3(1.0), ray_dir_screen >= vec3(0.0));
    let t_box = abs(bound - ray_origin_screen) * inv_dir;
    var ray_length = min(t_box.x, min(t_box.y, t_box.z));
    ray_length = min(ray_length, max(0.32, exp(-max(distance * 0.012 - 1.0, 0.0))));

    const STEP_COUNT: u32 = 16u;
    const STEP_RATIO: f32 = 1.28;
    let initial_scale = (STEP_RATIO - 1.0) / (pow(STEP_RATIO, f32(STEP_COUNT)) - 1.0);
    var step_len = ray_length * initial_scale;
    let pixel_step = length(1.0 / size) * 0.85;
    var ray_pos = ray_origin_screen + ray_dir_screen * pixel_step;

    let min_bias = clamp(distance * 0.0016, 0.16, 0.55);
    // Keep screen-space thickness local (6..24m for trees and cliff steps on the same hill);
    // broad cross-valley mountain shadows are handled in 3D world space by cached_heightfield_shadow.
    let z_tolerance = clamp(distance * 0.09, 6.0, 24.0);
    let hiz_size = vec2<f32>(textureDimensions(depth_hiz_4));
    var blocked = 0.0;

    for (var i = 0u; i < STEP_COUNT; i += 1u) {
        let ray_step = ray_dir_screen * step_len;
        let dithered = ray_pos + ray_step * jitter;
        ray_pos += ray_step;
        step_len *= STEP_RATIO;
        if any(dithered.xy <= vec2(0.0)) || any(dithered.xy >= vec2(1.0)) || dithered.z <= 0.0 || dithered.z >= 1.0 {
            break;
        }
        var sample_z = 0.0;
        if i < 4u {
            let cell = clamp(vec2<i32>(dithered.xy * size), vec2(0), vec2<i32>(size) - 1);
            let sd = textureLoad(opaque_depth, cell, 0);
            if sd > 0.0 {
                sample_z = linear_z(sd);
            }
        } else {
            let cell = clamp(vec2<i32>(dithered.xy * hiz_size), vec2(0), vec2<i32>(hiz_size) - 1);
            let hiz = textureLoad(depth_hiz_4, cell, 0);
            sample_z = select(hiz.g, hiz.r, i < 10u);
        }
        if sample_z > 0.0 {
            let ray_z = linear_z(dithered.z);
            let dz = ray_z - sample_z;
            // Strict foreground rejection (sample_z > ray_z * 0.82) prevents nearby trees
            // or foreground ravine edges from casting fake occlusion halos onto background hills.
            if dz > min_bias && dz < z_tolerance && sample_z > ray_z * 0.82 {
                let edge = min(dithered.xy, 1.0 - dithered.xy);
                let edge_fade = smoothstep(0.0, 0.03, min(edge.x, edge.y));
                let bias_fade = smoothstep(min_bias, min_bias * 1.40, dz);
                let thickness_fade = 1.0 - smoothstep(0.72 * z_tolerance, z_tolerance, dz);
                blocked = max(blocked, edge_fade * bias_fade * thickness_fade);
                if blocked >= 0.98 {
                    break;
                }
            }
        }
    }
    return smoothstep(0.0, 0.62, blocked) * fade;
}

// Tier 3: Decima-inspired cached world-space terrain heightfield shadow march (0..512m):
// marches along frame.light_direction in world space against the scrolled 512x512
// world_volumes heightfield cache, casting true 360-degree mountain shadows across valleys
// (including near/mid terrain inside the 112m shadow map shadowed by >90m mountains!).
fn cached_heightfield_shadow(position: vec3<f32>, normal: vec3<f32>, d_start: f32,
    steps: u32, jitter: f32, fade: f32, is_foliage: bool) -> f32 {
    if !cached_distant_shadows || fade <= 0.001 {
        return 0.0;
    }
    let light = frame.light_direction;
    if (!is_foliage && dot(normal, light) <= 0.0) || light.y <= 0.0005 {
        return 0.0;
    }
    let anchor = hf_anchor(frame.camera_position.xz);
    let bias_dir = select(normal, vec3(0.0, 1.0, 0.0), is_foliage && dot(normal, light) <= 0.0);
    let world_origin = frame.camera_position + position + bias_dir * 0.55;
    let occ = hf_trace_occlusion(world_volumes, linear_sampler, anchor,
        world_origin, d_start, 420.0, steps, jitter, 0.65, 0.85);
    return occ * fade;
}

// 4-tap local valley/crevice ambient occlusion over linear-Z depth_hiz_4 (48..320m):
// strictly rejects depth discontinuities (abs(sz - distance) < 10m) so foreground trees
// and ravine edges NEVER cast floating dark occlusion halos onto background cliffs.
fn macro_valley_ao(center: vec3<f32>, normal: vec3<f32>, distance: f32, uv: vec2<f32>) -> f32 {
    let hiz_size = vec2<f32>(textureDimensions(depth_hiz_4));
    let step_uv = clamp(vec2(5.5) / max(distance, 36.0), vec2(0.007), vec2(0.028));
    let max_dz = clamp(distance * 0.075, 3.5, 11.0);
    let inv_ray_z = 1.0 / max(linear_z(0.001), 1e-4);
    var occ = 0.0;
    for (var i = 0u; i < 4u; i += 1u) {
        let off = select(
            vec2(0.0, select(-step_uv.y, step_uv.y, i == 2u)),
            vec2(select(-step_uv.x, step_uv.x, i == 0u), 0.0),
            i < 2u,
        );
        let su = uv + off;
        if any(su <= vec2(0.01)) || any(su >= vec2(0.99)) {
            continue;
        }
        let sc = clamp(vec2<i32>(su * hiz_size), vec2(0), vec2<i32>(hiz_size) - 1);
        let sz = textureLoad(depth_hiz_4, sc, 0).b;
        if sz <= 0.0 || abs(sz - distance) > max_dz {
            continue;
        }
        // Reconstruct world-space neighbor position from linear view-space Z.
        let nbr = view_position_unjittered(su, 0.001) * (sz * inv_ray_z);
        let diff = nbr - center;
        let len_sq = dot(diff, diff);
        if len_sq > 1.0 && len_sq < 196.0 {
            let cos_h = dot(diff * inverseSqrt(len_sq), normal);
            if cos_h > 0.12 {
                let falloff = 1.0 - smoothstep(81.0, 196.0, len_sq);
                occ += smoothstep(0.12, 0.68, cos_h) * falloff;
            }
        }
    }
    let fade = smoothstep(44.0, 68.0, distance) * (1.0 - smoothstep(260.0, 360.0, distance));
    return 1.0 - clamp(occ * 0.12, 0.0, 0.24) * fade;
}

fn post(input: PostInput) -> vec4<f32> {
    let empty = vec4(1.0, 1.0, 0.0, 0.0);
    if frame.dimension != 0 || input.depth <= 0.0 || (contact_ao <= 0.0 && !shadows) {
        return empty;
    }
    let size = vec2<f32>(textureDimensions(opaque_depth));
    let cell = clamp(vec2<i32>(input.uv * size), vec2(0), vec2<i32>(size) - 1);
    let surface = surface_at(cell);
    let depth = textureLoad(opaque_depth, cell, 0);
    if !surface.present || surface_is_lava(u32(surface.data)) || depth <= 0.0 {
        return empty;
    }

    let uv = (vec2<f32>(cell) + 0.5) / size;
    let center = view_position_unjittered(uv, depth);
    let distance = length(center);
    if distance < 0.05 {
        return empty;
    }

    let world_to_clip = frame.projection * frame.view;
    let spatial_jitter = fract(dot(floor(input.pixel), vec2(0.06711056, 0.00583715)) * 52.9829189);
    let jitter = fract(spatial_jitter + f32(frame.frame_index & 15u) * 0.61803399);

    var bounced = 1.0;
    var directional = 1.0;
    var ambient_sss = 0.0;
    if contact_ao > 0.0 && distance < 56.0 {
        let check_radiance = distance < 22.0;
        let sky_lvl = surface_sky(u32(surface.data));
        var unoccluded_sky = 0.0;
        var ref_rad = 0.06;
        if directional_skylight {
            unoccluded_sky = gtao_sky_luma(surface.normal);
            ref_rad = max(unoccluded_sky * (2.26 / 2.25) * max(sky_lvl * sky_lvl, 0.18), 0.014);
        } else if check_radiance {
            let center_luma = dot(max(textureLoad(scene_color, cell, 0).rgb, vec3(0.0)), frame.luminance);
            ref_rad = max(center_luma * 1.4, 0.06);
        }
        let toward_eye = -center / distance;
        let camera_right = normalize(frame.view_inverse[0].xyz);
        let camera_up = normalize(frame.view_inverse[1].xyz);
        let right = normalize(cross(camera_up, toward_eye));
        let up = cross(toward_eye, right);
        let close_detail = distance < 14.0;
        let slices = GTAO_SLICES;
        let steps = select(GTAO_STEPS, 3u, close_detail);
        let radius = clamp(distance * 0.22, 0.55, GTAO_RADIUS);
        let center_clip = world_to_clip * vec4(center, 1.0);
        var sum = 0.0;
        var open_sum = 0.0;
        var sss_sum = 0.0;
        var bent = vec3(0.0);
        for (var slice = 0u; slice < GTAO_SLICES; slice += 1u) {
            if slice >= slices {
                break;
            }
            let angle = (f32(slice) + jitter) * PI / f32(slices);
            let tangent = right * cos(angle) + up * sin(angle);
            let axis = cross(toward_eye, tangent);
            let projected_normal = surface.normal - axis * dot(surface.normal, axis);
            let normal_length = length(projected_normal);
            if normal_length <= 0.001 {
                continue;
            }
            let inv_norm = 1.0 / normal_length;
            let raw_cos = dot(projected_normal, toward_eye) * inv_norm;
            let raw_sin = dot(projected_normal, tangent) * inv_norm;
            let cos_gamma = max(raw_cos, 0.0);
            let sin_gamma = select(select(-1.0, 1.0, raw_sin >= 0.0), raw_sin, raw_cos >= 0.0);
            let offset = world_to_clip * vec4(tangent * (radius / f32(steps)), 0.0);
            let probe = center_clip + offset;
            let step_uv = (probe.xy / max(probe.w, 0.02) - center_clip.xy / center_clip.w) * vec2(0.5, -0.5);
            let start = 0.25 + 0.65 * fract(jitter + f32(slice) * 0.618034);
            let thickness = mix(0.38, 0.68, clamp(distance / 24.0, 0.0, 1.0));
            let res_neg = gtao_bitmask_dir(center, toward_eye, tangent, surface.normal, cos_gamma, sin_gamma, uv, -step_uv, size, radius, thickness, start, steps, ref_rad, check_radiance);
            let res_pos = gtao_bitmask_dir(center, toward_eye, tangent, surface.normal, cos_gamma, sin_gamma, uv, step_uv, size, radius, thickness, start, steps, ref_rad, check_radiance);
            let bitmask = res_neg.bitmask | res_pos.bitmask;
            // Free silhouette-edge openness (ambient_sss): positive when the
            // horizon drops behind the viewer tangent plane (outer leaf rims, grass tips).
            sss_sum += (max(-res_neg.max_cos, 0.0) + max(-res_pos.max_cos, 0.0)) * 0.5;
            let left_open = 16.0 - f32(countOneBits(bitmask & 0x0000ffffu));
            let right_open = 16.0 - f32(countOneBits(bitmask >> 16u));
            let slice_vis = (left_open + right_open) * (1.0 / 32.0);
            let weighted = slice_vis * normal_length;
            sum += weighted;
            open_sum += normal_length;
            let delta = ((right_open - left_open) * (1.0 / 32.0)) * (0.5 * PI);
            // |delta| <= pi/4: 2-term Taylor polynomial is accurate to <0.0003 rad with zero SFU trig.
            let d2 = delta * delta;
            let cd = 1.0 - 0.5 * d2 + (1.0 / 24.0) * d2 * d2;
            let sd = delta * (1.0 - (1.0 / 6.0) * d2);
            let cos_med = cos_gamma * cd - sin_gamma * sd;
            let sin_med = sin_gamma * cd + cos_gamma * sd;
            bent += weighted * (toward_eye * cos_med + tangent * sin_med);
        }
        let visibility = clamp(sum / max(open_sum, 1e-4), 0.0, 1.0);
        let dist_fade = 1.0 - smoothstep(40.0, 56.0, distance);
        let vis_pow = select(pow(visibility, 1.35), 1.0, visibility >= 0.999);
        bounced = mix(1.0, vis_pow, dist_fade);
        ambient_sss = clamp(sss_sum / f32(slices), 0.0, 1.0) * dist_fade;
        if directional_skylight && bounced < 0.96 {
            let direction = normalize(bent + 0.25 * surface.normal + 0.001 * camera_right);
            let bent_normal = normalize(mix(surface.normal, direction, 1.0 - bounced));
            let occluded = gtao_sky_luma(bent_normal);
            directional = clamp((occluded + 0.02) / (unoccluded_sky + 0.02), 0.65, 1.0);
        }
    }
    if contact_ao > 0.0 && distance >= 38.0 && distance < 320.0 {
        bounced *= macro_valley_ao(center, surface.normal, distance, uv);
    }

    var blocked = 0.0;
    let packed = u32(surface.data);
    if surface_is_foliage(packed) && ambient_sss > 0.01 && trunk_leaf_density > 0.001 && frame.dimension == 0 && distance < 56.0 {
        let vol = trunk_vol_sample_tex(world_volumes, frame.camera_position + center, trunk_vol_anchor(frame.camera_position));
        let branch_core = trunk_branch_core(vol.x) * vol.y;
        ambient_sss *= mix(1.0, 0.25, clamp(branch_core, 0.0, 1.0));
    }
    let direct_fraction = surface_direct(packed);
    let is_foliage = surface_is_foliage(packed);
    if shadows && direct_fraction > 0.0 {
        let sm_active = pack_shadow_active();
        if sm_active && distance < 24.0 {
            blocked = near_contact_shadow(center, surface.normal, distance, world_to_clip, size, jitter);
            // Catch distant (>88m) mountains casting shadows all the way onto near (<24m) valley terrain.
            // Deterministic 0.5 jitter keeps <24m mountain shadows flicker-free without temporal blur.
            if blocked < 0.95 && cached_distant_shadows {
                let d_exit = hf_shadow_map_exit(center, frame.light_direction, 88.0, 12.0);
                let macro_hf = cached_heightfield_shadow(center, surface.normal, d_exit, 12u, 0.5, 1.0, is_foliage);
                blocked = max(blocked, macro_hf);
            }
        } else {
            let fade = distant_shadow_weight(center, distance);
            if fade > 0.001 {
                // Outside or fading out of the 112m shadow map: full heightfield + Hi-Z SSRT.
                let d_start = select(2.2, mix(hf_shadow_map_exit(center, frame.light_direction, 88.0, 2.2), 2.2, fade), sm_active);
                let hf_b = cached_heightfield_shadow(center, surface.normal, d_start, 16u, jitter, max(fade, select(0.0, 1.0, sm_active)), is_foliage);
                if hf_b >= max(fade, 0.95) * 0.95 {
                    blocked = hf_b;
                } else {
                    let ssrt_b = half_distant_shadow(center, surface.normal, distance, uv, depth, world_to_clip, size, jitter, fade, is_foliage);
                    blocked = max(ssrt_b, hf_b);
                }
            } else if sm_active && cached_distant_shadows {
                // Mid-range (24..74m) valley terrain inside the 112m shadow map: march strictly
                // past the shadow-map sphere (R=88m) so distant mountains cast full shadows across
                // the valley without ever interfering with near-field shadow-map detail.
                let d_exit = hf_shadow_map_exit(center, frame.light_direction, 88.0, 12.0);
                blocked = cached_heightfield_shadow(center, surface.normal, d_exit, 12u, jitter, 1.0, is_foliage);
            }
        }
    }

    return vec4(bounced, directional, blocked, ambient_sss);
}
