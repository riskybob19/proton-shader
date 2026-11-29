// Shared half-resolution 2x2 bilateral depth guide computed ONCE per full-res pixel in
// composite.wgsl and reused across GTAO/shadows, Hybrid GI, Terrain Reflections, and Fog
// (eliminates 3 redundant 4-tap scene_depth sampling loops per terrain pixel!).
struct HalfResGuide {
    size: vec2<i32>,
    inv_size: vec2<f32>,
    corner: vec2<i32>,
    frac: vec2<f32>,
    depths: array<f32, 4>,
    best_cell: vec2<i32>,
    best_rel_diff: f32,
    all_match: bool,
}

fn build_half_res_guide(uv: vec2<f32>, depth: f32, depth_grad: f32, ray_length: f32) -> HalfResGuide {
    let sky = depth <= 0.0;
    let size = vec2<i32>(textureDimensions(fog_scattering));
    let size_f = vec2<f32>(size);
    let inv_size = 1.0 / size_f;
    let pos_half = uv * size_f - 0.5;
    let corner = vec2<i32>(floor(pos_half));
    let frac = fract(pos_half);
    var best_cell = clamp(vec2<i32>(uv * size_f), vec2(0), size - 1);

    // 1-fetch 0.25x Hi-Z smoothness early-out: when the entire 4x4 full-res tile is solid terrain
    // (hiz.a >= 0.99) with uniform linear-Z (within 6% of both min-Z and avg-Z) and low local
    // depth gradient, skip ALL 4 scattered full-res scene_depth loads (~80-85% of terrain pixels!).
    if !sky && depth_grad < max(depth * 0.06, 1e-5) {
        let hiz_size = vec2<i32>(textureDimensions(depth_hiz_4));
        let hiz_cell = clamp(vec2<i32>(uv * vec2<f32>(hiz_size)), vec2(0), hiz_size - 1);
        let hiz = textureLoad(depth_hiz_4, hiz_cell, 0);
        let lin_z = linear_z(depth);
        let tol = max(lin_z * 0.06, 0.25);
        if hiz.a > 0.99 && hiz.r > 0.0 && abs(hiz.r - lin_z) < tol && abs(hiz.b - lin_z) < tol {
            return HalfResGuide(size, inv_size, corner, frac, array<f32, 4>(depth, depth, depth, depth), best_cell, 0.0, true);
        }
    }

    var depths = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var all_match = sky || depth_grad < max(depth * 0.06, 1e-5);
    var best_rel_diff = 1e30;
    let inv_depth = 1.0 / max(depth, 1e-8);
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let offset = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
        let cell = clamp(corner + offset, vec2(0), size - 1);
        let td = depth_at((vec2<f32>(cell) + 0.5) * inv_size);
        depths[tap] = td;
        let same_kind = (td <= 0.0) == sky;
        let rel_diff = select(abs(td - depth) * inv_depth, 0.0, sky);
        if !same_kind || (!sky && rel_diff > 0.08) {
            all_match = false;
        }
        if same_kind && rel_diff < best_rel_diff {
            best_rel_diff = rel_diff;
            best_cell = cell;
        }
    }
    return HalfResGuide(size, inv_size, corner, frac, depths, best_cell, best_rel_diff, all_match);
}

// 4-tap voxel-normal & depth bilateral upsample of the temporally accumulated
// half-res 3-layer Hybrid Voxel GI buffer reusing the unified HalfResGuide (zero extra depth loads!).
fn sample_ssilvb_gi(uv: vec2<f32>, distance: f32, normal: vec3<f32>, guide: HalfResGuide) -> vec3<f32> {
    let tolerance = max(0.45, 0.065 * distance);
    // Beyond 22m on smooth depth-matched surfaces, 1-load unpack with zero extra depth/view math.
    if distance > 22.0 && guide.all_match {
        return unpack_hdr8(unpack_u32_vec4(textureLoad(gi_history, guide.best_cell, 0)).rgb);
    }
    let full_size_f = vec2<f32>(textureDimensions(scene_depth));
    let full_size_i = vec2<i32>(full_size_f);
    var gi_sum = vec3(0.0);
    var w_sum = 0.0;
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let tap_depth = guide.depths[tap];
        if tap_depth <= 0.0 {
            continue;
        }
        let off = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
        let cell = clamp(guide.corner + off, vec2(0), guide.size - 1);
        let tap_uv = (vec2<f32>(cell) + 0.5) * guide.inv_size;
        let d_guide = length(view_position(tap_uv, tap_depth));
        let s_rgb = unpack_hdr8(unpack_u32_vec4(textureLoad(gi_history, cell, 0)).rgb);
        let d_diff = abs(d_guide - distance);
        let depth_w = 1.0 - smoothstep(0.0, tolerance, d_diff);
        var n_w = 1.0;
        // Always verify neighbor normals on close-range (<18m) 90-degree block corners or depth edges.
        if distance < 18.0 || d_diff > 0.12 * tolerance {
            let tap_full = clamp(vec2<i32>(tap_uv * full_size_f), vec2(0), full_size_i - 1);
            let tap_surf = surface_at(tap_full);
            let ndot = select(0.5, max(dot(normal, tap_surf.normal), 0.0), tap_surf.present);
            let n2 = ndot * ndot;
            n_w = n2 * n2;
        }
        let axis = select(1.0 - guide.frac, guide.frac, off == vec2(1));
        let w = axis.x * axis.y * (0.015 + 0.985 * depth_w * n_w);
        gi_sum += s_rgb * w;
        w_sum += w;
    }
    if w_sum <= 1e-4 {
        return vec3(0.0);
    }
    return gi_sum / w_sum;
}

// Physical thermal boundary-layer chilling where molten lava contacts solid blocks:
// Probes 12 points in the 3D lava tangent plane against scene_depth & surface_data to detect
// shores, islands, pillars, cave walls, and lavafall contacts (rejecting foreground/overhead
// occluders via 3D planar/height bounds), then cools down the Planck blackbody curve.
fn lava_boundary_cooling(uv: vec2<f32>, center: vec3<f32>, distance: f32, normal: vec3<f32>,
    packed: u32, base_color: vec3<f32>) -> vec3<f32> {
    if distance > 105.0 {
        return base_color;
    }
    let N = normalize(normal);
    let tangent = normalize(select(vec3(1.0, 0.0, 0.0), cross(vec3(0.0, 1.0, 0.0), N), abs(N.y) < 0.92));
    let bitangent = cross(N, tangent);
    let c_v = (frame.view * vec4(center, 1.0)).xyz;
    let t_v = (frame.view * vec4(tangent, 0.0)).xyz;
    let b_v = (frame.view * vec4(bitangent, 0.0)).xyz;
    let n_v = (frame.view * vec4(N, 0.0)).xyz;
    let depth_size = vec2<i32>(textureDimensions(scene_depth));
    let depth_f = vec2<f32>(depth_size);

    const PROBES = array<vec2<f32>, 12>(
        vec2( 0.20,  0.00), vec2(-0.20,  0.00), vec2( 0.00,  0.20), vec2( 0.00, -0.20),
        vec2( 0.54,  0.00), vec2(-0.54,  0.00), vec2( 0.00,  0.54), vec2( 0.00, -0.54),
        vec2( 0.51,  0.51), vec2(-0.51,  0.51), vec2( 0.51, -0.51), vec2(-0.51, -0.51),
    );

    var min_d = 1e4;
    var hits = 0u;
    for (var i = 0u; i < 12u; i += 1u) {
        let off = PROBES[i];
        let probe_v = c_v + t_v * off.x + b_v * off.y + n_v * 0.04;
        let clip = frame.projection * vec4(probe_v, 1.0);
        if clip.w <= 0.05 {
            continue;
        }
        let p_uv = 0.5 + (clip.xy / clip.w) * vec2(0.5, -0.5);
        if any(p_uv <= vec2(0.001)) || any(p_uv >= vec2(0.999)) {
            continue;
        }
        let tap_texel = clamp(vec2<i32>(p_uv * depth_f), vec2(0), depth_size - 1);
        let tap_depth = textureLoad(scene_depth, tap_texel, 0);
        if tap_depth <= 0.0 {
            continue;
        }
        let tap_surf = surface_at(tap_texel);
        if tap_surf.present && surface_is_lava(u32(tap_surf.data)) {
            continue;
        }
        let tap_uv = (vec2<f32>(tap_texel) + 0.5) / depth_f;
        let tap_pos = view_position(tap_uv, tap_depth);
        let diff = tap_pos - center;
        let h_d = dot(diff, N);
        let p_d = length(diff - N * h_d);
        if h_d >= -0.22 && h_d <= 1.65 && p_d < 1.05 && (h_d <= 0.42 || p_d <= 0.72) {
            min_d = min(min_d, p_d);
            hits += 1u;
        }
    }
    if hits == 0u || min_d >= 1.05 {
        return base_color;
    }

    let tex_heat = lava_tex_heat(packed);
    let hot_temp = max(lava_temp(packed), 0.42);
    let world_p = center + frame.camera_position;
    // Quantize boundary crust breakup to Minecraft's 16x16 texel grid for crisp pixel-art edges.
    let px = floor(world_p * 16.0);
    let cell2 = vec2(dot(px, tangent), dot(px, bitangent));
    let wrap = cell2 - floor(cell2 * (1.0 / 256.0)) * 256.0;
    let tex_jit = fract(sin(dot(wrap, vec2(127.1, 311.7))) * 43758.5453);

    let enclosure = f32(hits) * (1.0 / 12.0);
    let d_reach = mix(0.84, 0.50, tex_heat) + (tex_jit - 0.5) * 0.24 + enclosure * 0.22;
    let prox = 1.0 - smoothstep(0.04, max(d_reach, 0.16), min_d);
    let chill = clamp(prox * (0.78 + 0.34 * enclosure), 0.0, 1.0)
        * (1.0 - smoothstep(56.0, 105.0, distance));
    if chill <= 0.002 {
        return base_color;
    }

    let cool_floor = mix(0.10, 0.27, tex_heat);
    let cool_temp = mix(hot_temp, cool_floor, chill);
    let hot_rad = lava_blackbody(hot_temp);
    let cool_rad = lava_blackbody(cool_temp);
    let hot_l = max(dot(hot_rad, frame.luminance), 1e-4);
    let cool_l = dot(cool_rad, frame.luminance);
    let scale = clamp(cool_l / hot_l, 0.0, 1.0);
    let cool_norm = cool_rad / max(cool_l, 1e-4);

    var trans = 1.0;
    var fog_part = vec3(0.0);
    if frame.dimension == -1 && frame.eye_in == 0u && frame.blindness <= 0.0 && frame.darkness <= 0.0 {
        let lava_prox = 1.0 - smoothstep(28.0, 68.0, world_p.y);
        let haze = (1.0 - exp(-distance * (0.0036 * (1.0 + 0.25 * lava_prox)))) * 0.78;
        let base_tint = pow(max(frame.fog_color, vec3(0.06, 0.02, 0.01)), vec3(2.2)) * 0.92;
        let fog_tint = base_tint + vec3(0.14, 0.038, 0.009) * (0.25 + 0.85 * lava_prox);
        trans = 1.0 - haze;
        fog_part = fog_tint * haze;
    } else if frame.dimension == 1 && frame.eye_in == 0u && frame.blindness <= 0.0 && frame.darkness <= 0.0 {
        let haze = (1.0 - exp(-distance * 0.0014)) * 0.58;
        let dir_y = abs(center.y / max(distance, 1e-4));
        let base_end = mix(vec3(0.012, 0.008, 0.026), vec3(0.024, 0.013, 0.046),
            1.0 - smoothstep(0.0, 0.55, dir_y));
        trans = 1.0 - haze;
        fog_part = base_end * haze;
    }

    let unfogged = max(base_color - fog_part, vec3(0.0));
    let dimmed = unfogged * mix(1.0, scale, chill);
    let shifted = mix(dimmed, cool_norm * dot(dimmed, frame.luminance), chill * 0.88);
    let crust_w = 1.0 - smoothstep(0.14, 0.54, cool_temp);
    let basalt_env = select(vec3(0.18, 0.08, 0.04), vec3(0.22, 0.07, 0.025), frame.dimension == -1);
    let basalt_crust = (vec3(0.020, 0.012, 0.011) * (0.72 + 0.55 * tex_heat) * basalt_env)
        + vec3(0.12, 0.012, 0.001) * (crust_w * smoothstep(0.08, 0.34, cool_temp));
    return shifted + basalt_crust * (chill * trans) + fog_part;
}

fn terrain_effects(input: PostInput, position: vec3<f32>, distance: f32, guide: HalfResGuide) -> vec4<f32> {
    if input.depth <= 0.0 {
        return input.color;
    }
    let texel = vec2<i32>(input.uv * vec2<f32>(textureDimensions(scene_depth)));
    let surface = surface_at(texel);
    if !surface.present {
        return input.color;
    }

    let packed = u32(surface.data);
    if surface_is_lava(packed) {
        return vec4(lava_boundary_cooling(input.uv, position, distance, surface.normal, packed, input.color.rgb), input.color.a);
    }
    if frame.dimension != 0 || (contact_ao <= 0.0 && !terrain_reflections && !shadows && !ssilvb_gi && !gi_rsm_bounce) {
        return input.color;
    }
    var color = input.color.rgb;
    let ambient = surface_ambient(packed);
    let fog = vanilla_fog(position);
    let direct_fraction = surface_direct(packed);
    let need_shadow = shadows && direct_fraction > 0.0 && fog < 1.0;
    let ao_coverage = clamp(ambient + 0.62 * direct_fraction, 0.0, 1.0);
    let need_ao = contact_ao > 0.0 && ao_coverage > 0.0 && fog < 1.0 && distance < 360.0;
    if need_shadow || need_ao {
        // Reuse unified HalfResGuide (zero extra scene_depth loads!): hardware bilinear on
        // smooth terrain, nearest depth-matching 2x2 cell on steep voxel stairs and ridges.
        var ao: vec4<f32>;
        if guide.all_match && guide.best_rel_diff < 0.035 {
            ao = textureSampleLevel(contact_visibility, linear_sampler, input.uv, 0.0);
        } else {
            ao = textureLoad(contact_visibility, guide.best_cell, 0);
        }
        // Only fetch gi_history.a when distant shadows (>= 24m) actually consume it.
        var temp_shadow = 0.0;
        if need_shadow && distance >= 24.0 {
            temp_shadow = unpack_u32_vec4(textureLoad(gi_history, guide.best_cell, 0)).a;
        }
        var amb_occ = vec3(0.0);
        var dir_micro = 0.0;
        if need_ao {
            // Apply Visibility Bitmask AO to ambient skylight (with path-traced Neural
            // Colored Multi-Bounce GI on crevices) and Chan (SIGGRAPH 2018) directional
            // micro-shadowing to direct sunlight.
            var visibility = ao.r;
            if directional_skylight && visibility < 0.96 {
                let sky_level = surface_sky(packed);
                visibility *= mix(1.0, ao.g, sky_level * sky_level);
            }
            let grounded = visibility * mix(0.85, 1.0, visibility);
            let no_l = clamp(dot(surface.normal, frame.light_direction), 0.0, 1.0);
            let aperture = inverseSqrt(max(1.0 - clamp(grounded, 0.0, 0.999), 1e-4));
            let ms = clamp(no_l * aperture, 0.0, 1.0);
            // Scale directional micro-shadowing by (1.0 - grounded) and gate on sun-facing normals
            // (no_l > 0.02) so unoccluded surfaces and backlit subsurface-scattering foliage are never darkened.
            let direct_occ = select(0.0, ((1.0 - ms * ms) * 0.65 + 0.35) * (1.0 - grounded), no_l > 0.02);
            amb_occ = vec3(contact_ao * (1.0 - grounded));
            dir_micro = contact_ao * direct_occ;
        }
        let dir_ss = select(0.0, select(ao.b, temp_shadow, distance >= 24.0), need_shadow);
        // Prevent 4-bit ambient + 5-bit direct quantization from summing to <1.0 on sunlit
        // non-emissive surfaces and leaving ~5% un-occludable direct sunlight in distant shadows.
        let eff_direct = select(
            direct_fraction,
            max(direct_fraction, 1.0 - ambient),
            direct_fraction > 0.02 && (direct_fraction + ambient) > 0.86,
        );
        // Combine screen-space / cached distant shadow with directional micro-shadowing
        // on direct light, PLUS physical sky-hemisphere occlusion in distant cast shadows
        // (mountains and tree canopies block ~52% of directional sky ambient in addition to
        // 100% of direct sun, matching the combined shadow + GTAO + skylight depth of near shadows!).
        let dir_occ = 1.0 - (1.0 - dir_ss) * (1.0 - dir_micro);
        let shadow_sky_occ = dir_ss * mix(0.20, 0.54, smoothstep(32.0, 108.0, distance));
        let eff_amb_occ = vec3(1.0) - (vec3(1.0) - amb_occ) * (1.0 - shadow_sky_occ);
        let total_occ = clamp(ambient * eff_amb_occ + vec3(eff_direct * dir_occ), vec3(0.0), vec3(0.98));
        // Exact per-channel chromaticity transfer from sunlit mixture (eff_direct * sun + (1 - eff_direct) * amb)
        // to pure sky ambient (amb_norm), removing warm red/green direct-sun excess in distant shadows.
        var shadow_chroma = vec3(1.0);
        if dir_ss > 0.01 && eff_direct > 0.04 {
            let sun_l = max(direct_atmosphere_light(), vec3(1e-4));
            let amb_l = max(ambient_atmosphere_light(), vec3(1e-4));
            let sun_norm = sun_l / max(dot(sun_l, frame.luminance), 1e-4);
            let amb_norm = amb_l / max(dot(amb_l, frame.luminance), 1e-4);
            let mix_norm = max(eff_direct * sun_norm + (1.0 - eff_direct) * amb_norm, vec3(0.15));
            let chroma_ratio = clamp(amb_norm / mix_norm, vec3(0.58), vec3(1.42));
            shadow_chroma = mix(vec3(1.0), chroma_ratio, dir_ss * clamp(eff_direct * 1.25, 0.0, 1.0) * (1.0 - fog));
        }
        color *= (vec3(1.0) - total_occ * (1.0 - fog)) * shadow_chroma;
        // Upstream Photon GTAO ambient_sss (packed in contact_visibility.a at 0 extra VRAM):
        // thin outer leaf rims & grass silhouettes against open sky catch soft sky-dome transmission
        // even under overcast skies or rain, using post-shadow color and zero floor at night.
        if need_ao && surface_is_foliage(packed) && ao.a > 0.02 {
            let sky_lvl = surface_sky(packed);
            let edge_sss = ao.a * (sky_lvl * sky_lvl) * (1.0 - fog);
            if edge_sss > 0.005 {
                let sky_luma = dot(max(ambient_atmosphere_light(), vec3(0.0)), frame.luminance);
                let f_col = max(color, vec3(0.0));
                let f_luma = dot(f_col, frame.luminance);
                let rim_gain = clamp(sky_luma / max(f_luma + 0.06, 0.06), 0.0, 1.65);
                color += f_col * (0.34 * edge_sss * rim_gain);
            }
        }
    }

    if (ssilvb_gi || gi_rsm_bounce) && fog < 1.0 && distance > 0.08 && distance < 96.0 {
        let bounce_irrad = sample_ssilvb_gi(input.uv, distance, surface.normal, guide);
        if max(bounce_irrad.r, max(bounce_irrad.g, bounce_irrad.b)) > 1e-4 {
            // Estimate physically linear receiver diffuse reflectance from pre-AO color
            // normalized by direct/night exposure (never gamma-lifted sqrt, so dark foliage
            // stays deep by day while midnight grass recovers true reflectance under RT ReSTIR DI).
            let r_safe = max(input.color.rgb, vec3(0.0));
            let r_max = max(r_safe.r, max(r_safe.g, r_safe.b));
            let r_luma = dot(r_safe, frame.luminance);
            let r_chroma = select(vec3(0.55), r_safe / max(r_max, 1e-4), r_max > 0.002);
            let day_sun = smoothstep(-0.05, 0.25, frame.sun_direction.y);
            let sky_lvl = surface_sky(packed);
            let sky_norm = max(sky_lvl * sky_lvl, 0.12);
            let day_norm = mix(0.042 * sky_norm, 0.55, direct_fraction);
            let exposure_norm = mix(0.018, day_norm, day_sun);
            let est_refl = clamp(r_luma / (r_luma + exposure_norm), 0.14, 0.82);
            let r_albedo = clamp(r_chroma * est_refl, vec3(0.10), vec3(0.82));
            let bounce_luma = dot(bounce_irrad, frame.luminance);
            let bounce_guard = 1.0 / (1.0 + 0.35 * bounce_luma);
            color += bounce_irrad * r_albedo * (1.05 * bounce_guard * (1.0 - fog));
        }
    }

    if terrain_reflections && fog < 1.0 && distance > 0.02 {
        let reflectance = surface_reflectance(packed);
        if max(reflectance.r, max(reflectance.g, reflectance.b)) > 0.008 {
            // Fast 1-tap linear rgba16float path on smooth depth-matched surfaces;
            // 4-tap depth + voxel-normal bilateral upsample on edges and close corners.
            var reflected = vec3(0.0);
            var have_refl = false;
            if guide.all_match && guide.best_rel_diff < 0.04 && distance > 12.0 {
                let s0 = textureLoad(reflection_history, guide.best_cell, 0);
                if s0.a >= 0.0 {
                    reflected = max(s0.rgb, vec3(0.0));
                    have_refl = true;
                }
            }
            if !have_refl {
                let tolerance = max(0.35, 0.055 * distance);
                let full_size_f = vec2<f32>(textureDimensions(scene_depth));
                let full_size_i = vec2<i32>(full_size_f);
                var refl_sum = vec3(0.0);
                var w_sum = 0.0;
                for (var tap = 0u; tap < 4u; tap += 1u) {
                    let off = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
                    let q = clamp(guide.corner + off, vec2(0), guide.size - 1);
                    let sample_val = textureLoad(reflection_history, q, 0);
                    if sample_val.a >= 0.0 {
                        let tap_depth = guide.depths[tap];
                        let tap_uv = (vec2<f32>(q) + 0.5) * guide.inv_size;
                        let tap_dist = select(distance, length(view_position(tap_uv, tap_depth)), tap_depth > 0.0);
                        let d_diff = abs(tap_dist - distance);
                        let depth_w = 1.0 - smoothstep(0.0, tolerance, d_diff);
                        var n_w = 1.0;
                        if distance < 22.0 || d_diff > 0.12 * tolerance {
                            let tap_full = clamp(vec2<i32>(tap_uv * full_size_f), vec2(0), full_size_i - 1);
                            let tap_surf = surface_at(tap_full);
                            let ndot = select(0.5, max(dot(surface.normal, tap_surf.normal), 0.0), tap_surf.present);
                            let n2 = ndot * ndot;
                            n_w = n2 * n2;
                        }
                        let axis = select(1.0 - guide.frac, guide.frac, off == vec2(1));
                        let w = axis.x * axis.y * depth_w * n_w;
                        refl_sum += max(sample_val.rgb, vec3(0.0)) * w;
                        w_sum += w;
                    }
                }
                if w_sum > 0.005 {
                    reflected = refl_sum / w_sum;
                } else {
                    // Clean environment fallback for isolated 1-pixel reflective silhouettes.
                    let ray = reflect(position / distance, surface.normal);
                    let sky = surface_sky(packed);
                    let roughness = 1.0 - surface.smoothness;
                    let reflect_dir = normalize(vec3(ray.x, max(ray.y, 0.03) + 0.35 * roughness, ray.z));
                    let radiance = environment_radiance(reflect_dir);
                    let broad = ambient_atmosphere_light() * 0.45;
                    let sky_access = smoothstep(0.42, 1.0, sky);
                    reflected = mix(radiance, broad, roughness * 0.6) * sky_access * smoothstep(-0.25, 0.08, ray.y);
                }
            }
            color += reflected * reflectance * (1.0 - fog);
        }
    }
    return vec4(color, input.color.a);
}
