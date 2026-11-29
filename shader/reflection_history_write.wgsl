struct TerrainReflectionHit {
    color: vec3<f32>,
    confidence: f32,
    distance: f32,
}

// 8x8 workgroup shared-memory tile (3.0 KiB SMEM, 0 extra VRAM) for Stachowiak (2015)
// BRDF-weighted neighborhood ray reuse + NRD ReBLUR contact-hardening variance denoising.
var<workgroup> ssr_tile_rad: array<vec4<f32>, 64>; // rgb = HDR radiance, a = hitT (0 = sky/miss, -1 = invalid)
var<workgroup> ssr_tile_geo: array<vec4<f32>, 64>; // xyz = surface normal, w = surface view distance
var<workgroup> ssr_tile_dir: array<vec4<f32>, 64>; // xyz = traced ray dir, w = roughness

fn ssr_tile_idx(lx: i32, ly: i32) -> i32 {
    return ly * 8 + lx;
}

fn ssr_rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let co = rgb.r - rgb.b;
    let t = rgb.b + 0.5 * co;
    let cg = rgb.g - t;
    let y = t + 0.5 * cg;
    return vec3(y, co, cg);
}

fn ssr_ycocg_to_rgb(ycocg: vec3<f32>) -> vec3<f32> {
    let t = ycocg.x - 0.5 * ycocg.z;
    let g = ycocg.z + t;
    let b = t - 0.5 * ycocg.y;
    let r = b + ycocg.y;
    return vec3(r, g, b);
}

// Bounded VNDF Importance Sampling (Eto & Tokuyoshi, SIGGRAPH 2023):
// restricts the spherical cap to valid upper-hemisphere reflection directions,
// eliminating below-horizon rejected rays and reducing 1-SPP glossy noise by ~35%.
fn ggx_bounded_vndf(view: vec3<f32>, alpha: f32, random: vec2<f32>) -> vec3<f32> {
    let v_std = normalize(vec3(alpha * view.xy, max(view.z, 0.015)));
    let phi = TAU * random.y;
    let a = clamp(alpha, 0.008, 1.0);
    let s = 1.0 + length(view.xy);
    let a2 = a * a;
    let s2 = s * s;
    let k = (1.0 - a2) * s2 / max(s2 + a2 * view.z * view.z, 1e-5);
    let b = select(v_std.z, k * v_std.z, view.z > 0.0);
    let z = (1.0 - random.x) * (1.0 + b) - b;
    let sin_theta = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let o_std = vec3(sin_theta * cos(phi), sin_theta * sin(phi), z);
    let m_std = v_std + o_std;
    return normalize(vec3(alpha * m_std.xy, max(m_std.z, 0.0001)));
}

fn rough_ray(view: vec3<f32>, normal: vec3<f32>, roughness: f32, random: vec2<f32>) -> vec3<f32> {
    let axis = select(vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0), abs(normal.y) > 0.98);
    let tangent = normalize(cross(axis, normal));
    let bitangent = cross(normal, tangent);
    let tbn = mat3x3<f32>(tangent, bitangent, normal);
    let alpha = clamp(roughness * roughness * 0.34, 0.008, 0.14);
    let microfacet = tbn * ggx_bounded_vndf(transpose(tbn) * view, alpha, random);
    let reflected = reflect(-view, microfacet);
    return select(reflect(-view, normal), reflected, dot(reflected, normal) > 0.0);
}

// 2-Tier Hi-Z Accelerated Perspective-Correct Screen-Space DDA + Linear-Z Slab Thickness:
// Uses depth_hiz_4 (4x4 & 12x12 min-Z) for empty-space skipping, drops to full-res scene_depth
// with linear-Z slab rejection (clean foreground pass-through) and analytic secant + binary
// refinement, extending terrain SSR reach from 29m to 120m without tunneling thin blocks.
fn terrain_reflection_hit(position: vec3<f32>, normal: vec3<f32>, ray: vec3<f32>,
    surf_dist: f32, roughness: f32, sky: f32, jitter: f32) -> TerrainReflectionHit {
    let full_size_i = vec2<i32>(textureDimensions(scene_depth));
    let full_size_f = vec2<f32>(full_size_i);
    let hiz_size_i = vec2<i32>(textureDimensions(depth_hiz_4));
    let hiz_size_f = vec2<f32>(hiz_size_i);

    let world_to_clip = frame.projection * frame.view;
    let origin = position + normal * clamp(0.055 + surf_dist * 0.0018, 0.055, 0.28);
    let clip0 = world_to_clip * vec4(origin, 1.0);
    if clip0.w <= 0.05 {
        return TerrainReflectionHit(vec3(0.0), 0.0, 0.0);
    }
    let max_world = 120.0;
    var clip1 = world_to_clip * vec4(origin + ray * max_world, 1.0);
    // Analytic near-plane clip so camera-facing rays march cleanly to the screen border.
    if clip1.w < 0.05 {
        let t_near = (clip0.w - 0.05) / max(clip0.w - clip1.w, 1e-5);
        clip1 = mix(clip0, clip1, clamp(t_near, 0.0, 1.0));
    }
    let ndc0 = clip0.xyz / clip0.w;
    let ndc1 = clip1.xyz / clip1.w;
    let p0 = vec3(0.5 + ndc0.xy * vec2(0.5, -0.5), ndc0.z);
    let p1 = vec3(0.5 + ndc1.xy * vec2(0.5, -0.5), ndc1.z);
    let dp = p1 - p0;
    let dp_len = length(dp);
    if dp_len < 1e-5 {
        return TerrainReflectionHit(vec3(0.0), 0.0, 0.0);
    }
    let dir_s = dp / dp_len;

    // Clip ray analytically to screen box [0, 1] x [0, 1] x [1e-5, 0.99999].
    let inv_d = 1.0 / max(abs(dir_s), vec3(1e-6));
    let bound = select(vec3(0.0, 0.0, 1e-5), vec3(1.0, 1.0, 0.99999), dir_s >= vec3(0.0));
    let t_box = abs(bound - p0) * inv_d;
    let s_max = min(dp_len, min(t_box.x, min(t_box.y, t_box.z)));
    if s_max <= 1e-4 {
        return TerrainReflectionHit(vec3(0.0), 0.0, 0.0);
    }

    let px_per_s = length(dir_s.xy * full_size_f);
    let start_s = select(0.75 / max(px_per_s, 1.0), s_max * 0.010, px_per_s < 1.0);
    if start_s >= s_max {
        return TerrainReflectionHit(vec3(0.0), 0.0, 0.0);
    }

    // Perspective-Balanced Hermite S-Curve (dense near u=0 for adjacent walls/cliffs AND dense
    // near u=1 for distant horizon landmarks compressed by 1/z perspective) with zero step gaps.
    const COARSE_STEPS: u32 = 16u;
    let inv_coarse = 1.0 / f32(COARSE_STEPS);
    let span_total = s_max - start_s;
    var s_prev = start_s;
    var p_prev = p0 + dir_s * s_prev;
    var prev_behind = false;

    for (var step = 0u; step < COARSE_STEPS; step += 1u) {
        if s_prev >= s_max {
            break;
        }
        let u = select(clamp((f32(step) + 0.35 + 0.55 * jitter) * inv_coarse, 0.0, 1.0), 1.0, step + 1u == COARSE_STEPS);
        let s_curve = 0.22 * u + 0.78 * u * u * (3.0 - 2.0 * u);
        let s_curr = min(s_max, start_s + span_total * s_curve);
        if s_curr <= s_prev {
            continue;
        }
        let p_curr = p0 + dir_s * s_curr;
        if any(p_curr.xy <= vec2(0.0)) || any(p_curr.xy >= vec2(1.0)) || p_curr.z <= 1e-5 || p_curr.z >= 1.0 {
            break;
        }

        let span_px = (s_curr - s_prev) * px_per_s;
        let ray_z0 = linear_z(p_prev.z);
        let ray_z1 = linear_z(p_curr.z);
        let ray_z_max = max(ray_z0, ray_z1);

        // Hi-Z conservative empty-space skip on coarse strides (>= 3 px).
        var may_hit = true;
        if span_px >= 3.0 {
            let p_mid = 0.5 * (p_prev + p_curr);
            let hiz_c0 = clamp(vec2<i32>(p_mid.xy * hiz_size_f), vec2(0), hiz_size_i - 1);
            let hiz_c1 = clamp(vec2<i32>(p_curr.xy * hiz_size_f), vec2(0), hiz_size_i - 1);
            let h0 = textureLoad(depth_hiz_4, hiz_c0, 0);
            let h1 = textureLoad(depth_hiz_4, hiz_c1, 0);
            let z0 = select(h0.r, select(h0.g, min(h0.r, h0.g), h0.r > 0.0), span_px > 10.0 && h0.g > 0.0);
            let z1 = select(h1.r, select(h1.g, min(h1.r, h1.g), h1.r > 0.0), span_px > 10.0 && h1.g > 0.0);
            var tile_z = 0.0;
            if z0 > 0.0 && z1 > 0.0 {
                tile_z = min(z0, z1);
            } else {
                tile_z = max(z0, z1);
            }
            if tile_z <= 0.0 || ray_z_max < tile_z * 0.985 {
                may_hit = false;
                prev_behind = false;
            }
        }

        if may_hit {
            let sub_steps = select(1u, select(2u, 4u, span_px > 14.0), span_px > 4.5);
            let inv_sub = 1.0 / f32(sub_steps);
            var a_s = s_prev;
            var a_p = p_prev;
            var a_dz = -1.0;
            for (var sub = 1u; sub <= sub_steps; sub += 1u) {
                // Tile [s_prev, s_curr] continuously with zero untested gaps.
                let b_s = mix(s_prev, s_curr, f32(sub) * inv_sub);
                let b_p = p0 + dir_s * b_s;
                let px = clamp(vec2<i32>(b_p.xy * full_size_f), vec2(0), full_size_i - 1);
                let sd = textureLoad(scene_depth, px, 0);
                let behind = sd > 0.0 && sd > b_p.z;
                if behind {
                    let surf_z = linear_z(sd);
                    let ray_z = linear_z(b_p.z);
                    let dz = ray_z - surf_z;
                    let sub_dz = abs(ray_z - linear_z(a_p.z));
                    let coarse_tol = max(0.65 + 0.07 * surf_z + 1.35 * sub_dz, 2.0);
                    // Refine FIRST on any front-to-back crossing (!prev_behind) before testing slab thickness.
                    if !prev_behind || dz < coarse_tol {
                        var lo_s = a_s;
                        var hi_s = b_s;
                        var hit_uv = b_p.xy;
                        var hit_depth = sd;
                        var sec_t = 0.5;
                        if !prev_behind && a_dz < 0.0 {
                            sec_t = clamp(-a_dz / max(dz - a_dz, 1e-4), 0.08, 0.92);
                        }
                        for (var r = 0u; r < 4u; r += 1u) {
                            let mid_s = select(0.5 * (lo_s + hi_s), mix(lo_s, hi_s, sec_t), r == 0u);
                            let mid_p = p0 + dir_s * mid_s;
                            let mid_px = clamp(vec2<i32>(mid_p.xy * full_size_f), vec2(0), full_size_i - 1);
                            let mid_d = textureLoad(scene_depth, mid_px, 0);
                            if mid_d > 0.0 && mid_d > mid_p.z {
                                hi_s = mid_s;
                                hit_uv = mid_p.xy;
                                hit_depth = mid_d;
                            } else {
                                lo_s = mid_s;
                            }
                        }

                        let hit_px = clamp(vec2<i32>(hit_uv * full_size_f), vec2(0), full_size_i - 1);
                        let hit_pos = view_position(hit_uv, hit_depth);
                        let hit_dist = length(hit_pos - position);
                        let side = dot(hit_pos - position, normal);
                        let ref_surf_z = linear_z(hit_depth);
                        let ref_ray_z = linear_z((p0 + dir_s * hi_s).z);
                        let ref_lo_z = linear_z((p0 + dir_s * lo_s).z);
                        let final_dz = abs(ref_ray_z - ref_surf_z);
                        let final_tol = clamp(0.55 + 0.075 * ref_surf_z + 1.40 * abs(ref_ray_z - ref_lo_z), 0.55, 24.0);
                        if hit_dist > 0.08 && side > -0.08 && final_dz < final_tol && surface_at(hit_px).present {
                            let edge = min(hit_uv, 1.0 - hit_uv);
                            let edge_w = smoothstep(0.0, 0.06, min(edge.x, edge.y));
                            let slab_w = 1.0 - smoothstep(0.62 * final_tol, final_tol, final_dz);
                            let dist_w = 1.0 - smoothstep(82.0, 120.0, hit_dist);
                            let confidence = edge_w * slab_w * dist_w;
                            let color = textureSampleLevel(scene_color, linear_sampler, hit_uv, 0.0).rgb;
                            let filtered = distant_reflection_color(scene_color, scene_depth, hit_uv, hit_depth, max(hit_dist, length(hit_pos)), color);
                            let hist = reflected_history_ex(hit_pos, filtered, roughness);
                            let aerial_dist = mix(hit_dist, max(hit_dist - length(hit_pos), 0.0), hist.a);
                            return TerrainReflectionHit(reflected_aerial_color(hist.rgb, ray, aerial_dist, sky), confidence, hit_dist);
                        }
                    }
                    a_dz = dz;
                } else {
                    a_dz = select(-1.0, linear_z(b_p.z) - linear_z(sd), sd > 0.0);
                }
                prev_behind = behind;
                a_s = b_s;
                a_p = b_p;
            }
        }
        s_prev = s_curr;
        p_prev = p_curr;
    }
    return TerrainReflectionHit(vec3(0.0), 0.0, 0.0);
}

// Validate and bilinearly sample rgba16float reflection_history_previous at a candidate UV
// using exact full-res taa_history_previous.a linear distance.
// When use_plane is true (virtual-image parallax on planar floors/puddles), validates via the
// exact 3D plane equation |(Q_prev - P_prev) . N| < plane_tol so grazing reflections stay locked
// across camera motion while walls/pillars poking out of the floor are strictly rejected.
fn sample_prev_reflection(prev_uv: vec2<f32>, expected_dist: f32, tolerance: f32,
    surf_prev_pos: vec3<f32>, virt_ray: vec3<f32>, surf_normal: vec3<f32>, use_plane: bool,
    hist_size: vec2<i32>, hist_res: vec2<f32>, taa_size: vec2<i32>, taa_res: vec2<f32>) -> vec4<f32> {
    if any(prev_uv <= vec2(0.001)) || any(prev_uv >= vec2(0.999)) {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    let pos_f = prev_uv * hist_res - 0.5;
    let base = vec2<i32>(floor(pos_f));
    let frac = fract(pos_f);
    let plane_tol = max(0.32, 0.032 * expected_dist);
    var rad_tm = vec3(0.0);
    var hit_sum = 0.0;
    var w_sum = 0.0;
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let off = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
        let q = clamp(base + off, vec2(0), hist_size - 1);
        let h_val = textureLoad(reflection_history_previous, q, 0);
        if h_val.a >= 0.0 {
            let taa_px = clamp(vec2<i32>(((vec2<f32>(q) + 0.5) / hist_res) * taa_res), vec2(0), taa_size - 1);
            let prev_dist = textureLoad(taa_history_previous, taa_px, 0).a;
            var depth_w = 0.55;
            if prev_dist > 0.0 {
                if use_plane {
                    let q_prev = virt_ray * prev_dist;
                    let plane_err = abs(dot(q_prev - surf_prev_pos, surf_normal));
                    let dist_guard = 1.0 - smoothstep(0.65 * expected_dist, 1.85 * expected_dist, abs(prev_dist - expected_dist));
                    depth_w = (1.0 - smoothstep(0.30 * plane_tol, plane_tol, plane_err)) * dist_guard;
                } else {
                    depth_w = 1.0 - smoothstep(0.32 * tolerance, tolerance, abs(prev_dist - expected_dist));
                }
            }
            if depth_w > 0.0 {
                let axis = select(1.0 - frac, frac, off == vec2(1));
                let w = axis.x * axis.y * depth_w;
                rad_tm += refl_reinhard(h_val.rgb) * w;
                hit_sum += h_val.a * w;
                w_sum += w;
            }
        }
    }
    if w_sum <= 0.05 {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    return vec4(rad_tm / w_sum, clamp(w_sum, 0.0, 0.999) + floor(clamp(hit_sum / w_sum, 0.0, 250.0) * 4.0) * 2.0);
}

// Cooperative 8x8 workgroup Reflection Pass:
//   Stage 1: Hi-Z + Screen-Space DDA STBN Bounded-VNDF trace -> 8x8 SMEM tile
//   Stage 2: Stachowiak (2015) BRDF-weighted ray reuse + ReBLUR contact-hardening + YCoCg stats
//   Stage 3: Dual Virtual-Image (P + V_in * hitT) / Surface reprojection + variance clamping
fn resolve_reflection_workgroup(cell: vec2<i32>, local_xy: vec2<i32>, in_bounds: bool) {
    let size_i = vec2<i32>(textureDimensions(reflection_history));
    let size_f = vec2<f32>(size_i);
    let idx = ssr_tile_idx(local_xy.x, local_xy.y);

    var valid = false;
    var uv = vec2(0.0);
    var position = vec3(0.0);
    var distance = 0.0;
    var normal = vec3(0.0, 1.0, 0.0);
    var roughness = 1.0;
    var ray = vec3(0.0, 1.0, 0.0);
    var traced_ray = vec3(0.0, 1.0, 0.0);
    var current = vec3(0.0);
    var hit_dist = -1.0;
    var hit_conf = 0.0;

    if in_bounds && terrain_reflections && frame.dimension == 0 {
        uv = (vec2<f32>(cell) + 0.5) / size_f;
        let depth = depth_at(uv);
        if depth > 0.0 {
            // Check surface_data & reflectance BEFORE view_position() (mat4*vec4 + length) and
            // vanilla_fog() so non-reflective dirt/grass/stone/dry-sand pixels bail immediately!
            let scene_size = vec2<f32>(textureDimensions(scene_depth));
            let texel = clamp(vec2<i32>(uv * scene_size), vec2(0), vec2<i32>(scene_size) - 1);
            let surface = surface_at(texel);
            if surface.present && !surface_is_lava(u32(surface.data)) {
                let packed = u32(surface.data);
                let reflectance = surface_reflectance(packed);
                if max(reflectance.r, max(reflectance.g, reflectance.b)) > 0.008 {
                    position = view_position(uv, depth);
                    distance = min(length(position), 2500.0);
                    if distance > 0.02 && vanilla_fog(position) < 1.0 {
                        valid = true;
                        normal = surface.normal;
                        roughness = 1.0 - surface.smoothness;
                        let view_in = position / distance;
                        ray = reflect(view_in, normal);
                        traced_ray = ray;

                        let sky = surface_sky(packed);
                        let reflect_dir = normalize(vec3(ray.x, max(ray.y, 0.03) + 0.35 * roughness, ray.z));
                        let radiance = environment_radiance(reflect_dir);
                        let broad = ambient_atmosphere_light() * 0.45;
                        let sky_access = smoothstep(0.42, 1.0, sky);
                        current = mix(radiance, broad, roughness * 0.6) * sky_access * smoothstep(-0.25, 0.08, ray.y);
                        hit_dist = 0.0;

                        let min_smoothness = select(0.55, 0.24, rough_reflections);
                        if screen_space_reflections && surface.smoothness > min_smoothness && distance < 80.0 {
                            let bn = sample_stbn(cell, frame.frame_index);
                            if rough_reflections && roughness > 0.08 {
                                traced_ray = rough_ray(-view_in, normal, roughness, bn.xy);
                            }
                            // Physical occlusion: once SSR hits an adjacent wall/cliff, do NOT leak
                            // unoccluded sky through the wall just because the surface is moderately glossy!
                            let smooth_w = smoothstep(min_smoothness, min_smoothness + 0.14, surface.smoothness);
                            let dist_w = 1.0 - smoothstep(56.0, 80.0, distance);
                            let hit = terrain_reflection_hit(position, normal, traced_ray, distance, roughness, sky_access, bn.z);
                            hit_conf = hit.confidence * smooth_w * dist_w;
                            current = mix(current, hit.color, hit_conf);
                            hit_dist = select(0.0, hit.distance, hit_conf > 0.05);
                        }
                    }
                }
            }
        }
    }

    // Uniform workgroup SMEM store + barrier (all 64 threads participate unconditionally).
    ssr_tile_rad[idx] = vec4(current, hit_dist);
    ssr_tile_geo[idx] = vec4(normal, distance);
    ssr_tile_dir[idx] = vec4(traced_ray, roughness);
    workgroupBarrier();

    if !in_bounds {
        return;
    }
    if !valid {
        textureStore(reflection_history, cell, vec4(0.0, 0.0, 0.0, -1.0));
        return;
    }

    // Stage 2: Stachowiak (2015) BRDF-weighted neighborhood ray reuse + ReBLUR contact-hardening
    // + YCoCg neighborhood variance statistics from the 3x3 SMEM tile.
    let view_out = -position / distance;
    let alpha = clamp(roughness * roughness * 0.34, 0.008, 0.14);
    let a2 = alpha * alpha;
    let inv_peak = a2; // normalizes GGX peak D(N, N) = 1/a2 to 1.0
    let contact_scale = select(1.0, smoothstep(0.35, 5.5, hit_dist), hit_dist > 0.0);
    let reuse_strength = smoothstep(0.045, 0.20, roughness) * mix(0.22, 1.0, contact_scale);
    let depth_tol = max(0.35, 0.055 * distance);

    var reuse_rad = current;
    var reuse_w = 1.0;
    var reuse_hit_sum = hit_dist;
    var reuse_hit_w = select(0.0, 1.0, hit_dist > 0.0);
    var planar_sum = 1.0;
    var planar_cnt = 1.0;

    let c_ycocg = ssr_rgb_to_ycocg(refl_reinhard(current));
    var m1 = c_ycocg;
    var m2 = c_ycocg * c_ycocg;
    var stat_cnt = 1.0;

    let x_lo = max(local_xy.x - 1, 0);
    let x_hi = min(local_xy.x + 1, 7);
    let y_lo = max(local_xy.y - 1, 0);
    let y_hi = min(local_xy.y + 1, 7);

    for (var ny = y_lo; ny <= y_hi; ny += 1) {
        for (var nx = x_lo; nx <= x_hi; nx += 1) {
            if nx == local_xy.x && ny == local_xy.y {
                continue;
            }
            let n_idx = ssr_tile_idx(nx, ny);
            let n_rad = ssr_tile_rad[n_idx];
            if n_rad.a < 0.0 {
                continue;
            }
            let n_geo = ssr_tile_geo[n_idx];
            let ndot = max(dot(normal, n_geo.xyz), 0.0);
            let d_diff = abs(n_geo.w - distance);
            if ndot < 0.85 || d_diff > depth_tol {
                continue;
            }
            planar_sum += ndot * ndot;
            planar_cnt += 1.0;

            let n_ycocg = ssr_rgb_to_ycocg(refl_reinhard(n_rad.rgb));
            m1 += n_ycocg;
            m2 += n_ycocg * n_ycocg;
            stat_cnt += 1.0;

            if reuse_strength > 0.01 {
                let n_dir = ssr_tile_dir[n_idx];
                let r_diff = abs(n_dir.w - roughness);
                if r_diff < 0.22 {
                    let h_vec = view_out + n_dir.xyz;
                    let h_len2 = dot(h_vec, h_vec);
                    if h_len2 > 1e-5 {
                        let no_h = clamp(dot(normal, h_vec * inverseSqrt(h_len2)), 0.0, 1.0);
                        let denom = no_h * no_h * (a2 - 1.0) + 1.0;
                        let w_ggx = clamp((a2 * inv_peak) / max(denom * denom, 1e-5), 0.0, 1.0);
                        let w_z = 1.0 - smoothstep(0.0, depth_tol, d_diff);
                        let n4 = ndot * ndot * ndot * ndot;
                        let w_n = n4 * n4;
                        let w_r = 1.0 - smoothstep(0.04, 0.22, r_diff);
                        let w = reuse_strength * w_ggx * w_z * w_n * w_r * 0.72;
                        reuse_rad += n_rad.rgb * w;
                        reuse_w += w;
                        if n_rad.a > 0.0 {
                            reuse_hit_sum += n_rad.a * w;
                            reuse_hit_w += w;
                        }
                    }
                }
            }
        }
    }

    let spatial_rad = reuse_rad / reuse_w;
    let resolved_hit_dist = select(0.0, reuse_hit_sum / reuse_hit_w, reuse_hit_w > 0.05);
    let planar_factor = smoothstep(0.92, 0.998, planar_sum / planar_cnt);

    // Stage 3: True Virtual-Image + Dual-Candidate Temporal Reprojection (NRD ReBLUR)
    var resolved = spatial_rad;
    var out_hit_dist = resolved_hit_dist;
    if temporal_reflections && frame.delta_time > 0.0 && frame.delta_time < 0.16 {
        let hist_size = vec2<i32>(textureDimensions(reflection_history_previous));
        let hist_res = vec2<f32>(hist_size);
        let taa_size = vec2<i32>(textureDimensions(taa_history_previous));
        let taa_res = vec2<f32>(taa_size);
        let expected_dist = length(position + frame.camera_motion);
        let reproj_tol = max(0.35, 0.065 * expected_dist);

        // True virtual reflected image behind planar mirror: P_virtual = P + normalize(P) * hitT.
        let view_in = position / distance;
        let parallax_w = select(0.0, (1.0 - smoothstep(0.08, 0.34, roughness)) * planar_factor, resolved_hit_dist > 0.20);
        let surf_pos = position + frame.camera_motion;
        let virt_pos = position + view_in * (resolved_hit_dist * parallax_w) + frame.camera_motion;

        var chosen_uv = uv;
        var prev_sample = vec4(0.0, 0.0, 0.0, -1.0);
        let use_virtual = parallax_w > 0.05;
        let virt_ray = normalize(virt_pos);
        let v_clip = frame.previous_view_projection * vec4(virt_pos, 1.0);
        if v_clip.w > 0.01 && all(abs(v_clip.xy) < vec2(v_clip.w)) {
            let v_uv = 0.5 + v_clip.xy / v_clip.w * vec2(0.5, -0.5);
            prev_sample = sample_prev_reflection(v_uv, expected_dist, reproj_tol,
                surf_pos, virt_ray, normal, use_virtual, hist_size, hist_res, taa_size, taa_res);
            chosen_uv = v_uv;
        }
        // Dual-candidate fallback: if virtual parallax missed/disoccluded, retry surface motion.
        if prev_sample.a < 0.0 && use_virtual {
            let s_clip = frame.previous_view_projection * vec4(surf_pos, 1.0);
            if s_clip.w > 0.01 && all(abs(s_clip.xy) < vec2(s_clip.w)) {
                let s_uv = 0.5 + s_clip.xy / s_clip.w * vec2(0.5, -0.5);
                prev_sample = sample_prev_reflection(s_uv, expected_dist, reproj_tol,
                    surf_pos, virt_ray, normal, false, hist_size, hist_res, taa_size, taa_res);
                chosen_uv = s_uv;
            }
        }

        if prev_sample.a >= 0.0 {
            let prev_hit_q = floor(prev_sample.a * 0.5);
            let prev_w = clamp(prev_sample.a - prev_hit_q * 2.0, 0.0, 1.0);
            let prev_hit = prev_hit_q * 0.25;

            let cur_tm = refl_reinhard(spatial_rad);
            let prev_ycocg = ssr_rgb_to_ycocg(prev_sample.rgb);
            let mean = m1 / stat_cnt;
            let variance = max(m2 / stat_cnt - mean * mean, vec3(0.0));
            let sigma = sqrt(variance);

            let motion_px = length((uv - chosen_uv) * hist_res);
            let motion_fade = smoothstep(0.5, 10.0, motion_px);
            let gamma = mix(1.90, 0.95, motion_fade) * mix(0.85, 1.40, smoothstep(0.08, 0.38, roughness));
            let pad = vec3(0.035 + 0.045 * roughness);
            let clamped_ycocg = clamp(prev_ycocg, mean - sigma * gamma - pad, mean + sigma * gamma + pad);
            let clamped_tm = clamp(ssr_ycocg_to_rgb(clamped_ycocg), vec3(0.0), vec3(0.9995));

            // ReBLUR hit-distance consistency reduces ghosting when moving silhouettes uncover new hits.
            var hit_agree = 1.0;
            if resolved_hit_dist > 0.0 && prev_hit > 0.0 {
                let h_tol = max(1.8, 0.40 * max(resolved_hit_dist, prev_hit));
                hit_agree = 1.0 - 0.55 * smoothstep(0.5 * h_tol, h_tol, abs(prev_hit - resolved_hit_dist));
            }
            let base_keep = mix(0.84, 0.92, smoothstep(0.06, 0.36, roughness));
            let keep = mix(base_keep, 0.48, motion_fade) * prev_w * hit_agree;
            resolved = refl_reinhard_inv(mix(cur_tm, clamped_tm, keep));
            if resolved_hit_dist > 0.0 && prev_hit > 0.0 {
                out_hit_dist = mix(resolved_hit_dist, prev_hit, keep * 0.55);
            } else if prev_hit > 0.0 {
                out_hit_dist = prev_hit * keep;
            }
        }
    }
    textureStore(reflection_history, cell, vec4(max(resolved, vec3(0.0)), clamp(out_hit_dist, 0.0, 250.0)));
}
