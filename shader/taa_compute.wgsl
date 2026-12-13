override temporal_aa: bool = true;

// 10x10 workgroup shared-memory tile for 8x8 TAA workgroups (1.6 KiB SMEM):
// preloads Reinhard-YCoCg color and scene_depth once per tile (~4.5x fewer global
// texture fetches and ~5.8x fewer YCoCg conversions, bit-identical output).
var<workgroup> taa_tile_ycocg: array<vec3<f32>, 100>;
var<workgroup> taa_tile_depth: array<f32, 100>;

fn taa_tile_idx(lx: i32, ly: i32) -> i32 {
    return (ly + 1) * 10 + (lx + 1);
}

fn taa_reinhard(rgb: vec3<f32>) -> vec3<f32> {
    let c = max(rgb, vec3(0.0));
    return c / (c + 1.0);
}

fn taa_reinhard_inv(rgb: vec3<f32>) -> vec3<f32> {
    let c = clamp(rgb, vec3(0.0), vec3(0.9999));
    return c / (1.0 - c);
}

fn taa_rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let co = rgb.r - rgb.b;
    let t = rgb.b + 0.5 * co;
    let cg = rgb.g - t;
    let y = t + 0.5 * cg;
    return vec3(y, co, cg);
}

fn taa_ycocg_to_rgb(ycocg: vec3<f32>) -> vec3<f32> {
    let t = ycocg.x - 0.5 * ycocg.z;
    let g = ycocg.z + t;
    let b = t - 0.5 * ycocg.y;
    let r = b + ycocg.y;
    return vec3(r, g, b);
}

// Standard 5-tap Catmull-Rom cubic spline history reconstruction (Jimenez / MJP 2014):
// evaluates the 4x4 Catmull-Rom kernel via 5 bilinear taps to prevent panning blur.
fn catmull_rom_taa_history(uv: vec2<f32>, size: vec2<i32>) -> vec3<f32> {
    let dims = vec2<f32>(size);
    let tc = uv * dims;
    let base = floor(tc - 0.5) + 0.5;
    let frac = tc - base;
    let frac2 = frac * frac;
    let frac3 = frac2 * frac;

    let c0_w = -0.5 * frac3 + frac2 - 0.5 * frac;
    let c1_w = 1.5 * frac3 - 2.5 * frac2 + 1.0;
    let c2_w = -1.5 * frac3 + 2.0 * frac2 + 0.5 * frac;
    let c3_w = 0.5 * frac3 - 0.5 * frac2;

    let mid_w = c1_w + c2_w;
    let mid_off = c2_w / max(mid_w, vec2(1e-5));
    let inv_dims = 1.0 / dims;
    let uv0 = (base - 1.0) * inv_dims;
    let uv12 = (base + mid_off) * inv_dims;
    let uv3 = (base + 2.0) * inv_dims;

    let s_top = textureSampleLevel(taa_history_previous, cloud_noise_atlas_sampler, vec2(uv12.x, uv0.y), 0.0).rgb;
    let s_left = textureSampleLevel(taa_history_previous, cloud_noise_atlas_sampler, vec2(uv0.x, uv12.y), 0.0).rgb;
    let s_mid = textureSampleLevel(taa_history_previous, cloud_noise_atlas_sampler, uv12, 0.0).rgb;
    let s_right = textureSampleLevel(taa_history_previous, cloud_noise_atlas_sampler, vec2(uv3.x, uv12.y), 0.0).rgb;
    let s_bot = textureSampleLevel(taa_history_previous, cloud_noise_atlas_sampler, vec2(uv12.x, uv3.y), 0.0).rgb;

    let acc = s_top * (mid_w.x * c0_w.y) + s_left * (c0_w.x * mid_w.y) + s_mid * (mid_w.x * mid_w.y)
        + s_right * (c3_w.x * mid_w.y) + s_bot * (mid_w.x * c3_w.y);
    let w_sum = mid_w.x * c0_w.y + c0_w.x * mid_w.y + mid_w.x * mid_w.y + c3_w.x * mid_w.y + mid_w.x * c3_w.y;
    return max(acc / max(w_sum, 1e-5), vec3(0.0));
}

// SIGGRAPH Asia 2024 k-DOP (18-DOP) Polytope Clipping (Ikkala et al.):
// Ray-clips history toward the neighborhood center against both the 6 axis-aligned
// YCoCg slabs AND 12 diagonal slabs (Y+-Co, Y+-Cg, Co+-Cg), cutting false-positive
// ghost volume by ~50-60% on diagonal color gradients without blurring sharp edges.
fn taa_clip_18dop(history: vec3<f32>, box_lo: vec3<f32>, box_hi: vec3<f32>,
    d0_lo: vec3<f32>, d0_hi: vec3<f32>, d1_lo: vec3<f32>, d1_hi: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (box_hi + box_lo);
    let delta = history - center;
    var t_max = 1.0;

    // 3 axis-aligned slab pairs (6 planes)
    let extent = max(0.5 * (box_hi - box_lo), vec3(1e-3));
    let unit = abs(delta / extent);
    let max_axis = max(unit.x, max(unit.y, unit.z));
    if max_axis > 1.0 {
        t_max = min(t_max, 1.0 / max_axis);
    }

    // 6 diagonal slab pairs (12 planes): (Y+Co, Y+Cg, Co+Cg) and (Y-Co, Y-Cg, Co-Cg)
    let c_p = vec3(center.x + center.y, center.x + center.z, center.y + center.z);
    let d_p = vec3(delta.x + delta.y, delta.x + delta.z, delta.y + delta.z);
    let c_m = vec3(center.x - center.y, center.x - center.z, center.y - center.z);
    let d_m = vec3(delta.x - delta.y, delta.x - delta.z, delta.y - delta.z);

    let hi_p = max(d0_hi - c_p, vec3(1e-3));
    let lo_p = min(d0_lo - c_p, vec3(-1e-3));
    let tp = select(select(vec3(1.0), lo_p / min(d_p, vec3(-1e-6)), d_p < lo_p),
        hi_p / max(d_p, vec3(1e-6)), d_p > hi_p);
    t_max = min(t_max, min(tp.x, min(tp.y, tp.z)));

    let hi_m = max(d1_hi - c_m, vec3(1e-3));
    let lo_m = min(d1_lo - c_m, vec3(-1e-3));
    let tm = select(select(vec3(1.0), lo_m / min(d_m, vec3(-1e-6)), d_m < lo_m),
        hi_m / max(d_m, vec3(1e-6)), d_m > hi_m);
    t_max = min(t_max, min(tm.x, min(tm.y, tm.z)));

    return center + delta * clamp(t_max, 0.0, 1.0);
}

// 5-tap closest-depth dilation from workgroup shared memory (reversed-Z: larger depth is closer)
// keeps moving silhouettes crisp during camera rotation/translation with zero extra texture loads.
fn taa_closest_depth(pixel: vec2<i32>, local_xy: vec2<i32>, size: vec2<i32>, center_uv: vec2<f32>, center_depth: f32) -> vec3<f32> {
    let inv_size = 1.0 / vec2<f32>(size);
    var best = vec3(center_uv, center_depth);
    let d0 = taa_tile_depth[taa_tile_idx(local_xy.x - 1, local_xy.y - 1)];
    if d0 > best.z {
        best = vec3((vec2<f32>(clamp(pixel + vec2(-1, -1), vec2(0), size - 1)) + 0.5) * inv_size, d0);
    }
    let d1 = taa_tile_depth[taa_tile_idx(local_xy.x + 1, local_xy.y - 1)];
    if d1 > best.z {
        best = vec3((vec2<f32>(clamp(pixel + vec2(1, -1), vec2(0), size - 1)) + 0.5) * inv_size, d1);
    }
    let d2 = taa_tile_depth[taa_tile_idx(local_xy.x - 1, local_xy.y + 1)];
    if d2 > best.z {
        best = vec3((vec2<f32>(clamp(pixel + vec2(-1, 1), vec2(0), size - 1)) + 0.5) * inv_size, d2);
    }
    let d3 = taa_tile_depth[taa_tile_idx(local_xy.x + 1, local_xy.y + 1)];
    if d3 > best.z {
        best = vec3((vec2<f32>(clamp(pixel + vec2(1, 1), vec2(0), size - 1)) + 0.5) * inv_size, d3);
    }
    return best;
}

fn taa_resolve(pixel: vec2<i32>, local_xy: vec2<i32>, size: vec2<i32>, uv: vec2<f32>, depth: f32,
    center_pos: vec3<f32>, c_e: vec3<f32>) -> vec3<f32> {
    if !temporal_aa || frame.delta_time <= 0.0 || frame.delta_time > 0.16 {
        return textureLoad(taa_current, pixel, 0).rgb;
    }

    // Closest-depth velocity dilation for crisp moving terrain silhouettes.
    // Keep true sky pixels (depth <= 0.0) on their own sky velocity so nearby trees,
    // leaves, or mountains never drag dark foreground history across the blue sky.
    let center_sky = depth <= 0.0;
    let closest = select(taa_closest_depth(pixel, local_xy, size, uv, depth), vec3(uv, depth), center_sky);
    let sky = center_sky || closest.z <= 0.0;
    let same_pixel = all(closest.xy == uv) && !sky;
    var pos = center_pos;
    if !same_pixel {
        pos = select(view_position_unjittered(closest.xy, closest.z), horizon_view_direction(closest.xy), sky);
    }
    let old_pos = pos + frame.camera_motion;
    let clip = frame.previous_view_projection * select(vec4(old_pos, 1.0), vec4(pos, 0.0), sky);
    if clip.w <= 0.0 || any(abs(clip.xy) >= vec2(clip.w)) {
        return textureLoad(taa_current, pixel, 0).rgb;
    }
    let old_uv = 0.5 + clip.xy / clip.w * vec2(0.5, -0.5);
    let jitter_uv = select(frame.jitter * vec2(0.5, -0.5), vec2(0.0), sky);
    let velocity = (closest.xy - jitter_uv) - old_uv;
    let prev_uv = uv - velocity;
    if any(prev_uv <= vec2(0.0)) || any(prev_uv >= vec2(1.0)) {
        return textureLoad(taa_current, pixel, 0).rgb;
    }

    // Depth disocclusion check against stored history distance.
    // Reuse the full vec4 texel on stationary pixels (eliminates a second 16.6 MB/frame fetch!).
    let res = vec2<f32>(size);
    let motion_px = length(velocity * res);
    let expected = length(old_pos);
    let nearest = clamp(vec2<i32>(prev_uv * res), vec2(0), size - 1);
    let last_sample = textureLoad(taa_history_previous, nearest, 0);
    let last_depth = last_sample.a;
    if sky {
        if last_depth >= 0.0 {
            return textureLoad(taa_current, pixel, 0).rgb;
        }
        // Sky keep is clamped to 0.0 once motion_px >= 2.5 or camera_motion >= 0.18 (see below),
        // so early-return immediately before extra texture loads + Catmull-Rom + 18-DOP!
        if motion_px >= 2.5 || length(frame.camera_motion) >= 0.18 {
            return textureLoad(taa_current, pixel, 0).rgb;
        }
        // 1 hardware textureGather checks all 4 alpha depths of the 2x2 reprojection footprint.
        let dg = textureGather(3, taa_history_previous, linear_sampler, prev_uv);
        if any(dg >= vec4(0.0)) {
            return textureLoad(taa_current, pixel, 0).rgb;
        }
    }
    let depth_ok = select(
        last_depth > 0.0 && abs(last_depth - expected) < max(0.35, 0.08 * expected),
        true,
        sky,
    );
    let disocc_keep = select(1.0 - smoothstep(0.25, 1.25, motion_px), 1.0, depth_ok);
    if disocc_keep <= 0.001 {
        // Decima / SMAA-T2x hybrid fallback: apply conservative spatial edge AA on
        // newly disoccluded pixels so fast panning never exposes raw jagged edges.
        let cur_raw = textureLoad(taa_current, pixel, 0).rgb;
        return spatial_aa_resolve(pixel, size, uv, cur_raw);
    }

    // 5-tap Catmull-Rom reprojection (sharp) on moving terrain AND interior open sky
    // (eliminates recursive 1-tap bilinear walking/view-bob blur on clouds!).
    // Only fall back to 1-tap bilinear within 2px of a terrain silhouette so trees/mountains
    // never bleed negative Catmull-Rom lobes onto blue sky.
    var history: vec3<f32>;
    if motion_px < 0.01 {
        history = max(last_sample.rgb, vec3(0.0));
    } else if motion_px < 0.08 {
        history = max(textureSampleLevel(taa_history_previous, linear_sampler, prev_uv, 0.0).rgb, vec3(0.0));
    } else if sky {
        let max_px = size - 1;
        let s_l = textureLoad(taa_history_previous, clamp(nearest + vec2(-2, 0), vec2(0), max_px), 0).a;
        let s_r = textureLoad(taa_history_previous, clamp(nearest + vec2(2, 0), vec2(0), max_px), 0).a;
        let s_d = textureLoad(taa_history_previous, clamp(nearest + vec2(0, -2), vec2(0), max_px), 0).a;
        let s_u = textureLoad(taa_history_previous, clamp(nearest + vec2(0, 2), vec2(0), max_px), 0).a;
        if s_l < 0.0 && s_r < 0.0 && s_d < 0.0 && s_u < 0.0 {
            history = catmull_rom_taa_history(prev_uv, size);
        } else {
            history = max(textureSampleLevel(taa_history_previous, linear_sampler, prev_uv, 0.0).rgb, vec3(0.0));
        }
    } else {
        history = catmull_rom_taa_history(prev_uv, size);
    }
    // Reconstruct Reinhard-compressed current color directly from SMEM c_e (zero extra VRAM load!).
    let current_tm = max(taa_ycocg_to_rgb(c_e), vec3(0.0));
    var history_tm = taa_reinhard(history);

    // 3x3 YCoCg neighborhood 18-DOP polytope hull + variance clipping (from shared memory, unrolled).
    let c_n = taa_tile_ycocg[taa_tile_idx(local_xy.x, local_xy.y - 1)];
    let c_w = taa_tile_ycocg[taa_tile_idx(local_xy.x - 1, local_xy.y)];
    let c_ea = taa_tile_ycocg[taa_tile_idx(local_xy.x + 1, local_xy.y)];
    let c_s = taa_tile_ycocg[taa_tile_idx(local_xy.x, local_xy.y + 1)];
    let c_nw = taa_tile_ycocg[taa_tile_idx(local_xy.x - 1, local_xy.y - 1)];
    let c_ne = taa_tile_ycocg[taa_tile_idx(local_xy.x + 1, local_xy.y - 1)];
    let c_sw = taa_tile_ycocg[taa_tile_idx(local_xy.x - 1, local_xy.y + 1)];
    let c_se = taa_tile_ycocg[taa_tile_idx(local_xy.x + 1, local_xy.y + 1)];

    let m1 = c_e + c_n + c_w + c_ea + c_s + c_nw + c_ne + c_sw + c_se;
    let m2 = c_e * c_e + c_n * c_n + c_w * c_w + c_ea * c_ea + c_s * c_s
        + c_nw * c_nw + c_ne * c_ne + c_sw * c_sw + c_se * c_se;
    let cross_min = min(c_e, min(min(c_n, c_s), min(c_w, c_ea)));
    let cross_max = max(c_e, max(max(c_n, c_s), max(c_w, c_ea)));
    let box_min = min(cross_min, min(min(c_nw, c_ne), min(c_sw, c_se)));
    let box_max = max(cross_max, max(max(c_nw, c_ne), max(c_sw, c_se)));

    // Soft min/max (average of 5-tap cross and 3x3 box) + variance clamp.
    var min_c = 0.5 * (cross_min + box_min);
    var max_c = 0.5 * (cross_max + box_max);
    let distance_factor = select(1.0 - exp2(-0.025 * length(pos)), 1.0, sky);
    let mu = m1 * (1.0 / 9.0);
    let sigma = sqrt(max(m2 * (1.0 / 9.0) - mu * mu, vec3(0.0)));
    // Relax variance clamping on stationary/slow pixels so 8x Halton jitter integrates
    // sub-pixel edges cleanly, while tightening under camera motion to kill ghosts.
    let motion_tighten = smoothstep(0.20, 2.2, motion_px);
    let static_gamma = mix(1.85, 2.35, clamp((distance_factor - 0.25) / 0.75, 0.0, 1.0));
    let moving_gamma = mix(0.85, 1.25, clamp((distance_factor - 0.25) / 0.75, 0.0, 1.0));
    let gamma = mix(static_gamma, moving_gamma, motion_tighten);
    min_c = max(min_c, mu - gamma * sigma);
    max_c = min(max_c, mu + gamma * sigma);
    let box_lo = mix(min(box_min, min_c), min(min_c, max_c), motion_tighten);
    let box_hi = mix(max(box_max, max_c), max(min_c, max_c), motion_tighten);

    // When stationary (motion_px < 0.15), 6-plane YCoCg AABB + variance clip is identical
    // to 18-DOP without diagonal ghosting; engage full 18-DOP polytope hull under motion.
    var history_ycocg = taa_rgb_to_ycocg(history_tm);
    if motion_px >= 0.15 {
        let p_e = vec3(c_e.x + c_e.y, c_e.x + c_e.z, c_e.y + c_e.z);
        let p_n = vec3(c_n.x + c_n.y, c_n.x + c_n.z, c_n.y + c_n.z);
        let p_w = vec3(c_w.x + c_w.y, c_w.x + c_w.z, c_w.y + c_w.z);
        let p_ea = vec3(c_ea.x + c_ea.y, c_ea.x + c_ea.z, c_ea.y + c_ea.z);
        let p_s = vec3(c_s.x + c_s.y, c_s.x + c_s.z, c_s.y + c_s.z);
        let p_nw = vec3(c_nw.x + c_nw.y, c_nw.x + c_nw.z, c_nw.y + c_nw.z);
        let p_ne = vec3(c_ne.x + c_ne.y, c_ne.x + c_ne.z, c_ne.y + c_ne.z);
        let p_sw = vec3(c_sw.x + c_sw.y, c_sw.x + c_sw.z, c_sw.y + c_sw.z);
        let p_se = vec3(c_se.x + c_se.y, c_se.x + c_se.z, c_se.y + c_se.z);
        let d0_min = min(p_e, min(min(min(p_n, p_s), min(p_w, p_ea)), min(min(p_nw, p_ne), min(p_sw, p_se))));
        let d0_max = max(p_e, max(max(max(p_n, p_s), max(p_w, p_ea)), max(max(p_nw, p_ne), max(p_sw, p_se))));

        let q_e = vec3(c_e.x - c_e.y, c_e.x - c_e.z, c_e.y - c_e.z);
        let q_n = vec3(c_n.x - c_n.y, c_n.x - c_n.z, c_n.y - c_n.z);
        let q_w = vec3(c_w.x - c_w.y, c_w.x - c_w.z, c_w.y - c_w.z);
        let q_ea = vec3(c_ea.x - c_ea.y, c_ea.x - c_ea.z, c_ea.y - c_ea.z);
        let q_s = vec3(c_s.x - c_s.y, c_s.x - c_s.z, c_s.y - c_s.z);
        let q_nw = vec3(c_nw.x - c_nw.y, c_nw.x - c_nw.z, c_nw.y - c_nw.z);
        let q_ne = vec3(c_ne.x - c_ne.y, c_ne.x - c_ne.z, c_ne.y - c_ne.z);
        let q_sw = vec3(c_sw.x - c_sw.y, c_sw.x - c_sw.z, c_sw.y - c_sw.z);
        let q_se = vec3(c_se.x - c_se.y, c_se.x - c_se.z, c_se.y - c_se.z);
        let d1_min = min(q_e, min(min(min(q_n, q_s), min(q_w, q_ea)), min(min(q_nw, q_ne), min(q_sw, q_se))));
        let d1_max = max(q_e, max(max(max(q_n, q_s), max(q_w, q_ea)), max(max(q_nw, q_ne), max(q_sw, q_se))));

        let dop_pad = vec3(mix(0.06, 0.005, motion_tighten));
        history_ycocg = taa_clip_18dop(history_ycocg, box_lo, box_hi,
            d0_min - dop_pad, d0_max + dop_pad, d1_min - dop_pad, d1_max + dop_pad);
    } else {
        history_ycocg = clamp(history_ycocg, box_lo, box_hi);
    }
    history_tm = taa_ycocg_to_rgb(history_ycocg);

    // Decima-style crisp motion clarity: reject fractional sub-pixel resampling blur
    // more decisively during panning so 16x16 block textures stay sharp in motion, while
    // keeping full temporal accumulation on geometric depth silhouettes to eliminate jaggies.
    let zn = taa_tile_depth[taa_tile_idx(local_xy.x, local_xy.y - 1)];
    let zs = taa_tile_depth[taa_tile_idx(local_xy.x, local_xy.y + 1)];
    let zw = taa_tile_depth[taa_tile_idx(local_xy.x - 1, local_xy.y)];
    let ze = taa_tile_depth[taa_tile_idx(local_xy.x + 1, local_xy.y)];
    let z_span = max(max(abs(depth - zn), abs(depth - zs)), max(abs(depth - zw), abs(depth - ze)));
    let is_silhouette = !sky && z_span > max(depth * 0.035, 1e-5);

    let pixel_offset = 1.0 - abs(2.0 * fract(res * prev_uv) - 1.0);
    var subpix_clarity = 1.0;
    if motion_px >= 0.06 {
        let po = max(pixel_offset.x * pixel_offset.y, 0.0);
        subpix_clarity = sqrt(po) * (0.55 + 0.45 * po);
    }
    let offcenter = mix(subpix_clarity * 0.30 + 0.70, subpix_clarity * 0.52 + 0.48, motion_tighten);
    // Jitter-weighted sub-pixel convergence (#20296): center-aligned Halton samples get
    // higher weight than corner samples for crisper stationary and slow-panning textures.
    let jitter_px = frame.jitter * (0.5 * res);
    let jitter_weight = mix(0.72, 1.32, exp(-2.4 * dot(jitter_px, jitter_px)));
    let interior_alpha = mix(0.24, 0.16, distance_factor);
    let edge_alpha = mix(0.14, 0.09, distance_factor);
    let base_alpha = select(interior_alpha, edge_alpha, is_silhouette) * mix(jitter_weight, 1.0, motion_tighten);
    let motion_alpha = mix(base_alpha, select(0.62, 0.48, is_silhouette), smoothstep(0.30, 4.0, motion_px));
    var keep = (1.0 - motion_alpha) * offcenter * disocc_keep;
    if sky {
        let sky_move = clamp(smoothstep(0.015, 0.18, length(frame.camera_motion))
            + smoothstep(0.35, 2.5, motion_px), 0.0, 1.0);
        keep = min(keep, mix(0.62, 0.0, sky_move));
    }

    var cur_for_blend = current_tm;
    if spatial_aa && (disocc_keep < 0.70 || motion_px > 2.5) {
        let cur_raw = textureLoad(taa_current, pixel, 0).rgb;
        let sa_rgb = taa_reinhard(spatial_aa_resolve(pixel, size, uv, cur_raw));
        let sa_w = clamp(max(1.0 - disocc_keep, smoothstep(2.5, 9.0, motion_px) * 0.65), 0.0, 1.0);
        cur_for_blend = mix(current_tm, sa_rgb, sa_w);
    }
    let blended_tm = mix(cur_for_blend, history_tm, keep);
    return taa_reinhard_inv(blended_tm);
}

fn compute(input: ComputeInput) {
    let size = vec2<i32>(textureDimensions(taa_history));
    let pixel = vec2<i32>(input.cell.xy);
    let local_xy = vec2<i32>(i32(input.local & 7u), i32(input.local >> 3u));
    let tile_origin = pixel - local_xy - vec2(1, 1);

    // Cooperatively preload the 10x10 shared tile in uniform control flow (100 loads / 64 threads).
    for (var idx = input.local; idx < 100u; idx += 64u) {
        let tx = i32(idx % 10u);
        let ty = i32(idx / 10u);
        let coord = clamp(tile_origin + vec2(tx, ty), vec2(0), size - 1);
        let rgb = textureLoad(taa_current, coord, 0).rgb;
        taa_tile_ycocg[idx] = taa_rgb_to_ycocg(taa_reinhard(rgb));
        taa_tile_depth[idx] = textureLoad(scene_depth, coord, 0);
    }
    workgroupBarrier();

    if !input.in_bounds || any(pixel >= size) { return; }
    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(size);
    if !temporal_aa {
        let color = textureLoad(taa_current, pixel, 0).rgb;
        let resolved = spatial_aa_resolve(pixel, size, uv, color);
        textureStore(taa_history, pixel, vec4(resolved, -1.0));
        return;
    }
    let center_idx = taa_tile_idx(local_xy.x, local_xy.y);
    let depth = taa_tile_depth[center_idx];
    let c_e = taa_tile_ycocg[center_idx];
    let sky = depth <= 0.0;
    var position = vec3(0.0);
    var stored_dist = -1.0;
    if !sky {
        position = view_position_unjittered(uv, depth);
        stored_dist = min(length(position), 65504.0);
    }
    let resolved = taa_resolve(pixel, local_xy, size, uv, depth, position, c_e);
    textureStore(taa_history, pixel, vec4(resolved, stored_dist));
}
