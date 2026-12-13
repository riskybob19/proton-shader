// Half-Resolution 4-Channel SVGF Distant Shadow Temporal Accumulator (uses all 32 bits of gi_history):
//   - .r = Encoded log2 linear distance (0..1023m) for depth-weighted 2x2 disocclusion rejection
//   - .g = Accumulated sample confidence (1..16 frames) for instant disocclusion + 14-frame stability
//   - .b = Temporally accumulated variance (SVGF) for crisp converged edges & smooth penumbras
//   - .a = Motion-reprojected, moment/variance-clamped + depth-aware denoised distant shadow
fn gi_encode_dist(dist: f32) -> f32 {
    return clamp(log2(max(dist, 0.0) + 1.0) * 0.1, 0.0, 1.0);
}

fn compute(input: ComputeInput) {
    let size = vec2<i32>(textureDimensions(gi_history));
    let cell = vec2<i32>(input.cell.xy);
    if !input.in_bounds || any(cell >= size) {
        return;
    }
    if frame.dimension != 0 {
        textureStore(gi_history, cell, vec4<u32>(0u));
        return;
    }

    let inv_size = 1.0 / vec2<f32>(size);
    let uv = (vec2<f32>(cell) + 0.5) * inv_size;
    let depth = depth_at(uv);
    if depth <= 0.0 {
        textureStore(gi_history, cell, vec4<u32>(0u));
        return;
    }

    let cur_shadow = textureLoad(contact_visibility, cell, 0).b;
    let pos = view_position_unjittered(uv, depth);
    let view_dist = length(pos);
    let enc_dist = gi_encode_dist(view_dist);

    let cell_l = clamp(cell + vec2(-1, 0), vec2(0), size - 1);
    let cell_r = clamp(cell + vec2(1, 0), vec2(0), size - 1);
    let cell_d = clamp(cell + vec2(0, -1), vec2(0), size - 1);
    let cell_u = clamp(cell + vec2(0, 1), vec2(0), size - 1);
    let sl = textureLoad(contact_visibility, cell_l, 0).b;
    let sr = textureLoad(contact_visibility, cell_r, 0).b;
    let sd = textureLoad(contact_visibility, cell_d, 0).b;
    let su = textureLoad(contact_visibility, cell_u, 0).b;
    let sh_mu = (cur_shadow + sl + sr + sd + su) * 0.2;
    let sh_m2 = (cur_shadow * cur_shadow + sl * sl + sr * sr + sd * sd + su * su) * 0.2;
    let sh_var = max(sh_m2 - sh_mu * sh_mu, 0.0);
    let sh_sigma = sqrt(sh_var);

    // AMD FidelityFX-style variance-guided spatial pre-filter for jittered distant shadows:
    // skips uniform lit/shadowed tiles (sh_sigma <= 0.04), preserves sharp terrain edges via depth weights,
    // and down-weights 0.0 vertical terrace risers when cur_shadow > 0.25 so terraced hillsides never stripe.
    var filtered_sh = cur_shadow;
    if view_dist >= 24.0 && sh_sigma > 0.04 {
        let dl = depth_at((vec2<f32>(cell_l) + 0.5) * inv_size);
        let dr = depth_at((vec2<f32>(cell_r) + 0.5) * inv_size);
        let dd = depth_at((vec2<f32>(cell_d) + 0.5) * inv_size);
        let du = depth_at((vec2<f32>(cell_u) + 0.5) * inv_size);
        let tol = max(depth * 0.08, 1e-6);
        let riser_guard = step(0.25, cur_shadow);
        let wl = (1.0 - smoothstep(0.0, tol, abs(dl - depth))) * mix(1.0, step(0.05, sl), riser_guard * 0.85);
        let wr = (1.0 - smoothstep(0.0, tol, abs(dr - depth))) * mix(1.0, step(0.05, sr), riser_guard * 0.85);
        let wd = (1.0 - smoothstep(0.0, tol, abs(dd - depth))) * mix(1.0, step(0.05, sd), riser_guard * 0.85);
        let wu = (1.0 - smoothstep(0.0, tol, abs(du - depth))) * mix(1.0, step(0.05, su), riser_guard * 0.85);
        let w_tot = 1.2 + wl + wr + wd + wu;
        let spatial_avg = (cur_shadow * 1.2 + sl * wl + sr * wr + sd * wd + su * wu) / w_tot;
        let dark_preserve = max(spatial_avg, cur_shadow * 0.90);
        filtered_sh = mix(cur_shadow, dark_preserve, smoothstep(0.04, 0.22, sh_sigma) * 0.72);
    }

    let old_pos = pos + frame.camera_motion;
    let prev_clip = frame.previous_view_projection * vec4(old_pos, 1.0);
    let valid_proj = prev_clip.w > 0.05 && frame.delta_time > 0.0 && frame.delta_time < 0.20;
    let prev_ndc = prev_clip.xyz / max(prev_clip.w, 1e-5);
    let old_uv = 0.5 + prev_ndc.xy * vec2(0.5, -0.5);
    let velocity = (uv - frame.jitter * vec2(0.5, -0.5)) - old_uv;
    let prev_uv = uv - velocity;
    let in_bounds = valid_proj && all(prev_uv > vec2(0.002)) && all(prev_uv < vec2(0.998));

    if !in_bounds || view_dist < 24.0 {
        textureStore(gi_history, cell, pack_u32_vec4(vec4(enc_dist, 1.0 / 16.0, clamp(sh_var * 4.0, 0.0, 1.0), filtered_sh)));
        return;
    }

    // Depth-weighted 2x2 bilateral reprojection from r32uint gi_history_previous:
    // rejects foreground/background silhouette mismatches via .r (encoded log2 distance).
    let expected_enc = gi_encode_dist(length(old_pos));
    let p_f = prev_uv * vec2<f32>(size) - 0.5;
    let p0 = clamp(vec2<i32>(floor(p_f)), vec2(0), size - 2);
    let pf = clamp(fract(p_f), vec2(0.0), vec2(1.0));

    var hist_sh = 0.0;
    var hist_conf = 0.0;
    var hist_var = 0.0;
    var w_sum = 0.0;
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let off = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
        let bw = select(1.0 - pf.x, pf.x, off.x == 1) * select(1.0 - pf.y, pf.y, off.y == 1);
        let h = unpack_u32_vec4(textureLoad(gi_history_previous, p0 + off, 0));
        // Stored .r == 0.0 indicates sky/invalid history.
        if h.r > 0.001 {
            let dw = 1.0 - smoothstep(0.015, 0.065, abs(h.r - expected_enc));
            let w = bw * dw;
            if w > 0.0001 {
                hist_sh += h.a * w;
                hist_conf += h.g * w;
                hist_var += h.b * w;
                w_sum += w;
            }
        }
    }

    if w_sum <= 0.05 {
        // Clean disocclusion: reset confidence to 1 frame (instant response, zero ghosting).
        textureStore(gi_history, cell, pack_u32_vec4(vec4(enc_dist, 1.0 / 16.0, clamp(sh_var * 4.0, 0.0, 1.0), filtered_sh)));
        return;
    }

    let inv_w = 1.0 / w_sum;
    hist_sh *= inv_w;
    hist_conf *= inv_w;
    hist_var = (hist_var * inv_w) * 0.25;
    let motion_px = length((uv - prev_uv) * vec2<f32>(size));

    // Confidence-driven SVGF accumulation: ramps smoothly from 1.0 (disoccluded) down to 0.07
    // (~14 frames) on converged hills, while capping confidence under fast panning to avoid lag.
    let motion_cap = mix(16.0, 5.0, smoothstep(1.2, 6.0, motion_px));
    let new_frames = min(hist_conf * 16.0 + 1.0, motion_cap);
    let sh_alpha = max(1.0 / max(new_frames, 1.0), 0.07);

    // SVGF moment-guided shadow clamp: combines current 5-tap sigma with temporal variance
    // so converged distant shadow edges stay crisp while jittered penumbras never boil.
    let eff_sigma = max(sh_sigma, sqrt(max(hist_var, 0.0)) * 0.85);
    let sh_min = max(max(sh_mu - eff_sigma * 1.35 - 0.02, cur_shadow * 0.78), 0.0);
    let sh_max = min(max(sh_mu + eff_sigma * 1.35 + 0.02, cur_shadow), 1.0);
    let clamped_sh = clamp(hist_sh, sh_min, sh_max);
    let out_sh = mix(clamped_sh, filtered_sh, sh_alpha);
    let diff = out_sh - clamped_sh;
    let out_var = mix(hist_var, max(sh_var, diff * diff), max(sh_alpha, 0.15));

    textureStore(gi_history, cell, pack_u32_vec4(vec4(enc_dist, new_frames * (1.0 / 16.0), clamp(out_var * 4.0, 0.0, 1.0), out_sh)));
}
