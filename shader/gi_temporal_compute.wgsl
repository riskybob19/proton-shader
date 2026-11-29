// Half-Resolution Variance-Guided Distant Shadow Temporal Accumulator:
//   - .a = Motion-reprojected, moment/variance-clamped + depth-aware denoised distant shadow
//          consuming contact_visibility.b (keeps near-field <24m contact shadows instant).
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
    let pos = view_position(uv, depth);
    let view_dist = length(pos);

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
    let sh_sigma = sqrt(max(sh_m2 - sh_mu * sh_mu, 0.0));

    // AMD FidelityFX-style variance-guided spatial pre-filter for jittered distant shadows:
    // skips uniform lit/shadowed tiles (sh_sigma <= 0.05), preserves sharp terrain edges via depth weights,
    // and down-weights 0.0 vertical terrace risers when cur_shadow > 0.25 so terraced hillsides never stripe.
    var filtered_sh = cur_shadow;
    if view_dist >= 24.0 && sh_sigma > 0.05 {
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
        filtered_sh = mix(cur_shadow, dark_preserve, smoothstep(0.05, 0.24, sh_sigma) * 0.70);
    }

    let prev_clip = frame.previous_view_projection * vec4(pos + frame.camera_motion, 1.0);
    let valid_proj = prev_clip.w > 0.05 && frame.delta_time > 0.0 && frame.delta_time < 0.20;
    let prev_ndc = prev_clip.xyz / max(prev_clip.w, 1e-5);
    let prev_uv = 0.5 + prev_ndc.xy * vec2(0.5, -0.5);
    let in_bounds = valid_proj && all(prev_uv > vec2(0.002)) && all(prev_uv < vec2(0.998));

    if !in_bounds {
        textureStore(gi_history, cell, pack_u32_vec4(vec4(0.0, 0.0, 0.0, filtered_sh)));
        return;
    }

    // Manual 2x2 bilinear unpack from r32uint gi_history_previous.
    let p_f = prev_uv * vec2<f32>(size) - 0.5;
    let p0 = clamp(vec2<i32>(floor(p_f)), vec2(0), size - 2);
    let pf = clamp(fract(p_f), vec2(0.0), vec2(1.0));
    let h00 = unpack_u32_vec4(textureLoad(gi_history_previous, p0, 0)).a;
    let h10 = unpack_u32_vec4(textureLoad(gi_history_previous, p0 + vec2(1, 0), 0)).a;
    let h01 = unpack_u32_vec4(textureLoad(gi_history_previous, p0 + vec2(0, 1), 0)).a;
    let h11 = unpack_u32_vec4(textureLoad(gi_history_previous, p0 + vec2(1, 1), 0)).a;
    let hist_sh = mix(mix(h00, h10, pf.x), mix(h01, h11, pf.x), pf.y);
    let motion_px = length((uv - prev_uv) * vec2<f32>(size));

    // SVGF moment-guided shadow clamp: keep upper clamp generous when cur_shadow is active
    // so alternating 0.0 vertical terrace risers never drag temporal shadow history down.
    let sh_min = max(max(sh_mu - sh_sigma * 1.35 - 0.02, cur_shadow * 0.78), 0.0);
    let sh_max = min(max(sh_mu + sh_sigma * 1.35 + 0.02, cur_shadow), 1.0);
    let clamped_sh = clamp(hist_sh, sh_min, sh_max);
    // Keep near-field (<24m) contact shadows instant/razor-sharp; accumulate distant shadows smoothly.
    let sh_alpha = select(1.0, mix(0.16, 0.45, clamp(motion_px * 0.16, 0.0, 1.0)), view_dist >= 24.0);
    let out_sh = mix(clamped_sh, filtered_sh, sh_alpha);
    textureStore(gi_history, cell, pack_u32_vec4(vec4(0.0, 0.0, 0.0, out_sh)));
}
