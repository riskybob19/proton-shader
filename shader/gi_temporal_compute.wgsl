// Unified Half-Resolution Voxel-Strict A-Trous GI Denoiser + SVGF Temporal GI +
// Variance-Guided Distant Shadow Accumulator:
//   - Fuses the diagonal step=2 A-Trous GI filter directly into a 10x10 workgroup shared-memory
//     tile (1.2 KiB SMEM), eliminating the separate gi_denoise_1 fragment pass and indirect_gi
//     post target (-0.25 post-target units, zero VRAM round-trip!).
//   - .rgb = Motion-reprojected, 5-tap variance-clamped 3-layer Hybrid Voxel GI
//   - .a   = Motion-reprojected, moment/variance-clamped + depth-aware denoised distant shadow

var<workgroup> gi_tile: array<vec3<f32>, 100>;

fn gi_tile_idx(lx: i32, ly: i32) -> i32 {
    return (ly + 1) * 10 + (lx + 1);
}

// Voxel-Normal-Strict 5-Tap Diagonal A-Trous Wavelet GI Filter (step = 2) reading indirect_gi_raw.
fn gi_atrous_cell(center_cell: vec2<i32>, gi_size: vec2<i32>, full_size_f: vec2<f32>,
    full_size_i: vec2<i32>, inv_full: vec2<f32>, inv_gi: vec2<f32>) -> vec3<f32> {
    let full_center = clamp(vec2<i32>((vec2<f32>(center_cell) + 0.5) * inv_gi * full_size_f), vec2(0), full_size_i - 1);
    let depth_c = textureLoad(scene_depth, full_center, 0);
    if depth_c <= 0.0 {
        return vec3(0.0);
    }
    let surf_c = surface_at(full_center);
    if !surf_c.present {
        return vec3(0.0);
    }
    let pos_c = view_position((vec2<f32>(full_center) + 0.5) * inv_full, depth_c);
    let center_dist = length(pos_c);
    if center_dist >= 96.0 {
        return vec3(0.0);
    }
    let inv_z_tol = 1.0 / max(0.38, 0.065 * center_dist);

    let center_sample = textureLoad(indirect_gi_raw, center_cell, 0).rgb;
    var accum = center_sample * 0.28;
    var w_sum = 0.28;

    var offsets = array<vec2<i32>, 4>(vec2(-2, -2), vec2(2, -2), vec2(-2, 2), vec2(2, 2));
    for (var i = 0u; i < 4u; i += 1u) {
        let tap_cell = clamp(center_cell + offsets[i], vec2(0), gi_size - 1);
        let tap_full = clamp(vec2<i32>((vec2<f32>(tap_cell) + 0.5) * inv_gi * full_size_f), vec2(0), full_size_i - 1);
        let tap_depth = textureLoad(scene_depth, tap_full, 0);
        if tap_depth <= 0.0 {
            continue;
        }
        let surf_t = surface_at(tap_full);
        if !surf_t.present {
            continue;
        }
        // Strict voxel normal stop (pow 16 kills any leak across 90-degree block corners).
        let ndot = max(dot(surf_c.normal, surf_t.normal), 0.0);
        if ndot < 0.75 {
            continue;
        }
        let pos_t = view_position((vec2<f32>(tap_full) + 0.5) * inv_full, tap_depth);
        let tap_dist = length(pos_t);
        let dz = abs(tap_dist - center_dist);
        let w_z = exp(-dz * inv_z_tol);
        if w_z <= 0.02 {
            continue;
        }
        let n2 = ndot * ndot;
        let n4 = n2 * n2;
        let w_n = n4 * n4 * n4 * n4;

        // Coplanar plane-distance stop (kills light leaks across 1-block steps/thin walls).
        let plane_dist = abs(dot(surf_c.normal, pos_t - pos_c));
        let w_p = exp(-plane_dist * 6.5);

        let tap = textureLoad(indirect_gi_raw, tap_cell, 0).rgb;
        let w = 0.18 * w_z * w_n * w_p;
        accum += tap * w;
        w_sum += w;
    }
    return max(accum / max(w_sum, 1e-4), vec3(0.0));
}

fn compute(input: ComputeInput) {
    let size = vec2<i32>(textureDimensions(gi_history));
    let cell = vec2<i32>(input.cell.xy);
    let local_xy = vec2<i32>(i32(input.local & 7u), i32(input.local >> 3u));
    let gi_enabled = (ssilvb_gi || gi_rsm_bounce) && frame.dimension == 0;

    // Uniform workgroup path: cooperatively denoise the 10x10 GI tile into shared memory
    // (completely skipped at zero cost when GI is disabled!).
    if gi_enabled {
        let tile_origin = cell - local_xy - vec2(1, 1);
        let full_size_f = vec2<f32>(textureDimensions(scene_depth));
        let full_size_i = vec2<i32>(full_size_f);
        let inv_full = 1.0 / full_size_f;
        let inv_gi = 1.0 / vec2<f32>(size);
        for (var idx = input.local; idx < 100u; idx += 64u) {
            let tx = i32(idx % 10u);
            let ty = i32(idx / 10u);
            let coord = clamp(tile_origin + vec2(tx, ty), vec2(0), size - 1);
            gi_tile[idx] = gi_atrous_cell(coord, size, full_size_f, full_size_i, inv_full, inv_gi);
        }
    }
    workgroupBarrier();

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

    let cur_ao = textureLoad(contact_visibility, cell, 0);
    let cur_shadow = cur_ao.b;
    let pos = view_position(uv, depth);
    let view_dist = length(pos);

    var c0 = vec3(0.0);
    var mu = vec3(0.0);
    var sigma = vec3(0.0);
    if gi_enabled {
        c0 = gi_tile[gi_tile_idx(local_xy.x, local_xy.y)];
        let cl = gi_tile[gi_tile_idx(local_xy.x - 1, local_xy.y)];
        let cr = gi_tile[gi_tile_idx(local_xy.x + 1, local_xy.y)];
        let cd = gi_tile[gi_tile_idx(local_xy.x, local_xy.y - 1)];
        let cu = gi_tile[gi_tile_idx(local_xy.x, local_xy.y + 1)];
        mu = (c0 + cl + cr + cd + cu) * 0.2;
        let m2 = (c0 * c0 + cl * cl + cr * cr + cd * cd + cu * cu) * 0.2;
        sigma = sqrt(max(m2 - mu * mu, vec3(0.0)));
    }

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
    if view_dist >= 88.0 && sh_sigma > 0.05 {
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
        textureStore(gi_history, cell, pack_u32_vec4(vec4(pack_hdr8(c0), filtered_sh)));
        return;
    }

    // Manual 2x2 bilinear unpack from r32uint gi_history_previous.
    let p_f = prev_uv * vec2<f32>(size) - 0.5;
    let p0 = clamp(vec2<i32>(floor(p_f)), vec2(0), size - 2);
    let pf = clamp(fract(p_f), vec2(0.0), vec2(1.0));
    let h00 = unpack_u32_vec4(textureLoad(gi_history_previous, p0, 0));
    let h10 = unpack_u32_vec4(textureLoad(gi_history_previous, p0 + vec2(1, 0), 0));
    let h01 = unpack_u32_vec4(textureLoad(gi_history_previous, p0 + vec2(0, 1), 0));
    let h11 = unpack_u32_vec4(textureLoad(gi_history_previous, p0 + vec2(1, 1), 0));
    let hist = mix(mix(h00, h10, pf.x), mix(h01, h11, pf.x), pf.y);
    let motion_px = length((uv - prev_uv) * vec2<f32>(size));

    var packed_gi = vec3(0.0);
    if gi_enabled {
        let gi_gamma = mix(2.25, 1.35, clamp(motion_px * 0.25, 0.0, 1.0));
        let gi_min = max(mu - sigma * gi_gamma, vec3(0.0));
        let gi_max = mu + sigma * gi_gamma + vec3(0.025);
        let eff_hist = unpack_hdr8(hist.rgb);
        let clamped_gi = clamp(eff_hist, gi_min, gi_max);
        let gi_alpha = mix(0.14, 0.42, clamp(motion_px * 0.18, 0.0, 1.0));
        let out_gi = mix(clamped_gi, c0, gi_alpha);
        let q_ign = fract(52.9829189 * fract(dot(vec2<f32>(cell), vec2(0.06711056, 0.00583715)))
            + f32(frame.frame_index & 15u) * 0.61803399);
        let q_dither = (q_ign - 0.5) * (1.0 / 255.0);
        packed_gi = select(vec3(0.0), pack_hdr8(out_gi) + vec3(q_dither), max(out_gi.r, max(out_gi.g, out_gi.b)) > 1e-5);
    }

    // SVGF moment-guided shadow clamp: keep upper clamp generous when cur_shadow is active
    // so alternating 0.0 vertical terrace risers never drag temporal shadow history down.
    let sh_min = max(max(sh_mu - sh_sigma * 1.35 - 0.02, cur_shadow * 0.78), 0.0);
    let sh_max = min(max(sh_mu + sh_sigma * 1.35 + 0.02, cur_shadow), 1.0);
    let clamped_sh = clamp(hist.a, sh_min, sh_max);
    // Keep near-field (<24m) contact shadows instant/razor-sharp; accumulate distant shadows smoothly.
    let sh_alpha = select(1.0, mix(0.16, 0.45, clamp(motion_px * 0.16, 0.0, 1.0)), view_dist >= 24.0);
    let out_sh = mix(clamped_sh, filtered_sh, sh_alpha);
    textureStore(gi_history, cell, pack_u32_vec4(vec4(packed_gi, out_sh)));
}
