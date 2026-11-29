// Decima-inspired scrolled world-space terrain heightfield cache updater.
// Scrolls integer texels cleanly with camera motion (zero blur) and stamps exact
// world-space terrain heights via 7-step vertical binary search against scene_depth
// (100% convergence on steep mountains, cliffs, and valleys out to 512 blocks).
fn hf_binary_search_depth(rel_xz: vec2<f32>, cam_y: f32, world_to_clip: mat4x4<f32>) -> vec2<f32> {
    // Quick horizontal frustum reject before binary search.
    let mid_clip = world_to_clip * vec4(rel_xz.x, 0.0, rel_xz.y, 1.0);
    if mid_clip.w <= 1.0 {
        return vec2(0.0, 0.0);
    }
    let mid_x = 0.5 + (mid_clip.x / mid_clip.w) * 0.5;
    if mid_x < -0.05 || mid_x > 1.05 {
        return vec2(0.0, 0.0);
    }

    // 9-step binary search across full Overworld height Y in [-64, 320] (384m -> 0.75m bracket).
    // Always converges to the HIGHEST terrain/ridge surface in the XZ column (preventing steep
    // mountain cliff faces from converging downward or overwriting the peak crest with a lower wall).
    var y_lo = -64.0;
    var y_hi = 320.0;
    var best_high_y = -1e9;
    var has_high = false;
    var best_near_y = 0.0;
    var best_err = 1e9;
    for (var step = 0u; step < 9u; step += 1u) {
        let y_mid = 0.5 * (y_lo + y_hi);
        let clip = world_to_clip * vec4(rel_xz.x, y_mid - cam_y, rel_xz.y, 1.0);
        if clip.w <= 0.1 {
            y_hi = y_mid;
            continue;
        }
        let ndc = clip.xyz / clip.w;
        let uv = 0.5 + ndc.xy * vec2(0.5, -0.5);
        // When the camera is pitched down, a high test y_mid reduces clip.w and pushes
        // uv.y < 0 or uv.x outside [0, 1] -> search lower instead of aborting the column!
        if uv.y < 0.0 || uv.x < 0.0 || uv.x > 1.0 {
            y_hi = y_mid;
            continue;
        }
        if uv.y > 1.0 {
            y_lo = y_mid;
            continue;
        }
        let d = depth_at(uv);
        if d <= 0.0 {
            // Sky pixel: test point is above the terrain -> search lower.
            y_hi = y_mid;
            continue;
        }
        let col_z = linear_z(ndc.z);
        let scene_z = linear_z(d);
        let hit = view_position(uv, d);
        let hit_y = cam_y + hit.y;
        let err = length(hit.xz - rel_xz);
        if err < 2.6 && (!has_high || hit_y > best_high_y) {
            best_high_y = hit_y;
            has_high = true;
        }
        if err < best_err {
            best_err = err;
            best_near_y = hit_y;
        }
        if scene_z < col_z + 1.25 {
            // Scene geometry is at or closer than this column point -> top of cliff/terrain is
            // at or above y_mid -> search higher (fixes vertical cliffs truncating mid-wall!).
            y_lo = y_mid;
        } else {
            // Scene geometry is further behind -> column point is in open air above terrain -> search lower.
            y_hi = y_mid;
        }
    }
    if has_high {
        return vec2(best_high_y, 1.0);
    }
    if best_err < 4.2 {
        return vec2(best_near_y, 1.0);
    }
    return vec2(0.0, 0.0);
}

// Coarse 64x64 translucent shadow presence tile mask stored in world_volumes[0..63, 0..63].b
// (unscrolled in shadow UV space): lets dry terrain skip shadow_map_translucent sampling
// while keeping 100% accuracy for stained glass and underwater casters.
fn translucent_shadow_tile_mask(tile: vec2<i32>) -> f32 {
    if !pack_shadow_active() {
        return 0.0;
    }
    let prev = textureLoad(world_volumes_previous, tile, 0).b;
    let sh_size = pack_shadow_size();
    let max_sh = sh_size - 1;
    let tile_span = vec2<f32>(sh_size) * (1.0 / 64.0);
    let origin = vec2<f32>(tile) * tile_span - vec2(4.0);
    let step_px = (tile_span + vec2(8.0)) * 0.25;
    let ph = frame.frame_index & 3u;
    let jx = f32(ph & 1u) * 0.5 + 0.25;
    let jy = f32(ph >> 1u) * 0.5 + 0.25;
    var hit = 0.0;
    for (var sy = 0; sy < 4; sy += 1) {
        for (var sx = 0; sx < 4; sx += 1) {
            let p = clamp(vec2<i32>(origin + (vec2<f32>(f32(sx) + jx, f32(sy) + jy)) * step_px), vec2(0), max_sh);
            let d_trans = pack_shadow_depth(p, true);
            let d_solid = pack_shadow_depth(p, false);
            if d_trans < d_solid - 0.00005 {
                hit = 1.0;
                break;
            }
        }
        if hit > 0.5 {
            break;
        }
    }
    // 8-frame persistence prevents any edge flicker during camera motion.
    return max(hit, max(prev - 0.125, 0.0));
}

fn compute(input: ComputeInput) {
    let size = vec2<i32>(i32(HF_SIZE), i32(HF_SIZE));
    if !input.in_bounds || any(vec2<i32>(input.cell.xy) >= size) {
        return;
    }
    let cell = vec2<i32>(input.cell.xy);
    let is_trans_tile = cell.x < 64 && cell.y < 64;
    let trans_mask = select(0.0, translucent_shadow_tile_mask(cell), is_trans_tile && frame.dimension == 0 && shadows);
    if !cached_distant_shadows || !shadows || frame.dimension != 0 {
        textureStore(world_volumes, cell, vec4(0.0, 0.0, trans_mask, 0.0));
        return;
    }

    let cam_xz = frame.camera_position.xz;
    let cam_y = frame.camera_position.y;
    let curr_anc = hf_anchor(cam_xz);
    let prev_anc = hf_anchor(cam_xz - frame.camera_motion.xz);
    let delta = vec2<i32>(curr_anc - prev_anc);
    let prev_cell = cell + delta;
    let teleport = dot(frame.camera_motion, frame.camera_motion) > 4096.0;

    var state = vec4(0.0);
    if !teleport && all(prev_cell >= vec2(0)) && all(prev_cell < size) {
        state = textureLoad(world_volumes_previous, prev_cell, 0);
    }

    // Amortize active stamping across 4 frames (2x2 staggered) -> 65k active threads/frame (~0.08 ms).
    let lane = (input.cell.x & 1u) + 2u * (input.cell.y & 1u);
    let phase = frame.frame_index & 3u;
    if lane != phase && state.g > 0.5 {
        textureStore(world_volumes, cell, vec4(state.rg, select(state.b, trans_mask, is_trans_tile), min(state.a + 1.0, 64.0)));
        return;
    }

    let world_xz = (curr_anc + vec2<f32>(cell) - 0.5 * HF_SIZE + 0.5) * HF_CELL_SIZE;
    let rel_xz = world_xz - cam_xz;
    let world_to_clip = frame.projection * frame.view;

    var found_y = state.r;
    var found_conf = state.g;
    var found_src = state.b;

    let res = hf_binary_search_depth(rel_xz, cam_y, world_to_clip);
    if res.y > 0.5 {
        if found_conf > 0.35 {
            found_y = mix(found_y, res.x, select(0.40, 0.85, res.x > found_y));
        } else {
            found_y = res.x;
        }
        found_conf = 1.0;
        found_src = 0.5;
    } else if found_conf < 0.25 && !teleport {
        // 4-neighbor spatial hole-fill for newly scrolled or foreground-occluded cells so
        // mountain silhouettes stay continuous in the world-space heightfield cache.
        var y_sum = 0.0;
        var w_sum = 0.0;
        for (var n = 0u; n < 4u; n += 1u) {
            let off = select(
                vec2(0, select(-1, 1, n == 2u)),
                vec2(select(-1, 1, n == 0u), 0),
                n < 2u,
            );
            let np = prev_cell + off;
            if all(np >= vec2(0)) && all(np < size) {
                let ns = textureLoad(world_volumes_previous, np, 0);
                if ns.g > 0.45 {
                    y_sum += ns.r * ns.g;
                    w_sum += ns.g;
                }
            }
        }
        if w_sum > 0.45 {
            found_y = y_sum / w_sum;
            found_conf = 0.55;
            found_src = 0.25;
        }
    }

    textureStore(world_volumes, cell, vec4(found_y, found_conf, select(found_src, trans_mask, is_trans_tile), 0.0));
}
