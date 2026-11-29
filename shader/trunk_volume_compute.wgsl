// Scrolled 128x32x128 3D world-space trunk-proximity volume updater.
// Packed into world_volumes rows y = 512..767 (512x256 rgba16float, 4 Y slices/texel).
// Seeds 1.0 on G-buffer log blocks, clears removed logs seen as open air, projects an
// asymmetric upward trunk spine (~4 blocks) into occluded tree crowns above visible trunks,
// and runs an 18-neighbor linear Euclidean radial falloff (~3.3 blocks horizontally).
fn compute(input: ComputeInput) {
    let cell = vec2<i32>(input.cell.xy);
    if !input.in_bounds || cell.x >= 512 || cell.y >= 256 {
        return;
    }
    let dst = vec2<i32>(cell.x, TRUNK_VOL_Y_OFF + cell.y);
    if trunk_leaf_density <= 0.001 || frame.dimension != 0 {
        textureStore(world_volumes, dst, vec4(0.0));
        return;
    }

    let cx_u = u32(cell.x);
    let cy_u = u32(cell.y);
    let tile_col = i32(cx_u >> 7u);
    let vx = i32(cx_u & 127u);
    let tile_row = i32(cy_u >> 7u);
    let vz = i32(cy_u & 127u);
    let tile_y = tile_col + tile_row * 4;
    let vy0 = tile_y * 4;

    let curr_anc = trunk_vol_anchor(frame.camera_position);
    let prev_anc = trunk_vol_anchor(frame.camera_position - frame.camera_motion);
    let delta = curr_anc - prev_anc;
    let teleport = dot(frame.camera_motion, frame.camera_motion) > 4096.0;

    var prev_c = vec4(0.0);
    var prop = vec4(0.0);
    if !teleport {
        let pb = vec3<i32>(vx, vy0, vz) + delta;
        prev_c = trunk_vol_load_y4(world_volumes_previous, pb.x, pb.y, pb.z);
        let p_xm = trunk_vol_load_y4(world_volumes_previous, pb.x - 1, pb.y, pb.z);
        let p_xp = trunk_vol_load_y4(world_volumes_previous, pb.x + 1, pb.y, pb.z);
        let p_zm = trunk_vol_load_y4(world_volumes_previous, pb.x, pb.y, pb.z - 1);
        let p_zp = trunk_vol_load_y4(world_volumes_previous, pb.x, pb.y, pb.z + 1);
        let p_mm = trunk_vol_load_y4(world_volumes_previous, pb.x - 1, pb.y, pb.z - 1);
        let p_pm = trunk_vol_load_y4(world_volumes_previous, pb.x + 1, pb.y, pb.z - 1);
        let p_mp = trunk_vol_load_y4(world_volumes_previous, pb.x - 1, pb.y, pb.z + 1);
        let p_pp = trunk_vol_load_y4(world_volumes_previous, pb.x + 1, pb.y, pb.z + 1);
        let p_below = trunk_vol_load_voxel(world_volumes_previous, vec3(pb.x, pb.y - 1, pb.z));
        let p_above = trunk_vol_load_voxel(world_volumes_previous, vec3(pb.x, pb.y + 4, pb.z));

        // Linear Euclidean distance falloff (reaches 0 at ~3.3 blocks horizontally):
        // guarantees zero stuck ghost halos when a trunk is chopped down.
        // Asymmetric upward trunk-spine continuation: ONLY values > 0.705 (strictly above the
        // max 0.700 of any horizontal side neighbor!) climb gently upward (0.095/blk for 4 blocks)
        // so trunks hidden inside tree crowns still fill out the woody core from 15..60 blocks away.
        const STEP_H: f32 = 0.30;
        const STEP_D: f32 = 0.424;
        const STEP_V: f32 = 0.34;
        const STEP_UP_SPINE: f32 = 0.095;
        const STEP_VD: f32 = 0.453;

        let h_max = max(max(p_xm, p_xp), max(p_zm, p_zp));
        let d_max = max(max(p_mm, p_pm), max(p_mp, p_pp));
        let v_down = vec4(p_below, prev_c.x, prev_c.y, prev_c.z);
        let v_up = vec4(prev_c.y, prev_c.z, prev_c.w, p_above);
        let up_step = select(vec4(STEP_V), vec4(STEP_UP_SPINE), v_down > vec4(0.705));
        let v_prop = max(v_down - up_step, v_up - vec4(STEP_V));
        let vh_down = vec4(0.0, h_max.x, h_max.y, h_max.z);
        let vh_up = vec4(h_max.y, h_max.z, h_max.w, 0.0);
        let vh_max = max(vh_down, vh_up);

        prop = max(
            max(h_max - vec4(STEP_H), d_max - vec4(STEP_D)),
            max(max(v_prop, vh_max - vec4(STEP_VD)), vec4(0.0)),
        );
    }

    let world_to_clip = frame.projection * frame.view;
    let depth_size = vec2<i32>(textureDimensions(scene_depth));
    let depth_f = vec2<f32>(depth_size);
    let inv_depth_f = 1.0 / depth_f;
    // 4-frame temporal sub-voxel jitter lets trunks peeking through small leaf gaps seed cleanly.
    let f_idx = frame.frame_index & 3u;
    let jit_x = select(-0.20, 0.20, (f_idx & 1u) != 0u);
    let jit_z = select(-0.20, 0.20, (f_idx & 2u) != 0u);
    let jit_y = select(-0.18, 0.18, ((f_idx ^ (f_idx >> 1u)) & 1u) != 0u);
    let seed_jit = vec3(jit_x, jit_y, jit_z);

    // Quick horizontal column frustum reject before testing all 4 stacked Y voxels.
    let col_block_xz = vec2<i32>(curr_anc.x + vx - TRUNK_VOL_HALF_XZ, curr_anc.z + vz - TRUNK_VOL_HALF_XZ);
    let col_mid_y = f32(curr_anc.y + vy0 + TRUNK_VOL_Y_MIN) + 2.0 - frame.camera_position.y;
    let col_rel = vec3(f32(col_block_xz.x) + 0.5 - frame.camera_position.x, col_mid_y, f32(col_block_xz.y) + 0.5 - frame.camera_position.z);
    let col_clip = world_to_clip * vec4(col_rel, 1.0);
    let col_visible = col_clip.w > -2.5 && abs(col_clip.x) <= max(col_clip.w, 1.0) * 1.35 + 4.0;

    var out_v = vec4(0.0);
    for (var k = 0; k < 4; k += 1) {
        var prev_k = prev_c.a;
        var prop_k = prop.a;
        if k == 0 { prev_k = prev_c.r; prop_k = prop.r; }
        else if k == 1 { prev_k = prev_c.g; prop_k = prop.g; }
        else if k == 2 { prev_k = prev_c.b; prop_k = prop.b; }

        let was_seed = prev_k >= 0.99;
        let is_spine = !was_seed && prop_k > 0.705;
        var val = select(prop_k, 1.0, was_seed);

        if col_visible {
            let world_block = vec3<i32>(col_block_xz.x, curr_anc.y + vy0 + k + TRUNK_VOL_Y_MIN, col_block_xz.y);
            let rel_center = vec3<f32>(world_block) + vec3(0.5) - frame.camera_position;
            // Confirmed seeds & spine voxels test the unjittered block center so open sky above
            // a bare tree stump cancels upward spine continuation cleanly without edge flicker.
            let rel_probe = select(rel_center + seed_jit, rel_center, was_seed || is_spine);
            let clip = world_to_clip * vec4(rel_probe, 1.0);
            if clip.w > 0.25 {
                let uv = 0.5 + (clip.xy / clip.w) * vec2(0.5, -0.5);
                if all(uv > vec2(0.002)) && all(uv < vec2(0.998)) {
                    let tap_texel = clamp(vec2<i32>(uv * depth_f), vec2(0), depth_size - 1);
                    let d = textureLoad(scene_depth, tap_texel, 0);
                    if d > 0.0 {
                        let tap_uv = (vec2<f32>(tap_texel) + 0.5) * inv_depth_f;
                        let hit_rel = view_position(tap_uv, d);
                        let surf = surface_at(tap_texel);
                        if surf.present {
                            let packed = u32(surf.data);
                            let hit_block = vec3<i32>(floor(frame.camera_position + hit_rel - surf.normal * 0.25));
                            if all(hit_block == world_block) {
                                if surface_is_log(packed) {
                                    val = 1.0;
                                } else if (was_seed || is_spine) && !surface_is_foliage(packed) {
                                    val = select(min(prop_k, 0.70), prop_k, was_seed);
                                }
                            } else if was_seed || is_spine {
                                let hit_dist_sq = dot(hit_rel, hit_rel);
                                let vox_dist = length(rel_center) + 0.95;
                                if hit_dist_sq > vox_dist * vox_dist {
                                    // Open air seen right through this voxel -> cancel seed or upward spine.
                                    val = select(min(prop_k, 0.70), prop_k, was_seed);
                                }
                            }
                        }
                    } else if was_seed || is_spine {
                        val = select(min(prop_k, 0.70), prop_k, was_seed);
                    }
                }
            }
        }

        if k == 0 { out_v.r = val; }
        else if k == 1 { out_v.g = val; }
        else if k == 2 { out_v.b = val; }
        else { out_v.a = val; }
    }

    textureStore(world_volumes, dst, out_v);
}
