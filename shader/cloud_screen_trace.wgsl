override full_res_clouds: bool = true;

fn cloud_coverage(world: vec2<f32>) -> f32 {
    return cumulus_coverage(world);
}

// Dense Quarter-Res Cloud Raymarch Trace (Pass 1 of 2):
// Dispatches 1 thread per 2x2 tile (4-frame full convergence at 1080p half-res, auto-falling
// back to 4x4 on >1024x640 buffers) so 100% of GPU warp/wavefront lanes execute Nubis3 +
// JFA-SDF + BSM + Neural MLP in lockstep.
// Also supplies crisp 480x270 screen-space disocclusion fill on frame 0 of fast camera pans.
fn compute(input: ComputeInput) {
    if !input.in_bounds {
        return;
    }
    let tile = vec2<i32>(input.cell.xy);
    if tile.x >= CLOUD_TRACE_MAX_W || tile.y >= CLOUD_TRACE_MAX_H {
        return;
    }

    let full_size = vec2<i32>(textureDimensions(opaque_depth));
    let use_full = use_full_res_clouds(full_res_clouds, full_size);
    let size = select(max(full_size / 2, vec2(1)), full_size, use_full);
    let stride = cloud_trace_stride(size);
    let tile_grid = (size + vec2(stride - 1)) / stride;
    if any(tile >= tile_grid) {
        return;
    }

    let color_px = CLOUD_TRACE_COLOR_ORIGIN + tile;
    let meta_px = CLOUD_TRACE_META_ORIGIN + tile;

    // Fast global early-out for non-Overworld, lava, or genuinely cloudless skies.
    let active_clouds = frame.dimension == 0 && frame.eye_in < 2u && clouds_any_active();
    if !active_clouds {
        textureStore(cloud_aux, color_px, vec4(0.0, 0.0, 0.0, 1.0));
        textureStore(cloud_aux, meta_px, vec4(0.0, 0.0, 0.5, 0.0));
        return;
    }

    let bayer_off = select(
        cloud_bayer4_offset(frame.frame_index & 15u),
        cloud_bayer2_offset(frame.frame_index & 3u),
        stride == 2,
    );
    let pixel = min(tile * stride + bayer_off, size - 1);

    // Match cloud_screen_compute.wgsl's exact opaque_depth load (1:1 in full-res, 2x2 min-depth in 0.5x)
    // so clouds behind translucent glass/ice stay open-sky full resolution.
    var depth: f32;
    if use_full {
        depth = textureLoad(opaque_depth, min(pixel, full_size - 1), 0);
    } else {
        let full_base = min(pixel * 2, full_size - 1);
        let full_hi = min(full_base + vec2(1, 1), full_size - 1);
        let d00 = textureLoad(opaque_depth, full_base, 0);
        let d10 = textureLoad(opaque_depth, vec2(full_hi.x, full_base.y), 0);
        let d01 = textureLoad(opaque_depth, vec2(full_base.x, full_hi.y), 0);
        let d11 = textureLoad(opaque_depth, full_hi, 0);
        depth = min(min(d00, d10), min(d01, d11));
    }

    // 4-channel Spatiotemporal Blue Noise (STBN) advancing cleanly once per tile cycle,
    // paired with a cycle-locked R2 sub-pixel ray offset for temporal super-sampling on cloud rims
    // (avoids 16 % 8 == 0 Halton phase-locking under 4x4 Bayer).
    let stbn_cycle = select(frame.frame_index >> 4u, frame.frame_index >> 2u, stride == 2);
    let r2_phase = f32(stbn_cycle & 63u);
    let sub_px = (vec2(fract(r2_phase * 0.75487767), fract(r2_phase * 0.56984029)) - 0.5) * 0.50;
    let res = vec2<f32>(size);
    let uv = (vec2<f32>(pixel) + 0.5) / res;
    let trace_uv = clamp((vec2<f32>(pixel) + 0.5 + sub_px) / res, vec2(0.0), vec2(1.0));
    let ray = horizon_view_direction(trace_uv);

    let eye_y = frame.camera_position.y;
    let above_clouds = eye_y >= CLOUD_BASE - 8.0;
    var max_dist = 12000.0;
    if depth > 0.0 {
        let terrain_pos = view_position_unjittered(uv, depth);
        let terrain_dist = length(terrain_pos);
        if !above_clouds {
            let end_y = eye_y + ray.y * terrain_dist + terrain_dist * terrain_dist * (0.5 / CLOUD_PLANET_RADIUS);
            if max(eye_y, end_y) < CLOUD_BASE - 0.5 {
                textureStore(cloud_aux, color_px, vec4(0.0, 0.0, 0.0, 1.0));
                textureStore(cloud_aux, meta_px, vec4(0.0, 0.0, 0.5, 0.0));
                return;
            }
        }
        max_dist = min(terrain_dist, 12000.0);
    }

    if !above_clouds && ray.y < -0.075 {
        textureStore(cloud_aux, color_px, vec4(0.0, 0.0, 0.0, 1.0));
        textureStore(cloud_aux, meta_px, vec4(0.0, 0.0, 0.5, select(1.0, 0.5, depth > 0.0)));
        return;
    }

    let shell_full = cloud_shell_full(ray, 12000.0, vec2(CLOUD_BASE, CLOUD_TOP));
    let shell = shell_full.xy;
    let has_shell = shell.y > shell.x;
    if depth > 0.0 {
        if has_shell {
            let near_empty_skin = shell.x <= 0.0 && (shell.y <= 3.0 || (eye_y < CLOUD_BASE + 3.5 && ray.y < -0.04));
            if max_dist <= shell.x + 1.0 || near_empty_skin {
                textureStore(cloud_aux, color_px, vec4(0.0, 0.0, 0.0, 1.0));
                textureStore(cloud_aux, meta_px, vec4(0.0, 0.0, 0.5, 0.0));
                return;
            }
        } else if eye_y + max(ray.y, 0.0) * max_dist < CIRRUS_BASE - 1.0 && eye_y < CIRRUS_BASE {
            textureStore(cloud_aux, color_px, vec4(0.0, 0.0, 0.0, 1.0));
            textureStore(cloud_aux, meta_px, vec4(0.0, 0.0, 0.5, 0.0));
            return;
        }
    }

    let stbn = sample_stbn(pixel, stbn_cycle);
    let base_steps = select(24u, 32u, abs(ray.y) < 0.30);
    let steps = select(base_steps, 10u, depth > 0.0 && ray.y < -0.15);
    let clouds = cloud_layers_stbn(cloud_aux_previous, ray, max_dist, steps, stbn.r, stbn.g);
    let need_beams = depth <= 0.0 && clouds_low_active()
        && (frame.rain > 0.02 || (ray.y < 0.80 && frame.light_direction.y >= 0.055));
    let sunbeams = select(vec3(0.0), cloud_sunbeams(cloud_aux_previous, ray, stbn.b), need_beams);
    let fresh = vec4(max(clouds.color + sunbeams, vec3(0.0)), clamp(clouds.transmittance, 0.0, 1.0));

    // Tag meta.w cleanly: 1.0 = open sky (depth <= 0), 0.5 = terrain-clipped (depth > 0), 0.0 = invalid.
    let valid_tag = select(1.0, 0.5, depth > 0.0);
    textureStore(cloud_aux, color_px, fresh);
    textureStore(cloud_aux, meta_px, vec4(clouds.distance, f32(clouds.layer), stbn.a, valid_tag));
}
