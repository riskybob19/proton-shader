override cloud_history: bool = true;

fn cloud_coverage(world: vec2<f32>) -> f32 {
    return cumulus_coverage(world);
}

// Dense 100%-SIMD Panoramic Cloud Dome Tracer (runs right after environment_compute.wgsl):
// Replaces 1/64 sparse raymarching inside a 1024x448 dispatch (1.5-3% warp occupancy!) with
// a compact 48x48 (steady) / 96x96 (cold-start or weather/motion refresh) dense dispatch
// where every active warp lane executes cloud_layers_stbn() in lockstep (~3.5x faster!).
fn compute(input: ComputeInput) {
    if !input.in_bounds || frame.dimension != 0 || !clouds_any_active() {
        return;
    }

    let tile = vec2<i32>(input.cell.xy);
    let cw = cloud_weather();
    let weather_key = rain_cloud() + 0.5 * effective_thunder() + 1.5 * frame.sun_direction.y + 2.0 * cw.x + 2.0 * cw.y;
    let prev_meta = nvdf_read_meta(cloud_aux_previous);
    let refresh_ttl = textureLoad(cloud_aux_previous, NVDF_REFRESH_PIXEL, 0).x;
    let motion_len = length(frame.camera_motion);
    let teleport = motion_len >= 4.0;
    let cold_start = !cloud_history || prev_meta.w < 0.5;
    let refreshing = refresh_ttl > 0.5 || (prev_meta.w > 0.5 && abs(prev_meta.z - weather_key) >= 0.35);
    let fast_mode = cold_start || refreshing || motion_len >= 1.2 || frame.delta_time >= 0.15;

    var pixel: vec2<i32>;
    if fast_mode {
        if tile.x >= 96 || tile.y >= 96 {
            return;
        }
        pixel = tile * 4 + cloud_bayer4_offset(frame.frame_index & 15u);
    } else {
        if tile.x >= 48 || tile.y >= 48 {
            return;
        }
        let tile_phase = u32(cloud_hash(tile) * 64.0);
        let phase = (frame.frame_index + tile_phase) & 63u;
        pixel = tile * 8 + vec2<i32>(i32(phase & 7u), i32(phase >> 3u));
    }

    let cell = vec2<f32>(pixel);
    let disk_d = ((cell + 0.5 - vec2(0.5)) / vec2(ENV_WIDTH - 1.0, ENV_HEIGHT - 1.0) - vec2(0.5)) * (1.0 / CLOUD_DISK_RADIUS);
    if dot(disk_d, disk_d) > 1.05 {
        return;
    }

    let ray = cloud_map_direction(cell + 0.5);
    let old = textureLoad(cloud_aux_previous, pixel, 0);
    let kind = u32(old.z);
    let map_max = vec2<i32>(i32(ENV_WIDTH) - 1, i32(ENV_HEIGHT) - 1);
    let cam_forward = normalize((frame.view_inverse * vec4(0.0, 0.0, -1.0, 0.0)).xyz);
    let in_view = dot(ray, cam_forward) > 0.15;

    let p_c = textureLoad(cloud_environment_map_previous, pixel, 0);
    let p_l = textureLoad(cloud_environment_map_previous, clamp(pixel + vec2(-1, 0), vec2(0), map_max), 0);
    let p_r = textureLoad(cloud_environment_map_previous, clamp(pixel + vec2(1, 0), vec2(0), map_max), 0);
    let p_d = textureLoad(cloud_environment_map_previous, clamp(pixel + vec2(0, -1), vec2(0), map_max), 0);
    let p_u = textureLoad(cloud_environment_map_previous, clamp(pixel + vec2(0, 1), vec2(0), map_max), 0);

    var history = p_c;
    var history_distance = old.x;
    var valid = cloud_history && old.y >= 0.5;
    var parallax_texels = 0.0;
    if valid && !teleport && old.x > 0.0 {
        let wind = cloud_drift(frame.time, kind) - cloud_drift(frame.time - frame.delta_time, kind);
        let previous_point = ray * old.x + frame.camera_motion + vec3(wind.x, 0.0, wind.y);
        let previous_ray = previous_point * inverseSqrt(max(dot(previous_point, previous_point), 1e-10));
        let raw_texel = cloud_map_texel(previous_ray);
        let ang_shift = acos(clamp(dot(ray, previous_ray), -1.0, 1.0));
        parallax_texels = ang_shift * (0.5 * ENV_WIDTH / CLOUD_ELEVATION_SPAN);
        if parallax_texels >= 0.22 {
            let prev_uv = raw_texel / vec2(ENV_WIDTH, ENV_HEIGHT);
            history = textureSampleLevel(cloud_environment_map_previous, cloud_noise_atlas_sampler, prev_uv, 0.0);
        }
    }

    let sky = cloud_environment(ray, atmosphere(ray)) + aurora_volume(ray);
    let cycle = select(frame.frame_index >> 6u, frame.frame_index >> 4u, fast_mode);
    let stbn = sample_stbn(pixel, cycle);
    let steps = select(12u, 14u, in_view);
    let clouds = cloud_layers_stbn(cloud_aux_previous, ray, 12000.0, steps, stbn.r, stbn.g);
    let radiance = sky * clouds.transmittance + clouds.color;
    let fresh = vec4(radiance, clouds.transmittance);
    let match_depth = abs(clouds.distance - history_distance) < max(48.0, 0.22 * clouds.distance);
    let same_hit = (clouds.distance > 0.0) == (old.x > 0.0);

    // Salvi variance-guided 5-tap cross clamping rejects stale history tightly.
    let m1 = (fresh + p_l + p_r + p_d + p_u) * 0.2;
    let m2 = (fresh * fresh + p_l * p_l + p_r * p_r + p_d * p_d + p_u * p_u) * 0.2;
    let sigma = sqrt(max(m2 - m1 * m1, vec4(0.0)));
    let speed = motion_len / max(frame.delta_time, 0.004);
    let flow_clamp = clamp(max(speed * 0.16, parallax_texels * 1.15), 0.0, 1.0);
    let gamma = mix(1.15, 0.65, flow_clamp);
    let var_min = max(m1 - sigma * gamma, vec4(0.0));
    let var_max = m1 + sigma * gamma;
    let limited_history = vec4(clamp(history.rgb, var_min.rgb, var_max.rgb), clamp(history.a, var_min.a, min(var_max.a, 1.0)));

    let static_w = clamp(1.0 - 1.0 / max(old.y * 0.15 + 1.25, 1.25), 0.20, 0.55);
    var blend_w = select(0.0, static_w, valid && match_depth && clouds.layer == kind && same_hit);
    let flow_damp = 1.0 - smoothstep(0.08, 0.35, parallax_texels);
    let move_damp = 1.0 - smoothstep(0.03, 0.18, motion_len);
    let alpha_jump = 1.0 - smoothstep(0.05, 0.16, abs(fresh.a - history.a));
    blend_w *= flow_damp * move_damp * alpha_jump;
    if teleport || refreshing || !cloud_history {
        blend_w = 0.0;
    }
    let resolved = mix(fresh, limited_history, blend_w);
    let next_age = select(1.0, min(old.y + 1.0, 64.0), blend_w > 0.08);
    textureStore(cloud_environment_map, pixel, resolved);
    textureStore(cloud_aux, pixel, vec4(clouds.distance, next_age, f32(clouds.layer), weather_key));
}
