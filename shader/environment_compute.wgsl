override cloud_history: bool = true;

// 4x4 Bayer order (0..15): every 2x2 sub-block updates every 4 frames and the entire
// visible sky refreshes in 16 frames (eliminates 64-frame trailing lag and smear).
fn cloud_bayer4_index(p: vec2<u32>) -> u32 {
    let x = p.x & 3u;
    let y = p.y & 3u;
    let b0 = ((x & 1u) ^ (y & 1u)) | ((y & 1u) << 1u);
    let b1 = (((x >> 1u) & 1u) ^ ((y >> 1u) & 1u)) | (((y >> 1u) & 1u) << 1u);
    return (b0 << 2u) | b1;
}

// 5-tap Catmull-Rom history filter clamped to depth-valid 2x2 bounds:
// eliminates recursive bilinear diffusion smear during camera motion without ringing.
fn cloud_catmull_rom_history(raw_texel: vec2<f32>, c_min: vec4<f32>, c_max: vec4<f32>) -> vec4<f32> {
    let res = vec2(ENV_WIDTH, ENV_HEIGHT);
    let center = floor(raw_texel - 0.5) + 0.5;
    let f = raw_texel - center;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = f2 - 0.5 * (f3 + f);
    let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    let w3 = 0.5 * (f3 - f2);
    let w2 = 1.0 - w0 - w1 - w3;
    let w12 = w1 + w2;
    let uv_min = vec2(0.5) / res;
    let uv_max = (res - vec2(0.5)) / res;
    let t0 = clamp((center - 1.0) / res, uv_min, uv_max);
    let t12 = clamp((center + w2 / max(w12, vec2(1e-5))) / res, uv_min, uv_max);
    let t3 = clamp((center + 2.0) / res, uv_min, uv_max);
    let s0 = textureSampleLevel(cloud_environment_map_previous, cloud_noise_atlas_sampler, vec2(t12.x, t0.y), 0.0);
    let s1 = textureSampleLevel(cloud_environment_map_previous, cloud_noise_atlas_sampler, vec2(t0.x, t12.y), 0.0);
    let s2 = textureSampleLevel(cloud_environment_map_previous, cloud_noise_atlas_sampler, t12, 0.0);
    let s3 = textureSampleLevel(cloud_environment_map_previous, cloud_noise_atlas_sampler, vec2(t3.x, t12.y), 0.0);
    let s4 = textureSampleLevel(cloud_environment_map_previous, cloud_noise_atlas_sampler, vec2(t12.x, t3.y), 0.0);
    let sum = s0 * (w12.x * w0.y) + s1 * (w0.x * w12.y) + s2 * (w12.x * w12.y)
        + s3 * (w3.x * w12.y) + s4 * (w12.x * w3.y);
    let norm = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return clamp(max(sum / max(norm, 1e-5), vec4(0.0)), c_min, c_max);
}

fn cloud_coverage(world: vec2<f32>) -> f32 {
    return cumulus_coverage(world);
}

fn nvdf_update_voxel(pixel: vec2<i32>, weather_key: f32) {
    if !clouds_low_active() || blocky_clouds {
        textureStore(cloud_aux, pixel, vec4(0.0, 0.0, 384.0, 0.0));
        return;
    }
    let v = nvdf_pixel_to_voxel(pixel);
    let anchor = nvdf_snap_anchor(frame.camera_position.xz);
    let prev_meta = nvdf_read_meta(cloud_aux_previous);
    let wm_meta = weather_map_read_meta(cloud_aux_previous);
    let refresh_ttl = textureLoad(cloud_aux_previous, NVDF_REFRESH_PIXEL, 0).x;
    let prev_valid = prev_meta.w > 0.5 && frame.delta_time > 0.0 && frame.delta_time < 0.25;
    let shift_xz = select(vec2<i32>(999), vec2<i32>(round((anchor - prev_meta.xy) / NVDF_CELL_XZ)), prev_valid);
    let weather_steady = abs(weather_key - prev_meta.z) < 0.012 && refresh_ttl < 0.5;

    // 1/4 temporal checkerboard amortization when grid anchor and weather are steady (~16k voxels/frame,
    // full 3D refresh every 4 frames = ~0.05s while clouds drift <0.06 m across 64 m cells).
    if cloud_history && prev_valid && shift_xz.x == 0 && shift_xz.y == 0 && weather_steady {
        let lane = ((v.x & 1) + 2 * (v.z & 1)) ^ ((v.y & 1) * 3);
        if lane != i32(frame.frame_index & 3u) {
            textureStore(cloud_aux, pixel, textureLoad(cloud_aux_previous, pixel, 0));
            return;
        }
    }

    let world = nvdf_voxel_world_pos(v, anchor);
    let w_center = sample_weather_map(cloud_aux_previous, wm_meta, world.xz);
    let center_prof = nubis_dimensional_profile_weather(world, world.y, w_center);

    // Conservative sub-cell horizontal & vertical occupancy envelope covers the full 64x30x64 m
    // voxel half-extents so JFA-SDF never clips thin mid-altitude altocumulus or cumulus rims.
    var dp_cons = center_prof.x;
    if dp_cons <= 0.002 && volumetric_clouds && cloud_cover > 0.0 {
        let dy_lo = nubis_dimensional_profile_weather(world - vec3(0.0, 16.0, 0.0), world.y - 16.0, w_center).x;
        let dy_hi = nubis_dimensional_profile_weather(world + vec3(0.0, 16.0, 0.0), world.y + 16.0, w_center).x;
        dp_cons = max(dp_cons, max(dy_lo, dy_hi));
    }
    if dp_cons <= 0.002 && volumetric_clouds && cloud_cover > 0.0 {
        let off = 32.0;
        let d0 = nubis_dimensional_profile_weather(world + vec3( off,  14.0,  off), world.y + 14.0, sample_weather_map(cloud_aux_previous, wm_meta, world.xz + vec2( off,  off))).x;
        let d1 = nubis_dimensional_profile_weather(world + vec3(-off, -14.0,  off), world.y - 14.0, sample_weather_map(cloud_aux_previous, wm_meta, world.xz + vec2(-off,  off))).x;
        let d2 = nubis_dimensional_profile_weather(world + vec3( off, -14.0, -off), world.y - 14.0, sample_weather_map(cloud_aux_previous, wm_meta, world.xz + vec2( off, -off))).x;
        let d3 = nubis_dimensional_profile_weather(world + vec3(-off,  14.0, -off), world.y + 14.0, sample_weather_map(cloud_aux_previous, wm_meta, world.xz + vec2(-off, -off))).x;
        dp_cons = max(dp_cons, max(max(d0, d1), max(d2, d3)));
    }

    // Cycling 3D Jump-Flooding Algorithm (JFA) Euclidean SDF:
    // combines permanent +/-1 axial refinement with power-of-two jump strides (8, 4, 2, 1 cells)
    // so exact 3D Euclidean empty-space distances converge across 2 km in 4 frames instead of 16+.
    var sdf = 0.0;
    if dp_cons <= 0.002 {
        let small_shift = abs(shift_xz.x) < 2 && abs(shift_xz.y) < 2;
        if prev_valid && small_shift {
            sdf = 512.0;
            var any_valid_nbr = false;
            let pv = v + vec3<i32>(shift_xz.x, 0, shift_xz.y);
            let k = i32(1u << (3u - (frame.frame_index & 3u)));
            let ky = select(1, 2, k >= 4);
            let kf = f32(k);
            let kyf = f32(ky);
            let k_xz = NVDF_CELL_XZ * kf;
            let k_diag = k_xz * 1.41421356;
            let k_y = NVDF_CELL_Y * kyf;
            var offsets = array<vec3<i32>, 16>(
                vec3(1, 0, 0), vec3(-1, 0, 0),
                vec3(0, 0, 1), vec3(0, 0, -1),
                vec3(0, 1, 0), vec3(0, -1, 0),
                vec3(k, 0, 0), vec3(-k, 0, 0),
                vec3(0, 0, k), vec3(0, 0, -k),
                vec3(0, ky, 0), vec3(0, -ky, 0),
                vec3(k, 0, k), vec3(-k, 0, k),
                vec3(k, 0, -k), vec3(-k, 0, -k),
            );
            var steps = array<f32, 16>(
                NVDF_CELL_XZ, NVDF_CELL_XZ,
                NVDF_CELL_XZ, NVDF_CELL_XZ,
                NVDF_CELL_Y, NVDF_CELL_Y,
                k_xz, k_xz,
                k_xz, k_xz,
                k_y, k_y,
                k_diag, k_diag,
                k_diag, k_diag,
            );
            for (var n = 0u; n < 16u; n += 1u) {
                let nv = pv + offsets[n];
                if all(nv >= vec3(0)) && all(nv < vec3(64, 16, 64)) {
                    let nbr = textureLoad(cloud_aux_previous, nvdf_voxel_to_pixel(nv), 0);
                    let sd = steps[n];
                    sdf = min(sdf, select(nbr.b + sd, max(sd - NVDF_CELL_XZ * 0.5, NVDF_CELL_Y * 0.5), nbr.r > 0.002));
                    any_valid_nbr = true;
                }
            }
            if !any_valid_nbr {
                sdf = 32.0;
            }
        } else {
            sdf = 32.0;
        }
    }

    // Amortized 6-tap Nubis3 exponential 3D solar optical depth (density-meters) baked into
    // voxel alpha only for occupied / 1-cell-border voxels (~4k voxels/frame).
    // Sampling the analytic 3D dimensional profile + 2D weather map directly (1 fetch/tap vs 2
    // for trilinear NVDF) gives continuous vertical accuracy with zero 1/light.y sunset banding
    // and captures multi-cloud cast shadows out to ~550 m in true 3D!
    var sun_depth = 0.0;
    let light = frame.light_direction;
    let needs_sun = dp_cons > 0.002 || sdf <= NVDF_CELL_XZ * 1.45;
    if needs_sun && light.y > -0.02 {
        let sun_dir = normalize(vec3(light.x, max(light.y, 0.02), light.z));
        var dists = array<f32, 6>(18.0, 50.0, 108.0, 205.0, 355.0, 560.0);
        var segs = array<f32, 6>(22.0, 40.0, 68.0, 112.0, 175.0, 240.0);
        for (var s = 0u; s < 6u; s += 1u) {
            let sp = world + sun_dir * dists[s];
            if sp.y >= CLOUD_BASE && sp.y <= CLOUD_TOP {
                let sw = sample_weather_map(cloud_aux_previous, wm_meta, sp.xz);
                let s_dp = nubis_dimensional_profile_weather(sp, sp.y, sw).x;
                let core_dens = max(0.0, s_dp - 0.04);
                let thick_boost = (1.0 + 0.90 * smoothstep(0.24, 0.72, s_dp)) * (1.0 + 0.30 * sw.g);
                sun_depth += core_dens * segs[s] * 0.36 * thick_boost;
            }
        }
        // Smooth temporal stability on voxel solar optical depth when matching same world voxel.
        if prev_valid && weather_steady {
            let pv = v + vec3<i32>(shift_xz.x, 0, shift_xz.y);
            if all(pv >= vec3(0)) && all(pv < vec3(64, 16, 64)) {
                let prev_v = textureLoad(cloud_aux_previous, nvdf_voxel_to_pixel(pv), 0);
                sun_depth = mix(sun_depth, prev_v.a, 0.65);
            }
        }
    }

    textureStore(cloud_aux, pixel, vec4(dp_cons, center_prof.y, sdf, sun_depth));
}

fn bsm_update_texel(pixel: vec2<i32>, weather_key: f32) {
    let light = frame.light_direction;
    if !clouds_low_active() || blocky_clouds || light.y <= 0.04 {
        textureStore(cloud_aux, pixel, vec4(1600.0, 0.0, 0.0, 1600.0));
        return;
    }
    let local_px = pixel - BSM_ORIGIN;
    let anchor = bsm_snap_anchor(frame.camera_position.xz);
    let prev_meta = bsm_read_meta(cloud_aux_previous);
    let wm_meta = weather_map_read_meta(cloud_aux_previous);
    let prev_valid = prev_meta.w > 0.5 && frame.delta_time > 0.0 && frame.delta_time < 0.25;
    let shift = select(vec2<i32>(999), vec2<i32>(round((anchor - prev_meta.xy) / BSM_CELL)), prev_valid);
    let weather_steady = abs(weather_key - prev_meta.z) < 0.010;

    // 1/4 temporal checkerboard amortization (~4,096 texels/frame = < 0.02 ms GPU).
    if cloud_history && prev_valid && shift.x == 0 && shift.y == 0 && weather_steady {
        let lane = (local_px.x & 1) + 2 * (local_px.y & 1);
        if lane != i32(frame.frame_index & 3u) {
            textureStore(cloud_aux, pixel, textureLoad(cloud_aux_previous, pixel, 0));
            return;
        }
    }

    let top_xz = bsm_pixel_world_xz(local_px, anchor);
    let inv_ly = 1.0 / max(light.y, 0.09);
    let bsm_travel = min((CLOUD_TOP - CLOUD_BASE) * inv_ly, 2200.0);

    // 16-step Beer Shadow Map across the unified 480 m troposphere for smooth sub-cloud god rays.
    const BSM_STEPS: u32 = 16u;
    let seg_len = bsm_travel / f32(BSM_STEPS);
    var total_tau = 0.0;
    var s_front = bsm_travel;
    var s_back = 0.0;
    var prev_dp = 0.0;
    var prev_s = 0.0;
    for (var i = 0u; i < BSM_STEPS; i += 1u) {
        let s_mid = (f32(i) + 0.5) * seg_len;
        let p = vec3(top_xz.x, CLOUD_TOP, top_xz.y) - light * s_mid;
        let w = sample_weather_map(cloud_aux_previous, wm_meta, p.xz);
        let dp = nubis_dimensional_profile_weather(p, p.y, w).x;
        if dp > 0.012 {
            let thick_boost = (1.0 + 0.85 * smoothstep(0.24, 0.72, dp)) * (1.0 + 0.35 * w.g);
            total_tau += max(0.0, dp - 0.02) * seg_len * 0.36 * thick_boost;
            if s_front >= bsm_travel - 1e-3 {
                let frac = clamp((0.012 - prev_dp) / max(dp - prev_dp, 1e-4), 0.0, 1.0);
                s_front = mix(prev_s, s_mid, frac);
            }
            s_back = max(s_back, s_mid + 0.5 * seg_len);
        }
        prev_dp = dp;
        prev_s = s_mid;
    }

    var out_bsm = vec4(bsm_travel, 0.0, 0.0, bsm_travel);
    if total_tau > 0.001 {
        let span = max(s_back - s_front, 16.0);
        let mean_ext = total_tau / span;
        out_bsm = vec4(s_front, mean_ext, total_tau, s_back);
    }
    if prev_valid && weather_steady {
        let p_local = local_px + shift;
        if all(p_local >= vec2(0)) && all(p_local < vec2(i32(BSM_RES))) {
            let prev_v = textureLoad(cloud_aux_previous, BSM_ORIGIN + p_local, 0);
            // Blend smoothly only when both frames occupy cloud (never mix 1600m empty sentinel
            // into valid cloud s_front/s_back bounds!).
            if total_tau > 0.001 && prev_v.b > 0.001 {
                let b_front = mix(out_bsm.r, prev_v.r, 0.72);
                let b_back = max(mix(out_bsm.a, prev_v.a, 0.72), b_front + 16.0);
                let b_tau = mix(out_bsm.b, prev_v.b, 0.72);
                out_bsm = vec4(b_front, b_tau / (b_back - b_front), b_tau, b_back);
            } else if prev_v.b > 0.001 {
                let b_tau = prev_v.b * 0.72;
                out_bsm = select(out_bsm, vec4(prev_v.r, b_tau / max(prev_v.a - prev_v.r, 16.0), b_tau, prev_v.a), b_tau > 0.002);
            }
        }
    }
    textureStore(cloud_aux, pixel, out_bsm);
}

// Sample cached Decima terrain heightfield (512x512 @ 2m/texel inside world_volumes_previous)
// for Skyscapes-inspired orographic mountain lift & standing leeward lenticular caps.
fn hf_sample_orographic(world_xz: vec2<f32>, prev_anchor: vec2<f32>) -> vec2<f32> {
    let uv = (world_xz * 0.5 - prev_anchor + vec2(256.0)) * (1.0 / 512.0);
    if any(uv <= vec2(0.02)) || any(uv >= vec2(0.98)) {
        return vec2(63.0, 0.0);
    }
    let s = textureSampleLevel(world_volumes_previous, cloud_noise_atlas_sampler, vec2(uv.x, uv.y * (512.0 / 768.0)), 0.0);
    return vec2(s.r, s.g);
}

fn weather_map_update_texel(pixel: vec2<i32>, weather_key: f32) {
    if !clouds_low_active() || blocky_clouds {
        textureStore(cloud_aux, pixel, vec4(0.0, 0.0, 0.4, 0.35));
        return;
    }
    let local_px = pixel - WEATHER_MAP_ORIGIN;
    let anchor = weather_map_snap_anchor(frame.camera_position.xz);
    let prev_meta = weather_map_read_meta(cloud_aux_previous);
    let prev_valid = prev_meta.w > 0.5 && frame.delta_time > 0.0 && frame.delta_time < 0.25;
    let shift = select(vec2<i32>(999), vec2<i32>(round((anchor - prev_meta.xy) / WEATHER_MAP_CELL)), prev_valid);
    let weather_steady = abs(weather_key - prev_meta.z) < 0.012;

    // 1/16 temporal Bayer amortization when anchor and weather are steady (~4k texels/frame,
    // full 16 km map refreshes in ~0.2s while clouds drift only 0.23 m across 62.5 m cells).
    if cloud_history && prev_valid && shift.x == 0 && shift.y == 0 && weather_steady {
        let lane = cloud_bayer4_index(vec2<u32>(local_px));
        if lane != (frame.frame_index & 15u) {
            textureStore(cloud_aux, pixel, textureLoad(cloud_aux_previous, pixel, 0));
            return;
        }
    }
    let world_xz = weather_map_pixel_world_xz(local_px, anchor);
    var weather = weather_map_synthesize(world_xz);

    // Orographic mountain-lift & standing leeward lenticular cap synthesis (Skyscapes EG 2020):
    // uses the existing +/-512m Decima terrain heightfield with zero extra raymarch cost.
    let rel_cam = world_xz - frame.camera_position.xz;
    if max(abs(rel_cam.x), abs(rel_cam.y)) < 470.0 {
        let prev_anchor = floor((frame.camera_position.xz - frame.camera_motion.xz) * 0.5);
        let wind_dir = normalize(cloud_drift(1.0, 0u) + vec2(0.001, 0.0));
        let h_here = hf_sample_orographic(world_xz, prev_anchor);
        let h_upwind = hf_sample_orographic(world_xz - wind_dir * 72.0, prev_anchor);
        let conf = min(h_here.y, h_upwind.y);
        if conf > 0.30 {
            let hum = clamp(cloud_weather().y + 0.35 * frame.rain, 0.0, 1.0);
            let peak = smoothstep(108.0, 195.0, max(h_here.x, h_upwind.x)) * smoothstep(0.30, 0.70, conf);
            if peak > 0.005 {
                let upslope = clamp((h_here.x - h_upwind.x) / 48.0, -1.0, 1.0);
                // Windward adiabatic cooling condenses cap/banner clouds over high mountain faces.
                let windward = max(upslope, 0.0) * smoothstep(112.0, 185.0, h_here.x);
                let orog_boost = peak * windward * (0.18 + 0.24 * hum) * clamp(cloud_cover / 0.55, 0.25, 1.25);
                // Leeward standing mountain-wave lenticular lens just downwind of tall ridges.
                let leeward = max(-upslope, 0.0) * smoothstep(126.0, 200.0, h_upwind.x) * smoothstep(0.25, 0.78, weather_wind());
                let lenticular = peak * leeward * (0.16 + 0.20 * hum) * clamp(cloud_cover / 0.55, 0.25, 1.25);
                weather.r = clamp(weather.r + orog_boost + lenticular, 0.0, 0.98);
                // Windward caps hug lower mountain shoulders; leeward lenticulars float higher & smoother.
                weather.b = mix(weather.b, 0.22, clamp(lenticular * 2.4, 0.0, 0.85));
                weather.a = clamp(weather.a - windward * peak * 0.28 + lenticular * 1.45, 0.0, 1.0);
            }
        }
    }
    textureStore(cloud_aux, pixel, weather);
}

fn compute(input: ComputeInput) {
    if !input.in_bounds || frame.dimension != 0 {
        return;
    }
    let cell = vec2<f32>(input.cell.xy);
    let pixel = vec2<i32>(input.cell.xy);
    let cw = cloud_weather();
    let cycle = weather_cycle();
    let weather_key = rain_cloud() + 0.5 * effective_thunder() + 1.5 * frame.sun_direction.y
        + 2.0 * cw.x + 2.0 * cw.y + 0.4 * weather_wind() + 0.25 * sin(cycle) + 0.25 * cos(cycle);

    // Region C: 64x16x64 3D NVDF + SDF + Voxel Sun Grid ([0..1024, 768..832)).
    if pixel.y >= NVDF_ORIGIN.y {
        if pixel.x >= NVDF_ORIGIN.x && pixel.x < NVDF_ORIGIN.x + 1024 && pixel.y < NVDF_ORIGIN.y + 64 {
            nvdf_update_voxel(pixel, weather_key);
        }
        return;
    }

    // Right strip (x >= 768, y < 768): shadow map + NVDF metadata + refresh TTL.
    if pixel.x >= i32(ENV_WIDTH) {
        // Region A: Camera-centered cloud shadow & coverage map ([768..962, 0..96)).
        let local_x = pixel.x - i32(CLOUD_MAP_ORIGIN.x);
        let local_y = pixel.y - i32(CLOUD_MAP_ORIGIN.y);
        if local_x >= 0 && local_x < i32(CLOUD_MAP_WIDTH) && local_y >= 0 && local_y < i32(CLOUD_MAP_HEIGHT) {
            if !clouds_low_active() {
                textureStore(cloud_aux, pixel, vec4(1.0, 0.0, 1.0, weather_key));
                return;
            }
            let old_sh = textureLoad(cloud_aux_previous, pixel, 0);
            let sh_phase = frame.frame_index & 7u;
            let sh_lane = (input.cell.x & 3u) + 4u * (input.cell.y & 1u);
            if cloud_history && sh_lane != sh_phase && old_sh.z > 0.5
                && abs(old_sh.w - weather_key) < 0.005
                && frame.delta_time > 0.0 && frame.delta_time < 0.15
                && dot(frame.camera_motion, frame.camera_motion) < 0.000225 {
                textureStore(cloud_aux, pixel, old_sh);
                return;
            }
            let wm_meta = weather_map_read_meta(cloud_aux_previous);
            let shadow_uv = vec2(f32(local_x) / (CLOUD_MAP_WIDTH - 1.0), f32(local_y) / (CLOUD_MAP_HEIGHT - 1.0));
            let xz = cloud_shadow_map_world_xz(shadow_uv);
            let shadow = projected_cloud_shadow_cached(cloud_aux_previous, wm_meta, vec3(xz.x, 0.0, xz.y));
            let coverage = sample_weather_map(cloud_aux_previous, wm_meta, frame.camera_position.xz + xz).r;
            textureStore(cloud_aux, pixel, vec4(shadow, coverage, 1.0, weather_key));
            return;
        }
        // Region E: 128x128 6.4 km Light-Space 3-Parameter Beer Shadow Map ([896..1024, 0..128)).
        if pixel.x >= BSM_ORIGIN.x && pixel.x < BSM_ORIGIN.x + i32(BSM_RES)
            && pixel.y >= BSM_ORIGIN.y && pixel.y < BSM_ORIGIN.y + i32(BSM_RES) {
            bsm_update_texel(pixel, weather_key);
            return;
        }
        // Region W: 256x256 16 km world-space RGBA Weather Map ([640..896, 0..256)).
        if pixel.x >= WEATHER_MAP_ORIGIN.x && pixel.x < WEATHER_MAP_ORIGIN.x + i32(WEATHER_MAP_RES)
            && pixel.y >= WEATHER_MAP_ORIGIN.y && pixel.y < WEATHER_MAP_ORIGIN.y + i32(WEATHER_MAP_RES) {
            weather_map_update_texel(pixel, weather_key);
            return;
        }
        // Region B: NVDF anchor (384,200), refresh TTL (385,200), Weather Map anchor (386,200), BSM anchor (387,200).
        // Store fp16-safe integer cell indices (reconstructed in *read_meta) to stay exact out to +/-128 km.
        if pixel.x == NVDF_META_PIXEL.x && pixel.y == NVDF_META_PIXEL.y {
            let anchor_cell = nvdf_anchor_cell(frame.camera_position.xz);
            textureStore(cloud_aux, pixel, vec4(anchor_cell.x, anchor_cell.y, weather_key, 1.0));
            return;
        }
        if pixel.x == NVDF_REFRESH_PIXEL.x && pixel.y == NVDF_REFRESH_PIXEL.y {
            let prev_meta = nvdf_read_meta(cloud_aux_previous);
            let prev_ttl = textureLoad(cloud_aux_previous, NVDF_REFRESH_PIXEL, 0).x;
            let jump = length(frame.camera_motion) >= 4.0
                || (prev_meta.w > 0.5 && abs(prev_meta.z - weather_key) >= 0.35)
                || frame.delta_time >= 0.50;
            let next_ttl = select(max(prev_ttl - 1.0, 0.0), 16.0, jump);
            textureStore(cloud_aux, pixel, vec4(next_ttl, 0.0, 0.0, 1.0));
            return;
        }
        if pixel.x == WEATHER_META_PIXEL.x && pixel.y == WEATHER_META_PIXEL.y {
            let wm_cell = weather_map_anchor_cell(frame.camera_position.xz);
            textureStore(cloud_aux, pixel, vec4(wm_cell.x, wm_cell.y, weather_key, 1.0));
            return;
        }
        if pixel.x == BSM_META_PIXEL.x && pixel.y == BSM_META_PIXEL.y {
            let bsm_cell = bsm_anchor_cell(frame.camera_position.xz);
            textureStore(cloud_aux, pixel, vec4(bsm_cell.x, bsm_cell.y, weather_key, 1.0));
            return;
        }
        return;
    }

    // Region D: Pole-free, crease-free 768x768 Lambert Azimuthal Disk cloud cache ([0..768, 0..768)).
    // Early-out unused square corners outside the inscribed disk (saves ~18% GPU time).
    let disk_d = ((cell + 0.5 - vec2(0.5)) / vec2(ENV_WIDTH - 1.0, ENV_HEIGHT - 1.0) - vec2(0.5)) * (1.0 / CLOUD_DISK_RADIUS);
    let ray = cloud_map_direction(cell + 0.5);
    if dot(disk_d, disk_d) > 1.05 {
        textureStore(cloud_environment_map, pixel, vec4(atmosphere(ray), 1.0));
        textureStore(cloud_aux, pixel, vec4(0.0, 1.0, 0.0, weather_key));
        return;
    }
    let old = textureLoad(cloud_aux_previous, pixel, 0);
    let kind = u32(old.z);
    let any_clouds = clouds_any_active();
    let active_clouds = any_clouds;
    let cold_start = !cloud_history || old.y < 0.5;
    let motion_len = length(frame.camera_motion);
    let teleport = motion_len >= 4.0;
    let refresh_ttl = textureLoad(cloud_aux_previous, NVDF_REFRESH_PIXEL, 0).x;
    let refreshing = refresh_ttl > 0.5 || abs(old.w - weather_key) >= 0.015;
    let fast_change = motion_len >= 1.2 || refreshing || frame.delta_time >= 0.15;
    let reuse = !cold_start;

    let map_max = vec2<i32>(i32(ENV_WIDTH) - 1, i32(ENV_HEIGHT) - 1);
    let cam_forward = normalize((frame.view_inverse * vec4(0.0, 0.0, -1.0, 0.0)).xyz);
    let in_view = dot(ray, cam_forward) > 0.15;
    let p_c = textureLoad(cloud_environment_map_previous, pixel, 0);
    let wrapped_x = pixel.x;

    // Fast path for cloudless clear skies: no cloud parallax or raymarching needed,
    // refresh sky dome cleanly on a 1/16 schedule (~0.2s) and reuse history otherwise.
    if !any_clouds {
        let phase_c = frame.frame_index & 15u;
        let lane_c = cloud_bayer4_index(vec2<u32>(u32(wrapped_x), input.cell.y));
        if reuse && !refreshing && old.x <= 0.0 && lane_c != phase_c {
            textureStore(cloud_environment_map, pixel, p_c);
            textureStore(cloud_aux, pixel, vec4(0.0, min(old.y + 1.0, 64.0), 0.0, old.w));
            return;
        }
        let sky = cloud_environment(ray, atmosphere(ray)) + aurora_volume(ray);
        textureStore(cloud_environment_map, pixel, vec4(sky, 1.0));
        textureStore(cloud_aux, pixel, vec4(0.0, 1.0, 0.0, weather_key));
        return;
    }

    var history = vec4(0.0);
    var history_distance = 0.0;
    var weight = 0.0;
    var parallax_texels = 0.0;
    if reuse && teleport {
        history = p_c;
        history_distance = old.x;
        weight = 1.0;
    } else if reuse && old.x == 0.0 {
        history = p_c;
        weight = 1.0;
    } else if reuse && !in_view {
        let wind = cloud_drift(frame.time, kind) - cloud_drift(frame.time - frame.delta_time, kind);
        let previous_point = ray * old.x + frame.camera_motion + vec3(wind.x, 0.0, wind.y);
        let previous_ray = previous_point * inverseSqrt(max(dot(previous_point, previous_point), 1e-10));
        let raw_texel = cloud_map_texel(previous_ray);
        let ang_shift = acos(clamp(dot(ray, previous_ray), -1.0, 1.0));
        parallax_texels = ang_shift * (0.5 * ENV_WIDTH / CLOUD_ELEVATION_SPAN);
        if parallax_texels < 0.12 {
            history = p_c;
        } else {
            let prev_uv = raw_texel / vec2(ENV_WIDTH, ENV_HEIGHT);
            history = textureSampleLevel(cloud_environment_map_previous, cloud_noise_atlas_sampler, prev_uv, 0.0);
        }
        history_distance = old.x;
        weight = 1.0;
    } else if reuse {
        let wind = cloud_drift(frame.time, kind) - cloud_drift(frame.time - frame.delta_time, kind);
        let previous_point = ray * old.x + frame.camera_motion + vec3(wind.x, 0.0, wind.y);
        let previous_ray = previous_point * inverseSqrt(max(dot(previous_point, previous_point), 1e-10));
        let raw_texel = cloud_map_texel(previous_ray);
        let ang_shift = acos(clamp(dot(ray, previous_ray), -1.0, 1.0));
        parallax_texels = ang_shift * (0.5 * ENV_WIDTH / CLOUD_ELEVATION_SPAN);
        if parallax_texels < 0.22 {
            // Stationary / slow-drift clouds hold exact texel history with zero recursive blur.
            history = p_c;
            history_distance = old.x;
            weight = 1.0;
        } else {
            let texel = raw_texel - 0.5;
            let corner = vec2<i32>(floor(texel));
            let blend = fract(texel);
            var c_min = vec4(1e9);
            var c_max = vec4(-1e9);
            for (var tap = 0u; tap < 4u; tap += 1u) {
                let offset = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
                let source = clamp(corner + offset, vec2(0), map_max);
                let data = textureLoad(cloud_aux_previous, source, 0);
                if data.y < 0.5 || data.z != old.z || (data.x > 0.0) != (old.x > 0.0)
                    || abs(data.x - old.x) > max(3.0, old.x * 0.14) {
                    continue;
                }
                let axis = select(1.0 - blend, blend, offset == vec2(1));
                let w = axis.x * axis.y;
                let sample_c = textureLoad(cloud_environment_map_previous, source, 0);
                history += w * sample_c;
                history_distance += w * data.x;
                c_min = min(c_min, sample_c);
                c_max = max(c_max, sample_c);
                weight += w;
            }
            if weight >= 0.72 {
                // Replace blurry bilinear advection with clamped 5-tap Catmull-Rom.
                history = cloud_catmull_rom_history(raw_texel, c_min, c_max) * weight;
            }
        }
    }
    let valid = weight >= 0.72;
    history /= max(weight, 1e-5);
    history_distance /= max(weight, 1e-5);

    // Zero-raymarch reprojection pass: active panoramic cloud rays now trace at 100% SIMD
    // occupancy in cloud_pano_trace.wgsl (48x48 steady / 96x96 refresh) immediately after
    // this pass, eliminating the 98.4% warp-idle penalty of 1/64 tracing inside 1024x448!
    if valid {
        textureStore(cloud_environment_map, pixel, history);
        textureStore(cloud_aux, pixel, vec4(history_distance, min(old.y + 1.0, 64.0), old.z, old.w));
        return;
    }
    let sky_fill = cloud_environment(ray, atmosphere(ray)) + aurora_volume(ray);
    textureStore(cloud_environment_map, pixel, vec4(sky_fill, 1.0));
    textureStore(cloud_aux, pixel, vec4(0.0, 0.25, 0.0, weather_key));
}
