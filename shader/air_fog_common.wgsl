override fog_strength: f32 = 0.85;
const FOG_SEA_LEVEL: f32 = 63.0;
const INV_1024: f32 = 1.0 / 1024.0;

struct AirFog {
    scattering: vec3<f32>,
    transmittance: vec3<f32>,
}

fn air_fog_sky_access() -> f32 {
    return smoothstep(0.12, 0.85, frame.eye_light_smooth.y);
}

fn exp_layer_path(y0: f32, y1: f32, travel: f32, scale_height: f32) -> f32 {
    if y0 <= 0.0 && y1 <= 0.0 {
        return travel;
    }
    let dz = y1 - y0;
    if abs(dz) <= 0.001 * scale_height {
        return travel * exp(-max(0.5 * (y0 + y1), 0.0) / scale_height);
    }
    let p0 = exp(-max(y0, 0.0) / scale_height);
    let p1 = exp(-max(y1, 0.0) / scale_height);
    let mean_profile = clamp((min(y1, 0.0) - min(y0, 0.0) + scale_height * (p0 - p1)) / dz, 0.0, 1.0);
    return travel * mean_profile;
}

fn raymarch_air_fog(ray: vec3<f32>, distance: f32, jitter: f32, sky_access: f32, sky: bool) -> AirFog {
    let travel = distance;
    if travel <= 0.0 {
        return AirFog(vec3(0.0), vec3(1.0));
    }

    // Read frame-uniform atmospheric fog parameters precomputed once per frame in atmosphere_compute.wgsl.
    let fp_a = textureLoad(sky_lighting, FOG_PARAMS_A_CELL, 0);
    let fp_b = textureLoad(sky_lighting, FOG_PARAMS_B_CELL, 0);
    let rayleigh = fp_a.rgb * INV_1024;
    let mie_extinction = fp_a.a * INV_1024;
    let mie_scattering = fp_b.r * INV_1024;
    let desert_dust = fp_b.g * INV_1024;
    let dawn_mist = fp_b.b * INV_1024;
    let evening_glow = fp_b.a;

    let layer = textureLoad(sky_lighting, CLOUD_WEATHER_CELL, 0).zw;
    let forest = textureLoad(sky_lighting, FOREST_FOG_CELL, 0).xyz;
    let forest_h = max(forest.y, 10.0);
    let forest_tint = mix(vec3(1.03, 1.00, 0.95), vec3(0.86, 0.95, 1.12), clamp(forest.z, 0.0, 1.0));
    let light = direct_atmosphere_light();
    let light_is_visible = max(light.r, max(light.g, light.b)) > 0.001;
    let cast_shadow = !sky && light_is_visible && (pack_shadow_active() || (volumetric_clouds && cloud_cover > 0.0));
    let dust_tint = vec3(1.18, 0.96, 0.72);
    let mist_tint = vec3(1.06, 1.01, 0.95);
    let drift = frame.time * vec2(0.0003, 0.00021);
    let h = max(layer.y, 1.0);
    let y_start = frame.camera_position.y - FOG_SEA_LEVEL;
    let has_ground = layer.x > 1e-5;
    let has_forest = forest.x > 1e-5;
    let has_dust = desert_dust > 1e-5;
    let has_dawn = dawn_mist > 1e-5;

    var transmittance = vec3(1.0);
    var ambient_rayleigh = vec3(0.0);
    var ambient_mie = vec3(0.0);
    var direct_rayleigh = vec3(0.0);
    var direct_mie = vec3(0.0);

    if !cast_shadow {
        let y_end = y_start + ray.y * travel;
        let density_scale = 0.5 * fog_strength * sky_access;
        let rayleigh_path = exp_layer_path(y_start - 30.0, y_end - 30.0, travel, 43.3) * density_scale;
        let mid_xz = frame.camera_position.xz + ray.xz * (0.5 * travel);
        let noise = textureSampleLevel(wave_noise, wave_noise_sampler, mid_xz * 0.001 + drift, 0.0).a;
        let mie_path = exp_layer_path(y_start - 7.0, y_end - 7.0, travel, 12.0) * mix(0.80, 1.20, noise) * density_scale;
        let full_scale = fog_strength * sky_access;
        var ground_path = 0.0;
        if has_ground {
            ground_path = layer.x * exp_layer_path(y_start, y_end, travel, h) * full_scale;
        }
        var bank = 1.0;
        if has_forest || has_dawn {
            bank = 0.72 + 0.28 * sin(mid_xz.x * 0.011 + cos(mid_xz.y * 0.009));
        }
        var forest_path = 0.0;
        if has_forest {
            forest_path = forest.x * exp_layer_path(y_start - 8.0, y_end - 8.0, travel, forest_h)
                * mix(0.68, 1.32, noise) * bank * full_scale;
        }
        var dust_path = 0.0;
        if has_dust {
            dust_path = desert_dust * exp_layer_path(y_start - 4.0, y_end - 4.0, travel, 18.0)
                * mix(0.75, 1.25, noise) * full_scale;
        }
        var dawn_path = 0.0;
        if has_dawn {
            dawn_path = dawn_mist * exp_layer_path(y_start - 1.5, y_end - 1.5, travel, 8.5)
                * smoothstep(0.25, 0.80, noise) * bank * full_scale;
        }
        let droplets = ground_path + forest_path + dust_path + dawn_path;
        let optical_depth = rayleigh * rayleigh_path + mie_extinction * mie_path + droplets;
        transmittance = exp(-optical_depth);
        let integrated = select((1.0 - transmittance) / max(optical_depth, vec3(1e-4)),
            1.0 - 0.5 * optical_depth, optical_depth < vec3(1e-4));
        ambient_rayleigh = integrated * rayleigh_path;
        ambient_mie = integrated * (mie_scattering * mie_path + ground_path + forest_path * forest_tint
            + dust_path * dust_tint + dawn_path * mist_tint);
        direct_rayleigh = ambient_rayleigh;
        direct_mie = ambient_mie;
    } else {
        let steps = u32(clamp(4.0 + 0.008 * travel, 4.0, 5.0));
        let step_length = travel / f32(steps);
        let step_scale = step_length * fog_strength * sky_access;
        let half_step_scale = 0.5 * step_scale;
        let inv_h = 1.0 / h;
        let inv_forest_h = 1.0 / forest_h;
        var along = step_length * jitter;
        let dz = ray.y * step_length;
        var y0 = y_start;
        var profile0 = select(0.0, exp(-max(y0, 0.0) * inv_h), has_ground);
        for (var step = 0u; step < steps; step += 1u) {
            let position = ray * along;
            let world_y = frame.camera_position.y + position.y - FOG_SEA_LEVEL;
            let world_xz = frame.camera_position.xz + position.xz;
            let noise = textureSampleLevel(wave_noise, wave_noise_sampler, world_xz * 0.001 + drift, 0.0).a;
            let d_rayleigh = exp(-max(world_y - 30.0, 0.0) * (1.0 / 43.3)) * half_step_scale;
            let d_mie = exp(-max(world_y - 7.0, 0.0) * (1.0 / 12.0)) * mix(0.80, 1.20, noise) * half_step_scale;
            var ground_step = 0.0;
            if has_ground {
                let y1 = y0 + dz;
                let profile1 = exp(-max(y1, 0.0) * inv_h);
                var mean_profile = 0.5 * (profile0 + profile1);
                if abs(dz) > 0.001 * h {
                    mean_profile = clamp((min(y1, 0.0) - min(y0, 0.0) + h * (profile0 - profile1)) / dz, 0.0, 1.0);
                }
                y0 = y1;
                profile0 = profile1;
                ground_step = layer.x * mean_profile * step_scale;
            }
            var forest_step = 0.0;
            if has_forest {
                let bank = 0.72 + 0.28 * sin(world_xz.x * 0.011 + cos(world_xz.y * 0.009));
                forest_step = forest.x * exp(-max(world_y - 8.0, 0.0) * inv_forest_h)
                    * mix(0.68, 1.32, noise) * bank * step_scale;
            }
            var dust_step = 0.0;
            if has_dust {
                dust_step = desert_dust * exp(-max(world_y - 4.0, 0.0) * (1.0 / 18.0))
                    * mix(0.75, 1.25, noise) * step_scale;
            }
            var dawn_step = 0.0;
            if has_dawn {
                let bank = 0.65 + 0.35 * sin(world_xz.x * 0.017 + cos(world_xz.y * 0.013) + frame.time * 0.025);
                dawn_step = dawn_mist * exp(-max(world_y - 1.5, 0.0) * (1.0 / 8.5))
                    * smoothstep(0.25, 0.80, noise) * bank * step_scale;
            }
            let droplets = ground_step + forest_step + dust_step + dawn_step;
            let optical_depth = rayleigh * d_rayleigh + mie_extinction * d_mie + droplets;
            let step_transmittance = exp(-optical_depth);
            let integrated = select((1.0 - step_transmittance) / max(optical_depth, vec3(1e-4)),
                1.0 - 0.5 * optical_depth, optical_depth < vec3(1e-4));
            let visible = transmittance * integrated;
            let rayleigh_step = visible * d_rayleigh;
            let mie_step = visible * (mie_scattering * d_mie + ground_step + forest_step * forest_tint
                + dust_step * dust_tint + dawn_step * mist_tint);
            let sun = fog_shadow(position);
            ambient_rayleigh += rayleigh_step;
            ambient_mie += mie_step;
            direct_rayleigh += rayleigh_step * sun;
            direct_mie += mie_step * sun;
            transmittance *= step_transmittance;
            along += step_length;
        }
    }

    let ambient = 2.0 * PHOTON_ISOTROPIC * photon_ambient_irradiance()
        * (ambient_rayleigh * rayleigh * vec3(0.95, 0.99, 1.06) + ambient_mie);
    let cosine = clamp(dot(ray, frame.light_direction), -1.0, 1.0);
    let beam_warmth = mix(vec3(0.94, 0.98, 1.05), vec3(1.10, 1.01, 0.90), smoothstep(-0.25, 0.78, cosine));
    var direct = vec3(0.0);
    var scatter_amt = 1.0;
    var aniso = 1.0;
    for (var o = 0u; o < 3u; o += 1u) {
        var mie_p = 0.7 * photon_phase(cosine, 0.5 * aniso) + 0.3 * photon_phase(cosine, -0.2 * aniso);
        if o == 0u {
            mie_p = 0.55 * photon_phase(cosine, 0.74) + 0.30 * draine_phase(cosine, 0.60, 12.0) + 0.15 * photon_phase(cosine, -0.20);
        }
        direct += scatter_amt * (direct_rayleigh * rayleigh * PHOTON_ISOTROPIC + direct_mie * (mie_p * beam_warmth));
        scatter_amt *= 0.5;
        aniso *= 0.7;
    }
    direct *= light * (1.0 - 0.52 * frame.rain);
    let total_scatter = ambient + direct * (1.0 + evening_glow);
    let visibility = clamp(1.0 - frame.blindness - frame.darkness, 0.0, 1.0);
    return AirFog(total_scatter * visibility, transmittance);
}

fn exp_layer_path_p0(y0: f32, y1: f32, travel: f32, scale_height: f32, p0: f32) -> f32 {
    if y0 <= 0.0 && y1 <= 0.0 {
        return travel;
    }
    let dz = y1 - y0;
    if abs(dz) <= 0.001 * scale_height {
        return travel * p0;
    }
    let p1 = exp(-max(y1, 0.0) / scale_height);
    let mean_profile = clamp((min(y1, 0.0) - min(y0, 0.0) + scale_height * (p0 - p1)) / dz, 0.0, 1.0);
    return travel * mean_profile;
}

// Fast exact closed-form analytic air-fog transmittance reading precomputed frame-uniform
// coefficients + camera-altitude p0 exponentials from sky_lighting (zero wave_noise fetch,
// half the exp() calls, uniform zero-layer skipping).
fn air_fog_transmittance(ray: vec3<f32>, distance: f32, sky_access: f32) -> vec3<f32> {
    if distance <= 0.0 {
        return vec3(1.0);
    }
    let fp_a = textureLoad(sky_lighting, FOG_PARAMS_A_CELL, 0);
    let fp_b = textureLoad(sky_lighting, FOG_PARAMS_B_CELL, 0);
    let fp_c = textureLoad(sky_lighting, FOG_PARAMS_C_CELL, 0);
    let rayleigh = fp_a.rgb * INV_1024;
    let mie = fp_a.a * INV_1024;
    let desert_dust = fp_b.g * INV_1024;
    let dawn_mist = fp_b.b * INV_1024;

    let forest = textureLoad(sky_lighting, FOREST_FOG_CELL, 0).xyz;
    let y_start = frame.camera_position.y - FOG_SEA_LEVEL;
    let y_end = y_start + ray.y * distance;
    let full_scale = fog_strength * sky_access;
    let density_scale = 0.5 * full_scale;
    let rayleigh_path = exp_layer_path_p0(y_start - 30.0, y_end - 30.0, distance, 43.3, fp_c.g) * density_scale;
    let mie_path = exp_layer_path_p0(y_start - 7.0, y_end - 7.0, distance, 12.0, fp_c.b) * density_scale;

    var droplets = 0.0;
    if forest.x > 1e-5 {
        droplets += forest.x * exp_layer_path_p0(y_start - 8.0, y_end - 8.0, distance, max(forest.y, 10.0), fp_c.a) * full_scale;
    }
    if desert_dust > 1e-5 {
        droplets += desert_dust * exp_layer_path(y_start - 4.0, y_end - 4.0, distance, 18.0) * full_scale;
    }
    if dawn_mist > 1e-5 {
        droplets += dawn_mist * exp_layer_path(y_start - 1.5, y_end - 1.5, distance, 8.5) * (0.55 * full_scale);
    }
    let optical_depth = rayleigh * rayleigh_path + mie * mie_path + droplets;
    return exp(-optical_depth);
}
