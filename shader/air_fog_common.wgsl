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

// Virtual fog-filled sea-level horizon plane distance for open-sky / unloaded void rays:
// smoothly extends downward rays (ray.y < 0) across a virtual Y=63 plane filled with
// atmospheric mist so unloaded space beyond rendered chunks matches border_fog_color
// seamlessly with zero dark band below the horizon.
fn air_fog_sky_distance(ray: vec3<f32>) -> f32 {
    let base_dist = max(frame.render_distance, 32.0);
    if ray.y >= 0.0 {
        return base_dist;
    }
    let cam_above = max(frame.camera_position.y - FOG_SEA_LEVEL, 0.0);
    let plane_hit = clamp(cam_above / max(-ray.y, 0.004), base_dist, max(base_dist * 1.85, 640.0));
    let below_w = smoothstep(0.0, -0.06, ray.y);
    return mix(base_dist, plane_hit, below_w);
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
    let cast_shadow = !sky && light_is_visible && (shadows || (volumetric_clouds && cloud_cover > 0.0));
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
        let rayleigh_path = exp_layer_path(y_start - 24.0, y_end - 24.0, travel, 54.0) * density_scale;
        // Sample boundary-layer mist modulation at the optical centroid of the low fog layer
        // (not at 0.5 * render_distance kilometers up in empty sky, which projected periodic
        // patterns onto the overhead solar Mie halo) and fade smoothly to the spatial mean aloft.
        let layer_h = max(forest_h, 16.0);
        let eff_dist = min(0.5 * travel, min(layer_h / max(abs(ray.y), 0.04), 260.0));
        let mid_xz = frame.camera_position.xz + ray.xz * eff_dist;
        let sn = textureSampleLevel(surface_noise, surface_noise_sampler, mid_xz * 0.001 + drift, 0.0);
        let horiz_mod = 1.0 - smoothstep(0.12, 0.45, ray.y);
        let noise = mix(0.53, sn.a, horiz_mod);
        let mie_path = exp_layer_path(y_start - 5.0, y_end - 5.0, travel, 15.0) * mix(0.80, 1.20, noise) * density_scale;
        let full_scale = fog_strength * sky_access;
        var ground_path = 0.0;
        if has_ground {
            ground_path = layer.x * exp_layer_path(y_start, y_end, travel, h) * full_scale;
        }
        var bank = 0.72;
        if has_forest || has_dawn {
            bank = mix(0.72, mix(0.44, 1.00, sn.b), horiz_mod);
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
        let steps = u32(clamp(4.0 + 0.012 * travel, 4.0, 6.0));
        let step_length = travel / f32(steps);
        let step_scale = step_length * fog_strength * sky_access;
        let half_step_scale = 0.5 * step_scale;
        let dz = ray.y * step_length;
        var y_a = y_start;
        var along = step_length * jitter;
        for (var step = 0u; step < steps; step += 1u) {
            let y_b = y_a + dz;
            let position = ray * along;
            let world_xz = frame.camera_position.xz + position.xz;
            let sn = textureSampleLevel(surface_noise, surface_noise_sampler, world_xz * 0.001 + drift, 0.0);
            let noise = sn.a;
            // Integrate vertical exponential layers analytically across [y_a, y_b] so high-altitude
            // downward views match full-res air_fog_transmittance() exactly with zero midpoint error.
            let d_rayleigh = exp_layer_path(y_a - 24.0, y_b - 24.0, 1.0, 54.0) * half_step_scale;
            let d_mie = exp_layer_path(y_a - 5.0, y_b - 5.0, 1.0, 15.0) * mix(0.80, 1.20, noise) * half_step_scale;
            var ground_step = 0.0;
            if has_ground {
                ground_step = layer.x * exp_layer_path(y_a, y_b, 1.0, h) * step_scale;
            }
            var forest_step = 0.0;
            if has_forest {
                let bank = mix(0.44, 1.00, sn.b);
                forest_step = forest.x * exp_layer_path(y_a - 8.0, y_b - 8.0, 1.0, forest_h)
                    * mix(0.68, 1.32, noise) * bank * step_scale;
            }
            var dust_step = 0.0;
            if has_dust {
                dust_step = desert_dust * exp_layer_path(y_a - 4.0, y_b - 4.0, 1.0, 18.0)
                    * mix(0.75, 1.25, noise) * step_scale;
            }
            var dawn_step = 0.0;
            if has_dawn {
                let bank = mix(0.30, 1.00, sn.b);
                dawn_step = dawn_mist * exp_layer_path(y_a - 1.5, y_b - 1.5, 1.0, 8.5)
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
            let sun = fog_shadow(position, fract(jitter + f32(step) * 0.381966));
            ambient_rayleigh += rayleigh_step;
            ambient_mie += mie_step;
            direct_rayleigh += rayleigh_step * sun;
            direct_mie += mie_step * sun;
            transmittance *= step_transmittance;
            y_a = y_b;
            along += step_length;
        }
    }

    // Physical single-scatter Draine/HG + broad multiple-scatter aerosol phase (2-order analytic,
    // faster and cleaner than a 3-iteration loop while preserving golden forward sunbeam halos).
    let ambient = 2.0 * INV_FOUR_PI * sky_ambient_irradiance()
        * (ambient_rayleigh * rayleigh * vec3(0.95, 0.99, 1.06) + ambient_mie);
    let cosine = clamp(dot(ray, frame.light_direction), -1.0, 1.0);
    let beam_warmth = mix(vec3(0.94, 0.98, 1.05), vec3(1.10, 1.01, 0.90), smoothstep(-0.25, 0.78, cosine));
    let rayleigh_p = INV_FOUR_PI * (0.75 * (1.0 + cosine * cosine));
    let mie_single = 0.56 * hg_phase(cosine, 0.74) + 0.30 * draine_phase(cosine, 0.60, 12.0) + 0.14 * hg_phase(cosine, -0.22);
    let mie_multi = 0.58 * hg_phase(cosine, 0.38) + 0.42 * INV_FOUR_PI;
    let direct_r = direct_rayleigh * rayleigh * (rayleigh_p + 0.65 * INV_FOUR_PI);
    let direct_m = direct_mie * ((mie_single + 0.68 * mie_multi) * beam_warmth);
    let direct = (direct_r + direct_m) * (light * (1.0 - 0.52 * frame.rain));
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
// coefficients + camera-altitude p0 exponentials from sky_lighting (zero surface_noise fetch,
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
    let rayleigh_path = exp_layer_path_p0(y_start - 24.0, y_end - 24.0, distance, 54.0, fp_c.g) * density_scale;
    let mie_path = exp_layer_path_p0(y_start - 5.0, y_end - 5.0, distance, 15.0, fp_c.b) * density_scale;

    var droplets = 0.0;
    if forest.x > 1e-5 {
        // Match the spatial mean (0.72) of the undulating forest mist bank in raymarch_air_fog().
        droplets += forest.x * exp_layer_path_p0(y_start - 8.0, y_end - 8.0, distance, max(forest.y, 10.0), fp_c.a) * (0.72 * full_scale);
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
