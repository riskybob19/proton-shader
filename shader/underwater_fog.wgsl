struct JerlovOptics {
    absorption: vec3<f32>,
    scattering: vec3<f32>,
    extinction: vec3<f32>,
    turbidity: f32,
    cdom: f32,
}

// Derive continuous Jerlov Oceanic I..III -> Coastal 1C..7C underwater optics
// from Minecraft's live biome-blended underwater fog_color + temperature + downfall.
fn jerlov_underwater_optics() -> JerlovOptics {
    var turbidity = 0.22;
    var cdom = 0.14;
    if biome_water_tint {
        let fog_c = clamp(frame.fog_color, vec3(0.01), vec3(1.0));
        let fog_sum = max(fog_c.r + fog_c.g + fog_c.b, 0.02);
        let g_norm = fog_c.g / fog_sum;
        let b_norm = fog_c.b / fog_sum;
        // Swamps / mangroves have green/olive underwater fog (g >= b) + high humidity.
        let swamp_cue = smoothstep(0.0, 0.22, g_norm - b_norm * 0.85)
            * smoothstep(0.35, 0.85, frame.downfall + 0.25);
        // Warm tropical oceans have bright cyan-turquoise fog (balanced high G and B) & warm temp.
        let warm_cue = smoothstep(0.45, 0.90, frame.temperature)
            * smoothstep(0.28, 0.44, g_norm) * (1.0 - swamp_cue);
        // Cold / frozen oceans are deeper slate-blue.
        let cold_cue = 1.0 - smoothstep(0.05, 0.45, frame.temperature);

        turbidity = clamp(0.24 - 0.13 * warm_cue + 0.08 * cold_cue + 0.46 * swamp_cue, 0.06, 0.88);
        cdom = clamp(0.14 - 0.08 * warm_cue + 0.06 * cold_cue + 0.64 * swamp_cue, 0.02, 0.92);
    }
    let a = vec3(
        0.24 + 0.10 * turbidity + 0.08 * cdom,
        0.085 + 0.055 * turbidity + 0.095 * cdom,
        0.042 + 0.040 * turbidity + 0.240 * cdom,
    );
    let b_base = 0.016 + 0.095 * turbidity;
    let b = b_base * vec3(
        0.78 + 0.16 * cdom,
        1.02 + 0.08 * cdom,
        1.16 - 0.30 * cdom,
    );
    return JerlovOptics(a, b, a + b, turbidity, cdom);
}

// Fast 2-iteration rotated Lagrangian caustic fold kernel aligned with water.wgsl
// so volumetric underwater god-ray curtains match the seabed caustic web.
fn underwater_caustic_curtain(coord: vec2<f32>, t: f32) -> f32 {
    let rot = mat2x2<f32>(vec2(0.9563, 0.2924), vec2(-0.2924, 0.9563));
    let p = fract((rot * coord) * 0.145) * TAU;
    var i = p;
    var sum = 1.0;
    for (var n = 0u; n < 2u; n += 1u) {
        let tn = t * (1.0 - 2.4 / f32(n + 1u));
        i = p + vec2(cos(tn - i.x) + sin(tn + i.y), sin(tn - i.y) + cos(tn + i.x));
        let sx = sin(i.x + tn);
        let cy = cos(i.y + tn);
        sum += abs(sx * cy) * (0.8474576 * inverseSqrt(sx * sx + cy * cy + 1e-5));
    }
    let u = sum * 0.333333;
    let c = clamp(1.14 - u * sqrt(u), 0.0, 1.0);
    return c * c * c;
}

// Photon uses separate absorption and scattering below the waterline.
fn raymarch_underwater(ray: vec3<f32>, distance: f32, jitter: f32) -> AirFog {
    let travel = min(distance, 64.0);
    if travel <= 0.0 {
        return AirFog(vec3(0.0), vec3(1.0));
    }
    let jerlov = jerlov_underwater_optics();
    let extinction = jerlov.extinction;
    let scattering_rgb = jerlov.scattering;
    let access = smoothstep(0.02, 0.9, frame.eye_light_smooth.y);
    // Localized underwater blocklight scatter (sea lanterns, magma, conduits, pickles).
    let block_e = frame.eye_light_smooth.x * frame.eye_light_smooth.x;
    let local_light = vec3(0.18, 0.14, 0.095) * block_e;
    let water_fill = local_light + vec3(0.020, 0.043, 0.057) * frame.night_vision;

    // Exact Snell-refracted underwater sun direction (n_water = 1.333).
    let sun_y = clamp(frame.light_direction.y, 0.05, 1.0);
    let refr_sun = normalize(vec3(
        frame.light_direction.x * 0.75,
        sqrt(max(0.05, 1.0 - 0.5625 * (1.0 - sun_y * sun_y))),
        frame.light_direction.z * 0.75,
    ));
    let refr_offset = refr_sun.xz / max(0.32, refr_sun.y);

    // Use Horizon's real water surface plane when above the camera; fall back smoothly for deep/cave pools.
    let has_plane = frame.water_plane > frame.camera_position.y - 0.25
        && frame.water_plane < frame.camera_position.y + 80.0;
    let surface_y = select(max(62.88, frame.camera_position.y + 0.5), frame.water_plane, has_plane);
    let wind_t = frame.time * 0.52;

    let steps = u32(clamp(8.0 + travel * 0.24, 8.0, 20.0));
    let step_size = travel / f32(steps);
    let transmission = exp(-extinction * step_size);
    let integral = scattering_rgb * (1.0 - transmission) / extinction;
    let cos_vl = clamp(dot(ray, refr_sun), -1.0, 1.0);
    let petzold = 0.45 * photon_phase(cos_vl, 0.84) + 0.55 * photon_phase(cos_vl, 0.35);
    let direct = direct_atmosphere_light() * (cloud_shadow(vec3(0.0)) * access) * petzold;
    let ambient = photon_ambient_irradiance() * PHOTON_ISOTROPIC * access;
    let curtain_gain = select(0.0, wave_strength * (1.0 - 0.65 * frame.rain), water_caustics);
    var result = AirFog(vec3(0.0), vec3(1.0));
    for (var i = 0u; i < steps; i += 1u) {
        let point = ray * ((f32(i) + jitter) * step_size);
        let world = frame.camera_position + point;
        let col_depth = max(0.0, surface_y - world.y) + (1.0 - access) * 10.0;
        let light_through_water = exp(-extinction * (col_depth / max(0.32, refr_sun.y)));
        var visibility = 1.0;
        if pack_shadow_active() && access > 0.01 {
            let shadow = pack_shadow_position(point);
            if all(shadow >= vec3(0.0)) && all(shadow <= vec3(1.0)) {
                visibility = pack_shadow_compare(shadow.xy, shadow.z, false);
            }
        }
        var shafts = 1.0;
        if curtain_gain > 0.005 {
            let surf_xz = world.xz + refr_offset * col_depth;
            let beam = underwater_caustic_curtain(surf_xz, wind_t);
            shafts = 1.0 + curtain_gain * exp(-0.075 * col_depth) * (beam * 2.15 - 0.30);
        }
        let light = water_fill + ambient * sqrt(light_through_water)
            + direct * light_through_water * (visibility * shafts);
        result.scattering += result.transmittance * integral * light;
        result.transmittance *= transmission;
    }
    return result;
}
