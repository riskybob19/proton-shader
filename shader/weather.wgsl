override rain_opacity: f32 = 0.26;
override snow_opacity: f32 = 0.75;

fn weather(input: WeatherInput) -> vec4<f32> {
    if frame.dimension != 0 {
        return input.color;
    }

    let dist = length(input.position);
    let view_dir = input.position / max(dist, 0.0001);
    let exposure = mix(0.18, 1.0, input.light.y * input.light.y);

    // Analytic sky ambient & direct sun/moon lighting matched to storm/twilight/night conditions
    // (Horizon's [weather] stage does not accept `reads`, so we evaluate sky irradiance directly).
    let sun_y = frame.sun_direction.y;
    let daylight = smoothstep(-0.10, 0.42, sun_y);
    let twilight = smoothstep(-0.14, 0.06, sun_y) * (1.0 - smoothstep(0.08, 0.36, sun_y));
    let storm_desat = clamp(0.55 + 0.45 * frame.rain, 0.0, 1.0);

    let night_amb = vec3(0.022, 0.032, 0.056);
    let day_clear_amb = vec3(0.36, 0.44, 0.56);
    let day_storm_amb = vec3(0.30, 0.33, 0.37);
    let day_amb = mix(day_clear_amb, day_storm_amb, storm_desat);
    let twilight_amb = vec3(0.38, 0.24, 0.20) * (1.0 - 0.55 * frame.rain);
    let sky_amb = mix(night_amb, day_amb, daylight) + twilight_amb * (twilight * 0.45);

    let sun_col = mix(vec3(0.98, 0.52, 0.24), vec3(1.0, 0.96, 0.90), smoothstep(0.0, 0.35, sun_y));
    let moon_col = vec3(0.055, 0.075, 0.12);
    let direct_light = mix(moon_col, sun_col * (0.42 - 0.26 * frame.rain), daylight);

    // Warm torch / lantern blocklight & thunder lightning flash.
    let lx = input.light.x;
    let lx2 = lx * lx;
    let block_light = (lx2 * lx2 * 0.95 + lx2 * 0.14) * vec3(1.18, 0.56, 0.18);
    let lightning = vec3(0.78, 0.86, 1.0) * (storm_flash() * 0.45);

    // Physical forward-scattering Mie lobe (g = 0.65) for sunlit/moonlit precipitation glints.
    let cos_vl = clamp(dot(view_dir, frame.light_direction), -1.0, 1.0);
    let hg_d = max(1.0 + 0.4225 - 1.30 * cos_vl, 0.06);
    let mie_phase = min(0.5775 / (4.0 * PI * hg_d * sqrt(hg_d)), 1.8);

    // Gentle lens clearance (< 1.85 m) and storm-mist distance fade so rain feels volumetric.
    let near_fade = smoothstep(0.65, 1.85, dist);
    let far_fade = 1.0 - smoothstep(13.0, 25.0, dist);
    let sand = (1.0 - smoothstep(0.0, 0.18, frame.downfall)) * smoothstep(0.85, 1.35, frame.temperature);

    if input.snow {
        let snow_lit = sky_amb * (exposure * 1.35)
            + direct_light * (exposure * (0.30 + 0.35 * mie_phase))
            + block_light * 0.80
            + lightning * 0.85;
        let snow_tint = mix(vec3(0.95, 0.97, 1.0), vec3(0.86, 0.66, 0.38), sand * weather_wind() * 0.55);
        let snow_alpha = clamp(input.color.a * snow_opacity * smoothstep(0.45, 1.35, dist), 0.0, 0.95);
        return vec4(input.color.rgb * snow_tint * snow_lit, snow_alpha);
    }

    // Preserve the exact vanilla rain texture pattern & alpha while replacing its artificial
    // cobalt-blue chroma with clear dielectric water (IOR = 1.333) lit by sky, sun, and torches.
    let tex_luma = dot(input.color.rgb, frame.luminance);
    let tex_peak = max(input.color.r, max(input.color.g, input.color.b));
    let droplet_val = mix(tex_luma, tex_peak, 0.65);

    let rain_lit = sky_amb * (exposure * 1.08)
        + direct_light * (exposure * (0.14 + 0.58 * mie_phase))
        + block_light * 0.92
        + lightning;
    let rain_tint = mix(vec3(0.90, 0.94, 0.98), vec3(0.84, 0.63, 0.36), sand * weather_wind() * 0.55);
    let local_boost = clamp(0.82 + 0.45 * min(dot(block_light + lightning, frame.luminance), 1.4), 0.82, 1.35);
    let rain_alpha = clamp(input.color.a * rain_opacity * near_fade * far_fade * local_boost, 0.0, 0.85);

    return vec4(rain_tint * droplet_val * rain_lit, rain_alpha);
}
