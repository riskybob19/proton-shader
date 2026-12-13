fn atmosphere_sample(direction: vec3<f32>) -> vec4<f32> {
    let azimuth = atan2(direction.x, direction.z + 1e-8) / TAU + 0.5;
    let elevation = 0.5 + 0.5 * sign(direction.y) * sqrt(min(abs(direction.y), 1.0));
    let texel = vec2(
        1.0 + azimuth * f32(SKY_AZIMUTH_TEXELS),
        0.5 + elevation * f32(SKY_ELEVATION_TEXELS - 1u),
    );
    let uv = texel / vec2<f32>(textureDimensions(sky_lighting));
    return textureSampleLevel(sky_lighting, cloud_noise_atlas_sampler, uv, 0.0);
}

fn atmosphere(direction: vec3<f32>) -> vec3<f32> {
    return atmosphere_sample(direction).rgb;
}

fn direct_atmosphere_light() -> vec3<f32> {
    return textureLoad(sky_lighting, vec2(0, SKY_LIGHT_ROW), 0).rgb;
}

fn ambient_atmosphere_light() -> vec3<f32> {
    return textureLoad(sky_lighting, vec2(1, SKY_LIGHT_ROW), 0).rgb;
}

// Hemispherical Lambertian irradiance scale matching sky_lighting dome bake.
const SKY_IRRADIANCE_SCALE: f32 = PI * 1.005;

fn sky_ambient_irradiance() -> vec3<f32> {
    return ambient_atmosphere_light() * SKY_IRRADIANCE_SCALE;
}

fn solar_atmosphere_light() -> vec3<f32> {
    return textureLoad(sky_lighting, vec2(2, SKY_LIGHT_ROW), 0).rgb;
}

fn regional_ground_albedo() -> vec3<f32> {
    let g = textureLoad(sky_lighting, GROUND_ALBEDO_CELL, 0);
    return select(vec3(0.14, 0.17, 0.10), g.rgb, g.a > 0.5);
}

// Asymmetric rain transition state (computed in atmosphere_compute.wgsl):
//   .x = rain_cloud (fast ~6.5s attack with early lead, slow ~45s clearing)
//   .y = rain_fog   (fast ~8s attack, slow ~35s mist decay for post-rain god rays)
//   .z = rain_light (fast ~7s attack, medium ~22s recovery so sunbeams pierce parting clouds)
//   .w = rain_wet   (fast ~9s attack, slow ~60s evaporation for glistening post-rain puddles)
fn rain_state() -> vec4<f32> {
    if frame.dimension != 0 {
        return vec4(frame.rain, frame.rain, frame.rain, frame.wetness);
    }
    let rain_meta = textureLoad(sky_lighting, RAIN_RATE_CELL, 0);
    if rain_meta.w < 0.5 {
        return vec4(frame.rain, frame.rain, frame.rain, frame.wetness);
    }
    return clamp(textureLoad(sky_lighting, RAIN_STATE_CELL, 0), vec4(0.0), vec4(1.0));
}

fn rain_cloud() -> f32 {
    return rain_state().x;
}

fn rain_fog() -> f32 {
    return rain_state().y;
}

fn rain_light() -> f32 {
    return rain_state().z;
}

fn rain_wet() -> f32 {
    return rain_state().w;
}

fn rain_transition_rate() -> f32 {
    if frame.dimension != 0 {
        return 0.0;
    }
    let rain_meta = textureLoad(sky_lighting, RAIN_RATE_CELL, 0);
    return select(0.0, clamp(rain_meta.x, 0.0, 1.0), rain_meta.w > 0.5);
}
