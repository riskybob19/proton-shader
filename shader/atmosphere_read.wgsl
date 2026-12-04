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
