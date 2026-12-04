fn pack_shadow_position(position: vec3<f32>) -> vec3<f32> {
    return shadow_position(position);
}

fn pack_shadow_size() -> vec2<i32> {
    return vec2<i32>(textureDimensions(shadow_map));
}

fn pack_shadow_depth(pixel: vec2<i32>, translucent: bool) -> f32 {
    if translucent {
        return textureLoad(shadow_map_translucent, pixel, 0);
    }
    return textureLoad(shadow_map, pixel, 0);
}

fn pack_shadow_color(pixel: vec2<i32>) -> vec4<f32> {
    return textureLoad(shadow_color, pixel, 0);
}

fn pack_shadow_compare(uv: vec2<f32>, depth: f32, translucent: bool) -> f32 {
    if translucent {
        return textureSampleCompareLevel(shadow_map_translucent, shadow_sampler, uv, depth);
    }
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, depth);
}

fn pack_shadow_gather(uv: vec2<f32>) -> vec4<f32> {
    return textureGather(shadow_map, cloud_noise_atlas_sampler, uv);
}
