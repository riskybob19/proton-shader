fn cloud_ground_map(uv: vec2<f32>) -> vec2<f32> {
    let cell = vec2(0.5) + uv * vec2(CLOUD_MAP_WIDTH - 1.0, CLOUD_MAP_HEIGHT - 1.0)
        + CLOUD_MAP_ORIGIN;
    return textureSampleLevel(cloud_aux, cloud_noise_atlas_sampler,
        cell / vec2<f32>(textureDimensions(cloud_aux)), 0.0).rg;
}

// Camera-centered radially warped cloud shadow map (1 bilinear fetch across 0..4 km,
// zero per-pixel procedural FBM fallback so clouds.wgsl is completely decoupled from [material]).
fn cloud_shadow(position: vec3<f32>) -> f32 {
    if cloud_cover <= 0.0 || frame.light_direction.y <= 0.05 {
        return 1.0;
    }
    let world_y = frame.camera_position.y + position.y;
    if world_y >= CLOUD_TOP {
        return 1.0;
    }
    let projected = position.xz - frame.light_direction.xz * (position.y / frame.light_direction.y);
    let shadow = cloud_ground_map(cloud_shadow_map_uv(projected)).r;
    if world_y > CLOUD_BASE - 8.0 {
        return mix(shadow, 1.0, smoothstep(CLOUD_BASE - 8.0, CLOUD_TOP, world_y));
    }
    return shadow;
}

fn cloud_shadow_fast(position: vec3<f32>) -> f32 {
    return cloud_shadow(position);
}
