fn post(input: PostInput) -> vec4<f32> {
    if !use_volume_composite() {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    let depth = input.depth;
    // Mark open-sky half-res texels with a -1.0 sentinel so composite.wgsl never blends
    // empty sky scattering (vec3(0.0)) onto 1-pixel distant terrain silhouettes (black treetops).
    if depth <= 0.0 && !use_underwater_fog() {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    let position = fog_position(input.uv, depth);
    let ray_length = length(position);
    let distance = fog_distance(ray_length, depth);
    let ray = position / max(ray_length, 1e-6);
    let pixel = floor(input.uv * frame.resolution * 0.5);
    let fog = fog_at(ray, depth, distance, pixel);
    let mean_trans = clamp(dot(fog.transmittance, vec3(0.333333)), 0.0, 1.0);
    return vec4(fog.scattering, mean_trans);
}
