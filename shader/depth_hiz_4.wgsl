// Single-pass 2-tier Linear-Z Hierarchical Depth Pyramid (scale = 0.25):
// Exploits Reversed-Z monotonicity (larger raw depth = closer linear-Z) to reduce the 4x4
// and 12x12 min-Z tiers to 2 raw-depth reductions + 2 linear-Z divisions (instead of 20!).
//   .r = 4x4 min linear-Z (closest occluder for medium-range shadow rays, 0 = sky)
//   .g = 12x12 dilated min linear-Z (closest occluder for long-range mountain shadow rays)
//   .b = 4x4 average linear-Z (4-tap sub-sampled for macro valley/ridge AO)
fn post(input: PostInput) -> vec4<f32> {
    if frame.dimension != 0 || (!shadows && contact_ao <= 0.0 && !terrain_reflections) {
        return vec4(0.0);
    }
    let full_size = vec2<i32>(textureDimensions(scene_depth));
    let full_f = vec2<f32>(full_size);
    let inv_full = 1.0 / full_f;
    let max_px = full_size - 1;
    let hiz_size = vec2<i32>(max(vec2(1.0), floor(full_f * 0.25)));
    let cell = clamp(vec2<i32>(input.uv * vec2<f32>(hiz_size)), vec2(0), hiz_size - 1);
    let base = cell * 4;
    let base_f = vec2<f32>(base);
    let max_uv_px = full_f - vec2(1.0);

    // 4 hardware textureGather ops read all 16 depths of the 4x4 tile (4x fewer depth fetches).
    let g00 = textureGather(scene_depth, scattering_atlas_sampler, min(base_f + vec2(1.0, 1.0), max_uv_px) * inv_full);
    let g10 = textureGather(scene_depth, scattering_atlas_sampler, min(base_f + vec2(3.0, 1.0), max_uv_px) * inv_full);
    let g01 = textureGather(scene_depth, scattering_atlas_sampler, min(base_f + vec2(1.0, 3.0), max_uv_px) * inv_full);
    let g11 = textureGather(scene_depth, scattering_atlas_sampler, min(base_f + vec2(3.0, 3.0), max_uv_px) * inv_full);

    let m4 = max(max(g00, g10), max(g01, g11));
    let max_d4 = max(max(m4.x, m4.y), max(m4.z, m4.w));

    let zeros = vec4(0.0);
    let ones = vec4(1.0);
    let hits4 = select(zeros, ones, g00 > zeros) + select(zeros, ones, g10 > zeros)
        + select(zeros, ones, g01 > zeros) + select(zeros, ones, g11 > zeros);
    let hit_cnt = dot(hits4, ones);

    // 1 representative tap per 2x2 quadrant for smooth macro valley AO average-Z (zero extra loads).
    var sum_z = 0.0;
    var z_cnt = 0.0;
    if g00.w > 0.0 { sum_z += linear_z(g00.w); z_cnt += 1.0; }
    if g10.x > 0.0 { sum_z += linear_z(g10.x); z_cnt += 1.0; }
    if g01.y > 0.0 { sum_z += linear_z(g01.y); z_cnt += 1.0; }
    if g11.z > 0.0 { sum_z += linear_z(g11.z); z_cnt += 1.0; }

    var max_d12 = max_d4;
    let center = base + vec2(2, 2);
    max_d12 = max(max_d12, textureLoad(scene_depth, clamp(center + vec2(4, 0), vec2(0), max_px), 0));
    max_d12 = max(max_d12, textureLoad(scene_depth, clamp(center + vec2(-4, 0), vec2(0), max_px), 0));
    max_d12 = max(max_d12, textureLoad(scene_depth, clamp(center + vec2(0, 4), vec2(0), max_px), 0));
    max_d12 = max(max_d12, textureLoad(scene_depth, clamp(center + vec2(0, -4), vec2(0), max_px), 0));

    let out_z4 = select(0.0, linear_z(max_d4), max_d4 > 0.0);
    let out_z12 = select(0.0, linear_z(max_d12), max_d12 > 0.0);
    let avg_z = select(out_z4, sum_z / z_cnt, z_cnt > 0.0);
    return vec4(out_z4, out_z12, avg_z, hit_cnt * (1.0 / 16.0));
}
