override volumetric_clouds: bool = true;
override full_res_clouds: bool = true;

// Horizon supplies the opaque background directly to its forward pass. Rebuild
// a thin dielectric layer behind glass/ice, and sample full-res screen-space clouds
// (traced against opaque_depth) when looking through glass/ice at the open sky.
fn refract_translucent(input: MaterialInput, normal: vec3<f32>, dielectric: vec3<f32>, ice: bool,
    material_color: vec4<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(opaque_depth));
    let texel = water_pixel(input.screen, size);
    let depth = textureLoad(opaque_depth, texel, 0);
    if depth <= 0.0 {
        if frame.dimension == 0 && frame.eye_in < 2u && volumetric_clouds && cloud_cover > 0.0 {
            let view = normalize(input.position + vec3(0.000001, 0.0, 0.0));
            let prev_clip = frame.previous_view_projection * vec4(view, 0.0);
            var sc_uv = input.screen;
            if prev_clip.w > 1e-4 {
                let reproj = 0.5 + (prev_clip.xy / prev_clip.w) * vec2(0.5, -0.5);
                if all(reproj >= vec2(0.0)) && all(reproj <= vec2(1.0)) {
                    sc_uv = reproj;
                }
            }
            let sc_tex_size = vec2<i32>(textureDimensions(cloud_screen_history_previous));
            let sc_size = select(max(sc_tex_size / 2, vec2(1)), sc_tex_size, use_full_res_clouds(full_res_clouds, sc_tex_size));
            let sc_px = clamp(vec2<i32>(sc_uv * vec2<f32>(sc_size)), vec2(0), sc_size - 1);
            let raw = unpack4x8unorm(textureLoad(cloud_screen_history_previous, sc_px, 0).x);
            if raw.a >= 0.01 {
                let e2 = clamp(raw.rgb * raw.rgb, vec3(0.0), vec3(0.994));
                let sc_rgb = (1.5 * e2) / max(vec3(1.0) - e2, vec3(0.006));
                let sc_a = clamp((raw.a - 0.02) * (1.0 / 0.98), 0.0, 1.0);
                let transmitted = atmosphere(view) * sc_a + sc_rgb;
                let eta = select(1.0 / 1.50, 1.0 / 1.31, ice);
                let tint = mix(vec3(1.0), clamp(dielectric, vec3(0.08), vec3(1.0)), select(0.28, 0.44, ice));
                let reflection_dir = reflect(view, normal);
                let fresnel = water_fresnel(clamp(dot(-view, normal), 0.0, 1.0), eta);
                let reflection = environment_radiance(reflection_dir) * smoothstep(0.45, 0.95, input.light.y);
                let opacity = clamp(material_color.a, 0.0, 1.0);
                let base = mix(transmitted * tint, material_color.rgb, opacity);
                return vec4(mix(base, reflection + material_color.rgb * 0.38, fresnel), 1.0);
            }
        }
        return material_color;
    }
    if !translucent_refraction {
        return material_color;
    }

    let position = (frame.view * vec4(input.position, 1.0)).xyz;
    let behind = water_view_position(water_ndc(texel, size), depth);
    let gap = position.z - behind.z;
    if gap <= 0.045 { return material_color; }

    let view = normalize(input.position + vec3(0.000001, 0.0, 0.0));
    let eta = select(1.0 / 1.50, 1.0 / 1.31, ice);
    let refracted = refract(view, normal, eta);
    let bend = (frame.view * vec4(refracted - view, 0.0)).xyz;
    let projected = frame.projection * vec4(behind + bend * min(gap, 2.5) * 0.17, 1.0);
    if projected.w <= 0.01 { return material_color; }

    let offset = water_limit_offset(projected.xy / projected.w / WATER_UV_TO_NDC + 0.5 - input.screen, 0.012);
    let uv = input.screen + offset * water_screen_edge(input.screen, 0.065);
    let refracted_texel = water_pixel(uv, size);
    let shifted_depth = textureLoad(opaque_depth, refracted_texel, 0);
    let shifted = water_view_position(water_ndc(refracted_texel, size), max(shifted_depth, 1e-6));
    let same_layer = abs(shifted.z - behind.z) < max(0.35, 0.045 * gap);
    var transmitted = textureLoad(opaque_color, texel, 0).rgb;
    if shifted_depth > 0.0 && shifted.z < position.z - 0.035 && same_layer {
        transmitted = textureLoad(opaque_color, refracted_texel, 0).rgb;
    }
    transmitted = reflected_aerial_color(transmitted, view, gap, input.light.y);
    let tint = mix(vec3(1.0), clamp(dielectric, vec3(0.08), vec3(1.0)), select(0.28, 0.44, ice));
    let reflection_dir = reflect(view, normal);
    let fresnel = water_fresnel(clamp(dot(-view, normal), 0.0, 1.0), eta);
    let reflection = environment_radiance(reflection_dir) * smoothstep(0.45, 0.95, input.light.y);
    let opacity = clamp(material_color.a, 0.0, 1.0);
    let base = mix(transmitted * tint, material_color.rgb, opacity);
    return vec4(mix(base, reflection + material_color.rgb * 0.38, fresnel), 1.0);
}
