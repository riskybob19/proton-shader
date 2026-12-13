override fog_strength: f32 = 0.85;

// Unthresholded, optical-depth-premultiplied APSF SSMS Core (0.25x):
// 5-tap wide Karis-stabilized downsample weighting ALL scene radiance (including overcast
// sub-1.0 mist & rain) by actual fog scatter fraction w = 1 - T_fog from fog_scattering.a.
// Stores vec4(color * w, w) so foreground objects (w ~ 0) contribute zero energy.
fn post(input: PostInput) -> vec4<f32> {
    let uw = use_underwater_fog();
    if frame.dimension != 0 || (!uw && fog_strength <= 0.0) {
        return vec4(0.0);
    }
    let texel = 1.0 / vec2<f32>(textureDimensions(taa_current));
    let depth_size = vec2<f32>(textureDimensions(scene_depth));
    let max_px = vec2<i32>(depth_size) - 1;
    let sky_w_base = clamp(0.18 + 0.52 * frame.rain + 0.18 * frame.wetness, 0.18, 0.82);

    const OFFSETS = array<vec2<f32>, 5>(
        vec2( 0.0,  0.0),
        vec2(-3.5, -3.5),
        vec2( 3.5, -3.5),
        vec2(-3.5,  3.5),
        vec2( 3.5,  3.5),
    );
    const WEIGHTS = array<f32, 5>(2.0, 1.0, 1.0, 1.0, 1.0);

    var sum_rgb = vec3(0.0);
    var sum_w = 0.0;
    var sum_k = 0.0;
    for (var tap = 0u; tap < 5u; tap += 1u) {
        let sample_uv = clamp(input.uv + OFFSETS[tap] * texel, vec2(0.001), vec2(0.999));
        let c = max(textureSampleLevel(taa_current, linear_sampler, sample_uv, 0.0).rgb, vec3(0.0));
        let luma = dot(c, frame.luminance);
        let karis = WEIGHTS[tap] / (1.0 + luma * 0.25);

        let d_px = clamp(vec2<i32>(sample_uv * depth_size), vec2(0), max_px);
        let d = textureLoad(scene_depth, d_px, 0);
        var w = 0.0;
        if d <= 0.0 {
            w = select(sky_w_base * smoothstep(0.05, 0.55, 1.0 - sample_uv.y), 0.85, uw);
        } else {
            let fog_a = textureSampleLevel(fog_scattering, linear_sampler, sample_uv, 0.0).a;
            let trans = select(1.0, clamp(fog_a, 0.0, 1.0), fog_a >= 0.0);
            w = 1.0 - trans;
        }
        sum_rgb += c * (w * karis);
        sum_w += w * karis;
        sum_k += karis;
    }
    let inv_k = 1.0 / max(sum_k, 1e-4);
    return vec4(sum_rgb * inv_k, sum_w * inv_k);
}
