override fog_strength: f32 = 0.85;

// APSF heavy-tailed Lorentzian skirt (0.25x): 5-tap Dual-Kawase blur of premultiplied
// vec4(color * w, w) from ssms_core (step = 8.5 px).
fn post(input: PostInput) -> vec4<f32> {
    if frame.dimension != 0 || (!use_underwater_fog() && fog_strength <= 0.0) {
        return vec4(0.0);
    }
    let step_uv = 8.5 / vec2<f32>(textureDimensions(ssms_core));
    var acc = 4.0 * textureSampleLevel(ssms_core, linear_sampler, input.uv, 0.0);
    acc += textureSampleLevel(ssms_core, linear_sampler, input.uv + vec2(-step_uv.x, -step_uv.y), 0.0);
    acc += textureSampleLevel(ssms_core, linear_sampler, input.uv + vec2(step_uv.x, -step_uv.y), 0.0);
    acc += textureSampleLevel(ssms_core, linear_sampler, input.uv + vec2(-step_uv.x, step_uv.y), 0.0);
    acc += textureSampleLevel(ssms_core, linear_sampler, input.uv + vec2(step_uv.x, step_uv.y), 0.0);
    return acc * 0.125;
}
