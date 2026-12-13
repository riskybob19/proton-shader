override bloom_strength: f32 = 0.14;

// Stage 2 (0.5x -> 0.25x): Jorge Jimenez (SIGGRAPH 2014, CoD:AW) 13-tap downsample filter.
// Five overlapping 2x2 bilinear boxes suppress sub-pixel torch/star flickering and aliasing
// while preserving .a scene-scattering energy.
fn post(input: PostInput) -> vec4<f32> {
    if bloom_strength <= 0.0 {
        return vec4(0.0);
    }

    let t = 1.0 / vec2<f32>(textureDimensions(bloom_near));
    let uv = input.uv;

    // Center + 4 inner diagonals (weight 0.125 each -> 0.625 total)
    let e = textureSampleLevel(bloom_near, linear_sampler, uv, 0.0);
    let j = textureSampleLevel(bloom_near, linear_sampler, uv + vec2(-t.x, -t.y), 0.0);
    let k = textureSampleLevel(bloom_near, linear_sampler, uv + vec2( t.x, -t.y), 0.0);
    let l = textureSampleLevel(bloom_near, linear_sampler, uv + vec2(-t.x,  t.y), 0.0);
    let m = textureSampleLevel(bloom_near, linear_sampler, uv + vec2( t.x,  t.y), 0.0);

    // 4 outer cardinals (weight 0.0625 each -> 0.25 total)
    let b = textureSampleLevel(bloom_near, linear_sampler, uv + vec2( 0.0, -2.0 * t.y), 0.0);
    let d = textureSampleLevel(bloom_near, linear_sampler, uv + vec2(-2.0 * t.x,  0.0), 0.0);
    let f = textureSampleLevel(bloom_near, linear_sampler, uv + vec2( 2.0 * t.x,  0.0), 0.0);
    let h = textureSampleLevel(bloom_near, linear_sampler, uv + vec2( 0.0,  2.0 * t.y), 0.0);

    // 4 outer corners (weight 0.03125 each -> 0.125 total)
    let a = textureSampleLevel(bloom_near, linear_sampler, uv + vec2(-2.0 * t.x, -2.0 * t.y), 0.0);
    let c = textureSampleLevel(bloom_near, linear_sampler, uv + vec2( 2.0 * t.x, -2.0 * t.y), 0.0);
    let g = textureSampleLevel(bloom_near, linear_sampler, uv + vec2(-2.0 * t.x,  2.0 * t.y), 0.0);
    let i = textureSampleLevel(bloom_near, linear_sampler, uv + vec2( 2.0 * t.x,  2.0 * t.y), 0.0);

    return (e + j + k + l + m) * 0.125
        + (b + d + f + h) * 0.0625
        + (a + c + g + i) * 0.03125;
}
