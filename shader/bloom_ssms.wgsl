override bloom_strength: f32 = 0.14;

// Stage 4 (0.25x): Vertical 21-tap separable bilinear-paired optical PSF completing the
// 441-tap circular 2D Gaussian+Lorentzian glare halo started in bloom_far.wgsl.
fn post(input: PostInput) -> vec4<f32> {
    if bloom_strength <= 0.0 {
        return vec4(0.0);
    }
    let dy = vec2(0.0, 1.0 / f32(textureDimensions(bloom_far).y));
    let uv = input.uv;

    var acc = textureSampleLevel(bloom_far, linear_sampler, uv, 0.0) * 0.116160;
    acc += (textureSampleLevel(bloom_far, linear_sampler, uv + dy * 1.461218, 0.0)
          + textureSampleLevel(bloom_far, linear_sampler, uv - dy * 1.461218, 0.0)) * 0.204474;
    acc += (textureSampleLevel(bloom_far, linear_sampler, uv + dy * 3.420371, 0.0)
          + textureSampleLevel(bloom_far, linear_sampler, uv - dy * 3.420371, 0.0)) * 0.127042;
    acc += (textureSampleLevel(bloom_far, linear_sampler, uv + dy * 5.405886, 0.0)
          + textureSampleLevel(bloom_far, linear_sampler, uv - dy * 5.405886, 0.0)) * 0.062194;
    acc += (textureSampleLevel(bloom_far, linear_sampler, uv + dy * 7.422051, 0.0)
          + textureSampleLevel(bloom_far, linear_sampler, uv - dy * 7.422051, 0.0)) * 0.030505;
    acc += (textureSampleLevel(bloom_far, linear_sampler, uv + dy * 9.442971, 0.0)
          + textureSampleLevel(bloom_far, linear_sampler, uv - dy * 9.442971, 0.0)) * 0.017704;
    return acc;
}
