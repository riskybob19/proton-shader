override bloom_strength: f32 = 0.14;

// Stage 3 (0.25x): Horizontal 21-tap separable bilinear-paired optical PSF (Gaussian core
// sigma=2.8 + Lorentzian wings gamma=6.0, p=1.35) spanning +/-40 full-res pixels in 11 fetches.
// Paired with bloom_ssms.wgsl (vertical pass) for an exact 441-tap circular 2D PSF with zero
// diagonal Kawase ghosting.
fn post(input: PostInput) -> vec4<f32> {
    if bloom_strength <= 0.0 {
        return vec4(0.0);
    }
    let dx = vec2(1.0 / f32(textureDimensions(bloom_wide).x), 0.0);
    let uv = input.uv;

    var acc = textureSampleLevel(bloom_wide, linear_sampler, uv, 0.0) * 0.116160;
    acc += (textureSampleLevel(bloom_wide, linear_sampler, uv + dx * 1.461218, 0.0)
          + textureSampleLevel(bloom_wide, linear_sampler, uv - dx * 1.461218, 0.0)) * 0.204474;
    acc += (textureSampleLevel(bloom_wide, linear_sampler, uv + dx * 3.420371, 0.0)
          + textureSampleLevel(bloom_wide, linear_sampler, uv - dx * 3.420371, 0.0)) * 0.127042;
    acc += (textureSampleLevel(bloom_wide, linear_sampler, uv + dx * 5.405886, 0.0)
          + textureSampleLevel(bloom_wide, linear_sampler, uv - dx * 5.405886, 0.0)) * 0.062194;
    acc += (textureSampleLevel(bloom_wide, linear_sampler, uv + dx * 7.422051, 0.0)
          + textureSampleLevel(bloom_wide, linear_sampler, uv - dx * 7.422051, 0.0)) * 0.030505;
    acc += (textureSampleLevel(bloom_wide, linear_sampler, uv + dx * 9.442971, 0.0)
          + textureSampleLevel(bloom_wide, linear_sampler, uv - dx * 9.442971, 0.0)) * 0.017704;
    return acc;
}
