override bloom_strength: f32 = 0.14;

// Stage 5 (0.25x): Tight 3x3 Jimenez tent filter merging the 441-tap circular Gaussian+Lorentzian
// halo (bloom_ssms) with a smooth medium-radius tent core from bloom_near into bloom_wide.
// Avoids sampling bloom_far (horizontal-only intermediate) so the merged PSF is 100% isotropic.
fn post(input: PostInput) -> vec4<f32> {
    if bloom_strength <= 0.0 {
        return vec4(0.0);
    }
    let uv = input.uv;

    // 3x3 Jimenez tent on bloom_ssms (radius = 1.0 texel -> silky circular outer halo)
    let ts = 1.0 / vec2<f32>(textureDimensions(bloom_ssms));
    var halo = 4.0 * textureSampleLevel(bloom_ssms, linear_sampler, uv, 0.0);
    halo += 2.0 * (
        textureSampleLevel(bloom_ssms, linear_sampler, uv + vec2(ts.x, 0.0), 0.0)
        + textureSampleLevel(bloom_ssms, linear_sampler, uv - vec2(ts.x, 0.0), 0.0)
        + textureSampleLevel(bloom_ssms, linear_sampler, uv + vec2(0.0, ts.y), 0.0)
        + textureSampleLevel(bloom_ssms, linear_sampler, uv - vec2(0.0, ts.y), 0.0)
    );
    halo += textureSampleLevel(bloom_ssms, linear_sampler, uv + vec2(ts.x, ts.y), 0.0)
        + textureSampleLevel(bloom_ssms, linear_sampler, uv + vec2(-ts.x, ts.y), 0.0)
        + textureSampleLevel(bloom_ssms, linear_sampler, uv + vec2(ts.x, -ts.y), 0.0)
        + textureSampleLevel(bloom_ssms, linear_sampler, uv + vec2(-ts.x, -ts.y), 0.0);
    halo *= (1.0 / 16.0);

    // 3x3 Jimenez tent on bloom_near (radius = 1.5 half-res texels -> smooth inner/mid core)
    let tn = 1.5 / vec2<f32>(textureDimensions(bloom_near));
    var core = 4.0 * textureSampleLevel(bloom_near, linear_sampler, uv, 0.0);
    core += 2.0 * (
        textureSampleLevel(bloom_near, linear_sampler, uv + vec2(tn.x, 0.0), 0.0)
        + textureSampleLevel(bloom_near, linear_sampler, uv - vec2(tn.x, 0.0), 0.0)
        + textureSampleLevel(bloom_near, linear_sampler, uv + vec2(0.0, tn.y), 0.0)
        + textureSampleLevel(bloom_near, linear_sampler, uv - vec2(0.0, tn.y), 0.0)
    );
    core += textureSampleLevel(bloom_near, linear_sampler, uv + vec2(tn.x, tn.y), 0.0)
        + textureSampleLevel(bloom_near, linear_sampler, uv + vec2(-tn.x, tn.y), 0.0)
        + textureSampleLevel(bloom_near, linear_sampler, uv + vec2(tn.x, -tn.y), 0.0)
        + textureSampleLevel(bloom_near, linear_sampler, uv + vec2(-tn.x, -tn.y), 0.0);
    core *= (1.0 / 16.0);

    return vec4(0.62 * halo.rgb + 0.38 * core.rgb, 0.65 * halo.a + 0.35 * core.a);
}
