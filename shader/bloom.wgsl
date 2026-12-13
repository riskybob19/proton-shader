override bloom_strength: f32 = 0.14;

// Stage 1 (0.5x): Smooth soft-knee Karis-weighted highlight extract in RGB + scene
// scattering luminance in .a (preserved across [[post]] outputs via Horizon API 0.2 #20563).
// Keeps normal daytime/dusk sky and terrain out of the wide bloom pyramid so bright skies
// never bleed a milky gray veil across dark foreground shadows when looking horizontally.
fn post(input: PostInput) -> vec4<f32> {
    if bloom_strength <= 0.0 { return vec4(0.0); }
    let texel = 1.0 / vec2<f32>(textureDimensions(taa_current));
    let day_mask = smoothstep(-0.04, 0.18, frame.sun_direction.y);
    let night_rain = select(0.55, clamp((1.0 - day_mask) * 0.85 + frame.rain * 0.65, 0.0, 1.0), frame.dimension == 0);
    let lo_knee = mix(0.60, 0.28, night_rain);
    let hi_knee = mix(1.90, 1.15, night_rain);
    var color = vec3(0.0);
    var scatter_luma = 0.0;
    var weight_sum = 0.0;
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let offset = vec2<f32>(f32(tap & 1u), f32(tap >> 1u)) - 0.5;
        var c = max(textureSampleLevel(taa_current, linear_sampler, input.uv + offset * texel, 0.0).rgb, vec3(0.0));
        let luma = dot(c, frame.luminance);
        // Smooth firefly clamp prevents single-pixel sub-pixel specular spikes from blowing up the pyramid.
        if luma > 32.0 {
            c *= 32.0 / luma;
        }
        let clamped_luma = min(luma, 32.0);
        let soft = smoothstep(lo_knee, hi_knee, clamped_luma);
        let karis = 1.0 / (1.0 + clamped_luma * 0.5);
        color += c * (soft * karis);
        scatter_luma += clamp(clamped_luma / (1.0 + clamped_luma), 0.0, 1.0) * karis;
        weight_sum += karis;
    }
    let inv_w = 1.0 / max(weight_sum, 1e-4);
    return vec4(color * inv_w, scatter_luma * inv_w);
}
