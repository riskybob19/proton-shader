override color_saturation: f32 = 1.0;
override exposure: f32 = 1.0;
override color_grading: u32 = 0u;

// Smooth symmetric contrast S-curve in perceptual [0, 1] space.
fn filmic_contrast(x: vec3<f32>, amount: f32) -> vec3<f32> {
    let s = x * x * (3.0 - 2.0 * x);
    return clamp(mix(x, s, amount), vec3(0.0), vec3(1.0));
}

// White-preserving painterly RDR2 film-stock matrix (column-major; each row sums to 1.0):
// shifts neon Minecraft greens toward grounded olive/pine, enriches warm earth/ochre,
// and deepens midday skies toward natural cerulean.
const RDR2_FILM_MATRIX = mat3x3<f32>(
    vec3( 0.975,  0.032, -0.007),
    vec3( 0.048,  0.946,  0.006),
    vec3(-0.023,  0.022,  1.001),
);

fn rdr2_pre_grade(rgb: vec3<f32>) -> vec3<f32> {
    var c = max(RDR2_FILM_MATRIX * rgb, vec3(0.0));
    let luma = dot(c, frame.luminance);
    let hi_desat = smoothstep(0.95, 4.5, luma) * 0.32;
    let warm_ivory = vec3(luma) * vec3(1.03, 1.00, 0.94);
    c = mix(c, warm_ivory, hi_desat);
    return max(c, vec3(0.0));
}

// RDR2 filmic tone curve in Rec.2020: rich velvety toe with creamy rolled-off highlights.
fn tonemap_rdr2_filmic(rgb: vec3<f32>) -> vec3<f32> {
    let c_in = max(rgb, vec3(0.0));
    let lc = log2(max(c_in, vec3(1e-7)));
    let p_a = exp2(lc * 1.42);
    let p_ad = exp2(lc * 1.315);
    return p_a / (p_ad * 1.245 + 0.215);
}

// Kodak 2383 print-film split-tone & painterly green restraint:
// returns gamma-2 encoded display value ready for exact sRGB STBN dithering.
fn rdr2_grade_output(rgb: vec3<f32>) -> vec3<f32> {
    var p = sqrt(clamp(rgb, vec3(0.0), vec3(1.0)));
    let luma = dot(p, frame.luminance);

    let green_excess = clamp((p.g - max(p.r, p.b)) * 2.4, 0.0, 1.0);
    p = mix(p, vec3(luma), green_excess * 0.13);

    let golden = select(0.0,
        smoothstep(-0.04, 0.16, frame.sun_direction.y) * (1.0 - smoothstep(0.18, 0.44, frame.sun_direction.y))
        * (1.0 - 0.65 * frame.rain),
        frame.dimension == 0);
    let shadow_w = 1.0 - smoothstep(0.0, 0.48, luma);
    let hi_w = smoothstep(0.42, 0.95, luma);
    let shadow_tint = vec3(0.955, 0.985, 1.038);
    let hi_tint = mix(vec3(1.028, 1.005, 0.962), vec3(1.068, 1.012, 0.918), golden);
    p *= mix(vec3(1.0), shadow_tint, shadow_w * 0.72);
    p *= mix(vec3(1.0), hi_tint, hi_w * 0.85);

    p = clamp(p, vec3(0.0), vec3(1.0));
    let curved = filmic_contrast(p, 0.14);
    return mix(vec3(0.004), vec3(1.0), curved);
}

// Official Khronos PBR Neutral Tone Mapper (Apache-2.0, Khronos Group 2024):
// preserves exact 1:1 albedo fidelity across the SDR working range with clean
// hyperbolic highlight compression and hue-preserving desaturation.
fn tonemap_khronos_pbr_neutral(color_in: vec3<f32>, peak: f32) -> vec3<f32> {
    let start_compression = 0.8 * peak - 0.04;
    let desaturation = 0.15;
    var color = max(color_in, vec3(0.0));
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color = max(color - vec3(offset), vec3(0.0));

    let hi = max(color.r, max(color.g, color.b));
    if hi < start_compression {
        return color;
    }
    let d = max(peak - start_compression, 1e-4);
    let new_peak = peak - (d * d) / (hi + d - start_compression);
    color *= new_peak / max(hi, 1e-6);

    let g = 1.0 - 1.0 / (desaturation * (hi - new_peak) + 1.0);
    return mix(color, vec3(new_peak), g);
}

// Exact IEC 61966-2-1 sRGB transfer functions so 8-bit TPDF blue-noise dithering
// lands on exact hardware quantization boundaries even in the dark night-sky linear toe.
fn linear_to_srgb_exact(x: vec3<f32>) -> vec3<f32> {
    let c = clamp(x, vec3(0.0), vec3(1.0));
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3(1e-7)), vec3(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3(0.0031308));
}

fn srgb_to_linear_exact(s: vec3<f32>) -> vec3<f32> {
    let c = clamp(s, vec3(0.0), vec3(1.0));
    let lo = c * (1.0 / 12.92);
    let hi = pow(max((c + 0.055) * (1.0 / 1.055), vec3(0.0)), vec3(2.4));
    return select(hi, lo, c <= vec3(0.04045));
}

// Monotonic inverse-CDF triangle remap: transforms uniform Spatiotemporal Blue Noise [0, 1]
// into exact [-1, +1] TPDF per RGB channel while preserving high-pass blue-noise spectra.
fn remap_tri_pdf(u: vec3<f32>) -> vec3<f32> {
    let orig = u * 2.0 - 1.0;
    let s = select(vec3(1.0), vec3(-1.0), orig < vec3(0.0));
    return s * (vec3(1.0) - sqrt(max(vec3(1.0) - abs(orig), vec3(0.0))));
}

fn tonemap(input: TonemapInput) -> vec3<f32> {
    // Smooth radial optical vignette: gentle framing outdoors, stronger in caves & status effects.
    let centered = (input.uv - vec2(0.5)) * vec2(2.0);
    let r2 = dot(centered, centered);
    let darkness_pulse = select(0.0, 1.0 - ease_out(abs(cos(2.0 * frame.time))), frame.darkness > 0.0);
    let cave = 1.0 - smoothstep(0.0, 0.28, frame.eye_light_smooth.y);
    let vig_strength = clamp(0.07 + 0.14 * cave + 0.42 * frame.blindness + 0.28 * darkness_pulse * frame.darkness, 0.0, 0.85);
    let vignette = clamp(1.0 - r2 * (0.5 * vig_strength), 0.12, 1.0);
    var scene = max(input.color * (exposure * vignette), vec3(0.0));

    // Kirk & O'Brien (SIGGRAPH 2011) mesopic Purkinje shift using CIE 1951 scotopic V'(lambda).
    let night = 1.0 - smoothstep(-0.14, -0.05, frame.sun_direction.y);
    let scotopic_k = 0.042 * night * (0.28 + 0.72 * frame.eye_light_smooth.y * frame.eye_light_smooth.y);
    if scotopic_k > 0.0005 && frame.dimension == 0 {
        let rod_luma = dot(scene, vec3(0.062, 0.608, 0.330));
        let rod_w = exp(-rod_luma / scotopic_k);
        scene = mix(scene, rod_luma * vec3(0.58, 0.76, 1.0), rod_w * 0.80);
    }

    let y = dot(scene, frame.luminance);
    var graded = max(vec3(0.0), mix(vec3(y), scene, color_saturation));
    let rdr2 = color_grading == 0u;
    if rdr2 {
        graded = rdr2_pre_grade(graded);
    }

    let peak = clamp(frame.headroom, 1.0, 10.0);
    if peak <= 1.0 {
        var linear_out: vec3<f32>;
        if rdr2 {
            let rec2020 = max(REC709_TO_REC2020 * (graded * 0.86), vec3(0.0));
            let mapped = clamp(REC2020_TO_REC709 * tonemap_rdr2_filmic(rec2020), vec3(0.0), vec3(1.0));
            let out_g2 = rdr2_grade_output(mapped);
            linear_out = out_g2 * out_g2;
        } else {
            linear_out = tonemap_khronos_pbr_neutral(graded * 0.92, 1.0);
        }
        // Apply exact +/-1.0 LSB per-channel STBN TPDF dithering in true 8-bit sRGB space
        // before converting back to linear so dark night skies & gradients have zero banding.
        let px_i = vec2<i32>(floor(input.uv * frame.resolution));
        let bn = sample_stbn(px_i, frame.frame_index).rgb;
        let dither_srgb = remap_tri_pdf(bn) * (1.0 / 255.0);
        let srgb_out = linear_to_srgb_exact(linear_out);
        let dithered_srgb = clamp(srgb_out + select(dither_srgb, vec3(0.0), srgb_out <= vec3(1e-5)), vec3(0.0), vec3(1.0));
        return srgb_to_linear_exact(dithered_srgb);
    }
    // Analytic HDR display output (headroom > 1.0): zero LUT dependency, hue-preserving
    // extended-range Khronos PBR Neutral compression scaled smoothly to display peak.
    let hdr_in = graded * select(0.92, 0.86, rdr2);
    return tonemap_khronos_pbr_neutral(hdr_in, peak);
}
