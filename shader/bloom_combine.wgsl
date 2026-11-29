override bloom_strength: f32 = 0.14;
override cas_strength: f32 = 0.45;
override underwater_distortion: f32 = 0.5;
override heat_distortion: f32 = 0.65;
override sun_lens_halo: f32 = 0.45;
override full_res_clouds: bool = true;
override fog_strength: f32 = 0.85;
override spatial_upscaler: u32 = 0u;

// Physically based long-distance atmospheric optical turbulence (Chimitt & Chan Tilt-then-Blur
// + Monin-Obukhov h^-4/3 convective boundary layer + 2-octave Kolmogorov buoyancy eddies).
// Runs post-TAA inside bloom_combine with zero extra passes/VRAM and instant early-out on
// cold biomes, rain, night, caves, sky, and foreground geometry (< 38m Overworld / < 22m Nether).
struct HeatResult {
    color: vec3<f32>,
    uv: vec2<f32>,
    turb: f32,
}

fn atmospheric_heat_distortion(uv: vec2<f32>, depth: f32, center_sample: vec4<f32>,
    size: vec2<i32>) -> HeatResult {
    if heat_distortion <= 0.001 || depth <= 0.0 || frame.eye_in != 0u || frame.blindness > 0.0 {
        return HeatResult(center_sample.rgb, uv, 0.0);
    }

    var heat_env = 0.0;
    var dry_desert = 0.0;
    let is_nether = frame.dimension == -1;
    if frame.dimension == 0 {
        let sun_heat = smoothstep(0.08, 0.52, frame.sun_direction.y)
            * (1.0 - frame.rain) * (1.0 - 0.55 * frame.wetness);
        let sky_open = smoothstep(0.25, 0.85, frame.eye_light_smooth.y);
        if sun_heat * sky_open <= 0.005 {
            return HeatResult(center_sample.rgb, uv, 0.0);
        }
        dry_desert = smoothstep(0.68, 1.0, frame.temperature)
            * (1.0 - smoothstep(0.05, 0.48, frame.downfall));
        let warm_day = smoothstep(0.45, 0.90, frame.temperature) * 0.28;
        heat_env = heat_distortion * sun_heat * sky_open * clamp(warm_day + 0.88 * dry_desert, 0.0, 1.0);
    } else if is_nether {
        heat_env = heat_distortion * 0.90;
    }
    if heat_env <= 0.008 {
        return HeatResult(center_sample.rgb, uv, 0.0);
    }

    let taa_has_dist = center_sample.a > 0.0;
    let start_dist = select(38.0, 22.0, is_nether);
    if taa_has_dist && center_sample.a <= start_dist {
        return HeatResult(center_sample.rgb, uv, 0.0);
    }

    let world_pos = view_position(uv, depth);
    let dist = select(length(world_pos), center_sample.a, taa_has_dist);
    if dist <= start_dist {
        return HeatResult(center_sample.rgb, uv, 0.0);
    }

    let ray = world_pos / max(dist, 1e-4);
    let dist_ramp = smoothstep(start_dist, start_dist + 130.0, dist);
    // Monin-Obukhov convective boundary layer C_n^2(h) ~ h^(-4/3) & grazing sightline weight.
    var cbl = 1.0;
    var grazing = 1.0;
    if is_nether {
        let h_mid = max(frame.camera_position.y + 0.5 * world_pos.y - 31.0, 3.0);
        cbl = clamp(20.0 / h_mid, 0.35, 1.35);
        grazing = 1.0 - smoothstep(0.22, 0.72, abs(ray.y));
    } else {
        let h_mid = max(frame.camera_position.y + 0.5 * world_pos.y - 60.0, 2.5);
        let h_norm = clamp(h_mid * (1.0 / 14.0), 0.35, 16.0);
        cbl = clamp(pow(h_norm, -1.333333), 0.08, 1.45);
        grazing = 1.0 - smoothstep(0.06, 0.42, abs(ray.y));
    }
    let turb = clamp(heat_env * sqrt(dist_ramp) * cbl * grazing, 0.0, 1.0);
    if turb <= 0.012 {
        return HeatResult(center_sample.rgb, uv, 0.0);
    }

    // World-ray-anchored 2-octave Kolmogorov buoyancy eddies (Taylor's frozen flow):
    // camera panning never drags heat waves like a screen-space filter.
    let az = atan2(ray.x, ray.z) * (1.0 / TAU);
    let uv1 = vec2(az * 14.0 + frame.time * 0.045, ray.y * 18.0 - frame.time * 0.22);
    let uv2 = vec2(az * 34.0 - frame.time * 0.075, ray.y * 46.0 - frame.time * 0.58);
    let n1 = textureSampleLevel(wave_noise, wave_noise_sampler, uv1, 0.0).rg * 2.0 - 1.0;
    let n2 = textureSampleLevel(wave_noise, wave_noise_sampler, uv2, 0.0).rg * 2.0 - 1.0;
    let tilt = (n1 * 0.68 + n2 * 0.32) * vec2(0.55, 1.0);

    // Subtle upward-bent inferior mirage along grazing hot desert horizons.
    let mirage_w = dry_desert * heat_env * smoothstep(72.0, 170.0, dist)
        * (1.0 - smoothstep(0.0, 0.075, abs(ray.y + 0.015)));
    let edge_fade = smoothstep(0.0, 0.04, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    let uv_shift = (tilt * (0.0021 * turb) + vec2(0.0, -0.0011 * mirage_w)) * edge_fade;
    var heat_uv = clamp(uv + uv_shift, vec2(0.001), vec2(0.999));

    // Depth-guarded foreground silhouette protection: never pull closer blocks into distant shimmer.
    var shifted = textureSampleLevel(taa_history, linear_sampler, heat_uv, 0.0);
    var hit_fg = shifted.a > 0.0 && shifted.a < dist * 0.86;
    if !taa_has_dist {
        let depth_size = vec2<i32>(textureDimensions(scene_depth));
        let tap_px = clamp(vec2<i32>(heat_uv * vec2<f32>(depth_size)), vec2(0), depth_size - 1);
        hit_fg = textureLoad(scene_depth, tap_px, 0) > depth * 1.08;
    }
    if hit_fg {
        heat_uv = uv;
        shifted = center_sample;
    }

    // Chimitt & Chan Tilt-then-Blur: 2-tap depth-guarded higher-order PSF softening + micro-scintillation.
    var out_color = shifted.rgb;
    if turb > 0.12 {
        let blur_step = vec2(0.45, 1.25) * (turb / vec2<f32>(size));
        let uv_a = clamp(heat_uv + blur_step, vec2(0.001), vec2(0.999));
        let uv_b = clamp(heat_uv - blur_step, vec2(0.001), vec2(0.999));
        let s_a = textureSampleLevel(taa_history, linear_sampler, uv_a, 0.0);
        let s_b = textureSampleLevel(taa_history, linear_sampler, uv_b, 0.0);
        let ok_a = !taa_has_dist || s_a.a <= 0.0 || s_a.a >= dist * 0.84;
        let ok_b = !taa_has_dist || s_b.a <= 0.0 || s_b.a >= dist * 0.84;
        let w_blur = smoothstep(0.12, 0.85, turb) * 0.24;
        var sum = out_color;
        var w_tot = 1.0;
        if ok_a {
            sum += s_a.rgb * w_blur;
            w_tot += w_blur;
        }
        if ok_b {
            sum += s_b.rgb * w_blur;
            w_tot += w_blur;
        }
        out_color = sum / w_tot;
    }
    let scint = 1.0 + 0.032 * turb * (n2.y * 0.7 + n1.x * 0.3);
    return HeatResult(max(out_color * scint, vec3(0.0)), heat_uv, turb);
}

// 5-tap AMD FidelityFX Contrast-Adaptive Sharpening (zero extra render passes)
// restores crisp pixel-art texture detail after TAA without ringing.
fn cas_sharpen(pixel: vec2<i32>, size: vec2<i32>, center: vec3<f32>) -> vec3<f32> {
    if cas_strength <= 0.001 {
        return center;
    }
    let n = textureLoad(taa_history, clamp(pixel + vec2(0, -1), vec2(0), size - 1), 0).rgb;
    let s = textureLoad(taa_history, clamp(pixel + vec2(0, 1), vec2(0), size - 1), 0).rgb;
    let w = textureLoad(taa_history, clamp(pixel + vec2(-1, 0), vec2(0), size - 1), 0).rgb;
    let e = textureLoad(taa_history, clamp(pixel + vec2(1, 0), vec2(0), size - 1), 0).rgb;

    // Map HDR luminance into perceptual [0, 1] before computing CAS contrast weight
    // so sharpening stays active on sunlit snow, bright stone, and clouds (HDR > 2.0).
    // Since x / (1 + x) is strictly monotonic for x >= 0, compute min/max first (2 divs vs 5).
    let l_c = max(dot(center, frame.luminance), 0.0);
    let l_n = max(dot(n, frame.luminance), 0.0);
    let l_s = max(dot(s, frame.luminance), 0.0);
    let l_w = max(dot(w, frame.luminance), 0.0);
    let l_e = max(dot(e, frame.luminance), 0.0);
    let raw_min = min(l_c, min(min(l_n, l_s), min(l_w, l_e)));
    let raw_max = max(l_c, max(max(l_n, l_s), max(l_w, l_e)));
    let l_min = raw_min / (1.0 + raw_min);
    let l_max = raw_max / (1.0 + raw_max);

    // Adaptive weight peaks on medium-contrast detail and backs off on high-contrast edges.
    let amp = clamp(min(l_min, 1.0 - l_max) / max(l_max, 1e-4), 0.0, 1.0);
    let weight = -sqrt(amp) * mix(0.0, 0.14, clamp(cas_strength, 0.0, 1.0));
    let sharpened = (center + weight * (n + s + w + e)) / max(1.0 + 4.0 * weight, 1e-4);
    let low = min(center, min(min(n, s), min(w, e)));
    let high = max(center, max(max(n, s), max(w, e)));
    return clamp(sharpened, max(low, vec3(0.0)), high);
}

fn bc_reinhard(rgb: vec3<f32>) -> vec3<f32> {
    let c = max(rgb, vec3(0.0));
    return c / (c + vec3(1.0));
}

fn bc_reinhard_inv(rgb: vec3<f32>) -> vec3<f32> {
    let c = clamp(rgb, vec3(0.0), vec3(0.9999));
    return c / (vec3(1.0) - c);
}

// Qualcomm SGSR 1 / AMD FSR 1 fast polynomial Lanczos-2 kernel over squared distance d2 in [0, 4]:
// exact 1.0 at d=0, exact 0.0 at d=1 and d=2, crisp negative sharpening lobe on (1, 2), zero trig.
fn sgsr_fast_lanczos2(d2: f32) -> f32 {
    let a = clamp(d2, 0.0, 4.0);
    let w_a = 0.4 * a - 1.0;
    let w_b = 0.25 * a - 1.0;
    return (1.5625 * w_a * w_a - 0.5625) * (w_b * w_b);
}

fn sgsr_tap_weight(offset: vec2<f32>, tangent: vec2<f32>, normal: vec2<f32>,
    scale_u: f32, scale_v: f32) -> f32 {
    let u = dot(offset, tangent) * scale_u;
    let v = dot(offset, normal) * scale_v;
    return sgsr_fast_lanczos2(u * u + v * v);
}

// Single-pass Qualcomm SGSR 1 edge-directed anisotropic upscaler + perceptual HDR RCAS:
// activates automatically whenever Horizon's Render Resolution is below 100%.
// Uses a sign-invariant 2x2 structure tensor over the 12-tap cross neighborhood to detect
// diagonal block edges/silhouettes (even 1px thin branches/fences), rotates & stretches the
// Lanczos-2 reconstruction kernel along the edge, anti-ringing clamps to the local 2x2 box in
// perceptual Reinhard HDR space, and applies zero-extra-fetch adaptive RCAS sharpening.
fn sgsr1_upscale(uv: vec2<f32>, size: vec2<i32>, upscale_ratio: f32, is_terrain: bool) -> vec3<f32> {
    let res = vec2<f32>(size);
    let pos = uv * res - 0.5;
    let base = vec2<i32>(floor(pos));
    let f = clamp(fract(pos), vec2(0.0), vec2(1.0));
    let max_i = size - 1;

    // 12-tap L1-coherent cross neighborhood mapped into perceptual Reinhard HDR space:
    //       [t0] [t1]
    // [l0] [q00][q10] [r0]
    // [l1] [q01][q11] [r1]
    //       [b0] [b1]
    let q00 = bc_reinhard(textureLoad(taa_history, clamp(base, vec2(0), max_i), 0).rgb);
    let q10 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, 0), vec2(0), max_i), 0).rgb);
    let q01 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(0, 1), vec2(0), max_i), 0).rgb);
    let q11 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, 1), vec2(0), max_i), 0).rgb);
    let t0 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(0, -1), vec2(0), max_i), 0).rgb);
    let t1 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, -1), vec2(0), max_i), 0).rgb);
    let l0 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(-1, 0), vec2(0), max_i), 0).rgb);
    let r0 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(2, 0), vec2(0), max_i), 0).rgb);
    let l1 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(-1, 1), vec2(0), max_i), 0).rgb);
    let r1 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(2, 1), vec2(0), max_i), 0).rgb);
    let b0 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(0, 2), vec2(0), max_i), 0).rgb);
    let b1 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, 2), vec2(0), max_i), 0).rgb);

    // Local 2x2 anti-ringing bounds (prevents dark halos on bright clouds, torches, and sun edges).
    let lo = min(min(q00, q10), min(q01, q11));
    let hi = max(max(q00, q10), max(q01, q11));

    // Perceptual luminance for sign-invariant 2x2 structure tensor edge analysis.
    let lum = frame.luminance;
    let y00 = dot(q00, lum); let y10 = dot(q10, lum);
    let y01 = dot(q01, lum); let y11 = dot(q11, lum);
    let yt0 = dot(t0, lum);  let yt1 = dot(t1, lum);
    let yl0 = dot(l0, lum);  let yr0 = dot(r0, lum);
    let yl1 = dot(l1, lum);  let yr1 = dot(r1, lum);
    let yb0 = dot(b0, lum);  let yb1 = dot(b1, lum);

    // Bilinearly-weighted structure tensor across the 4 center texels (sign-invariant for 1px edges).
    let w00 = (1.0 - f.x) * (1.0 - f.y);
    let w10 = f.x * (1.0 - f.y);
    let w01 = (1.0 - f.x) * f.y;
    let w11 = f.x * f.y;

    let gx00 = y10 - yl0; let gy00 = y01 - yt0;
    let gx10 = yr0 - y00; let gy10 = y11 - yt1;
    let gx01 = y11 - yl1; let gy01 = yb0 - y00;
    let gx11 = yr1 - y01; let gy11 = yb1 - y10;

    let jxx = w00 * gx00 * gx00 + w10 * gx10 * gx10 + w01 * gx01 * gx01 + w11 * gx11 * gx11;
    let jyy = w00 * gy00 * gy00 + w10 * gy10 * gy10 + w01 * gy01 * gy01 + w11 * gy11 * gy11;
    let jxy = w00 * gx00 * gy00 + w10 * gx10 * gy10 + w01 * gx01 * gy01 + w11 * gx11 * gy11;

    // Closed-form principal gradient eigenvector + edge coherence (0 = flat/corner, 1 = crisp edge).
    let trace = jxx + jyy;
    let diff = jxx - jyy;
    let disc = sqrt(max(diff * diff + 4.0 * jxy * jxy, 0.0));
    let coh = disc / max(trace + 1e-4, 1e-4);
    // Gate anisotropy on real contrast so flat noise stays isotropic and sharp corners stay crisp.
    let edge_strength = smoothstep(0.0015, 0.018, trace) * smoothstep(0.20, 0.85, coh);

    // Gradient normal points across the edge; tangent points along the edge.
    let nx_raw = diff + disc;
    let ny_raw = 2.0 * jxy;
    let n_len2 = nx_raw * nx_raw + ny_raw * ny_raw;
    var normal = vec2(1.0, 0.0);
    if n_len2 > 1e-10 {
        normal = vec2(nx_raw, ny_raw) * inverseSqrt(n_len2);
    } else if jyy > jxx {
        normal = vec2(0.0, 1.0);
    }
    let tangent = vec2(-normal.y, normal.x);

    // Anisotropic kernel stretching: stretch along the diagonal edge (0.58x dist -> smooth jaggies)
    // and tighten across the edge (1.36x dist -> crisp silhouette transition).
    let aniso = edge_strength * select(0.55, 1.0, is_terrain);
    let scale_u = mix(1.0, 0.58, aniso);
    let scale_v = mix(1.0, 1.36, aniso);

    // Evaluate directional anisotropic Lanczos-2 across all 12 taps.
    var sum = vec3(0.0);
    var w_sum = 0.0;
    var w: f32;

    w = sgsr_tap_weight(vec2( 0.0,  0.0) - f, tangent, normal, scale_u, scale_v); sum += q00 * w; w_sum += w;
    w = sgsr_tap_weight(vec2( 1.0,  0.0) - f, tangent, normal, scale_u, scale_v); sum += q10 * w; w_sum += w;
    w = sgsr_tap_weight(vec2( 0.0,  1.0) - f, tangent, normal, scale_u, scale_v); sum += q01 * w; w_sum += w;
    w = sgsr_tap_weight(vec2( 1.0,  1.0) - f, tangent, normal, scale_u, scale_v); sum += q11 * w; w_sum += w;
    w = sgsr_tap_weight(vec2( 0.0, -1.0) - f, tangent, normal, scale_u, scale_v); sum += t0  * w; w_sum += w;
    w = sgsr_tap_weight(vec2( 1.0, -1.0) - f, tangent, normal, scale_u, scale_v); sum += t1  * w; w_sum += w;
    w = sgsr_tap_weight(vec2(-1.0,  0.0) - f, tangent, normal, scale_u, scale_v); sum += l0  * w; w_sum += w;
    w = sgsr_tap_weight(vec2( 2.0,  0.0) - f, tangent, normal, scale_u, scale_v); sum += r0  * w; w_sum += w;
    w = sgsr_tap_weight(vec2(-1.0,  1.0) - f, tangent, normal, scale_u, scale_v); sum += l1  * w; w_sum += w;
    w = sgsr_tap_weight(vec2( 2.0,  1.0) - f, tangent, normal, scale_u, scale_v); sum += r1  * w; w_sum += w;
    w = sgsr_tap_weight(vec2( 0.0,  2.0) - f, tangent, normal, scale_u, scale_v); sum += b0  * w; w_sum += w;
    w = sgsr_tap_weight(vec2( 1.0,  2.0) - f, tangent, normal, scale_u, scale_v); sum += b1  * w; w_sum += w;

    var up_tm = clamp(sum / max(w_sum, 1e-4), lo, hi);

    // Integrated perceptual RCAS sharpening using the already-loaded 4 center texels (0 extra loads).
    let rcas_amt = clamp(max(cas_strength, 0.55) * mix(0.80, 1.20, clamp((upscale_ratio - 1.0) * 0.85, 0.0, 1.0)), 0.0, 1.25)
        * select(0.25, 1.0, is_terrain);
    if rcas_amt > 0.001 {
        let l_lo = max(dot(lo, lum), 0.0);
        let l_hi = max(dot(hi, lum), 0.0);
        let amp = clamp(min(l_lo, 1.0 - l_hi) / max(l_hi, 1e-4), 0.0, 1.0);
        let rw = -sqrt(amp) * (0.14 * rcas_amt);
        let avg4 = 0.25 * (q00 + q10 + q01 + q11);
        let sharp_tm = (up_tm + (4.0 * rw) * avg4) / max(1.0 + 4.0 * rw, 1e-4);
        up_tm = clamp(sharp_tm, lo, hi);
    }
    return bc_reinhard_inv(up_tm);
}

// AMD FidelityFX FSR 1.0 EASU directional gradient accumulator (polarity-aligned 4-quad set).
fn fsr_easu_set(dir: vec2<f32>, len_in: f32, w: f32,
    l_c: f32, l_l: f32, l_r: f32, l_t: f32, l_b: f32) -> vec3<f32> {
    let dc_x = l_r - l_l;
    let dx_max = max(abs(l_r - l_c), abs(l_c - l_l));
    let len_x = clamp(abs(dc_x) / max(dx_max, 1e-4), 0.0, 1.0);
    let dc_y = l_b - l_t;
    let dy_max = max(abs(l_b - l_c), abs(l_c - l_t));
    let len_y = clamp(abs(dc_y) / max(dy_max, 1e-4), 0.0, 1.0);
    let len_sq = len_x * len_x + len_y * len_y;
    return vec3(dir.x + dc_x * w, dir.y + dc_y * w, len_in + (len_sq * 0.5) * w);
}

fn fsr_easu_tap(offset: vec2<f32>, dir: vec2<f32>, len_sc: vec2<f32>, lob: f32, clp: f32) -> f32 {
    let vx = offset.x * dir.x + offset.y * dir.y;
    let vy = offset.x * (-dir.y) + offset.y * dir.x;
    let sx = vx * len_sc.x;
    let sy = vy * len_sc.y;
    let d2 = min(sx * sx + sy * sy, clp);
    let w_a = 0.4 * d2 - 1.0;
    let w_b = lob * d2 - 1.0;
    return (1.5625 * w_a * w_a - 0.5625) * (w_b * w_b);
}

// AMD FidelityFX Super Resolution 1.0 (12-tap EASU + perceptual HDR RCAS):
// uses exact AMD EASU gradient-direction anisotropy + lobe-adaptive Lanczos-2 in perceptual
// Reinhard HDR space, clamped strictly to the local 2x2 neighborhood to eliminate ringing.
fn fsr1_upscale(uv: vec2<f32>, size: vec2<i32>, upscale_ratio: f32, is_terrain: bool) -> vec3<f32> {
    let res = vec2<f32>(size);
    let pos = uv * res - 0.5;
    let base = vec2<i32>(floor(pos));
    let f = clamp(fract(pos), vec2(0.0), vec2(1.0));
    let max_i = size - 1;

    let q00 = bc_reinhard(textureLoad(taa_history, clamp(base, vec2(0), max_i), 0).rgb);
    let q10 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, 0), vec2(0), max_i), 0).rgb);
    let q01 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(0, 1), vec2(0), max_i), 0).rgb);
    let q11 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, 1), vec2(0), max_i), 0).rgb);
    let t0 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(0, -1), vec2(0), max_i), 0).rgb);
    let t1 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, -1), vec2(0), max_i), 0).rgb);
    let l0 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(-1, 0), vec2(0), max_i), 0).rgb);
    let r0 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(2, 0), vec2(0), max_i), 0).rgb);
    let l1 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(-1, 1), vec2(0), max_i), 0).rgb);
    let r1 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(2, 1), vec2(0), max_i), 0).rgb);
    let b0 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(0, 2), vec2(0), max_i), 0).rgb);
    let b1 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, 2), vec2(0), max_i), 0).rgb);

    let lo = min(min(q00, q10), min(q01, q11));
    let hi = max(max(q00, q10), max(q01, q11));

    let lum = frame.luminance;
    let y00 = dot(q00, lum); let y10 = dot(q10, lum);
    let y01 = dot(q01, lum); let y11 = dot(q11, lum);
    let yt0 = dot(t0, lum);  let yt1 = dot(t1, lum);
    let yl0 = dot(l0, lum);  let yr0 = dot(r0, lum);
    let yl1 = dot(l1, lum);  let yr1 = dot(r1, lum);
    let yb0 = dot(b0, lum);  let yb1 = dot(b1, lum);

    var acc = vec3(0.0);
    acc = fsr_easu_set(acc.xy, acc.z, (1.0 - f.x) * (1.0 - f.y), y00, yl0, y10, yt0, y01);
    acc = fsr_easu_set(acc.xy, acc.z, f.x * (1.0 - f.y),         y10, y00, yr0, yt1, y11);
    acc = fsr_easu_set(acc.xy, acc.z, (1.0 - f.x) * f.y,         y01, yl1, y11, y00, yb0);
    acc = fsr_easu_set(acc.xy, acc.z, f.x * f.y,                 y11, y01, yr1, y10, yb1);

    var dir = acc.xy;
    let dir_r = dot(dir, dir);
    let zro = dir_r < (1.0 / 32768.0);
    dir = select(dir * inverseSqrt(max(dir_r, 1e-10)), vec2(1.0, 0.0), zro);
    var len = acc.z * select(0.55, 1.0, is_terrain);
    len = select(len * len, 0.0, zro);

    // Exact AMD FSR 1.0 EASU stretch & adaptive negative-lobe shaping.
    let stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
    let len_sc = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    let lob = 0.5 + ((0.25 - 0.04) - 0.5) * len;
    let clp = 1.0 / max(lob, 0.05);

    var sum = vec3(0.0);
    var w_sum = 0.0;
    var w: f32;
    w = fsr_easu_tap(vec2( 0.0,  0.0) - f, dir, len_sc, lob, clp); sum += q00 * w; w_sum += w;
    w = fsr_easu_tap(vec2( 1.0,  0.0) - f, dir, len_sc, lob, clp); sum += q10 * w; w_sum += w;
    w = fsr_easu_tap(vec2( 0.0,  1.0) - f, dir, len_sc, lob, clp); sum += q01 * w; w_sum += w;
    w = fsr_easu_tap(vec2( 1.0,  1.0) - f, dir, len_sc, lob, clp); sum += q11 * w; w_sum += w;
    w = fsr_easu_tap(vec2( 0.0, -1.0) - f, dir, len_sc, lob, clp); sum += t0  * w; w_sum += w;
    w = fsr_easu_tap(vec2( 1.0, -1.0) - f, dir, len_sc, lob, clp); sum += t1  * w; w_sum += w;
    w = fsr_easu_tap(vec2(-1.0,  0.0) - f, dir, len_sc, lob, clp); sum += l0  * w; w_sum += w;
    w = fsr_easu_tap(vec2( 2.0,  0.0) - f, dir, len_sc, lob, clp); sum += r0  * w; w_sum += w;
    w = fsr_easu_tap(vec2(-1.0,  1.0) - f, dir, len_sc, lob, clp); sum += l1  * w; w_sum += w;
    w = fsr_easu_tap(vec2( 2.0,  1.0) - f, dir, len_sc, lob, clp); sum += r1  * w; w_sum += w;
    w = fsr_easu_tap(vec2( 0.0,  2.0) - f, dir, len_sc, lob, clp); sum += b0  * w; w_sum += w;
    w = fsr_easu_tap(vec2( 1.0,  2.0) - f, dir, len_sc, lob, clp); sum += b1  * w; w_sum += w;

    var up_tm = clamp(sum / max(w_sum, 1e-4), lo, hi);

    // Perceptual HDR RCAS pass (0 extra loads).
    let rcas_amt = clamp(max(cas_strength, 0.60) * mix(0.85, 1.25, clamp((upscale_ratio - 1.0) * 0.85, 0.0, 1.0)), 0.0, 1.30)
        * select(0.25, 1.0, is_terrain);
    if rcas_amt > 0.001 {
        let l_lo = max(dot(lo, lum), 0.0);
        let l_hi = max(dot(hi, lum), 0.0);
        let amp = clamp(min(l_lo, 1.0 - l_hi) / max(l_hi, 1e-4), 0.0, 1.0);
        let rw = -sqrt(amp) * (0.145 * rcas_amt);
        let avg4 = 0.25 * (q00 + q10 + q01 + q11);
        let sharp_tm = (up_tm + (4.0 * rw) * avg4) / max(1.0 + 4.0 * rw, 1e-4);
        up_tm = clamp(sharp_tm, lo, hi);
    }
    return bc_reinhard_inv(up_tm);
}

// Fast 5-tap hardware-bilinear perceptual Catmull-Rom + anti-ringing RCAS (ideal for Apple M1/M2/iGPUs).
fn catmull_rom_upscale(uv: vec2<f32>, size: vec2<i32>, upscale_ratio: f32, is_terrain: bool) -> vec3<f32> {
    let res = vec2<f32>(size);
    let pos = uv * res;
    let center = floor(pos - 0.5) + 0.5;
    let f = pos - center;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = f2 - 0.5 * (f3 + f);
    let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    let w3 = 0.5 * (f3 - f2);
    let w2 = 1.0 - w0 - w1 - w3;
    let w12 = w1 + w2;
    let inv_res = 1.0 / res;
    let min_uv = 0.5 * inv_res;
    let max_uv = 1.0 - min_uv;
    let t0 = clamp((center - 1.0) * inv_res, min_uv, max_uv);
    let t12 = clamp((center + w2 / max(w12, vec2(1e-5))) * inv_res, min_uv, max_uv);
    let t3 = clamp((center + 2.0) * inv_res, min_uv, max_uv);

    let c0 = bc_reinhard(textureSampleLevel(taa_history, linear_sampler, vec2(t12.x, t0.y), 0.0).rgb);
    let c1 = bc_reinhard(textureSampleLevel(taa_history, linear_sampler, vec2(t0.x, t12.y), 0.0).rgb);
    let c2 = bc_reinhard(textureSampleLevel(taa_history, linear_sampler, t12, 0.0).rgb);
    let c3 = bc_reinhard(textureSampleLevel(taa_history, linear_sampler, vec2(t3.x, t12.y), 0.0).rgb);
    let c4 = bc_reinhard(textureSampleLevel(taa_history, linear_sampler, vec2(t12.x, t3.y), 0.0).rgb);
    let sum = c0 * (w12.x * w0.y) + c1 * (w0.x * w12.y) + c2 * (w12.x * w12.y)
        + c3 * (w3.x * w12.y) + c4 * (w12.x * w3.y);
    let norm = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    var up_tm = sum / max(norm, 1e-5);

    let base = vec2<i32>(floor(pos - 0.5));
    let max_i = size - 1;
    let q00 = bc_reinhard(textureLoad(taa_history, clamp(base, vec2(0), max_i), 0).rgb);
    let q10 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, 0), vec2(0), max_i), 0).rgb);
    let q01 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(0, 1), vec2(0), max_i), 0).rgb);
    let q11 = bc_reinhard(textureLoad(taa_history, clamp(base + vec2(1, 1), vec2(0), max_i), 0).rgb);
    let lo = min(min(q00, q10), min(q01, q11));
    let hi = max(max(q00, q10), max(q01, q11));
    up_tm = clamp(up_tm, lo, hi);

    let rcas_amt = clamp(max(cas_strength, 0.55) * mix(0.80, 1.20, clamp((upscale_ratio - 1.0) * 0.85, 0.0, 1.0)), 0.0, 1.25)
        * select(0.25, 1.0, is_terrain);
    if rcas_amt > 0.001 {
        let l_lo = max(dot(lo, frame.luminance), 0.0);
        let l_hi = max(dot(hi, frame.luminance), 0.0);
        let amp = clamp(min(l_lo, 1.0 - l_hi) / max(l_hi, 1e-4), 0.0, 1.0);
        let rw = -sqrt(amp) * (0.14 * rcas_amt);
        let avg4 = 0.25 * (q00 + q10 + q01 + q11);
        let sharp_tm = (up_tm + (4.0 * rw) * avg4) / max(1.0 + 4.0 * rw, 1e-4);
        up_tm = clamp(sharp_tm, lo, hi);
    }
    return bc_reinhard_inv(up_tm);
}

fn spatial_upscale(uv: vec2<f32>, size: vec2<i32>, upscale_ratio: f32, is_terrain: bool) -> vec3<f32> {
    if spatial_upscaler == 0u {
        return sgsr1_upscale(uv, size, upscale_ratio, is_terrain);
    }
    if spatial_upscaler == 1u {
        return fsr1_upscale(uv, size, upscale_ratio, is_terrain);
    }
    if spatial_upscaler == 2u {
        return catmull_rom_upscale(uv, size, upscale_ratio, is_terrain);
    }
    return max(textureSampleLevel(taa_history, linear_sampler, uv, 0.0).rgb, vec3(0.0));
}

// Subtle RDR2 / Horizon Forbidden West physical sun-corona diffraction halo:
// auto-occluded by both terrain/leaves (scene_depth) and volumetric clouds (taa_history brightness).
fn physical_sun_halo(uv: vec2<f32>, aspect: f32) -> vec3<f32> {
    if sun_lens_halo <= 0.001 || frame.dimension != 0 || frame.eye_in != 0u || frame.sun_direction.y < -0.02 {
        return vec3(0.0);
    }
    let clip = frame.projection * (frame.view * vec4(frame.sun_direction, 0.0));
    if clip.w <= 0.0 {
        return vec3(0.0);
    }
    let ndc = clip.xy / clip.w;
    let sun_uv = 0.5 + ndc * vec2(0.5, -0.5);
    if any(sun_uv < vec2(-0.25)) || any(sun_uv > vec2(1.25)) {
        return vec3(0.0);
    }
    // Distance early-out BEFORE the 5-tap visibility probe skips 15 full-res texture reads on
    // pixels outside the corona (~0.80) and ghost (~0.25) radii.
    let delta = vec2((uv.x - sun_uv.x) * aspect, uv.y - sun_uv.y);
    let dist_sq = dot(delta, delta);
    let ghost_uv = vec2(0.5) - (sun_uv - vec2(0.5)) * 0.55;
    let g_delta = vec2((uv.x - ghost_uv.x) * aspect, uv.y - ghost_uv.y);
    let g_dist_sq = dot(g_delta, g_delta);
    if dist_sq > 0.64 && g_dist_sq > 0.0625 {
        return vec3(0.0);
    }
    // 5-tap visibility probe around the solar disk (checks terrain depth, exact 1080p
    // cloud transmittance, and high solar-disk luminance so opaque clouds never trigger corona).
    let sc_tex_size = vec2<i32>(textureDimensions(cloud_screen_history));
    let sc_size = select(max(sc_tex_size / 2, vec2(1)), sc_tex_size, use_full_res_clouds(full_res_clouds, sc_tex_size));
    let tap_r = vec2(0.007, 0.007 * aspect);
    var sun_vis = 0.0;
    var sun_col = vec3(0.0);
    for (var i = 0u; i < 5u; i += 1u) {
        let off = select(
            select(
                select(vec2(0.0, -tap_r.y), vec2(0.0, tap_r.y), i == 3u),
                select(vec2(-tap_r.x, 0.0), vec2(tap_r.x, 0.0), i == 1u),
                i < 3u,
            ),
            vec2(0.0),
            i == 0u,
        );
        let raw_uv = sun_uv + off;
        if any(raw_uv < vec2(0.002)) || any(raw_uv > vec2(0.998)) {
            continue;
        }
        let p_uv = raw_uv;
        let d = depth_at(p_uv);
        if d <= 0.0 {
            let sc_px = clamp(vec2<i32>(p_uv * vec2<f32>(sc_size)), vec2(0), sc_size - 1);
            let sc_raw = unpack4x8unorm(textureLoad(cloud_screen_history, sc_px, 0).x);
            let cloud_vis = select(1.0, clamp((sc_raw.a - 0.02) * (1.0 / 0.98), 0.0, 1.0), sc_raw.a >= 0.01);
            let c = max(textureSampleLevel(taa_history, linear_sampler, p_uv, 0.0).rgb, vec3(0.0));
            let l = dot(c, frame.luminance);
            let w = smoothstep(1.8, 5.5, l) * cloud_vis;
            sun_vis += w;
            sun_col += c * w;
        }
    }
    sun_vis *= 0.20;
    if sun_vis <= 0.005 {
        return vec3(0.0);
    }
    let sun_tint = normalize(sun_col / max(sun_vis * 5.0, 1e-4) + vec3(0.05)) * vec3(1.12, 0.98, 0.82);
    let inv_d = inverseSqrt(max(dist_sq, 1e-8));
    let dist = dist_sq * inv_d;
    // Soft atmospheric corona + subtle 6-blade aperture diffraction star via Chebyshev cos(3*theta + 0.35).
    let corona = exp(-dist * 7.5) * 0.14 + exp(-dist * 24.0) * 0.22;
    let c = (delta.x * 0.9932 - delta.y * 0.1164) * inv_d;
    let c3 = abs(c * (4.0 * c * c - 3.0));
    let c3_2 = c3 * c3;
    let c3_4 = c3_2 * c3_2;
    let rays = (c3_4 * c3_4 * c3_2) * exp(-dist * 11.5) * 0.11;
    // Faint warm-cool chromatic ghost along the opposite optical axis.
    let gd = (sqrt(g_dist_sq) - 0.085) * 26.0;
    let ghost = exp(-(gd * gd)) * 0.032 * vec3(0.85, 0.96, 1.15);
    let edge_damp = 1.0 - smoothstep(0.75, 1.20, max(abs(ndc.x), abs(ndc.y)));
    let weather_damp = (1.0 - 0.85 * frame.rain) * smoothstep(-0.02, 0.14, frame.sun_direction.y);
    return (sun_tint * (corona + rays) + ghost) * (sun_vis * sun_lens_halo * edge_damp * weather_damp);
}

fn post(input: PostInput) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(taa_history));
    let size_f = vec2<f32>(size);
    // Compute screen-space UV derivatives in uniform control flow to detect whether Horizon is
    // running Render Resolution < 100% (upscaling) or > 100% (supersampling) vs native 1:1.
    let duv_x = abs(dpdx(input.uv.x));
    let duv_y = abs(dpdy(input.uv.y));
    let out_w = select(size_f.x, 1.0 / duv_x, duv_x > 1e-6);
    let out_h = select(size_f.y, 1.0 / duv_y, duv_y > 1e-6);
    let upscale_ratio = max(out_w / max(size_f.x, 1.0), out_h / max(size_f.y, 1.0));
    let is_upscaling = upscale_ratio > 1.04;
    let is_downscaling = upscale_ratio < 0.96;

    // Always index taa_history via normalized input.uv (never display-space input.pixel!)
    // so reduced Render Resolution fills the entire screen cleanly instead of clamping to a corner.
    let pixel = clamp(vec2<i32>(input.uv * size_f), vec2(0), size - 1);
    let submerged = frame.dimension == 0 && frame.eye_in == 1u;

    let raw_center = textureLoad(taa_history, pixel, 0);
    var center_rgb = raw_center.rgb;
    if is_downscaling {
        center_rgb = max(textureSampleLevel(taa_history, linear_sampler, input.uv, 0.0).rgb, vec3(0.0));
    }
    let center_sample = vec4(center_rgb, raw_center.a);
    var sample_uv = input.uv;
    var resolved: vec3<f32>;
    if submerged && underwater_distortion > 0.001 {
        // Subtle post-TAA underwater optical wave refraction (safe for TAA motion vectors)
        // + gentle peripheral diver-mask RGB Cauchy chromatic dispersion.
        let dist_amt = clamp(underwater_distortion, 0.0, 1.0);
        let t = frame.time * 1.15;
        let w1 = vec2(
            sin(input.uv.y * 14.0 + t) + 0.45 * cos(input.uv.x * 11.0 - t * 0.78),
            cos(input.uv.x * 13.0 + t * 0.92) + 0.45 * sin(input.uv.y * 10.5 + t * 0.71),
        );
        let edge_fade = smoothstep(0.0, 0.06, min(min(input.uv.x, 1.0 - input.uv.x), min(input.uv.y, 1.0 - input.uv.y)));
        let uv_shift = w1 * (0.00115 * dist_amt * edge_fade);
        sample_uv = clamp(input.uv + uv_shift, vec2(0.001), vec2(0.999));

        let radial = sample_uv - vec2(0.5);
        let r2 = dot(radial, radial);
        let ca_offset = radial * (0.0024 * dist_amt * r2);
        let uv_r = clamp(sample_uv + ca_offset, vec2(0.001), vec2(0.999));
        let uv_b = clamp(sample_uv - ca_offset, vec2(0.001), vec2(0.999));
        let col_r = textureSampleLevel(taa_history, linear_sampler, uv_r, 0.0).r;
        let col_g = textureSampleLevel(taa_history, linear_sampler, sample_uv, 0.0).g;
        let col_b = textureSampleLevel(taa_history, linear_sampler, uv_b, 0.0).b;
        let refracted = vec3(col_r, col_g, col_b);
        // Relax CAS sharpening underwater so distant geometry softens naturally with depth.
        let sharp = select(cas_sharpen(pixel, size, center_sample.rgb),
            spatial_upscale(input.uv, size, upscale_ratio, input.depth > 0.0), is_upscaling);
        resolved = mix(refracted, sharp, 0.25 * (1.0 - dist_amt * 0.65));
    } else {
        let heat = atmospheric_heat_distortion(input.uv, input.depth, center_sample, size);
        if heat.turb > 0.012 {
            sample_uv = heat.uv;
            if heat.turb < 0.22 {
                let sharp = select(cas_sharpen(pixel, size, center_sample.rgb),
                    spatial_upscale(input.uv, size, upscale_ratio, input.depth > 0.0), is_upscaling);
                resolved = mix(sharp, heat.color, smoothstep(0.012, 0.22, heat.turb));
            } else {
                resolved = heat.color;
            }
        } else if is_upscaling {
            resolved = spatial_upscale(input.uv, size, upscale_ratio, input.depth > 0.0);
        } else if input.depth > 0.0 && !is_downscaling {
            resolved = cas_sharpen(pixel, size, center_sample.rgb);
        } else {
            resolved = center_sample.rgb;
        }
    }

    if bloom_strength <= 0.0 {
        return vec4(resolved, 1.0);
    }

    let near_glow = textureSampleLevel(bloom_near, linear_sampler, sample_uv, 0.0).rgb;
    let wide_glow = textureSampleLevel(bloom_wide, linear_sampler, sample_uv, 0.0).rgb;
    let far_glow = textureSampleLevel(bloom_far, linear_sampler, sample_uv, 0.0).rgb;
    let halo_glow = 0.45 * wide_glow + 0.55 * far_glow;
    // Upstream Photon Bloomy Fog above water + Jaffe-McGlamery small-angle forward-scatter
    // optical PSF underwater, driven directly by full-res taa_history.a linear distance
    // (zero silhouette bleed and zero fog_transmittance render target dependency!).
    if frame.dimension == 0 {
        if frame.eye_in == 0u && input.depth > 0.0 && fog_strength > 0.0 {
            let lin_dist = select(length(view_position(input.uv, input.depth)), center_sample.a, center_sample.a > 0.0);
            let sky_open = smoothstep(0.05, 0.55, frame.eye_light_smooth.y);
            let day_mask = smoothstep(-0.04, 0.18, frame.sun_direction.y);
            let air_ext = mix(0.0022 + 0.0020 * frame.wetness, 0.014, frame.rain) * fog_strength * sky_open;
            let fog_opacity = clamp(1.0 - exp(-lin_dist * air_ext), 0.0, 1.0);
            let luma_guard = smoothstep(0.015, 0.14, dot(resolved, frame.luminance));
            let bloomy_w = fog_opacity * fog_opacity * fog_opacity * 0.11 * day_mask * luma_guard;
            resolved = mix(resolved, halo_glow, bloomy_w);
        } else if submerged {
            let uw_dist = select(
                select(max(frame.render_distance, 32.0), length(view_position(sample_uv, input.depth)), input.depth > 0.0),
                center_sample.a,
                center_sample.a > 0.0,
            );
            let uw_opacity = clamp(1.0 - exp(-min(uw_dist, 64.0) * 0.085), 0.0, 1.0);
            let psf_strength = mix(0.10, 0.26, clamp(underwater_distortion, 0.0, 1.0));
            resolved = mix(resolved, halo_glow, uw_opacity * uw_opacity * psf_strength);
        }
    }
    let uw_bloom_boost = select(1.0, 1.35, submerged);
    let multi_bloom = 0.42 * near_glow + 0.34 * wide_glow + 0.24 * far_glow;
    let lens_halo = physical_sun_halo(sample_uv, frame.resolution.x / max(frame.resolution.y, 1.0));
    return vec4(resolved + bloom_strength * uw_bloom_boost * multi_bloom + lens_halo, 1.0);
}
