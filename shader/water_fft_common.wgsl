// Shared 3-Cascade GPU 2D IFFT JONSWAP + TMA + Hasselmann Ocean Spectrum Solver
// Cascades packed into water_ocean (512x256 rgba16float) at Y = 0..128:
//   Cascade 0 [0..128,   0..128): L = 64.0 m (broad rolling ocean swells,   k in [0.05, 0.72])
//   Cascade 1 [128..256, 0..128): L = 15.7 m (mid-scale wind waves & chop,  k in [0.72, 3.30])
//   Cascade 2 [256..384, 0..128): L =  3.7 m (fine gravity-capillary chop,  k in [3.30, 52.0])
// Intermediate horizontal-FFT scratch lives in cloud_aux [384..768, 256..384) (unused atlas band).
// Each texel outputs 4 real spatial fields packed into rgba16float:
//   .r = wave height h (m)
//   .g = horizontal convergence / Jacobian folding (positive at sharp pinching crests -> foam)
//   .b = exact analytical X slope dh/dx
//   .a = exact analytical Z slope dh/dz

const FFT_N: u32 = 128u;
const FFT_INV_TAU: f32 = 0.159154943;
const FFT_G: f32 = 9.81;
const FFT_SIGMA_RHO: f32 = 7.28e-5; // water surface tension / density (m^3/s^2)
const FFT_LOOP_PERIOD: f32 = 300.0; // quantized loop period (s) so fp32 phase never drifts
const FFT_DOMEGA: f32 = TAU / 300.0;
const FFT_SCRATCH_ORIGIN = vec2<i32>(384, 256);

fn fft_cascade_length(cascade: u32) -> f32 {
    if cascade == 0u {
        return 22.0;
    }
    if cascade == 1u {
        return 6.8;
    }
    return 2.1;
}

fn fft_cascade_k_bounds(cascade: u32) -> vec2<f32> {
    if cascade == 0u {
        return vec2(0.25, 1.85);
    }
    if cascade == 1u {
        return vec2(1.85, 7.20);
    }
    return vec2(7.20, 26.0);
}

// Deterministic Box-Muller standard normal pair N(0, 1)^2 for Hermitian spectrum bins.
fn fft_gaussian_pair(m: vec2<i32>, cascade: u32) -> vec2<f32> {
    let p = vec2<f32>(f32(m.x), f32(m.y)) + vec2(f32(cascade) * 197.3, f32(cascade) * -131.7);
    var p3 = fract(vec3(p.x, p.y, p.x) * vec3(0.1031, 0.1030, 0.0973));
    p3 += vec3(dot(p3, p3.yxz + vec3(33.33)));
    let h = fract((p3.xx + p3.yz) * p3.zy);
    let u1 = max(h.x, 1e-6);
    let u2 = h.y * TAU;
    let r = sqrt(-2.0 * log(u1));
    return vec2(r * cos(u2), r * sin(u2));
}

// Exact Elfouhaily et al. (1997, JGR) Unified Gravity-Capillary Directional Spectrum
// + Kitaigorodskii TMA finite-depth attenuation (1.0x physical Parseval k-space amplitude).
// Unifies long gravity swells (B_L with JONSWAP peak enhancement) and wind-driven short
// gravity-capillary waves (B_H capillary peak at k_m = 370 rad/m) with wavenumber-dependent
// directional spreading Delta(k).
fn fft_jonswap_tma_amp(k_vec: vec2<f32>, dk: f32, k_bounds: vec2<f32>) -> f32 {
    let k = length(k_vec);
    if k < 1e-4 {
        return 0.0;
    }
    // Smooth band-split across the 3 cascades (zero double-counting, seamless handoff).
    let band_lo = smoothstep(k_bounds.x * 0.85, k_bounds.x * 1.15, k);
    let band_hi = 1.0 - smoothstep(k_bounds.y * 0.85, k_bounds.y * 1.15, k);
    let band = band_lo * band_hi;
    if band <= 1e-4 {
        return 0.0;
    }

    // Physical Beaufort 3..6 coastal wind speed U10 (m/s), fetch (18 km), and depth (12 m).
    let wind = weather_wind();
    let u10 = 5.0 + 7.0 * wind + 3.5 * frame.rain;
    let fetch = 18000.0;
    let depth = 12.0;

    // Exact gravity-capillary dispersion omega(k) and phase speed c(k) = omega(k) / k.
    let omega = sqrt(FFT_G * k + FFT_SIGMA_RHO * k * k * k);
    let c = omega / k;
    let c_m = 0.23;   // minimum gravity-capillary phase speed (m/s)
    let k_m = 370.0;  // capillary peak wavenumber (rad/m)

    // Inverse wave age Omega_c (Elfouhaily 1997 Eq. 37) and Wu (1980) friction velocity u*.
    let f_dim = (FFT_G * fetch) / max(u10 * u10, 1.0);
    let omega_c = clamp(0.84 * pow(max(tanh(pow(f_dim / 22000.0, 0.4)), 0.05), -0.75), 0.84, 5.0);
    let u_star = max(0.037 * u10, 0.12);

    // Peak wavenumber k_p and peak phase speed c_p.
    let k_p = (FFT_G * omega_c * omega_c) / max(u10 * u10, 1.0);
    let c_p = sqrt(FFT_G / max(k_p, 1e-4));

    // Long-wave curvature spectrum B_L(k) (Elfouhaily 1997 Eqs. 31-36).
    let k_ratio = k / max(k_p, 1e-4);
    let sqrt_kr = sqrt(max(k_ratio, 1e-5));
    let l_pm = exp(-1.25 / max(k_ratio * k_ratio, 1e-4));
    let gamma_j = select(1.7, 1.7 + 6.0 * (log(omega_c) * 0.4342945), omega_c > 1.0);
    let sigma_j = 0.08 * (1.0 + 4.0 / (omega_c * omega_c * omega_c));
    let d_kr = (sqrt_kr - 1.0) / max(sigma_j, 1e-4);
    let j_p = pow(gamma_j, exp(-0.5 * d_kr * d_kr));
    let f_p = l_pm * j_p * exp(-0.3162278 * omega_c * (sqrt_kr - 1.0));
    let alpha_p = 0.006 * sqrt(omega_c);
    let b_long = 0.5 * alpha_p * (c_p / max(c, 1e-4)) * f_p;

    // Short-wave gravity-capillary curvature spectrum B_H(k) (Elfouhaily 1997 Eqs. 40-44).
    let ln_u = log(max(u_star / c_m, 0.15));
    let alpha_m = max(0.01 * select(1.0 + ln_u, 1.0 + 3.0 * ln_u, u_star > c_m), 0.002);
    let d_km = k / k_m - 1.0;
    let f_m = exp(-0.25 * d_km * d_km);
    let b_short = 0.5 * alpha_m * (c_m / max(c, 1e-4)) * f_m * l_pm;

    // Unified omnidirectional elevation spectrum S(k) = (B_L + B_H) / k^3.
    let s_k = (b_long + b_short) / max(k * k * k, 1e-6);

    // Kitaigorodskii TMA finite-depth attenuation factor.
    let wh = omega * sqrt(depth / FFT_G);
    var phi_tma = 1.0;
    if wh <= 1.0 {
        phi_tma = 0.5 * wh * wh;
    } else if wh < 2.0 {
        let q = 2.0 - wh;
        phi_tma = 1.0 - 0.5 * q * q;
    }

    // Elfouhaily (1997) wavenumber-dependent directional spreading Delta(k) around Proton wind axis.
    let cos_th = clamp((k_vec.x * 0.8660254 + k_vec.y * 0.5) / k, -1.0, 1.0);
    let cos_2th = 2.0 * cos_th * cos_th - 1.0;
    let a_m = 0.13 * (u_star / c_m);
    let delta_k = tanh(0.1732868 + 4.0 * pow(max(c / max(c_p, 1e-4), 1e-4), 2.5)
        + a_m * pow(max(c_m / max(c, 1e-4), 1e-4), 2.5));
    // Downwind propagation bias keeps traveling swells moving with the wind while short chop spreads.
    let fwd_bias = select(0.28, 1.72, cos_th > 0.0);
    let spread = (1.0 + delta_k * cos_2th) * (0.1591549 * mix(1.0, fwd_bias, 0.65));

    // Exact 2D k-space amplitude sqrt(2 * (S(k)/k) * D(k,theta) * Phi_TMA * dk^2).
    let energy = max(2.0 * (s_k / k) * phi_tma * spread * (dk * dk), 0.0);
    let hi_taper = 1.0 - 0.35 * smoothstep(16.0, 26.0, k);
    return sqrt(energy) * band * hi_taper;
}

// Evaluates time-evolved Hermitian spectrum h(k, t) and packs 4 real spatial fields into
// 2 complex numbers: F0 = h + i*(div D), F1 = (dh/dx) + i*(dh/dz).
fn fft_eval_spectrum_packed(nx: u32, nz: u32, cascade: u32) -> vec4<f32> {
    let mx = select(i32(nx), i32(nx) - i32(FFT_N), nx >= 64u);
    let mz = select(i32(nz), i32(nz) - i32(FFT_N), nz >= 64u);
    if mx == 0 && mz == 0 {
        return vec4(0.0);
    }
    let L = fft_cascade_length(cascade);
    let dk = TAU / L;
    let k_vec = vec2<f32>(f32(mx), f32(mz)) * dk;
    let k = length(k_vec);
    let bounds = fft_cascade_k_bounds(cascade);

    let amp_pos = fft_jonswap_tma_amp(k_vec, dk, bounds);
    let amp_neg = fft_jonswap_tma_amp(-k_vec, dk, bounds);
    if amp_pos <= 1e-7 && amp_neg <= 1e-7 {
        return vec4(0.0);
    }

    let g_pos = fft_gaussian_pair(vec2<i32>(mx, mz), cascade);
    let g_neg = fft_gaussian_pair(vec2<i32>(-mx, -mz), cascade);
    let h0_pos = g_pos * (amp_pos * 0.70710678);
    let h0_neg_conj = vec2(g_neg.x, -g_neg.y) * (amp_neg * 0.70710678);

    // Quantized 300 s loop phase evolution predicted +1 frame ahead for water_ocean_previous read.
    let omega_raw = sqrt(FFT_G * k + FFT_SIGMA_RHO * k * k * k);
    let omega = max(round(omega_raw / FFT_DOMEGA), 1.0) * FFT_DOMEGA;
    let t_next = frame.time + clamp(frame.delta_time, 0.0, 0.1);
    let t_loop = fract((t_next * 0.85) / FFT_LOOP_PERIOD) * FFT_LOOP_PERIOD;
    let wt = fract(omega * t_loop * FFT_INV_TAU) * TAU;
    let c = cos(wt);
    let s = sin(wt);

    // h(k, t) = h0(k) * e^(-i*wt) + h0*(-k) * e^(+i*wt)
    let term_p = vec2(h0_pos.x * c + h0_pos.y * s, h0_pos.y * c - h0_pos.x * s);
    let term_n = vec2(h0_neg_conj.x * c - h0_neg_conj.y * s, h0_neg_conj.y * c + h0_neg_conj.x * s);
    let hk = term_p + term_n;

    // Pack 4 real outputs into 2 complex channels:
    //   F0 = (1 + i*k) * hk          -> Re = height h, Im = convergence (div D) for Jacobian foam
    //   F1 = (-kz + i*kx) * hk       -> Re = dh/dx,    Im = dh/dz
    let f0 = vec2(hk.x - k * hk.y, hk.y + k * hk.x);
    let f1 = vec2(-k_vec.y * hk.x - k_vec.x * hk.y, k_vec.x * hk.x - k_vec.y * hk.y);
    return vec4(f0.x, f0.y, f1.x, f1.y);
}
