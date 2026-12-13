override water_reflections: bool = true;
override native_water_mirror: bool = false;

struct WaterSurface {
    normal: vec3<f32>,
    wave_dir: vec2<f32>,
    height: f32,
    crest: f32,
    flow_slope: f32,
    lost_var_uv: vec2<f32>,
    swash: f32,
}

struct ShoreInfo {
    onshore_dir: vec2<f32>,
    conf: f32,
    steepness: f32,
}

struct WaveEvalResult {
    slope: vec2<f32>,
    height: f32,
    crest: f32,
    lost_var_uv: vec2<f32>,
}

const WATER_INV_TAU: f32 = 0.159154943;
const WATER_SIMPLEX_F2: f32 = 0.366025404; // 0.5 * (sqrt(3) - 1)
const WATER_SIMPLEX_G2: f32 = 0.211324865; // (3 - sqrt(3)) / 6

// Precision-safe 2D -> 3D deterministic hash in [0, 1) (no sin() overflow at large world coords).
fn water_hash32(p: vec2<f32>) -> vec3<f32> {
    var p3 = fract(vec3(p.x, p.y, p.x) * vec3(0.1031, 0.1030, 0.0973));
    p3 += vec3(dot(p3, p3.yxz + vec3(33.33)));
    return fract((p3.xxy + p3.yzz) * p3.zyx);
}

// Deliot-Heitz / Lutz (HPG 2024) variance-preserving 3-tap Simplex aperiodic texture blend.
// Eliminates all visible tiling of surface_noise from any altitude while preserving contrast.
fn water_aperiodic_noise(uv: vec2<f32>) -> vec4<f32> {
    let q = uv * 1.35;
    let s = (q.x + q.y) * WATER_SIMPLEX_F2;
    let i = floor(q + vec2(s));
    let t = (i.x + i.y) * WATER_SIMPLEX_G2;
    let x0 = q - (i - vec2(t));
    let i1 = select(vec2(0.0, 1.0), vec2(1.0, 0.0), x0.x > x0.y);
    let x1 = x0 - i1 + vec2(WATER_SIMPLEX_G2);
    let x2 = x0 - vec2(1.0 - 2.0 * WATER_SIMPLEX_G2);

    let t0 = max(1.0 - 2.0 * dot(x0, x0), 0.0);
    let t1 = max(1.0 - 2.0 * dot(x1, x1), 0.0);
    let t2 = max(1.0 - 2.0 * dot(x2, x2), 0.0);
    let w = vec3(t0 * t0, t1 * t1, t2 * t2);
    let wn = w / max(w.x + w.y + w.z, 1e-4);

    let o0 = water_hash32(i).xy;
    let o1 = water_hash32(i + i1).xy;
    let o2 = water_hash32(i + vec2(1.0, 1.0)).xy;

    let s0 = textureSampleLevel(surface_noise, surface_noise_sampler, uv + o0, 0.0);
    let s1 = textureSampleLevel(surface_noise, surface_noise_sampler, uv + o1, 0.0);
    let s2 = textureSampleLevel(surface_noise, surface_noise_sampler, uv + o2, 0.0);

    let blended = s0 * wn.x + s1 * wn.y + s2 * wn.z;
    let vp_gain = inverseSqrt(max(dot(wn, wn), 0.25));
    return clamp(vec4(0.5) + (blended - vec4(0.5)) * vp_gain, vec4(0.0), vec4(1.0));
}

// Seam-free manual bilinear sampler into a 128x128 JONSWAP+TMA FFT cascade in water_ocean.
// Returns vec4(height_m, jacobian_convergence, dh_dx, dh_dz).
fn water_fft_tile(pos_m: vec2<f32>, tile_x: i32, tile_len: f32) -> vec4<f32> {
    let uv = (pos_m / tile_len) * 128.0 - vec2(0.5);
    let base = vec2<i32>(floor(uv));
    let f = fract(uv);
    let x0 = base.x & 127;
    let y0 = base.y & 127;
    let x1 = (x0 + 1) & 127;
    let y1 = (y0 + 1) & 127;
    let s00 = textureLoad(water_ocean_previous, vec2<i32>(tile_x + x0, y0), 0);
    let s10 = textureLoad(water_ocean_previous, vec2<i32>(tile_x + x1, y0), 0);
    let s01 = textureLoad(water_ocean_previous, vec2<i32>(tile_x + x0, y1), 0);
    let s11 = textureLoad(water_ocean_previous, vec2<i32>(tile_x + x1, y1), 0);
    return mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);
}

// Lutz et al. (HPG 2024) / Deliot-Heitz variance-preserving 3-tap hexagonal aperiodic FFT blend.
// Uses constant-orientation random tile translations per hexagonal cell (zero world-coord
// rotation -> zero moire/folding, exact gradient preservation, 100% aperiodic at any altitude).
fn water_fft_hex_tile(pos_m: vec2<f32>, tile_x: i32, tile_len: f32) -> vec4<f32> {
    let q = pos_m * (1.25 / tile_len);
    let s = (q.x + q.y) * WATER_SIMPLEX_F2;
    let i = floor(q + vec2(s));
    let t = (i.x + i.y) * WATER_SIMPLEX_G2;
    let x0 = q - (i - vec2(t));
    let i1 = select(vec2(0.0, 1.0), vec2(1.0, 0.0), x0.x > x0.y);
    let x1 = x0 - i1 + vec2(WATER_SIMPLEX_G2);
    let x2 = x0 - vec2(1.0 - 2.0 * WATER_SIMPLEX_G2);

    let t0 = max(1.0 - 2.0 * dot(x0, x0), 0.0);
    let t1 = max(1.0 - 2.0 * dot(x1, x1), 0.0);
    let t2 = max(1.0 - 2.0 * dot(x2, x2), 0.0);
    let w = vec3(t0 * t0, t1 * t1, t2 * t2);
    let wn = w / max(w.x + w.y + w.z, 1e-4);

    let o0 = water_hash32(i).xy * tile_len;
    let o1 = water_hash32(i + i1).xy * tile_len;
    let o2 = water_hash32(i + vec2(1.0, 1.0)).xy * tile_len;

    let s0 = water_fft_tile(pos_m + o0, tile_x, tile_len);
    let s1 = water_fft_tile(pos_m + o1, tile_x, tile_len);
    let s2 = water_fft_tile(pos_m + o2, tile_x, tile_len);

    // Exact variance preservation (1 / sqrt(sum w_i^2)) prevents flat/blurry hex seams.
    let vp_gain = inverseSqrt(max(dot(wn, wn), 0.33));
    return (s0 * wn.x + s1 * wn.y + s2 * wn.z) * vp_gain;
}

// Fast 2-cascade FFT heightfield sample (Cascade 0 + Cascade 1) for 2-step steep wave parallax
// synced 1:1 with the GPU Elfouhaily + TMA surface normals.
fn water_wave_height_fast(coord: vec2<f32>, wave_direction: vec2<f32>, time: f32, flowing: bool) -> f32 {
    let p = -coord;
    let drift = select(vec2(0.0), wave_direction * (1.8 * time), flowing);
    let c0 = water_fft_tile(p + drift, 0, 22.0).x;
    let c1 = water_fft_tile(p + drift * 1.4, 128, 6.8).x;
    return clamp(0.5 + (c0 * 1.15 + c1 * 1.45), 0.0, 1.0);
}

const WATER_WIND_X: f32 = 0.8660254;
const WATER_WIND_Y: f32 = 0.5;

// 3-Cascade GPU 2D IFFT Elfouhaily (1997) + TMA Ocean Evaluator + Lutz (HPG 2024) Hex Blending:
//   Cascade 0 [0..128):   L = 22.0 m (natural 3.4..22 m rolling swells, 3-tap hex aperiodic)
//   Cascade 1 [128..256): L =  6.8 m (hero 0.87..3.4 m liquid wind waves, hex at mid-range)
//   Cascade 2 [256..384): L =  2.1 m (crisp 0.24..0.87 m close-up gravity-capillary facets)
fn water_wave_eval(coord: vec2<f32>, wave_direction: vec2<f32>, time: f32, flowing: bool,
    footprint: f32, coastal_damp: f32, wind_val: f32, slope_gain: f32,
    cap_gain: f32, do_capillary: bool) -> WaveEvalResult {
    let dir0 = normalize(wave_direction + vec2(1e-5, 0.0));
    let perp = vec2(-dir0.y, dir0.x);

    let p_world = -coord;
    let p_fft = select(p_world, p_world + dir0 * (2.0 * time), flowing);

    // Aperiodic cat's-paw wind-gust envelope (3-tap variance-preserving Simplex blend).
    let drift_still = p_world - vec2(WATER_WIND_X, WATER_WIND_Y) * (0.30 * time);
    let drift_flow = p_world - dir0 * (0.65 * time);
    let group_drift = select(drift_still, drift_flow, flowing);
    let env_lo = water_aperiodic_noise(group_drift * 0.0085);
    let catspaw_raw = smoothstep(0.24, 0.78, env_lo.a);
    let catspaw = mix(0.35, 1.32, catspaw_raw);

    // Per-cascade Nyquist gates (calibrated to real pixel footprint -> Cascade 1 & 2 stay crisp
    // throughout medium distance instead of dropping out early and leaving naked Cascade 0 blobs).
    let nyq0 = 1.0 - smoothstep(0.45, 1.65, footprint);
    let nyq1 = 1.0 - smoothstep(0.14, 0.52, footprint);
    let nyq2 = 1.0 - smoothstep(0.048, 0.19, footprint);

    let cd0 = mix(0.16, 1.0, coastal_damp);
    let cd1 = mix(0.48, 1.0, coastal_damp);
    let cd2 = mix(0.78, 1.0, coastal_damp);
    let cd_cap = mix(0.82, 1.0, coastal_damp);

    // Cascade 0 (L = 22.0 m): Lutz (HPG 2024) 3-tap hexagonal aperiodic blend (zero tiling!).
    let s0 = water_fft_hex_tile(p_fft, 0, 22.0);

    // Cascade 1 (L = 6.8 m): hero mid-scale liquid wind waves (hex-blended past close range).
    var s1 = vec4(0.0);
    if nyq1 > 0.001 {
        if footprint > 0.10 {
            s1 = water_fft_hex_tile(p_fft + vec2(3.7, -2.3), 128, 6.8);
        } else {
            s1 = water_fft_tile(p_fft + vec2(3.7, -2.3), 128, 6.8);
        }
    }

    // Cascade 2 (L = 2.1 m): crisp close-up Elfouhaily gravity-capillary facets.
    var s2 = vec4(0.0);
    if nyq2 > 0.001 {
        s2 = water_fft_tile(p_fft + vec2(-5.9, 6.4), 256, 2.1);
    }

    // Balanced multi-scale weights: Cascade 1 & 2 lead close/mid liquid texture while Cascade 0
    // provides subtle rolling swells (no giant rounded medium-distance pillows).
    let w0 = cd0 * nyq0 * 0.50;
    let w1 = cd1 * nyq1 * 1.00;
    let w2 = cd2 * nyq2 * 0.62 * mix(0.80, 1.18, catspaw_raw);
    let slope_linear = s0.zw * w0 + s1.zw * w1 + s2.zw * w2;

    let raw_height = s0.x * (cd0 * 1.15) + s1.x * (cd1 * 1.35) + s2.x * (cd2 * 0.50);
    let h_norm = clamp(0.46 + raw_height * 1.65, 0.0, 1.0);
    // Exact FFT Jacobian crest convergence (positive at pinching crests -> whitecaps & crest SSS).
    let conv_total = s0.y * (cd0 * 0.75) + s1.y * (cd1 * 0.90) + s2.y * (cd2 * 0.28);
    // Tessendorf (2001) choppy-wave chain-rule slope sharpening:
    // horizontal displacement pinches crests (conv > 0 -> steeper peak) and widens troughs (conv < 0).
    let chop_lambda = mix(0.18, 0.36, wind_val) * coastal_damp;
    let chop_denom = max(1.0 - chop_lambda * clamp(conv_total, -1.2, 1.4), 0.58);
    let slope_world = slope_linear / chop_denom;
    let crest = clamp(smoothstep(0.10, 0.92, conv_total * 0.85 + max(raw_height, 0.0) * 1.05), 0.0, 1.0);

    var total_slope = -slope_world * slope_gain;

    // Analytical anisotropic LEADR / Cox-Munk slope variance handoff for sub-pixel FFT cascades.
    let wind_rms = 0.068 + 0.062 * wind_val + 0.042 * frame.rain;
    let sg2 = slope_gain * slope_gain * (wind_rms * wind_rms);
    var var_uv = vec2(0.0);
    var_uv += vec2(0.76, 0.24) * ((1.0 - nyq0 * nyq0) * (cd0 * cd0) * 0.38 * sg2);
    var_uv += vec2(0.62, 0.38) * ((1.0 - nyq1 * nyq1) * (cd1 * cd1) * 0.42 * sg2);
    var_uv += vec2(0.52, 0.48) * ((1.0 - nyq2 * nyq2) * (cd2 * cd2) * 0.20 * sg2);

    // Subtle 2-band close-up capillary shimmer (soft & clean, never harsh high-freq noise).
    let leeward_slope = clamp((slope_world.x * WATER_WIND_X + slope_world.y * WATER_WIND_Y) * 1.10, 0.0, 1.0);
    let parasitic = 0.48 + 0.65 * crest + 0.35 * leeward_slope;
    let cap_base = cap_gain * catspaw * cd_cap * parasitic * (0.50 + 0.62 * wind_val);

    let cap_nyq0 = 1.0 - smoothstep(0.022, 0.085, footprint);
    let cap_nyq1 = 1.0 - smoothstep(0.014, 0.055, footprint);
    let ca0 = cap_base * 0.011;
    let ca1 = cap_base * 0.007;

    let cd_a = dir0 * 0.9511 + perp * 0.3090;
    let cd_b = dir0 * 0.6691 - perp * 0.7431;

    if do_capillary && cap_nyq0 > 0.001 {
        let pa = 24.0 * dot(cd_a, coord) - fract(8.95 * time * WATER_INV_TAU) * TAU + 1.1;
        total_slope -= cd_a * (cos(pa) * (0.80 + 0.20 * sin(pa)) * (ca0 * cap_nyq0));
        if cap_nyq1 > 0.001 {
            let pb = 36.0 * dot(cd_b, coord) - fract(11.15 * time * WATER_INV_TAU) * TAU + 2.6;
            total_slope -= cd_b * (cos(pb) * (ca1 * cap_nyq1));
        }
    }

    var_uv += vec2(0.86, 0.14) * ((1.0 - cap_nyq0 * cap_nyq0) * 0.5 * ca0 * ca0);
    var_uv += vec2(0.45, 0.55) * ((1.0 - cap_nyq1 * cap_nyq1) * 0.5 * ca1 * ca1);

    return WaveEvalResult(total_slope, h_norm, crest, var_uv);
}

// Lutz (HPG 2024) 3-tap hexagonal aperiodic distant Cascade 0 swells (zero aerial tiling).
fn water_swell_slope(position: vec2<f32>, time: f32) -> vec2<f32> {
    return -water_fft_hex_tile(position, 0, 22.0).zw;
}

// Single dispersive capillary raindrop ring packet (shorter capillary waves lead ahead of wake).
fn water_rain_ring_layer(p: vec2<f32>, rate: f32, seed: vec2<f32>) -> vec2<f32> {
    let cell = floor(p);
    let local = fract(p) - 0.5;
    let h1 = fract(sin(dot(cell + seed, vec2(127.1, 311.7))) * 43758.5453);
    let h2 = fract(sin(dot(cell + seed, vec2(269.5, 183.3))) * 43758.5453);
    let phase = fract(frame.time * rate + h1);
    let center = (vec2(h1, h2) - 0.5) * 0.44;
    let delta = local - center;
    let dist = length(delta);
    let radius = phase * 0.47;
    let offset = dist - radius;
    let env_arg = offset * 20.0;
    let om = 1.0 - phase;
    let ring = exp(-env_arg * env_arg) * om * om * smoothstep(0.0, 0.08, phase);
    // Capillary dispersion chirp: leading edge has higher spatial frequency than trailing wake.
    let chirp = 32.0 + 18.0 * clamp(offset * 5.0, -0.4, 1.0);
    let wave = sin(offset * chirp) * ring;
    return delta / max(dist, 0.02) * (wave * 0.13);
}

// Dual rotated incommensurate layers of dispersive concentric raindrop impact rings.
fn water_rain_ripple_slope(world_xz: vec2<f32>) -> vec2<f32> {
    let r0 = water_rain_ring_layer(world_xz * 1.18, 1.38, vec2(0.0, 0.0));
    let q = world_xz * 1.67 + vec2(11.3, 7.9);
    let p1 = vec2(0.7986 * q.x + 0.6018 * q.y, -0.6018 * q.x + 0.7986 * q.y);
    let r1_local = water_rain_ring_layer(p1, 1.62, vec2(19.7, 31.3));
    let r1 = vec2(0.7986 * r1_local.x - 0.6018 * r1_local.y,
                  0.6018 * r1_local.x + 0.7986 * r1_local.y);
    return r0 + r1 * 0.82;
}

fn water_wave_normal(input: MaterialInput, view_ray: vec3<f32>, distance: f32,
    detail: vec2<f32>, footprint: f32, coastal_damp: f32, vertical_depth: f32,
    shore: ShoreInfo) -> WaterSurface {
    let flat = input.normal;
    let side = input.face >= 2u;
    let flow_slope = select(select(0.0, clamp(1.0 - flat.y, 0.0, 1.0), flat.y > 0.05), 1.0, side);
    let default_dir = vec2(0.8660254, 0.5);
    let incidence = abs(dot(view_ray, flat));
    let fade = detail.x;
    if wave_strength <= 0.0 {
        return WaterSurface(flat, default_dir, 0.0, 0.0, flow_slope, vec2(0.0), 0.0);
    }
    let world = input.position + frame.camera_position;
    let sky = clamp(input.light.y, 0.0, 1.0);
    let wind_val = weather_wind();
    let sky_open = sky * (2.0 - sky);
    // Beaufort wind scaling; depth damping is applied per-octave inside water_wave_eval so
    // shallow beaches keep crisp shoreline wavelets while long swells damp physically.
    let wind_scale = mix(0.48, 0.68 + 0.78 * wind_val + 0.35 * frame.rain, sky_open);

    // Gentle distant swells ONLY after near-field FFT cascades fade out (zero double-counting!).
    var swell_slope = vec3(0.0);
    let far_blend = (1.0 - fade) * detail.y;
    let swell_amp = wave_strength * 0.22 * mix(0.25, 1.0, sky_open) * mix(0.18, 1.0, coastal_damp);
    if abs(flat.y) > 0.99 && far_blend > 0.005 {
        let slope = water_swell_slope(world.xz, frame.time);
        swell_slope = vec3(slope.x, 0.0, slope.y) * sign(flat.y) * (swell_amp * far_blend);
    }
    let swell_lost_var = (swell_amp * swell_amp * 0.04) * (1.0 - detail.y * detail.y);

    if fade <= 0.0 {
        // Far horizon: analytical LEADR variance from unresolved gravity + capillary spectrum.
        let far_rms = wave_strength * (0.068 + 0.048 * wind_val + 0.068 * frame.rain) * mix(0.45, 1.0, coastal_damp);
        let far_var_uv = vec2(far_rms * far_rms * 1.24, far_rms * far_rms * 0.76) + vec2(swell_lost_var);
        let swell_normal = normalize(flat + swell_slope);
        let safe_swell = select(flat, swell_normal, dot(-view_ray, swell_normal) > 0.001);
        return WaterSurface(safe_swell, default_dir, 0.0, 0.0, flow_slope, far_var_uv, 0.0);
    }

    let axis_u = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, -1.0), input.face >= 4u);
    let axis_v = select(vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0), side);
    var coord = -vec2(dot(world, axis_u), dot(world, axis_v));
    let flowing = side || abs(flat.y) < 0.99;
    var direction = default_dir;
    var normal_sign = select(-1.0, 1.0, flat.y >= 0.0);
    if side {
        direction = vec2(0.0, 1.0);
        let outward = cross(axis_u, axis_v) * select(-1.0, 1.0, input.face % 2u == 1u);
        normal_sign = select(-1.0, 1.0, dot(flat, outward) >= 0.0);
    } else if flowing {
        // Horizon's geometric normal faces the eye. Orient it up to find downhill.
        // Wave coordinates are negated, so negate downhill in wave space as well.
        direction = normalize(flat.xz) * -normal_sign;
    }
    let world_wave_dir = select(default_dir, normalize(flat.xz * normal_sign + vec2(1e-5, 0.0)), !side && abs(flat.y) < 0.99);

    let time = frame.time * select(0.54, 0.85, flowing);
    let near_calm = mix(0.62, 1.0, smoothstep(4.0, 26.0, distance));
    if water_parallax && distance < 20.0 && incidence > 0.08 {
        // 2-step steep FFT wave parallax so crests rise above troughs without distorting submerged steps.
        let parallax_fade = 1.0 - smoothstep(10.0, 20.0, distance);
        let tangent_view = vec2(dot(view_ray, axis_u), dot(view_ray, axis_v));
        let p_scale = 0.042 * near_calm * wave_strength * parallax_fade
            * mix(0.20, 1.0, coastal_damp) / max(incidence, 0.25);
        let h0 = water_wave_height_fast(coord, direction, time, flowing);
        coord += tangent_view * ((h0 - 0.46) * p_scale);
        let h1 = water_wave_height_fast(coord, direction, time, flowing);
        coord += tangent_view * ((h1 - h0) * (p_scale * 0.55));
    }

    // Physical JONSWAP+TMA slope scaling, gently calmed near the player and ramped to full strength further out.
    let still_gain = mix(0.28, 1.0, sky_open) * near_calm;
    let slope_gain = select(still_gain, 1.05, flowing) * wave_strength;
    let cap_gain = select(wave_strength * mix(0.26, 0.65, sky_open) * near_calm, 0.0, side);
    let do_cap = !side && distance < 22.0 && footprint < 0.09;

    let wave = water_wave_eval(coord, direction, time, flowing, footprint, coastal_damp,
        wind_val, slope_gain, cap_gain, do_cap);
    var total_var_uv = wave.lost_var_uv + vec2(swell_lost_var);

    var ripple = axis_u * wave.slope.x + axis_v * wave.slope.y;
    var extra_slope = vec3(0.0);
    // Smooth shoreline swash pulse for synchronized waterline foam (no aliased depth-step normal folding).
    let swash_crest = select(
        0.0,
        (0.5 + 0.5 * sin(fract(0.95 * frame.time * WATER_INV_TAU) * TAU + dot(world.xz, vec2(0.45, 0.35))))
            * (1.0 - smoothstep(0.05, 0.45, vertical_depth)),
        !flowing && vertical_depth < 0.5,
    );

    if !side && frame.rain > 0.0 && sky > 0.72 {
        let rain_sky = frame.rain * smoothstep(0.72, 0.95, sky);
        let rain_nyq = (1.0 - smoothstep(0.035, 0.15, footprint)) * (1.0 - smoothstep(16.0, 30.0, distance));
        if rain_nyq > 0.005 {
            let splash = water_rain_ripple_slope(world.xz);
            extra_slope += (axis_u * splash.x + axis_v * splash.y) * (rain_sky * rain_nyq * 1.45);
        }
        let rain_rms = 0.095 * rain_sky;
        total_var_uv += vec2(rain_rms * rain_rms * (1.0 - rain_nyq * rain_nyq));
    }

    let tangent_ripple = ripple - flat * dot(flat, ripple);
    let tangent_extra = extra_slope - flat * dot(flat, extra_slope);
    let normal = normalize(flat + swell_slope + (tangent_ripple + tangent_extra) * normal_sign);
    // Extreme grazing angles can place the perturbed surface behind the eye ray.
    let safe_normal = select(flat, normal, dot(-view_ray, normal) > 0.001);
    let crest_fade = fade * mix(0.42, 1.0, coastal_damp) * min(wave_strength, 1.0);
    return WaterSurface(safe_normal, world_wave_dir, wave.height * crest_fade,
        wave.crest * crest_fade, flow_slope, total_var_uv, swash_crest);
}

const WATER_IOR: f32 = 1.333;
const WATER_MAX_THICKNESS: f32 = 28.0;
const WATER_UV_TO_NDC = vec2(2.0, -2.0);

fn water_opaque_depth(pixel: vec2<i32>) -> f32 {
    return textureLoad(opaque_depth, pixel, 0);
}

fn water_opaque_color(pixel: vec2<i32>) -> vec3<f32> {
    return textureLoad(opaque_color, pixel, 0).rgb;
}

fn water_mirror_sample(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(reflection, reflection_sampler, uv, 0.0);
}

fn water_view_position(ndc: vec2<f32>, depth: f32) -> vec3<f32> {
    let position = frame.projection_inverse * vec4(ndc, depth, 1.0);
    return position.xyz / max(abs(position.w), 0.00001);
}

fn water_pixel(uv: vec2<f32>, size: vec2<i32>) -> vec2<i32> {
    return clamp(vec2<i32>(uv * vec2<f32>(size)), vec2(0), size - 1);
}

fn water_ndc(pixel: vec2<i32>, size: vec2<i32>) -> vec2<f32> {
    return ((vec2<f32>(pixel) + 0.5) / vec2<f32>(size) - 0.5) * WATER_UV_TO_NDC;
}

fn water_screen_edge(uv: vec2<f32>, margin: f32) -> f32 {
    let edge = min(uv, 1.0 - uv);
    return smoothstep(0.003, margin, min(edge.x, edge.y));
}

fn water_limit_offset(offset: vec2<f32>, limit: f32) -> vec2<f32> {
    return offset / max(1.0, length(offset) / limit);
}

fn water_fresnel(cosine: f32, eta: f32) -> f32 {
    let sin2_transmitted = eta * eta * (1.0 - cosine * cosine);
    if sin2_transmitted >= 1.0 {
        return 1.0;
    }
    let transmitted = sqrt(1.0 - sin2_transmitted);
    let perpendicular = (eta * cosine - transmitted) / (eta * cosine + transmitted);
    let parallel = (cosine - eta * transmitted) / (cosine + eta * transmitted);
    return 0.5 * (perpendicular * perpendicular + parallel * parallel);
}

fn water_light_visibility(position: vec3<f32>, normal: vec3<f32>) -> f32 {
    if !shadows {
        return 1.0;
    }
    var vis = 1.0;
    let sm_active = pack_shadow_active();
    if sm_active {
        let bias = pack_shadow_texel() * 0.45;
        let shadow = pack_shadow_position(position + normal * bias);
        if all(shadow >= vec3(0.0)) && all(shadow <= vec3(1.0)) {
            let fade = pack_shadow_edge_fade(position, shadow);
            if fade < 1.0 {
                vis = mix(pack_shadow_compare(shadow.xy, shadow.z - 0.00024, false), 1.0, fade);
            }
        }
    }
    if vis > 0.01 && cached_distant_shadows && frame.light_direction.y > 0.0005 {
        let prev_hf_anc = hf_anchor(frame.camera_position.xz - frame.camera_motion.xz);
        let d_start = select(4.0, hf_shadow_map_exit(position, frame.light_direction, 88.0, 4.0), sm_active);
        let hf_occ = hf_trace_occlusion(world_volumes_previous, cloud_noise_atlas_sampler, prev_hf_anc,
            frame.camera_position + position + vec3(0.0, 0.35, 0.0), d_start, 400.0, 10u, 0.5, 0.85, 1.0);
        vis *= 1.0 - hf_occ;
    }
    return vis;
}

fn water_refracted_sample(input: MaterialInput, pixel: vec2<i32>, size: vec2<i32>, bottom: vec3<f32>,
    thickness: f32, view_ray: vec3<f32>, normal: vec3<f32>, eta: f32, unwarped: vec3<f32>) -> vec4<f32> {
    let original = vec4(unwarped, thickness);
    let edge = water_screen_edge(input.screen, 0.025);
    if thickness <= 0.025 || edge <= 0.0 || dot(normal, input.normal) > 0.999999 {
        return original;
    }

    // Only the ripple normal displaces the refracted background. Comparing the
    // two refracted rays keeps the air/water index and removes the flat bend.
    let flat_ray = refract(view_ray, input.normal, eta);
    let wavy_ray = refract(view_ray, normal, eta);
    if dot(flat_ray, flat_ray) < 0.5 || dot(wavy_ray, wavy_ray) < 0.5 {
        return original;
    }
    let bend = (frame.view * vec4(wavy_ray - flat_ray, 0.0)).xyz;
    let shifted = frame.projection * vec4(bottom + bend * (min(thickness, 6.0) * 1.45), 1.0);
    if shifted.w <= 0.01 {
        return original;
    }
    let viewport = vec2<f32>(size);
    let shifted_ndc = shifted.xy / shifted.w;
    let displacement = (shifted_ndc - water_ndc(pixel, size)) / WATER_UV_TO_NDC * viewport;
    let max_px = 0.012 * viewport.y * smoothstep(0.05, 0.55, thickness);
    let offset = water_limit_offset(displacement, max(max_px, 0.5)) * edge;
    if dot(offset, offset) < 0.08 {
        return original;
    }
    let sample_at = vec2<f32>(pixel) + offset;
    let corner = vec2<i32>(floor(sample_at));
    let blend = fract(sample_at);
    let water_view = (frame.view * vec4(input.position, 1.0)).xyz;
    let view_normal = (frame.view * vec4(input.normal, 0.0)).xyz;
    let depth_limit = min(0.85, 0.18 + 0.10 * thickness + 0.003 * length(bottom));
    var filtered = vec4(0.0);
    var used = 0.0;

    // Filter only samples from the same depth layer. Rejected taps keep their
    // share of the undistorted image, so the silhouette fades instead of jumping.
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let cell = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
        let sample_pixel = corner + cell;
        if any(sample_pixel < vec2(0)) || any(sample_pixel >= size) {
            continue;
        }
        let depth = water_opaque_depth(sample_pixel);
        if depth <= 0.0 {
            continue;
        }
        let position = water_view_position(water_ndc(sample_pixel, size), depth);
        let below = dot(view_normal, water_view - position);
        let behind = water_view.z - position.z;
        let gap = abs(position.z - bottom.z);
        let coverage = smoothstep(-0.08, 0.28, min(below, behind));
        let continuity = 1.0 - smoothstep(0.4 * depth_limit, depth_limit, gap);
        let kernel = select(1.0 - blend, blend, cell == vec2(1));
        let weight = kernel.x * kernel.y * coverage * continuity;
        let path = min(length(position - water_view), WATER_MAX_THICKNESS);
        filtered += vec4(water_opaque_color(sample_pixel), path) * weight;
        used += weight;
    }
    return filtered + original * max(0.0, 1.0 - used);
}

fn mirror_soft_clamp(rgb: vec3<f32>) -> vec3<f32> {
    let safe = max(rgb, vec3(0.0));
    let peak = max(safe.r, max(safe.g, safe.b));
    return safe * (1.0 / (1.0 + 0.22 * peak));
}

fn mirror_terrain_weight(sample_rgb: vec3<f32>, sample_a: f32, clear_atmo: vec3<f32>, vanilla_sky: vec3<f32>) -> f32 {
    let diff_atmo = length(sample_rgb - clear_atmo) / max(length(clear_atmo), 0.08);
    let diff_vanilla = length(sample_rgb - vanilla_sky) / max(length(vanilla_sky), 0.08);
    let sky_diff = min(diff_atmo, diff_vanilla);
    return smoothstep(0.02, 0.95, sample_a) * smoothstep(0.06, 0.18, sky_diff);
}

fn water_plane_reflection(input: MaterialInput, ray: vec3<f32>, surface_distance: f32, lost_variance: f32) -> vec4<f32> {
    if frame.has_reflection == 0u || input.face != 1u || input.normal.y <= 0.90 {
        return vec4(0.0);
    }
    let plane = frame.water_plane - frame.camera_position.y;
    let height_error = abs(plane - input.position.y);
    // Scale plane-height tolerance with distance + wave displacement so distant rivers
    // and displaced vertex waves never pop in/out of Horizon's planar mirror.
    let tol_lo = 0.14 + surface_distance * 0.0025;
    let tol_hi = 0.42 + surface_distance * 0.0060;
    let coverage = (1.0 - smoothstep(tol_lo, tol_hi, height_error))
        * smoothstep(0.90, 0.985, input.normal.y) * smoothstep(-0.18, -0.02, ray.y);
    if coverage <= 0.0 {
        return vec4(0.0);
    }

    // Horizon projects the flipped world about this plane. Anchor the mirror lookup
    // directly on the mathematical water plane so wave displacement never bounces UVs.
    let mirror_position = vec3(input.position.x, plane, input.position.z);
    let direction = ray * vec3(1.0, -1.0, 1.0);
    let probe = mirror_position + direction * max(length(input.position), 1.0);
    let clip = frame.projection * (frame.view * vec4(probe, 1.0));
    var uv = input.screen;
    if clip.w > 0.01 {
        let displaced = 0.5 + clip.xy / clip.w / WATER_UV_TO_NDC;
        let max_offset = mix(0.024, 0.004, smoothstep(14.0, 95.0, surface_distance));
        let offset = water_limit_offset(displaced - input.screen, max_offset);
        uv += offset * water_screen_edge(input.screen, 0.075);
    }

    let lo = vec2(0.002, 0.002);
    let hi = vec2(0.998, 0.998);
    let sky_ray = normalize(vec3(ray.x, max(ray.y, 0.005), ray.z));
    let clear_atmo = atmosphere(sky_ray);
    let vanilla_sky = pow(max(frame.fog_color, vec3(0.0)), vec3(2.2));

    // Unrolled 3/5-tap anisotropic elliptical Cox-Munk filter (zero local array spill in [material]).
    let rough_blur = clamp(sqrt(lost_variance) * 2.2 + smoothstep(16.0, 110.0, surface_distance) * 0.55, 0.0, 1.0);
    let dy = mix(0.0022, 0.0075, rough_blur);
    let dx = dy * 0.38;

    let t0 = water_mirror_sample(clamp(uv, lo, hi));
    let wk0 = mirror_terrain_weight(t0.rgb, t0.a, clear_atmo, vanilla_sky);
    let t1 = water_mirror_sample(clamp(uv + vec2(0.0, -dy), lo, hi));
    let wk1 = mirror_terrain_weight(t1.rgb, t1.a, clear_atmo, vanilla_sky);
    let t2 = water_mirror_sample(clamp(uv + vec2(0.0, dy), lo, hi));
    let wk2 = mirror_terrain_weight(t2.rgb, t2.a, clear_atmo, vanilla_sky);
    var alpha_avg = 0.44 * wk0 + 0.28 * (wk1 + wk2);
    var color_sum = mirror_soft_clamp(t0.rgb) * (0.44 * wk0)
        + mirror_soft_clamp(t1.rgb) * (0.28 * wk1)
        + mirror_soft_clamp(t2.rgb) * (0.28 * wk2);
    var weight_norm = 1.0;
    if rough_blur > 0.30 {
        let t3 = water_mirror_sample(clamp(uv + vec2(-dx, 0.0), lo, hi));
        let wk3 = mirror_terrain_weight(t3.rgb, t3.a, clear_atmo, vanilla_sky);
        let t4 = water_mirror_sample(clamp(uv + vec2(dx, 0.0), lo, hi));
        let wk4 = mirror_terrain_weight(t4.rgb, t4.a, clear_atmo, vanilla_sky);
        alpha_avg += 0.14 * (wk3 + wk4);
        color_sum += mirror_soft_clamp(t3.rgb) * (0.14 * wk3) + mirror_soft_clamp(t4.rgb) * (0.14 * wk4);
        weight_norm = 1.28;
    }
    let norm_alpha = alpha_avg / weight_norm;
    if norm_alpha <= 0.002 {
        return vec4(0.0);
    }
    return vec4(color_sum / max(alpha_avg, 1e-4), coverage * clamp(norm_alpha, 0.0, 1.0));
}

// Depth-validated 2x2 bilinear opaque_color reconstruction at exact sub-pixel hit_uv
// (eliminates nearest-neighbor pixel stair-stepping on disoccluded reflections with zero sky bleed).
fn water_opaque_color_bilinear(uv: vec2<f32>, hit_depth: f32, size: vec2<i32>) -> vec3<f32> {
    let pos_f = uv * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(pos_f));
    let frac = fract(pos_f);
    let inv_hd = 1.0 / max(hit_depth, 1e-5);
    var col_sum = vec3(0.0);
    var w_sum = 0.0;
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let off = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
        let q = clamp(base + off, vec2(0), size - 1);
        let td = water_opaque_depth(q);
        if td > 0.0 {
            let depth_w = 1.0 - smoothstep(0.015, 0.085, abs(td - hit_depth) * inv_hd);
            if depth_w > 0.0 {
                let axis = select(1.0 - frac, frac, off == vec2(1));
                let w = axis.x * axis.y * depth_w;
                col_sum += water_opaque_color(q) * w;
                w_sum += w;
            }
        }
    }
    if w_sum > 0.01 {
        return col_sum / w_sum;
    }
    return water_opaque_color(water_pixel(uv, size));
}

fn water_sample_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = (uv - 0.5) * WATER_UV_TO_NDC;
    let view_pos = water_view_position(ndc, depth);
    return (frame.view_inverse * vec4(view_pos, 1.0)).xyz;
}

// Perspective-Correct Screen-Space DDA + Linear-Z Slab Thickness + Analytic Secant Refinement
// (McGuire & Mara, JCGT 2014) with Seabed-Rejection, Foreground Pass-Through, and Post-Lit Feedback.
fn reflection_from_scene(input: MaterialInput, ray: vec3<f32>, view_ray: vec3<f32>,
    size: vec2<i32>, reach: f32, surface_distance: f32, lost_variance: f32) -> vec4<f32> {
    if surface_distance > 550.0 {
        return vec4(0.0);
    }
    // Smoothly fade grazing back-projected rays that cause stretched-cliff artifacts.
    let back_fade = 1.0 - smoothstep(0.64, 0.94, dot(ray, -view_ray));
    if back_fade <= 0.001 {
        return vec4(0.0);
    }
    let size_f = vec2<f32>(size);
    let world_to_clip = frame.projection * frame.view;
    let origin = input.position + input.normal * clamp(0.055 + surface_distance * 0.0014, 0.055, 0.32);
    let clip0 = world_to_clip * vec4(origin, 1.0);
    if clip0.w <= 0.05 {
        return vec4(0.0);
    }
    var clip1 = world_to_clip * vec4(origin + ray * reach, 1.0);
    // Analytic near-plane clip so camera-facing reflections march cleanly to the screen border.
    if clip1.w < 0.05 {
        let t_near = (clip0.w - 0.05) / max(clip0.w - clip1.w, 1e-5);
        clip1 = mix(clip0, clip1, clamp(t_near, 0.0, 1.0));
    }
    let ndc0 = clip0.xyz / clip0.w;
    let ndc1 = clip1.xyz / clip1.w;
    let p0 = vec3(0.5 + ndc0.xy / WATER_UV_TO_NDC, ndc0.z);
    let p1 = vec3(0.5 + ndc1.xy / WATER_UV_TO_NDC, ndc1.z);
    let dp = p1 - p0;
    let dp_len = length(dp);
    if dp_len < 1e-5 {
        return vec4(0.0);
    }
    let dir_s = dp / dp_len;

    // Analytic frustum box clip to [0, 1] x [0, 1] x [1e-5, 0.99999].
    let inv_d = 1.0 / max(abs(dir_s), vec3(1e-6));
    let bound = select(vec3(0.0, 0.0, 1e-5), vec3(1.0, 1.0, 0.99999), dir_s >= vec3(0.0));
    let t_box = abs(bound - p0) * inv_d;
    let s_max = min(dp_len, min(t_box.x, min(t_box.y, t_box.z)));
    if s_max <= 1e-4 {
        return vec4(0.0);
    }

    let px_per_s = length(dir_s.xy * size_f);
    let start_s = select(0.65 / max(px_per_s, 1.0), s_max * 0.008, px_per_s < 1.0);
    if start_s >= s_max {
        return vec4(0.0);
    }

    // Static spatial IGN dither applied smoothly to the S-curve sample phase so intervals tile
    // [start_s, s_max] with ZERO untested gaps (no checkerboard stipple!).
    let ign = fract(52.9829189 * fract(dot(floor(input.screen * size_f), vec2(0.06711056, 0.00583715))));
    // 3 tight unskipped near-contact prelude steps (0.6..5.0 px) catch shoreline banks, sugarcane,
    // and flowers right at the waterline, followed by a Perspective-Balanced Hermite S-Curve
    // f(u) = 0.22*u + 0.78*u^2*(3-2*u): dense at u~0 (shoreline) AND dense at u~1 (where distant
    // 80..550m mountains compress into the last 8% of screen space due to 1/z perspective!).
    let far_band = surface_distance > 160.0;
    let main_steps = select(22u, 16u, far_band);
    let total_steps = main_steps + 3u;
    let inv_main = 1.0 / f32(main_steps);
    let near_span = min(s_max - start_s, select(5.0 / max(px_per_s, 1.0), (s_max - start_s) * 0.06, px_per_s < 1.0));
    let main_start = start_s + near_span;
    let main_span = max(s_max - main_start, 0.0);
    var s_prev = start_s;
    var p_prev = p0 + dir_s * s_prev;
    var prev_behind = false;
    var prev_dz = -1.0;

    const MAX_SSR_STEPS: u32 = 25u;
    for (var step = 0u; step < MAX_SSR_STEPS; step += 1u) {
        if step >= total_steps || s_prev >= s_max {
            break;
        }
        var s_curr = s_max;
        if step < 3u {
            let near_u = select(select(0.20, 0.52, step == 1u), 1.0, step == 2u);
            s_curr = min(s_max, start_s + near_span * near_u);
        } else {
            let m_idx = step - 3u;
            // Jitter phase slightly while guaranteeing the final step lands cleanly on u = 1.0.
            let u = select(clamp((f32(m_idx) + 0.35 + 0.55 * ign) * inv_main, 0.0, 1.0), 1.0, m_idx + 1u == main_steps);
            let s_curve = 0.22 * u + 0.78 * u * u * (3.0 - 2.0 * u);
            s_curr = min(s_max, main_start + main_span * s_curve);
            if s_curr <= s_prev {
                continue;
            }
        }
        let p_curr = p0 + dir_s * s_curr;
        if any(p_curr.xy <= vec2(0.0)) || any(p_curr.xy >= vec2(1.0)) || p_curr.z <= 1e-5 || p_curr.z >= 1.0 {
            break;
        }
        let pixel = water_pixel(p_curr.xy, size);
        let solid = water_opaque_depth(pixel);
        var behind = solid > 0.0 && solid > p_curr.z;
        // CRITICAL: Ignore submerged lakebed pixels (on the wrong side of the water plane) so
        // grazing rays skimming over shallow water NEVER poison prev_behind or hijack bisection!
        if behind {
            let cand_pos = water_sample_world_pos(p_curr.xy, solid);
            if dot(cand_pos - input.position, input.normal) <= -0.22 {
                behind = false;
            }
        }
        if behind {
            let surf_z = linear_z(solid);
            let ray_z = linear_z(p_curr.z);
            let dz = ray_z - surf_z;
            let step_dz = abs(ray_z - linear_z(p_prev.z));
            let coarse_tol = max(0.85 + 0.08 * surf_z + 1.35 * step_dz, 2.5);
            // Refine FIRST on any front-to-back crossing (!prev_behind) or plausible depth entry
            // so distant mountains with large perspective step_dz never get dropped before bisection!
            if !prev_behind || dz < coarse_tol {
                var lo_s = s_prev;
                var hi_s = s_curr;
                var hit_uv = p_curr.xy;
                var hit_depth = solid;
                var sec_t = 0.5;
                if !prev_behind && prev_dz < 0.0 {
                    sec_t = clamp(-prev_dz / max(dz - prev_dz, 1e-4), 0.08, 0.92);
                }
                let min_valid_z = surf_z * 0.65;
                for (var refine = 0u; refine < 4u; refine += 1u) {
                    let mid_s = select(0.5 * (lo_s + hi_s), mix(lo_s, hi_s, sec_t), refine == 0u);
                    let mid_p = p0 + dir_s * mid_s;
                    let cell = water_pixel(mid_p.xy, size);
                    let depth = water_opaque_depth(cell);
                    var mid_valid = depth > 0.0 && depth > mid_p.z;
                    if mid_valid {
                        // Exclude submerged seabed and closer foreground islands from pulling
                        // bisection backward off the real distant shoreline/forest/mountain!
                        let mid_pos = water_sample_world_pos(mid_p.xy, depth);
                        if dot(mid_pos - input.position, input.normal) <= -0.22
                            || (prev_behind && linear_z(depth) < min_valid_z) {
                            mid_valid = false;
                        }
                    }
                    if mid_valid {
                        hi_s = mid_s;
                        hit_uv = mid_p.xy;
                        hit_depth = depth;
                    } else {
                        lo_s = mid_s;
                    }
                }

                let sample_position = water_sample_world_pos(hit_uv, hit_depth);
                let hit_dist = length(sample_position - origin);
                let side = dot(sample_position - input.position, input.normal);
                let ref_surf_z = linear_z(hit_depth);
                let ref_ray_z = linear_z((p0 + dir_s * hi_s).z);
                let ref_lo_z = linear_z((p0 + dir_s * lo_s).z);
                let final_dz = abs(ref_ray_z - ref_surf_z);
                let final_tol = clamp(0.85 + 0.095 * ref_surf_z + 1.50 * abs(ref_ray_z - ref_lo_z), 0.85, 36.0);
                if hit_dist > 0.04 && side > -0.22 && final_dz < final_tol {
                    let edge_w = smoothstep(0.002, 0.014, min(hit_uv.x, 1.0 - hit_uv.x))
                        * smoothstep(0.002, 0.026, hit_uv.y)
                        * smoothstep(0.002, 0.014, 1.0 - hit_uv.y);
                    let slab_w = 1.0 - smoothstep(0.80 * final_tol, final_tol, final_dz);
                    let confidence = edge_w * slab_w * smoothstep(-0.22, -0.02, side) * back_fade;

                    // Sub-pixel depth-validated bilinear opaque reconstruction + contact-hardening
                    // Cox-Munk anisotropic vertical stretch (sharp shoreline contact, silky far waves).
                    var filtered = water_opaque_color_bilinear(hit_uv, hit_depth, size);
                    if hit_dist > 1.2 {
                        let chop = wave_strength * (0.06 + 0.14 * weather_wind() + 0.16 * frame.rain);
                        let aniso_w = smoothstep(1.2, 24.0, hit_dist)
                            * clamp(0.24 + 2.2 * sqrt(max(lost_variance, 0.0)) + chop, 0.0, 1.0);
                        if aniso_w > 0.08 {
                            let inv_hd = 1.0 / max(hit_depth, 1e-5);
                            let hit_px = water_pixel(hit_uv, size);
                            let stride = select(1, 2, aniso_w > 0.62 && hit_dist > 14.0);
                            let w1 = 0.45 * aniso_w;
                            let p_up = clamp(hit_px + vec2(0, -stride), vec2(0), size - 1);
                            let p_dn = clamp(hit_px + vec2(0, stride), vec2(0), size - 1);
                            let w_up = w1 * (1.0 - smoothstep(0.02, 0.10, abs(water_opaque_depth(p_up) - hit_depth) * inv_hd));
                            let w_dn = w1 * (1.0 - smoothstep(0.02, 0.10, abs(water_opaque_depth(p_dn) - hit_depth) * inv_hd));
                            filtered = (filtered + water_opaque_color(p_up) * w_up + water_opaque_color(p_dn) * w_dn)
                                / (1.0 + w_up + w_dn);
                        }
                    }

                    // Full-range post-lit radiance lookup from taa_history_previous (inherits GTAO,
                    // SSILVB GI, cached distant mountain shadows, and clouds across all distances!).
                    let hist = reflected_history_ex(sample_position, filtered, 0.0);
                    let color = hist.rgb;
                    var aerial: vec3<f32>;
                    if frame.eye_in == 1u {
                        // Underwater TIR reflection: attenuate reflected seabed/coral by water extinction.
                        let uw_trans = exp(-vec3(0.24, 0.10, 0.052) * min(hit_dist, 42.0));
                        aerial = color * uw_trans;
                    } else {
                        // Avoid double-fogging distant reflections whose camera-to-hit aerial haze is
                        // already baked into taa_history_previous.
                        let aerial_dist = mix(hit_dist, max(hit_dist - length(sample_position), 0.0), hist.a);
                        aerial = reflected_aerial_color(color, ray, aerial_dist, input.light.y);
                    }
                    // Soft firefly knee suppresses single-pixel grazing HDR spikes before Fresnel blending.
                    let peak = max(aerial.r, max(aerial.g, aerial.b));
                    let stable = aerial * (1.0 / (1.0 + 0.14 * max(peak - 1.2, 0.0)));
                    return vec4(stable, confidence);
                }
            }
            prev_dz = dz;
        } else {
            prev_dz = select(-1.0, linear_z(p_curr.z) - linear_z(solid), solid > 0.0 && solid <= p_curr.z);
        }
        prev_behind = behind;
        s_prev = s_curr;
        p_prev = p_curr;
    }
    return vec4(0.0);
}

// Subtle hardware-bilinear Decima heightfield silhouette occlusion strictly for distant
// off-screen mountain ridges (>64m, low elevation) — prevents bright procedural terrain
// blobs or 2m terrace banding when pitching down over lakes.
fn water_heightfield_reflection(origin: vec3<f32>, ray: vec3<f32>, start_dist: f32, sky_access: f32) -> vec4<f32> {
    if ray.y < -0.02 || ray.y > 0.26 {
        return vec4(0.0);
    }
    let anchor = hf_anchor(frame.camera_position.xz);
    let world_origin = frame.camera_position + origin;
    let max_d = min(420.0, max(start_dist + 96.0, (250.0 - world_origin.y) / max(ray.y, 0.05)));
    let span = max(max_d - start_dist, 1.0);
    const STEPS: u32 = 8u;
    let uv_y_scale = HF_SIZE / WORLD_VOL_HEIGHT;
    for (var i = 0u; i < STEPS; i += 1u) {
        let t = (f32(i) + 0.5) / f32(STEPS);
        let d = start_dist + span * (0.25 * t + 0.75 * t * t);
        let p_w = world_origin + ray * d;
        let uv = hf_world_to_uv(p_w.xz, anchor);
        if any(uv <= vec2(0.01)) || any(uv >= vec2(0.99)) {
            break;
        }
        let hf_uv = vec2(uv.x, uv.y * uv_y_scale);
        let hf = textureSampleLevel(world_volumes_previous, cloud_noise_atlas_sampler, hf_uv, 0.0);
        if hf.g > 0.45 && hf.r > p_w.y + 3.0 {
            let snow_w = smoothstep(118.0, 144.0, hf.r);
            let mtn_albedo = mix(vec3(0.036, 0.052, 0.034), vec3(0.26, 0.29, 0.33), snow_w);
            let sun_term = direct_atmosphere_light() * (max(frame.light_direction.y, 0.0) * 0.18);
            let sky_term = sky_ambient_irradiance() * 0.52;
            let lit = (mtn_albedo / PI) * (sun_term + sky_term);
            let fogged = reflected_aerial_color(lit, ray, d * 0.85, sky_access);
            let dist_in = smoothstep(64.0, 132.0, d);
            let crest_soft = smoothstep(3.0, 14.0, hf.r - p_w.y);
            let elev_out = 1.0 - smoothstep(0.16, 0.26, ray.y);
            let conf = smoothstep(0.45, 0.80, hf.g) * dist_in * crest_soft * elev_out * (1.0 - smoothstep(340.0, 420.0, d));
            return vec4(fogged, conf * 0.42);
        }
    }
    return vec4(0.0);
}

fn caustic_ray_offset(depth: f32, inv_ior: f32) -> vec2<f32> {
    let ray = refract(-frame.light_direction, vec3(0.0, 1.0, 0.0), inv_ior);
    return ray.xz * (depth / max(-ray.y, 0.22));
}

// Single-pass sub-pixel Lagrangian wave-folding caustic kernel with true directional
// Snell's-law RGB Cauchy chromatic dispersion via angle-addition (0 per-channel trig).
fn caustic_web_rgb(coord: vec2<f32>, disp_r: vec2<f32>, disp_b: vec2<f32>, t: f32, depth_sharp: f32) -> vec3<f32> {
    let rot1 = mat2x2<f32>(vec2(0.9563, 0.2924), vec2(-0.2924, 0.9563));
    let p1 = fract((rot1 * coord) * 0.145) * TAU;
    let dp_r = (rot1 * disp_r) * (0.145 * TAU);
    let dp_b = (rot1 * disp_b) * (0.145 * TAU);
    let cr = cos(dp_r);
    let sr = sin(dp_r);
    let cb = cos(dp_b);
    let sb = sin(dp_b);
    var i1 = p1;
    var sum_r = 1.0;
    var sum_g = 1.0;
    var sum_b = 1.0;
    for (var n = 0u; n < 3u; n += 1u) {
        let tn = t * (1.0 - 2.9 / f32(n + 1u));
        i1 = p1 + vec2(cos(tn - i1.x) + sin(tn + i1.y), sin(tn - i1.y) + cos(tn + i1.x));
        let ag = i1.x + tn;
        let bg = i1.y + tn;
        let sxg = sin(ag);
        let cxg = cos(ag);
        let cyg = cos(bg);
        let syg = sin(bg);
        sum_g += abs(sxg * cyg) * (0.8474576 * inverseSqrt(sxg * sxg + cyg * cyg + 1e-5));
        let sxr = sxg * cr.x + cxg * sr.x;
        let cyr = cyg * cr.y - syg * sr.y;
        sum_r += abs(sxr * cyr) * (0.8474576 * inverseSqrt(sxr * sxr + cyr * cyr + 1e-5));
        let sxb = sxg * cb.x + cxg * sb.x;
        let cyb = cyg * cb.y - syg * sb.y;
        sum_b += abs(sxb * cyb) * (0.8474576 * inverseSqrt(sxb * sxb + cyb * cyb + 1e-5));
    }
    let u = vec3(sum_r, sum_g, sum_b) * 0.31;
    let c1 = clamp(vec3(1.15) - u * sqrt(u), vec3(0.0), vec3(1.0));
    let c1_2 = c1 * c1;
    let c1_3 = c1_2 * c1;
    let web1 = mix(c1_3, c1_3 * c1_3, depth_sharp);

    // Non-axis-aligned secondary capillary shimmer (continuous cosine interference).
    let rot2 = mat2x2<f32>(vec2(0.4540, -0.8910), vec2(0.8910, 0.4540));
    let p2 = (rot2 * coord) * 1.66 + vec2(t * 1.15, -t * 0.88);
    let c2 = 0.5 + 0.5 * (cos(p2.x + 0.65 * sin(p2.y - t)) * cos(p2.y + 0.65 * cos(p2.x + t)));
    let c2_2 = c2 * c2;
    let web2 = c2_2 * c2_2;

    return web1 * 0.78 + vec3(web2 * 0.24);
}

// Combined live FFT surface slope (Cascade 1 + Cascade 2) for exact optical caustic focusing.
fn caustic_fft_slope(p: vec2<f32>) -> vec2<f32> {
    let s1 = water_fft_tile(p + vec2(3.7, -2.3), 128, 6.8).zw;
    let s2 = water_fft_tile(p + vec2(-5.9, 6.4), 256, 2.1).zw;
    return s1 * 0.90 + s2 * 1.05;
}

// Exact 2x2 optical ray-bundle Jacobian determinant I(x, d) = 1 / sqrt(det(I + d*beta*H)^2 + soft^2)
// with physical paraxial Snell factor beta = (1 - 1/1.333) = 0.25 and solar 0.53-deg disc blur.
fn caustic_fft_jacobian(p: vec2<f32>, depth: f32) -> f32 {
    let eps = 0.08;
    let inv_eps = 1.0 / eps;
    let s0 = caustic_fft_slope(p);
    let sx = caustic_fft_slope(p + vec2(eps, 0.0));
    let sz = caustic_fft_slope(p + vec2(0.0, eps));

    let hxx = (sx.x - s0.x) * inv_eps;
    let hxz = (sz.x - s0.x) * inv_eps;
    let hzx = (sx.y - s0.y) * inv_eps;
    let hzz = (sz.y - s0.y) * inv_eps;

    let scale = min(depth, 5.0) * 0.25;
    let j00 = 1.0 + scale * hxx;
    let j01 = scale * hxz;
    let j10 = scale * hzx;
    let j11 = 1.0 + scale * hzz;
    let det = j00 * j11 - j01 * j10;

    let soft = 0.22 + 0.050 * depth;
    return 1.0 / sqrt(det * det + soft * soft);
}

// Physically coupled FFT ray-bundle Jacobian water caustics with Snell's-law RGB Cauchy
// chromatic dispersion (Pope & Fry IORs 1.320 / 1.334 / 1.352) and energy-conserving balance.
fn caustic_pattern(position: vec3<f32>, depth: f32) -> vec3<f32> {
    let contrast = wave_strength * smoothstep(0.04, 0.28, depth)
        * (1.0 - smoothstep(8.0, 13.0, depth)) * (1.0 - smoothstep(22.0, 52.0, length(position)));
    if contrast <= 0.0 {
        return vec3(0.0);
    }
    let world = frame.camera_position + position;
    let disp_depth = min(depth, 4.0);
    let base_g = world.xz + caustic_ray_offset(depth, 1.0 / 1.334);
    let disp_r = (caustic_ray_offset(disp_depth, 1.0 / 1.320) - caustic_ray_offset(disp_depth, 1.0 / 1.334)) * 1.35;
    let disp_b = (caustic_ray_offset(disp_depth, 1.0 / 1.352) - caustic_ray_offset(disp_depth, 1.0 / 1.334)) * 1.35;

    let ir = caustic_fft_jacobian(base_g + disp_r, depth);
    let ig = caustic_fft_jacobian(base_g, depth);
    let ib = caustic_fft_jacobian(base_g + disp_b, depth);

    let gain = clamp(vec3(ir, ig, ib) - vec3(1.0), vec3(-0.35), vec3(1.65));
    let atten = min(1.15 * contrast, 1.10) * exp(-0.11 * depth) * (1.0 - 0.75 * frame.rain);
    return gain * atten;
}

// Compact sun + moon disc glint for water reflections & Snell's window so [material]
// does not need to compile 200 lines of celestial.wgsl (stars, galaxy_atlas, aurora, end_sky).
fn water_celestial_glint(ray: vec3<f32>) -> vec3<f32> {
    var out = vec3(0.0);
    let sun_cos = dot(ray, frame.sun_direction);
    if sun_cos >= 0.99973 {
        let radial = clamp((1.0 - sun_cos) * (1.0 / 0.00024), 0.0, 1.0);
        let edge = smoothstep(0.99973, 0.99980, sun_cos);
        let limb = pow(vec3(max(0.015, 1.0 - radial)), vec3(0.22, 0.26, 0.31));
        out += solar_atmosphere_light() * limb * (edge * 11.0 * (1.0 - frame.rain));
    }
    let moon_cos = dot(ray, frame.moon_direction);
    if moon_cos >= 0.99969 && ray.y >= 0.0 {
        let edge = smoothstep(0.99969, 0.99974, moon_cos) * (1.0 - frame.rain);
        let air_mass = 1.0 / (0.055 + max(0.0, ray.y));
        let trans = exp(-vec3(0.045, 0.09, 0.19) * air_mass);
        out += vec3(0.63, 0.73, 0.92) * trans * (0.02 + 1.15 * lunar_brightness()) * edge;
    }
    return out;
}

// Scoped above-water reflection resolve: keeps live register ranges separate from
// underwater Snell's window and refraction math so opaque terrain keeps higher occupancy.
fn water_surface_reflection(input: MaterialInput, reflected_ray: vec3<f32>, view_ray: vec3<f32>,
    size: vec2<i32>, surface_distance: f32, lost_variance: f32, sky_access: f32, fresnel: f32,
    scatter: vec3<f32>) -> vec3<f32> {
    // Grazing wave-trough handling: when a wave tilts reflected_ray below the geometric water
    // plane, steer the SSR trace ray gently toward the flat geometric reflection so it hits the
    // actual hillside instead of skimming horizontally into milky horizon sky. Meanwhile keep
    // physical wave self-occlusion in sky_horiz_fade using the un-clamped reflected_ray.y.
    let under = dot(reflected_ray, input.normal);
    let flat_refl = reflect(view_ray, input.normal);
    let trace_ray = select(reflected_ray, normalize(mix(reflected_ray - input.normal * under, flat_refl, 0.55)), under < 0.0);
    let sky_ray = normalize(vec3(trace_ray.x, max(trace_ray.y, 0.032), trace_ray.z));
    var sky = sample_environment(sky_ray);
    let sky_sigma = sqrt(max(lost_variance, 0.0) + 0.00015 + 0.0018 * frame.rain);
    if sky_sigma > 0.010 {
        let axis = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), sky_ray.y > 0.98);
        let spread = normalize(cross(axis, sky_ray)) * (2.0 * sky_sigma);
        let s_pos = normalize(sky_ray + spread);
        let s_neg = normalize(sky_ray - spread);
        sky = 0.5 * sky + 0.25 * (sample_environment(normalize(vec3(s_pos.x, max(s_pos.y, 0.032), s_pos.z)))
            + sample_environment(normalize(vec3(s_neg.x, max(s_neg.y, 0.032), s_neg.z))));
    }
    let sky_open = smoothstep(0.10, 0.92, input.light.y);
    let openness = sky_open * sky_open * mix(0.45, 1.0, input.ao);
    let celestial_damp = 1.0 - clamp(sqrt(lost_variance) * 3.5, 0.0, 0.85);
    let sky_horiz_fade = smoothstep(-0.14, 0.05, reflected_ray.y);
    let sky_refl = (sky.rgb + sky.a * water_celestial_glint(sky_ray) * celestial_damp) * openness;
    var reflection_color = mix(scatter, sky_refl, sky_horiz_fade);
    if native_water_mirror {
        let mirror = water_plane_reflection(input, trace_ray, surface_distance, lost_variance);
        let mirror_alpha = mirror.a * sky_access;
        let sky_mood = clamp(dot(direct_atmosphere_light() + ambient_atmosphere_light(), frame.luminance), 0.06, 1.6);
        let mirror_grade = mix(vec3(0.26, 0.32, 0.42), vec3(0.72, 0.71, 0.70), smoothstep(0.08, 0.90, sky_mood));
        reflection_color = mix(reflection_color, mirror.rgb * mirror_grade, mirror_alpha);
        let fb_mask = 1.0 - smoothstep(0.15, 0.65, mirror_alpha);
        if fb_mask > 0.01 && trace_ray.y < 0.38 {
            let fallback = reflection_from_scene(input, trace_ray, view_ray, size, 550.0, surface_distance, lost_variance);
            reflection_color = mix(reflection_color, fallback.rgb, fallback.a * fb_mask);
        }
    } else {
        var hit_alpha = 0.0;
        if fresnel > 0.025 {
            let scene_hit = reflection_from_scene(input, trace_ray, view_ray, size, 550.0, surface_distance, lost_variance);
            hit_alpha = scene_hit.a;
            reflection_color = mix(reflection_color, scene_hit.rgb, hit_alpha);
        }
        if hit_alpha < 0.25 && fresnel > 0.03 && trace_ray.y < 0.26 {
            let miss_w = 1.0 - hit_alpha;
            let hf_hit = water_heightfield_reflection(input.position + input.normal * 0.08, trace_ray, 64.0, sky_access);
            if hf_hit.a > 0.01 {
                reflection_color = mix(reflection_color, hf_hit.rgb, hf_hit.a * miss_w);
            }
        }
    }
    return reflection_color;
}

// Roughness-aware grazing Fresnel combining Bruneton (EGSR 2010) with Lagarde F90 dampening
// so rough far-field ocean stays richly colored instead of washing out to flat white at grazing angles.
fn water_rough_fresnel(incidence: f32, sigma: f32, exact_fresnel: f32) -> f32 {
    if sigma <= 0.001 {
        return exact_fresnel;
    }
    let mu = clamp(incidence, 0.0, 1.0);
    let s = min(sigma, 0.55);
    let s_pow = s * sqrt(s);
    let om = max(1.0 - mu, 0.0001);
    let rough_f = 0.02037 + 0.97963 * pow(om, 5.0 * exp(-2.69 * s)) / (1.0 + 22.7 * s_pow);
    let om2 = om * om;
    let f90 = max(1.0 - 0.7 * sqrt(s), 0.02037);
    let lagarde_f = 0.02037 + (f90 - 0.02037) * (om2 * om2 * om);
    let w = smoothstep(0.001, 0.04, s);
    return clamp(mix(exact_fresnel, max(min(rough_f, lagarde_f), 0.02037), w), 0.02, 0.98);
}

fn water_hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3(p.x, p.y, p.x) * 0.1031);
    p3 += vec3(dot(p3, p3.yzx + vec3(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

// Poisson count with mean lam from one uniform u in (0, 1): inverse CDF with logistic tail for lam > 6.
fn water_poisson(lam: f32, u: f32) -> f32 {
    if lam > 6.0 {
        return max(0.0, lam + sqrt(lam) * log(u / (1.0 - u)) / 1.702);
    }
    var p = exp(-lam);
    var cdf = p;
    var n = 0.0;
    for (var k = 0; k < 12; k += 1) {
        if u <= cdf {
            break;
        }
        n += 1.0;
        p *= lam / n;
        cdf += p;
    }
    return n;
}

// Anisotropic LEADR / Cox-Munk dual-lobe GGX sun/moon glitter column + energy-conserving
// Poisson-facet micro-glints (mean = 1.0, gated strictly inside the sun specular path).
fn water_compute_glint(normal: vec3<f32>, view_ray: vec3<f32>, sunlight: vec3<f32>,
    surface_distance: f32, lost_var_uv: vec2<f32>, optical_fresnel: f32, lit_water: f32,
    wave_dir: vec2<f32>, world_xz: vec2<f32>, footprint: f32, vertical_depth: f32) -> vec3<f32> {
    if lit_water <= 0.0 {
        return vec3(0.0);
    }
    let half_vector = normalize(frame.light_direction - view_ray + vec3(0.0, 0.00001, 0.0));
    let normal_half = clamp(dot(normal, half_vector), 0.0, 1.0);
    let normal_light = clamp(dot(normal, frame.light_direction), 0.0, 1.0);

    let ref_dir = select(vec3(0.0, 1.0, 0.0), vec3(wave_dir.x, 0.0, wave_dir.y), abs(normal.y) > 0.35);
    let t_raw = ref_dir - normal * dot(ref_dir, normal);
    let t_len2 = dot(t_raw, t_raw);
    let tangent_u = select(vec3(1.0, 0.0, 0.0), t_raw * inverseSqrt(t_len2), t_len2 > 1e-5);
    let tangent_v = cross(normal, tangent_u);
    let h_t = dot(half_vector, tangent_u);
    let h_b = dot(half_vector, tangent_v);
    let h_t2 = h_t * h_t;
    let h_b2 = h_b * h_b;
    let h_n2 = normal_half * normal_half;

    let core_w = 0.013 + 0.022 * frame.rain;
    let broad_w = 0.052 + 0.048 * frame.rain;
    let dist_rough = 0.00025 * smoothstep(24.0, 105.0, surface_distance);
    let a2_core_u = core_w * core_w + lost_var_uv.x * 1.25 + dist_rough;
    let a2_core_v = core_w * core_w + lost_var_uv.y * 0.85 + dist_rough;
    let a2_broad_u = broad_w * broad_w + lost_var_uv.x * 1.45 + dist_rough;
    let a2_broad_v = broad_w * broad_w + lost_var_uv.y * 0.95 + dist_rough;

    let denom_core = h_t2 / a2_core_u + h_b2 / a2_core_v + h_n2;
    let denom_broad = h_t2 / a2_broad_u + h_b2 / a2_broad_v + h_n2;
    let norm_core = sqrt(a2_core_u * a2_core_v);
    let norm_broad = sqrt(a2_broad_u * a2_broad_v);
    let dist_core = 1.0 / max(PI * norm_core * denom_core * denom_core, 0.00004);
    let dist_broad = 1.0 / max(PI * norm_broad * denom_broad * denom_broad, 0.0001);

    var raw_spec = 0.024 * dist_core + 0.0055 * dist_broad;
    // Energy-conserving Poisson-facet glints: gated on sun-path pixels so ~95% of ocean skips it.
    let glint_fade = smoothstep(4.0, 26.0, surface_distance)
        * smoothstep(0.05, 0.30, vertical_depth)
        * (1.0 - smoothstep(140.0, 260.0, surface_distance))
        * (1.0 - 0.85 * frame.rain);
    if glint_fade > 0.01 && raw_spec > 0.018 {
        let lf = log2(max(footprint, 0.015)) + 0.85;
        let l0 = floor(lf);
        let lf_frac = lf - l0;
        let voh = max(dot(-view_ray, half_vector), 0.05);
        let per = 18000.0 * min(dist_broad, 40.0) * normal_half * 6.8e-5 / (4.0 * voh);
        let p_drift = world_xz - wave_dir * (0.24 * frame.time);
        var m = 0.0;
        for (var j = 0; j < 2; j += 1) {
            let l = l0 + f32(j);
            let sz = exp2(l);
            let cell = floor(p_drift / sz);
            let lam = per * sz * sz;
            let tt = frame.time * 2.6 + water_hash12(cell + vec2(l * 17.17)) * 64.0;
            let it = floor(tt);
            let u0 = clamp(water_hash12(cell * 1.31 + vec2(it * 3.7)), 1e-4, 0.9999);
            let u1 = clamp(water_hash12(cell * 1.31 + vec2((it + 1.0) * 3.7)), 1e-4, 0.9999);
            let n0 = water_poisson(lam, u0);
            let n1 = water_poisson(lam, u1);
            let w_j = select(lf_frac, 1.0 - lf_frac, j == 0);
            let tf = tt - it;
            let t_smooth = tf * tf * (3.0 - 2.0 * tf);
            m += w_j * min(mix(n0, n1, t_smooth) / max(lam, 1e-4), 18.0);
        }
        raw_spec *= mix(1.0, m, glint_fade * 0.72);
    }

    let glint_fresnel = mix(0.22, 1.0, optical_fresnel);
    let spec = raw_spec / (1.0 + 0.14 * raw_spec);
    return sunlight * (spec * normal_light * lit_water * glint_fresnel);
}

fn water_underwater_resolve(input: MaterialInput, normal: vec3<f32>, view_ray: vec3<f32>,
    reflected_ray: vec3<f32>, size: vec2<i32>, surface_distance: f32, lost_variance: f32,
    sky_access: f32, fresnel: f32, incidence: f32, background_depth: f32,
    behind: vec3<f32>, scatter: vec3<f32>, transmission: vec3<f32>,
    ambient: vec3<f32>, sunlight: vec3<f32>) -> vec3<f32> {
    var reflection_color = scatter;
    if water_reflections && input.normal.y < -0.65 {
        let deep_base = scatter * mix(0.65, 1.15, clamp(sky_access, 0.0, 1.0));
        reflection_color = deep_base;
        if fresnel > 0.06 {
            let tir_hit = reflection_from_scene(input, reflected_ray, view_ray, size, 42.0, surface_distance, lost_variance);
            reflection_color = mix(deep_base, tir_hit.rgb + deep_base * 0.25, tir_hit.a * 0.92);
        }
    }
    var window_color = behind;
    if input.normal.y < -0.65 {
        let openness = smoothstep(0.0, 0.70, input.light.y);
        if snells_window && fresnel < 0.995 {
            if background_depth <= 0.0 {
                let air_g = refract(view_ray, normal, WATER_IOR);
                if dot(air_g, air_g) > 0.5 {
                    let sky_ray_g = normalize(vec3(air_g.x, max(air_g.y, 0.015), air_g.z));
                    let env_g = sample_environment(sky_ray_g);
                    let cel_g = env_g.a * water_celestial_glint(sky_ray_g) * 0.85;
                    var lensed = (env_g.rgb + cel_g) * openness;
                    let rim_band = smoothstep(0.56, 0.67, incidence) * (1.0 - smoothstep(0.71, 0.84, incidence));
                    if rim_band > 0.02 {
                        let air_r = refract(view_ray, normal, 1.328);
                        let air_b = refract(view_ray, normal, 1.341);
                        let r_ch = select(lensed.r,
                            sample_environment(normalize(vec3(air_r.x, max(air_r.y, 0.015), air_r.z))).r * openness,
                            dot(air_r, air_r) > 0.5);
                        let b_ch = select(lensed.b,
                            sample_environment(normalize(vec3(air_b.x, max(air_b.y, 0.015), air_b.z))).b * openness,
                            dot(air_b, air_b) > 0.5);
                        lensed = mix(lensed, vec3(r_ch, lensed.g, b_ch), rim_band * 0.70);
                    }
                    window_color = lensed;
                }
            }
            let rim_sparkle = smoothstep(0.62, 0.68, incidence) * (1.0 - smoothstep(0.68, 0.78, incidence));
            let sun_rim = pow(max(dot(view_ray, frame.light_direction), 0.0), 4.0);
            window_color += sunlight * (vec3(0.42, 0.68, 0.85) * rim_sparkle * (0.08 + 0.35 * sun_rim) * openness);
        } else if !snells_window {
            let slope_tilt = normal - input.normal;
            if background_depth <= 0.0 {
                let rippled_ray = normalize(view_ray + slope_tilt * 0.75);
                let sky_ray = normalize(vec3(rippled_ray.x, max(rippled_ray.y, 0.015), rippled_ray.z));
                let env = sample_environment(sky_ray);
                let cel = env.a * water_celestial_glint(sky_ray) * 0.85;
                window_color = (env.rgb + cel) * openness;
            }
            let ripple_shimmer = clamp(length(slope_tilt) * 3.8, 0.0, 1.0);
            let sun_align = 0.25 + 0.75 * pow(max(dot(view_ray, frame.light_direction), 0.0), 3.0);
            window_color += (ambient * 0.22 + sunlight * (0.28 * sun_align))
                * vec3(0.48, 0.78, 0.92) * (0.08 + 0.38 * ripple_shimmer) * openness;
        }
    }
    var color: vec3<f32>;
    if snells_window && input.normal.y < -0.65 && incidence > 0.58 && incidence < 0.76 {
        let fr_r = water_fresnel(incidence, 1.328);
        let fr_b = water_fresnel(incidence, 1.341);
        color = mix(window_color, reflection_color, vec3(fr_r, fresnel, fr_b));
    } else {
        let eff_fresnel = select(fresnel,
            max(fresnel, mix(0.16, 0.58, pow(1.0 - incidence, 2.2))),
            !snells_window && input.normal.y < -0.65);
        color = mix(window_color, reflection_color, eff_fresnel);
    }
    if !use_underwater_fog() {
        color = color * transmission + scatter * (1.0 - transmission);
    }
    return color;
}

struct WaterJerlov {
    extinction: vec3<f32>,
    scatter_albedo: vec3<f32>,
    ms_albedo: vec3<f32>,
    cdom: f32,
}

// Unified Jerlov Oceanic I..III -> Coastal 1C..7C above-water optics + Monzon et al. (EG 2024)
// analytical multi-scattering RTE diffuse volume return.
fn water_jerlov_optics(biome_tint: vec3<f32>) -> WaterJerlov {
    var turbidity = 0.22;
    var cdom = 0.14;
    if biome_water_tint {
        let tint_sum = max(biome_tint.r + biome_tint.g + biome_tint.b, 0.02);
        let g_norm = biome_tint.g / tint_sum;
        let b_norm = biome_tint.b / tint_sum;
        let swamp_cue = smoothstep(0.0, 0.24, g_norm - b_norm * 0.82)
            * smoothstep(0.25, 0.85, frame.downfall + 0.25);
        let warm_cue = smoothstep(0.45, 0.90, frame.temperature)
            * smoothstep(0.26, 0.46, g_norm) * (1.0 - swamp_cue);
        let cold_cue = 1.0 - smoothstep(0.05, 0.45, frame.temperature);
        turbidity = clamp(0.24 - 0.13 * warm_cue + 0.08 * cold_cue + 0.46 * swamp_cue, 0.06, 0.88);
        cdom = clamp(0.14 - 0.08 * warm_cue + 0.06 * cold_cue + 0.64 * swamp_cue, 0.02, 0.92);
    }
    let jerlov_a = vec3(
        0.24 + 0.10 * turbidity + 0.08 * cdom,
        0.085 + 0.055 * turbidity + 0.095 * cdom,
        0.042 + 0.040 * turbidity + 0.240 * cdom,
    );
    let jerlov_b = (0.016 + 0.095 * turbidity) * vec3(
        0.78 + 0.16 * cdom,
        1.02 + 0.08 * cdom,
        1.16 - 0.30 * cdom,
    );
    // Relative chromatic shift anchored to Pope & Fry (1997) / Jerlov Type IB oceanic reference.
    let biome_delta = log(vec3(0.18, 0.34, 0.52) / max(biome_tint, vec3(0.01)));
    // Scale camera-leg absorption by 0.68 since water_receiver_light already attenuates the sun-to-bed leg:
    // keeps 0.5..3.5m shallows luminous and readable while deeper water smoothly deepens into rich ocean navy.
    let extinction = max(jerlov_a * 0.68 + jerlov_b + select(vec3(0.0), 0.06 * biome_delta, biome_water_tint), vec3(0.024));
    let single_scatter = clamp((jerlov_b / extinction) * 0.44, vec3(0.016), vec3(0.22));
    let scatter_albedo = mix(single_scatter,
        clamp(biome_tint * vec3(0.11, 0.18, 0.16), vec3(0.014), vec3(0.18)),
        select(0.0, 0.30, biome_water_tint));
    // Analytical multi-scattering RTE diffuse return: b / sqrt(a * (a + 0.35*b)) lifts sunlit
    // turquoise/cyan mid-depth water while preserving deep sapphire absorption in abyssal ocean.
    let ms_denom = max(sqrt(jerlov_a * (jerlov_a + jerlov_b * 0.35)), vec3(0.02));
    let ms_raw = clamp((jerlov_b / ms_denom) * 0.28, vec3(0.012), vec3(0.30));
    let ms_albedo = mix(ms_raw,
        clamp(biome_tint * vec3(0.14, 0.26, 0.24), vec3(0.012), vec3(0.26)),
        select(0.0, 0.28, biome_water_tint));
    return WaterJerlov(extinction, scatter_albedo, ms_albedo, cdom);
}

// Reconstruct vertical water depth at a neighboring screen pixel for coastal slope probing.
fn water_tap_vdepth(px: vec2<i32>, size: vec2<i32>, water_y: f32, fallback: f32) -> f32 {
    let clamped = clamp(px, vec2<i32>(0), size - vec2<i32>(1));
    let d = water_opaque_depth(clamped);
    if d <= 0.0 {
        return fallback;
    }
    let bv = water_view_position(water_ndc(clamped, size), d);
    let fy = (frame.view_inverse * vec4(bv, 1.0)).y;
    return max(water_y - fy, 0.0);
}

// 4-tap screen-space depth gradient mapped into world XZ via exact inverse Jacobian [w_dx, w_dy]^-1.
// Yields onshore direction (for Snell coastal wave refraction + swash) and steepness (beach vs cliff/pier/boat).
fn water_shoreline_probe(pixel: vec2<i32>, size: vec2<i32>, water_y: f32, center_depth: f32,
    w_dx: vec2<f32>, w_dy: vec2<f32>, footprint: f32) -> ShoreInfo {
    let det = w_dx.x * w_dy.y - w_dx.y * w_dy.x;
    if abs(det) < 1e-6 {
        return ShoreInfo(vec2(0.0, 1.0), 0.0, 0.0);
    }
    let stride = clamp(i32(4.0 / max(footprint * 6.0, 0.5)), 2, 5);
    let dr = water_tap_vdepth(pixel + vec2<i32>(stride, 0), size, water_y, center_depth);
    let dl = water_tap_vdepth(pixel - vec2<i32>(stride, 0), size, water_y, center_depth);
    let dd = water_tap_vdepth(pixel + vec2<i32>(0, stride), size, water_y, center_depth);
    let du = water_tap_vdepth(pixel - vec2<i32>(0, stride), size, water_y, center_depth);
    let inv_2s = 0.5 / f32(stride);
    let dd_sx = (dr - dl) * inv_2s;
    let dd_sy = (dd - du) * inv_2s;
    let inv_det = 1.0 / det;
    let grad_d = vec2(w_dy.y * dd_sx - w_dx.y * dd_sy, -w_dy.x * dd_sx + w_dx.x * dd_sy) * inv_det;
    let grad_len = length(grad_d);
    let onshore = select(vec2(0.0, 1.0), -grad_d / max(grad_len, 1e-4), grad_len > 0.02);
    let conf = smoothstep(0.06, 0.35, grad_len);
    let steepness = smoothstep(0.85, 2.20, grad_len);
    return ShoreInfo(onshore, conf, steepness);
}

// Unified 3-source foam: swash-synchronized shoreline lapping & obstacle collar, storm crest
// whitecaps, and Valve dual-phase rapids & waterfall whitewater (Nyquist-faded).
fn water_compute_foam(input: MaterialInput, surface_distance: f32, vertical_depth: f32,
    background_depth: f32, fresnel: f32, detail_x: f32, coastal_damp: f32,
    wave_crest: f32, flow_slope: f32, wave_dir: vec2<f32>, swash: f32,
    shore_steep: f32) -> f32 {
    let world = input.position + frame.camera_position;
    let is_top = input.normal.y > 0.65;
    let need_shore = is_top && background_depth > 0.0 && vertical_depth > 0.0 && surface_distance < 22.0 && detail_x > 0.20;
    let storm_wind = smoothstep(0.50, 1.0, weather_wind() + 0.55 * frame.rain);
    let need_whitecap = is_top && detail_x > 0.05 && surface_distance < 48.0 && storm_wind > 0.01 && wave_crest > 0.35;

    var foam_noise = 0.0;
    var foam_detail = 0.0;
    if need_shore || need_whitecap {
        let fn_samp = textureSampleLevel(surface_noise, surface_noise_sampler,
            world.xz * 0.12 + vec2(0.02, -0.015) * frame.time, 0.0);
        foam_noise = fn_samp.r;
        foam_detail = fn_samp.g;
    }

    var shore_foam = 0.0;
    if need_shore {
        let foam_dist_fade = 1.0 - smoothstep(8.0, 22.0, surface_distance);
        let lap = 0.14 * swash + 0.03 * sin(frame.time * 1.5 + dot(world.xz, vec2(0.85, 0.65)));
        // Fade out before the exact 0 m block edge and break into drifting organic patches (no white shoreline outline).
        let shore_band = (1.0 - smoothstep(0.04, 0.30 + lap, vertical_depth))
            * smoothstep(0.03, 0.16, vertical_depth);
        let swash_surge = 0.72 + 0.68 * swash + 0.35 * shore_steep;
        let raw_shore = clamp(shore_band * (0.18 + 0.30 * weather_wind()) * swash_surge, 0.0, 0.85);
        let lace_pat = foam_noise * 0.65 + foam_detail * 0.35 + 0.10 * swash;
        let eroded = smoothstep(1.02 - raw_shore, 1.28 - raw_shore, lace_pat) * sqrt(max(raw_shore, 0.0));
        shore_foam = eroded * smoothstep(0.20, 0.65, detail_x) * (1.0 - fresnel * 0.68) * foam_dist_fade;
    }

    var whitecap_foam = 0.0;
    if need_whitecap {
        whitecap_foam = smoothstep(0.45, 0.88, wave_crest * (0.55 + 0.65 * foam_noise))
            * storm_wind * coastal_damp * detail_x * (1.0 - smoothstep(24.0, 48.0, surface_distance)) * 0.34;
    }

    var rapids_w = 0.0;
    if flow_slope > 0.04 && surface_distance < 56.0 {
        let side = input.face >= 2u;
        let axis_u = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, -1.0), input.face >= 4u);
        let raw_uv = select(world.xz, vec2(dot(world, axis_u), world.y), side);
        let flow_uv = select(raw_uv * 0.28, vec2(raw_uv.x * 0.42, raw_uv.y * 0.16), side);
        let flow_vec = select(wave_dir, vec2(0.0, -1.0), side);
        let flow_rate = mix(0.65, 1.35, flow_slope);
        let phase_a = fract(frame.time * flow_rate);
        let phase_b = fract(frame.time * flow_rate + 0.5);
        let blend_b = abs(2.0 * phase_a - 1.0);
        let n_a = textureSampleLevel(surface_noise, surface_noise_sampler, flow_uv - flow_vec * (phase_a * 1.15), 0.0).r;
        let n_b = textureSampleLevel(surface_noise, surface_noise_sampler, flow_uv - flow_vec * (phase_b * 1.15) + vec2(0.37, 0.61), 0.0).r;
        let flow_noise = mix(n_a, n_b, blend_b);
        rapids_w = smoothstep(0.04, 0.32, flow_slope) * smoothstep(0.36, 0.78, flow_noise + 0.22 * flow_slope)
            * (1.0 - smoothstep(28.0, 56.0, surface_distance)) * (0.30 + 0.32 * flow_slope);
    }

    return clamp(max(max(shore_foam, whitecap_foam), rapids_w), 0.0, 0.62);
}

fn refracted_water(input: MaterialInput) -> vec4<f32> {
    let surface_distance = length(input.position);
    let view_ray = input.position / max(surface_distance, 0.00001);
    let submerged = frame.eye_in == 1u;
    let sun_side = !submerged && input.normal.y > 0.0;
    let size = vec2<i32>(textureDimensions(opaque_depth));
    let pixel = water_pixel(input.screen, size);
    let background_depth = water_opaque_depth(pixel);
    var bottom_view = vec3(0.0);
    var water_depth = WATER_MAX_THICKNESS;
    var floor_world = vec3(0.0);
    var vertical_depth = WATER_MAX_THICKNESS;
    if background_depth > 0.0 {
        bottom_view = water_view_position(water_ndc(pixel, size), background_depth);
        water_depth = clamp(length(bottom_view) - surface_distance, 0.0, WATER_MAX_THICKNESS);
        floor_world = (frame.view_inverse * vec4(bottom_view, 1.0)).xyz;
        vertical_depth = max(input.position.y - floor_world.y, 0.0);
    }
    // Reconstruct camera-facing submerged bed normal in uniform control flow and project along
    // the Snell-refracted solar direction so only sun-facing beds receive caustics (no wall streaks).
    let f_dx = dpdx(floor_world);
    let f_dy = dpdy(floor_world);
    let w_dx = dpdx(input.position.xz);
    let w_dy = dpdy(input.position.xz);
    let f_cross = cross(f_dx, f_dy);
    let f_len2 = dot(f_cross, f_cross);
    let f_n_raw = select(vec3(0.0, 1.0, 0.0), f_cross * inverseSqrt(f_len2), f_len2 > 1e-10);
    let f_n = select(f_n_raw, -f_n_raw, dot(f_n_raw, view_ray) > 0.0);
    let f_cont = 1.0 - smoothstep(0.32, 0.88, max(length(f_dx), length(f_dy)));
    let sun_y_c = clamp(frame.light_direction.y, 0.08, 1.0);
    let refr_sun_c = normalize(vec3(
        frame.light_direction.x * 0.75,
        sqrt(max(0.08, 1.0 - 0.5625 * (1.0 - sun_y_c * sun_y_c))),
        frame.light_direction.z * 0.75,
    ));
    let floor_caustic_mask = smoothstep(0.05, 0.58, dot(f_n, refr_sun_c)) * f_cont;
    let coastal_damp = select(1.0, smoothstep(0.08, 3.2, vertical_depth), sun_side && background_depth > 0.0);

    // Estimate pixel footprint on the water plane with an elevation-independent distance
    // floor so high-frequency ripples never re-alias and strobe when flying high above water.
    let view_depth = abs((frame.view * vec4(input.position, 1.0)).z);
    let height_pixels = f32(size.y);
    let proj_footprint = 2.0 * view_depth / max(height_pixels * abs(frame.projection[1].y)
        * max(abs(dot(view_ray, input.normal)), 0.055), 0.001);
    let footprint = max(proj_footprint, surface_distance * 0.0045);
    let detail = 1.0 - smoothstep(vec2(0.18, 0.65), vec2(2.15, 4.4), vec2(footprint));
    var shore = ShoreInfo(vec2(0.0, 1.0), 0.0, 0.0);
    if sun_side && background_depth > 0.0 && vertical_depth < 4.5 && surface_distance < 48.0 {
        shore = water_shoreline_probe(pixel, size, input.position.y, vertical_depth, w_dx, w_dy, footprint);
    }
    let surface = water_wave_normal(input, view_ray, surface_distance, detail, footprint,
        coastal_damp, vertical_depth, shore);
    let normal = surface.normal;
    let lost_var_uv = surface.lost_var_uv;
    let lost_variance = 0.5 * (lost_var_uv.x + lost_var_uv.y);
    let eta = select(1.0 / WATER_IOR, WATER_IOR, submerged);
    let incidence = clamp(dot(-view_ray, normal), 0.0, 1.0);
    let optical_fresnel = water_fresnel(incidence, eta);
    let base_fresnel = select(water_fresnel(incidence, 1.0 / WATER_IOR), optical_fresnel, !submerged || snells_window);
    let fresnel = select(
        water_rough_fresnel(incidence, sqrt(max(lost_variance, 0.0)), base_fresnel),
        base_fresnel,
        submerged,
    );
    let reflected_ray = reflect(view_ray, normal);

    let sky_access = smoothstep(0.04, 0.90, input.light.y);
    let sky_normal = select(input.normal, vec3(0.0, 1.0, 0.0), submerged);
    let sky_light = terrain_skylight(sky_normal, input.light.y, input.ao, 0.0, false);
    let block_light = surface_blocklight(input.position, input.light, input.ao, 1.0);
    let ambient = (sky_light + block_light + vec3(1.5 * frame.night_vision)) / PI;
    let sunlight = direct_atmosphere_light() * cloud_shadow(input.position);
    let biome_tint = clamp(input.tint.rgb, vec3(0.02), vec3(1.0));
    let jerlov = water_jerlov_optics(biome_tint);
    let extinction = jerlov.extinction;
    var behind = water_opaque_color(pixel);
    var optical_depth = water_depth;
    if background_depth > 0.0 && fresnel < 0.88 && surface_distance < 34.0 {
        let refracted_sample = water_refracted_sample(input, pixel, size, bottom_view, water_depth, view_ray, normal, eta, behind);
        let refract_fade = 1.0 - smoothstep(22.0, 34.0, surface_distance);
        behind = mix(behind, refracted_sample.rgb, refract_fade);
        optical_depth = mix(optical_depth, refracted_sample.a, refract_fade);
    }
    let medium_distance = select(optical_depth, min(surface_distance, WATER_MAX_THICKNESS), submerged);
    let transmission = exp(-extinction * medium_distance);
    let solar_energy = dot(sunlight, frame.luminance);
    var lit_water = 0.0;
    if sun_side && sky_access > 0.0 && solar_energy > 0.001 {
        lit_water = sky_access * water_light_visibility(input.position, input.normal);
    }
    let cos_vl = clamp(dot(view_ray, frame.light_direction), -1.0, 1.0);
    let hg_d = max(1.0 + 0.5184 - 1.44 * cos_vl, 0.05);
    let water_phase = mix(0.28, 0.4816 / (4.0 * PI * hg_d * sqrt(hg_d)), 0.55);
    // Barre-Brisebois (GDC 2011) distorted backlit translucency lobe on choppy FFT wave crests.
    let h_sss = normalize(frame.light_direction + normal * 0.42);
    let sss_back = pow(clamp(dot(view_ray, h_sss), 0.0, 1.0), 3.0);
    let flat_graze = 1.0 - clamp(dot(-view_ray, input.normal), 0.0, 1.0);
    let slope_face = clamp(dot(normal - input.normal, -view_ray) * 3.5, 0.0, 1.0);
    let crest_sss = (0.32 * slope_face + 0.68 * surface.crest) * surface.height
        * (0.24 + 0.76 * sss_back) * (0.45 + 0.55 * flat_graze * flat_graze) * coastal_damp;
    let sss_tint = mix(vec3(0.08, 0.56, 0.50), vec3(0.24, 0.36, 0.14), clamp(jerlov.cdom * 0.85, 0.0, 1.0));
    let downwelling = exp(-extinction * (0.38 * min(max(vertical_depth, 0.0), 16.0)));
    let body_sun_scatter = sunlight * downwelling * (lit_water * (0.22 * water_phase));
    // Physical Monzon (EG 2024) 2nd-order RTE multi-scattering return weighted by optical thickness (1 - T).
    let ms_sun = jerlov.ms_albedo * sunlight * downwelling * (vec3(1.0) - transmission) * (lit_water * 0.075);
    let crest_sun_scatter = sunlight * downwelling * (lit_water * (0.26 * crest_sss)) * sss_tint;
    // Shallow sunlit lagoon in-scatter boost: light bouncing off shallow bright sand crosses little water.
    let shallow_boost = select(1.0, 1.0 + 0.85 * exp(-0.35 * max(vertical_depth, 0.0)), sun_side && background_depth > 0.0);
    let scatter = jerlov.scatter_albedo * (ambient + body_sun_scatter) * shallow_boost + ms_sun + crest_sun_scatter;
    let wet_edge = select(1.0, mix(0.78, 1.0, smoothstep(0.0, 0.36, vertical_depth)), input.normal.y > 0.65 && background_depth > 0.0);
    behind *= wet_edge;
    if water_caustics && lit_water > 0.0 && background_depth > 0.0 && floor_caustic_mask > 0.01 {
        let depth = vertical_depth;
        if depth > 0.02 && depth < 13.5 {
            let focus = caustic_pattern(floor_world, depth) * floor_caustic_mask;
            let direct_fraction = sunlight / max(ambient + sunlight, vec3(0.001));
            behind *= max(vec3(0.18), vec3(1.0) + direct_fraction * focus * lit_water);
        }
    }

    if submerged {
        return vec4(water_underwater_resolve(input, normal, view_ray, reflected_ray, size,
            surface_distance, lost_variance, sky_access, fresnel, incidence, background_depth,
            behind, scatter, transmission, ambient, sunlight), 1.0);
    }

    // Compute foam, glint, and refracted bed BEFORE reflection raymarching so water_surface_reflection()
    // sees minimal live variables in [material].
    let foam_amount = water_compute_foam(input, surface_distance, vertical_depth, background_depth,
        fresnel, detail.x, coastal_damp, surface.crest, surface.flow_slope, surface.wave_dir,
        surface.swash, shore.steepness);
    let contact_blend = select(1.0, smoothstep(0.0, 0.14 + surface_distance * 0.0005, vertical_depth),
        input.normal.y > 0.65 && background_depth > 0.0);
    let shallow_refl = select(1.0, mix(0.48, 1.0, smoothstep(0.08, 0.85, vertical_depth)),
        sun_side && background_depth > 0.0);
    let surf_fresnel = fresnel * shallow_refl;
    let glint = water_compute_glint(normal, view_ray, sunlight, surface_distance, lost_var_uv,
        optical_fresnel, lit_water, surface.wave_dir, input.position.xz + frame.camera_position.xz,
        footprint, vertical_depth) * (1.0 - foam_amount * 0.75);
    var refracted = behind * transmission + scatter * (1.0 - transmission);
    if water_texture_mode != 0u {
        let texture_luma = dot(input.albedo.rgb, frame.luminance);
        let highlight = smoothstep(0.32, 0.70, texture_luma) * 0.22 + 0.025 * texture_luma;
        let exposed = 1.0 - smoothstep(0.13, 0.63, input.light.y);
        let texture_strength = select(exposed, 1.0, water_texture_mode == 2u);
        refracted += vec3(0.11, 0.20, 0.28) * (ambient + sunlight * (0.15 * lit_water)) * highlight * texture_strength;
        if water_texture_mode == 3u {
            refracted = mix(refracted, input.albedo.rgb * input.tint.rgb * (ambient + sunlight * (0.15 * lit_water)), 0.55);
        }
    }
    let foam_backlit = sunlight * (pow(clamp(dot(frame.light_direction, view_ray), 0.0, 1.0), 4.0) * 0.32 * lit_water);
    let foam_light = ambient * 0.52 + sunlight * (0.18 * lit_water) + foam_backlit * (1.0 - foam_amount);

    var reflection_color = scatter;
    if water_reflections && sun_side && input.normal.y > 0.65 {
        reflection_color = water_surface_reflection(input, reflected_ray, view_ray, size,
            surface_distance, lost_variance, sky_access, fresnel, scatter);
        // Subtle wave self-shadowing / trough occlusion gives crests sculptural 3D depth over troughs.
        let trough_ao = mix(0.84, 1.04, smoothstep(0.08, 0.72, surface.height));
        reflection_color *= mix(1.0, trough_ao, coastal_damp * (1.0 - smoothstep(18.0, 56.0, surface_distance)));
    }
    var color = mix(refracted, reflection_color, surf_fresnel) + glint;
    if foam_amount > 0.0 {
        // Thin foam is tinted by the water underneath; dense foam transitions to bright aerated white.
        let water_foam_tint = clamp(jerlov.scatter_albedo * 3.2 + vec3(0.32, 0.52, 0.56), vec3(0.35), vec3(0.90));
        let foam_albedo = mix(water_foam_tint, vec3(0.93, 0.94, 0.92), smoothstep(0.15, 0.58, foam_amount));
        color = mix(color, foam_light * foam_albedo, foam_amount);
    }
    if contact_blend < 1.0 {
        color = mix(behind, color, contact_blend);
    }
    return vec4(color, 1.0);
}


// Use the water caster and light-space thickness for wavelength
// attenuation and projected convergence on submerged opaque receivers.
fn water_receiver_light(position: vec3<f32>, surface_normal: vec3<f32>) -> vec3<f32> {
    if !pack_shadow_active() || frame.light_direction.y <= 0.07 {
        return vec3(1.0);
    }
    let p = pack_shadow_position(position);
    if any(p <= vec3(0.0)) || any(p >= vec3(1.0)) {
        return vec3(1.0);
    }
    // 1-fetch hardware shadow compare early-out: dry land blocks under trees/overhangs
    // have no translucent water closer to the sun, skipping all 4 shadow_color + depth loads.
    if pack_shadow_compare(p.xy, p.z - 0.00015, true) >= 0.995 {
        return vec3(1.0);
    }
    let size = pack_shadow_size();
    let fpix = p.xy * vec2<f32>(size) - vec2(0.5);
    let base = vec2<i32>(floor(fpix));
    let frac = fract(fpix);
    var depth_sum = 0.0;
    var water_w = 0.0;
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let cell = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
        let q = clamp(base + cell, vec2(0), size - 1);
        let k = select(1.0 - frac, frac, cell == vec2(1));
        let w = k.x * k.y;
        if pack_shadow_color(q).a >= 0.995 {
            depth_sum += pack_shadow_depth(q, true) * w;
            water_w += w;
        }
    }
    if water_w <= 0.001 {
        return vec3(1.0);
    }
    let depth = depth_sum / water_w;
    let coverage = water_w;
    let thickness = clamp((p.z - depth) / max(pack_shadow_depth_per_block(), 1e-5), 0.0, 24.0);
    if thickness <= 0.045 {
        return vec3(1.0);
    }
    let attenuation = exp(-vec3(0.20, 0.08, 0.04) * thickness);
    // Above water the surface pass applies focusing after refraction.
    // Submerged views see the bed directly, so apply normal-weighted focusing here.
    if frame.eye_in != 1u || !water_caustics || thickness >= 18.0 {
        return mix(vec3(1.0), attenuation, coverage);
    }
    let sun_y = clamp(frame.light_direction.y, 0.08, 1.0);
    let refr_sun = normalize(vec3(
        frame.light_direction.x * 0.75,
        sqrt(max(0.08, 1.0 - 0.5625 * (1.0 - sun_y * sun_y))),
        frame.light_direction.z * 0.75,
    ));
    // Project caustics smoothly onto sloped reefs, coral, and sunlit vertical walls.
    let slope_facing = smoothstep(-0.18, 0.52, dot(surface_normal, refr_sun));
    let height = thickness * frame.light_direction.y;
    let deep_fade = 1.0 - smoothstep(12.0, 18.0, thickness);
    let focus = caustic_pattern(position, min(height, 12.5)) * (slope_facing * deep_fade);
    return mix(vec3(1.0), attenuation * max(vec3(0.18), vec3(1.0) + focus), coverage);
}
