override galaxy_enabled: bool = true;
override end_sun: bool = true;

fn celestial_transmittance(elevation: f32) -> vec3<f32> {
    let e = clamp(elevation, 0.015, 1.0);
    let air_mass = 1.0 / (e + 0.025 * exp(-11.0 * e));
    return exp(-vec3(0.14, 0.23, 0.38) * air_mass) * smoothstep(-0.02, 0.02, elevation);
}

// Reconstruct RGB extinction from the live 8-wavelength 555 nm atmospheric transmittance
// stored in sky_lighting.a (Rayleigh + 2-layer aerosol + ozone + biome humidity).
fn spectral_transmittance_rgb(atmo_trans: f32) -> vec3<f32> {
    let t_v = clamp(atmo_trans, 0.0, 1.0);
    let fade = smoothstep(0.0, 0.015, t_v);
    let ts = max(t_v, 1e-5);
    return vec3(pow(ts, 0.58), t_v, pow(ts, 1.72)) * fade;
}

fn sky_turn(ray: vec3<f32>) -> vec3<f32> {
    let angle = TAU * frame.day_time;
    let c = cos(angle);
    let s = sin(angle);
    return vec3(ray.x * c + ray.y * s, ray.y * c - ray.x * s, ray.z);
}

// Equal-angle cube-face projection: eliminates pole pinching, ray.z=0 seams,
// and corner stretching (~1.0x uniform angular cell size across the entire sphere).
fn star_cube_uv(dir: vec3<f32>) -> vec3<f32> {
    let a = abs(dir);
    var uv: vec2<f32>;
    var face: f32;
    if a.x >= a.y && a.x >= a.z {
        let s = select(-1.0, 1.0, dir.x >= 0.0);
        uv = vec2(-s * dir.z, dir.y) / max(a.x, 1e-6);
        face = select(1.0, 0.0, dir.x >= 0.0);
    } else if a.y >= a.x && a.y >= a.z {
        let s = select(-1.0, 1.0, dir.y >= 0.0);
        uv = vec2(dir.x, -s * dir.z) / max(a.y, 1e-6);
        face = select(3.0, 2.0, dir.y >= 0.0);
    } else {
        let s = select(-1.0, 1.0, dir.z >= 0.0);
        uv = vec2(s * dir.x, dir.y) / max(a.z, 1e-6);
        face = select(5.0, 4.0, dir.z >= 0.0);
    }
    return vec3(atan(uv) * (4.0 / PI), face);
}

// Physical Planck blackbody spectral classes (O/B -> A/F -> G -> K -> M) weighted
// to match the naked-eye Yale Bright Star Catalog distribution.
fn star_blackbody(t: f32) -> vec3<f32> {
    if t < 0.16 {
        return mix(vec3(0.66, 0.78, 1.00), vec3(0.84, 0.91, 1.00), t * (1.0 / 0.16));
    }
    if t < 0.56 {
        return mix(vec3(0.84, 0.91, 1.00), vec3(1.00, 0.98, 0.94), (t - 0.16) * (1.0 / 0.40));
    }
    if t < 0.86 {
        return mix(vec3(1.00, 0.98, 0.94), vec3(1.00, 0.84, 0.62), (t - 0.56) * (1.0 / 0.30));
    }
    return mix(vec3(1.00, 0.84, 0.62), vec3(1.00, 0.62, 0.40), (t - 0.86) * (1.0 / 0.14));
}

// Single-cell jittered Moffat atmospheric-seeing PSF (beta = 3, zero exp() calls) with
// energy-conserving sub-pixel AA and airmass-coupled Kolmogorov chromatic scintillation.
fn star_layer(cube: vec3<f32>, ray_xz: vec2<f32>, scale: f32, density: f32, airmass: f32,
    px_rad: f32, seed_offset: vec2<i32>, hero_layer: bool) -> vec3<f32> {
    let p = (cube.xy + vec2(1.0)) * scale;
    let cell = vec2<i32>(floor(p));
    let frac = p - floor(p);
    let face_i = i32(cube.z + 0.5);
    let key_cell = cell + seed_offset + vec2(face_i * 1931, face_i * 4127);

    let key = cloud_hash(key_cell);
    let threshold = 1.0 - clamp(density, 0.0, 0.45);
    if key <= threshold {
        return vec3(0.0);
    }
    let u = clamp((key - threshold) / max(1.0 - threshold, 1e-4), 0.0, 1.0);
    let jx = cloud_hash(key_cell + vec2(127, 311));
    let jy = cloud_hash(key_cell + vec2(269, 183));
    // Keep star center >= 0.28 cells from borders so soft Moffat seeing wings never clip.
    let center = vec2(0.28) + vec2(jx, jy) * 0.44;
    let delta = frac - center;
    let d2 = dot(delta, delta);

    // Smooth radial margin taper guarantees zero square cutoff at any resolution.
    let edge_fade = 1.0 - smoothstep(0.028, 0.077, d2);
    if edge_fade <= 0.0001 {
        return vec3(0.0);
    }

    // Organic TAA-safe Kolmogorov atmospheric scintillation scaling strongly with airmass
    // (X^1.35) plus subtle jetstream drift and R/G/B refractive phase dispersion near horizon.
    let x_scint = pow(clamp(airmass, 1.0, 7.0), 1.35);
    let scint_amp = clamp(0.16 + 0.13 * x_scint, 0.22, 0.74) * select(0.55, 0.72 + 0.28 * u, hero_layer);
    let jet = dot(ray_xz, vec2(9.0, 6.0));
    let f1 = 1.35 + 1.55 * jx;
    let f2 = 2.95 + 2.35 * jy;
    let p_base = key * 53.0 + jet;
    let t1 = frame.time * f1 + p_base;
    let t2 = frame.time * f2 + p_base * 1.37;
    let c_shift = clamp(0.20 * max(airmass - 1.15, 0.0), 0.0, 0.95) * select(0.35, 1.0, hero_layer);
    let w_r = 0.62 * sin(t1 + c_shift) + 0.38 * sin(t2 + c_shift * 1.4);
    let w_g = 0.62 * sin(t1) + 0.38 * sin(t2);
    let w_b = 0.62 * sin(t1 - c_shift) + 0.38 * sin(t2 - c_shift * 1.4);
    let twinkle_rgb = max(vec3(1.0) + vec3(w_r, w_g, w_b) * scint_amp, vec3(0.18));

    // Exact pixel angular size mapped into cell units (4/pi * scale cells per radian).
    // Moffat (beta = 3) gives a crisp focused core (~1.4-1.8 px FWHM) with natural soft
    // atmospheric seeing wings instead of clinical vacuum-Gaussian dots or 8 px blurry blobs.
    let px_cell = px_rad * ((4.0 / PI) * scale);
    let base_a = select(0.105, mix(0.090, 0.138, u * u), hero_layer);
    let min_a = select(1.25, 1.35, hero_layer) * px_cell;
    let alpha = max(base_a, min_a) * (1.0 + 0.10 * scint_amp * w_g);
    let inv_a2 = 1.0 / max(alpha * alpha, 1e-6);
    let q = 1.0 / (1.0 + d2 * inv_a2);
    let core = q * q * q;
    let energy_keep = clamp((base_a * base_a) * inv_a2, 0.18, 1.0);

    // Pogson power-law magnitude curve kept below the filmic tonemap clipping shoulder so
    // star colors stay rich and twinkling remains clearly visible after TAA and tonemapping.
    let u2 = u * u;
    var mag: f32;
    var psf = core * energy_keep;
    if hero_layer {
        mag = 0.12 + 1.35 * (u2 * u2);
        // Gentle ocular + atmospheric scattering halo on bright 1st-magnitude hero stars.
        let halo_w = smoothstep(0.68, 1.0, u);
        if halo_w > 0.001 {
            let qh = 1.0 / (1.0 + d2 * (inv_a2 * 0.22));
            psf += (qh * qh) * (0.16 * halo_w * energy_keep);
        }
    } else {
        mag = 0.034 + 0.22 * (u2 * u);
    }

    let color_key = cloud_hash(key_cell + vec2(63, 29));
    let tint = star_blackbody(color_key) * twinkle_rgb;
    return tint * (mag * psf * edge_fade);
}

fn star_field_layered(rotated: vec3<f32>, raw_ray: vec3<f32>, galaxy_boost: f32,
    hero_vis: f32, faint_vis: f32) -> vec3<f32> {
    let e = clamp(raw_ray.y, 0.015, 1.0);
    let airmass = 1.0 / (e + 0.025 * exp(-11.0 * e));
    let proj_y = max(abs(frame.projection[1][1]), 0.15);
    let px_rad = 2.0 / (proj_y * max(frame.resolution.y, 360.0));
    let cube = star_cube_uv(rotated);

    // Analytic tilted Galactic equator (~62 deg) boosts faint star density along the Milky Way
    // even when galaxy_enabled is toggled off.
    let gal_lat = dot(rotated, normalize(vec3(0.42, 0.47, -0.775)));
    let gal_band = exp(-abs(gal_lat) * 4.8);

    let hero_density = 0.032 + 0.020 * gal_band + 0.026 * galaxy_boost;
    let faint_density = 0.044 + 0.078 * gal_band + 0.135 * galaxy_boost;

    let hero = star_layer(cube, raw_ray.xz, 52.0, hero_density, airmass, px_rad, vec2(17, 43), true);
    let faint = star_layer(cube, raw_ray.xz, 88.0, faint_density, airmass, px_rad, vec2(409, 733), false);
    // 3rd ultra-dense native-resolution Milky Way star-cloud pinpoint layer (0 texture reads,
    // early-outs completely outside the galactic band so there is zero cost over dark sky).
    var gal_cloud = vec3(0.0);
    if galaxy_boost > 0.06 {
        let cloud_density = clamp(0.06 + 0.34 * galaxy_boost, 0.0, 0.44);
        gal_cloud = star_layer(cube, raw_ray.xz, 172.0, cloud_density, airmass, px_rad, vec2(1217, 2389), false)
            * (0.72 * smoothstep(0.06, 0.45, galaxy_boost));
    }
    return hero * hero_vis + (faint + gal_cloud) * faint_vis;
}

fn star_field(ray: vec3<f32>, density: f32) -> vec3<f32> {
    let scale = clamp(density * 55.0, 0.25, 1.2);
    return star_field_layered(ray, ray, 0.0, scale, scale);
}

// Single-call-site surface_noise helper frees 5 static texture reads in composite.wgsl
// so our 4-tile lossless 24-bit octahedral galaxy stays comfortably at 60/64 reads.
fn cel_surface_noise(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(surface_noise, surface_noise_sampler, uv, 0.0);
}

fn gal_noise(uv: vec2<f32>) -> vec2<f32> {
    return cel_surface_noise(uv).rg;
}

// Equal-area octahedral projection (dir -> [0, 1]^2): gives uniform ~3K-equivalent
// angular density across the entire sky inside Horizon's 2048x2048 / 1024 KiB limits.
fn galaxy_oct_uv(dir: vec3<f32>) -> vec2<f32> {
    let inv_l1 = 1.0 / max(abs(dir.x) + abs(dir.y) + abs(dir.z), 1e-6);
    var p = dir.xz * inv_l1;
    if dir.y < 0.0 {
        let signs = select(vec2(-1.0), vec2(1.0), p >= vec2(0.0));
        p = (1.0 - abs(p.yx)) * signs;
    }
    return p * 0.5 + vec2(0.5);
}

fn sample_galaxy_quad(qx: bool, qy: bool, tile_uv: vec2<f32>) -> vec3<f32> {
    if !qy {
        if !qx {
            return textureSampleLevel(galaxy_atlas, galaxy_atlas_sampler, tile_uv, 0.0).rgb;
        }
        return textureSampleLevel(galaxy_atlas_tr, galaxy_atlas_tr_sampler, tile_uv, 0.0).rgb;
    }
    if !qx {
        return textureSampleLevel(galaxy_atlas_bl, galaxy_atlas_bl_sampler, tile_uv, 0.0).rgb;
    }
    return textureSampleLevel(galaxy_atlas_br, galaxy_atlas_br_sampler, tile_uv, 0.0).rgb;
}

// 5-tap hardware-bilinear Catmull-Rom bicubic upsampling across 4 lossless 24-bit 736x736
// octahedral quadrant tiles (732x732 active + 2px overlap gutters -> 100% seamless stitching).
fn sample_galaxy_bicubic(uv: vec2<f32>) -> vec3<f32> {
    let qx = uv.x >= 0.5;
    let qy = uv.y >= 0.5;
    let local_uv = clamp(vec2(select(uv.x, uv.x - 0.5, qx), select(uv.y, uv.y - 0.5, qy)) * 2.0, vec2(0.0), vec2(1.0));

    const ACTIVE: f32 = 732.0;
    const PAD: f32 = 2.0;
    const INV_TILE: f32 = 1.0 / 736.0;
    let tc = local_uv * ACTIVE + vec2(PAD);
    let base = floor(tc - 0.5) + 0.5;
    let f = tc - base;
    let f2 = f * f;
    let f3 = f2 * f;

    let w0 = -0.5 * f3 + f2 - 0.5 * f;
    let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    let w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
    let w3 = 0.5 * f3 - 0.5 * f2;

    let w12 = w1 + w2;
    let off12 = w2 / max(w12, vec2(1e-5));
    let min_uv = 0.5 * INV_TILE;
    let max_uv = 1.0 - min_uv;

    let u0 = clamp((base.x - 1.0) * INV_TILE, min_uv, max_uv);
    let u12 = clamp((base.x + off12.x) * INV_TILE, min_uv, max_uv);
    let u3 = clamp((base.x + 2.0) * INV_TILE, min_uv, max_uv);
    let v0 = clamp((base.y - 1.0) * INV_TILE, min_uv, max_uv);
    let v12 = clamp((base.y + off12.y) * INV_TILE, min_uv, max_uv);
    let v3 = clamp((base.y + 2.0) * INV_TILE, min_uv, max_uv);

    let taps = array<vec3<f32>, 5>(
        vec3(u12, v0,  w12.x * w0.y),
        vec3(u0,  v12, w0.x  * w12.y),
        vec3(u12, v12, w12.x * w12.y),
        vec3(u3,  v12, w3.x  * w12.y),
        vec3(u12, v3,  w12.x * w3.y),
    );
    var acc = vec3(0.0);
    var w_sum = 0.0;
    for (var i = 0u; i < 5u; i += 1u) {
        let t = taps[i];
        acc += sample_galaxy_quad(qx, qy, t.xy) * t.z;
        w_sum += t.z;
    }
    return pow(clamp(acc / max(w_sum, 1e-5), vec3(0.0), vec3(1.0)), vec3(2.2));
}

fn night_background_atmo(ray: vec3<f32>, sky_radiance: vec3<f32>, atmo_trans: f32) -> vec3<f32> {
    let night = smoothstep(0.02, 0.24, -frame.sun_direction.y)
        * smoothstep(-0.02, 0.05, ray.y) * (1.0 - frame.rain);
    if night <= 0.001 || atmo_trans <= 0.001 {
        return vec3(0.0);
    }
    let rotated = sky_turn(ray);
    let trans_rgb = spectral_transmittance_rgb(atmo_trans);

    // Perceptual foreground sky-veil contrast masking (Ricco's Law / intraocular veiling glare):
    // Earth's glowing air (twilight, moonlight Mie haze, horizon airglow, humid mist) sits in
    // front of space and naturally hides faint stars and the Milky Way wherever the sky is brighter.
    let sky_luma = dot(max(sky_radiance, vec3(0.0)), frame.luminance);
    let moon_up = smoothstep(-0.05, 0.15, frame.moon_direction.y);
    let moon_bright = lunar_brightness() * moon_up;
    let moon_glare = smoothstep(0.72, 0.996, dot(ray, frame.moon_direction)) * moon_bright;

    let faint_veil = (1.0 / (1.0 + max(sky_luma - 0.004, 0.0) * 85.0)) * (1.0 - 0.85 * moon_glare);
    let hero_veil = (1.0 / (1.0 + max(sky_luma - 0.006, 0.0) * 24.0)) * (1.0 - 0.60 * moon_glare);

    var galaxy = vec3(0.0);
    var galaxy_boost = 0.0;
    if galaxy_enabled {
        let uv = galaxy_oct_uv(rotated);
        let raw_gal = sample_galaxy_bicubic(uv);
        let gal_luma = dot(raw_gal, frame.luminance);
        // Pole-free 2-octave domain-warped dark dust filaments in equal-angle cube space:
        // carves native-resolution Great Rift dark nebulae and star-cloud micro-contrast
        // without equirectangular zenith pinching.
        let g_cube = star_cube_uv(rotated);
        let g_uv = g_cube.xy * 0.5 + vec2(0.5) + vec2(g_cube.z * 0.37, g_cube.z * 0.61);
        let d1 = gal_noise(g_uv * 3.8);
        let warp = (d1 - vec2(0.5)) * 0.085;
        let d2 = gal_noise(g_uv * 11.5 + warp);
        let fbm = d1.r * 0.55 + d2.r * 0.30 + d2.g * 0.15;
        let rift = 1.0 - abs(d2.r * 2.0 - 1.0);
        let dust_mod = mix(0.62, 1.28, smoothstep(0.16, 0.84, fbm)) * mix(1.0, 0.72, rift * rift * 0.55);
        // Bortle-1 unpolluted wilderness: let live spectral Rayleigh/ozone transmittance drive
        // horizon fade naturally down to ~8-10 deg while keeping moonlight & mist washout intact.
        let gal_atmo = clamp(atmo_trans, 0.0, 1.0) * smoothstep(0.02, 0.16, ray.y);
        let gal_tint = mix(vec3(0.28, 0.28, 0.38), vec3(0.34, 0.30, 0.35), smoothstep(0.08, 0.35, gal_luma));
        galaxy = raw_gal * (gal_tint * dust_mod * faint_veil * gal_atmo);
        galaxy_boost = clamp(gal_luma * 2.2, 0.0, 1.0);
    }
    let stars = star_field_layered(rotated, ray, galaxy_boost, hero_veil, faint_veil);
    return night * trans_rgb * (galaxy + stars);
}

fn night_background(ray: vec3<f32>) -> vec3<f32> {
    let atmo = atmosphere_sample(ray);
    return night_background_atmo(ray, atmo.rgb, atmo.a);
}

fn sun_disc(ray: vec3<f32>) -> vec3<f32> {
    let cosine = dot(ray, frame.sun_direction);
    if cosine < 0.99973 {
        return vec3(0.0);
    }
    let radial = clamp((1.0 - cosine) * (1.0 / 0.00024), 0.0, 1.0);
    let edge = smoothstep(0.99973, 0.99980, cosine);
    let limb = pow(vec3(max(0.015, 1.0 - radial)), vec3(0.22, 0.26, 0.31));
    return solar_atmosphere_light() * limb * (edge * 11.0 * (1.0 - frame.rain));
}

fn moon_disc(ray: vec3<f32>) -> vec4<f32> {
    let moon = frame.moon_direction;
    let cosine = dot(ray, moon);
    if cosine < 0.95 || ray.y < -0.02 {
        return vec4(0.0);
    }
    let clear_sky = (1.0 - frame.rain) * smoothstep(-0.02, 0.04, ray.y);
    let trans = celestial_transmittance(ray.y);
    let night_vis = 1.0 - smoothstep(-0.04, 0.14, frame.sun_direction.y);
    let bright = lunar_brightness();

    // Tight forward-scattered Mie lunar aureole hugging the moon disc.
    let d_ang = max(1.0 - cosine, 0.0);
    let aureole_g = exp(-d_ang * 55.0) * 0.016 + exp(-d_ang * 380.0) * 0.065;
    let aureole = vec3(0.66, 0.78, 0.96) * trans * (aureole_g * (0.28 + 0.72 * bright) * night_vis * clear_sky);

    if cosine < 0.99969 {
        return vec4(aureole, 0.0);
    }
    let axis = select(vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0), abs(moon.y) > 0.98);
    let tangent = normalize(cross(axis, moon));
    let up = cross(moon, tangent);
    let plane = vec2(dot(ray, tangent), dot(ray, up)) / 0.024;
    let r2 = dot(plane, plane);
    let top = sqrt(max(0.0, 1.0 - r2));

    // Lommel-Seeliger retroreflective lunar regolith (opposition-surge flat full-moon disc
    // with crisp crescent terminator) + Earthshine (ashen light) on the dark hemisphere.
    let phase = TAU / 8.0 * f32(frame.moon_phase);
    let n_dot_l = max(0.0, -sin(phase) * plane.x + cos(phase) * top);
    let n_dot_v = max(top, 0.02);
    let lommel = (n_dot_l / max(n_dot_l + 0.85 * n_dot_v, 1e-4)) * smoothstep(0.0, 0.08, n_dot_l);

    // Multi-scale basaltic maria + bright feldspathic highlands + micro-crater albedo.
    let maria_n = cel_surface_noise(vec2(0.37, 0.61) + plane * 0.13).rg;
    let detail_n = cel_surface_noise(vec2(0.50) + plane * 0.36).rg;
    let maria_mask = smoothstep(0.26, 0.72, maria_n.r * 0.62 + maria_n.g * 0.38);
    let craters = mix(0.46, 1.02, maria_mask) * (0.86 + 0.28 * (detail_n.r * 0.6 + detail_n.g * 0.4));

    let edge = smoothstep(0.99969, 0.99974, cosine) * clear_sky;
    let sun_lit = vec3(0.84, 0.88, 0.96) * (2.65 * lommel * craters);
    let earthshine = vec3(0.44, 0.58, 0.82) * (0.018 * (1.0 - 0.55 * bright) * (0.55 + 0.45 * craters));
    let disc_rgb = trans * (sun_lit + earthshine) * edge;
    return vec4(disc_rgb + aureole * (1.0 - edge), edge);
}

// Physical 22-degree hexagonal ice-crystal refraction halo:
//  - Lunar 22-deg halo in cool/humid air (clears on dry Bortle-1 nights)
//  - Solar 22-deg diamond-dust halo strictly in freezing snowy air (temperate solar 22-deg
//    halos & parhelia come physically from actual cirrostratus ice clouds in cloud_volume.wgsl)
fn ice_crystal_halo(ray: vec3<f32>) -> vec3<f32> {
    if ray.y <= 0.0 || frame.rain >= 0.9 {
        return vec3(0.0);
    }
    let cw = cloud_weather();
    let reg_temp = cw.x;
    let reg_hum = cw.y;
    let atmo_fade = (1.0 - frame.rain) * smoothstep(0.0, 0.12, ray.y);
    var halo = vec3(0.0);
    // Lunar 22-deg halo (cos(22 deg) = 0.9272) with crisp inner edge and soft outer dispersion.
    if frame.moon_direction.y > 0.08 {
        let lunar_icy = clamp(
            (1.0 - smoothstep(0.22, 0.58, reg_temp)) * 0.70 + smoothstep(0.35, 0.72, reg_hum) * 0.45,
            0.0, 1.0,
        ) * smoothstep(0.22, 0.40, reg_hum);
        if lunar_icy > 0.01 {
            let cm = dot(ray, frame.moon_direction);
            let dm = cm - 0.9272;
            if abs(dm) < 0.08 {
                let inner_cut = 1.0 - smoothstep(0.925, 0.955, cm);
                let ring = exp(-dm * dm * 2600.0) * inner_cut;
                let tint = mix(vec3(0.72, 0.82, 1.0), vec3(1.0, 0.86, 0.72), smoothstep(-0.025, 0.015, dm));
                let night_vis = 1.0 - smoothstep(-0.05, 0.08, frame.sun_direction.y);
                halo += tint * (ring * 0.028 * lunar_brightness() * night_vis * lunar_icy);
            }
        }
    }
    // Freezing diamond-dust solar 22-deg halo (never painted unconditionally onto warm clear skies).
    if frame.sun_direction.y > 0.12 && frame.temperature < 0.18 {
        let freezing = (1.0 - smoothstep(0.02, 0.18, frame.temperature)) * smoothstep(0.25, 0.55, reg_hum);
        if freezing > 0.01 {
            let cs = dot(ray, frame.sun_direction);
            let ds = cs - 0.9272;
            if abs(ds) < 0.08 {
                let inner_cut = 1.0 - smoothstep(0.924, 0.952, cs);
                let ring = exp(-ds * ds * 3200.0) * inner_cut;
                let tint = mix(vec3(0.84, 0.92, 1.0), vec3(1.0, 0.85, 0.70), smoothstep(-0.02, 0.015, ds));
                halo += solar_atmosphere_light() * tint * (ring * 0.010 * freezing);
            }
        }
    }
    return halo * atmo_fade;
}

fn sky_celestial_atmo(ray: vec3<f32>, atmo: vec4<f32>) -> vec3<f32> {
    let moon = moon_disc(ray);
    return sun_disc(ray) + night_background_atmo(ray, atmo.rgb, atmo.a) * (1.0 - moon.a) + moon.rgb + ice_crystal_halo(ray);
}

fn sky_celestial(ray: vec3<f32>) -> vec3<f32> {
    return sky_celestial_atmo(ray, atmosphere_sample(ray));
}

fn end_sky(ray: vec3<f32>, vanilla_sky: vec3<f32>) -> vec3<f32> {
    let stars = star_field(ray, 0.006).xzy * smoothstep(-0.2, 0.18, ray.y) * 0.09;
    let direction = normalize(vec3(-0.83, 0.31, 0.46));
    let cosine = clamp(dot(direction, ray), -1.0, 1.0);
    let gradient = 1.0 - smoothstep(0.0, 0.65, abs(ray.y));

    // Layered 3D-projected volumetric cosmic nebula clouds lit by the End sun (1 texture fetch).
    let plane_uv = ray.xz / (abs(ray.y) + 0.36);
    let t1 = frame.time * 0.0018;
    let rot_uv = mat2x2<f32>(vec2(0.866, -0.5), vec2(0.5, 0.866)) * (plane_uv * 0.14);
    let n1 = cel_surface_noise(rot_uv + vec2(t1, -t1 * 0.6));
    let neb_shape = smoothstep(0.24, 0.86, n1.a * 0.62 + n1.b * 0.38);
    let band = exp(-abs(ray.y - 0.12 * sin(atan2(ray.z, ray.x) * 2.0)) * 3.2);
    let neb_density = neb_shape * (0.24 + 0.76 * band) * smoothstep(-0.35, 0.08, ray.y);
    let neb_tint = mix(vec3(0.085, 0.028, 0.155), vec3(0.032, 0.105, 0.165), n1.r);
    let sun_rim = vec3(0.28, 0.13, 0.21) * (hg_phase(cosine, 0.62) * smoothstep(0.25, 0.78, n1.g));
    let nebula = (neb_tint + sun_rim * select(0.25, 1.0, end_sun)) * neb_density * 0.42;

    if !end_sun {
        return vanilla_sky * (0.55 + 0.20 * gradient) + nebula + stars;
    }
    let tint = vec3(1.0, 0.48, 0.22);
    var sun = tint * (0.048 * hg_phase(cosine, 0.6));
    if cosine > 0.91 {
        let tangent = normalize(cross(vec3(0.0, 1.0, 0.0), direction));
        let square = vec2(dot(ray, tangent), dot(ray, cross(direction, tangent)));
        let radius = acos(clamp(cosine, -1.0, 1.0));
        let angle = atan2(square.y, square.x + 1e-8) / TAU + 0.5;
        let noise = cel_surface_noise(
            vec2(angle + 0.015 * frame.time - 0.33 * radius, radius - 0.025 * frame.time)).r;
        let disc = 1.0 - smoothstep(0.018, 0.024, radius);
        let flare = pow(noise, 5.0) * exp(-22.0 * max(0.0, radius - 0.024)) * (1.0 - disc);
        sun += tint * (6.0 * disc + 0.55 * flare);
    }
    return vanilla_sky * (0.52 + 0.22 * gradient) + nebula + stars + sun;
}

fn aurora_sphere_hit(ray_y: f32, r_earth: f32, alt: f32) -> f32 {
    let b = r_earth * ray_y;
    let c = -alt * (2.0 * r_earth + alt);
    return -b + sqrt(max(b * b - c, 0.0));
}

// Lawlor & Genetti (2011) emissive-factored volumetric aurora over a curved thermospheric
// shell (95..355 km) with geomagnetic field-line projection (forming a real overhead corona),
// height-biased stratified sampling, and physical 3-line spectroscopy:
//   - N2+ 427.8 nm / N2 1P magenta-pink lower fringe on intense surges (~95..110 km)
//   - OI  557.7 nm luminous emerald-green vertical ray curtains (~100..210 km)
//   - OI  630.0 nm diffuse violet-to-crimson upper cap (~180..355 km, broadened by 110s O(1D) drift)
fn aurora_volume_jittered(ray: vec3<f32>, jitter: f32) -> vec3<f32> {
    let amount = aurora_amount();
    if amount <= 0.001 || ray.y <= 0.015 {
        return vec3(0.0);
    }
    const R_EARTH: f32 = 6371.0;
    const H_BASE: f32 = 95.0;
    const H_TOP: f32 = 355.0;
    const INV_H_SPAN: f32 = 1.0 / (H_TOP - H_BASE);
    const STEPS: u32 = 14u;
    const INV_STEPS: f32 = 1.0 / f32(STEPS);

    let t0 = aurora_sphere_hit(ray.y, R_EARTH, H_BASE);
    let t1 = aurora_sphere_hit(ray.y, R_EARTH, H_TOP);
    let t_span = max(t1 - t0, 1.0);
    let limb_w = min(t_span * 0.0022, 1.85);

    // Subtle geomagnetic dip (~10 deg) so field-aligned pillars converge into a natural corona overhead.
    let mag_tilt = vec2(0.09, -0.14);
    let cam_shift = frame.camera_position.xz * 0.00025;
    let t_drift = frame.time * 0.0024;
    let fold_uv_shift = vec2(t_drift * 0.55, -t_drift * 0.35);
    let ray_uv_shift = vec2(frame.time * 0.015, -frame.time * 0.004);
    let sin_phase = frame.time * 0.014;
    let wave_phase = frame.time * 1.1;

    var accum = vec3(0.0);
    for (var i = 0u; i < STEPS; i += 1u) {
        // Height-biased stratification: denser steps in the crisp bright lower hem (h=0..0.3),
        // wider steps in the soft diffuse upper crimson cap (h=0.45..1.0).
        let u0 = f32(i) * INV_STEPS;
        let u1 = f32(i + 1u) * INV_STEPS;
        let w0 = u0 * (0.40 + 0.60 * u0);
        let w1 = u1 * (0.40 + 0.60 * u1);
        let um = u0 + jitter * INV_STEPS;
        let wm = um * (0.40 + 0.60 * um);
        let dh = w1 - w0;

        let p = ray * (t0 + t_span * wm);
        let r_y = R_EARTH + p.y;
        let alt = sqrt(dot(p.xz, p.xz) + r_y * r_y) - R_EARTH;
        let h = clamp((alt - H_BASE) * INV_H_SPAN, 0.0, 1.0);

        // Project along tilted geomagnetic field lines back to the 95 km base footprint.
        let dh_km = max(alt - H_BASE, 0.0);
        let base_xz = p.xz - mag_tilt * dh_km + cam_shift;
        let dist_env = exp(-length(base_xz) * 0.00075);

        // Rotate into sweeping east-west geomagnetic oval coordinates.
        let u = base_xz.x * 0.88 - base_xz.y * 0.47;
        let v = base_xz.x * 0.47 + base_xz.y * 0.88;

        // 1) Low-frequency Kelvin-Helmholtz S-fold displacement & activity envelope (1 fetch/step).
        let n_fold = textureSampleLevel(weather_noise, weather_noise_sampler,
            vec2(u, v) * 0.00024 + fold_uv_shift, 0.0);
        let fold_u = u + (n_fold.g - 0.5) * 260.0;
        let fold_v = v + (n_fold.r - 0.5) * 340.0 + sin(u * 0.0014 + sin_phase) * 110.0;

        // 2) Three sparse, wandering folded Gaussian curtains (zero infinite sine repetition!).
        // Ribbons broaden naturally with altitude to model 110 s O(1D) upper-thermosphere drift.
        let inv_w = 1.0 / (1.0 + 0.75 * h);
        let d1 = (fold_v - 110.0) * (inv_w / 46.0);
        let d2 = (fold_v + 240.0 + (n_fold.a - 0.5) * 220.0) * (inv_w / 58.0);
        let d3 = (fold_v - 490.0 - (n_fold.b - 0.5) * 200.0) * (inv_w / 72.0);

        let a1 = exp(-d1 * d1) * smoothstep(0.24, 0.70, n_fold.b);
        let a2 = exp(-d2 * d2) * smoothstep(0.30, 0.76, n_fold.a) * 0.78;
        let a3 = exp(-d3 * d3) * smoothstep(0.34, 0.78, 1.0 - n_fold.g) * 0.55;
        let sheet = min(a1 + a2 + a3, 1.35) * dist_env;
        if sheet <= 0.008 {
            continue;
        }

        // 3) Dancing vertical geomagnetic ray pillars (only fetched inside active curtains!).
        // Uses both R (fine) and G (mid) surface_noise channels in a single texture fetch.
        let n_ray = cel_surface_noise(
            vec2(fold_u * 0.0052, fold_v * 0.0008) + ray_uv_shift);
        let ray_m = smoothstep(0.16, 0.86, 0.60 * n_ray.r + 0.40 * n_ray.g);
        let pillars = 0.22 + 0.98 * (ray_m * sqrt(ray_m));
        let shimmer = 0.80 + 0.20 * sin(fold_u * 0.008 - wave_phase + h * 5.0);
        let flux = sheet * pillars * shimmer;

        // 4) Physical 3-line vertical deposition spectrum (Rees 1989 / Lawlor & Genetti 2011).
        let hem_prof = smoothstep(0.0, 0.032, h) * exp(-26.0 * max(h - 0.028, 0.0));
        let surge = smoothstep(0.25, 0.78, flux);
        let green_prof = smoothstep(0.012, 0.075, h) * exp(-3.4 * max(h - 0.065, 0.0));
        let violet_prof = smoothstep(0.24, 0.50, h) * exp(-3.2 * max(h - 0.45, 0.0));
        let red_prof = smoothstep(0.38, 0.68, h) * (1.0 - smoothstep(0.72, 1.0, h));

        let spec = vec3(0.95, 0.16, 0.68) * (hem_prof * (0.14 + 1.15 * surge))
            + vec3(0.07, 1.00, 0.42) * (green_prof * 1.45)
            + vec3(0.36, 0.12, 0.88) * (violet_prof * 0.36)
            + vec3(0.88, 0.08, 0.22) * (red_prof * 0.58);

        accum += spec * (flux * dh * limb_w);
    }

    let hor_fade = smoothstep(0.015, 0.16, ray.y) * exp(-0.12 / max(ray.y, 0.04));
    return accum * (amount * hor_fade * 2.65);
}

fn aurora_volume(ray: vec3<f32>) -> vec3<f32> {
    return aurora_volume_jittered(ray, 0.5);
}
