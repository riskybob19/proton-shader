// Nubis3 3rd NVDF modeling parameter (density_scale): decouples optical density & edge
// softness from geometric silhouette so gossamer veils and boiling convective cores coexist.
fn nubis_density_scale(weather: vec4<f32>, h_raw: f32, dim_profile: f32) -> f32 {
    let coverage = weather.r;
    let precip = weather.g;
    let ctype = weather.b;
    let base_lift = weather.a;
    let core = smoothstep(0.10, 0.65, dim_profile);
    let veil_soft = mix(1.0, 0.52, base_lift * (1.0 - smoothstep(0.45, 0.78, ctype)));
    let anvil_fringe = 1.0 - 0.36 * smoothstep(0.76, 0.96, ctype) * smoothstep(0.72, 0.98, h_raw);
    let convective_mass = mix(0.62, 1.24, smoothstep(0.18, 0.85, ctype)) * (0.78 + 0.35 * coverage);
    return clamp(convective_mass * veil_soft * anvil_fringe * (0.55 + 0.45 * core) * (1.0 + 0.24 * precip), 0.22, 1.45);
}

// Nubis3 Complete 3D runtime up-rezzer (unified 168..648 m troposphere):
//   - Single 4-channel Alligator + Curly-Alligator lookup
//   - density_scale softens thin altocumulus/veils into wispy mist automatically
//   - True 3D altitude overhang wind-shear + updraft curl
//   - Distance-gated < 260 m "in-cloud" micro-detail cascade + smooth near-camera entry fade
fn nubis_uprez_density_weather_stoch(world: vec3<f32>, altitude: f32, dim_profile: f32, detail_type: f32,
    local_h: f32, weather: vec4<f32>, view_dist: f32, noise_jitter: f32) -> f32 {
    if dim_profile <= 0.001 {
        return 0.0;
    }
    let precip = weather.g;
    let ctype = weather.b;
    let is_mid_deck = smoothstep(418.0, 442.0, altitude) * (1.0 - smoothstep(0.62, 0.80, ctype));
    let stratus_local = max(1.0 - smoothstep(0.08, 0.30, ctype), is_mid_deck * 0.65);
    let anvil_amt = smoothstep(0.76, 0.96, ctype);
    let global_h = clamp((altitude - CLOUD_BASE) / (CLOUD_TOP - CLOUD_BASE), 0.0, 1.0);
    let h = clamp(local_h, 0.0, 1.0);
    let drift = cloud_drift(frame.time, 0u);
    let horiz_dist = length(world.xz - frame.camera_position.xz);
    let fine_lod = 1.0 - smoothstep(950.0, 2900.0, horiz_dist);

    // 3D altitude overhang, updraft curl & subtle helical supercell mesocyclone twist.
    let shear_amp = mix(12.0, 68.0, anvil_amt * smoothstep(0.45, 0.95, global_h)) * (1.0 - 0.58 * stratus_local);
    let wind_shear = normalize(cloud_drift(1.0, 0u) + vec2(0.001, 0.0)) * (shear_amp * global_h * global_h);
    let curl_grad = cloud_noise((world.xz + drift) * 0.0018).yz;
    let curl_vec = vec2(curl_grad.y, -curl_grad.x);
    let curl_amp = (2.0 + 7.5 * global_h * global_h) * (1.0 - 0.65 * stratus_local);
    var warped_xz = world.xz + wind_shear + curl_vec * curl_amp;
    if ctype > 0.68 && is_mid_deck < 0.5 {
        // Subtle altitude-coupled helical twist inside towering congestus / supercell cores.
        let twist_str = smoothstep(0.68, 0.95, ctype) * smoothstep(0.14, 0.78, global_h) * (1.0 - smoothstep(0.84, 0.98, global_h));
        let swirl_dir = vec2(-curl_grad.x, curl_grad.y);
        warped_xz += swirl_dir * (twist_str * 22.0);
    }

    // Spatially uniform buoyant convective updraft roll (nabla(updraft_y) == 0 for all frame.time!):
    // NEVER multiply unbounded frame.time by a spatially varying field (dim_profile/ctype),
    // which otherwise compresses infinite 3D noise cycles into vertical waterfall slices along edges!
    let updraft_y = frame.time * 0.55;

    // Lock horizontal advection strictly to 1.00x Weather Map drift + spatially uniform vertical roll.
    let p = vec3(warped_xz.x, altitude - updraft_y * 0.25, warped_xz.y);
    let drift3 = vec3(drift.x, 0.0, drift.y);
    let detail_env = smoothstep(0.055, 0.24, dim_profile);

    // Primary 4-channel 3D volume:
    //   .r = Perlin-Worley macro 3D cauliflower clusters
    //   .g = 3-octave Worley fBm crisp rounded billow domes
    //   .b = Curl-advected Perlin-Worley (wispy sheared anvils, fractus & mid-decks)
    //   .a = Curl-advected high-freq 3-octave Worley fBm (fine turbulent tendrils)
    // Stage 1: True Schneider Nubis (SIGGRAPH 2015 Eq. 2 / 2022) 3D Perlin-Worley Silhouette Remap:
    //   - Uses irregular Perlin-Worley clusters (.r) + convex Worley domes (.g) so macro turrets
    //     are organic asymmetric clouds (never smooth 2D cones AND never uniform soap bubbles!).
    //   - Multiplies by coverage attenuation pow(dim_profile, 0.48) (Schneider Eq. 2) so outer
    //     halos fade smoothly with ZERO detached bright crumb speckles at 1 spp!
    // Constant world-space frequency (NEVER scale world coordinates by a spatially varying
    // freq(altitude, ctype), or nabla(p * freq) grows linearly with |world.xz| and folds
    // multiple 3D noise cycles into curved zebra slivers along the Y=418..442 m transition!).
    let n_main = cloud_noise4((p + drift3) * 0.0033);
    let macro_b = 0.56 * n_main.r + 0.44 * n_main.g;
    let macro_w = 0.46 * n_main.b + 0.54 * n_main.a;

    let d_scale = mix(nubis_density_scale(weather, h, dim_profile), 0.68, is_mid_deck * 0.85);
    let base_shred = 1.0 - smoothstep(0.02, 0.14, h);
    let eff_detail = clamp(
        mix(detail_type * 0.62, detail_type, max(stratus_local, is_mid_deck)) + 0.22 * base_shred,
        0.0, 1.0,
    );
    let macro_n = mix(macro_b, macro_w, eff_detail);

    // True Nubis silhouette remap on cumulus/congestus; gentle layering on stratus & mid altocumulus.
    // Smoothly attenuate outer halo (dim_profile < 0.20) so detached floating crumb sparks never
    // pop into bright white specks above sunlit crowns while core cauliflower domes stay bold & crisp.
    let sheet_w = max(stratus_local * stratus_local, is_mid_deck * 0.96);
    let halo_fade = smoothstep(0.02, 0.26, dim_profile);
    let cov_atten = pow(clamp(dim_profile, 0.0, 1.0), 0.72) * (0.35 + 0.65 * halo_fade);
    let nubis_raw = cloud_remap(macro_n, clamp(1.0 - dim_profile * 1.15, 0.06, 0.92), 1.0, 0.0, 1.0) * cov_atten;
    let soft_base = max(0.0, dim_profile - (1.0 - macro_n) * mix(0.46, 0.24, is_mid_deck));
    // Gently stabilize very dense storm cores so thunderheads stay cohesive rather than popcorn-split.
    let core_cohesion = smoothstep(0.62, 0.92, dim_profile) * (0.20 + 0.30 * max(precip, rain_cloud()));
    var d = mix(mix(nubis_raw, soft_base, core_cohesion), soft_base, sheet_w);
    if d <= 0.001 {
        return 0.0;
    }

    // Stage 2: Curl-warped multi-scale 3D Worley fBm Cauliflower Floret Erosion (~27 m + ~13 m)
    // ACTIVE RIGHT AT THE OUTER SILHOUETTE so every macro turret breaks into fractal cauliflower!
    let torn = cloud_linear(0.66, 0.9, weather_wind()) * (1.0 - stratus_local);
    if fine_lod > 0.02 {
        let fine_pos = vec3(warped_xz.x, altitude - updraft_y, warped_xz.y) + drift3;
        let fine_xz = CLOUD_ROTATION * fine_pos.xz;
        let curl_warp = (n_main.bag - vec3(0.45)) * 25.0;
        let n_mid = cloud_noise4((vec3(fine_xz.x, fine_pos.y, fine_xz.y) + curl_warp) * 0.0092);
        let mid_b = 0.40 * n_mid.r + 0.60 * n_mid.g;
        let mid_w = 0.42 * n_mid.b + 0.58 * n_mid.a;
        var detail_n = mix(mid_b, mid_w, eff_detail);

        let close_lod = (1.0 - smoothstep(220.0, 1550.0, view_dist)) * (1.0 - 0.82 * is_mid_deck) * smoothstep(0.04, 0.18, dim_profile);
        if close_lod > 0.02 {
            let micro_pos = vec3(warped_xz.x, altitude - updraft_y * 1.15, warped_xz.y) + drift3;
            let micro_xz = CLOUD_ROTATION * micro_pos.xz;
            let n_micro = cloud_noise4((vec3(micro_xz.x, micro_pos.y, micro_xz.y) + curl_warp * 0.85) * 0.0205);
            let micro_val = mix(n_micro.g, n_micro.a, 0.34 + 0.52 * eff_detail);
            detail_n = mix(detail_n, 0.52 * detail_n + 0.48 * micro_val, close_lod);
        }

        let crown_erode = 0.84 + 0.28 * smoothstep(0.22, 0.92, h) * (1.0 - stratus_local);
        let erode_amp = mix(0.42 * (1.0 + 0.14 * torn) * crown_erode, 0.22, stratus_local * stratus_local)
            * fine_lod * mix(1.0, 0.72, is_mid_deck);
        // Smooth multiplicative subtraction at the edge (preserves soft wisps without binary stipple!).
        let rim_w = mix(0.45, 1.0, smoothstep(0.65, 0.08, d));
        d = max(0.0, d - (1.0 - detail_n) * erode_amp * rim_w);
        if d <= 0.001 {
            return 0.0;
        }
    }

    // Physically soft translucent density ramp (never a hard 1-step Play-Doh plaster wall!):
    // light penetrates 15-35 m through outer cotton puffs with zero raymarch contour ringing.
    let tower_crisp = smoothstep(0.45, 0.85, ctype) * (1.0 - smoothstep(0.75, 0.96, h));
    let edge_low = mix(vec2(0.55, 1.15), vec2(0.45, 0.90), stratus_local * stratus_local);
    let edge = mix(edge_low, vec2(0.52, 0.96), is_mid_deck * 0.96)
        * (0.76 + 0.24 * smoothstep(0.25, 0.95, d_scale))
        * (1.0 + 0.15 * tower_crisp - 0.14 * precip * (1.0 - smoothstep(0.0, 0.25, h)));
    let crown_soft = 1.0 - 0.18 * smoothstep(0.80, 1.0, h);
    let sharpness = mix(edge.x, edge.y, h) * crown_soft * mix(0.55, 0.98, detail_env);
    let lcl_soft = 0.68 + 0.32 * smoothstep(0.0, 0.14, h);
    let near_fade = smoothstep(1.5, 11.0, view_dist);
    return cloud_lift(d, sharpness) * lcl_soft * d_scale * near_fade * mix(1.08, 0.74, max(stratus_local * 0.75, is_mid_deck));
}

fn nubis_uprez_density_weather(world: vec3<f32>, altitude: f32, dim_profile: f32, detail_type: f32,
    local_h: f32, weather: vec4<f32>, view_dist: f32) -> f32 {
    return nubis_uprez_density_weather_stoch(world, altitude, dim_profile, detail_type, local_h, weather, view_dist, 0.5);
}

fn cumulus_density(world: vec3<f32>, altitude: f32) -> f32 {
    let w = weather_map_synthesize(world.xz);
    let profile = nubis_dimensional_profile_weather(world, altitude, w);
    return nubis_uprez_density_weather(world, altitude, profile.x, profile.y, profile.z, w, length(world - frame.camera_position));
}

// Integrate scattering and transmittance, with an opacity-weighted distance for
// layer ordering and wind-aware cloud history.
struct CloudResult {
    color: vec3<f32>,
    transmittance: f32,
    distance: f32,
    layer: u32,
}

fn clear_cloud() -> CloudResult {
    return CloudResult(vec3(0.0), 1.0, 0.0, 0u);
}

fn cloud_slab(direction: vec3<f32>, distance: f32, base: f32, top: f32) -> vec2<f32> {
    let y = frame.camera_position.y;
    if abs(direction.y) < 0.0001 {
        return vec2(0.0, select(0.0, distance, y > base && y < top));
    }
    let a = (base - y) / direction.y;
    let b = (top - y) / direction.y;
    return vec2(max(0.0, min(a, b)), min(distance, max(a, b)));
}

struct CloudLayerSettings {
    bounds: vec2<f32>,
    kind: u32,
    stratus: f32,
    extinction: f32,
}

fn volume_density(relative: vec3<f32>, layer: CloudLayerSettings) -> f32 {
    let world = frame.camera_position + relative;
    if blocky_clouds {
        return blocky_density(world, layer.kind);
    }
    let height = cloud_radial_height(world.y, relative.xz);
    if height <= layer.bounds.x || height >= layer.bounds.y {
        return 0.0;
    }
    return cumulus_density(world, height);
}

fn layer_optical_depth(aux_tex: texture_2d<f32>, wm_meta: vec4<f32>, origin: vec3<f32>,
    direction: vec3<f32>, thickness: f32, layer: CloudLayerSettings, count: u32, jitter: f32) -> f32 {
    if !blocky_clouds {
        // 4-tap Nubis3 exponential 3D light march across the unified 168..648 m troposphere:
        // captures real inter-altitude self-shadowing (e.g. mid altocumulus & towering Cb anvils
        // casting shadows onto lower cumulus decks) with zero Beer Shadow Map sunset banding.
        let sun_dir = normalize(vec3(direction.x, max(direction.y, 0.02), direction.z));
        var dists = array<f32, 4>(24.0, 72.0, 175.0, 390.0);
        var segs = array<f32, 4>(32.0, 64.0, 130.0, 250.0);
        let taps = min(count, 4u);
        var depth = 0.0;
        let j_scale = 0.84 + 0.32 * jitter;
        for (var i = 0u; i < 4u; i += 1u) {
            if i >= taps {
                break;
            }
            let sample_rel = origin + sun_dir * (dists[i] * j_scale);
            let sample_world = frame.camera_position + sample_rel;
            let radial_alt = cloud_radial_height(sample_world.y, sample_rel.xz);
            if radial_alt >= CLOUD_BASE && radial_alt <= CLOUD_TOP {
                let w = sample_weather_map(aux_tex, wm_meta, sample_world.xz);
                let dp = nubis_dimensional_profile_weather(sample_world, radial_alt, w).x;
                let core_dens = max(0.0, dp - 0.04);
                let thick_boost = (1.0 + 0.90 * smoothstep(0.24, 0.72, dp)) * (1.0 + 0.30 * w.g);
                depth += core_dens * segs[i] * 0.36 * thick_boost;
            }
        }
        return depth;
    }
    var step_length = 0.1 * thickness / f32(count);
    var position = origin;
    var depth = 0.0;
    for (var i = 0u; i < 8u; i += 1u) {
        if i >= count {
            break;
        }
        step_length *= 2.0;
        let sample_rel = position + step_length * jitter * direction;
        depth += blocky_density(frame.camera_position + sample_rel, layer.kind) * step_length;
        position += step_length * direction;
    }
    return depth;
}

// Jendersie & d'Eon (NVIDIA, SIGGRAPH 2023) analytic large-droplet Mie fits (5 <= d <= 50 um):
// returns vec4(g_hg, g_d, alpha, w_d).
fn get_mie_parameters(d: f32) -> vec4<f32> {
    let dc = clamp(d, 5.0, 50.0);
    let g_hg = exp(-0.0990567 / (dc - 1.67154));
    let g_d = exp(-2.20679 / (dc + 3.91029) - 0.428934);
    let alpha = exp(3.62489 - 8.29288 / (dc + 5.52825));
    let w_d = exp(-0.599085 / (dc - 0.641583) - 0.665888);
    return vec4(g_hg, g_d, alpha, w_d);
}

fn cloud_phase_mie(cosine: f32, droplet_d: f32) -> f32 {
    let p = get_mie_parameters(droplet_d);
    // Clamp ultra-narrow forward diffraction peak for finite-step real-time integration
    // (prevents single-texel solar bloom fireflies) while preserving exact Draine lobe + weight.
    let forward_hg = hg_phase(cosine, min(p.x, 0.925));
    let draine = draine_phase(cosine, p.y, p.z);
    let mie = mix(forward_hg, draine, clamp(p.w, 0.0, 1.0));
    let glory_peak = 0.065 * exp(-18.0 * (1.0 + cosine));
    let bow_d = cosine + 0.788;
    let cloudbow = 0.040 * exp(-34.0 * bow_d * bow_d);
    return mie * 0.96 + glory_peak + cloudbow;
}

// Curved-Earth altitude solar coloring: higher cloud decks (mid altocumulus, congestus
// anvils, cirrus) stay bathed in warm golden-peach sunlight even after the ground and
// lower cloud bases fall into sunset/twilight Earth shadow.
fn cloud_altitude_sun(base_sun: vec3<f32>, altitude_m: f32) -> vec3<f32> {
    let sun_y = frame.sun_direction.y;
    let twilight_window = smoothstep(-0.11, -0.02, sun_y) * (1.0 - smoothstep(0.05, 0.18, sun_y))
        * (1.0 - 0.80 * rain_light());
    if twilight_window <= 0.001 {
        return base_sun;
    }
    // Scale Minecraft cloud altitude into atmospheric km (183m -> 1.8km, 700m -> 8km).
    let alt_km = clamp((altitude_m - 63.0) * 0.011, 0.0, 12.0);
    let elev_lift = sqrt(2.0 * alt_km / 6371.0);
    let high_lit = smoothstep(-0.075, 0.025, sun_y + elev_lift * 1.45);
    let alt_factor = clamp((alt_km - 1.2) * 0.14, 0.0, 1.0);
    // Warm golden-peach high-altitude alpenglow vs cooler magenta-violet lower bases.
    let alpenglow = vec3(1.42, 0.76, 0.44) * (high_lit * alt_factor * twilight_window * 0.55);
    let base_cool = mix(vec3(1.0), vec3(0.84, 0.76, 0.96), (1.0 - alt_factor) * twilight_window * 0.25);
    let luma = max(dot(base_sun, frame.luminance), 0.06);
    return base_sun * base_cool + alpenglow * (0.28 + 0.72 * luma);
}

fn cloud_phase_multi(cosine: f32, g: vec3<f32>) -> f32 {
    return 0.65 * hg_phase(cosine, g.x) + 0.10 * hg_phase(cosine, g.y)
        + 0.25 * hg_phase(cosine, -g.z);
}

override neural_clouds: bool = true;

// Zero-spill mat4x4/mat4x2 Neural Cloud Multi-Scattering MLP v3 (8 -> 16 -> 16 -> 2, ReLU).
// Trained on 72,000 heterogeneous 3D Nubis3 cumulus states (36.8M Woodcock delta-tracking rays,
// 16 bounces, SIGGRAPH 2023 Draine+HG Mie phase). Val R2_log=(0.7772, 0.7812), R2_lin=(0.7428, 0.7621).
fn neural_cloud_multi_scatter(tau_sun: f32, tau_sky: f32, tau_gnd: f32,
    cosine: f32, density: f32, height: f32, dim_profile: f32) -> vec2<f32> {
    let x0 = vec4(exp(-0.45 * tau_sun), 1.0 / (1.0 + 0.22 * tau_sun), exp(-0.50 * tau_sky), dim_profile);
    let x1 = vec4(exp(-0.40 * tau_gnd), cosine, 1.0 - exp(-2.5 * density), height);
    let h1_0 = max(mat4x4<f32>(
        vec4(-0.54875, -0.49192, -0.01899, -0.59268),
        vec4(0.25384, -0.65847, -1.70137, 0.52274),
        vec4(1.23655, 0.27485, -0.42259, 0.11920),
        vec4(0.37326, 0.29476, 0.01307, -0.08753)
    ) * x0 + mat4x4<f32>(
        vec4(0.42072, 0.16180, -0.08231, 0.02654),
        vec4(0.38027, 0.13250, 0.10738, 0.86923),
        vec4(-0.38427, 0.84954, 0.27589, 0.18616),
        vec4(-0.04296, -0.31757, 0.27767, -0.20990)
    ) * x1 + vec4(-0.33366, 0.40981, 0.44417, -0.56237), vec4(0.0));
    let h1_1 = max(mat4x4<f32>(
        vec4(0.76318, -0.28049, 0.33595, -0.91086),
        vec4(0.72280, 0.38875, 0.43715, 0.33573),
        vec4(-0.05504, 0.25087, -0.48003, -0.01071),
        vec4(0.21615, 0.56659, 0.08788, -0.37635)
    ) * x0 + mat4x4<f32>(
        vec4(-0.47222, 0.12661, 0.35958, 0.36604),
        vec4(-0.15377, -0.33387, 0.08905, -0.48264),
        vec4(0.65388, 0.55097, -0.02809, 0.05327),
        vec4(-0.75242, 0.00318, 1.16954, 0.14911)
    ) * x1 + vec4(-0.26255, -0.07314, -0.25252, 0.34872), vec4(0.0));
    let h1_2 = max(mat4x4<f32>(
        vec4(-1.34521, 0.59386, -0.32089, 0.74469),
        vec4(0.39881, 0.28837, 0.94789, 0.34300),
        vec4(-0.11634, 0.23306, -0.31553, 0.27293),
        vec4(-0.12550, -0.13289, 0.11880, -0.42599)
    ) * x0 + mat4x4<f32>(
        vec4(0.41780, 0.57111, -0.23474, 0.61225),
        vec4(0.69771, 0.08724, 0.21989, 0.27951),
        vec4(0.43950, 0.00872, 0.76175, 0.02056),
        vec4(0.91844, 0.53469, -0.13865, -0.14027)
    ) * x1 + vec4(0.21561, -0.20278, -0.06911, -0.32816), vec4(0.0));
    let h1_3 = max(mat4x4<f32>(
        vec4(0.27103, 0.40479, 0.07536, 1.37913),
        vec4(0.04330, 0.80615, -0.32632, -0.14081),
        vec4(0.04862, -0.52277, 0.54984, -4.31595),
        vec4(0.22630, 0.09415, 0.05470, 0.17278)
    ) * x0 + mat4x4<f32>(
        vec4(-4.72970, -0.85593, 0.12713, 0.02362),
        vec4(-0.08023, 0.09666, 0.05918, 0.00048),
        vec4(0.63080, 0.58796, -0.28254, 0.08117),
        vec4(-0.26110, -0.10586, 1.23792, -0.05791)
    ) * x1 + vec4(-0.07299, -0.11486, -0.09839, 0.02663), vec4(0.0));
    let h2_0 = max(mat4x4<f32>(
        vec4(0.17974, 0.39404, 0.75437, -0.44103),
        vec4(0.27945, -0.74945, 0.09381, -0.34379),
        vec4(-0.66494, -0.22998, 0.02392, -0.05758),
        vec4(-0.41400, 0.44328, -0.47464, 0.01495)
    ) * h1_0 + mat4x4<f32>(
        vec4(-0.06374, -1.14568, 0.07860, -0.57594),
        vec4(-0.02242, 0.27946, -0.14832, 0.21179),
        vec4(0.65839, -0.16345, -0.24729, 0.11038),
        vec4(-0.04792, -0.34266, 0.51554, -0.02456)
    ) * h1_1 + mat4x4<f32>(
        vec4(-0.65537, 0.14874, -0.15478, 0.41945),
        vec4(0.22697, -0.05519, 0.03694, -0.76766),
        vec4(0.62061, 0.69643, 0.19282, -0.60885),
        vec4(-0.27946, 0.29741, 0.49665, -0.10783)
    ) * h1_2 + mat4x4<f32>(
        vec4(-0.43233, 0.51118, -0.16251, 1.79801),
        vec4(-0.05426, 0.26416, 0.62552, 1.17896),
        vec4(-0.06093, -0.32276, -0.22951, -0.45880),
        vec4(0.42860, -0.04246, 0.90701, -0.69595)
    ) * h1_3 + vec4(-0.38098, -0.13756, -0.03397, 0.01569), vec4(0.0));
    let h2_1 = max(mat4x4<f32>(
        vec4(-0.33922, 0.10462, 0.26904, 0.06765),
        vec4(-0.52782, -0.55254, -0.11202, -0.16241),
        vec4(-0.25358, 0.06259, 0.03064, -2.64401),
        vec4(-1.39453, -0.48584, 0.13335, -0.42449)
    ) * h1_0 + mat4x4<f32>(
        vec4(-0.60904, 0.01399, -0.95964, -0.35225),
        vec4(0.11202, 0.09394, -0.27610, -1.24960),
        vec4(-0.21484, -0.59365, 0.51836, 0.01957),
        vec4(0.36465, 0.14998, 0.22341, 0.78530)
    ) * h1_1 + mat4x4<f32>(
        vec4(0.40416, 0.20260, -0.14419, -0.43507),
        vec4(0.29658, 0.44257, -0.14468, 0.26588),
        vec4(0.04437, -0.35792, 1.06430, -0.02255),
        vec4(-0.32683, -0.09601, 0.16212, 0.13937)
    ) * h1_2 + mat4x4<f32>(
        vec4(-1.79979, -0.20030, 0.10181, -0.88193),
        vec4(-1.15095, -0.83372, 0.44253, 0.02727),
        vec4(0.60926, -0.51654, -0.46975, 0.75065),
        vec4(-1.07271, 0.46135, 0.64868, -1.15101)
    ) * h1_3 + vec4(0.00150, 0.21431, -0.25178, -0.21174), vec4(0.0));
    let h2_2 = max(mat4x4<f32>(
        vec4(0.04342, 0.50921, -0.05405, -0.43471),
        vec4(-0.60579, 0.06640, -0.57198, 0.21799),
        vec4(-1.27555, 0.20524, 0.46951, 0.23711),
        vec4(0.20324, -0.42893, 2.02752, 0.58113)
    ) * h1_0 + mat4x4<f32>(
        vec4(0.60940, -0.09688, -0.42498, -0.22564),
        vec4(0.14459, -0.16113, 0.26869, 0.18062),
        vec4(0.20602, -1.04571, -0.07987, 0.82333),
        vec4(-0.02066, 0.62861, -0.17005, -0.06162)
    ) * h1_1 + mat4x4<f32>(
        vec4(0.26951, -0.24838, -0.01987, -0.06317),
        vec4(-0.07082, -0.02297, 0.40146, -0.19192),
        vec4(1.05375, 0.55377, 0.20406, -0.60289),
        vec4(-0.45850, 0.70103, 0.01511, -0.33928)
    ) * h1_2 + mat4x4<f32>(
        vec4(0.55033, 0.70177, 1.13784, -0.61443),
        vec4(0.44191, 0.59388, 0.47686, -0.48443),
        vec4(-0.29755, -0.57250, -0.02568, 0.44983),
        vec4(0.11263, -0.01729, -0.03296, -0.83170)
    ) * h1_3 + vec4(-0.08405, 0.27064, -0.77930, -0.34979), vec4(0.0));
    let h2_3 = max(mat4x4<f32>(
        vec4(0.04480, 0.19838, -0.02631, 0.14767),
        vec4(-0.40620, 0.80286, -0.06870, 0.20630),
        vec4(-0.34802, 0.26876, 0.51585, -0.09479),
        vec4(-0.11635, 0.49981, 0.20396, 0.06840)
    ) * h1_0 + mat4x4<f32>(
        vec4(-0.27316, 0.17092, 0.78902, 0.13235),
        vec4(0.15084, -0.01985, 0.42756, 0.30814),
        vec4(0.84138, -0.00258, -0.19650, 0.33666),
        vec4(-0.19560, 0.18305, -0.46168, -0.23542)
    ) * h1_1 + mat4x4<f32>(
        vec4(0.17631, 0.30573, -0.19196, 0.14361),
        vec4(0.19575, -1.03070, -0.96747, -0.11138),
        vec4(-0.02801, -0.82218, 0.34550, -0.49684),
        vec4(-0.10253, -0.21347, -0.78618, -0.24630)
    ) * h1_2 + mat4x4<f32>(
        vec4(1.07272, 1.31468, 1.23214, 0.62916),
        vec4(0.26032, 0.63442, 0.09912, -0.23543),
        vec4(0.17584, 0.02514, 0.45159, 0.84484),
        vec4(0.08599, -0.14449, -1.83177, -1.45145)
    ) * h1_3 + vec4(-0.07596, -0.10378, -0.09696, -0.01666), vec4(0.0));
    let out_log = mat4x2<f32>(
        vec2(-0.29462, 0.10967),
        vec2(0.41714, 0.07637),
        vec2(-0.01911, -0.20494),
        vec2(0.08687, -0.19660)
    ) * h2_0 + mat4x2<f32>(
        vec2(-0.16344, -0.05295),
        vec2(-0.10234, -0.01147),
        vec2(0.23442, -0.02429),
        vec2(-0.12550, -0.41590)
    ) * h2_1 + mat4x2<f32>(
        vec2(0.27811, 0.02382),
        vec2(-0.00660, 0.16913),
        vec2(0.84043, -0.03012),
        vec2(-0.04555, 0.31900)
    ) * h2_2 + mat4x2<f32>(
        vec2(0.04791, 0.22158),
        vec2(-0.23242, -0.04916),
        vec2(-0.01499, -0.25143),
        vec2(0.07437, 0.32043)
    ) * h2_3 + vec2(0.13703, 0.02881);
    return max(exp(max(out_log, vec2(0.0))) - vec2(1.0), vec2(0.0)) * (1.0 / 6.0);
}

// Returns vec3(single_scatter_sun, multi_scatter_sun, total_sky_ambient) so the caller can
// apply physically grounded chromatic twilight separation between sunlit rims and deep interiors.
fn cloud_scattering(density: f32, depths: vec3<f32>, transmission: f32, cosine: f32,
    phase0: f32, bounced_light: f32, height: f32, storm_weight: f32,
    dim_profile: f32, local_precip: f32, local_ext: f32, layer: CloudLayerSettings) -> vec3<f32> {
    let extinction = max(local_ext, 1e-4);
    let absorb = clamp(max(local_precip * 0.72, rain_cloud() * 0.48), 0.0, 1.0);
    let albedo_s = mix(1.0, 0.82, absorb);
    // Pure water clouds (albedo ~ 0.99999) hold luminous cool silver-blue shadows on sunny days;
    // only heavy rain/storm precipitation cores drop toward brooding slate-gray.
    let base_ao = mix(mix(0.86, 0.46, max(storm_weight, local_precip * 0.85)), 1.14, smoothstep(0.0, 0.65, height));

    // Nubis3 dimensional-profile lighting + angle-aware powder/sugar contrast:
    let edge_depth = smoothstep(0.0, 0.35, dim_profile);
    let local_occ = 1.0 - exp(-density * 2.2);
    let dark_edge = mix(1.0 - 0.24 * local_occ * (1.0 - max(cosine, 0.0)), 1.0, edge_depth);
    let billow_relief = clamp(0.80 + 0.34 * smoothstep(0.16, 0.85, density / max(dim_profile, 0.14)), 0.80, 1.16);
    let inner_glow = mix(0.95, 1.18, smoothstep(0.15, 0.72, dim_profile)) * billow_relief;
    let anti_solar = 1.0 - smoothstep(0.25, 0.88, cosine);
    let powder = 1.0 - 0.56 * exp(-max(density * 6.0, 0.0) * (1.0 + 0.30 * extinction * depths.x));
    let powder_mod = mix(1.0, mix(0.86, 1.12, powder), anti_solar * (1.0 - 0.45 * storm_weight));

    if neural_clouds {
        let tau = extinction * depths;
        let vis1 = exp(-tau);
        let single_sun = (vis1.x * phase0 + vis1.z * INV_FOUR_PI * bounced_light) * powder_mod;
        let single_sky = vis1.y * INV_FOUR_PI * base_ao;
        let cos_ms = cosine * exp(-0.14 * tau.x);
        // Physical conservative diffusion decay (polynomial 1/(1+k*tau) in clear water clouds
        // vs exponential absorption only in rain/storm cores) prevents charcoal shadow crushing!
        let clear_diff = 1.0 / (1.0 + 0.022 * max(tau.x - 6.0, 0.0));
        let rain_diff = exp(-0.045 * max(tau.x - 8.0, 0.0));
        let deep_atten = mix(clear_diff, rain_diff, absorb);
        let multi = neural_cloud_multi_scatter(tau.x, tau.y, tau.z, cos_ms, density, height, dim_profile);
        // Conservative two-stream solar transmission through pure water clouds (albedo ~ 0.99999):
        // real fair-weather cumulus undersides glow luminous pearl/silver-grey instead of charcoal,
        // while rain & thunder cores (absorb -> 1, storm_weight -> 1) stay dark & brooding.
        let clear_water = (1.0 - absorb) * (1.0 - 0.78 * storm_weight);
        let base_diff_sun = clear_water * INV_FOUR_PI * (0.30 / (1.0 + 0.065 * tau.x)) * (0.52 + 0.48 * vis1.z);
        let multi_sun = multi.x * 1.14 * deep_atten * dark_edge
            + base_diff_sun
            + vis1.z * 0.50 * INV_FOUR_PI * bounced_light;
        // Luminous cool blue sky-hemisphere & underside multi-bounce fill on shadowed flanks.
        let underside_sky = vis1.z * INV_FOUR_PI * mix(0.66, 0.24, storm_weight) * billow_relief;
        let deep_sky_fill = INV_FOUR_PI * (0.28 * (1.0 - 0.68 * absorb)) * base_ao * billow_relief;
        let multi_sky = multi.y * 1.16 * base_ao * inner_glow * dark_edge + underside_sky + deep_sky_fill;
        let scatter_s1 = extinction * albedo_s;
        let scatter_ms = extinction * albedo_s * albedo_s;
        let norm = (1.0 - transmission) / extinction;
        return vec3(scatter_s1 * single_sun, scatter_ms * multi_sun, scatter_s1 * single_sky + scatter_ms * multi_sky) * norm;
    }

    // Wrenninge (Sony Pictures Imageworks, Oz 2013) 3-octave geometric-decay fallback.
    var w_albedo = albedo_s;
    var w_ext = extinction;
    var g_scale = 1.0;
    var phase = phase0;
    var sun_s1 = 0.0;
    var sun_ms = 0.0;
    var sky_sum = 0.0;
    for (var order = 0u; order < 3u; order += 1u) {
        let visibility = exp(-w_ext * depths);
        let energy_comp = select(1.0, 1.24, order == 2u);
        let s = w_albedo * extinction * energy_comp;
        let order_edge = select(1.0, dark_edge, order > 0u);
        let order_glow = select(1.0, inner_glow, order > 0u);
        let term = s * order_edge * powder_mod * (visibility.x * phase + visibility.z * INV_FOUR_PI * bounced_light);
        if order == 0u {
            sun_s1 += term;
        } else {
            sun_ms += term;
        }
        sky_sum += s * order_edge * order_glow * visibility.y * INV_FOUR_PI * base_ao;
        if order < 2u {
            w_albedo *= 0.55;
            w_ext *= 0.45;
            g_scale *= 0.75;
            phase = mix(INV_FOUR_PI, cloud_phase_multi(cosine, vec3(0.68, 0.25, 0.30) * g_scale), g_scale);
        }
    }
    return vec3(sun_s1, sun_ms, sky_sum) * ((1.0 - transmission) / extinction);
}

// Spectral-matched aerial perspective: adapts Rayleigh + Mie + Chappuis O3 extinction
// smoothly with solar elevation, humidity, and rain so distant clouds dissolve seamlessly
// into Proton's 8-Wavelength Spectral Hillaire horizon at noon, golden hour, and twilight.
fn cloud_aerial(color: vec3<f32>, transmittance: f32, ray: vec3<f32>, distance: f32, haze: vec3<f32>) -> vec3<f32> {
    let sun_y = frame.sun_direction.y;
    let twilight = smoothstep(-0.08, 0.04, sun_y) * (1.0 - smoothstep(0.06, 0.26, sun_y));
    let hum = clamp(cloud_weather().y, 0.0, 1.0);
    let scale = mix(1.45, 0.44, smoothstep(0.0, 0.45, abs(ray.y)));
    let rayleigh_beta = vec3(0.000105, 0.000215, 0.000415);
    let mie_beta = vec3(0.000045 + 0.000065 * hum + 0.000050 * twilight);
    // Subtle Chappuis ozone green-orange absorption near twilight horizons.
    let ozone_beta = vec3(0.000018, 0.000032, 0.000004) * twilight;
    let clear_beta = rayleigh_beta + mie_beta + ozone_beta;
    let rain_beta = vec3(0.00044);
    let r_fog = rain_fog();
    var air = exp(-distance * scale * mix(clear_beta, rain_beta, r_fog));
    air = mix(air, vec3(air.x), 0.78 * r_fog);
    let rain_sky = mix(haze, sky_ambient_irradiance() / TAU, r_fog * 0.92);
    return mix(rain_sky * (1.0 - transmittance), color, air);
}

fn nubis_surface_hit(aux_tex: texture_2d<f32>, wm_meta: vec4<f32>, ray: vec3<f32>,
    along: f32, layer: CloudLayerSettings, noise_jitter: f32) -> bool {
    let point = ray * along;
    let world = frame.camera_position + point;
    if !blocky_clouds {
        let radial_alt = cloud_radial_height(world.y, point.xz);
        let w = sample_weather_map(aux_tex, wm_meta, world.xz);
        let prof = nubis_dimensional_profile_weather(world, radial_alt, w);
        if prof.x <= 0.001 {
            return false;
        }
        return nubis_uprez_density_weather_stoch(world, radial_alt, prof.x, prof.y, prof.z, w, along, noise_jitter) > 0.001;
    }
    return blocky_density(world, layer.kind) > 0.001;
}

fn nubis_layer_march(aux_tex: texture_2d<f32>, ray: vec3<f32>, limit: f32, steps_top: u32, jitter: f32,
    noise_jitter: f32, layer: CloudLayerSettings, sun: vec3<f32>, ambient: vec3<f32>, haze: vec3<f32>,
    terrain_clipped: bool, fast_terrain: bool) -> CloudResult {
    let interval_limit = select(limit, max(limit, 12000.0), terrain_clipped);
    var shell_full = cloud_shell_full(ray, interval_limit, layer.bounds);
    if blocky_clouds {
        let slab = cloud_slab(ray, interval_limit, layer.bounds.x, layer.bounds.y);
        shell_full = vec4(slab.x, slab.y, 0.0, 0.0);
    }
    let start = max(shell_full.x, 0.0);
    let raw_end = min(limit, shell_full.y);
    let gap_start = max(start, shell_full.z);
    let gap_end = max(gap_start, shell_full.w);
    let has_gap = (gap_end > gap_start + 1e-3) && (raw_end > gap_end);
    let gap_len = select(0.0, gap_end - gap_start, has_gap);
    let near_len = select(max(0.0, raw_end - start), max(0.0, gap_start - start), has_gap);
    let far_len = select(0.0, max(0.0, raw_end - gap_end), has_gap);
    const MAX_CLOUD_TRAVEL: f32 = 2800.0;
    let cloud_travel = min(MAX_CLOUD_TRAVEL, near_len + far_len);
    if cloud_travel <= 0.0 {
        return clear_cloud();
    }
    let travel = select(cloud_travel, (gap_end - start) + max(0.0, cloud_travel - near_len), has_gap && cloud_travel > near_len);
    let sample_count = mix(1.85 * f32(steps_top), 1.30 * f32(steps_top), abs(ray.y));
    let max_steps = u32(ceil(sample_count)) + 20u;
    var grid_travel = cloud_travel;
    if terrain_clipped {
        let full_near = select(max(0.0, shell_full.y - start), max(0.0, gap_start - start), has_gap);
        let full_far = select(0.0, max(0.0, shell_full.y - gap_end), has_gap);
        grid_travel = min(MAX_CLOUD_TRAVEL, full_near + full_far);
    }
    let base_step = max(grid_travel / max(sample_count, 1.0), 1.0);
    let near_scale = mix(1.0, 0.42, smoothstep(550.0, 2200.0, grid_travel));
    let far_scale = 1.55;
    let inv_grid_travel = 1.0 / max(grid_travel, 1.0);
    let thickness = layer.bounds.y - layer.bounds.x;
    let inv_thickness = 1.0 / thickness;
    let light = frame.light_direction;
    let cosine = clamp(dot(ray, light), -1.0, 1.0);

    let r_cloud = rain_cloud();
    let r_light = rain_light();
    let droplet_d = mix(9.5, 20.0, clamp(r_cloud * 0.75 + layer.stratus * 0.35, 0.0, 1.0));
    let phase0 = cloud_phase_mie(cosine, droplet_d);
    let gnd_alb = regional_ground_albedo();
    let gnd_luma = dot(gnd_alb, frame.luminance);
    let bounced = mix(0.28, 1.15, clamp(gnd_luma * 1.35, 0.0, 1.0)) * max(0.0, light.y) / PI;
    let storm_weight = clamp(layer.stratus * 0.55 + r_cloud * 0.65 + effective_thunder() * 0.35, 0.0, 1.0);

    // Per-altitude curved-Earth sunset alpenglow endpoints & localized 3D lightning source.
    let sun_bot = cloud_altitude_sun(sun, layer.bounds.x + 35.0);
    let sun_top = cloud_altitude_sun(sun, layer.bounds.y - 45.0);
    let twilight_chroma = smoothstep(-0.08, 0.02, frame.sun_direction.y)
        * (1.0 - smoothstep(0.06, 0.24, frame.sun_direction.y)) * (1.0 - 0.80 * r_light);
    let flash_val = storm_flash();
    let bolt_pos = storm_flash_pos();

    let nvdf_meta = nvdf_read_meta(aux_tex);
    let wm_meta = weather_map_read_meta(aux_tex);
    let has_nvdf = nvdf_meta.w > 0.5;
    let anchor = nvdf_meta.xy;

    // Nubis3 3-band environmental ambient gradient (computed once per ray from sky_lighting):
    let amb_luma = max(dot(ambient, frame.luminance), 1e-4);
    let sky_zen = atmosphere(vec3(0.0, 1.0, 0.0));
    let zen_luma = dot(sky_zen, frame.luminance);
    let haze_luma = dot(haze, frame.luminance);
    let zen_ok = smoothstep(0.001, 0.012, zen_luma);
    let haze_ok = smoothstep(0.001, 0.012, haze_luma);
    let zen_scale = clamp(amb_luma / max(zen_luma, 1e-3), 0.0, 4.0);
    let haze_scale = clamp(amb_luma / max(haze_luma, 1e-3), 0.0, 4.0);
    let amb_top = mix(ambient, sky_zen * zen_scale, 0.55 * zen_ok) * vec3(0.95, 1.00, 1.08);
    let amb_mid = mix(ambient, haze * haze_scale, 0.42 * haze_ok);
    let gnd_chroma = clamp(gnd_alb / max(gnd_luma, 0.05), vec3(0.55), vec3(1.45));
    let gnd_tint = mix(vec3(0.88, 0.90, 0.84), gnd_chroma, 0.35);
    let amb_bot = ambient * (gnd_tint * mix(0.92, 1.18, clamp(gnd_luma, 0.0, 1.0)))
        + sun_bot * (gnd_alb * (0.32 * max(light.y, 0.0)));

    var result = CloudResult(vec3(0.0), 1.0, 0.0, layer.kind);
    var weight_sum = 0.0;
    var energy_sun = vec3(0.0);
    var energy_amb = vec3(0.0);
    const MIN_TRANSMITTANCE: f32 = 0.08;

    var hit_surface = false;
    var jumped_gap = false;
    var refine_steps = 0u;
    var surface_refines = 4u;
    var prev_empty_t = 0.0;
    var t = 0.0;
    const MAX_RAY_STEPS: u32 = 80u;
    for (var i = 0u; i < MAX_RAY_STEPS; i += 1u) {
        if i >= max_steps || t >= travel || result.transmittance <= MIN_TRANSMITTANCE {
            break;
        }
        if has_gap && !jumped_gap && (start + t) >= gap_start {
            jumped_gap = true;
            t = gap_end - start;
            prev_empty_t = t;
            hit_surface = false;
            refine_steps = 0u;
            continue;
        }
        let cloud_t = select(t, max(0.0, t - gap_len), jumped_gap);
        let frac_t = clamp(cloud_t * inv_grid_travel, 0.0, 1.0);
        let step_size = base_step * mix(near_scale, far_scale, frac_t);
        let refine_cap = 7.0;
        let interior_cap = 11.5;
        let cloud_step = select(min(step_size, interior_cap), min(step_size * 0.42, refine_cap), refine_steps > 0u);
        let active_step = select(step_size, cloud_step, hit_surface && !fast_terrain);
        var seg_limit = travel - t;
        if has_gap && !jumped_gap {
            seg_limit = min(seg_limit, max(0.0, gap_start - (start + t)));
        }
        var segment = min(active_step, seg_limit);
        if segment <= 1e-4 {
            break;
        }
        let sample_t = t + jitter * segment;
        let along = start + sample_t;
        let point = ray * along;
        let world = frame.camera_position + point;
        let dist_fade = 1.0 - smoothstep(0.92, 1.0, (cloud_t + jitter * segment) * (1.0 / MAX_CLOUD_TRAVEL));

        var density = 0.0;
        var dim_profile = 0.5;
        var local_h = 0.5;
        var nvdf_sun_vis = -1.0;
        var local_precip = rain_cloud() * 0.5;
        var local_ext = layer.extinction;
        var local_storm = storm_weight;

        let step_noise_j = fract(noise_jitter + f32(i) * 0.61803399);
        var radial_alt = world.y;
        if !blocky_clouds {
            radial_alt = cloud_radial_height(world.y, point.xz);
            let nvdf_pos = vec3(world.x, radial_alt, world.z);
            if has_nvdf && nvdf_in_bounds(nvdf_pos, anchor) {
                let nvdf = nvdf_sample_trilinear(aux_tex, nvdf_pos, anchor);
                if nvdf.r <= 0.002 {
                    if refine_steps > 0u {
                        prev_empty_t = sample_t;
                        t += segment;
                        refine_steps -= 1u;
                        continue;
                    }
                    // Jump-Flooding exact Euclidean 3D SDF empty-space leapfrog (0.85x safe stride).
                    // Respect small SDF distances near cloud crowns instead of clamping up to 45 m!
                    let adv = clamp(nvdf.b * 0.85, min(segment, 14.0), step_size * 6.0);
                    hit_surface = false;
                    prev_empty_t = min(t + adv, sample_t + nvdf.b * 0.65);
                    t += adv;
                    continue;
                }
                let w = sample_weather_map(aux_tex, wm_meta, world.xz);
                let prof = nubis_dimensional_profile_weather(world, radial_alt, w);
                dim_profile = prof.x;
                local_h = prof.z;
                if dim_profile <= 0.001 {
                    prev_empty_t = sample_t;
                    // Inside an occupied NVDF voxel on non-horizon rays, cap search stride to 22 m
                    // so rays catch protruding cauliflower puffs without exhausting max_steps on far horizons.
                    t += select(segment, min(segment, 22.0), abs(ray.y) > 0.08 && cloud_t < 1100.0);
                    if refine_steps > 0u {
                        refine_steps -= 1u;
                    } else {
                        hit_surface = false;
                    }
                    continue;
                }
                nvdf_sun_vis = nvdf.a;
                let is_mid_elev = smoothstep(418.0, 442.0, radial_alt) * (1.0 - smoothstep(0.62, 0.80, w.b));
                local_precip = w.g * (1.0 - 0.85 * is_mid_elev);
                local_ext = mix(layer.extinction * (1.0 + 0.24 * local_precip), 0.048, is_mid_elev * 0.94);
                local_storm = clamp(max(storm_weight, local_precip * 0.85 + smoothstep(0.78, 0.96, w.b) * 0.30) * (1.0 - 0.60 * is_mid_elev), 0.0, 1.0);
                density = nubis_uprez_density_weather_stoch(world, radial_alt, dim_profile, prof.y, local_h, w, along, step_noise_j) * dist_fade;
            } else {
                let w = sample_weather_map(aux_tex, wm_meta, world.xz);
                let prof = nubis_dimensional_profile_weather(world, radial_alt, w);
                dim_profile = prof.x;
                local_h = prof.z;
                if dim_profile <= 0.001 {
                    prev_empty_t = sample_t;
                    t += segment;
                    if refine_steps > 0u {
                        refine_steps -= 1u;
                    } else {
                        hit_surface = false;
                    }
                    continue;
                }
                let is_mid_elev = smoothstep(418.0, 442.0, radial_alt) * (1.0 - smoothstep(0.62, 0.80, w.b));
                local_precip = w.g * (1.0 - 0.85 * is_mid_elev);
                local_ext = mix(layer.extinction * (1.0 + 0.24 * local_precip), 0.048, is_mid_elev * 0.94);
                local_storm = clamp(max(storm_weight, local_precip * 0.85 + smoothstep(0.78, 0.96, w.b) * 0.30) * (1.0 - 0.60 * is_mid_elev), 0.0, 1.0);
                density = nubis_uprez_density_weather_stoch(world, radial_alt, dim_profile, prof.y, local_h, w, along, step_noise_j) * dist_fade;
            }
        } else {
            density = blocky_density(world, layer.kind) * dist_fade;
            dim_profile = clamp(density * 1.5, 0.0, 1.0);
            local_h = clamp((world.y - layer.bounds.x) * inv_thickness, 0.0, 1.0);
        }

        if density > 0.001 {
            if !hit_surface && !fast_terrain {
                let hit_span = sample_t - prev_empty_t;
                if surface_refines > 0u && hit_span > 14.0 {
                    var lo = prev_empty_t;
                    var hi = sample_t;
                    for (var b = 0u; b < 3u; b += 1u) {
                        let mid = 0.5 * (lo + hi);
                        if nubis_surface_hit(aux_tex, wm_meta, ray, start + mid, layer, step_noise_j) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    hit_surface = true;
                    refine_steps = 8u;
                    surface_refines -= 1u;
                    // Pull back half a refine step so STBN blue-noise jitter stays continuous
                    // across the entry boundary (prevents concentric onion-skin contour rings!).
                    let safe_entry = max(prev_empty_t, lo - 4.0);
                    t = safe_entry;
                    prev_empty_t = safe_entry;
                    continue;
                }
                hit_surface = true;
                refine_steps = 6u;
                segment = min(segment, min(step_size * 0.42, refine_cap));
            }
            let transmission = exp(-density * segment * local_ext);
            let light_dither = fract(jitter + f32(i) * 0.381966);
            let global_h = clamp((radial_alt - layer.bounds.x) * inv_thickness, 0.0, 1.0);
            let height = local_h;
            let ambient_thick = 155.0;

            let dp_ambient = sqrt(clamp(1.0 - dim_profile, 0.0, 1.0));

            var light_depth = 0.0;
            var sky_depth = (1.0 - height) * dim_profile * ambient_thick * 0.46;
            if !blocky_clouds {
                var macro_tau = nvdf_sun_vis;
                if nvdf_sun_vis < 0.0 {
                    macro_tau = layer_optical_depth(aux_tex, wm_meta, point, light, ambient_thick, layer, select(4u, 2u, fast_terrain), light_dither);
                }
                let relief_n = clamp((density / max(dim_profile, 0.14)) - 0.50, -0.50, 0.65);
                let billow_w = select(smoothstep(0.16, 0.44, result.transmittance), 0.0, fast_terrain);
                // RDR2 / Nubis directional 3D cauliflower self-shadowing matched to macro+mid lobes:
                // bright sunlit cotton crests with soft shadowed clefts (no golf-ball dimpling).
                var dir_puff_tau = dim_profile * relief_n * (3.8 * billow_w);
                if billow_w > 0.05 && local_ext > 0.08 {
                    let drift_s = cloud_drift(frame.time, 0u);
                    let sun_p = vec3(world.x + drift_s.x, radial_alt - frame.time * 0.1375, world.z + drift_s.y) + light * 22.0;
                    let n_sun_a = cloud_noise4(sun_p * 0.0033);
                    let n_sun_b = cloud_noise4(sun_p * 0.0092);
                    let sun_lobe = 0.60 * (0.56 * n_sun_a.r + 0.44 * n_sun_a.g)
                        + 0.40 * (0.40 * n_sun_b.r + 0.60 * n_sun_b.g);
                    let dir_occ = clamp((sun_lobe - 0.36) * 2.1, 0.0, 1.0);
                    dir_puff_tau = (dir_occ * 7.8 * dim_profile + relief_n * 2.2 * dim_profile) * billow_w;
                }
                light_depth = max(macro_tau * 0.66 + dim_profile * 2.4 + dir_puff_tau, 0.0);
                sky_depth *= clamp(1.0 + relief_n * (0.28 * billow_w), 0.76, 1.28);
            } else {
                light_depth = layer_optical_depth(aux_tex, wm_meta, point, light, min(thickness, 155.0), layer, 2u, light_dither);
            }

            let ground_depth = mix(density, 1.0, max(0.0, height * 2.0 - 1.0)) * height * ambient_thick;
            let sc_step = cloud_scattering(
                density, vec3(light_depth, sky_depth, ground_depth),
                transmission, cosine, phase0, bounced, height, local_storm, dim_profile,
                local_precip, local_ext, layer,
            );
            let step_sun = mix(sun_bot, sun_top, smoothstep(0.10, 0.85, global_h));
            // Chromatic twilight separation: outer single-scattered rims glow warm golden-apricot
            // while deep multi-scattered cloud interiors shift richer amber-coral against cool bases.
            let step_sun_ms = step_sun * mix(vec3(1.0), vec3(1.14, 0.84, 0.68), twilight_chroma * 0.75);
            let amb_tint = mix(mix(amb_bot, amb_mid, smoothstep(0.0, 0.45, height)), amb_top, smoothstep(0.38, 0.92, height));
            energy_sun += result.transmittance * (sc_step.x * step_sun + sc_step.y * step_sun_ms);
            energy_amb += result.transmittance * sc_step.z * amb_tint * mix(0.62, 1.22, dp_ambient);

            // Nubis3 localized 3D in-cloud volumetric sheet lightning (zero cost when idle):
            // illuminates the interior of the active thunderhead around bolt_pos via isotropic deep scatter.
            if flash_val > 0.001 {
                let d_bolt = length(world - bolt_pos);
                let bolt_atten = 1.0 / (1.0 + (d_bolt * d_bolt) * (1.0 / (420.0 * 420.0)))
                    + 1.35 * exp(-d_bolt * (1.0 / 185.0));
                let bolt_scatter = exp(-d_bolt * density * 0.0032) * (0.35 + 0.65 * dim_profile) * (1.0 - transmission);
                let bolt_core = exp(-d_bolt * (1.0 / 340.0));
                let bolt_rgb = mix(vec3(0.30, 0.48, 1.00), vec3(0.86, 0.95, 1.00), bolt_core);
                energy_amb += result.transmittance * bolt_rgb * (flash_val * bolt_atten * bolt_scatter * 5.2);
            }

            let visible_opacity = result.transmittance * (1.0 - transmission);
            result.distance += along * visible_opacity;
            weight_sum += visible_opacity;
            result.transmittance *= transmission;
            if refine_steps > 0u {
                refine_steps -= 1u;
            }
        } else {
            prev_empty_t = sample_t;
            if refine_steps > 0u {
                refine_steps -= 1u;
            } else {
                hit_surface = false;
            }
        }
        t += segment;
    }

    if weight_sum <= 0.0 {
        return clear_cloud();
    }
    result.transmittance = cloud_linear(MIN_TRANSMITTANCE, 1.0, result.transmittance);
    result.distance /= weight_sum;

    // RDR2 warm sunset/sunrise cloud under-lighting (locked to sun_direction).
    let sun_y = frame.sun_direction.y;
    let sun_cos = clamp(dot(ray, frame.sun_direction), -1.0, 1.0);
    let sunset_band = smoothstep(-0.09, 0.04, sun_y) * (1.0 - smoothstep(0.06, 0.24, sun_y))
        * (1.0 - 0.85 * rain_light()) * (1.0 - 0.55 * layer.stratus);
    let sc_h = max(sun_cos * 0.5 + 0.5, 0.0);
    let under_lit = vec3(1.18, 0.56, 0.34) * (sunset_band * (0.20 + 0.45 * (sc_h * sc_h))
        * (1.0 - result.transmittance) * 0.28);
    result.color = cloud_aerial(energy_sun + energy_amb + under_lit,
        result.transmittance, ray, result.distance, haze);
    return result;
}

fn cloud_curl(coord: vec2<f32>) -> vec2<f32> {
    let broad = cloud_noise(coord).yz;
    let medium = cloud_noise(2.0 * coord).yz;
    let fine = cloud_noise(4.0 * coord).yz;
    let gradient = 0.5 * broad + 0.25 * medium + 0.125 * fine;
    return vec2(gradient.y, -gradient.x);
}

// Upper-tropospheric jet-stream coordinates (u = along wind, v = across wind) with a
// bounded additive Rossby wave arc (constant basis vectors -> bounded Jacobian everywhere,
// never folding coordinates far from world origin (0, 0) or after long frame.time).
fn cirrus_jet_coords(world: vec2<f32>, flow: vec2<f32>, cross_v: vec2<f32>) -> vec2<f32> {
    let u = dot(world, flow);
    let v_raw = dot(world, cross_v);
    let rossby_shift = 620.0 * sin(u * 0.00011) + 280.0 * cos(u * 0.00017 + 0.9);
    return vec2(u, v_raw + rossby_shift);
}

// Scientifically grounded 3-species cirrus density at normalized shell height h in [0, 1]:
//  1) Cirrus fibratus / uncinus (wind-sheared ice-crystal fallstreaks + generating heads)
//  2) Cirrocumulus undulatus (high-altitude Kelvin-Helmholtz gravity-wave mackerel ripples)
//  3) Cirrostratus nebulosus (optically thin halo-bearing high-altitude ice veil)
// Returns vec3(total_density, fibratus_head_weight, crystal_halo_weight).
fn cirrus_slice_density(world_xz: vec2<f32>, h: f32, cirrus: f32, patches: f32, veil: f32, fine_lod: f32) -> vec3<f32> {
    if cirrus <= 0.002 && patches <= 0.02 && veil <= 0.002 {
        return vec3(0.0);
    }
    let drift = cloud_drift(frame.time, 3u);
    let flow = normalize(cloud_drift(1.0, 3u) + vec2(0.01, 0.004));
    let cross_v = vec2(-flow.y, flow.x);

    // Vertical wind-shear fallstreak curvature (Cirrus uncinus "mare's tails"):
    // Ice crystals nucleate in upper generating heads (h ~ 0.85) and trail downwind
    // along a curved trajectory as they fall through vertical wind shear.
    let fall = clamp(1.0 - h, 0.0, 1.0);
    let shear_shift = -flow * (210.0 * pow(fall, 1.35)) + cross_v * (42.0 * pow(fall, 1.85));
    let p = world_xz + drift + shear_shift;

    // Transform into jet-stream aligned coordinates with bounded additive Rossby arc.
    let uv_jet = cirrus_jet_coords(p, flow, cross_v);
    let u = uv_jet.x;
    let v = uv_jet.y;

    // Broad synoptic moisture corridors (smooth, organic envelopes with zero stepped borders).
    let warp_n = weather_map_noise(vec2(u * 0.000028, v * 0.000055)).rg * 2.0 - 1.0;
    let env_u = u * 0.000018 + warp_n.x * 0.14;
    let env_v = v * 0.000052 + warp_n.y * 0.14;
    let macro_band = 0.62 * weather_map_noise(vec2(env_u, env_v)).r
        + 0.38 * weather_map_noise(vec2(env_u * 2.3 + 0.17, env_v * 2.1 - 0.11)).r;
    let synoptic = smoothstep(clamp(0.64 - 0.52 * cirrus, 0.16, 0.68), 0.90, macro_band)
        * smoothstep(0.0, 0.08, cirrus);

    // Quick clear-sky early-out when neither cirrus bands, cirrocumulus, nor veil are present.
    // Cirrostratus nebulosus forms in synoptic humid sheets rather than blanketing clear blue sky.
    let veil_raw = veil * smoothstep(0.48, 0.90, macro_band * 0.82 + 0.18 * warp_n.x + 0.08);
    if synoptic <= 0.002 && patches <= 0.02 && veil_raw <= 0.004 {
        return vec3(0.0);
    }

    // Organic upper-troposphere curl bending (wind-swept silk plumes, never straight ruler scratches).
    let curl = cloud_curl(vec2(u * 0.00014, v * 0.00026));
    let fu = u + curl.x * 230.0;
    let fv = v + curl.y * 175.0;

    // 1) Cirrus fibratus & uncinus: organic ~3.5:1 curved mare's-tail silk plumes.
    var fibratus = 0.0;
    var head_w = 0.0;
    if synoptic > 0.002 {
        let s1 = weather_map_noise(vec2(fu * 0.00011, fv * 0.00040)).r;
        let s2 = weather_map_noise(vec2(fu * 0.00026 + 0.31, fv * 0.00095 + s1 * 0.24)).r;
        var strands = 0.54 * s1 + 0.46 * s2;
        if fine_lod > 0.05 {
            let s3 = weather_map_noise(vec2(fu * 0.00048 - 0.19, fv * 0.00145 + s2 * 0.22)).g;
            let s4 = weather_map_noise(vec2(fu * 0.00090 + 0.43, fv * 0.00255)).r;
            let silky = smoothstep(0.12, 0.92, 0.56 * s3 + 0.44 * s4);
            strands = mix(strands, strands * (0.58 + 0.68 * silky), fine_lod * 0.62);
        }
        // Upper generating cells (cirrus uncinus heads): denser, tighter tufts near h = 0.84.
        let head_noise = weather_map_noise(vec2(fu * 0.00032, fv * 0.00056) + curl * 0.025).a;
        let head_profile = smoothstep(0.46, 0.88, h);
        let head = smoothstep(0.46, 0.84, head_noise) * head_profile;
        // Lower fallstreak feathering: strands thin gracefully into wispy tails toward base.
        let streak_profile = smoothstep(0.0, 0.30, h) * (1.0 - 0.30 * smoothstep(0.76, 1.0, h));
        let fiber_core = smoothstep(0.28, 0.84, strands) * streak_profile;
        let shaped = pow(synoptic, 1.25) * (fiber_core * 1.18 + head * 0.85);
        fibratus = shaped * (0.72 + 0.62 * cirrus);
        head_w = head * synoptic;
    }

    // 2) Cirrocumulus undulatus: delicate gravity-wave "mackerel sky" rippled wavelets.
    var mackerel = 0.0;
    if patches > 0.02 {
        let cc_env = weather_map_noise(vec2(u * 0.000034 + 0.27, v * 0.000046 - 0.19)).a;
        let cc_mask = smoothstep(clamp(0.74 - 0.46 * patches, 0.24, 0.82), 0.94, cc_env);
        if cc_mask > 0.002 {
            // Kelvin-Helmholtz wave crests perpendicular to upper-level wind shear.
            let wave_phase = u * 0.0125 + warp_n.x * 3.2 + curl.y * 1.6;
            let kh_wave = 0.5 + 0.5 * sin(wave_phase);
            let cell_a = weather_map_noise(vec2(fu * 0.00088, fv * 0.00098)).a;
            let cell_b = weather_map_noise(vec2(fu * 0.0025, fv * 0.0028)).g;
            let puffs = smoothstep(0.32, 0.80, cell_a * (0.58 + 0.58 * kh_wave) - 0.26 * cell_b * fine_lod);
            let cc_vert = smoothstep(0.30, 0.62, h) * smoothstep(1.0, 0.82, h);
            mackerel = cc_mask * puffs * puffs * cc_vert * (0.78 * patches);
        }
    }

    // 3) Cirrostratus nebulosus: synoptic translucent high-altitude ice sheet (ideal 22-deg halo host).
    let veil_vert = smoothstep(0.05, 0.40, h) * smoothstep(1.0, 0.68, h);
    let cirrostratus = veil_raw * veil_vert * 0.085;

    let total = fibratus + mackerel + cirrostratus;
    // Randomly oriented hexagonal columns/plates in cirrostratus & smooth fibratus produce
    // crisp 22-degree ice halos; turbulent cirrocumulus droplets/aggregates produce less.
    let halo_weight = clamp((cirrostratus * 2.8 + fibratus * 0.85) / max(total, 1e-4), 0.0, 1.0);
    return vec3(total, head_w, halo_weight);
}

// Physically based spectral RGB phase function for hexagonal ice crystals (columns & plates,
// refractive index n_R = 1.3078, n_G = 1.3110, n_B = 1.3157):
//  - Strong diffraction forward peak + smooth ice-facet side/backscatter continuum
//  - Chromatic 22-degree minimum-deviation halo (sharp red inner rim, soft cool outer wash)
//  - Subtle parhelia (sun dogs) on horizontally oriented ice plates at low-to-mid solar elevation
fn cirrus_ice_phase(cosine: f32, ray: vec3<f32>, halo_purity: f32) -> vec3<f32> {
    // Yang/Baum hexagonal ice-crystal phase continuum (strong forward diffraction + bright side scatter).
    let p_fwd = hg_phase(cosine, 0.85);
    let p_mid = hg_phase(cosine, 0.46);
    let p_back = hg_phase(cosine, -0.32);
    let continuum = vec3(0.54 * p_fwd + 0.30 * p_mid + 0.16 * p_back);

    if halo_purity <= 0.005 || frame.sun_direction.y < -0.02 {
        return continuum;
    }

    // Exact minimum deviation through 60-degree hexagonal ice prism faces (radians):
    // theta_min = 2 * asin(n * 0.5) - pi/3 -> R: 21.66 deg, G: 21.84 deg, B: 22.12 deg.
    let theta = acos(clamp(cosine, -1.0, 1.0));
    let theta_min = vec3(0.3780, 0.3812, 0.3861);
    let d_ang = theta - theta_min;
    // Physically asymmetric halo: sharp dark inner cutoff (no rays < theta_min), softer outer tail.
    let inv_w = select(vec3(1.0 / 0.030), vec3(1.0 / 0.0072), d_ang < vec3(0.0));
    let x = d_ang * inv_w;
    let halo22 = exp(-0.5 * x * x) * vec3(1.12, 1.00, 0.90);

    // Subtle Parhelia (Sun Dogs): horizontally oriented hexagonal plates refract light along the
    // parhelic circle (ray.y ~ sun.y) slightly outside 22 degrees as solar elevation increases.
    let sun_el = max(frame.sun_direction.y, 0.0);
    let parhelion_el = smoothstep(0.01, 0.10, sun_el) * (1.0 - smoothstep(0.42, 0.68, sun_el));
    let el_d = (ray.y - frame.sun_direction.y) * (1.0 / 0.026);
    let el_band = exp(-(el_d * el_d));
    let dog_shift = 0.14 * sun_el * sun_el;
    let d_dog = theta - (theta_min + vec3(dog_shift));
    let dog_inv_w = select(vec3(1.0 / 0.026), vec3(1.0 / 0.0075), d_dog < vec3(0.0));
    let xd = d_dog * dog_inv_w;
    let sundog = exp(-0.5 * xd * xd) * el_band * parhelion_el * vec3(1.25, 1.02, 0.84);

    let sun_ok = smoothstep(-0.02, 0.08, frame.sun_direction.y) * (1.0 - 0.85 * rain_light());
    return continuum + (halo22 * 0.24 + sundog * 0.34) * (halo_purity * sun_ok);
}

fn cirrus_weather_params() -> vec3<f32> {
    let humidity = cloud_weather().y;
    let temperature = cloud_weather().x;
    let cover_scale = cloud_cover / 0.55;
    let dry_rh = humidity + max(cloud_cover - 0.55, 0.0) * 0.25;
    let clear_gate = smoothstep(0.24, 0.38, dry_rh) * (1.0 - 0.88 * rain_cloud()) * (1.0 - 0.70 * effective_thunder());
    let cirrus = cover_scale * 0.44 * (0.62 - 0.38 * cloud_square(cloud_linear(0.5, 0.9, temperature))
        + 0.38 * (1.0 - cloud_linear(0.0, 0.2, temperature))) * (1.0 - 0.42 * cloud_linear(0.5, 0.78, humidity)) * clear_gate;
    let patches = 0.78 * cover_scale * clear_gate * ease_out((1.0 - 0.3 * cloud_linear(0.5, 1.0, temperature))
        * (0.5 + 0.5 * cloud_linear(0.4, 1.0, humidity)) * pow(weather_wind(), 1.35));
    let veil = cover_scale * clamp((0.06 + 0.62 * smoothstep(0.44, 0.92, humidity)) * clear_gate, 0.0, 1.0);
    return vec3(cirrus, patches, veil);
}

fn cloud_sheet(aux_tex: texture_2d<f32>, ray: vec3<f32>, distance: f32, ambient: vec3<f32>, sun: vec3<f32>, haze: vec3<f32>) -> CloudResult {
    let interval = cloud_shell(ray, max(distance, 12000.0), vec2(CIRRUS_BASE, CIRRUS_TOP));
    let visible = min(distance, interval.y) - interval.x;
    if visible <= 0.0 {
        return clear_cloud();
    }
    let span = max(interval.y - interval.x, 1.0);
    let vis_ratio = clamp(visible / span, 0.0, 1.0);
    let path_len = min(420.0, span) * vis_ratio;
    let wp = cirrus_weather_params();
    let wm_meta = weather_map_read_meta(aux_tex);
    let wind_dir = normalize(cloud_drift(1.0, 0u) + vec2(0.001, 0.0));

    // 3-stratum volumetric ice-crystal march (bottom virga tails, mid fallstreaks, top generating heads)
    // ordered front-to-back relative to camera altitude for true 3D fallstreak parallax & self-shadowing.
    let from_above = frame.camera_position.y > 0.5 * (CIRRUS_BASE + CIRRUS_TOP);
    let heights = array<f32, 3>(0.18, 0.50, 0.84);
    let seg_len = path_len * (1.0 / 3.0);
    let light = frame.light_direction;
    let cosine = clamp(dot(ray, light), -1.0, 1.0);
    let sun_horiz = light.xz / max(abs(light.y), 0.16);

    // High-altitude Earth-curvature twilight alpenglow (9-12 km ice crystals stay bathed in
    // warm amber/coral/magenta sunlight after lower clouds drop into Earth's shadow).
    let sun_y = frame.sun_direction.y;
    let golden = smoothstep(-0.08, 0.02, sun_y) * (1.0 - smoothstep(0.05, 0.22, sun_y)) * (1.0 - 0.85 * rain_light());
    let afterglow = smoothstep(-0.085, -0.02, sun_y) * (1.0 - smoothstep(-0.01, 0.07, sun_y)) * (1.0 - 0.85 * rain_light());
    let cirrus_sun_tint = mix(vec3(1.0), vec3(1.24, 0.78, 0.54), golden * 0.65)
        + vec3(0.42, 0.14, 0.22) * (afterglow * 0.45);
    let cirrus_amb_tint = mix(vec3(0.94, 0.98, 1.06), vec3(0.74, 0.80, 1.18), golden * 0.45 + afterglow * 0.65);

    var trans = 1.0;
    var accum = vec3(0.0);
    var dist_sum = 0.0;
    var w_sum = 0.0;
    var tau_total = 0.0;

    for (var s = 0u; s < 3u; s += 1u) {
        let idx = select(s, 2u - s, from_above);
        let h = heights[idx];
        let along = mix(interval.x, interval.y, select(h, 1.0 - h, from_above));
        if along > distance {
            continue;
        }
        let world = frame.camera_position + ray * along;
        let horiz_d = length(world.xz - frame.camera_position.xz);
        let fine_lod = 1.0 - smoothstep(2200.0, 7500.0, horiz_d);

        // Downwind anvil blow-off feeds fibrous cirrus spissatus strands rather than raw blobs.
        var anvil_boost = 0.0;
        let wm_upwind = weather_map_sample_raw(aux_tex, wm_meta, world.xz - wind_dir * 380.0);
        if wm_upwind.x > 0.35 && wm_upwind.b > 0.80 {
            anvil_boost = smoothstep(0.80, 0.96, wm_upwind.b) * smoothstep(0.35, 0.75, wm_upwind.x) * 0.65;
        }
        let sample_v = cirrus_slice_density(world.xz, h, wp.x + anvil_boost, wp.y, wp.z, fine_lod);
        let dens = sample_v.x;
        if dens <= 0.0005 {
            continue;
        }

        let slice_tau = dens * seg_len * 0.0175;
        let slice_tr = exp(-slice_tau);
        tau_total += slice_tau;

        // Solar self-shadowing from upper generating heads onto lower sheared fallstreaks.
        var tau_sun = dens * (1.0 - h) * 1.4;
        if h < 0.80 {
            let shadow_xz = world.xz + clamp(sun_horiz * ((0.84 - h) * 150.0), vec2(-220.0), vec2(220.0));
            let upper_d = cirrus_slice_density(shadow_xz, min(h + 0.34, 0.92), wp.x, wp.y, wp.z, 0.0).x;
            tau_sun += upper_d * 2.2;
        }

        // Single-scatter hexagonal ice phase (halo peaks in optically thin ice, washes out in thick cores).
        let thin_halo_ok = exp(-tau_total * 1.35);
        let halo_purity = sample_v.z * thin_halo_ok;
        let ice_phase = cirrus_ice_phase(cosine, ray, halo_purity);

        // 1st-order directional ice refraction/diffraction + 2nd-order diffuse ice multiple scattering
        // (ice albedo ~ 0.99999 in visible wavelengths -> luminous pure ivory-white filaments).
        let direct_1 = ice_phase * exp(-1.55 * tau_sun) * 0.42;
        let direct_2 = vec3(0.068 * exp(-0.42 * tau_sun) * (0.75 + 0.35 * sample_v.y));
        let sky_occ = mix(0.68, 1.05, h) * (0.45 + 0.55 * exp(-1.1 * tau_sun));
        let scatter_rgb = sun * cirrus_sun_tint * (direct_1 + direct_2)
            + ambient * cirrus_amb_tint * (0.125 * sky_occ);

        let vis_w = trans * (1.0 - slice_tr);
        accum += scatter_rgb * vis_w;
        dist_sum += along * vis_w;
        w_sum += vis_w;
        trans *= slice_tr;
    }

    if w_sum <= 1e-5 {
        return clear_cloud();
    }
    let avg_dist = dist_sum / w_sum;
    return CloudResult(cloud_aerial(accum, trans, ray, avg_dist, haze), trans, avg_dist, 3u);
}

// Polar mesospheric noctilucent clouds (Type II gravity-wave bands & Type III herringbone billows)
// illuminated by the sub-horizon sun during nautical twilight (-16 deg to -3.5 deg solar elevation).
fn noctilucent_sheet(ray: vec3<f32>, distance: f32) -> CloudResult {
    let sun_dep = -frame.sun_direction.y;
    let twilight = smoothstep(0.05, 0.13, sun_dep) * (1.0 - smoothstep(0.18, 0.28, sun_dep)) * (1.0 - rain_cloud());
    if twilight < 0.001 || ray.y <= 0.015 || (frame.moon_phase & 1u) == 0u {
        return clear_cloud();
    }
    let along = (NOCTILUCENT_ALT - frame.camera_position.y) / ray.y;
    if along <= 0.0 || along >= distance {
        return clear_cloud();
    }
    let pos = (frame.camera_position + ray * along).xz;
    let drift = vec2(frame.time * 1.1, frame.time * 0.45);
    let p = pos + drift;

    // Intersecting mesospheric gravity-wave trains warped gently by synoptic shear.
    let macro_n = weather_map_noise(p * 0.000014 + vec2(0.21, -0.37)).rg;
    let warp = (macro_n - vec2(0.5)) * 1800.0;
    let q = p + warp;
    let primary_band = 0.5 + 0.5 * sin(dot(q, vec2(0.00052, 0.00024)) + macro_n.x * 3.4);
    let cross_billow = 0.5 + 0.5 * sin(dot(q, vec2(-0.00135, 0.00185)) + macro_n.y * 2.8);
    let fine_vein = weather_map_noise(vec2(dot(q, vec2(0.00018, 0.00009)), dot(q, vec2(-0.00045, 0.00072)))).a;

    let synoptic_gate = smoothstep(0.42, 0.84, macro_n.x * 0.65 + fine_vein * 0.35);
    let filaments = pow(primary_band * (0.48 + 0.52 * cross_billow), 2.6) * smoothstep(0.28, 0.86, fine_vein);
    // Brightest in the twilight arch toward the solar azimuth; fades softly near zenith/horizon.
    let sun_az = normalize(vec2(frame.sun_direction.x, frame.sun_direction.z) + vec2(1e-4, 0.0));
    let ray_az = normalize(ray.xz + vec2(1e-4, 0.0));
    let arch = smoothstep(-0.35, 0.75, dot(ray_az, sun_az));
    let elev_fade = smoothstep(0.015, 0.09, ray.y) * (1.0 - smoothstep(0.32, 0.65, ray.y));
    let opacity = synoptic_gate * filaments * twilight * arch * elev_fade * 0.28 * clamp(cloud_cover / 0.55, 0.25, 1.35);
    if opacity <= 1e-4 {
        return clear_cloud();
    }
    let ice_glow = mix(vec3(0.18, 0.42, 0.88), vec3(0.58, 0.82, 1.00), smoothstep(0.35, 0.90, primary_band));
    return CloudResult(ice_glow * opacity, exp(-opacity * 0.42), along, 4u);
}

fn blend_clouds(a: CloudResult, b: CloudResult) -> CloudResult {
    if a.transmittance >= 0.99999 { return b; }
    if b.transmittance >= 0.99999 { return a; }
    var near = a;
    var far = b;
    if b.distance < a.distance {
        near = b;
        far = a;
    }
    return CloudResult(near.color + near.transmittance * far.color,
        near.transmittance * far.transmittance, near.distance, near.layer);
}

fn clouds_low_active() -> bool {
    if !volumetric_clouds || cloud_cover <= 0.0 {
        return false;
    }
    if blocky_clouds || rain_cloud() > 0.001 || effective_thunder() > 0.001 {
        return true;
    }
    return cumulus_coverage_range(cumulus_stratus() * 0.55).y > 0.001
        || mid_coverage(mid_stratus()).y > 0.001;
}

fn clouds_any_active() -> bool {
    if !volumetric_clouds || cloud_cover <= 0.0 {
        return false;
    }
    if clouds_low_active() {
        return true;
    }
    let wp = cirrus_weather_params();
    return (wp.x + wp.y + wp.z) > 0.002;
}

fn cloud_layers_impl(aux_tex: texture_2d<f32>, ray: vec3<f32>, distance: f32, steps: u32,
    jitter: f32, noise_jitter: f32, terrain_clipped: bool, fast_terrain: bool) -> CloudResult {
    if !volumetric_clouds || cloud_cover <= 0.0 {
        return clear_cloud();
    }
    let sun = direct_atmosphere_light();
    // Keep only a faint residual sky-bounce ambient flash; localized 3D bolt glow is integrated in-volume.
    let ambient = sky_ambient_irradiance() + storm_flash() * vec3(0.05, 0.09, 0.17);
    let haze = atmosphere(ray);
    if blocky_clouds {
        let first = CloudLayerSettings(vec2(CLOUD_LAYER_HEIGHT - 8.0, CLOUD_LAYER_HEIGHT + 8.0),
            0u, 0.0, 0.19);
        let base = nubis_layer_march(aux_tex, ray, distance, steps, jitter, noise_jitter, first,
            sun, ambient, haze, terrain_clipped, fast_terrain);
        if second_blocky_layer {
            let second = CloudLayerSettings(vec2(BLOCKY_SECOND_HEIGHT - 8.0, BLOCKY_SECOND_HEIGHT + 8.0),
                1u, 0.0, 0.19);
            return blend_clouds(base, nubis_layer_march(aux_tex, ray, distance, steps, jitter, noise_jitter,
                second, sun, ambient, haze, terrain_clipped, fast_terrain));
        }
        return base;
    }

    // True Nubis3 unified troposphere (168..648 m): single continuous 3D raymarch covering
    // low stratus, cumulus humilis/mediocris, mid-altitude Kelvin-Helmholtz altocumulus/altostratus,
    // towering congestus, and full-height cumulonimbus supercell anvils with true 3D self-shadowing.
    let stratus = cumulus_stratus();
    let cover = cumulus_coverage_range(stratus);
    // Physical volumetric optical extinction (~0.19..0.32 m^-1): gives 12-30 m optical
    // penetration depth into sunlit cauliflower puffs (fluffy translucent 3D depth with zero
    // 1-step Play-Doh plaster shells or contour ringing) while thick cores reach 99.9% opacity.
    let extinction = mix(0.19, 0.32, smoothstep(0.0, 0.3, abs(frame.sun_direction.y)))
        * (1.0 - 0.18 * rain_cloud())
        * (1.0 - 0.22 * cloud_linear(0.8, 1.0, cover.y * (1.0 - stratus))) * (1.0 - 0.30 * stratus);
    var result = clear_cloud();
    if clouds_low_active() {
        let troposphere = CloudLayerSettings(vec2(CLOUD_BASE, CLOUD_TOP), 0u, stratus, extinction);
        result = nubis_layer_march(aux_tex, ray, distance, steps, jitter, noise_jitter, troposphere,
            sun, ambient, haze, terrain_clipped, fast_terrain);
    }
    if result.transmittance <= 0.001 && frame.camera_position.y < CIRRUS_BASE {
        return result;
    }
    let ray_end_y = frame.camera_position.y + ray.y * distance;
    if fast_terrain && ray_end_y < CIRRUS_BASE && frame.camera_position.y < CIRRUS_BASE {
        return result;
    }
    let cirrus_sun = cloud_altitude_sun(sun, 0.5 * (CIRRUS_BASE + CIRRUS_TOP));
    return blend_clouds(blend_clouds(result, cloud_sheet(aux_tex, ray, distance, ambient, cirrus_sun, haze)),
        noctilucent_sheet(ray, distance));
}

fn cloud_layers_stbn(aux_tex: texture_2d<f32>, ray: vec3<f32>, distance: f32, steps: u32,
    jitter: f32, noise_jitter: f32) -> CloudResult {
    return cloud_layers_impl(aux_tex, ray, distance, steps, jitter, noise_jitter, false, false);
}

// RDR2/MSFS-style sub-cloud crepuscular god rays + volumetric virga rain curtains:
// marches 8 jittered steps below the cloud deck using cached cloud_aux lookups.
fn cloud_sunbeams(aux_tex: texture_2d<f32>, ray: vec3<f32>, jitter: f32) -> vec3<f32> {
    if cloud_cover <= 0.04 || ray.y < -0.10 {
        return vec3(0.0);
    }
    let stratus = cumulus_stratus();
    let humidity = cloud_weather().y;
    let base_virga = clamp(rain_cloud() * 0.90 + effective_thunder() * 0.45
        + smoothstep(0.58, 0.92, stratus) * smoothstep(0.65, 0.92, humidity) * 0.35, 0.0, 1.0);
    let sun_ok = frame.light_direction.y >= 0.055;
    let wm_meta = weather_map_read_meta(aux_tex);
    let bsm_meta = bsm_read_meta(aux_tex);
    let light = frame.light_direction;
    let extent = min(1050.0, max(0.0, (CLOUD_BASE - frame.camera_position.y) / max(0.008, max(ray.y, 0.008))));
    if extent <= 20.0 {
        return vec3(0.0);
    }
    let cos_vl = clamp(dot(ray, light), -1.0, 1.0);
    var illumination = 0.0;
    var shadow_sum = 0.0;
    var virga_sum = 0.0;
    const BEAM_STEPS: u32 = 6u;
    let inv_steps = 1.0 / f32(BEAM_STEPS);
    let wind_slant = normalize(cloud_drift(1.0, 0u) + vec2(0.001, 0.0)) * (0.28 + 0.35 * weather_wind());
    for (var i = 0u; i < BEAM_STEPS; i += 1u) {
        let t0 = f32(i) * inv_steps;
        let t1 = f32(i + 1u) * inv_steps;
        let tm = mix(t0, t1, jitter);
        let d = extent * mix(tm, tm * tm, 0.55);
        let w0 = mix(t0, t0 * t0, 0.55);
        let w1 = mix(t1, t1 * t1, 0.55);
        let dt = w1 - w0;
        let pos = ray * d;
        var visibility = cloud_shadow_from_aux(aux_tex, pos);
        if visibility < 0.0 {
            let world_p = frame.camera_position + pos;
            let bsm_tau = bsm_sample_optical_depth(aux_tex, bsm_meta, world_p, world_p.y, light);
            if bsm_tau >= 0.0 {
                visibility = mix(1.0, exp(-0.044 * bsm_tau), 0.82 * smoothstep(0.05, 0.15, light.y));
            } else {
                visibility = projected_cloud_shadow(pos);
            }
        }
        let shaft_vis = smoothstep(0.32, 0.90, visibility);
        let shaft = shaft_vis * shaft_vis;
        let world_y = frame.camera_position.y + pos.y;
        let alt_fade = exp(-max(world_y - 63.0, 0.0) * 0.0045) * smoothstep(0.0, 20.0, CLOUD_BASE - world_y);
        let dist_fade = (1.0 - exp(-d * 0.012)) * exp(-d * 0.0011);
        illumination += shaft * alt_fade * dist_fade * dt;
        shadow_sum += (1.0 - visibility) * dt;

        // Localized virga / rain curtains driven directly by Weather Map G (precipitation)
        // beneath approaching storm cores even when clear at the camera.
        if d > 95.0 {
            let wm_here = weather_map_sample_raw(aux_tex, wm_meta, frame.camera_position.xz + pos.xz);
            let local_p = select(0.0, smoothstep(0.30, 0.80, wm_here.g), wm_here.x >= 0.0);
            let local_virga = max(base_virga * smoothstep(0.55, 0.90, 1.0 - visibility), local_p * 0.95);
            if local_virga > 0.04 {
                let drop = max(0.0, CLOUD_BASE - world_y);
                let streak_xz = frame.camera_position.xz + pos.xz - wind_slant * drop;
                let streaks = smoothstep(0.32, 0.78, cloud_noise(streak_xz * 0.0075 + vec2(0.0, frame.time * 0.04)).x);
                let vert_fade = exp(-drop * 0.011) * smoothstep(2.0, 28.0, drop);
                virga_sum += local_virga * streaks * vert_fade * dist_fade * dt;
            }
        }
    }

    var total = vec3(0.0);
    let cloud_mask = smoothstep(0.08, 0.45, cloud_cover);
    if sun_ok {
        let cloud_contrast = smoothstep(0.03, 0.28, shadow_sum);
        if cloud_contrast > 0.001 {
            let phase = 0.55 * hg_phase(cos_vl, 0.72) + 0.35 * hg_phase(cos_vl, 0.22) + 0.012;
            let clearing_shafts = clamp(rain_fog() - rain_light(), 0.0, 1.0);
            let mist = mix(0.60, 1.45, clamp(humidity * 0.65 + 0.50 * stratus + 0.35 * rain_fog() + 0.45 * clearing_shafts, 0.0, 1.0))
                * (1.0 - 0.50 * effective_thunder());
            let beam_fade = smoothstep(0.80, 0.50, ray.y);
            let beam_color = mix(direct_atmosphere_light(), vec3(0.88, 0.93, 1.0) * dot(direct_atmosphere_light(), frame.luminance), 0.25 * rain_light());
            total += beam_color * (illumination * 0.24 * phase * mist * cloud_mask * cloud_contrast * beam_fade);
        }
    }
    if virga_sum > 0.001 {
        let rain_phase = 0.35 + 0.65 * hg_phase(cos_vl, 0.45);
        let rain_lit = sky_ambient_irradiance() * (0.042 * vec3(0.76, 0.84, 0.95))
            + direct_atmosphere_light() * (0.055 * rain_phase * select(0.0, 1.0, sun_ok));
        total += rain_lit * (virga_sum * cloud_mask * 1.45);
    }
    return total;
}
