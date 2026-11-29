override volumetric_clouds: bool = true;
override blocky_clouds: bool = false;
override second_blocky_layer: bool = false;

const CLOUD_ROTATION = mat2x2<f32>(vec2(0.8, 0.6), vec2(-0.6, 0.8));
const CLOUD_LAYER_HEIGHT: f32 = 202.0;
const BLOCKY_SECOND_HEIGHT: f32 = 286.0;

fn cloud_wind() -> vec2<f32> {
    return cloud_wind_at(frame.time);
}

fn cloud_wind_at(time: f32) -> vec2<f32> {
    let sway = sin(time * 0.038) * (0.035 + 0.065 * weather_wind());
    return vec2(0.013 * time + sway, -0.005 * time + 0.4 * sway);
}

struct CloudLayer {
    coverage: f32,
    gradient: vec2<f32>,
}

fn cloud_layer(coord: vec2<f32>, elevation: f32) -> CloudLayer {
    let lower = CLOUD_ROTATION * (coord + cloud_wind());
    let middle = CLOUD_ROTATION * lower * 2.03 + vec2(7.1, 13.4);
    let broad = cloud_noise(lower);
    let detail = cloud_noise(middle);
    let fine = cloud_noise(CLOUD_ROTATION * middle * 2.01 + vec2(19.0, 3.0)).x;
    let middle_fade = smoothstep(0.04, 0.20, elevation);
    let detail_fade = smoothstep(0.08, 0.34, elevation);
    let base = 0.5 + 0.56 * (broad.x - 0.5)
        + 0.28 * (detail.x - 0.5) * middle_fade + 0.16 * (fine - 0.5) * detail_fade;
    let humidity = cloud_weather().y;
    let threshold = mix(0.81, 0.35, cloud_cover) - 0.12 * frame.rain - 0.045 * (humidity - 0.5);
    let gradient = 0.56 * broad.yz + (0.28 * 2.03) * middle_fade * (detail.yz * CLOUD_ROTATION);
    return CloudLayer(smoothstep(threshold, threshold + 0.19, base), gradient);
}

fn cloud_linear(low: f32, high: f32, x: f32) -> f32 {
    return clamp((x - low) / (high - low), 0.0, 1.0);
}

fn cloud_square(x: f32) -> f32 {
    return x * x;
}

fn cloud_lift(x: f32, amount: f32) -> f32 {
    return x * (1.0 + amount) / (1.0 + x * amount);
}

fn photon_cloud_noise(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(photon_noise, photon_noise_sampler, uv, 0.0);
}

fn cumulus_stratus() -> f32 {
    return photon_dampen(cloud_linear(0.5, 1.0, 1.0 - cloud_weather().x))
        * photon_dampen(1.0 - weather_wind());
}

// Diurnal surface thermal convection curve (peaks mid-afternoon ~14:00, quiet at dawn/night).
fn diurnal_convection() -> f32 {
    return smoothstep(0.08, 0.28, frame.day_time)
        * (1.0 - smoothstep(0.38, 0.58, frame.day_time));
}

fn cumulus_coverage_range(stratus: f32) -> vec2<f32> {
    let temperature = 1.0 - 0.15 * cloud_linear(0.6, 1.0, cloud_weather().x);
    let humidity = cloud_weather().y;
    let humidity_weight = 0.4 * humidity + 0.5 * humidity * humidity;
    let variation = vec2(-0.12, 1.05) * (0.1 + 0.1 * weather_wind());
    // Diurnal boundary-layer heating pops up fair-weather cumulus humilis on warm
    // afternoons while letting weak-ridge mornings and evenings clear out cleanly.
    // Strong anticyclonic subsidence (humidity <= 0.225, e.g. Day 4) caps thermals
    // below the LCL so peak high-pressure days stay genuinely spotless.
    let conv_lift = diurnal_convection() * (1.0 - 0.85 * stratus) * smoothstep(0.225, 0.30, humidity);
    let slider_bias = max(cloud_cover - 0.55, 0.0) * 0.25;
    let dry_rh = humidity + 0.075 * conv_lift + slider_bias + frame.rain * 0.6 + frame.thunder * 0.4;
    let dry_min = smoothstep(0.28, 0.45, dry_rh);
    let dry_max = smoothstep(0.25, 0.39, dry_rh);
    let raw = temperature * humidity_weight + variation
        + vec2(0.25, 0.28) * (stratus * stratus) + vec2(0.0, 0.06 * conv_lift);
    let cover = clamp(raw * vec2(dry_min, dry_max), vec2(0.0), vec2(1.0));
    // Preserve the prototype's coverage slider while using Photon's coverage model.
    return min(vec2(1.0), cover * cloud_cover / 0.55);
}

// 16 km 2D World-Space RGBA Weather Map synthesis:
//   .r = Coverage (synoptic fronts + convective cloud streets + cellular stratocumulus + supercells)
//   .g = Precipitation / Liquid-Water Absorption (darkens heavy storm cores & drives local virga)
//   .b = Cloud Type (0.0 stratus/stratocumulus -> 0.35 humilis -> 0.58 mediocris -> 0.78 congestus -> 0.95 cumulonimbus anvil)
//   .a = Base Lift (0.0 low brooding storm base -> 0.5 standard LCL -> 1.0 elevated altocumulus/lenticular puffs)
fn weather_map_synthesize(world: vec2<f32>) -> vec4<f32> {
    if cloud_cover <= 0.0 {
        return vec4(0.0, 0.0, 0.4, 0.35);
    }
    let drift = cloud_drift(frame.time, 0u);
    let coord = world + drift;
    let cw = cloud_weather();
    let humidity = cw.y;
    let temp = cw.x;
    let wind = weather_wind();
    let stratus_g = cumulus_stratus();
    let rain = frame.rain;
    let thunder = frame.thunder;
    let cycle = weather_cycle();
    let cycle_shift = vec2(cos(cycle), sin(cycle)) * 0.025;

    // 1. Macro synoptic pressure & frontal systems (true 6-14 km wavelength using low-frequency .r).
    //    photon-noise.png .r has p10=0.345..p90=0.655; .a has p10=0.427..p90=0.647.
    let warp_r = smoothstep(0.32, 0.68, photon_cloud_noise(coord * 0.000018 + vec2(0.13, -0.27) + cycle_shift).r) - 0.5;
    let warp_a = smoothstep(0.40, 0.66, photon_cloud_noise(coord * 0.000020 + vec2(-0.31, 0.19) - cycle_shift).a) - 0.5;
    let syn_p = coord + vec2(warp_r, warp_a) * 2200.0;
    let front_a = smoothstep(0.32, 0.68, photon_cloud_noise(syn_p * 0.000016 + vec2(0.07, 0.31) - cycle_shift * 0.5).r);
    let front_b = smoothstep(0.32, 0.68, photon_cloud_noise((CLOUD_ROTATION * syn_p) * 0.000032 + vec2(-0.41, 0.19)).r);
    let synoptic = smoothstep(0.18, 0.82, 0.62 * front_a + 0.38 * front_b);

    // 2. Spatially varying Cloud Type field (B channel): smooth kilometer-scale weather regimes
    //    using low-frequency .r & .a (never high-freq .g -> zero narrow stalagmite spikes!).
    //    Different quadrants of the 16 km sky naturally host stratus/stratocumulus rolls,
    //    cumulus humilis, mediocris cloud streets, congestus towers, and broad storm anvils.
    let type_p = CLOUD_ROTATION * (coord - vec2(warp_r, warp_a) * 1400.0);
    let type_macro = smoothstep(0.32, 0.68, photon_cloud_noise(type_p * 0.000018 + vec2(0.53, -0.17) + cycle_shift * 0.8).r);
    let type_meso = smoothstep(0.40, 0.66, photon_cloud_noise(coord * 0.000034 + vec2(-0.29, 0.61)).a);
    let type_spread = smoothstep(0.16, 0.84, mix(type_macro, type_meso, 0.25));
    let instability = clamp(0.42 + 0.36 * temp + 0.22 * humidity - 0.30 * stratus_g, 0.12, 1.0);
    var ctype = clamp(type_spread * (0.74 + 0.28 * instability) - 0.12 * stratus_g, 0.02, 0.82);

    // Broad multi-kilometer convective storm systems punch into [0.84, 1.00] (Cb anvils).
    let cell_seed = smoothstep(0.32, 0.68, photon_cloud_noise(syn_p * 0.000028 + vec2(-0.37, -0.51)).r);
    let storm_nucleus = smoothstep(0.72 - 0.24 * rain - 0.18 * thunder, 0.94 - 0.18 * rain,
        0.58 * cell_seed + 0.42 * front_b);
    ctype = mix(ctype, clamp(0.85 + 0.15 * storm_nucleus, 0.0, 1.0),
        storm_nucleus * (0.60 + 0.40 * max(instability, max(rain, thunder))));
    let nimbo_pull = rain * (1.0 - storm_nucleus) * (1.0 - smoothstep(0.25, 0.65, ctype));
    ctype = mix(ctype, 0.10, nimbo_pull * 0.65);
    ctype = mix(ctype, max(ctype, 0.86), thunder * smoothstep(0.30, 0.70, synoptic) * 0.75);
    // Dry high-pressure subsidence caps afternoon thermals at fair-weather cumulus humilis
    // so stray dry-day puffs never turn into out-of-place storm anvils.
    let dry_cap = smoothstep(0.26, 0.48, humidity + 0.5 * max(rain, thunder));
    ctype = mix(min(ctype, 0.48), ctype, dry_cap);

    // 3. Multi-morphology horizontal Coverage (R channel) matched to local cloud type:
    //    Strictly band-limited below Nyquist of the 62.5 m Weather Map grid (wavelength >= 180 m)
    //    so drifting clouds glide smoothly across texels with zero aliasing/popping, while all
    //    sub-125 m billowy and wispy detail is carved cleanly at full resolution by the 3D up-rezzer.
    let flow = normalize(cloud_drift(1.0, 0u) + vec2(0.001, 0.0));
    let cross_v = vec2(-flow.y, flow.x);
    let u_wind = dot(coord, flow);
    let v_wind = dot(coord, cross_v);

    let puffs_a = smoothstep(0.41, 0.66, photon_cloud_noise(coord * 0.00018).a);
    let puffs_b = smoothstep(0.33, 0.67, photon_cloud_noise((CLOUD_ROTATION * coord) * 0.00024 + vec2(0.23, 0.47)).r);
    let puffs = clamp(0.78 * puffs_a + 0.22 * puffs_b, 0.0, 1.0);

    // Wind-aligned convective cloud streets (2.4:1 aspect ratio along wind, macro-warped without aliasing).
    let street_warp = warp_r * 160.0;
    let streets_n = smoothstep(0.41, 0.66, photon_cloud_noise(vec2((u_wind + street_warp) * 0.00009, (v_wind + street_warp * 0.35) * 0.00022)).a);
    let streets_c = clamp(0.42 * puffs + 0.58 * streets_n, 0.0, 1.0);
    let street_zone = smoothstep(0.36, 0.72, type_meso) * smoothstep(0.15, 0.55, wind + 0.30)
        * smoothstep(0.22, 0.42, ctype) * (1.0 - smoothstep(0.62, 0.80, ctype));
    let cumulus_shape = mix(puffs, streets_c, street_zone * 0.78);

    // Cellular stratocumulus undulatus rolls (broad undulating decks with natural sucker holes).
    let roll_wave = 0.5 + 0.5 * sin(v_wind * 0.0024 + warp_r * 2.8 + puffs_a * 0.8);
    let strat_shape = clamp(0.56 * puffs_a + 0.26 * roll_wave + 0.18 * front_b, 0.0, 1.0);

    // Broad convective storm cores (wide bases, never narrow pinpricks).
    let tower_shape = clamp(0.60 * puffs + 0.40 * cell_seed, 0.0, 1.0);

    let w_strat = 1.0 - smoothstep(0.15, 0.35, ctype);
    let w_tower = smoothstep(0.66, 0.88, ctype);
    let w_cum = clamp(1.0 - w_strat - w_tower, 0.0, 1.0);

    let cover_range = cumulus_coverage_range(stratus_g * 0.55);
    let parcel_cover = mix(cover_range.x, cover_range.y, synoptic);
    let cover_boost = clamp(parcel_cover + 0.24 * rain + 0.16 * thunder, 0.0, 0.985);
    if cover_boost <= 0.001 {
        return vec4(0.0, 0.0, ctype, 0.35);
    }

    let cov_cum = cloud_linear(min(1.0 - cover_boost, 0.999), 1.0, cumulus_shape);
    var cov_strat = cloud_linear(0.84 - cover_boost * 0.92, 1.0, 1.80 * synoptic * (0.42 + 0.58 * strat_shape));
    cov_strat = cov_strat * cov_strat * (3.0 - 2.0 * cov_strat);
    let break_hole = smoothstep(0.75, 0.95, 1.0 - puffs_a) * smoothstep(0.20, 0.82, w_strat + 0.45 * rain);
    cov_strat = (cov_strat / (cov_strat + 0.82)) * (1.0 - 0.80 * break_hole) * smoothstep(0.0, 0.14, cover_boost);
    let cov_tower = smoothstep(clamp(0.56 - 0.34 * cover_boost - 0.16 * storm_nucleus, 0.14, 0.64), 0.92, tower_shape)
        * smoothstep(0.0, 0.14, cover_boost);

    var coverage = clamp(w_strat * cov_strat + w_cum * cov_cum + w_tower * cov_tower, 0.0, 1.0);
    coverage = clamp(coverage * clamp(cloud_cover / 0.55, 0.0, 1.85), 0.0, 1.0);

    // 4. Precipitation / Liquid-Water Absorption (G channel):
    //    Reserved for genuine heavy storm / cumulonimbus cores and rain fronts so fair-weather
    //    humilis, mediocris, and sunny stratocumulus stay bright ivory-white.
    let conv_precip = smoothstep(0.74, 0.94, ctype) * smoothstep(0.52, 0.88, coverage);
    let strat_precip = w_strat * smoothstep(0.72, 0.95, coverage) * smoothstep(0.55, 0.92, humidity);
    let local_precip = clamp(max(conv_precip * 0.85, strat_precip * 0.40) * (0.55 + 0.55 * humidity), 0.0, 1.0);
    let global_rain_p = clamp(rain * (0.48 + 0.52 * coverage) + thunder * (0.34 + 0.38 * coverage), 0.0, 1.0);
    let precip = clamp(max(local_precip, global_rain_p) * smoothstep(0.20, 0.50, coverage), 0.0, 1.0);

    // 5. Base Lift / Mesoscale Altitude Regime (A channel):
    //    0.0 = low brooding storm base (183 m), 0.35 = standard convective LCL (~205 m),
    //    0.85-1.0 = elevated altocumulus / lenticular wave pockets (~255-275 m).
    let elev_pocket = smoothstep(0.52, 0.88, 1.0 - type_macro) * smoothstep(0.30, 0.72, type_meso);
    let base_lift = clamp(
        mix(0.30, 0.92, elev_pocket) * (1.0 - 0.82 * w_tower) * (1.0 - 0.78 * precip) * (1.0 - 0.50 * w_strat),
        0.0, 1.0,
    );

    return vec4(coverage, precip, ctype, base_lift);
}

fn sample_weather_map(aux_tex: texture_2d<f32>, wm_meta: vec4<f32>, world_xz: vec2<f32>) -> vec4<f32> {
    let raw = weather_map_sample_raw(aux_tex, wm_meta, world_xz);
    if raw.x >= 0.0 {
        return raw;
    }
    return weather_map_synthesize(world_xz);
}

fn cumulus_coverage(world: vec2<f32>) -> f32 {
    return weather_map_synthesize(world).r;
}

fn cloud_weather() -> vec2<f32> {
    return textureLoad(sky_lighting, CLOUD_WEATHER_CELL, 0).xy;
}

fn cloud_drift(time: f32, layer: u32) -> vec2<f32> {
    if blocky_clouds {
        return cloud_wind_at(time) * 200.0;
    }
    let velocity = select(vec2(0.996, 0.575), vec2(0.575, 0.996), layer == 2u);
    return time * select(velocity, vec2(0.0, 1.85), layer >= 3u);
}

fn cloud_height_fraction(height: f32, cover: f32, stratus: f32) -> f32 {
    let stratus_profile = photon_dampen(clamp(2.0 * height, 0.0, 1.0)
        * cloud_linear(0.0, 0.1, height) * cloud_linear(0.0, 0.6, 1.0 - height));
    let shaped = mix(cover, clamp(cover * stratus_profile, 0.0, 1.0), stratus);
    let egg = smoothstep(0.2, 1.0, height) * (0.6 - 0.3 * stratus);
    return (shaped - egg) * smoothstep(0.0, 0.2, height);
}

fn cumulus_height_scale(stratus: f32) -> f32 {
    let cover = cumulus_coverage_range(stratus);
    let dynamic = mix(0.5, 1.0, smoothstep(0.4, 0.6, dot(cover, vec2(0.25, 0.75))));
    return 0.8 / dynamic;
}

fn projected_cloud_shadow_cached(aux_tex: texture_2d<f32>, wm_meta: vec4<f32>, position: vec3<f32>) -> f32 {
    let light = frame.light_direction;
    if cloud_cover <= 0.0 || light.y <= 0.05 {
        return 1.0;
    }
    if !volumetric_clouds || blocky_clouds {
        return projected_cloud_shadow(position);
    }
    let world = frame.camera_position + position;
    let start = max(0.0, (CLOUD_BASE - world.y) / light.y);
    let end = min(2400.0, (CLOUD_TOP - world.y) / light.y);
    let travel = end - start;
    if travel <= 0.0 {
        return 1.0;
    }
    let step_size = travel * 0.5;
    var optical_depth = 0.0;
    for (var i = 0u; i < 2u; i += 1u) {
        let point = world + light * (start + (f32(i) + 0.5) * step_size);
        let w = sample_weather_map(aux_tex, wm_meta, point.xz);
        let dp = nubis_dimensional_profile_weather(point, point.y, w).x;
        optical_depth += max(0.0, dp - 0.085) * step_size * (1.0 + 0.55 * w.g);
    }
    return mix(1.0, exp(-0.044 * optical_depth), 0.82 * smoothstep(0.05, 0.15, light.y));
}

fn projected_cloud_shadow(position: vec3<f32>) -> f32 {
    let light = frame.light_direction;
    if cloud_cover <= 0.0 || light.y <= 0.05 {
        return 1.0;
    }
    let world = frame.camera_position + position;
    if volumetric_clouds {
        if blocky_clouds {
            var depth = 0.0;
            for (var layer = 0u; layer < select(1u, 2u, second_blocky_layer); layer += 1u) {
                let altitude = select(CLOUD_LAYER_HEIGHT, BLOCKY_SECOND_HEIGHT, layer == 1u);
                let start = max(0.0, (altitude - 8.0 - world.y) / light.y);
                let end = min(1600.0, (altitude + 8.0 - world.y) / light.y);
                if end > start {
                    depth += (end - start) * blocky_density(world + light * (0.5 * (start + end)), layer);
                }
            }
            return mix(1.0, exp(-0.17 * depth), 0.8 * smoothstep(0.05, 0.15, light.y));
        }
        let start = max(0.0, (CLOUD_BASE - world.y) / light.y);
        let end = min(2400.0, (CLOUD_TOP - world.y) / light.y);
        let travel = end - start;
        if travel <= 0.0 {
            return 1.0;
        }
        let step_size = travel * 0.5;
        var optical_depth = 0.0;
        for (var i = 0u; i < 2u; i += 1u) {
            let point = world + light * (start + (f32(i) + 0.5) * step_size);
            let w = weather_map_synthesize(point.xz);
            let dp = nubis_dimensional_profile_weather(point, point.y, w).x;
            optical_depth += max(0.0, dp - 0.085) * step_size * (1.0 + 0.55 * w.g);
        }
        return mix(1.0, exp(-0.044 * optical_depth), 0.82 * smoothstep(0.05, 0.15, light.y));
    }
    let height = CLOUD_LAYER_HEIGHT - world.y;
    if height <= 0.0 {
        return 1.0;
    }
    let coord = (world.xz + light.xz * (height / light.y)) * 0.005;
    let layer = cloud_layer(coord, light.y);
    let fade = 0.8 * smoothstep(0.05, 0.15, light.y) * smoothstep(0.0, 20.0, height);
    return mix(1.0, exp(-layer.coverage / light.y), fade);
}

// Shared with the visible sky, skylight bake, and the water fallback.
fn cloud_environment(direction: vec3<f32>, air: vec3<f32>) -> vec3<f32> {
    if volumetric_clouds || direction.y <= 0.025 || cloud_cover <= 0.0 {
        return air;
    }

    let wind = cloud_wind();
    let world_offset = frame.camera_position.xz * 0.005;
    let plane = direction.xz / direction.y;
    let detail_fade = smoothstep(0.08, 0.34, direction.y);
    let upper = (CLOUD_ROTATION * (plane * 1.36 + world_offset + wind * 1.27))
        * vec2(0.44, 1.36);
    let upper_cloud = 0.74 * cloud_noise(upper).x
        + 0.26 * cloud_noise(CLOUD_ROTATION * upper * 1.97 + vec2(11.6, 5.2)).x;
    let wisps = smoothstep(0.64, 0.84, upper_cloud) * cloud_cover * detail_fade;

    let horizon_fade = smoothstep(0.025, 0.24, direction.y);
    let ambient = ambient_atmosphere_light();
    let light = direct_atmosphere_light();
    let cloud_tint = ambient * vec3(0.63, 0.68, 0.79);
    let rain_fade = 1.0 - 0.33 * frame.rain;
    let cirrus = mix(air, (cloud_tint + 0.04 * light) * rain_fade,
        wisps * 0.36 * horizon_fade);
    let layer_height = max(CLOUD_LAYER_HEIGHT - frame.camera_position.y, 0.0);
    let clouds = cloud_layer(world_offset + plane * (layer_height * 0.005), direction.y);
    let projected_light = CLOUD_ROTATION * frame.light_direction.xz;
    let edge_light = clamp(0.5 - 0.48 * dot(clouds.gradient, projected_light), 0.0, 1.0);
    let cloud_color = (cloud_tint + light * mix(0.01, 0.07, edge_light)) * rain_fade;
    let layer_fade = smoothstep(0.0, 20.0, layer_height);
    return mix(cirrus, cloud_color, clouds.coverage * horizon_fade * layer_fade * 0.91);
}

// Nubis3 secondary/congestus cloud altitudes in meters relative to sea level
// (CLOUD_BASE = 183.0 and CLOUD_TOP = 423.0 are defined in common.wgsl).
const MID_CLOUD_BASE: f32 = 465.0;
const MID_CLOUD_TOP: f32 = 525.0;
const CONGESTUS_BASE: f32 = 110.0;
const CONGESTUS_TOP: f32 = 1380.0;
const CLOUD_PLANET_RADIUS: f32 = 637100.0;

// 4-channel 64^3 Alligator + Curly-Alligator 3D noise atlas (528x528 RGBA):
//   .r = Low-freq Alligator (billowy cauliflower domes, 1 = lobe, 0 = crevice)
//   .g = High-freq Alligator (crisp medium cumulus tufts)
//   .b = Low-freq Curly-Alligator (3D curl-advected swirling wisps)
//   .a = High-freq Curly-Alligator (feathery wind-sheared tendrils)
fn cloud_noise_slice4(xy: vec2<f32>, z: f32) -> vec4<f32> {
    let index = floor(z) % 64.0;
    let tile = vec2(index % 8.0, floor(index / 8.0));
    // One wrapped texel surrounds each 64x64 slice for periodic bilinear filtering.
    let uv = (tile * 66.0 + 1.0 + fract(xy) * 64.0) / 528.0;
    return textureSampleLevel(cloud_noise_atlas, cloud_noise_atlas_sampler, uv, 0.0);
}

fn cloud_noise4(point: vec3<f32>) -> vec4<f32> {
    let z = fract(point.z) * 64.0 - 0.5;
    let slice = floor(z);
    return mix(cloud_noise_slice4(point.xy, slice + 64.0),
        cloud_noise_slice4(point.xy, slice + 65.0), fract(z));
}

fn cloud_radial_height(y: f32, xz: vec2<f32>) -> f32 {
    // Rationalize the difference of radii so local height retains precision.
    let r = CLOUD_PLANET_RADIUS + y - 63.0;
    return y + dot(xz, xz) / (sqrt(r * r + dot(xz, xz)) + r);
}

fn blocky_density(world: vec3<f32>, layer: u32) -> f32 {
    let altitude = select(CLOUD_LAYER_HEIGHT, BLOCKY_SECOND_HEIGHT, layer == 1u);
    let pixel = floor((world.xz + cloud_drift(frame.time, layer) + vec2(97.0 * f32(layer))) / 9.0);
    let density = cloud_noise(pixel * 0.11).x;
    return step(0.73 - 0.34 * cloud_cover, density)
        * (1.0 - smoothstep(6.0, 8.0, abs(world.y - altitude)));
}

// Weather-Map-driven Nubis3 3-gradient dimensional profile (.x) + billow-to-wispy selector (.y).
// Continuously morphs across 5+ real-world meteorological cloud formations using weather = vec4(R, G, B, A):
//   R = coverage, G = precipitation, B = cloud type (stratus -> humilis -> mediocris -> congestus -> Cb anvil),
//   A = base lift (low brooding storm base -> standard convective LCL -> elevated altocumulus/lenticular puffs).
fn nubis_dimensional_profile_weather(world: vec3<f32>, altitude: f32, weather: vec4<f32>) -> vec2<f32> {
    let coverage = weather.r;
    if coverage <= 0.001 {
        return vec2(0.0, 0.0);
    }
    let precip = weather.g;
    let ctype = weather.b;
    let base_lift = weather.a;

    let h_raw = (altitude - CLOUD_BASE) / (CLOUD_TOP - CLOUD_BASE);
    if h_raw <= 0.0 || h_raw >= 1.0 {
        return vec2(0.0, 0.0);
    }

    // Per-formation vertical bounds inside the 183..423 m (240 m) convective domain:
    //   B = 0.00 (Stratus/Stratocumulus): flat layered sheet 183..248 m
    //   B = 0.30 (Cumulus Humilis):       shallow cotton puffs 195..272 m
    //   B = 0.55 (Cumulus Mediocris):     classic bulbous billows & streets 188..322 m
    //   B = 0.78 (Cumulus Congestus):     tall bubbling cauliflower towers 184..376 m
    //   B = 0.95 (Cumulonimbus Incus):    brooding 183 m base -> wide flat-topped anvil 350..414 m
    // Ceiling altitude depends smoothly on regional Cloud Type (B) — NEVER sharply on per-blob
    // coverage — so clouds form broad rounded domes and flat-topped anvils with zero pointy spikes.
    let h_min = mix(0.0, 0.20, base_lift * (1.0 - smoothstep(0.45, 0.78, ctype)) * (1.0 - 0.85 * precip));
    let low_top = mix(0.27, 0.38, smoothstep(0.0, 0.35, ctype));
    let high_top = mix(0.56, 0.96, smoothstep(0.50, 0.95, ctype));
    let h_max = clamp(mix(low_top, high_top, smoothstep(0.26, 0.74, ctype)), h_min + 0.16, 1.0);

    let h = (h_raw - h_min) / (h_max - h_min);
    if h <= 0.0 || h >= 1.0 {
        return vec2(0.0, 0.0);
    }

    let stratus_local = 1.0 - smoothstep(0.08, 0.30, ctype);
    let anvil_amt = smoothstep(0.78, 0.96, ctype) * smoothstep(0.35, 0.72, coverage);
    let anvil_band = smoothstep(0.62, 0.82, h) * (1.0 - smoothstep(0.92, 1.0, h));

    // Crisp physical LCL condensation base (14% of 240m ~ 33m instead of 53m mushy fog)
    // so overhead cumulus bellies have sculpted turbulent undersides instead of flat gray blur.
    let bottom_grad = smoothstep(0.0, mix(0.14, 0.09, max(stratus_local, precip * 0.65)), h);
    let top_grad = 1.0 - smoothstep(mix(0.56, 0.44, stratus_local), 1.0, h);
    let anvil_top = 1.0 - smoothstep(0.84, 1.0, h);
    let eff_top = mix(top_grad, max(top_grad, anvil_top), anvil_amt * 0.90);

    let stratus_profile = photon_dampen(clamp(2.0 * h, 0.0, 1.0)
        * cloud_linear(0.0, 0.12, h) * cloud_linear(0.0, 0.55, 1.0 - h));
    let shaped = mix(coverage, clamp(coverage * stratus_profile, 0.0, 1.0), stratus_local);
    // Broad rounded vertical profile with outward anvil overhang on Cb crowns.
    let taper = smoothstep(0.38, 1.0, h) * (0.36 - 0.16 * stratus_local) * (1.0 - 0.88 * anvil_amt * anvil_band);
    let edge_grad = max(0.0, shaped - taper + 0.24 * anvil_amt * anvil_band) * bottom_grad * eff_top;

    let dome_lift = coverage * bottom_grad * eff_top;
    let combined = mix(edge_grad, max(edge_grad, dome_lift),
        0.35 * (1.0 - stratus_local) * smoothstep(0.12, 0.52, coverage));
    let dim_profile = clamp(combined * (0.94 + 0.08 * precip), 0.0, 0.84);
    if dim_profile <= 0.0 {
        return vec2(0.0, 0.0);
    }

    let wind = weather_wind();
    let base_wisp = 1.0 - smoothstep(0.04, 0.22, h);
    let outer_wisp = 1.0 - smoothstep(0.04, 0.34, dim_profile);
    let anvil_wisp = anvil_amt * smoothstep(0.68, 0.94, h);
    let top_billow = smoothstep(0.22, 0.74, h) * (1.0 - 0.72 * stratus_local) * (1.0 - 0.75 * anvil_wisp);
    let detail_type = clamp(
        max(max(base_wisp * 0.85, outer_wisp * (0.65 + 0.35 * wind)), max(stratus_local * 0.82, anvil_wisp * 0.88))
        - 0.38 * top_billow + 0.16 * wind * smoothstep(0.65, 1.0, h),
        0.0, 1.0,
    );
    return vec2(dim_profile, detail_type);
}

fn cloud_sphere(ray: vec3<f32>, altitude: f32) -> vec2<f32> {
    let eye = frame.camera_position.y;
    let b = (CLOUD_PLANET_RADIUS + eye - 63.0) * ray.y;
    let c = (eye - altitude) * (2.0 * CLOUD_PLANET_RADIUS + eye + altitude - 126.0);
    let discriminant = b * b - c;
    if discriminant < 0.0 {
        return vec2(-1.0);
    }
    let root = sqrt(discriminant);
    let far_root = -b - select(-root, root, b >= 0.0);
    if abs(far_root) < 1e-5 {
        return vec2(-b);
    }
    let near_root = c / far_root;
    return vec2(min(far_root, near_root), max(far_root, near_root));
}

// Returns vec4(start, end, gap_start, gap_end) for a spherical cloud shell.
// When eye >= bounds.x and a grazing downward ray exits the bottom of the shell at inner.x
// without hitting the planet, it re-enters the curved shell on the far horizon at inner.y;
// gap_start..gap_end marks the clear sub-cloud air gap so marching stays 100% continuous
// across eye == CLOUD_BASE with zero horizon cutoff or dark cutout triangle.
fn cloud_shell_full(ray: vec3<f32>, distance: f32, bounds: vec2<f32>) -> vec4<f32> {
    let outer = cloud_sphere(ray, bounds.y);
    let inner = cloud_sphere(ray, bounds.x);
    let eye = frame.camera_position.y;
    var start = max(0.0, outer.x);
    var end = min(distance, outer.y);
    var gap_start = 0.0;
    var gap_end = 0.0;
    if eye < bounds.x {
        start = max(start, inner.y);
        // A ray through the planet cannot reach the cloud layer on the far side.
        if cloud_sphere(ray, min(63.0, eye - 1.0)).y > 0.0 {
            return vec4(0.0);
        }
    } else if inner.x >= 0.0 {
        let planet_hit = cloud_sphere(ray, min(63.0, bounds.x - 1.0)).y > 0.0;
        if !planet_hit && inner.y < end {
            gap_start = max(start, inner.x);
            gap_end = max(gap_start, inner.y);
        } else {
            end = min(end, inner.x);
        }
    }
    return vec4(start, end, gap_start, gap_end);
}

fn cloud_shell(ray: vec3<f32>, distance: f32, bounds: vec2<f32>) -> vec2<f32> {
    let s = cloud_shell_full(ray, distance, bounds);
    return s.xy;
}

