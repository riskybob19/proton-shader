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
    let threshold = mix(0.81, 0.35, cloud_cover) - 0.12 * rain_cloud() - 0.045 * (humidity - 0.5);
    let gradient = 0.56 * broad.yz + (0.28 * 2.03) * middle_fade * (detail.yz * CLOUD_ROTATION);
    return CloudLayer(smoothstep(threshold, threshold + 0.19, base), gradient);
}

fn cloud_linear(low: f32, high: f32, x: f32) -> f32 {
    return clamp((x - low) / (high - low), 0.0, 1.0);
}

fn cloud_remap(x: f32, old_lo: f32, old_hi: f32, new_lo: f32, new_hi: f32) -> f32 {
    return new_lo + clamp((x - old_lo) / max(old_hi - old_lo, 1e-5), 0.0, 1.0) * (new_hi - new_lo);
}

fn cloud_square(x: f32) -> f32 {
    return x * x;
}

fn cloud_lift(x: f32, amount: f32) -> f32 {
    return x * (1.0 + amount) / (1.0 + x * amount);
}

fn weather_map_noise(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(weather_noise, weather_noise_sampler, uv, 0.0);
}

// Atmospheric stability proxy: cool, calm boundary layers favor layered stratiform decks.
fn cumulus_stratus() -> f32 {
    let cool = smoothstep(0.55, 0.08, cloud_weather().x);
    let calm = smoothstep(0.85, 0.10, weather_wind());
    return cool * calm;
}

// Diurnal surface thermal convection curve (peaks mid-afternoon ~14:00, quiet at dawn/night).
fn diurnal_convection() -> f32 {
    return smoothstep(0.08, 0.28, frame.day_time)
        * (1.0 - smoothstep(0.38, 0.58, frame.day_time));
}

// Sundqvist (1978) relative-humidity cloud-fraction parameterization coupled to
// diurnal boundary-layer convection and user cloud_cover scaling.
fn cumulus_coverage_range(stratus: f32) -> vec2<f32> {
    let cw = cloud_weather();
    let humidity = cw.y;
    let conv_lift = diurnal_convection() * (1.0 - 0.80 * stratus) * smoothstep(0.22, 0.32, humidity);
    let slider_bias = max(cloud_cover - 0.55, 0.0) * 0.24;
    let rh_eff = clamp(humidity + 0.08 * conv_lift + slider_bias + 0.55 * rain_cloud() + 0.38 * effective_thunder(), 0.0, 0.99);
    // Sundqvist cloud fraction: f = 1 - sqrt((1 - RH) / (1 - RH_crit)) above critical RH.
    let rh_crit = mix(0.28, 0.22, stratus);
    let excess = clamp((rh_eff - rh_crit) / max(1.0 - rh_crit, 0.1), 0.0, 1.0);
    let base_frac = 1.0 - sqrt(max(1.0 - excess, 0.0));
    let spread_gate = smoothstep(0.18, 0.34, rh_eff);
    let spread = (0.12 + 0.10 * weather_wind() + 0.06 * conv_lift) * spread_gate;
    let lo = clamp(base_frac * (0.68 + 0.24 * stratus) - spread * 0.35, 0.0, 1.0);
    let hi = clamp(base_frac * (1.08 + 0.18 * stratus) + spread, lo, 1.0);
    return min(vec2(1.0), vec2(lo, hi) * (cloud_cover / 0.55));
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
    let rain = rain_cloud();
    let thunder = effective_thunder();
    let cycle = weather_cycle();
    let cycle_shift = vec2(cos(cycle), sin(cycle)) * 0.025;

    // 1. Macro synoptic pressure & frontal systems (mesoscale 3-7 km corridors so players see
    //    both sunlit open-sky clearings and lush multi-kilometer cumulus banks within view).
    //    weather-noise.png .r has p10~0.34..p90~0.66; .a has p10~0.42..p90~0.65.
    let warp_r = smoothstep(0.32, 0.68, weather_map_noise(coord * 0.000024 + vec2(0.13, -0.27) + cycle_shift).r) - 0.5;
    let warp_a = smoothstep(0.40, 0.66, weather_map_noise(coord * 0.000028 + vec2(-0.31, 0.19) - cycle_shift).a) - 0.5;
    let syn_p = coord + vec2(warp_r, warp_a) * 1650.0;
    let front_a = smoothstep(0.32, 0.68, weather_map_noise(syn_p * 0.000026 + vec2(0.07, 0.31) - cycle_shift * 0.5).r);
    let front_b = smoothstep(0.32, 0.68, weather_map_noise((CLOUD_ROTATION * syn_p) * 0.000052 + vec2(-0.41, 0.19)).r);
    let synoptic = smoothstep(0.16, 0.84, 0.54 * front_a + 0.46 * front_b);
    // Active rain/thunder brings frontal moisture directly overhead instead of leaving a 5 km hole.
    let storm_front = clamp(rain * 0.85 + thunder * 0.80, 0.0, 1.0);
    let eff_synoptic = clamp(mix(synoptic, max(synoptic, 0.58 + 0.34 * synoptic), storm_front), 0.0, 1.0);

    // 2. Spatially varying Cloud Type field (B channel): smooth kilometer-scale weather regimes
    //    using low-frequency .r & .a (never high-freq .g -> zero narrow stalagmite spikes!).
    //    Different quadrants of the 16 km sky naturally host stratus/stratocumulus rolls,
    //    cumulus humilis, mediocris cloud streets, congestus towers, and broad storm anvils.
    let type_p = CLOUD_ROTATION * (coord - vec2(warp_r, warp_a) * 1200.0);
    let type_macro = smoothstep(0.32, 0.68, weather_map_noise(type_p * 0.000026 + vec2(0.53, -0.17) + cycle_shift * 0.8).r);
    let type_meso = smoothstep(0.40, 0.66, weather_map_noise(coord * 0.000048 + vec2(-0.29, 0.61)).a);
    let type_spread = smoothstep(0.14, 0.86, mix(type_macro, type_meso, 0.30));
    let instability = clamp(0.46 + 0.34 * temp + 0.22 * humidity - 0.32 * stratus_g, 0.12, 1.0);
    var ctype = clamp(type_spread * (0.76 + 0.26 * instability) - 0.14 * stratus_g, 0.04, 0.84);

    // Broad multi-kilometer convective storm systems punch into [0.84, 1.00] (Cb anvils).
    // On clear sunny days (rain=0, thunder=0), cap peak convective towers around majestic
    // sunlit cumulus congestus (~0.78) instead of black supercell thunderstorm walls.
    let cell_seed = smoothstep(0.32, 0.68, weather_map_noise(syn_p * 0.000038 + vec2(-0.37, -0.51)).r);
    let storm_nucleus = smoothstep(0.76 - 0.30 * rain - 0.24 * thunder, 0.96 - 0.22 * rain,
        0.56 * cell_seed + 0.44 * front_b);
    let storm_cap = mix(0.76, 1.00, clamp(rain * 0.85 + thunder * 0.90, 0.0, 1.0));
    ctype = mix(ctype, clamp(0.82 + 0.18 * storm_nucleus, 0.0, storm_cap),
        storm_nucleus * (0.50 + 0.50 * max(instability * 0.65, max(rain, thunder))));
    let nimbo_pull = rain * (1.0 - storm_nucleus) * (1.0 - smoothstep(0.28, 0.68, ctype));
    ctype = mix(ctype, 0.14, nimbo_pull * 0.58);
    ctype = mix(ctype, max(ctype, 0.86), thunder * smoothstep(0.24, 0.66, eff_synoptic) * 0.78);
    // Dry high-pressure subsidence keeps normal sunny days in classic fair-weather cumulus
    // humilis/mediocris (ctype <= 0.58) while humid/stormy regimes build congestus & Cb anvils.
    let dry_cap = smoothstep(0.34, 0.64, humidity + 0.55 * max(rain, thunder));
    ctype = min(mix(min(ctype, 0.58), ctype, dry_cap), storm_cap);

    // 3. Multi-morphology horizontal Coverage (R channel) matched to local cloud type:
    //    Distinct, plump 300-550 m cumulus clusters separated by crisp open blue sky.
    let flow = normalize(cloud_drift(1.0, 0u) + vec2(0.001, 0.0));
    let cross_v = vec2(-flow.y, flow.x);
    let u_wind = dot(coord, flow);
    let v_wind = dot(coord, cross_v);

    let puffs_a = smoothstep(0.35, 0.69, weather_map_noise(coord * 0.00021).a);
    let puffs_b = smoothstep(0.30, 0.70, weather_map_noise((CLOUD_ROTATION * coord) * 0.00038 + vec2(0.23, 0.47)).r);
    let puffs = smoothstep(0.12, 0.88, 0.58 * puffs_a + 0.42 * puffs_b);

    // Subtle organic wind-drift alignment (never extreme hot-dog stretching).
    let street_warp = warp_r * 220.0;
    let streets_n = smoothstep(0.36, 0.70, weather_map_noise(vec2((u_wind + street_warp) * 0.00016, (v_wind + street_warp * 0.45) * 0.00024)).a);
    let streets_c = clamp(0.76 * puffs + 0.24 * streets_n, 0.0, 1.0);
    let street_zone = smoothstep(0.45, 0.80, type_meso) * smoothstep(0.25, 0.65, wind)
        * smoothstep(0.24, 0.44, ctype) * (1.0 - smoothstep(0.60, 0.78, ctype));
    let cumulus_shape = mix(puffs, streets_c, street_zone * 0.32);

    // Cellular stratocumulus undulatus decks with organic breaks.
    let roll_wave = 0.5 + 0.5 * sin(v_wind * 0.0014 + warp_r * 4.2 + puffs_a * 2.6);
    let strat_shape = clamp(0.66 * puffs + 0.14 * roll_wave + 0.20 * front_b, 0.0, 1.0);

    // Broad convective storm cores (wide bases, never narrow pinpricks).
    let tower_shape = clamp(0.58 * puffs + 0.42 * cell_seed, 0.0, 1.0);

    let w_strat = 1.0 - smoothstep(0.15, 0.34, ctype);
    let w_tower = smoothstep(0.66, 0.88, ctype);
    let w_cum = clamp(1.0 - w_strat - w_tower, 0.0, 1.0);

    let cover_range = cumulus_coverage_range(stratus_g * 0.55);
    let parcel_cover = mix(cover_range.x, cover_range.y, eff_synoptic);
    let cover_boost = clamp(parcel_cover + 0.28 * rain + 0.20 * thunder, 0.0, 0.985);
    if cover_boost <= 0.001 {
        return vec4(0.0, 0.0, ctype, 0.35);
    }

    // Crisp full-bodied cumulus cores (0.75..1.00 inside clouds, 0.0 in clear blue sky between them),
    // spanning the full Sundqvist cycle from near-clear high-pressure skies to broken/overcast decks.
    let cum_thresh = clamp(0.96 - 0.90 * cover_boost, 0.08, 0.97);
    let cov_cum = smoothstep(cum_thresh, min(cum_thresh + 0.30, 0.995), cumulus_shape)
        * smoothstep(0.0, 0.14, cover_boost);

    let strat_field = clamp(0.60 * strat_shape + 0.40 * eff_synoptic, 0.0, 1.0);
    let strat_thresh = clamp(0.95 - 0.88 * cover_boost, 0.08, 0.97);
    var cov_strat = smoothstep(strat_thresh, min(strat_thresh + 0.30, 0.995), strat_field)
        * smoothstep(0.0, 0.14, cover_boost);
    let break_hole = smoothstep(0.76, 0.96, 1.0 - puffs_a) * smoothstep(0.20, 0.82, w_strat) * (1.0 - 0.55 * storm_front);
    cov_strat *= (1.0 - 0.75 * break_hole);

    let tower_thresh = clamp(0.88 - 0.76 * cover_boost - 0.16 * storm_nucleus, 0.08, 0.92);
    let cov_tower = smoothstep(tower_thresh, min(tower_thresh + 0.30, 0.98), tower_shape)
        * smoothstep(0.0, 0.14, cover_boost);

    var coverage = clamp(w_strat * cov_strat + w_cum * cov_cum + w_tower * cov_tower, 0.0, 1.0);
    let cover_gain = clamp(cloud_cover / 0.55, 0.0, 1.85);
    coverage = clamp((coverage * cover_gain) / (1.0 + max(cover_gain - 1.0, 0.0) * coverage), 0.0, 1.0);

    // Subtle Cumulus Fractus cotton tufts clinging near active cumulus flanks on fair-weather days.
    let frac_p = CLOUD_ROTATION * coord;
    let frac_env = smoothstep(0.42, 0.76, puffs_a) * (1.0 - 0.85 * storm_front);
    let frac_cell = smoothstep(0.44, 0.74, weather_map_noise(frac_p * 0.00042 + vec2(0.17, -0.53)).a);
    let cov_fractus = smoothstep(0.66, 0.96, frac_cell) * frac_env * smoothstep(0.10, 0.32, cover_boost)
        * (1.0 - 0.75 * w_strat) * 0.24;
    if cov_fractus > coverage {
        let frac_dom = clamp((cov_fractus - coverage) / max(cov_fractus, 1e-4), 0.0, 1.0);
        ctype = mix(ctype, min(ctype, 0.26), frac_dom * 0.80);
        coverage = cov_fractus;
    }

    // 4. Precipitation / Liquid-Water Absorption (G channel):
    //    Reserved for genuine heavy storm / cumulonimbus cores and rain fronts so sunny
    //    humilis, mediocris, and sunlit congestus towers stay luminous white with cool blue shadows.
    let conv_precip = smoothstep(0.82, 0.96, ctype) * smoothstep(0.56, 0.90, coverage);
    let strat_precip = w_strat * smoothstep(0.76, 0.96, coverage) * smoothstep(0.65, 0.95, humidity) * (0.25 + 0.75 * storm_front);
    let local_precip = clamp(max(conv_precip * 0.78, strat_precip * 0.35) * (0.45 + 0.55 * humidity), 0.0, 1.0);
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
    let base_ramp = smoothstep(0.0, mix(0.22, 0.12, stratus), height);
    let top_taper = 1.0 - smoothstep(mix(0.45, 0.35, stratus), 1.0, height);
    let dome_cut = smoothstep(0.22, 0.98, height) * mix(0.56, 0.28, stratus);
    let layer_env = mix(1.0, base_ramp * top_taper, stratus * 0.75);
    return max(0.0, cover * layer_env - dome_cut) * base_ramp * mix(1.0, top_taper, 0.35);
}

fn cumulus_height_scale(stratus: f32) -> f32 {
    let cover = cumulus_coverage_range(stratus);
    let mean_cov = mix(cover.x, cover.y, 0.70);
    return mix(1.55, 0.82, smoothstep(0.35, 0.65, mean_cov));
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
    let step_size = travel * (1.0 / 3.0);
    var optical_depth = 0.0;
    for (var i = 0u; i < 3u; i += 1u) {
        let point = world + light * (start + (f32(i) + 0.5) * step_size);
        let w = sample_weather_map(aux_tex, wm_meta, point.xz);
        let dp = nubis_dimensional_profile_weather(point, point.y, w).x;
        optical_depth += max(0.0, dp - 0.085) * step_size * (1.0 + 0.55 * w.g);
    }
    return mix(1.0, exp(-0.040 * optical_depth), 0.82 * smoothstep(0.05, 0.15, light.y));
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
        let step_size = travel * (1.0 / 3.0);
        var optical_depth = 0.0;
        for (var i = 0u; i < 3u; i += 1u) {
            let point = world + light * (start + (f32(i) + 0.5) * step_size);
            let w = weather_map_synthesize(point.xz);
            let dp = nubis_dimensional_profile_weather(point, point.y, w).x;
            optical_depth += max(0.0, dp - 0.085) * step_size * (1.0 + 0.55 * w.g);
        }
        return mix(1.0, exp(-0.040 * optical_depth), 0.82 * smoothstep(0.05, 0.15, light.y));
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
    let rain_fade = 1.0 - 0.33 * rain_cloud();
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

// High-altitude ice-crystal cirrus & mesospheric noctilucent shells above the
// unified Nubis3 troposphere (CLOUD_BASE = 168.0 .. CLOUD_TOP = 648.0 in common.wgsl).
const CIRRUS_BASE: f32 = 740.0;
const CIRRUS_TOP: f32 = 890.0;
const NOCTILUCENT_ALT: f32 = 980.0;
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

fn mid_stratus() -> f32 {
    return smoothstep(0.54, 0.14, cloud_weather().x) * smoothstep(0.75, 0.18, weather_wind());
}

// Mid-tropospheric cloud fraction for altocumulus undulatus (mackerel sky) & altostratus veils
// embedded natively inside the unified Nubis3 troposphere (Y = 390..495 m).
fn mid_coverage(stratus: f32) -> vec2<f32> {
    let cw = cloud_weather();
    let rh = clamp(cw.y + max(cloud_cover - 0.55, 0.0) * 0.24 + 0.48 * rain_cloud() + 0.30 * effective_thunder(), 0.0, 0.99);
    let excess = clamp((rh - 0.20) / 0.80, 0.0, 1.0);
    let sundqvist = 1.0 - sqrt(max(1.0 - excess, 0.0));
    let wind = weather_wind();
    // Transitional synoptic regime gate: altocumulus/altostratus appear ~25-30% of the
    // 8-day weather cycle (ahead of fronts / humid mornings) rather than every sunny afternoon.
    let mid_dry_gate = smoothstep(0.26, 0.44, rh);
    let regime_wave = 0.5 + 0.5 * sin(weather_cycle() * 2.0 + 1.1);
    let mid_regime = smoothstep(0.58, 0.90, regime_wave + 0.35 * smoothstep(0.55, 0.90, rh));
    let ac_scale = clamp((0.26 * mid_dry_gate + 0.62 * sundqvist) * smoothstep(0.12, 0.62, wind + 0.14) * mid_regime, 0.0, 0.95);
    let as_scale = clamp((0.22 * mid_dry_gate + 0.68 * sundqvist) * smoothstep(0.15, 0.60, rh * (0.50 + 0.50 * wind)) * mid_regime, 0.0, 0.95);
    let lo = mix(ac_scale * 0.22, as_scale * 0.42, stratus);
    let hi = mix(ac_scale * 0.92, as_scale * 0.88, stratus);
    return clamp(vec2(lo, hi) * clamp(cloud_cover / 0.55, 0.0, 1.35), vec2(0.0), vec2(1.0));
}

// Unified Nubis3 Tropospheric Dimensional Profile (168..648 m, 480 m continuous domain).
// Returns vec3(dim_profile, detail_type, local_h):
//   - Continuously morphs across all convective/stratiform regimes via Weather Map (R,G,B,A):
//       B = 0.00 (Stratus/Stratocumulus): flat layered sheet 168..248 m
//       B = 0.30 (Cumulus Humilis):       fair-weather cotton puffs 192..285 m
//       B = 0.55 (Cumulus Mediocris):     bulbous billows & cloud streets 180..350 m
//       B = 0.78 (Cumulus Congestus):     tall bubbling cauliflower towers 172..495 m
//       B = 0.95 (Cumulonimbus Incus):    brooding 168 m base -> wide flat-topped anvil 510..635 m
//   - Natively embeds mid-tropospheric Kelvin-Helmholtz altocumulus undulatus & altostratus
//     (415..555 m) inside the same volume for single-march evaluation & true 3D inter-altitude shadows.
fn nubis_dimensional_profile_weather(world: vec3<f32>, altitude: f32, weather: vec4<f32>) -> vec3<f32> {
    let h_raw = (altitude - CLOUD_BASE) / (CLOUD_TOP - CLOUD_BASE);
    if h_raw <= 0.0 || h_raw >= 1.0 {
        return vec3(0.0);
    }

    let coverage = weather.r;
    let precip = weather.g;
    let ctype = weather.b;
    let base_lift = weather.a;
    let wind = weather_wind();

    var conv_dp = 0.0;
    var conv_detail = 0.5;
    var conv_h = h_raw;

    if coverage > 0.001 {
        let stratus_local = 1.0 - smoothstep(0.05, 0.22, ctype);
        let drift_xz = world.xz + cloud_drift(frame.time, 0u);
        // Broad smooth convective turret domes (~300 m & ~190 m wavelength using low-freq .r/.a,
        // NEVER high-freq .g -> broad rounded cauliflower heads with zero vertical needle spikes!).
        let tn_a = smoothstep(0.32, 0.68, weather_map_noise(drift_xz * 0.00048 + vec2(0.19, -0.41)).r);
        let tn_b = smoothstep(0.40, 0.66, weather_map_noise((CLOUD_ROTATION * drift_xz) * 0.00062 + vec2(-0.33, 0.27)).a);
        let turret_n = clamp(0.56 * tn_a + 0.44 * tn_b, 0.0, 1.0);

        // Organic slightly undulating condensation base (no ruler-flat knife cut).
        let base_undul = (1.0 - coverage) * 0.024 + (0.5 - turret_n) * 0.018;
        let h_min = clamp(
            mix(0.0, 0.11, base_lift * (1.0 - smoothstep(0.45, 0.78, ctype)) * (1.0 - 0.85 * precip))
            + base_undul * (1.0 - 0.65 * stratus_local),
            0.0, 0.18,
        );

        // Natural photographic cloud proportions inside the 480 m troposphere (Y = 168..648):
        //   Stratus (B=0.0):       ~95-125 m thick layered deck
        //   Cumulus Humilis (0.3): ~135-185 m tall plump fair-weather cumulus
        //   Cumulus Mediocris(0.5):~195-260 m tall billowing afternoon cumulus
        //   Congestus (0.78):      ~290-365 m tall multi-turret towers
        //   Cumulonimbus (0.95):   ~400-465 m tall storm supercells with spreading anvil
        let regime_lo = mix(0.21, 0.38, smoothstep(0.0, 0.35, ctype));
        let regime_mid = mix(0.45, 0.74, smoothstep(0.42, 0.80, ctype));
        let regime_hi = mix(regime_mid, 0.97, smoothstep(0.78, 0.96, ctype));
        let regime_top = clamp(mix(regime_lo, regime_hi, smoothstep(0.28, 0.70, ctype)), h_min + 0.16, 1.0);

        // Steep-walled, flat-based, multi-turret cumulus column (never a 45-deg triangular volcano):
        let skirt_roll = smoothstep(0.0, 0.22, coverage);
        let dome_energy = clamp((0.52 + 0.48 * skirt_roll) * (0.60 + 0.48 * turret_n), 0.34, 1.0);
        let eff_height = mix(dome_energy, 0.78 + 0.22 * coverage, stratus_local);
        let h_max = clamp(h_min + max(regime_top - h_min, 0.14) * eff_height, h_min + 0.12, 1.0);

        let h = (h_raw - h_min) / (h_max - h_min);
        if h > 0.0 && h < 1.0 {
            let anvil_amt = smoothstep(0.74, 0.96, ctype) * smoothstep(0.38, 0.76, coverage);

            // Power-law anvil spreading (Nubis 2017/2022 & RDR2): raising coverage^p (p < 1) near
            // the tropopause flares storm tops organically outward while staying 0 outside storms.
            let anvil_spread = anvil_amt * smoothstep(0.54, 0.88, h);
            let eff_cov = pow(clamp(coverage, 0.0, 1.0), mix(1.0, 0.36, anvil_spread));

            // Crisp physical LCL condensation base + steep rounded convective column + bumpy top.
            let bottom_grad = smoothstep(0.0, mix(0.11, 0.08, max(stratus_local, precip * 0.65)), h);
            let top_grad = 1.0 - smoothstep(mix(0.56, 0.40, stratus_local), 1.0, h);
            let anvil_top = 1.0 - smoothstep(0.84, 1.0, h);
            let eff_top = mix(top_grad, max(top_grad, anvil_top), anvil_amt * 0.90);

            let stratus_profile = ease_out(clamp(2.0 * h, 0.0, 1.0)
                * cloud_linear(0.0, 0.12, h) * cloud_linear(0.0, 0.55, 1.0 - h));
            let belly = 1.0 + 0.14 * sin(h * PI) * (1.0 - stratus_local);
            let shaped = mix(eff_cov * belly * (0.86 + 0.20 * turret_n), clamp(eff_cov * stratus_profile, 0.0, 1.0), stratus_local);
            let taper = smoothstep(0.52, 1.0, h) * mix(0.24, 0.14, stratus_local) * (1.0 - 0.85 * anvil_spread);

            // True 3D storm SDF modifiers (Nubis3 / Stormscapes, gated strictly to severe Cb cells):
            //  - Hanging 3D mammatus pouches bulging downward beneath spreading anvil shelves
            //  - Central overshooting convective turret punching softly above the flat anvil cap
            var storm_3d = 0.0;
            if anvil_amt > 0.04 {
                if h > 0.42 && h < 0.78 {
                    let mam_band = smoothstep(0.42, 0.56, h) * (1.0 - smoothstep(0.66, 0.78, h));
                    let mam_p = drift_xz * 0.0024;
                    let pouch_a = weather_map_noise(mam_p).a;
                    let pouch_b = weather_map_noise(CLOUD_ROTATION * mam_p * 1.45 + vec2(0.37, -0.29)).r;
                    let pouch_lobe = smoothstep(0.36, 0.84, 0.60 * pouch_a + 0.40 * pouch_b);
                    storm_3d += 0.16 * anvil_amt * mam_band * (pouch_lobe * pouch_lobe);
                }
                if h > 0.78 && coverage > 0.58 {
                    let core_over = smoothstep(0.58, 0.88, coverage);
                    let over_dome = smoothstep(0.78, 0.90, h) * (1.0 - smoothstep(0.94, 1.0, h));
                    storm_3d += 0.15 * anvil_amt * core_over * over_dome;
                }
            }

            let edge_grad = max(0.0, shaped - taper + storm_3d) * bottom_grad * eff_top;
            conv_dp = clamp(edge_grad * (1.08 + 0.08 * precip), 0.0, 0.90);

            if conv_dp > 0.0 {
                // Keep cumulus & congestus flanks and crowns strongly billowy (low conv_detail = crisp
                // 3D Worley cauliflower lobes), reserving wispy curl noise for bases, stratus & anvils.
                let base_wisp = 1.0 - smoothstep(0.03, 0.16, h);
                let anvil_wisp = anvil_amt * smoothstep(0.70, 0.95, h);
                let top_billow = smoothstep(0.14, 0.86, h) * (1.0 - 0.82 * stratus_local) * (1.0 - 0.78 * anvil_wisp);
                conv_detail = clamp(
                    max(base_wisp * 0.58, max(stratus_local * 0.78, anvil_wisp * 0.88))
                    - 0.42 * top_billow + 0.10 * wind * smoothstep(0.76, 1.0, h),
                    0.0, 1.0,
                );
                conv_h = h;
            }
        }
    }

    // Mid-tropospheric Kelvin-Helmholtz altocumulus undulatus & altostratus (Y = 425..495 m).
    // Soft, silky-translucent mackerel-sky wavelet bands with a 68 m vertical bell envelope
    // (enough raymarch steps for zero stippling) suppressed under heavy rain/thunderstorms.
    var mid_dp = 0.0;
    var mid_detail = 0.86;
    var mid_h = 0.5;
    let storm_suppress = 1.0 - smoothstep(0.20, 0.65, max(rain_cloud(), effective_thunder()));
    if altitude > 425.0 && altitude < 495.0 && storm_suppress > 0.01 && conv_dp < 0.28 {
        let mid_s = mid_stratus();
        let mcov = mid_coverage(mid_s);
        if mcov.y > 0.001 {
            let span = mix(36.0, 48.0, smoothstep(0.20, 0.80, mcov.y));
            let mh = (altitude - 425.0) / span;
            if mh > 0.0 && mh < 1.0 {
                let p = world.xz + cloud_drift(frame.time, 2u);
                // Use smooth low-frequency .ra (NEVER high-freq .g!) so domain warp stays bijective
                // and never folds over into pinched vertical sine-wave splinters.
                let warp = (weather_map_noise(p * 0.000038 + vec2(-0.27, 0.41)).ra - vec2(0.5)) * 520.0;
                let pw = p + warp;
                let macro_n = smoothstep(0.34, 0.66, weather_map_noise(pw * 0.000046 + vec2(0.17, -0.23)).r);
                let ribbon_n = smoothstep(0.38, 0.66, weather_map_noise((CLOUD_ROTATION * pw) * 0.000085 + vec2(-0.19, 0.37)).a);
                // Sweeping organic mackerel-sky swaths (~25-40% of sky, leaving clear blue corridors).
                let patch_mask = smoothstep(0.46, 0.84, 0.62 * macro_n + 0.38 * ribbon_n);
                if patch_mask > 0.005 || mid_s > 0.25 {
                    // Silky clustered mackerel-sky cloudlet ribbons (~55-95 m soft feathered wavelets).
                    let cell_g = smoothstep(0.24, 0.64, weather_map_noise((CLOUD_ROTATION * pw) * 0.00074 + vec2(0.41, 0.19)).g);
                    let cell_a = smoothstep(0.39, 0.66, weather_map_noise(pw * 0.00108 + vec2(-0.33, 0.51)).a);
                    let wind_dir = normalize(cloud_drift(1.0, 2u) + vec2(0.001, 0.0));
                    let cross_w = dot(pw, vec2(-wind_dir.y, wind_dir.x));
                    let along_w = dot(pw, wind_dir);
                    let undulatus = 0.5 + 0.5 * sin(cross_w * 0.022 + sin(along_w * 0.0048) * 2.4 + macro_n * 2.2);

                    let local_cov = mix(mcov.x, mcov.y, patch_mask);
                    let mid_gate = smoothstep(0.02, 0.22, local_cov);
                    let ac_field = clamp(0.44 * cell_g + 0.32 * cell_a + 0.24 * undulatus, 0.0, 1.0);
                    let ac_lo = clamp(0.86 - local_cov * 0.68, 0.28, 0.88);
                    let ac_cov = smoothstep(ac_lo, min(ac_lo + 0.30, 0.99), ac_field) * patch_mask * mid_gate;
                    let as_lo = clamp(0.88 - local_cov * 0.72, 0.26, 0.90);
                    let as_cov = smoothstep(as_lo, min(as_lo + 0.30, 0.99), 0.60 * macro_n + 0.40 * cell_g)
                        * (0.55 + 0.45 * cell_a) * mid_gate;
                    let bell = sin(mh * PI);
                    let v_env = bell * sqrt(bell);
                    mid_dp = clamp(mix(ac_cov, as_cov, mid_s) * v_env * 0.44 * storm_suppress, 0.0, 0.44);
                    mid_detail = mix(0.84, 0.95, mid_s);
                    mid_h = mh;
                }
            }
        }
    }

    if mid_dp <= 0.001 {
        return vec3(conv_dp, conv_detail, conv_h);
    }
    if conv_dp <= 0.001 {
        return vec3(mid_dp, mid_detail, mid_h);
    }
    let total_dp = clamp(max(conv_dp, mid_dp) + 0.12 * min(conv_dp, mid_dp), 0.0, 0.86);
    let mw = mid_dp / max(conv_dp + mid_dp, 1e-4);
    return vec3(total_dp, mix(conv_detail, mid_detail, mw), mix(conv_h, mid_h, mw));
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

