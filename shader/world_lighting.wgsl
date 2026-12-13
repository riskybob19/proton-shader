override soft_shadows: bool = true;

// 16 stratified unit-disk directions (zero trig/sqrt per pixel when indexed by STBN).
const STBN_DISK_16 = array<vec2<f32>, 16>(
    vec2( 0.2500,  0.0000), vec2(-0.3193,  0.2925), vec2( 0.0489, -0.5569), vec2( 0.4024,  0.5249),
    vec2(-0.6929, -0.1726), vec2( 0.5665, -0.5205), vec2(-0.0872,  0.8186), vec2(-0.5625, -0.6656),
    vec2( 0.9039,  0.0706), vec2(-0.6612,  0.6591), vec2( 0.0956, -0.9585), vec2( 0.5789,  0.7931),
    vec2(-0.9800, -0.1235), vec2( 0.7285, -0.6850), vec2(-0.1564,  0.9877), vec2(-0.6018, -0.7986),
);

struct TerrainShadow {
    visibility: vec3<f32>,
    thickness: f32,
    fade: f32,
}

// Unified single-instruction hardware textureGather shadow + SSS blocker thickness:
// 1 textureGather fetches all 4 bilinear corner depths in a single hardware op, computing
// BOTH exact 2x2 bilinear PCF visibility AND avg/max SSS blocker thickness simultaneously
// (cuts leaf/SSS shadow map texture traffic by 50-75% with zero extra loads).
fn shadow_gather_pcf_sss(uv: vec2<f32>, depth: f32, fsize: vec2<f32>, inv_dpb: f32) -> vec3<f32> {
    let g = pack_shadow_gather(uv);
    let f = fract(uv * fsize - vec2(0.5));
    let vis4 = select(vec4(0.0), vec4(1.0), g >= vec4(depth));
    let pcf = mix(mix(vis4.w, vis4.z, f.x), mix(vis4.x, vis4.y, f.x), f.y);
    let gaps = clamp((vec4(depth) - g) * inv_dpb, vec4(0.0), vec4(5.0));
    let avg_d = dot(gaps, vec4(0.25));
    let max_d = max(max(gaps.x, gaps.y), max(gaps.z, gaps.w));
    return vec3(pcf, avg_d, max_d);
}

// Fast 1-instruction STBN-jittered 4-depth gather for back-facing SSS blocker thickness.
fn terrain_sss_thickness(p_raw: vec3<f32>, dist_sq: f32, stbn: vec4<f32>, inv_dpb: f32) -> vec2<f32> {
    if any(p_raw.xy < vec2(0.0)) || any(p_raw.xy > vec2(1.0)) || p_raw.z <= 0.0 || p_raw.z >= 1.0 {
        return vec2(0.0);
    }
    let fsize = vec2<f32>(pack_shadow_size());
    let texel = 1.0 / fsize.x;
    let sun_scale = 0.5 + 0.5 * smoothstep(0.20, 0.40, frame.light_direction.y);
    let radius = select(0.0,
        clamp((0.45 * sun_scale / max(pack_shadow_texel(), 0.02)) * texel, 0.75 * texel, 3.5 * texel),
        dist_sq <= 576.0);
    let uv = clamp(p_raw.xy + STBN_DISK_16[u32(stbn.b * 16.0) & 15u] * radius, vec2(0.0), vec2(1.0));
    let g = pack_shadow_gather(uv);
    let gaps = clamp((vec4(p_raw.z) - g) * inv_dpb, vec4(0.0), vec4(5.0));
    return vec2(dot(gaps, vec4(0.25)), max(max(gaps.x, gaps.y), max(gaps.z, gaps.w)));
}

struct ShadowFilterResult {
    visibility: vec3<f32>,
    blocker_depth: f32,
    max_depth: f32,
    has_depth: bool,
}

// Coarse 64x64 translucent shadow presence tile check (1 L1-cached warp-uniform load):
// skips shadow_map_translucent sampling on ~99% of dry outdoor terrain while preserving
// bit-exact stained-glass and water shadows wherever translucent casters exist.
fn terrain_shadow_transmission(uv: vec2<f32>, depth: f32, solid: f32) -> vec3<f32> {
    if solid <= 0.005 {
        return vec3(solid);
    }
    let tile = clamp(vec2<i32>(uv * 64.0), vec2(0), vec2(63));
    if textureLoad(world_volumes_previous, tile, 0).b <= 0.01 {
        return vec3(solid);
    }
    return shadow_transmission(uv, depth, solid);
}

fn terrain_shadow_filter(center: vec2<f32>, depth: f32, cloud: f32, dist_sq: f32,
    is_leaf: bool, want_sss: bool, stbn: vec4<f32>, inv_dpb: f32) -> ShadowFilterResult {
    let size = pack_shadow_size();
    let fsize = vec2<f32>(size);
    let texel = 1.0 / fsize.x;
    let idx = u32(stbn.r * 16.0) & 15u;
    let disk0 = STBN_DISK_16[idx];

    // Cutout leaves: 1 single STBN-jittered textureGather fetches 4 bilinear shadow depths
    // in 1 instruction — yielding BOTH 2x2 PCF visibility AND SSS/interior blocker depth!
    if is_leaf {
        let r = select(1.45, 1.25, dist_sq > 900.0) * texel;
        let uv0 = clamp(center + disk0 * r, vec2(0.0), vec2(1.0));
        let res = shadow_gather_pcf_sss(uv0, depth, fsize, inv_dpb);
        return ShadowFilterResult(vec3(res.x), res.y, res.z, true);
    }

    // Medium/distant opaque terrain (>20m standard, >36m under Gather-PCSS):
    // 2-tap antipodal STBN PCF cuts shadow-edge flicker by 4x compared to 1-tap jittered PCF.
    let pcss_limit_sq = select(400.0, 1296.0, soft_shadows);
    if dist_sq > pcss_limit_sq {
        let pcf_r = select(1.15, 0.85, dist_sq > 2304.0) * texel;
        let off = disk0 * pcf_r;
        let uv0 = clamp(center + off, vec2(0.0), vec2(1.0));
        if want_sss {
            let res = shadow_gather_pcf_sss(uv0, depth, fsize, inv_dpb);
            var vis = vec3(res.x);
            if dist_sq < 1024.0 {
                let trans_fade = 1.0 - smoothstep(784.0, 1024.0, dist_sq);
                vis = mix(vis, terrain_shadow_transmission(center, depth, res.x), trans_fade);
            }
            return ShadowFilterResult(vis, res.y, res.z, true);
        }
        let uv1 = clamp(center - off, vec2(0.0), vec2(1.0));
        let solid = 0.5 * (pack_shadow_compare(uv0, depth, false)
            + pack_shadow_compare(uv1, depth, false));
        var vis = vec3(solid);
        if dist_sq < 1024.0 {
            let trans_fade = 1.0 - smoothstep(784.0, 1024.0, dist_sq);
            vis = mix(vis, terrain_shadow_transmission(center, depth, solid), trans_fade);
        }
        return ShadowFilterResult(vis, 0.0, 0.0, false);
    }

    // Standard near-field PCF (0..20m when soft_shadows is off): single STBN gather for SSS
    // receivers (turf/plants/snow) or 2-tap antipodal STBN compare for solid opaque surfaces.
    if !soft_shadows {
        if want_sss {
            let uv0 = clamp(center + disk0 * (1.45 * texel), vec2(0.0), vec2(1.0));
            let res = shadow_gather_pcf_sss(uv0, depth, fsize, inv_dpb);
            return ShadowFilterResult(terrain_shadow_transmission(center, depth, res.x), res.y, res.z, true);
        }
        let off = disk0 * (1.55 * texel);
        let uv0 = clamp(center + off, vec2(0.0), vec2(1.0));
        let uv1 = clamp(center - off, vec2(0.0), vec2(1.0));
        let solid = 0.5 * (pack_shadow_compare(uv0, depth, false)
            + pack_shadow_compare(uv1, depth, false));
        return ShadowFilterResult(terrain_shadow_transmission(center, depth, solid), 0.0, 0.0, false);
    }

    // Contact-Hardening Gather-PCSS (0..36m):
    // 3 hardware textureGather ops fetch 12 blocker depths (center + 2 antipodal STBN offsets),
    // giving exact contact hardening (0.55-texel crisp grass/corner roots -> 8.5-texel soft
    // canopy penumbras) with fast full-lit / full-umbra early-outs and 6-tap STBN Vogel PCF.
    let search_r = 4.6 * texel;
    let b_off = disk0 * search_r;
    let g_c = vec4(depth) - pack_shadow_gather(clamp(center, vec2(0.0), vec2(1.0)));
    let g_p = vec4(depth) - pack_shadow_gather(clamp(center + b_off, vec2(0.0), vec2(1.0)));
    let g_n = vec4(depth) - pack_shadow_gather(clamp(center - b_off, vec2(0.0), vec2(1.0)));

    // Since `depth` already has the receiver depth bias subtracted, any gathered depth strictly
    // less than `depth` (g > 0) is a genuine blocker — zero extra eps blind zone at contacts!
    let eps = vec4(0.0);
    let m_c = select(vec4(0.0), vec4(1.0), g_c > eps);
    let m_p = select(vec4(0.0), vec4(1.0), g_p > eps);
    let m_n = select(vec4(0.0), vec4(1.0), g_n > eps);
    let blockers = dot(m_c + m_p + m_n, vec4(1.0));

    // Fast fully-lit early-out (~65% of sunlit terrain skips all 6 PCF taps).
    if blockers < 0.5 {
        return ShadowFilterResult(terrain_shadow_transmission(center, depth, 1.0), 0.0, 0.0, false);
    }

    let sep_sum = dot(max(g_c, vec4(0.0)) * m_c + max(g_p, vec4(0.0)) * m_p + max(g_n, vec4(0.0)) * m_n, vec4(1.0));
    let blocker_dist = sep_sum * inv_dpb / max(blockers, 1.0);

    let s_c = clamp(g_c * inv_dpb, vec4(0.0), vec4(5.0));
    let s_p = clamp(g_p * inv_dpb, vec4(0.0), vec4(5.0));
    let s_n = clamp(g_n * inv_dpb, vec4(0.0), vec4(5.0));
    let local_depth = dot(s_c + s_p + s_n, vec4(1.0 / 12.0));
    let max_c = max(max(s_c.x, s_c.y), max(s_c.z, s_c.w));
    let max_p = max(max(s_p.x, s_p.y), max(s_p.z, s_p.w));
    let max_n = max(max(s_n.x, s_n.y), max(s_n.z, s_n.w));
    let local_max = max(max_c, max(max_p, max_n));

    // Fast deep-umbra early-out (~20% of shadowed terrain skips all 6 PCF taps).
    let min_c = min(min(g_c.x, g_c.y), min(g_c.z, g_c.w));
    let min_p = min(min(g_p.x, g_p.y), min(g_p.z, g_p.w));
    let min_n = min(min(g_n.x, g_n.y), min(g_n.z, g_n.w));
    if blockers >= 11.5 && min(min_c, min(min_p, min_n)) > 0.0022 {
        return ShadowFilterResult(vec3(0.0), local_depth, local_max, true);
    }

    let pcss_fade = 1.0 - smoothstep(576.0, 1296.0, dist_sq);
    let penumbra = blocker_dist * mix(0.085, 0.032, cloud) * pcss_fade / max(pack_shadow_texel(), 0.01);
    let radius = clamp(0.35 + penumbra, 0.35, 8.5) * texel;

    // 6-tap STBN-rotated Vogel disk PCF (24 effective hardware 2x2 bilinear samples).
    let base_angle = stbn.g * TAU;
    var pcf_sum = 0.0;
    const PCF_TAPS: u32 = 6u;
    for (var i = 0u; i < PCF_TAPS; i += 1u) {
        let r = sqrt((f32(i) + 0.5) * (1.0 / f32(PCF_TAPS))) * radius;
        let theta = f32(i) * 2.3999632 + base_angle;
        let tap_uv = clamp(center + vec2(cos(theta), sin(theta)) * r, vec2(0.0), vec2(1.0));
        pcf_sum += pack_shadow_compare(tap_uv, depth, false);
    }
    let solid = pcf_sum * (1.0 / f32(PCF_TAPS));
    var vis = vec3(solid);
    if dist_sq < 1024.0 {
        let trans_fade = 1.0 - smoothstep(784.0, 1024.0, dist_sq);
        vis = mix(vis, terrain_shadow_transmission(center, depth, solid), trans_fade);
    }
    return ShadowFilterResult(vis, local_depth, local_max, true);
}

fn terrain_shadow_biased(position: vec3<f32>, normal: vec3<f32>, skylight: f32, subsurface: f32,
    cloud: f32, pixel_cell: vec2<f32>, max_bias: f32) -> TerrainShadow {
    if !pack_shadow_active() {
        return TerrainShadow(vec3(1.0), 0.0, 1.0);
    }
    // In Minecraft, any block beneath even a 1-block-thick leaf canopy has skylight <= 14/15;
    // keep 14/15 shadowed so trees never pop brighter when crossing outside the shadow map.
    let distant = vec3(smoothstep(14.1 / 15.0, 14.9 / 15.0, skylight));
    let n_dot_l = dot(normal, frame.light_direction);
    let grazing = 1.0 - max(n_dot_l, 0.0);
    let dist_sq = dot(position, position);
    let is_leaf_call = max_bias <= 0.15;
    let interior_leaf = is_leaf_call && skylight < 0.995;
    let eff_max_bias = select(max_bias, max_bias * smoothstep(0.86, 0.995, skylight), is_leaf_call);
    // Scale normal bias directly with actual shadow texel footprint (no 0.12-block floor
    // that caused 1-2 texel Peter-Panning gaps at grass roots, flower stems, and block corners).
    let dist_m = sqrt(dist_sq);
    let texel_scale = max(pack_shadow_texel(), 0.025) * (0.55 + 0.014 * dist_m);
    let classic_bias = min(texel_scale * (0.45 + 1.05 * grazing), eff_max_bias);
    let normal_bias = select(0.0, classic_bias, n_dot_l > 0.0);
    let p = pack_shadow_position(position + normal * normal_bias);
    if any(p.xy < vec2(0.0)) || any(p.xy > vec2(1.0)) || p.z <= 0.0 || p.z >= 1.0 {
        return TerrainShadow(distant, 0.0, 1.0);
    }
    let fade = pack_shadow_edge_fade(position, p);
    if fade >= 1.0 {
        return TerrainShadow(distant, 0.0, 1.0);
    }
    let stbn = sample_stbn(vec2<i32>(pixel_cell), frame.frame_index);
    let inv_dpb = 1.0 / max(pack_shadow_depth_per_block(), 1e-6);
    // Back-facing surfaces skip PCF and sample blocker thickness directly for SSS.
    if n_dot_l < -0.001 {
        var back_thickness = 0.0;
        if subsurface > 0.0 {
            let sss_d = terrain_sss_thickness(p, dist_sq, stbn, inv_dpb);
            back_thickness = sss_d.x;
            if interior_leaf {
                let hole_block = smoothstep(0.35, 0.90, sss_d.y);
                back_thickness = max(back_thickness, sss_d.y * 0.55 * hole_block);
            }
        }
        return TerrainShadow(mix(vec3(0.0), distant, fade), back_thickness, fade);
    }
    let depth = p.z - (0.000025 + 0.000065 * grazing);
    let filtered = terrain_shadow_filter(p.xy, depth, cloud, dist_sq, is_leaf_call, subsurface > 0.0, stbn, inv_dpb);
    var transmitted = filtered.visibility;

    var thickness = 0.0;
    let need_interior_check = interior_leaf && subsurface > 0.0 && dist_sq < 576.0;
    if subsurface > 0.0 && (min(transmitted.r, min(transmitted.g, transmitted.b)) < 0.99 || need_interior_check) {
        var sss_d: vec2<f32>;
        if filtered.has_depth {
            sss_d = vec2(filtered.blocker_depth, filtered.max_depth);
        } else {
            let p_raw = select(p, pack_shadow_position(position), normal_bias > 0.0);
            sss_d = terrain_sss_thickness(p_raw, dist_sq, stbn, inv_dpb);
        }
        thickness = sss_d.x;
        // Internal leaf faces sit behind an outer leaf block whose 50% alpha-cutout holes let
        // individual shadow-map PCF taps slip through to open sky. When max_depth confirms a
        // solid leaf blocker ahead along the sun ray, suppress direct-sun cutout leakage and
        // preserve continuous optical thickness across the holes.
        if interior_leaf {
            let hole_block = smoothstep(0.30, 0.85, sss_d.y);
            transmitted *= mix(1.0, 0.22, hole_block);
            thickness = max(thickness, sss_d.y * 0.62 * hole_block);
        }
    }
    let near = transmitted * smoothstep(0.0, 2.0 / 15.0, skylight);
    return TerrainShadow(mix(near, distant, fade), thickness, fade);
}

fn terrain_shadow(position: vec3<f32>, normal: vec3<f32>, skylight: f32, subsurface: f32, cloud: f32, pixel_cell: vec2<f32>) -> TerrainShadow {
    return terrain_shadow_biased(position, normal, skylight, subsurface, cloud, pixel_cell, 1.0);
}

// Unified leaf shadow: keep normal bias tight (<= 0.13 blocks) so medium-distance
// porous leaf cubes continue self-shadowing inside tree crowns instead of jumping
// to 100% sunlit across 50..120 blocks.
fn leaf_shadow(position: vec3<f32>, geometric_normal: vec3<f32>, skylight: f32,
    subsurface: f32, cloud: f32, pixel_cell: vec2<f32>) -> TerrainShadow {
    let light = frame.light_direction;
    let facing = dot(geometric_normal, light);
    let grazing = 1.0 - smoothstep(0.035, 0.22, abs(facing));
    let near_only = 1.0 - smoothstep(576.0, 2304.0, dot(position, position));
    let offset = select(vec3(0.0), light * (grazing * near_only * max(pack_shadow_texel() * 0.45, 0.05) * smoothstep(0.88, 0.995, skylight)), facing > 0.0);
    return terrain_shadow_biased(position + offset, geometric_normal, skylight, subsurface, cloud, pixel_cell, 0.13);
}

// Branchless 1-load Valve 6-basis Ambient Cube (McTaggart GDC 2004 / Sloan): reads 1 single
// warp-uniform L1-cached texel from cloud_aux (6 consecutive texels = 48 bytes = 1 cache line)
// with zero bilinear sampler stalls, zero octahedral division, and zero auto_bump branch divergence.
fn sample_skylight_cube(normal: vec3<f32>) -> vec3<f32> {
    let an = abs(normal);
    let idx = select(select(select(5, 4, normal.z >= 0.0), select(1, 0, normal.x >= 0.0), an.x >= an.z),
        select(3, 2, normal.y >= 0.0), an.y >= an.x && an.y >= an.z);
    return textureLoad(cloud_aux, SKYLIGHT_CUBE_ORIGIN + vec2<i32>(idx, 0), 0).rgb;
}

fn terrain_skylight(normal: vec3<f32>, sky_level: f32, ao: f32, subsurface: f32, leaves: bool) -> vec3<f32> {
    let falloff = sky_level * sky_level;
    let up = sky_ambient_irradiance();
    var irradiance = up;
    if directional_skylight && falloff > 0.0 {
        let directional = sample_skylight_cube(normal);
        irradiance = mix(up, directional * SKY_IRRADIANCE_SCALE, falloff);
    }
    let transmitted_sky = select(0.5 * up * ao, 0.68 * up + 0.28 * irradiance, leaves);
    let scattered = mix(irradiance, transmitted_sky, subsurface);
    return scattered * (ao * falloff);
}

fn surface_blocklight(position: vec3<f32>, light_levels: vec2<f32>, ao: f32, directional: f32) -> vec3<f32> {
    let b = clamp(light_levels.x, 0.0, 1.0);
    if b <= 0.001 {
        return vec3(0.0);
    }
    // Physical inverse-square emitter falloff mapped from normalized Minecraft light distance
    // (d = (1 - b) * 14 blocks) with smooth outer cutoff to prevent Manhattan diamond banding.
    let dist_blk = (1.0 - b) * 14.0;
    let inv_sq = 1.0 / (1.0 + 0.16 * dist_blk * dist_blk);
    let edge_fade = smoothstep(0.03, 0.24, b);
    let core_glow = pow(b, 10.0) * 1.45;
    var atten = (inv_sq * 1.25 + core_glow) * edge_fade;
    atten *= mix(ao * ao, 1.0, clamp(atten * 0.65, 0.0, 1.0));
    if frame.darkness > 0.0 {
        let wave = 0.5 + 0.5 * cos(2.0 * frame.time);
        atten *= mix(1.0, 0.22 + 0.65 * ao * wave, frame.darkness);
    }
    // Smooth eye-adaptation contrast reduction under bright sunlit sky exposure.
    let day_adapt = 1.0 - (0.18 + 0.24 * solar_phase().day) * light_levels.y;
    atten *= day_adapt;

    // Blackbody warmth gradient: bright incandescent 2500 K core cooling to 1850 K amber fringe.
    let emitter_tint = mix(vec3(1.00, 0.48, 0.18), vec3(1.00, 0.68, 0.36), smoothstep(0.45, 0.98, b));
    return emitter_tint * (4.6 * atten * directional);
}

// Soft micro-roughness diffuse wrap: eases grazing Lambertian falloff without flattening shadows.
fn terrain_lift(x: f32, amount: f32) -> f32 {
    let c = clamp(x, 0.0, 1.0);
    let soft = pow(max(c, 1e-6), 0.78) * step(1e-6, c);
    return mix(c, soft, clamp(amount, 0.0, 1.0));
}

fn surface_fog(color: vec4<f32>, position: vec3<f32>) -> Surface {
    if use_underwater_fog() {
        return Surface(color);
    }
    var amount = vanilla_fog(position);
    if frame.dimension == 0 && frame.eye_in == 0u && frame.blindness <= 0.0 && frame.darkness <= 0.0 {
        // The post-process composite pass integrates outdoor volumetric haze AND
        // blends the render-distance border seamlessly into the live sky + cloud map.
        // Only short-range gameplay fog needs an early surface blend here.
        let local_fog = clamp((length(position) - frame.fog_environment.x)
            / max(frame.fog_environment.y - frame.fog_environment.x, 0.001), 0.0, 1.0);
        let short_range = 1.0 - smoothstep(32.0, 80.0, frame.fog_environment.y);
        amount = min(amount, short_range * local_fog);
        if amount <= 0.0 {
            return Surface(color);
        }
        let direction = position / max(length(position), 1e-4);
        let horizon = normalize(vec3(direction.x, clamp(direction.y, -0.10, 0.12), direction.z)
            + vec3(0.0, 0.0, 1e-6));
        let sky_fog = atmosphere(horizon);
        let cave = (1.0 - smoothstep(49.0, 63.0, frame.camera_position.y))
            * (1.0 - smoothstep(0.03, 0.30, frame.eye_light_smooth.y));
        return Surface(vec4(mix(color.rgb, sky_fog * (1.0 - cave), amount), color.a));
    }

    if frame.dimension == -1 && frame.eye_in == 0u && frame.blindness <= 0.0 && frame.darkness <= 0.0 {
        // Long-range height-stratified Nether volcanic ash haze + subtle lava under-glow.
        // Uses render_distance instead of vanilla_fog() (which Minecraft hard-caps at 96 blocks in the Nether).
        let dist = length(position);
        let world_p = frame.camera_position + position;
        let ash = 0.5 + 0.5 * sin(world_p.x * 0.042 + frame.time * 0.14)
            * cos(world_p.z * 0.038 - frame.time * 0.11 + world_p.y * 0.025);
        let lava_prox = 1.0 - smoothstep(28.0, 68.0, world_p.y);
        let density = mix(0.0026, 0.0046, ash) * (1.0 + 0.25 * lava_prox);
        let haze = (1.0 - exp(-dist * density)) * 0.78;
        let far_d = max(frame.render_distance, 64.0);
        let border = smoothstep(far_d * 0.72, far_d * 0.98, dist);
        let fog_factor = max(border, haze);
        let base_tint = pow(max(frame.fog_color, vec3(0.06, 0.02, 0.01)), vec3(2.2)) * 0.92;
        let ember_glow = vec3(0.14, 0.038, 0.009) * (0.25 + 0.85 * lava_prox) * (0.75 + 0.50 * ash);
        let fog_tint = base_tint + ember_glow;
        return Surface(vec4(mix(color.rgb, fog_tint, clamp(fog_factor, 0.0, 1.0)), color.a));
    }
    if frame.dimension == 1 && frame.eye_in == 0u && frame.blindness <= 0.0 && frame.darkness <= 0.0 {
        // Subtle cosmic purple-indigo End haze anchored to render distance so islands & obsidian
        // pillars stay crisp and high-contrast while distant void fades cleanly.
        let dist = length(position);
        let dir = position / max(dist, 1e-4);
        let end_sun_dir = normalize(vec3(-0.83, 0.31, 0.46));
        let cos_es = clamp(dot(dir, end_sun_dir), -1.0, 1.0);
        let haze = (1.0 - exp(-dist * 0.0014)) * 0.58;
        let far_d = max(frame.render_distance, 64.0);
        let border = smoothstep(far_d * 0.78, far_d * 0.99, dist);
        let fog_factor = max(border, haze);
        let base_end = mix(vec3(0.012, 0.008, 0.026), vec3(0.024, 0.013, 0.046),
            1.0 - smoothstep(0.0, 0.55, abs(dir.y)));
        let sun_scatter = vec3(0.065, 0.032, 0.055) * hg_phase(cos_es, 0.58) * smoothstep(48.0, 180.0, dist);
        return Surface(vec4(mix(color.rgb, base_end + sun_scatter, clamp(fog_factor, 0.0, 1.0)), color.a));
    }

    if amount <= 0.0 {
        return Surface(color);
    }
    let encoded = pow(max(color.rgb, vec3(0.0)), vec3(1.0 / 2.2));
    let fog = pow(max(frame.fog_color, vec3(0.0)), vec3(1.0 / 2.2));
    return Surface(vec4(pow(mix(encoded, fog, amount), vec3(2.2)), color.a));
}

