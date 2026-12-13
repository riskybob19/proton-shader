override tree_scattering: f32 = 1.0;
override bump_strength: f32 = 0.50;
override labpbr_maps: bool = false;
override labpbr_pom: bool = true;

fn pbr_normal_at(uv: vec2<f32>) -> vec4<f32> {
    return block_normal_map(uv);
}

fn mapped_normal(input: MaterialInput, tangent_normal: vec2<f32>) -> vec3<f32> {
    let tangent = input.tangent.xyz;
    let bitangent = cross(input.normal, tangent) * input.tangent.w;
    let up = sqrt(max(0.0, 1.0 - dot(tangent_normal, tangent_normal)));
    return normalize(tangent * tangent_normal.x + bitangent * tangent_normal.y + input.normal * up);
}

// Fast rational Kubelka-Munk slab (no exp() calls) for diffuse reflection and transmission.
struct FoliageOptics { reflected: vec3<f32>, transmitted: vec3<f32> }

fn foliage_optics(albedo: vec3<f32>, thickness: f32) -> FoliageOptics {
    let r = clamp(albedo, vec3(0.001), vec3(0.999));
    let x = 0.5 * (1.0 / r - r) * thickness;
    let attenuation = 1.0 / (1.0 + x + 0.5 * x * x);
    let a2 = attenuation * attenuation;
    let r2 = r * r;
    let inv_denom = 1.0 / (1.0 - r2 * a2);
    return FoliageOptics(r * (1.0 - a2) * inv_denom, attenuation * (1.0 - r2) * inv_denom);
}

// Physical canopy thickness estimator for foliage outside the shadow map
// (blended smoothly across 104..128 blocks): combines vertex skylight, back-facing
// crown depth, and vertex AO so distant trees never drop to 0-thickness neon glow.
fn estimated_sss_thickness(sky: f32, mesh_ao: f32, signed_no_l: f32) -> f32 {
    let sky_depth = max(1.0 - sky, 0.0) * 8.0;
    let back_depth = max(-signed_no_l, 0.0) * 1.45 + (1.0 - max(signed_no_l, 0.0)) * 0.55;
    let cavity_depth = max(1.0 - mesh_ao, 0.0) * 2.4;
    return min(sky_depth + back_depth + cavity_depth, 4.2);
}

struct SssProfile {
    tint: vec3<f32>,
    absorption: vec3<f32>,
    density_scale: f32,
    amount_scale: f32,
}

// Per-pixel botanical pigment optics for Minecraft plants (separates green stems
// from red/pink/blue/white/golden flower petals within the same sprite).
fn plant_sss_profile(albedo: vec3<f32>) -> SssProfile {
    let c_max = max(albedo.r, max(albedo.g, albedo.b));
    let c_min = min(albedo.r, min(albedo.g, albedo.b));
    let sat = (c_max - c_min) / max(c_max, 1e-4);
    let luma = dot(albedo, frame.luminance);
    // White / cream petals & cobwebs (oxeye daisy, lily of the valley, white tulip, azure bluet):
    // air-filled unpigmented parenchyma transmits warm luminous pearl-white.
    if sat < 0.24 && luma > 0.28 {
        return SssProfile(vec3(1.12, 1.08, 0.98), vec3(0.75, 0.78, 0.88), 0.50, 1.0);
    }
    // Dry woody twigs, autumn leaf litter, brown mushrooms, hanging roots:
    // lignified dry tissue transmits warm amber-ochre with higher optical density.
    if albedo.r > albedo.g * 1.10 && albedo.g > albedo.b * 1.35 && luma < 0.26 && albedo.r < albedo.g * 2.6 {
        return SssProfile(vec3(1.24, 0.92, 0.42), vec3(0.85, 1.05, 1.85), 1.05, 0.72);
    }
    // Red / pink / magenta petals (poppy, pink petals, cactus flower, rose bush, tulips, peony, allium):
    // thin anthocyanin petals absorb green and transmit vivid ruby/rose light.
    if albedo.r > albedo.g * 1.22 && albedo.r > albedo.b * 1.05 {
        return SssProfile(vec3(1.38, 0.72, 0.85), vec3(0.55, 1.35, 0.95), 0.55, 1.0);
    }
    // Blue / violet petals (cornflower, blue orchid, lilac):
    // delphinidin anthocyanin petals absorb red and transmit luminous sky-blue/violet.
    if albedo.b > albedo.r * 1.12 && albedo.b >= albedo.g * 0.92 {
        return SssProfile(vec3(0.78, 0.96, 1.38), vec3(1.35, 0.92, 0.55), 0.55, 1.0);
    }
    // Golden / yellow petals & ripe crops (dandelion, sunflower, ripe wheat):
    // carotenoids absorb blue and transmit brilliant golden-amber light.
    if albedo.r > albedo.b * 1.55 && albedo.g > albedo.b * 1.35 && albedo.r >= albedo.g * 0.88 {
        return SssProfile(vec3(1.38, 1.18, 0.20), vec3(0.65, 0.75, 1.95), 0.65, 1.0);
    }
    // Green grass blades, ferns, saplings, flower stems (chlorophyll a/b + carotenoids):
    // absorbs blue & deep red, peaks warmly at yellow-green (550-575 nm).
    return SssProfile(vec3(1.34, 1.12, 0.22), vec3(0.82, 0.70, 1.75), 0.78, 1.0);
}

// Minecraft-scaled botanical optical profiles (PROSPECT + Ross-Nilson optical-equivalence scaling):
// Real tree crowns (8-15m wide) are compressed ~1.6x..2.6x into Minecraft's 3-7 block crowns.
// To preserve real-world total canopy optical depth (tau_crown = Omega * G * LAI_real),
// density_scale stores true Minecraft-scaled sigma_geom_mc = Omega * G * u_L_real * (D_real / D_mc) [block^-1].
// Zero extra tag slots needed: distinguishes Birch (#80A755) & Spruce (#619961) via vanilla fixed foliage tints.
fn sss_profile(tags: u32, leaves: bool, plant: bool, is_snow: bool, is_sand: bool,
    translucent: bool, albedo: vec3<f32>, tint_rgb: vec3<f32>) -> SssProfile {
    if leaves {
        if (tags & 8192u) != 0u {
            // Cherry blossom (Prunus x yedoensis): real u_L=0.85 m^2/m^3, 1.6x MC pad scale -> LAD_mc=1.36,
            // Omega*G=0.38 -> sigma_geom_mc=0.70 blk^-1 (thin spreading floral pads); C3G absorbs green.
            return SssProfile(vec3(1.18, 0.74, 0.92), vec3(0.50, 1.35, 0.92), 0.70, 0.92);
        }
        let l_max = max(albedo.r, max(albedo.g, albedo.b));
        let l_min = min(albedo.r, min(albedo.g, albedo.b));
        if (l_max - l_min) < 0.22 * max(l_max, 1e-4) {
            // Pale oak (sclerophyll + hanging lichen veil): uniquely low-saturation silver-sage foliage,
            // detected by chroma so tag bit 14 is free for log/trunk blocks.
            return SssProfile(vec3(1.04, 1.02, 0.92), vec3(1.05, 1.04, 1.15), 1.24, 0.78);
        }
        if (tags & 4096u) != 0u {
            // Separate Spruce (#619961 cool conifer tint: b/r ~ 1.0) from Dark Oak (warm forest biome tint).
            let is_spruce = tint_rgb.b > tint_rgb.r * 0.72;
            if is_spruce {
                // Norway spruce (Picea abies, Smolander & Stenberg 2003): high needle u_L=2.20 m^2/m^3,
                // 2.0x MC cone scale -> LAD_mc=4.40, strong shoot clumping Omega*G=0.23 -> sigma_geom_mc=1.30 blk^-1.
                return SssProfile(vec3(1.10, 1.12, 0.38), vec3(1.12, 0.98, 1.85), 1.30, 0.88);
            }
            // Dark oak (closed-canopy Quercus/Fagus): real u_L=1.55, 2.4x scale -> LAD_mc=3.72,
            // high broadleaf Omega*G=0.42 -> sigma_geom_mc=1.58 blk^-1 (densest roofed-forest shade).
            return SssProfile(vec3(1.16, 1.06, 0.26), vec3(1.16, 1.00, 1.98), 1.58, 0.82);
        }
        // Detect Birch via Minecraft's fixed birch colormap tint (#80A755 -> linear ~(0.218, 0.390, 0.090)):
        // Betula pendula has sparse open crowns (real u_L=0.55 m^2/m^3, 2.0x scale -> LAD_mc=1.10,
        // Omega*G=0.39 -> sigma_geom_mc=0.56 blk^-1) so sunlight filters airily through birch canopies.
        let is_birch = abs(tint_rgb.r - 0.218) < 0.055 && abs(tint_rgb.g - 0.390) < 0.065 && abs(tint_rgb.b - 0.090) < 0.035;
        if is_birch {
            return SssProfile(vec3(1.26, 1.12, 0.30), vec3(0.95, 0.78, 1.85), 0.56, 1.0);
        }
        // Oak / Jungle / Acacia / Mangrove / Azalea (Quercus robur broadleaf):
        // real u_L=1.05 m^2/m^3, 2.6x MC crown compression (12m -> 4.6 blk) -> LAD_mc=2.75,
        // Omega*G=0.40 -> sigma_geom_mc=1.12 blk^-1 (conserves real LAI ~ 4.5-5.5 across MC crowns).
        return SssProfile(vec3(1.28, 1.08, 0.24), vec3(1.08, 0.88, 2.05), 1.12, 1.0);
    }
    if plant {
        return plant_sss_profile(albedo);
    }
    if (tags & 256u) != 0u {
        // Grass blocks (turf): dense mat of upright chlorophyll blades over soil;
        // warm golden-chartreuse grazing/backlit glow with crisp shadow falloff.
        return SssProfile(vec3(1.42, 1.15, 0.22), vec3(0.80, 0.68, 1.85), 0.95, 1.0);
    }
    if is_snow {
        // Snow, powder snow & snowy grass blanket (Warren & Brandt 2008 ice optical absorption R > G > B):
        // thin edges remain crisp white while deep snowdrifts shift naturally toward alpine cyan-blue.
        return SssProfile(vec3(0.95, 0.99, 1.06), vec3(1.48, 1.02, 0.68), 1.45, 0.80);
    }
    if (tags & 8u) != 0u {
        // Ice, packed ice, blue ice & frosted ice: glacial absorption (R > G > B) with
        // optical density separated by clarity & chroma without extra tag slots.
        if translucent {
            // Clear ice: crisp pale-aqua transmission & fracture edge glow.
            return SssProfile(vec3(0.86, 1.04, 1.18), vec3(1.55, 0.96, 0.60), 0.52, 1.05);
        }
        if albedo.b > albedo.r * 1.25 {
            // Blue ice: deep glacial sapphire-cyan transmission in icebergs & arches.
            return SssProfile(vec3(0.76, 1.02, 1.28), vec3(1.85, 1.08, 0.52), 0.72, 1.0);
        }
        // Packed ice & frosted ice: bubble-rich milky glacial cyan.
        return SssProfile(vec3(0.88, 1.01, 1.14), vec3(1.58, 1.04, 0.64), 0.95, 0.90);
    }
    if (tags & 128u) != 0u {
        // Slime & honey colloidal gels separated by chroma:
        if albedo.r > albedo.g * 1.15 && albedo.g > albedo.b * 1.6 {
            // Honey block: luminous liquid amber-gold rims shifting to deep burnt-amber core.
            return SssProfile(vec3(1.45, 0.96, 0.18), vec3(0.45, 0.95, 2.40), 0.58, 1.12);
        }
        // Slime block: gelatinous emerald-lime transmission.
        return SssProfile(vec3(0.88, 1.40, 0.42), vec3(1.25, 0.48, 1.80), 0.52, 1.08);
    }
    if is_sand {
        // Sunlit quartz sand grains: subtle warm golden-amber grazing scatter.
        return SssProfile(vec3(1.26, 1.06, 0.68), vec3(0.75, 0.95, 1.55), 1.25, 0.85);
    }
    if (tags & 32u) != 0u || (tags & 32768u) != 0u {
        // Amethyst crystals, emerald/diamond gems, and translucent white quartz/calcite:
        let c_max_p = max(albedo.r, max(albedo.g, albedo.b));
        let c_min_p = min(albedo.r, min(albedo.g, albedo.b));
        let sat_p = (c_max_p - c_min_p) / max(c_max_p, 1e-4);
        if sat_p < 0.14 && c_max_p > 0.55 {
            // White quartz & calcite marble: short-range warm alabaster corner softening.
            return SssProfile(vec3(1.08, 1.03, 0.94), vec3(0.95, 1.08, 1.30), 1.85, 0.72);
        }
        if albedo.b > albedo.g * 1.25 && albedo.r > albedo.g * 1.05 {
            // Amethyst clusters, buds & blocks: deep violet-magenta crystal rim glow.
            return SssProfile(vec3(1.25, 0.72, 1.48), vec3(0.85, 1.65, 0.55), 1.35, 0.95);
        }
        // Emerald, diamond & other translucent gems: crisp short-range jewel scattering.
        return SssProfile(vec3(1.06, 1.10, 1.06), vec3(1.05, 0.95, 1.05), 1.65, 0.80);
    }
    // Glass and LabPBR subsurface solids: neutral pigment-driven transmission.
    return SssProfile(vec3(1.0), vec3(1.0), 1.0, 1.0);
}

// Exact 3D volumetric path length (meters) and local shape openness [0.15, 1.0] through a 1x1x1m voxel:
fn voxel_micro_thickness(position: vec3<f32>, normal: vec3<f32>, tags: u32,
    leaves: bool, plant: bool, is_snow: bool, is_sand: bool, signed_no_l: f32, mesh_ao: f32) -> vec2<f32> {
    let world = position + frame.camera_position;
    let turf = (tags & 256u) != 0u;
    if turf {
        if abs(normal.y) < 0.5 {
            // Thin grass blanket wrapping over the top corner of opaque dirt:
            // light transmits freely across the thin curved top lip (~1 texel above the dirt
            // corner), then attenuates steeply & quadratically as the draped grass is backed
            // directly by opaque soil below. micro.y returns the curved lip-wrap envelope.
            let y_down = 1.0 - fract(world.y - 0.001);
            let d = 0.06 + y_down * 2.4 + (y_down * y_down) * 20.0 + max(1.0 - mesh_ao, 0.0) * 0.45;
            let lip_wrap = (1.0 - smoothstep(0.01, 0.24, y_down)) * clamp(mesh_ao, 0.2, 1.0);
            return vec2(d, lip_wrap);
        }
        // Top grass mat: thin standing micro-blades on open sunlit ground, deeper in block crevices.
        let d = 0.14 + max(1.0 - mesh_ao, 0.0) * 0.65;
        return vec2(d, clamp(mesh_ao, 0.2, 1.0));
    }
    if plant {
        if abs(normal.y) >= 0.5 {
            // Flat ground petals, wildflowers, leaf litter, lily pads, moss carpets:
            // thin horizontal sheet (avoid treating y ~ 0.06 as a thick blade root).
            let d = 0.10 + max(1.0 - mesh_ao, 0.0) * 0.30;
            return vec2(d, clamp(mesh_ao, 0.25, 1.0));
        }
        if (tags & 512u) != 0u {
            // Grass & fern blades: continuous normalized height (0 = thicker root, 1 = thin tip)
            // across both 1-block (short_grass ~0.78m) and 2-block (tall_grass ~1.80m) plants.
            var h = fract(world.y + 0.0005);
            var h_scale = 1.0 / 0.78;
            if (tags & 3072u) != 0u {
                h = 0.5 * (h + select(0.0, 1.0, (tags & 2048u) != 0u));
                h_scale = 1.0 / 0.90;
            }
            let h_n = clamp(h * h_scale, 0.0, 1.0);
            let inv_h = 1.0 - h_n;
            // Smooth root thickening (d = 0.68 at root -> 0.12 at tip) reduces base translucency
            // without turning lower blades opaque black.
            let d = 0.12 + 0.56 * (inv_h * inv_h) + max(1.0 - mesh_ao, 0.0) * 0.35;
            let shape = clamp(mix(0.35, 1.0, smoothstep(0.04, 0.78, h_n)) * mix(0.55, 1.0, mesh_ao), 0.20, 1.0);
            return vec2(d, shape);
        }
        // Vines, hanging moss, sugar cane, kelp, bushes & tall flowers: continuous vertical
        // thickness with zero 1-block fract(y) banding across multi-block hanging curtains.
        let d = 0.18 + max(1.0 - mesh_ao, 0.0) * 0.32;
        return vec2(d, clamp(mesh_ao, 0.25, 1.0));
    }
    if leaves {
        // Treat connected leaf blocks as one continuous 3D canopy volume (no per-block
        // fract() ray-box wrap, which created 1m grid sawtooth seams at connected block borders).
        // Continuous canopy depth comes smoothly from shadow-map raw_macro + vertex AO.
        let d = 0.28 + max(1.0 - mesh_ao, 0.0) * 0.42;
        return vec2(d, clamp(mesh_ao, 0.2, 1.0));
    }
    if is_snow || (tags & 8u) != 0u {
        // Continuous snowdrifts, snowy grass blankets, and connected ice/glacier sheets:
        // avoid per-block fract() borders so flat snowfields and frozen lakes stay seamless.
        let d = 0.16 + max(1.0 - mesh_ao, 0.0) * 0.45;
        return vec2(d, clamp(mesh_ao, 0.2, 1.0));
    }
    if is_sand {
        let d = 0.18 + max(1.0 - mesh_ao, 0.0) * 0.55;
        return vec2(d, clamp(mesh_ao, 0.2, 1.0));
    }
    let local = fract(world + 0.0005);
    let dist_from_center = abs(local - 0.5) * 2.0;
    let an = abs(normal);
    let edge_axes = dist_from_center * (1.0 - step(vec3(0.5), an));
    let edge_prox = max(edge_axes.x, max(edge_axes.y, edge_axes.z));
    let center_weight = 1.0 - edge_prox * edge_prox;
    let back = max(-signed_no_l, 0.0);
    // Slime/honey cubes, gems, quartz & LabPBR translucent solids: crisp corner translucency, dense cores.
    let d = back * (0.15 + 0.60 * center_weight) + max(1.0 - mesh_ao, 0.0) * 0.40;
    let shape = clamp(mix(mesh_ao, 0.35 + 0.65 * edge_prox, 0.50), 0.15, 1.0);
    return vec2(d, shape);
}

// Physically-based PROSPECT + SGGX + Vicini (2021) correlated canopy transmittance + Jendersie & d'Eon (2023)
// Draine/Dual-Lobe HG phase + OpenPBR Fresnel coupling + Jimenez colored multi-bounce AO.
fn terrain_subsurface(albedo: vec3<f32>, amount: f32, sheen_amount: f32,
    profile: SssProfile, shadow: TerrainShadow, position: vec3<f32>, normal: vec3<f32>,
    tags: u32, leaves: bool, plant: bool, is_snow: bool, is_sand: bool, signed_no_l: f32, light_view: f32,
    fresnel_trans: f32, ao: f32, sky: f32, mesh_ao: f32) -> vec3<f32> {
    let eff_amount = amount * profile.amount_scale;
    if eff_amount <= 1e-4 {
        return vec3(0.0);
    }
    let est_macro = estimated_sss_thickness(sky, mesh_ao, signed_no_l);
    let fade_w = clamp(shadow.fade, 0.0, 1.0);
    let raw_macro = mix(max(shadow.thickness, 0.0), est_macro, fade_w);
    let micro = voxel_micro_thickness(position, normal, tags, leaves, plant, is_snow, is_sand, signed_no_l, mesh_ao);
    let micro_depth = micro.x;
    // Each -1/15 skylight step inside a leaf volume represents ~1 block of canopy depth.
    // Use max(raw_macro, sky_canopy) so internal faces behind cutout holes never collapse to
    // outer-shell thickness (~0.0), while shadowed outer undersides never double-count depth.
    let sky_canopy = max(1.0 - sky, 0.0) * 9.5;
    let macro_depth = select(raw_macro, max(raw_macro, sky_canopy * (1.0 - fade_w)), leaves);
    let eff_thickness = macro_depth + micro_depth;

    let luma = dot(albedo, frame.luminance) + 1e-4;
    let tint = clamp(albedo * inverseSqrt(luma), vec3(0.0), vec3(1.0));
    let forward_cos = -light_view;
    let vis_luma = clamp(dot(shadow.visibility, vec3(0.333333)), 0.0, 1.0);
    let is_sakura = leaves && (tags & 8192u) != 0u;
    let is_turf = (tags & 256u) != 0u;
    let is_turf_side = is_turf && abs(normal.y) < 0.5;
    let is_turf_top = is_turf && !is_turf_side;
    let is_glacial = is_snow || (tags & 8u) != 0u;

    // SGGX anisotropic projected area (Heitz / Loubet-Neyret): planophile broadleaf crowns
    // transmit low sunset sun deeper horizontally while staying dense beneath high noon sun.
    var sggx = 1.0;
    if leaves {
        let l_max = max(albedo.r, max(albedo.g, albedo.b));
        let l_min = min(albedo.r, min(albedo.g, albedo.b));
        let is_pale = !is_sakura && (l_max - l_min) < 0.22 * max(l_max, 1e-4);
        let gamma = select(select(1.32, 1.15, profile.density_scale < 0.80), 0.92, (tags & 4096u) != 0u || is_pale);
        let ly = frame.light_direction.y;
        sggx = sqrt(max(1.0 + (gamma * gamma - 1.0) * (ly * ly), 0.25));
    } else if plant {
        let ly = frame.light_direction.y;
        sggx = sqrt(max(1.0 - 0.39 * (ly * ly), 0.40));
    }

    var coeff: vec3<f32>;
    var sqrt_t: vec3<f32>;
    var trans_shallow: vec3<f32>;
    if leaves {
        // Vicini, Jakob & Kaplanyan (SIGGRAPH 2021) correlated clumped transmittance (beta = 0.25)
        // driven directly by Minecraft-scaled sigma_geom_mc (block^-1) and PROSPECT leaf absorptance
        // (Goudriaan 1977 diffuse extinction law — no arbitrary fudge multiplier, 0 exp2/sqrt calls).
        coeff = (vec3(1.18) - 0.42 * tint) * profile.absorption * ((profile.density_scale * sggx) / eff_amount);
        let inv_q = 1.0 / (vec3(1.0) + 0.25 * (coeff * eff_thickness));
        sqrt_t = inv_q * inv_q;
        trans_shallow = sqrt_t * sqrt_t;
    } else {
        coeff = (1.0 - 0.75 * tint) * profile.absorption * ((8.5 * profile.density_scale * sggx) / eff_amount);
        trans_shallow = exp2(-coeff * eff_thickness);
        sqrt_t = sqrt(max(trans_shallow, vec3(0.0)));
    }

    // First-collision factor + continuous canopy-volume gating:
    // inside a connected shadowed canopy (vis_luma -> 0), ALL internal/external leaf faces
    // share unified volumetric scattering instead of turning dark on perpendicular cube seams.
    var single_gate = 1.0;
    var multi_gate = 1.0;
    if leaves {
        let p_col = clamp(eff_thickness * 2.2, 0.28, 1.0);
        let in_volume = smoothstep(0.95, 0.12, vis_luma);
        let back_s = mix(0.10, 1.0, smoothstep(-0.60, 0.30, -signed_no_l));
        let back_m = mix(0.16, 1.0, smoothstep(-0.70, 0.25, -signed_no_l));
        single_gate = p_col * max(back_s, 0.78 * in_volume);
        multi_gate = p_col * max(back_m, 0.88 * in_volume);
    } else if is_turf_side {
        // Grass wrapping over opaque dirt: only the thin curved top lip receives direct
        // backlit transmission; lower draped blades backed by opaque dirt fade steeply.
        let wrap = micro.y;
        single_gate = mix(0.08, 1.0, wrap);
        multi_gate = mix(0.18, 1.0, wrap);
    } else if plant {
        // Gentle overhead-noon SSS restraint + smooth root-to-tip translucency taper (micro.y: 0.35..1.0)
        // prevents grass from blowing out pale under overhead sun while keeping roots naturally lit.
        let is_grass_b = (tags & 512u) != 0u;
        let root_taper = select(1.0, micro.y, is_grass_b);
        let overhead_damp = mix(1.0, 0.55, smoothstep(0.45, 0.88, frame.light_direction.y));
        single_gate = root_taper * overhead_damp;
        multi_gate = root_taper * mix(0.68, 1.0, overhead_damp);
    } else if !is_turf {
        // Air-gap external-occluder rejection: a cliff/building > 3.2m away casting a macro
        // shadow across snow/ice is empty air, not 5m of translucent medium.
        let ext_occ = 1.0 - 0.75 * smoothstep(3.2, 5.0, raw_macro);
        single_gate = ext_occ;
        multi_gate = ext_occ;
    }

    let pos_dist_sq = dot(position, position);
    let dist_damp = select(1.0, mix(1.0, 0.58, fade_w), plant);

    // Phase function: Dual-Lobe HG canopy hot-spot (Kuusk/SAILH) for foliage & plants;
    // broader isotropic + forward scattering for grass-block side overhangs (light enters the
    // sunlit top mat and scatters out through hanging blades at all viewing angles);
    // Jendersie & d'Eon (SIGGRAPH 2023) HG + Draine Mie approximation for snow & ice.
    var phase: f32;
    if leaves || plant {
        let g_fwd = select(0.58, 0.38, is_sakura);
        phase = mix(hg_phase(forward_cos, g_fwd), hg_phase(forward_cos, -0.32), 0.30);
    } else if is_turf_side {
        phase = mix(0.055, hg_phase(forward_cos, 0.58), 0.78);
    } else if is_turf_top || is_sand {
        // Grazing sunlit lawn micro-blades & quartz sand grains transmit strictly forward;
        // looking away from the sun sees diffuse fronts with zero backlit washout.
        phase = hg_phase(forward_cos, select(0.56, 0.48, is_sand));
    } else if is_glacial {
        phase = mix(hg_phase(forward_cos, 0.78), draine_phase(forward_cos, 0.45, 1.0), 0.42);
    } else {
        phase = mix(1.0 / (4.0 * PI), hg_phase(forward_cos, 0.55), 0.52);
    }

    // OpenPBR albedo de-squaring: sunlight is multiplied by albedo / PI downstream, so compensate
    // dark foliage (oak/spruce/dark oak) by 1/sqrt(luma) while keeping bright grass blades balanced.
    let is_grass_b = plant && (tags & 512u) != 0u;
    let decomp_cap = select(select(1.40, 1.55, is_grass_b), 1.85, leaves);
    let albedo_decomp = select(1.0, clamp(inverseSqrt(max(luma, 0.08)), 1.0, decomp_cap), leaves || plant);
    let common_scale = (dist_damp * ease_out(eff_amount) * fresnel_trans * albedo_decomp) * profile.tint;
    // Analytic 1-bounce + correlated multi-bounce prior shared seamlessly across near & far paths.
    let single_sss = ((1.65 * PI * phase * single_gate) * (0.72 * trans_shallow)) * common_scale;
    let multi_sss = ((1.65 * PI * phase * multi_gate) * (0.090 * sqrt_t)) * common_scale;

    var sss = single_sss + multi_sss;
    if sheen_amount > 0.0 {
        // Waxy leaf/blade cuticle sheen: partially compensates downstream albedo multiplication
        // (clamped against dark-channel blowouts) so backlit grass tips and leaf rims catch
        // crisp sun-colored highlights. Taper grass sheen smoothly toward upper tips (micro.y).
        let sheen_ramp = clamp((forward_cos + 0.80) / 0.60, 0.0, 1.0);
        let lip_sheen = micro.y * micro.y;
        let top_sheen = smoothstep(0.15, 0.85, forward_cos) * clamp(profile.amount_scale, 0.0, 1.0);
        let grass_sheen = micro.y * mix(0.45, 1.0, smoothstep(-0.20, 0.65, forward_cos));
        let vine_sheen = mix(0.25, 1.0, smoothstep(-0.15, 0.65, forward_cos))
            * clamp(mesh_ao, 0.25, 1.0) * clamp(profile.amount_scale, 0.0, 1.0) * dist_damp;
        let plant_sheen_gate = select(select(vine_sheen, top_sheen, is_turf_top), grass_sheen, is_grass_b);
        let turf_sheen_gate = select(plant_sheen_gate, lip_sheen, is_turf_side);
        let sheen_gate = select(turf_sheen_gate, single_gate * smoothstep(-0.25, 0.45, -signed_no_l), leaves);
        let max_de = select(2.2, 2.4, leaves || is_turf || is_grass_b);
        let de_mix = select(select(0.26, 0.14, is_turf), select(0.35, 0.28, is_grass_b), leaves || is_grass_b);
        let de_albedo = clamp(mix(profile.tint, vec3(1.0) / (albedo + vec3(0.10)), de_mix), vec3(0.5), vec3(max_de));
        let sheen_strength = select(0.28, 0.30, leaves || is_turf || is_grass_b);
        let sheen = (sheen_strength * de_albedo) * trans_shallow * hg_phase(forward_cos, 0.52) * (sheen_ramp * sheen_gate * fresnel_trans);
        sss += sheen * sheen_amount;
    }
    // Jimenez (SIGGRAPH 2016) colored multi-bounce AO: stops scalar ao^2 from crushing snow hollows
    // and adds natural green-gold / glacial-blue chromaticity inside translucent crevices.
    let rho_ao = clamp(albedo * profile.tint * select(0.82, 0.68, leaves || plant || is_turf_side), vec3(0.05), vec3(0.92));
    let sss_ao = vec3(ao) / max(vec3(1.0) - rho_ao * (1.0 - ao), vec3(0.15));
    var vis_scale = 1.0;
    if is_turf || is_sand {
        let dist_fade = 1.0 - smoothstep(2304.0, 10404.0, pos_dist_sq);
        vis_scale = vis_luma * mix(0.22, 1.0, dist_fade);
    } else if leaves {
        let sky_open = smoothstep(0.45, 0.88, sky);
        vis_scale = mix(1.0, mix(0.52 * sky_open, 1.0, vis_luma), fade_w);
    } else if plant {
        let sky_open = smoothstep(0.55, 0.92, sky);
        vis_scale = mix(1.0, mix(0.12 * sky_open, 1.0, vis_luma), fade_w);
    }
    return sss * (sss_ao * vis_scale);
}

// Danny Chan (SIGGRAPH 2018, Call of Duty: WWII) analytical directional micro-shadowing:
// derives a visibility cone aperture from local AO so crevices and brick mortar fall into
// directional shadow at low sun angles while flat sunlit surfaces stay clean.
fn micro_shadow(no_l: f32, visibility: f32) -> f32 {
    let aperture = inverseSqrt(max(1.0 - clamp(visibility, 0.0, 0.999), 1e-4));
    let ms = clamp(no_l * aperture, 0.0, 1.0);
    return ms * ms;
}

// Portsmouth et al. (EGSR 2025) Energy-Preserving Oren-Nayar (EON) rough diffuse.
// Returns a dimensionless multiplier relative to Lambertian (albedo / PI) so it
// preserves exact energy conservation while adding tactile retro-reflection and
// multi-bounce chroma on rough stone, dirt, sand, wood, and terracotta.
fn eon_diffuse_factor(albedo: vec3<f32>, roughness: f32, no_l: f32, no_v: f32, lo_v: f32) -> vec3<f32> {
    let r = clamp(roughness, 0.0, 1.0);
    if r <= 0.02 {
        return vec3(1.0);
    }
    let mu_i = clamp(no_l, 0.01, 1.0);
    let mu_o = clamp(no_v, 0.01, 1.0);
    let s = lo_v - mu_i * mu_o;
    let t = select(1.0, max(mu_i, mu_o), s > 0.0);
    // 0.5 - 2 / (3 * PI) = 0.2877934
    let a_f = 1.0 / (1.0 + 0.2877934 * r);
    let g_i = mu_i * (0.0571085 + mu_i * (0.4918819 + mu_i * (-0.3321814 + 0.0714430 * mu_i)));
    let g_o = mu_o * (0.0571085 + mu_o * (0.4918819 + mu_o * (-0.3321814 + 0.0714430 * mu_o)));
    let e_i = a_f * (1.0 + r * g_i);
    let e_o = a_f * (1.0 + r * g_o);
    let e_avg = a_f * (1.0 + 0.072508 * r);
    let f_ss = a_f * (1.0 + r * (s / max(t, 0.01)));
    let rho_ms = (albedo * e_avg) / max(vec3(1.0) - albedo * (1.0 - e_avg), vec3(0.05));
    let f_ms = rho_ms * ((1.0 - e_i) * (1.0 - e_o) / max(1.0 - e_avg, 0.05));
    return clamp(vec3(f_ss) + f_ms, vec3(0.55), vec3(1.45));
}

// Karis (UE4 SIGGRAPH 2013) area-light roughness inflation + Hammon (GDC 2017) height-correlated
// Smith GGX visibility + Turquin/Kulla-Conty multi-scattering (0 trig, 0 sqrt calls per pixel).
fn terrain_specular(normal: vec3<f32>, view: vec3<f32>, no_l: f32, roughness: f32, f0: vec3<f32>, conductor: u32, albedo: vec3<f32>) -> vec3<f32> {
    let half_vector = frame.light_direction + view;
    let half_dir = half_vector * inverseSqrt(max(dot(half_vector, half_vector), 1e-8));
    let no_v = max(dot(normal, view), 0.01);
    let no_h = clamp(dot(normal, half_dir), 0.0, 1.0);
    let lo_h = clamp(dot(frame.light_direction, half_dir), 0.0, 1.0);
    let om = 1.0 - lo_h;
    let om2 = om * om;
    // Roughness-attenuated dielectric Fresnel + micro-cavity grazing occlusion:
    // smooth surfaces (wet puddles, glass, ice, polished stone, gems) retain full crisp
    // grazing Fresnel -> 1.0, while rough matte/porous surfaces (grass, dirt, cobble, raw
    // wood, wool) suppress coherent white grazing mirror glare so textures stay saturated.
    let smooth_f = clamp(1.0 - roughness, 0.0, 1.0);
    let sf3 = smooth_f * smooth_f * smooth_f;
    let f_graze = mix(f0, vec3(1.0), sf3);
    var fresnel = mix(f0, f_graze, om2 * om2 * om);
    var rough_dielectric_atten = mix(1.0, 0.22, smoothstep(0.32, 0.82, roughness));
    if conductor >= 230u && conductor <= 237u {
        // Born & Wolf (n, k) already gives the exact physical conductor reflectance spectrum;
        // modulate only gently by texture luminance variation instead of squaring albedo.
        let tex_var = clamp(0.65 + 0.45 * sqrt(max(max(albedo.r, max(albedo.g, albedo.b)), 0.0)), 0.65, 1.10);
        fresnel = conductor_fresnel(conductor, lo_h) * tex_var;
        rough_dielectric_atten = 1.0;
    }

    let alpha = max(0.014, roughness);
    let sin_radius = select(0.018, 0.025, frame.sun_direction.y > -0.02);
    let alpha_eff = clamp(alpha + sin_radius, 0.014, 1.0);
    let a2_base = alpha * alpha;
    let a2_eff = alpha_eff * alpha_eff;
    let denom = no_h * no_h * (a2_eff - 1.0) + 1.0;
    let distribution = a2_base / (PI * denom * denom);
    let visibility = 0.5 / max(mix(2.0 * no_l * no_v, no_l + no_v, alpha_eff), 1e-5);
    let e_ss = 1.0 - alpha * (0.28 + 0.22 * (1.0 - no_v)) * (1.0 - 0.35 * alpha);
    let f_avg = select(f0, albedo, conductor >= 230u && conductor <= 237u);
    let multi_scatter = 1.0 + f_avg * ((1.0 - e_ss) / max(e_ss, 0.25));
    return min(fresnel * multi_scatter * (no_l * distribution * visibility * rough_dielectric_atten), vec3(12.0));
}

// Screen-space tangent-plane light-gradient projection: estimates local torch and skylight
// incidence from precomputed screen derivatives (zero extra texture fetches).
// Micro-relief directional lightmap modulation: illuminates auto-bump / LabPBR normal
// perturbations (shading_normal - geom_normal) along the tangent-plane lightmap gradient.
// Centered strictly at 1.0 with smooth gradient-energy fade so flat faces never exhibit
// quad-diagonal brightness cliffs where per-vertex light gradients cross zero.
fn directional_lightmap_mul(pos_dx: vec3<f32>, pos_dy: vec3<f32>,
    lm_dx: vec2<f32>, lm_dy: vec2<f32>, shading_normal: vec3<f32>,
    geom_normal: vec3<f32>, light_levels: vec2<f32>) -> vec2<f32> {
    let dn = shading_normal - geom_normal;
    if dot(dn, dn) <= 1e-6 {
        return vec2(1.0);
    }
    var factor = vec2(1.0);
    if light_levels.x > 0.08 {
        let g = pos_dx * lm_dx.x + pos_dy * lm_dy.x;
        let g2 = dot(g, g);
        let g_w = smoothstep(1e-7, 1e-4, g2) * smoothstep(0.08, 0.30, light_levels.x);
        if g_w > 0.001 {
            let relief = clamp(dot(g * inverseSqrt(max(g2, 1e-10)), dn), -0.65, 0.65);
            factor.x = 1.0 + 0.42 * g_w * relief;
        }
    }
    if light_levels.y > 0.03 {
        let g = pos_dx * lm_dx.y + pos_dy * lm_dy.y;
        let g2 = dot(g, g);
        let g_w = smoothstep(1e-7, 1e-4, g2) * smoothstep(0.03, 0.25, light_levels.y);
        if g_w > 0.001 {
            let relief = clamp(dot(g * inverseSqrt(max(g2, 1e-10)), dn), -0.65, 0.65);
            factor.y = 1.0 + 0.30 * g_w * relief;
        }
    }
    return factor;
}

// Subtle close-range geometric bevel catchlight along voxel block perimeter edges.
fn block_edge_highlight(position: vec3<f32>, normal: vec3<f32>, dist_sq: f32) -> f32 {
    if dist_sq > 256.0 {
        return 0.0;
    }
    let world = position + frame.camera_position;
    let local = abs(fract(world) - 0.5);
    // Ignore the axis aligned with the face normal so only the 4 perimeter edges highlight.
    let an = abs(normal);
    let edge_axes = local * (1.0 - step(vec3(0.5), an));
    let max_edge = max(edge_axes.x, max(edge_axes.y, edge_axes.z));
    let fade = 1.0 - smoothstep(100.0, 256.0, dist_sq);
    return smoothstep(0.458, 0.494, max_edge) * fade * 0.065;
}

// Flicker-free Nyquist-bandlimited procedural bump & micro-cavity for vanilla 16x16 textures:
// - Avoids dpdx/dpdy on nearest-neighbor albedo (which flickers across 2x2 quads under TAA jitter)
// - Uses exact world-space pixel footprint (fwidth) to bandlimit sub-texel bevels & per-texel tilts
// - Outputs both the perturbed shading normal AND a stable micro-cavity AO for Chan (2018) micro-shadowing
struct AutoBump {
    normal: vec3<f32>,
    cavity: f32,
}

fn auto_bump_footprint(normal: vec3<f32>, pos_dx: vec3<f32>, pos_dy: vec3<f32>) -> f32 {
    var u_axis = vec3(1.0, 0.0, 0.0);
    var v_axis = vec3(0.0, 1.0, 0.0);
    if abs(normal.y) > 0.5 {
        v_axis = vec3(0.0, 0.0, 1.0);
    } else if abs(normal.x) > 0.5 {
        u_axis = vec3(0.0, 0.0, 1.0);
    }
    let fw_x = length(vec2(dot(pos_dx, u_axis), dot(pos_dx, v_axis))) * 16.0;
    let fw_y = length(vec2(dot(pos_dy, u_axis), dot(pos_dy, v_axis))) * 16.0;
    return max(fw_x, fw_y);
}

fn auto_bump_surface(position: vec3<f32>, normal: vec3<f32>, fw: f32,
    value: f32, dist_sq: f32, strength: f32, organic: bool) -> AutoBump {
    let dist_fade = 1.0 - smoothstep(100.0, 576.0, dist_sq);
    let eff = strength * dist_fade;
    let grain_aa = 1.0 - smoothstep(0.32, 0.95, fw);
    if eff <= 0.001 || grain_aa <= 0.001 {
        return AutoBump(normal, 1.0);
    }
    var u_axis = vec3(1.0, 0.0, 0.0);
    var v_axis = vec3(0.0, 1.0, 0.0);
    if abs(normal.y) > 0.5 {
        v_axis = vec3(0.0, 0.0, 1.0);
    } else if abs(normal.x) > 0.5 {
        u_axis = vec3(0.0, 0.0, 1.0);
    }
    let bevel_aa = 1.0 - smoothstep(0.10, 0.42, fw);

    let world = position + frame.camera_position;
    let tex_coord = vec2(dot(world, u_axis), dot(world, v_axis)) * 16.0;
    let cell = floor(tex_coord);
    let local = fract(tex_coord) - 0.5;
    // Analytic 16x16 sub-texel micro-bevel (only active when screen resolves >= ~2.5 px/texel).
    let rim = smoothstep(vec2(0.30), vec2(0.49), abs(local));
    let bevel = sign(local) * rim;
    let grad_bevel = (u_axis * bevel.x + v_axis * bevel.y) * (select(0.15, 0.05, organic) * bevel_aa);

    // Deterministic per-texel micro-tilt (constant across each 16x16 texel -> 100% TAA-stable).
    let block_seed = floor(world + 0.001);
    let h1 = fract(sin(dot(cell, vec2(127.1, 311.7)) + dot(block_seed, vec3(74.7, 19.3, 53.1))) * 43758.5453);
    let h2 = fract(sin(dot(cell, vec2(269.5, 183.3)) + dot(block_seed, vec3(37.2, 91.7, 13.9))) * 43758.5453);
    let tilt = (vec2(h1, h2) - 0.5) * (select(0.08, 0.22, organic) * grain_aa);
    let grad_grain = u_axis * tilt.x + v_axis * tilt.y;

    // Stable micro-cavity visibility for Chan (SIGGRAPH 2018) directional micro-shadowing:
    // darker recessed texels (mortar, cracks, grass blade bases) + micro-bevel seams get
    // crisp directional self-shadowing at oblique sun angles with zero temporal flicker.
    let height_vis = mix(0.68, 1.0, smoothstep(0.16, 0.58, value));
    let seam_occl = 1.0 - max(rim.x, rim.y) * (select(0.22, 0.08, organic) * bevel_aa);
    let cavity = mix(1.0, height_vis * seam_occl, clamp(eff * grain_aa, 0.0, 1.0));

    return AutoBump(normalize(normal + (grad_bevel + grad_grain) * eff), cavity);
}

fn linear_step(edge0: f32, edge1: f32, x: f32) -> f32 {
    return clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
}

// Single-site surface_noise helper for lava (keeps [material] static texture-read count minimal).
fn lava_noise(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(surface_noise, surface_noise_sampler, uv, 0.0).rgb;
}

// Physically-based Minecraft-native Molten Lava Shader:
// Preserves 100% of Minecraft's pixel-art lava texture while driving its thermal state
// with Stora et al. (GI'99) macro convection crusting, flow-shear heating, Planck blackbody
// chromaticity, Stefan-Boltzmann HDR radiance, and basaltic crust rim sheen.
fn shaded_lava(input: MaterialInput) -> vec4<f32> {
    let dist = length(input.position);
    let view = -input.position / max(dist, 1e-5);
    let world = input.position + frame.camera_position;
    let flat = input.normal;
    let side = input.face >= 2u;
    let flowing = side || abs(flat.y) < 0.985;

    // Flow-aware macro coordinates (breaks up 1x1 block uniformity across large lava oceans
    // without replacing Minecraft's crisp pixel-art lava texture).
    let axis_u = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, -1.0), input.face >= 4u);
    let axis_v = select(vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0), side);
    var coord = vec2(dot(world, axis_u), dot(world, axis_v));
    var flow_vel = vec2(0.012, -0.009);
    if side {
        coord = vec2(coord.x * 1.2, coord.y * 0.45);
        flow_vel = vec2(0.0, 0.18);
    } else if flowing {
        let downhill = normalize(flat.xz + vec2(1e-5, 0.0));
        flow_vel = -downhill * 0.07;
    }

    // 1. Extract Minecraft's native pixel-art lava heat & color from input.albedo.
    //    Bright yellow pixels in the vanilla lava texture = hot molten magma;
    //    darker orange/brown pixels = cooler crusted basalt skin.
    let mc_albedo = max(input.albedo.rgb, vec3(0.001));
    let mc_luma = dot(mc_albedo, frame.luminance);
    // Normalize vanilla lava texel brightness into a crisp [0, 1] pixel-art heat map.
    let tex_heat = clamp((mc_luma - 0.14) / 0.62, 0.0, 1.0);

    // 2. Texel-snapped macro tectonic convection (~20-90m scale):
    //    Quantized to Minecraft's 16x16 texel grid so thermal variation aligns cleanly
    //    with the pixel art (zero smooth contour rings or non-pixelated ripples).
    let t = frame.time;
    let p_coord = floor(coord * 16.0) * (1.0 / 16.0);
    let macro_n = lava_noise(p_coord * 0.009 + flow_vel * (t * 0.30));
    let conv_n = lava_noise(p_coord * 0.026 - flow_vel.yx * (t * 0.22) + vec2(0.37, 0.71));

    let magma_river = smoothstep(0.22, 0.82, macro_n.r * 0.65 + conv_n.r * 0.35);
    let pulse = 0.035 * sin(t * 0.72 + macro_n.b * TAU + conv_n.b * 3.0);
    // Stora et al. (1999): flowing streams & vertical lavafalls fracture crust and stay hotter.
    let flow_heat = select(0.0, select(0.16, 0.26, side), flowing);

    // Keep the entire lava sea molten (zero black patches): cooler convection zones
    // glow rich deep volcanic crimson-orange while hotter currents & lavafalls surge
    // up the Planck blackbody curve into bright molten gold.
    let env_temp = clamp(0.54 + 0.34 * magma_river + flow_heat * 0.75 + pulse, 0.48, 1.0);
    let temp = clamp(mix(env_temp * 0.78, 0.58 + 0.42 * env_temp, tex_heat), 0.42, 1.0);

    // Crust mask on cooled, darker texels of the Minecraft lava texture.
    let crust = 1.0 - smoothstep(0.26, 0.66, temp);

    // 3. Physical Planck blackbody emission blended with Minecraft's texture chroma
    //    so pixel-art detail stays crisp while temperature shifts hue & HDR intensity naturally.
    let bb = lava_blackbody(temp);
    let mc_chroma = mc_albedo / max(mc_luma, 0.08);
    let emission = bb * mix(vec3(1.0), clamp(mc_chroma, vec3(0.55), vec3(1.45)), 0.35);

    // 4. Cooled basaltic crust shading on dark pixels (charred rock + subtle glassy Fresnel sheen).
    let env_tint = select(vec3(0.20, 0.08, 0.035),
        pow(max(frame.fog_color, vec3(0.12, 0.04, 0.015)), vec3(2.2)) * 1.35,
        frame.dimension == -1);
    let no_v = clamp(dot(flat, view), 0.0, 1.0);
    let omv_l = 1.0 - no_v;
    let omv_l2 = omv_l * omv_l;
    let fresnel = 0.04 + 0.96 * (omv_l2 * omv_l2);
    let basalt_albedo = mix(vec3(0.038, 0.026, 0.022), mc_albedo * 0.18, 0.5);
    let crust_diffuse = basalt_albedo * (env_tint + vec3(0.18, 0.045, 0.01) * (1.0 - crust));
    let crust_sheen = (env_tint + vec3(0.22, 0.06, 0.012)) * (fresnel * 0.32 * crust);
    let edge_sss = vec3(0.42, 0.04, 0.003) * (crust * smoothstep(0.16, 0.46, temp) * 0.50);

    let final_rgb = crust_diffuse + crust_sheen + edge_sss + emission;
    set_surface(flat, 0.0, lava_surface_payload(tex_heat, temp));
    return vec4(final_rgb, input.albedo.a);
}

struct LabPbrPomResult {
    sample_uv: vec2<f32>,
    map_normal: vec4<f32>,
    pom_shadow: f32,
}

// Isolated helper keeps the 6-step POM + 4-step self-shadow tangent-space loop registers
// strictly scoped so vanilla-texture opaque terrain maintains peak Ada/RDNA warp occupancy.
fn labpbr_pom_march(input: MaterialInput, dist_sq: f32, pom_uv_per_m: f32,
    init_normal: vec4<f32>) -> LabPbrPomResult {
    var sample_uv = input.uv;
    var map_normal = init_normal;
    var pom_shadow = 1.0;
    let tangent = input.tangent.xyz;
    let bitangent = cross(input.normal, tangent) * input.tangent.w;
    let v_dir = -input.position * inverseSqrt(max(dist_sq, 1e-8));
    let tv_z = max(dot(v_dir, input.normal), 0.18);
    let tv_xy = vec2(dot(v_dir, tangent), dot(v_dir, bitangent));
    let pom_fade = 1.0 - smoothstep(256.0, 576.0, dist_sq);
    let max_shift = min(0.055 * pom_uv_per_m * pom_fade, 0.0032);
    let step_uv = clamp(-(tv_xy / tv_z) * (max_shift / 6.0), vec2(-0.0006), vec2(0.0006));
    var cur_h = 1.0;
    var cur_uv = input.uv;
    var hit_h = map_normal.a;
    for (var s = 0u; s < 6u; s += 1u) {
        cur_h -= 1.0 / 6.0;
        cur_uv += step_uv;
        let probe = pbr_normal_at(cur_uv);
        if probe.a >= cur_h {
            sample_uv = cur_uv;
            map_normal = probe;
            hit_h = probe.a;
            break;
        }
    }
    let tl_z = dot(frame.light_direction, input.normal);
    if tl_z > 0.08 && hit_h < 0.96 {
        let tl_xy = vec2(dot(frame.light_direction, tangent), dot(frame.light_direction, bitangent));
        let l_step = clamp((tl_xy / max(tl_z, 0.20)) * (max_shift * 0.25), vec2(-0.0008), vec2(0.0008));
        var sh_h = hit_h;
        var sh_uv = sample_uv;
        var occ = 0.0;
        for (var s = 0u; s < 4u; s += 1u) {
            sh_h += (1.0 - hit_h) * 0.25;
            sh_uv += l_step;
            let h_s = pbr_normal_at(sh_uv).a;
            if h_s > sh_h + 0.02 {
                occ = max(occ, smoothstep(0.02, 0.14, h_s - sh_h) * (1.0 - f32(s) * 0.18));
            }
        }
        pom_shadow = 1.0 - occ * (0.72 * pom_fade);
    }
    return LabPbrPomResult(sample_uv, map_normal, pom_shadow);
}

fn material(input: MaterialInput) -> Surface {
    // Capture screen-space derivatives in uniform control flow, then gate all derivative
    // ALU by distance so distant (>112m) quad-overshaded terrain skips it completely.
    let pos_dx = dpdx(input.position);
    let pos_dy = dpdy(input.position);
    let lm_dx = dpdx(input.light);
    let lm_dy = dpdy(input.light);
    var uv_dx = vec2(0.0);
    var uv_dy = vec2(0.0);
    if labpbr_maps && labpbr_pom {
        uv_dx = dpdx(input.uv);
        uv_dy = dpdy(input.uv);
    }
    let dist_sq = dot(input.position, input.position);
    let near_for_deriv = frame.dimension == 0 && dist_sq <= SHADOW_MAP_DIST_SQ;
    var bump_fw = 1.0;
    if frame.dimension == 0 && input.fluid == 0u && bump_strength > 0.0 && dist_sq < 576.0 {
        bump_fw = auto_bump_footprint(input.normal, pos_dx, pos_dy);
    }
    var pom_uv_per_m = 0.015625;
    if labpbr_maps && labpbr_pom && frame.dimension == 0 && dist_sq < 576.0 && block_pbr_maps() {
        let dp_len = max(length(pos_dx), length(pos_dy));
        let du_len = max(length(uv_dx), length(uv_dy));
        pom_uv_per_m = clamp(du_len / max(dp_len, 1e-5), 0.0005, 0.0625);
    }

    if input.fluid == 2u {
        return surface_fog(shaded_lava(input), input.position);
    }

    if frame.dimension == -1 {
        // Custom Nether shading: biome-tinted cavern fill + warm downward magma-sea bounce
        // + directional face contrast so unlit cliffs never crush to pitch black.
        let albedo = input.albedo.rgb * input.tint.rgb;
        let ao = clamp(input.ao, 0.0, 1.0);
        let directional = (0.86 + 0.14 * input.normal.x) * (0.76 + 0.24 * abs(input.normal.y));
        let fog_tint = pow(max(frame.fog_color, vec3(0.14, 0.06, 0.04)), vec3(2.2));
        let fog_luma = max(dot(fog_tint, frame.luminance), 1e-4);
        let fog_norm = fog_tint / fog_luma;
        let ambient_tint = mix(fog_norm, vec3(1.0), 0.38);
        // Subtle warm bounce from the molten lava sea below onto downward-facing ledges/overhangs.
        let lava_bounce = vec3(1.0, 0.42, 0.16) * (0.09 * (0.5 - 0.5 * input.normal.y));
        let base_amb = (ambient_tint * clamp(0.24 + 0.35 * fog_luma, 0.28, 0.42) + lava_bounce) * mix(0.46, 1.0, ao);
        let ambient = (base_amb + vec3(1.5 * frame.night_vision) * ao) * directional;
        let block = surface_blocklight(input.position, input.light, ao, directional);
        let glow = albedo * (0.65 * input.emission);
        let lit = (albedo / PI) * (ambient + block * 1.15) + glow;
        return surface_fog(vec4(lit, input.albedo.a), input.position);
    }
    if frame.dimension == 1 {
        // Custom End shading: directional End sun + deep violet-indigo ambient + glowing blocklight.
        let albedo = input.albedo.rgb * input.tint.rgb;
        let ao = clamp(input.ao, 0.0, 1.0);
        let directional = (0.9 + 0.1 * input.normal.x) * (0.8 + 0.2 * abs(input.normal.y));
        let end_light_dir = normalize(vec3(-0.83, 0.31, 0.46));
        let end_no_l = clamp(dot(input.normal, end_light_dir), 0.0, 1.0);
        let end_sun_lit = vec3(1.15, 0.82, 0.96) * (terrain_lift(end_no_l, 0.35) * ao * ao * 0.95);
        let end_ambient = vec3(0.24, 0.18, 0.36) * (directional * ao);
        let block = surface_blocklight(input.position, input.light, ao, directional);
        let glow = albedo * (0.65 * input.emission);
        let lit = (albedo / PI) * (end_sun_lit + end_ambient + block) + glow;
        return surface_fog(vec4(lit, input.albedo.a), input.position);
    }
    if frame.dimension != 0 {
        return surface_fog(input.albedo * vec4(input.shaded_tint.rgb * input.lightmap, 1.0), input.position);
    }
    if input.fluid == 1u && input.translucent {
        return surface_fog(refracted_water(input), input.position);
    }

    var albedo = input.albedo.rgb * input.tint.rgb;
    let leaves = (input.tags & 1u) != 0u;
    let cherry_leaves = leaves && (input.tags & 8192u) != 0u;
    if leaves {
        albedo = canopy_albedo(albedo);
        if cherry_leaves {
            // van der Kooi et al. (Proc. R. Soc. B 2016): real flower petals cap at ~45-50%
            // diffuse reflectance because thin mesophyll transmits more light than it reflects.
            albedo = albedo / (vec3(1.0) + 0.36 * albedo);
        }
    }
    let plant = (input.tags & 2u) != 0u;
    // Ordinary distant blocks outside the shadow map skip shadow-map, PBR, wet,
    // and specular work, while matching the near path's foliage optics, cloud
    // shadows, AO contrast, and skylight so there is no visual seam.
    let detailed = (input.tags & 124u) != 0u || input.translucent || (labpbr_maps && block_pbr_maps()) || input.emission > 0.0;
    let outside_shadow_map = !input.translucent && input.emission <= 0.0 && dist_sq > SHADOW_MAP_DIST_SQ;
    if outside_shadow_map || (!pack_shadow_active() && ((!detailed && (leaves || plant || dist_sq > 1024.0))
        || (!input.translucent && input.emission <= 0.0 && dist_sq > 9216.0))) {
        let turf = (input.tags & 256u) != 0u;
        let mesh_ao = clamp(input.ao, 0.0, 1.0);
        let sky = input.light.y;
        let sky2 = sky * sky;
        let leaf_ao_soft = mix(0.15, 0.55, smoothstep(0.86, 0.995, sky));
        let ao = select(mesh_ao, mix(mesh_ao, 1.0, leaf_ao_soft), leaves);
        let view = -input.position * inverseSqrt(max(dist_sq, 1e-8));
        let world_p = input.position + frame.camera_position;
        let an_in = abs(input.normal);
        let wall_axis_f = select(fract(world_p.z), fract(world_p.x), an_in.x > 0.5);
        let is_wall_vine = plant && an_in.y < 0.1 && max(an_in.x, an_in.z) > 0.95
            && min(wall_axis_f, 1.0 - wall_axis_f) < 0.12;
        var vine_wall_dir = vec3(0.0);
        if is_wall_vine {
            if an_in.x > 0.5 {
                vine_wall_dir = vec3(select(1.0, -1.0, wall_axis_f < 0.5), 0.0, 0.0);
            } else {
                vine_wall_dir = vec3(0.0, 0.0, select(1.0, -1.0, wall_axis_f < 0.5));
            }
        }
        let raw_normal = select(input.normal, -input.normal, plant && dot(input.normal, view) < 0.0);
        let normal = select(raw_normal, normalize(mix(raw_normal, vec3(0.0, 1.0, 0.0), select(0.55, 0.15, is_wall_vine))), plant);
        let directional = (0.9 + 0.1 * normal.x) * (0.8 + 0.2 * abs(input.normal.y));
        let signed_no_l = dot(normal, frame.light_direction);
        let no_l = clamp(signed_no_l, 0.0, 1.0);
        let subsurface = select(select(0.0, 0.5, plant), min(tree_scattering, 1.0), leaves);
        let leaf_strength = clamp(tree_scattering / 1.25, 0.0, 1.0);

        if turf {
            // Fast 1-FMA match to near Kubelka-Munk turf_albedo (<0.5% error across the 112m seam).
            albedo = albedo * (vec3(1.0) - 0.30 * albedo);
        } else if (input.tags & 512u) != 0u {
            albedo = albedo * (vec3(1.0) - 0.18 * albedo);
        }

        let light = direct_atmosphere_light() * select(1.0, cloud_shadow(input.position), sky > 0.0);
        var vis = smoothstep(14.1 / 15.0, 14.9 / 15.0, sky);
        var far_core = 0.0;
        if leaves {
            if trunk_leaf_density > 0.001 {
                far_core = trunk_distant_branch_core(mesh_ao, sky, input.normal.y);
            }
            let ao2_m = mesh_ao * mesh_ao;
            let crown_vis = clamp(0.22 + 0.78 * smoothstep(-0.10, 0.62, signed_no_l), 0.22, 1.0)
                * mix(0.38, 1.0, ao2_m);
            vis *= crown_vis * mix(1.0, 0.68, clamp(far_core, 0.0, 1.0));
        }
        let diffuse_term = terrain_lift(no_l, 0.25) * (1.0 - 0.5 * subsurface) * ao * ao;
        // Albedo-tinted regional ground-bounce GI: shadows in snow catch crisp cool bounce,
        // deserts catch warm sandstone bounce, and forests catch soft mossy earth bounce.
        let gnd_bounce_tint = mix(vec3(1.0), regional_ground_albedo() * 3.8, 0.55);
        let bounce = gnd_bounce_tint * (0.036 * (1.0 - vis) * (0.88 - 0.14 * normal.y) * (ao * sqrt(ao)) * sky2 * sky2);
        var sunlight = vec3(select(diffuse_term, terrain_lift(no_l, 0.22) * ao * ao, turf) * vis) + bounce;
        if (leaves || plant) && subsurface > 0.0 && sky >= 0.1 && dist_sq < 30976.0 {
            let sss_fade = 1.0 - smoothstep(20736.0, 30976.0, dist_sq);
            let light_view = clamp(dot(frame.light_direction, view), -1.0, 1.0);
            let fwd_phase = mix(hg_phase(-light_view, 0.54), hg_phase(-light_view, -0.32), 0.30);
            let est_t = estimated_sss_thickness(sky, mesh_ao, signed_no_l) + 0.30;
            let dense_mul = select(1.15, 0.95 * (1.0 + 0.85 * far_core), leaves);
            let trans = 1.0 / (1.0 + 0.40 * dense_mul * est_t);
            let trans_eff = trans * trans + 0.14 * trans;
            let luma_far = dot(albedo, frame.luminance) + 1e-4;
            let decomp_far = clamp(inverseSqrt(max(luma_far, 0.08)), 1.0, select(1.40, 1.85, leaves));
            let sss_tint = select(vec3(1.26, 1.10, 0.28), vec3(1.18, 0.78, 0.92), cherry_leaves);
            let back_gate = mix(0.26, 1.0, smoothstep(-0.55, 0.30, -signed_no_l));
            let far_sss = sss_tint * (trans_eff * fwd_phase * back_gate * ao * ease_out(subsurface) * decomp_far * 3.1 * sss_fade);
            var far_weight: f32;
            if leaves {
                let sky_open = smoothstep(0.45, 0.88, sky);
                far_weight = leaf_strength * mix(0.52 * sky_open, 1.0, vis) * mix(1.0, 0.55, clamp(far_core, 0.0, 1.0));
            } else {
                let sky_open = smoothstep(0.55, 0.92, sky);
                var vine_occ = 1.0;
                if is_wall_vine {
                    let back_sun = smoothstep(0.02, 0.35, dot(frame.light_direction, vine_wall_dir));
                    vine_occ = mix(1.0, mix(0.18, 0.42, smoothstep(0.65, 0.96, mesh_ao)), back_sun);
                }
                far_weight = 0.55 * mix(0.10 * sky_open, 1.0, vis) * vine_occ;
            }
            sunlight += far_sss * far_weight;
        }
        sunlight *= light;

        // Analytic GGX specular on distant sunlit leaves/terrain fading cleanly over 128..152m.
        var specular = vec3(0.0);
        if !plant && no_l > 0.0 && vis > 0.005 && dist_sq < 23104.0 {
            let c_max = max(albedo.r, max(albedo.g, albedo.b));
            let value = sqrt(max(c_max, 0.0));
            let smoothness = select(0.33 * smoothstep(0.2, 0.6, value),
                select(0.5 * smoothstep(0.16, 0.5, value), 0.18 * smoothstep(0.22, 0.65, value), cherry_leaves), leaves);
            let base_rough = (1.0 - smoothness) * (1.0 - smoothness);
            let dist_var = mix(0.012, 0.045, smoothstep(12544.0, 23104.0, dist_sq));
            let roughness = sqrt(clamp(base_rough * base_rough + dist_var, 0.0004, 1.0));
            let spec_fade = 1.0 - smoothstep(16384.0, 23104.0, dist_sq);
            specular = terrain_specular(normal, view, no_l, roughness, vec3(0.02), 0u, albedo) * (light * vis * ao * spec_fade);
        }

        let blocklight = surface_blocklight(input.position, input.light, ao, directional);
        let cave = 0.15 * (1.0 - sky2) * (1.0 - 0.7 * frame.darkness);
        let base = (cave + 1.5 * frame.night_vision) * ao * directional;
        let diffuse_scale = albedo * (1.0 / PI);
        let sky_occ = select(1.0, mix(1.0, 0.84, clamp(far_core, 0.0, 1.0)), leaves);
        let ambient = diffuse_scale * (blocklight + base + terrain_skylight(normal, sky, ao, subsurface, leaves) * sky_occ);

        let direct_rgb = diffuse_scale * sunlight + specular;
        let color = direct_rgb + ambient;
        if outside_shadow_map && (shadows || contact_ao > 0.0) {
            let inv_lum = 1.0 / max(dot(color, frame.luminance), 1e-5);
            let direct_frac = dot(direct_rgb, frame.luminance) * inv_lum;
            let ambient_frac = dot(ambient, frame.luminance) * inv_lum * select(1.0, 0.35, leaves);
            let d_bits = u32(round(clamp(direct_frac, 0.0, 1.0) * 31.0));
            let a_bits = u32(round(clamp(ambient_frac, 0.0, 1.0) * 15.0));
            let s_bits = u32(round(clamp(sky, 0.0, 1.0) * 7.0));
            let payload = f32(select(0u, 1u, leaves || plant) | (d_bits << 12u) | (a_bits << 17u) | (s_bits << 21u));
            set_surface(normal, 0.0, payload);
        }
        return surface_fog(vec4(color, input.albedo.a), input.position);
    }
    let turf = (input.tags & 256u) != 0u;
    let turf_side = turf && abs(input.normal.y) < 0.5;
    let grass_blade = (input.tags & 512u) != 0u;
    var blade_exposure = 1.0;
    if grass_blade {
        var height = fract(fract(frame.camera_position.y) + input.position.y);
        var h_scale = 1.0 / 0.78;
        if (input.tags & 3072u) != 0u {
            height = 0.5 * (height + select(0.0, 1.0, (input.tags & 2048u) != 0u));
            h_scale = 1.0 / 0.90;
        }
        blade_exposure = clamp(height * h_scale, 0.0, 1.0);
    }
    // Soften mesh AO on the exposed outer leaf shell (sky ~ 1.0) so connected outer walls read as
    // one continuous volume without 1-block border seams, while preserving deeper interior AO on
    // internal shared leaf faces (sky < 15/15).
    let mesh_ao = clamp(input.ao, 0.0, 1.0);
    let leaf_ao_soft = mix(0.15, 0.55, smoothstep(0.86, 0.995, input.light.y));
    let ao = select(mesh_ao, mix(mesh_ao, 1.0, leaf_ao_soft), leaves);
    var normal = input.normal;
    var material_ao = 1.0;
    var emission = 0.0;
    let turf_sss = select(0.46, 0.48, turf_side);
    var subsurface = select(select(select(0.0, turf_sss, turf), 0.5, plant), min(tree_scattering, 1.0), leaves);
    var sheen_amount = select(select(select(0.0, select(0.18, 0.34, turf_side), turf), select(0.42, 0.52, grass_blade), plant), 0.45, leaves);
    let c_max = max(albedo.r, max(albedo.g, albedo.b));
    let masked_emitter = (input.tags & 64u) != 0u;
    let snow_and_ores = (input.tags & 32768u) != 0u;
    var value = 0.0;
    if !plant || snow_and_ores || masked_emitter {
        value = sqrt(max(c_max, 0.0));
    }
    // Per-texel micro-roughness synthesis for vanilla textures: brighter texels carry
    // crisper specular response while darker mortar/crevices remain matte. For biome-tinted
    // grass/leaves, drive variation from untinted sprite brightness so grazing sun sheen
    // stays crisp across all biomes instead of flattening in darker grass biomes.
    let raw_tex_max = max(input.albedo.r, max(input.albedo.g, input.albedo.b));
    let tex_val = sqrt(max(raw_tex_max, 0.0));
    // Physically grounded organic roughness: dry grass turf is a fibrous matte canopy
    // (roughness 0.58..0.88, never glossy plastic in moonlight); leaves have a subtle waxy
    // satin cuticle (roughness 0.41..0.81). Wet rain & dawn dew raise smoothness dynamically.
    let turf_smooth = mix(0.06, 0.24, smoothstep(0.48, 0.84, tex_val));
    let leaf_smooth = select(mix(0.10, 0.36, smoothstep(0.42, 0.80, tex_val)),
        mix(0.06, 0.20, smoothstep(0.40, 0.78, tex_val)), cherry_leaves);
    var smoothness = select(select(select(0.26 * smoothstep(0.24, 0.72, value), turf_smooth, turf), 0.0, plant),
        leaf_smooth, leaves);
    // Magnus-Tetens morning dew sheen on sky-exposed grass, turf, and leaves at dawn
    // in above-freezing non-desert biomes; evaporates cleanly as the morning sun climbs.
    let night_age_near = fract(frame.day_time + 0.5);
    if night_age_near > 0.42 && night_age_near < 0.70 && (leaves || plant || turf)
        && input.light.y > 0.72 && frame.temperature > 0.15 && frame.downfall > 0.25 {
        let dawn_dew = smoothstep(0.42, 0.50, night_age_near) * (1.0 - smoothstep(0.56, 0.70, night_age_near))
            * smoothstep(0.72, 0.95, input.light.y) * (1.0 - 0.75 * frame.rain) * weather_humidity();
        smoothness = mix(smoothness, select(0.42, 0.52, leaves), dawn_dew * 0.55);
    }
    let metal = (input.tags & 4u) != 0u || (input.material >= 10u && input.material <= 13u);
    let ice = (input.tags & 8u) != 0u;
    let glass = (input.tags & 16u) != 0u;
    let polished_stone = (input.tags & 32u) != 0u;
    let transparent_solid = (input.tags & 128u) != 0u;
    let mat_id = input.material;
    let is_fabric = mat_id == 14u;
    let is_wood = mat_id == 15u;
    let is_ceramic = mat_id == 16u && !polished_stone;
    let is_masonry = mat_id == 17u;
    let is_metal_ore = mat_id == 18u;
    let is_gem_ore = mat_id == 19u;
    let c_min = min(albedo.r, min(albedo.g, albedo.b));
    let sat = (c_max - c_min) / max(c_max, 1e-4);
    var metallic = metal;
    // LabPBR 1.3 dielectric F0: 0.04 for smooth minerals/plastics, 0.02 for fibrous
    // matte organics (grass turf, plants), 0.025 for waxy leaf cuticles; metals override via Born & Wolf.
    let base_f0 = select(select(0.04, 0.025, leaves), 0.02, turf || plant);
    var reflectance = select(vec3(base_f0), albedo, metal);
    var conductor = 0u;
    var porosity = select(select(0.45, 0.68, turf), 0.05, metal || ice || glass || polished_stone || transparent_solid);
    var is_sand = false;
    // Physical LabPBR 1.3 Integrated PBR (IPBR) roughness, conductor Fresnel, F0, porosity & SSS profiles.
    if metal {
        if mat_id == 10u {
            // Gold blocks & bells -> LabPBR 231 (Gold Au).
            conductor = 231u;
            smoothness = mix(0.56, 0.88, smoothstep(0.14, 0.88, value));
        } else if mat_id == 11u {
            // Copper & weathered/oxidized copper: green/teal carbonate patina is matte dielectric,
            // while bare orange-copper texels use LabPBR 234 (Copper Cu).
            let is_patina = albedo.g > albedo.r * 1.04 && albedo.b > albedo.r * 0.72;
            if is_patina {
                metallic = false;
                conductor = 0u;
                reflectance = vec3(0.04);
                smoothness = mix(0.08, 0.22, smoothstep(0.15, 0.65, value));
                porosity = 0.52;
            } else {
                conductor = 234u;
                smoothness = mix(0.46, 0.84, smoothstep(0.12, 0.85, value));
            }
        } else if mat_id == 12u {
            // Forged/dark metals (netherite, anvil, cauldron, hopper, chain, iron bars) -> LabPBR 235.
            conductor = 235u;
            smoothness = mix(0.34, 0.68, smoothstep(0.08, 0.65, value));
        } else {
            // Bright brushed iron -> LabPBR 230 (Iron Fe).
            conductor = 230u;
            smoothness = mix(0.50, 0.86, smoothstep(0.16, 0.88, value));
        }
    } else if ice {
        smoothness = 0.66 * smoothstep(0.38, 0.82, value);
        reflectance = vec3(0.02);
        subsurface = select(0.75, 0.85, input.translucent);
        sheen_amount = select(0.22, 0.35, input.translucent);
    } else if transparent_solid {
        smoothness = 0.70;
        reflectance = vec3(0.04);
        let is_honey = albedo.r > albedo.g * 1.15 && albedo.g > albedo.b * 1.6;
        subsurface = select(0.80, 0.82, is_honey);
        sheen_amount = select(0.40, 0.45, is_honey);
    } else if glass {
        smoothness = 0.74;
        reflectance = vec3(0.04);
        subsurface = 0.48;
    } else if polished_stone {
        if sat > 0.44 && value > 0.28 {
            // Gem blocks (diamond F0=0.17, emerald/amethyst/lapis F0=0.06) & glazed terracotta.
            let is_diamond = albedo.b > albedo.r * 1.15 && albedo.g > albedo.r * 1.15 && value > 0.52;
            smoothness = mix(0.55, 0.88, smoothstep(0.15, 0.88, value));
            reflectance = vec3(select(0.06, 0.17, is_diamond));
            if !is_diamond && ((albedo.b > albedo.g * 1.20 && albedo.r > albedo.g * 1.02) || (albedo.g > albedo.r * 1.25)) {
                subsurface = 0.36;
                sheen_amount = 0.18;
            }
        } else if value < 0.24 {
            // Obsidian, blackstone & dark volcanic bricks: glassy fracture gloss.
            smoothness = mix(0.22, 0.64, smoothstep(0.04, 0.24, value));
            reflectance = vec3(0.045);
        } else {
            // Polished stone, quartz & calcite: LabPBR stone F0=0.05 + marble SSS on white quartz.
            smoothness = 0.50 * smoothstep(0.36, 0.82, value);
            reflectance = vec3(0.05);
            if sat < 0.14 && value > 0.78 {
                subsurface = 0.26;
            }
        }
    } else if is_fabric {
        // Wool, carpets, hay, sponges: ultra-matte high-porosity organic fabric + soft velvet sheen.
        smoothness = mix(0.03, 0.07, smoothstep(0.15, 0.85, value));
        reflectance = vec3(0.03);
        porosity = 0.88;
        sheen_amount = 0.32;
    } else if is_wood {
        // Wood planks, stripped logs, furniture: warm satin grain response (porous organic F0).
        smoothness = mix(0.10, 0.28, smoothstep(0.18, 0.78, value));
        reflectance = vec3(0.028);
        porosity = 0.55;
    } else if is_ceramic {
        // Concrete, unglazed terracotta, clay, smooth sandstone: smooth matte mineral finish.
        smoothness = mix(0.08, 0.20, smoothstep(0.15, 0.82, value));
        reflectance = vec3(0.03);
        porosity = 0.55;
    } else if is_masonry {
        // Bricks, cobble, deepslate, stone bricks, dirt/gravel: rough matte porous mineral F0.
        smoothness = mix(0.05, 0.24, smoothstep(0.22, 0.72, value));
        reflectance = vec3(0.025);
        porosity = 0.62;
    } else if is_metal_ore {
        // Metallic ore veins (iron, gold, copper, ancient debris) inside rough matte host stone.
        let is_gold_v = albedo.r > albedo.b * 1.65 && albedo.g > albedo.b * 1.35 && value > 0.45;
        let is_copper_v = (albedo.r > albedo.b * 1.45 && albedo.g < albedo.r * 0.85 && value > 0.35)
            || (albedo.g > albedo.r * 1.12 && albedo.b > albedo.r * 0.85 && sat > 0.22);
        let is_iron_v = sat > 0.12 && albedo.r > albedo.b * 1.12 && value > 0.48 && !is_gold_v && !is_copper_v;
        if is_gold_v || is_copper_v || is_iron_v {
            let copper_patina = is_copper_v && albedo.g > albedo.r * 1.08;
            if copper_patina {
                smoothness = 0.18;
                porosity = 0.50;
            } else {
                metallic = true;
                conductor = select(select(230u, 234u, is_copper_v), 231u, is_gold_v);
                reflectance = albedo;
                smoothness = mix(0.56, 0.82, smoothstep(0.35, 0.85, value));
                porosity = 0.08;
            }
        } else {
            smoothness = mix(0.06, 0.24, smoothstep(0.18, 0.62, value));
            porosity = 0.58;
        }
    } else if is_gem_ore {
        // Gem/crystal ores (diamond, emerald, lapis, quartz): high-F0 crystal facets + subtle glint.
        let gem_mask = smoothstep(0.32, 0.64, sat) * smoothstep(0.18, 0.45, value);
        let is_quartz_v = sat < 0.16 && value > 0.72;
        let facet = max(gem_mask, select(0.0, 1.0, is_quartz_v));
        if facet > 0.15 {
            let is_dia_v = albedo.b > albedo.r * 1.15 && albedo.g > albedo.r * 1.15 && value > 0.50;
            reflectance = mix(vec3(0.04), vec3(select(0.06, 0.17, is_dia_v)), facet);
            smoothness = mix(smoothness, 0.80, facet);
            emission = max(emission, 0.035 * gem_mask);
            porosity = mix(0.55, 0.06, facet);
        } else {
            smoothness = mix(0.06, 0.24, smoothstep(0.18, 0.62, value));
            porosity = 0.58;
        }
    } else if !turf && !leaves && !plant && !snow_and_ores && value > 0.78 && sat > 0.14 && sat < 0.42
        && albedo.r >= albedo.g && albedo.g > albedo.b {
        // Sand & sandstone: individual sparkling quartz grains + subtle golden grazing scatter.
        smoothness = 0.76 * smoothstep(0.80, 0.96, value);
        is_sand = true;
        porosity = 0.72;
        subsurface = 0.16;
    }
    if snow_and_ores {
        if value > 0.80 && sat < 0.16 {
            // Snow, powder snow & snowy grass blanket: glacial SSS + close-range sunlit crystal sparkle.
            var sparkle = 0.0;
            if dist_sq < 576.0 && input.light.y > 0.75 && frame.sun_direction.y > 0.05 {
                let sw = floor((input.position + frame.camera_position) * 16.0);
                let view_q = floor((-input.position * inverseSqrt(max(dist_sq, 1e-6))) * 14.0);
                let h = fract(sin(dot(sw + view_q * 0.37, vec3(127.1, 311.7, 74.7))) * 43758.5453);
                let sp_fade = (1.0 - smoothstep(144.0, 576.0, dist_sq)) * (1.0 - frame.rain);
                sparkle = smoothstep(0.965, 0.996, h) * sp_fade;
            }
            smoothness = min(0.88, 0.30 * smoothstep(0.84, 0.98, value) + 0.52 * sparkle);
            subsurface = 0.65;
            sheen_amount = 0.25;
            porosity = 0.15;
        } else {
            // Emissive ores & crystals (redstone, crying obsidian, amethyst clusters/buds, sculk, magma):
            let ore_mask = smoothstep(0.42, 0.72, sat) * smoothstep(0.10, 0.38, value);
            emission = max(emission, 0.15 * ore_mask);
            smoothness = max(smoothness, 0.68 * ore_mask);
            if albedo.b > albedo.g * 1.25 && albedo.r > albedo.g * 1.05 && sat > 0.28 {
                // Amethyst clusters & buds: translucent violet crystal rim scattering (F0=0.05).
                reflectance = vec3(0.05);
                subsurface = max(subsurface, 0.44);
                sheen_amount = max(sheen_amount, 0.28);
            }
        }
    }

    var gbuffer_normal = input.normal;
    var pom_shadow = 1.0;
    if labpbr_maps && block_pbr_maps() {
        var sample_uv = input.uv;
        var map_normal = pbr_normal_at(sample_uv);
        if labpbr_pom && dist_sq < 576.0 && map_normal.a > 0.004 && map_normal.a < 0.996 {
            let pom = labpbr_pom_march(input, dist_sq, pom_uv_per_m, map_normal);
            sample_uv = pom.sample_uv;
            map_normal = pom.map_normal;
            pom_shadow = pom.pom_shadow;
        }
        normal = mapped_normal(input, map_normal.rg * 2.0 - 1.0);
        gbuffer_normal = normal;
        material_ao = mix(0.7, 1.0, map_normal.b);
        let pbr = block_specular_map(sample_uv);
        // An absent specular sprite uses Horizon's all-zero default.
        if any(pbr != vec4(0.0)) {
            smoothness = pbr.r;
            emission = select(pbr.a, 0.0, pbr.a >= 0.999);
            conductor = u32(round(pbr.g * 255.0));
            metallic = conductor >= 230u;
            reflectance = select(vec3(max(0.02, pbr.g)), albedo, metallic);
            if !metallic {
                if pbr.b > 64.5 / 255.0 {
                    subsurface = max(subsurface, (pbr.b - 64.0 / 255.0) / (1.0 - 64.0 / 255.0));
                    porosity = 0.0;
                } else {
                    porosity = clamp(pbr.b * (255.0 / 64.0), 0.0, 1.0);
                }
            }
        }
    } else if bump_strength > 0.0 && dist_sq < 576.0 && !leaves && !plant && !glass && !ice
        && !transparent_solid && !input.translucent && input.fluid == 0u {
        let is_snow = snow_and_ores && value > 0.80 && sat < 0.16;
        let organic = turf || is_snow || is_fabric || porosity > 0.58;
        var mat_scale = 0.85;
        if is_ceramic {
            mat_scale = 0.22;
        } else if polished_stone || metal {
            mat_scale = 0.38;
        } else if is_fabric || is_snow {
            mat_scale = 0.40;
        } else if is_wood {
            mat_scale = 0.55;
        } else if is_masonry || (input.tags & 16384u) != 0u {
            mat_scale = 1.12;
        } else if turf {
            mat_scale = 0.85;
        }
        let bump = auto_bump_surface(input.position, normal, bump_fw, value,
            dist_sq, bump_strength * mat_scale, organic);
        normal = bump.normal;
        material_ao *= bump.cavity;
    }

    if (turf || grass_blade) && !metallic {
        // Kubelka-Munk finite grass layer backed by soil: keeps grass blocks rich and matches
        // grass-blade pigment smoothly toward the turf below (0.28 near root -> 0.14 at tips).
        let layer = foliage_optics(albedo, 0.35);
        let soil = vec3(0.12, 0.072, 0.038);
        let turf_albedo = layer.reflected + layer.transmitted * layer.transmitted * soil
            / (1.0 - layer.reflected * soil);
        let blend = select(mix(0.28, 0.14, blade_exposure), 0.35, turf);
        albedo = mix(albedo, turf_albedo, blend);
    }

    var wet_film = 0.0;
    if wet_surfaces && !leaves && !plant && !input.translucent && input.fluid == 0u && input.emission <= 0.0 {
        let wy = input.position.y + frame.camera_position.y;
        if frame.wetness > 0.0 || (wy >= 61.9 && wy <= 63.5) {
            let wet = apply_wet_surface(input, normal, porosity);
            albedo *= wet.darkening;
            wet_film = wet.film;
            normal = wet.normal;
            gbuffer_normal = normalize(mix(gbuffer_normal, wet.normal, wet_film));
            smoothness = mix(smoothness, 0.94, wet_film);
        }
    }

    let sky = input.light.y;
    let sky2 = sky * sky;
    let view = -input.position * inverseSqrt(max(dot(input.position, input.position), 1e-8));
    let world_p = input.position + frame.camera_position;
    let an_in = abs(input.normal);
    let wall_axis_f = select(fract(world_p.z), fract(world_p.x), an_in.x > 0.5);
    let is_wall_vine = plant && an_in.y < 0.1 && max(an_in.x, an_in.z) > 0.95
        && min(wall_axis_f, 1.0 - wall_axis_f) < 0.12;
    var vine_wall_dir = vec3(0.0);
    if is_wall_vine {
        if an_in.x > 0.5 {
            vine_wall_dir = vec3(select(1.0, -1.0, wall_axis_f < 0.5), 0.0, 0.0);
        } else {
            vine_wall_dir = vec3(0.0, 0.0, select(1.0, -1.0, wall_axis_f < 0.5));
        }
    }
    if plant {
        if dot(input.normal, view) < 0.0 {
            normal = -normal;
        }
        // Soften crossed-quad plant normals 55% upward to eliminate harsh X-creases,
        // while keeping flat wall/trunk-clinging vine curtains close to their true normal (15%)
        // so vines on the shaded side of a cliff or trunk never falsely catch overhead sunlight.
        normal = normalize(mix(normal, vec3(0.0, 1.0, 0.0), select(0.55, 0.15, is_wall_vine)));
        gbuffer_normal = normal;
    }
    let directional = (0.9 + 0.1 * normal.x) * (0.8 + 0.2 * abs(input.normal.y));
    let signed_no_l = dot(normal, frame.light_direction);
    let no_l = clamp(signed_no_l, 0.0, 1.0);
    let light_view = clamp(dot(frame.light_direction, view), -1.0, 1.0);
    // Tokuyoshi (JCGT 2021) Geometric Specular Anti-Aliasing: gently widen GGX roughness
    // from screen-space normal derivatives to prevent aliasing without crushing crisp
    // auto-bump / IPBR specular highlights into flat matte (cap variance at 0.025).
    let dndx = dpdx(normal);
    let dndy = dpdy(normal);
    let geom_var = min(0.12 * (dot(dndx, dndx) + dot(dndy, dndy)), 0.025);
    let base_rough = (1.0 - smoothness) * (1.0 - smoothness);
    let roughness = sqrt(clamp(base_rough * base_rough + geom_var, 0.0004, 1.0));
    let shadowed = pack_shadow_active();
    var light = direct_atmosphere_light();
    var foliage = vec3(0.0);
    let leaf_strength = clamp(tree_scattering / 1.25, 0.0, 1.0);
    var branch_core = 0.0;
    if leaves && trunk_leaf_density > 0.001 {
        let far_core = trunk_distant_branch_core(mesh_ao, sky, input.normal.y);
        if dist_sq < 4096.0 {
            let prev_anc = trunk_vol_anchor(frame.camera_position - frame.camera_motion);
            let vol = trunk_vol_sample_tex(world_volumes_previous, frame.camera_position + input.position, prev_anc);
            let near_core = trunk_branch_core(vol.x);
            branch_core = mix(far_core, near_core, vol.y);
        } else {
            branch_core = far_core;
        }
    }
    var leaf: FoliageOptics;
    if !shadowed && leaves {
        // Use the tinted sprite as the pigment estimate before canopy grading.
        leaf = foliage_optics(input.albedo.rgb * input.tint.rgb,
            (0.70 / max(1.0, tree_scattering / 1.25)) * (1.0 + 1.15 * branch_core));
    }
    var sunlight = vec3(0.0);
    var sss_protected = vec3(0.0);
    var specular = vec3(0.0);
    let need_sun = !shadowed || leaves || no_l > 0.0 || subsurface > 0.0 || turf_side || sky > 0.0;
    if need_sun && max(light.r, max(light.g, light.b)) > 0.0 {
        let cloud = cloud_shadow(input.position);
        light *= cloud;
        // Submerged blocks always have skylight < 14.5/15 (water attenuates skylight by 1+ per block),
        // and leaves are never submerged, so gating on !leaves && sky < 0.97 skips ~98% of dry terrain.
        if shadowed && input.fluid == 0u && !input.translucent && !leaves && dist_sq < 4900.0 && sky < 0.97 {
            let wr_fade = 1.0 - smoothstep(2304.0, 4900.0, dist_sq);
            light *= mix(vec3(1.0), water_receiver_light(input.position, normal), wr_fade);
        }
        let pixel_cell = floor(input.screen * frame.resolution);
        var visibility = vec3(1.0);
        var leaf_shell = 1.0;
        if shadowed {
            var shadow = TerrainShadow(vec3(0.0), 0.0, 1.0);
            if leaves {
                shadow = leaf_shadow(input.position, input.normal, sky, subsurface, cloud, pixel_cell);
                // Exposed outer leaf faces touching open air have sky == 15/15 (1.0); internal
                // faces shared between adjacent leaf blocks always have sky < 15/15 (and lower
                // mesh_ao deeper inside). Attenuate residual direct sunlight & exterior specular
                // on internal faces so the inside of a leaf volume never lights up like the outside.
                let outer_sky = smoothstep(0.86, 0.996, sky);
                let outer_ao = smoothstep(0.35, 0.94, mesh_ao);
                leaf_shell = outer_sky * mix(0.45, 1.0, outer_ao);
                shadow.visibility *= mix(0.16, 1.0, leaf_shell) * mix(1.0, 0.68, clamp(branch_core, 0.0, 1.0));
                // Distant canopies outside the 128-block shadow map lose branch self-shadowing;
                // approximate crown occlusion from sun-facing normal + vertex AO so distant
                // forests match nearby shaded tree contrast seamlessly across 104..128 blocks.
                if shadow.fade > 0.001 {
                    let ao2_m = mesh_ao * mesh_ao;
                    let crown_vis = clamp(0.22 + 0.78 * smoothstep(-0.10, 0.62, signed_no_l), 0.22, 1.0)
                        * mix(0.38, 1.0, ao2_m);
                    shadow.visibility *= mix(1.0, crown_vis, shadow.fade);
                }
            } else if no_l > 0.0 || (subsurface > 0.0 && !turf && !is_sand) {
                // Crossed plant quads are visible on both sides: bias toward light so a backlit
                // blade does not self-shadow. For flat wall-curtain vines, keep receiver_normal
                // facing outward into open air (-vine_wall_dir) so we never bias into a solid wall.
                let crossed_norm = select(input.normal, -input.normal,
                    plant && !is_wall_vine && dot(input.normal, frame.light_direction) < 0.0);
                let receiver_normal = select(crossed_norm, -vine_wall_dir, is_wall_vine);
                // Opaque turf & sand use grazing micro-SSS only (skip 4-tap shadow blocker thickness).
                let shadow_sss = select(subsurface, 0.0, turf || is_sand);
                shadow = terrain_shadow(input.position, receiver_normal, sky, shadow_sss, cloud, pixel_cell);
            } else if turf_side {
                // Backlit grass block side overhang (grass_block_side_overlay): sample shadow at
                // the sunlit top lip of this grass block so sunlight entering the top mat transmits
                // warmly down through the hanging grass fringe while staying shaded under cliffs/trees.
                let local_y = fract(frame.camera_position.y + input.position.y - 0.001);
                let top_probe = input.position + vec3(0.0, max(1.0 - local_y, 0.0) + 0.06, 0.0) - input.normal * 0.10;
                shadow = terrain_shadow(top_probe, vec3(0.0, 1.0, 0.0), sky, 0.0, cloud, pixel_cell);
            }
            visibility = shadow.visibility;
            var eon_mul = vec3(1.0);
            var dir_micro = 1.0;
            if !leaves && !plant && no_l > 0.0 {
                if !metallic && !input.translucent {
                    let no_v_eon = clamp(dot(normal, view), 0.0, 1.0);
                    eon_mul = eon_diffuse_factor(albedo, 1.0 - smoothness, no_l, no_v_eon, light_view);
                }
                let cavity_vis = clamp(material_ao * mix(0.62, 1.0, ao), 0.08, 0.999);
                dir_micro = mix(1.0, micro_shadow(no_l, cavity_vis), 0.65);
            }
            let diffuse = terrain_lift(no_l, 0.25)
                * (1.0 - 0.5 * select(subsurface, 0.0, turf || is_sand || polished_stone)) * ao * ao;
            // Albedo-tinted regional ground-bounce GI (snow/sand/forest indirect sunlight bounce).
            let gnd_bounce_tint = mix(vec3(1.0), regional_ground_albedo() * 3.8, 0.55);
            let bounce = gnd_bounce_tint * (1.0 - shadow.visibility)
                * (0.036 * (0.88 - 0.14 * normal.y) * (ao * sqrt(ao)) * sky2 * sky2);
            sunlight = diffuse * eon_mul * (dir_micro * pom_shadow) * shadow.visibility + bounce;
            if subsurface > 0.0 && sky >= 0.1 {
                let is_snow_mat = snow_and_ores && value > 0.80 && sat < 0.16;
                // Porous leaf volumes scatter through a spherical foliage cluster rather than flat
                // cube walls, so soften cube-face NoV to prevent grazing seams on internal leaf quads.
                let raw_no_v = clamp(abs(dot(normal, view)), 0.08, 1.0);
                let no_v_sss = select(raw_no_v, mix(0.62, raw_no_v, 0.25), leaves);
                // OpenPBR dielectric Fresnel interface transmission: grazing glossy/wet surfaces
                // reflect specular energy and attenuate subsurface transmission proportionally.
                let f0_sss = select(0.02, 0.04, wet_film > 0.0 || ice);
                let omv_s = 1.0 - no_v_sss;
                let omv_s2 = omv_s * omv_s;
                let f_exit = f0_sss + (1.0 - f0_sss) * (omv_s2 * omv_s2 * omv_s);
                let fresnel_trans = 1.0 - f_exit * mix(0.45, 1.0, max(smoothness, wet_film));
                let raw_tex = max(input.albedo.r, max(input.albedo.g, input.albedo.b));
                var profile = sss_profile(input.tags, leaves, plant, is_snow_mat, is_sand,
                    input.translucent, albedo, input.tint.rgb);
                if turf_side {
                    // Thin grass blanket wrapping over opaque dirt: crisp backlit lip right over
                    // the top corner, rapidly deepening into shaded forest green over the dirt wall.
                    let top_entry = mix(0.35, 1.0, smoothstep(0.05, 0.45, frame.light_direction.y))
                        * smoothstep(0.01, 0.12, frame.light_direction.y);
                    profile.density_scale *= 0.80;
                    profile.amount_scale *= 0.90 * top_entry;
                } else if turf {
                    // Grazing micro-blade turf SSS on sunlit grass tops: low sunlight passing
                    // sideways through standing grass blade tips blooms warmly across backlit
                    // meadows, driven by biome-invariant raw texel height (input.albedo) while
                    // vanishing when looking straight down at opaque soil or inside crevices.
                    let blade_tip = smoothstep(0.24, 0.62, raw_tex) * material_ao;
                    let graze_v = pow(1.0 - raw_no_v, 1.35);
                    let low_sun = mix(0.28, 1.0, 1.0 - smoothstep(0.10, 0.68, frame.light_direction.y))
                        * smoothstep(0.01, 0.12, frame.light_direction.y);
                    let turf_top_env = graze_v * low_sun * mix(0.25, 1.0, blade_tip)
                        * smoothstep(0.45, 0.96, mesh_ao);
                    profile.density_scale *= 0.65;
                    profile.amount_scale *= 0.45 * turf_top_env;
                } else if is_wall_vine {
                    // Flat wall/trunk-clinging vine vs free-hanging vine curtain:
                    // block false backlit glow through solid cliffs (shadow.thickness) or tree
                    // trunks directly behind the vine (3D trunk volume), while letting free-hanging
                    // curtains glow warmly with per-texel leaf/tendril contrast.
                    var back_open = 1.0;
                    let wall_back_dot = dot(frame.light_direction, vine_wall_dir);
                    if wall_back_dot > 0.02 {
                        back_open *= 1.0 - 0.88 * smoothstep(0.45, 1.35, shadow.thickness);
                        if trunk_leaf_density > 0.001 && dist_sq < 4096.0 {
                            let prev_anc = trunk_vol_anchor(frame.camera_position - frame.camera_motion);
                            let behind = trunk_vol_sample_tex(world_volumes_previous, world_p + vine_wall_dir * 0.35, prev_anc);
                            let trunk_hit = smoothstep(0.76, 0.94, behind.x) * behind.y;
                            back_open *= 1.0 - 0.88 * trunk_hit;
                        }
                        if shadow.fade > 0.001 {
                            let back_sun = smoothstep(0.02, 0.35, wall_back_dot);
                            let far_back = mix(0.18, 0.42, smoothstep(0.65, 0.96, mesh_ao));
                            back_open *= mix(1.0, far_back, shadow.fade * back_sun);
                        }
                    }
                    let leaf_relief = mix(0.45, 1.0, smoothstep(0.16, 0.55, raw_tex));
                    profile.amount_scale *= back_open * leaf_relief;
                } else if is_snow_mat {
                    // Snow tops catch subtle warm grazing sunlit crystal scatter toward a low sun,
                    // while deep drifts & backlit cornices shift cleanly toward alpine cyan-blue.
                    let crystal_relief = mix(0.78, 1.05, smoothstep(0.76, 0.96, raw_tex) * material_ao);
                    if abs(input.normal.y) >= 0.5 {
                        let graze_v = pow(1.0 - raw_no_v, 1.4);
                        let low_sun = mix(0.35, 1.0, 1.0 - smoothstep(0.12, 0.70, frame.light_direction.y))
                            * smoothstep(0.01, 0.14, frame.light_direction.y);
                        profile.amount_scale *= mix(0.65, 1.20, graze_v * low_sun) * crystal_relief;
                    } else {
                        profile.amount_scale *= crystal_relief;
                    }
                } else if ice {
                    // Internal white frost fractures scatter light more strongly than clear blue ice pockets.
                    let frost_relief = mix(0.72, 1.15, smoothstep(0.38, 0.85, raw_tex));
                    profile.amount_scale *= frost_relief;
                } else if is_sand {
                    // Very subtle warm golden grazing quartz-grain scatter on sunlit dunes & beaches.
                    let graze_v = pow(1.0 - raw_no_v, 1.5);
                    let low_sun = (1.0 - smoothstep(0.12, 0.58, frame.light_direction.y))
                        * smoothstep(0.01, 0.12, frame.light_direction.y);
                    let grain = mix(0.55, 1.0, smoothstep(0.58, 0.90, raw_tex) * material_ao);
                    profile.amount_scale *= graze_v * low_sun * grain * smoothstep(0.45, 0.96, mesh_ao);
                }
                if leaves && branch_core > 0.001 {
                    // Dense woody branches near the trunk increase canopy optical density and
                    // attenuate leaf translucency while keeping outer crown tips airy and glowing.
                    let bc_sat = clamp(branch_core, 0.0, 1.0);
                    profile.density_scale *= 1.0 + 1.35 * branch_core;
                    profile.amount_scale *= mix(1.0, 0.34, bc_sat) / (1.0 + 0.35 * max(branch_core - 1.0, 0.0));
                }
                let sss_direct = terrain_subsurface(albedo, subsurface, sheen_amount, profile, shadow,
                    input.position, normal, input.tags, leaves, plant, is_snow_mat, is_sand,
                    signed_no_l, light_view, fresnel_trans, ao, sky, mesh_ao);
                let scatter = sss_direct * select(1.0, leaf_strength, leaves);
                sunlight += scatter;
                if leaves || plant || turf_side || is_snow_mat || ice || transparent_solid {
                    // Protect volumetric SSS inside connected shadowed canopies ONLY within the
                    // <24m near_contact_shadow range so distant (>88m) mountains in contact_ao.wgsl
                    // can cleanly shadow backlit trees across the 24..112m valley without glowing!
                    let near_prot = 1.0 - smoothstep(18.0, 24.0, sqrt(dist_sq));
                    if near_prot > 0.001 {
                        var mountain_vis = 1.0;
                        if cached_distant_shadows && dist_sq < 576.0 && (leaves || plant)
                            && frame.light_direction.y > 0.0005 && frame.light_direction.y < 0.72 {
                            let prev_hf_anc = hf_anchor(frame.camera_position.xz - frame.camera_motion.xz);
                            let d_exit = hf_shadow_map_exit(input.position, frame.light_direction, 88.0, 12.0);
                            let m_occ = hf_trace_occlusion(world_volumes_previous, cloud_noise_atlas_sampler,
                                prev_hf_anc, frame.camera_position + input.position + vec3(0.0, 0.55, 0.0),
                                d_exit, 400.0, 8u, 0.5, 0.75, 0.90);
                            mountain_vis = 1.0 - m_occ;
                            visibility *= mountain_vis;
                            sunlight *= mix(1.0, mountain_vis, smoothstep(0.05, 0.5, m_occ));
                        }
                        let in_canopy = 1.0 - clamp(dot(shadow.visibility, vec3(0.333333)), 0.0, 1.0);
                        let leaf_prot = max(clamp(-signed_no_l, 0.0, 1.0), 0.85 * in_canopy);
                        let turf_prot = max(clamp(-signed_no_l, 0.0, 1.0), 0.85);
                        let backlit_only = select(
                            select(select(clamp(-signed_no_l, 0.0, 1.0), turf_prot, turf_side), leaf_prot, leaves),
                            0.65 + 0.35 * (1.0 - no_v_sss),
                            is_snow_mat || ice || transparent_solid,
                        );
                        sss_protected = scatter * (backlit_only * near_prot * mountain_vis * (1.0 - clamp(shadow.fade, 0.0, 1.0))) * light;
                    }
                }
            }
            if grass_blade {
                // Balanced grass-tuft self-shadowing: grounds the root naturally even under
                // overhead noon sun (~0.36 at soil contact, ~0.24 at low sun) without stacking
                // into pitch-black bases alongside GTAO.
                let root_floor = mix(0.24, 0.36, smoothstep(0.08, 0.68, frame.light_direction.y));
                sunlight *= mix(root_floor, 1.0, smoothstep(0.0, 0.76, blade_exposure));
            }

        } else {
            let diffuse = (0.6 * terrain_lift(no_l, 0.5) + 0.4) * ao * directional * sky2 * sky2;
            sunlight = vec3(diffuse * (0.5 + 0.5 * ease_out(frame.light_direction.y)));
            if turf { sunlight = vec3(no_l * sky2 * sky2); }
            if plant || leaves {
                sunlight = vec3(0.0);
                visibility = vec3(sky2 * sky2);
            }
        }
        if !shadowed && (plant || leaves) {
            let facing = select(-input.normal, input.normal, dot(input.normal, view) >= 0.0);
            let incidence = dot(facing, frame.light_direction);
            let strength = select(min(1.0, 2.0 * subsurface),
                clamp(tree_scattering / 1.25, 0.0, 1.0) * mix(1.0, 0.38, clamp(branch_core, 0.0, 1.0)), leaves);
            var thickness = 0.42;
            var projected = vec2(max(incidence, 0.0), max(-incidence, 0.0));
            if plant || leaves {
                // A grass card or leaf block depicts multiple orientations. Average positive
                // and negative light cosines over viewer-facing blade orientations.
                let clump = 0.25 * vec2(1.0 + light_view, 1.0 - light_view);
                projected = mix(clump, projected, select(0.25, 0.45, leaves));
            }
            var pigment = albedo;
            if grass_blade {
                thickness = mix(0.65, 0.27, blade_exposure);
                // A small warm shift follows the biome tint along sunlit tips.
                pigment *= mix(vec3(1.0), vec3(1.14, 1.0, 0.88), blade_exposure);
                projected *= mix(0.48, 1.0, blade_exposure);
            }
            var optics = leaf;
            if !leaves { optics = foliage_optics(pigment, thickness); }
            foliage = (optics.reflected * projected.x + optics.transmitted * (strength * projected.y))
                * visibility * light / PI;
        }
        if no_l > 0.0 && max(visibility.r, max(visibility.g, visibility.b)) > 0.005 {
            specular = terrain_specular(normal, view, no_l, roughness, reflectance, conductor, albedo)
                * light * visibility * (ao * leaf_shell * leaf_shell);
        }
        // PBR dielectric energy conservation (kD = 1 - F_rough(L.H)) matching terrain_specular:
        // uses the same roughness-attenuated grazing Fresnel so matte blocks keep full diffuse chroma.
        var direct_kd = vec3(1.0);
        if !metallic && no_l > 0.0 {
            let h_vec = frame.light_direction + view;
            let h_dir = h_vec * inverseSqrt(max(dot(h_vec, h_vec), 1e-8));
            let om_lh = 1.0 - clamp(dot(frame.light_direction, h_dir), 0.0, 1.0);
            let om_lh2 = om_lh * om_lh;
            let sf = clamp(1.0 - roughness, 0.0, 1.0);
            let f_gr = mix(reflectance, vec3(1.0), sf * sf * sf);
            let f_dir = mix(reflectance, f_gr, om_lh2 * om_lh2 * om_lh);
            direct_kd = vec3(1.0) - f_dir;
        }
        sunlight *= light * direct_kd;
    }

    let ambient_ao = ao * material_ao;
    var dir_lm = vec2(1.0);
    if near_for_deriv && !plant && dot(lm_dx, lm_dx) + dot(lm_dy, lm_dy) > 1e-10 {
        dir_lm = directional_lightmap_mul(pos_dx, pos_dy, lm_dx, lm_dy, normal, input.normal, input.light);
    }

    let blocklight = surface_blocklight(input.position, input.light, ambient_ao, directional) * dir_lm.x;
    let cave = 0.15 * (1.0 - sky2) * (1.0 - 0.7 * frame.darkness);
    let base = (cave + 1.5 * frame.night_vision) * ao * directional;
    let diffuse_scale = albedo * (select(1.0, 0.32, metallic) / PI);
    let direct_diffuse_scale = albedo * (select(1.0, 0.18, metallic) / PI);
    var ambient = diffuse_scale * (blocklight + base);
    if leaves {
        let branch_sky_occ = mix(1.0, 0.84, clamp(branch_core, 0.0, 1.0));
        ambient += diffuse_scale * (terrain_skylight(normal, sky, ambient_ao, subsurface, true) * branch_sky_occ);
    } else {
        ambient += diffuse_scale * (terrain_skylight(normal, sky, ambient_ao, subsurface, false) * dir_lm.y);
    }
    if grass_blade {
        // Gentle root sky-cone occlusion leaving headroom for screen-space GTAO at the soil line.
        ambient *= mix(0.50, 1.0, smoothstep(0.0, 0.78, blade_exposure));
    } else if turf_side {
        // Curved grass lip wrapping downward over the dirt edge catches slightly less sky
        // on its lower hanging tips, adding subtle 3D wrap thickness over the soil wall.
        let y_down = 1.0 - fract(frame.camera_position.y + input.position.y - 0.001);
        ambient *= mix(1.0, 0.78, smoothstep(0.05, 0.24, y_down));
    }
    var diffuse = direct_diffuse_scale * sunlight + foliage + ambient;
    if !leaves && !plant && !input.translucent && input.fluid == 0u {
        let bevel = block_edge_highlight(input.position, input.normal, dist_sq);
        diffuse *= 1.0 + bevel;
    }
    // Horizon API 0.2 auto-masked emissives (light_source_tier / whole / threshold):
    // separates glowing cores (torch flames, lantern glass, furnace fire, copper bulbs, candles)
    // from dark handles/frames automatically in both HDR and SDR.
    let tex_bright = 0.5 * (dot(albedo, frame.luminance) + c_max);
    let tier_masked = input.light_source_tier > 0u && !input.light_source_whole;
    let auto_thresh = select(0.34, input.light_source_threshold, input.light_source_threshold > 0.001);
    let auto_mask = smoothstep(max(auto_thresh - 0.08, 0.0), min(auto_thresh + 0.14, 1.0), tex_bright);
    let glow_mask = select(select(1.0, auto_mask, tier_masked), smoothstep(0.34, 0.75, value), masked_emitter);
    let glow = albedo * max(40.0 * albedo * emission / PI,
        vec3(0.48 * input.emission * glow_mask));
    let color = diffuse + specular + glow;
    if !input.translucent && (contact_ao > 0.0 || shadows || trunk_leaf_density > 0.0) {
        let is_log = (input.tags & 16384u) != 0u;
        let inv_lum = 1.0 / max(dot(color, frame.luminance), 1e-5);
        // Porous leaf volumes already carry continuous vertex AO + shadow-map depth + RNA sky SSS;
        // damp screen-space GTAO weight on leaves so 1m connected block steps don't get dark AO rings.
        let ambient_fraction = dot(ambient, frame.luminance) * inv_lum * select(1.0, 0.35, leaves);
        // Dry sand keeps quartz GGX sun sparkles via `smoothness` without wasting Terrain SSR
        // raymarching across dry beaches/deserts (wet rain-soaked sand still gets puddle SSR).
        let base_refl = select(smoothstep(0.37, 0.79, smoothness), 0.0, is_sand);
        let reflectivity = select(max(wet_film, base_refl),
            0.0, leaves || plant || input.fluid != 0u);
        var refl_payload = vec3(0.0);
        if reflectivity > 0.0 {
            let no_v = clamp(dot(normal, view), 0.0, 1.0);
            let omv = 1.0 - no_v;
            let omv2 = omv * omv;
            let fresnel5 = omv2 * omv2 * omv;
            var fresnel = mix(reflectance, vec3(1.0), fresnel5);
            if conductor >= 230u && conductor <= 237u {
                fresnel = conductor_fresnel(conductor, no_v) * albedo;
            }
            if wet_film > 0.0 {
                let water_fresnel = mix(vec3(0.02), vec3(1.0), fresnel5);
                fresnel = mix(fresnel, water_fresnel, wet_film);
            }
            refl_payload = fresnel * reflectivity;
        }
        let direct_rgb = max(direct_diffuse_scale * sunlight - direct_diffuse_scale * sss_protected, vec3(0.0)) + foliage + specular;
        let direct_fraction = dot(direct_rgb, frame.luminance) * inv_lum;
        // Write macro/geometric normal to G-buffer (not high-frequency auto-bump) so
        // screen-space contact shadows, GTAO, and SSILVB GI stay 100% flicker-free.
        // Tag leaves/plants via foliage_surface_payload (0x001u) and logs via log_surface_payload (0x002u).
        var payload = surface_payload(refl_payload, ambient_fraction, sky, direct_fraction);
        if leaves || plant {
            payload = foliage_surface_payload(ambient_fraction, sky, direct_fraction);
        } else if is_log {
            payload = log_surface_payload(ambient_fraction, sky, direct_fraction);
        }
        set_surface(gbuffer_normal, smoothness, payload);
    }
    var shaded = vec4(color, input.albedo.a);
    if input.translucent && (glass || ice || transparent_solid) {
        shaded = refract_translucent(input, normal, albedo, ice, shaded);
    }
    return surface_fog(shaded, input.position);
}
