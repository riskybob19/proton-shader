override contact_ao: f32 = 0.65;
override terrain_reflections: bool = true;

// Keep the payload within 24 exact integer bits:
//   bits  0..11: reflectance RGB (4 bits each, sqrt-encoded; 0x001u = foliage, 0x002u = log/trunk)
//   bits 12..16: direct_fraction (5 bits = 32 levels, +/-1.5% distant shadow accuracy)
//   bits 17..20: ambient_fraction (4 bits = 16 levels)
//   bits 21..23: skylight level (3 bits = 8 levels)
fn surface_payload(fresnel: vec3<f32>, ambient: f32, skylight: f32, direct_fraction: f32) -> f32 {
    let rgb = vec3<u32>(round(sqrt(clamp(fresnel, vec3(0.0), vec3(1.0))) * 15.0));
    let direct = u32(round(clamp(direct_fraction, 0.0, 1.0) * 31.0));
    let a = u32(round(clamp(ambient, 0.0, 1.0) * 15.0));
    let sky = u32(round(clamp(skylight, 0.0, 1.0) * 7.0));
    var ref_bits = rgb.x | (rgb.y << 4u) | (rgb.z << 8u);
    if ref_bits == 1u || ref_bits == 2u {
        ref_bits = 0u;
    }
    return f32(ref_bits | (direct << 12u) | (a << 17u) | (sky << 21u));
}

fn foliage_surface_payload(ambient: f32, skylight: f32, direct_fraction: f32) -> f32 {
    let direct = u32(round(clamp(direct_fraction, 0.0, 1.0) * 31.0));
    let a = u32(round(clamp(ambient, 0.0, 1.0) * 15.0));
    let sky = u32(round(clamp(skylight, 0.0, 1.0) * 7.0));
    return f32(1u | (direct << 12u) | (a << 17u) | (sky << 21u));
}

fn log_surface_payload(ambient: f32, skylight: f32, direct_fraction: f32) -> f32 {
    let direct = u32(round(clamp(direct_fraction, 0.0, 1.0) * 31.0));
    let a = u32(round(clamp(ambient, 0.0, 1.0) * 15.0));
    let sky = u32(round(clamp(skylight, 0.0, 1.0) * 7.0));
    return f32(2u | (direct << 12u) | (a << 17u) | (sky << 21u));
}

fn surface_is_foliage(data: u32) -> bool {
    return data < LAVA_SURFACE_BASE && (data & 0xfffu) == 1u;
}

fn surface_is_log(data: u32) -> bool {
    return data < LAVA_SURFACE_BASE && (data & 0xfffu) == 2u;
}

fn surface_reflectance(data: u32) -> vec3<f32> {
    if (data & 0xfffu) <= 2u {
        return vec3(0.0);
    }
    let rgb = vec3<f32>(f32(data & 15u), f32((data >> 4u) & 15u), f32((data >> 8u) & 15u)) / 15.0;
    return rgb * rgb;
}

fn surface_direct(data: u32) -> f32 {
    return f32((data >> 12u) & 31u) * (1.0 / 31.0);
}

fn surface_ambient(data: u32) -> f32 {
    return f32((data >> 17u) & 15u) * (1.0 / 15.0);
}

fn surface_sky(data: u32) -> f32 {
    return f32((data >> 21u) & 7u) * (1.0 / 7.0);
}

// Sentinel range (bits 12..23 all 1s = 0xFFF000..0xFFFFFF) is unreachable by ordinary blocks
// because ambient_fraction + direct_fraction <= 1.0 cannot both be 1.0 simultaneously.
const LAVA_SURFACE_BASE: u32 = 0xFFF000u;

fn surface_is_lava(data: u32) -> bool {
    return data >= LAVA_SURFACE_BASE;
}

fn lava_surface_payload(tex_heat: f32, temp: f32) -> f32 {
    let q_tex = clamp(u32(round(clamp(tex_heat, 0.0, 1.0) * 63.0)), 0u, 63u);
    let q_tmp = clamp(u32(round(clamp(temp, 0.0, 1.0) * 63.0)), 0u, 63u);
    return f32(LAVA_SURFACE_BASE | (q_tex << 6u) | q_tmp);
}

fn lava_tex_heat(data: u32) -> f32 {
    return f32((data >> 6u) & 63u) * (1.0 / 63.0);
}

fn lava_temp(data: u32) -> f32 {
    return f32(data & 63u) * (1.0 / 63.0);
}

// Physical Planck blackbody chromaticity + Stefan-Boltzmann T^4 HDR radiance
// for basaltic magma across ~800K (charred crust) -> 1480K (incandescent fissures).
fn lava_blackbody(t: f32) -> vec3<f32> {
    let tc = clamp(t, 0.0, 1.0);
    let r = smoothstep(0.08, 0.42, tc);
    let g = pow(smoothstep(0.28, 0.94, tc), 1.45) * 0.86;
    let b = pow(smoothstep(0.66, 1.0, tc), 2.2) * 0.44;
    let radiance = pow(tc, 2.75) * 3.35;
    return vec3(r, g, b) * radiance;
}
