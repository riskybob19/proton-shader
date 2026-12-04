// Physical Born & Wolf conductor Fresnel from CRC Handbook / RefractiveIndex.info
// optical constants (n, k) at Rec.709 primaries (650 nm, 550 nm, 450 nm) for LabPBR IDs 230..237:
//   230 Iron, 231 Gold, 232 Aluminum, 233 Chrome, 234 Copper, 235 Lead, 236 Platinum, 237 Silver.
fn conductor_fresnel(code: u32, cosine: f32) -> vec3<f32> {
    var n: vec3<f32>;
    var k: vec3<f32>;
    switch code {
        case 230u: { n = vec3(2.91, 2.95, 2.63); k = vec3(3.09, 2.93, 2.76); } // Iron (Fe)
        case 231u: { n = vec3(0.16, 0.42, 1.48); k = vec3(3.60, 2.35, 1.88); } // Gold (Au)
        case 232u: { n = vec3(1.56, 1.02, 0.62); k = vec3(7.71, 6.66, 5.47); } // Aluminum (Al)
        case 233u: { n = vec3(3.11, 3.18, 2.32); k = vec3(3.33, 3.30, 3.13); } // Chrome (Cr)
        case 234u: { n = vec3(0.21, 0.94, 1.17); k = vec3(3.67, 2.59, 2.40); } // Copper (Cu)
        case 235u: { n = vec3(2.25, 2.01, 1.65); k = vec3(3.80, 3.55, 3.20); } // Lead (Pb)
        case 236u: { n = vec3(2.38, 2.13, 1.85); k = vec3(4.26, 3.74, 3.15); } // Platinum (Pt)
        default:   { n = vec3(0.05, 0.06, 0.05); k = vec3(4.41, 3.60, 2.67); } // Silver (Ag)
    }
    let c = clamp(cosine, 0.001, 1.0);
    let c2 = c * c;
    let n2_k2 = n * n + k * k;
    let two_nc = 2.0 * n * c;
    let rs = (n2_k2 - two_nc + c2) / max(n2_k2 + two_nc + c2, vec3(1e-5));
    let rp = (n2_k2 * c2 - two_nc + 1.0) / max(n2_k2 * c2 + two_nc + 1.0, vec3(1e-5));
    return clamp(0.5 * (rs + rp), vec3(0.0), vec3(1.0));
}
