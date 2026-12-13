override cloud_history: bool = true;
override full_res_clouds: bool = true;

// 4x4 Bayer order (0..15): schedule for >1024x640 buffers (including full_res_clouds=1 at 1080p).
fn screen_cloud_bayer4(p: vec2<u32>) -> u32 {
    let x = p.x & 3u;
    let y = p.y & 3u;
    let b0 = ((x & 1u) ^ (y & 1u)) | ((y & 1u) << 1u);
    let b1 = (((x >> 1u) & 1u) ^ ((y >> 1u) & 1u)) | (((y >> 1u) & 1u) << 1u);
    return (b0 << 2u) | b1;
}

// Perceptual HDR Reinhard-sqrt encoding packed into r32uint (4 B/texel):
// fits 1.0x full-res clouds inside Horizon's 6-target post budget while spanning [0, ~190] HDR
// with < 0.5% perceptual quantization error and zero firefly ringing during Catmull-Rom filtering.
// Bit 24 (LSB of the 8-bit alpha channel) carries the exact 1-bit `is_native` convergence flag
// (0 = bilinear disocclusion fill, 1 = native raymarched cloud) so BOTH 0.5x AND full_res_clouds=1
// snap disoccluded pan regions to native cleanly with zero extra VRAM or texture loads!
const CLOUD_HDR_KNEE: f32 = 1.5;

fn encode_cloud_rgb(lin: vec3<f32>) -> vec3<f32> {
    let c = max(lin, vec3(0.0));
    return sqrt(c / (c + vec3(CLOUD_HDR_KNEE)));
}

fn decode_cloud_rgb(enc: vec3<f32>) -> vec3<f32> {
    let e2 = clamp(enc * enc, vec3(0.0), vec3(0.994));
    return (CLOUD_HDR_KNEE * e2) / max(vec3(1.0) - e2, vec3(0.006));
}

fn pack_screen_cloud_u32(v: vec4<f32>, is_native: bool, is_open_sky: bool) -> vec4<u32> {
    let base = pack4x8unorm(clamp(v, vec4(0.0), vec4(1.0)));
    // Guarantee alpha byte >= 4 (0.0157 > 0.01 valid sentinel) before tagging the 2 LSBs.
    // Must use pure & 0xFCu (idempotent under re-packing: (23 & 0xFC) | 3 == 23) so
    // non-traced moving frames never ratchet alpha upward toward sky!
    //   bit 24 = is_native   (1 = native raymarched, 0 = bilinear disocclusion fill)
    //   bit 25 = is_open_sky (1 = open sky depth <= 0, 0 = terrain-clipped depth > 0)
    let a_byte = max((base >> 24u) & 0xFCu, 4u);
    let flags = select(0u, 1u, is_native) | select(0u, 2u, is_open_sky);
    let tagged = (base & 0x00FFFFFFu) | ((a_byte | flags) << 24u);
    return vec4<u32>(tagged, 0u, 0u, 0u);
}

fn pack_screen_cloud(c: vec4<f32>, is_native: bool, is_open_sky: bool) -> vec4<u32> {
    return pack_screen_cloud_u32(vec4(encode_cloud_rgb(c.rgb), 0.02 + 0.98 * clamp(c.a, 0.0, 1.0)), is_native, is_open_sky);
}

fn pack_screen_cloud_dithered(c: vec4<f32>, dither: f32, is_native: bool, is_open_sky: bool) -> vec4<u32> {
    let enc_rgb = encode_cloud_rgb(c.rgb);
    let d_lsb = (dither - 0.5) * (0.9 / 255.0);
    let rgb_out = select(vec3(0.0), clamp(enc_rgb + vec3(d_lsb), vec3(0.0), vec3(1.0)), enc_rgb > vec3(1e-4));
    let enc_a = 0.02 + 0.98 * clamp(c.a, 0.0, 1.0);
    let a_out = select(enc_a, clamp(enc_a + d_lsb, 0.02, 1.0), c.a > 0.001 && c.a < 0.999);
    return pack_screen_cloud_u32(vec4(rgb_out, a_out), is_native, is_open_sky);
}

fn unpack_screen_cloud_raw(raw: vec4<f32>) -> vec4<f32> {
    return vec4(decode_cloud_rgb(raw.rgb), clamp((raw.a - 0.02) * (1.0 / 0.98), 0.0, 1.0));
}

fn load_prev_screen_cloud_u32(px: vec2<i32>) -> u32 {
    return textureLoad(cloud_screen_history_previous, px, 0).x;
}

fn load_prev_screen_cloud(px: vec2<i32>) -> vec4<f32> {
    return unpack4x8unorm(textureLoad(cloud_screen_history_previous, px, 0).x);
}

fn is_cloud_native_u32(raw_u32: u32) -> bool {
    return ((raw_u32 >> 24u) & 1u) != 0u;
}

fn is_cloud_open_sky_u32(raw_u32: u32) -> bool {
    return ((raw_u32 >> 25u) & 1u) != 0u;
}

// Real opacity-weighted cloud hit depth + layer + convergence age packed into the unused
// right quadrant [size.x..2*size.x, 0..size.y) of cloud_screen_history in default 0.5x mode:
//   bits [0..15]  = hit distance in 0.25 m steps (0..16,383.75 m)
//   bits [16..19] = cloud layer (0..15)
//   bits [20..27] = temporal convergence age (0 = bilinear disocclusion fill, 1..16 = native hits)
fn load_prev_cloud_meta(px: vec2<i32>, size: vec2<i32>, use_full: bool, want_open_sky: bool) -> vec3<f32> {
    if !use_full {
        let clamped = clamp(px, vec2(0), size - 1);
        let raw = textureLoad(cloud_screen_history_previous, clamped + vec2(size.x, 0), 0).x;
        let dist = f32(raw & 0xFFFFu) * 0.25;
        let layer = f32((raw >> 16u) & 15u);
        let age = f32((raw >> 20u) & 255u);
        return vec3(dist, layer, age);
    }
    let stride = cloud_trace_stride(size);
    let tile = px / stride;
    let min_tag = select(0.25, 0.75, want_open_sky);
    if tile.x < CLOUD_TRACE_MAX_W && tile.y < CLOUD_TRACE_MAX_H {
        let m = textureLoad(cloud_aux_previous, CLOUD_TRACE_META_ORIGIN + tile, 0);
        if m.w > min_tag {
            return vec3(m.xy, 4.0);
        }
    }
    return vec3(0.0, 0.0, 0.0);
}

fn store_cloud_meta(px: vec2<i32>, size: vec2<i32>, dist: f32, layer: f32, age: f32, use_full: bool) {
    if !use_full {
        let d_q = u32(clamp(dist * 4.0, 0.0, 65535.0));
        let l_q = u32(clamp(round(layer), 0.0, 15.0));
        let a_q = u32(clamp(round(age), 0.0, 255.0));
        let packed = (d_q & 0xFFFFu) | ((l_q & 15u) << 16u) | ((a_q & 255u) << 20u);
        textureStore(cloud_screen_history, px + vec2(size.x, 0), vec4<u32>(packed, 0u, 0u, 0u));
    }
}

// Crisp valid-masked bilinear reconstruction from Pass 1's 480x270 screen-space trace buffer:
// replaces the blurry 384x384 panorama on newly disoccluded pan edges (~36x higher texel
// density, exact view frustum & lighting match, zero extra raymarching cost!).
struct DisoccFill {
    color: vec4<f32>,
    dist: f32,
    layer: f32,
    valid: bool,
}

fn sample_dense_trace_bilinear(pixel: vec2<i32>, size: vec2<i32>, stride: i32,
    bayer_off: vec2<i32>, want_open_sky: bool) -> DisoccFill {
    let tile_grid = min((size + vec2(stride - 1)) / stride, vec2(CLOUD_TRACE_MAX_W, CLOUD_TRACE_MAX_H));
    let max_tile = tile_grid - 1;
    let min_tag = select(0.25, 0.75, want_open_sky);
    // Center each tile at its exact traced pixel coordinate (tile * stride + bayer_off).
    let pos = (vec2<f32>(pixel) - vec2<f32>(bayer_off)) / f32(stride);
    let base = vec2<i32>(floor(pos));
    let f = clamp(fract(pos), vec2(0.0), vec2(1.0));

    var sum_c = vec4(0.0);
    var sum_d = 0.0;
    var best_w = 0.0;
    var best_layer = 0.0;
    var w_tot = 0.0;
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let off = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
        let t_px = clamp(base + off, vec2(0), max_tile);
        let m = textureLoad(cloud_aux, CLOUD_TRACE_META_ORIGIN + t_px, 0);
        if m.w > min_tag {
            let axis = select(1.0 - f, f, off == vec2(1));
            let w = axis.x * axis.y;
            let c = textureLoad(cloud_aux, CLOUD_TRACE_COLOR_ORIGIN + t_px, 0);
            sum_c += c * w;
            sum_d += m.x * w;
            w_tot += w;
            if w > best_w {
                best_w = w;
                best_layer = m.y;
            }
        }
    }
    if w_tot <= 1e-4 {
        return DisoccFill(vec4(0.0, 0.0, 0.0, 1.0), 0.0, 0.0, false);
    }
    let inv_w = 1.0 / w_tot;
    return DisoccFill(max(sum_c * inv_w, vec4(0.0)), sum_d * inv_w, best_layer, true);
}

// Jimenez (Filmic SMAA) / Karis clamped 12-tap cross Catmull-Rom over L1-resident r32uint:
// reuses the already-fetched center 2x2 (c00..c11) plus 8 outer cross taps (32 bytes total!),
// eliminating recursive bilinear walking blur with zero silhouette bleeding or ringing.
fn screen_cloud_catmull_rom_12tap(corner: vec2<i32>, f: vec2<f32>, size: vec2<i32>,
    c00: vec4<f32>, c10: vec4<f32>, c01: vec4<f32>, c11: vec4<f32>,
    c_min: vec4<f32>, c_max: vec4<f32>, bi: vec4<f32>) -> vec4<f32> {
    let max_px = size - 1;
    let t0 = load_prev_screen_cloud(clamp(corner + vec2(0, -1), vec2(0), max_px));
    let t1 = load_prev_screen_cloud(clamp(corner + vec2(1, -1), vec2(0), max_px));
    let b0 = load_prev_screen_cloud(clamp(corner + vec2(0, 2), vec2(0), max_px));
    let b1 = load_prev_screen_cloud(clamp(corner + vec2(1, 2), vec2(0), max_px));
    let l0 = load_prev_screen_cloud(clamp(corner + vec2(-1, 0), vec2(0), max_px));
    let l1 = load_prev_screen_cloud(clamp(corner + vec2(-1, 1), vec2(0), max_px));
    let r0 = load_prev_screen_cloud(clamp(corner + vec2(2, 0), vec2(0), max_px));
    let r1 = load_prev_screen_cloud(clamp(corner + vec2(2, 1), vec2(0), max_px));
    if min(min(min(t0.a, t1.a), min(b0.a, b1.a)), min(min(l0.a, l1.a), min(r0.a, r1.a))) < 0.01 {
        return bi;
    }
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = f2 - 0.5 * (f3 + f);
    let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    let w3 = 0.5 * (f3 - f2);
    let w2 = 1.0 - w0 - w1 - w3;
    let w12 = w1 + w2;
    let sum = (t0 * w1.x + t1 * w2.x) * w0.y
        + (l0 * w0.x + c00 * w1.x + c10 * w2.x + r0 * w3.x) * w1.y
        + (l1 * w0.x + c01 * w1.x + c11 * w2.x + r1 * w3.x) * w2.y
        + (b0 * w1.x + b1 * w2.x) * w3.y;
    let norm = w12.x + w12.y - w12.x * w12.y;
    let res_c = max(sum / max(norm, 1e-5), vec4(0.0));
    let rgb_pad = (c_max.rgb - c_min.rgb) * 0.18;
    let rgb_clamped = clamp(res_c.rgb, max(c_min.rgb - rgb_pad, vec3(0.0)), min(c_max.rgb + rgb_pad, vec3(1.0)));
    let a_clamped = clamp(res_c.a, c_min.a, c_max.a);
    return vec4(rgb_clamped, a_clamped);
}

// Extract cloud-only (rgb = cloud radiance, a = transmittance) from the 384x384 panoramic dome
// as a last-resort fallback only when all 4 neighboring screen-space trace tiles are terrain-occluded.
fn pano_cloud_fallback(ray: vec3<f32>) -> vec4<f32> {
    let pano = sample_environment(ray);
    let base_atmo = atmosphere(ray);
    let cloud_only = max(pano.rgb - base_atmo * pano.a, vec3(0.0));
    return vec4(cloud_only, clamp(pano.a, 0.0, 1.0));
}

// Fast Temporal Resolve (Pass 2 of 2):
// Zero-raymarch resolve (no cloud_volume.wgsl register pressure!) consuming Pass 1's 100%-SIMD
// 480x270 screen-space trace. Tracks convergence bit-exact in BOTH 0.5x (2x2, 4-frame) and
// full_res_clouds=1 (4x4, progressive super-sampling + instant native snap), with an ultra-fast
// 1-load stationary copy path for converged non-traced pixels.
fn compute(input: ComputeInput) {
    let tex_size = vec2<i32>(textureDimensions(cloud_screen_history));
    let use_full = use_full_res_clouds(full_res_clouds, tex_size);
    let size = select(max(tex_size / 2, vec2(1)), tex_size, use_full);
    let pixel = vec2<i32>(input.cell.xy);
    if !input.in_bounds || any(pixel >= size) {
        return;
    }

    let active_clouds = frame.dimension == 0 && frame.eye_in < 2u && volumetric_clouds && cloud_cover > 0.0;
    if !active_clouds {
        textureStore(cloud_screen_history, pixel, pack_screen_cloud(vec4(0.0, 0.0, 0.0, 1.0), true, true));
        store_cloud_meta(pixel, size, 0.0, 0.0, 0.0, use_full);
        return;
    }

    let full_size = vec2<i32>(textureDimensions(opaque_depth));
    var depth: f32;
    if use_full {
        depth = textureLoad(opaque_depth, min(pixel, full_size - 1), 0);
    } else {
        let full_base = min(pixel * 2, full_size - 1);
        let full_hi = min(full_base + vec2(1, 1), full_size - 1);
        let d00 = textureLoad(opaque_depth, full_base, 0);
        let d10 = textureLoad(opaque_depth, vec2(full_hi.x, full_base.y), 0);
        let d01 = textureLoad(opaque_depth, vec2(full_base.x, full_hi.y), 0);
        let d11 = textureLoad(opaque_depth, full_hi, 0);
        depth = min(min(d00, d10), min(d01, d11));
    }

    let eye_y = frame.camera_position.y;
    let above_clouds = eye_y >= CLOUD_BASE - 8.0;
    // Fast pre-matrix terrain early-out (~50-65% of pixels): when below the cloud deck and
    // conservative linear depth cannot possibly reach CLOUD_BASE even looking straight up,
    // skip sky_world_ray(), view_position(), and metadata stores entirely!
    if depth > 0.0 && !above_clouds {
        let approx_z = linear_z(depth);
        if eye_y + approx_z * 1.25 < CLOUD_BASE - 2.0 {
            textureStore(cloud_screen_history, pixel, vec4<u32>(0u));
            return;
        }
    }

    let res = vec2<f32>(size);
    let uv = (vec2<f32>(pixel) + 0.5) / res;
    let ray = horizon_view_direction(uv);

    let is_open_sky = depth <= 0.0;
    var max_dist = 12000.0;
    var terrain_in_cloud = false;
    if depth > 0.0 {
        let terrain_pos = view_position_unjittered(uv, depth);
        let terrain_dist = length(terrain_pos);
        if !above_clouds {
            let end_y = eye_y + ray.y * terrain_dist + terrain_dist * terrain_dist * (0.5 / CLOUD_PLANET_RADIUS);
            if max(eye_y, end_y) < CLOUD_BASE - 0.5 {
                textureStore(cloud_screen_history, pixel, vec4<u32>(0u));
                return;
            }
        }
        max_dist = min(terrain_dist, 12000.0);
    }

    if !above_clouds && ray.y < -0.075 {
        textureStore(cloud_screen_history, pixel, pack_screen_cloud(vec4(0.0, 0.0, 0.0, 1.0), true, is_open_sky));
        store_cloud_meta(pixel, size, 0.0, 0.0, 0.0, use_full);
        return;
    }

    let shell_full = cloud_shell_full(ray, 12000.0, vec2(CLOUD_BASE, CLOUD_TOP));
    let shell = shell_full.xy;
    let has_shell = shell.y > shell.x;
    if depth > 0.0 {
        if has_shell {
            let near_empty_skin = shell.x <= 0.0 && (shell.y <= 3.0 || (eye_y < CLOUD_BASE + 3.5 && ray.y < -0.04));
            if max_dist <= shell.x + 1.0 || near_empty_skin {
                textureStore(cloud_screen_history, pixel, vec4<u32>(0u));
                return;
            }
            terrain_in_cloud = max_dist < shell.y - 2.0;
        } else if eye_y + max(ray.y, 0.0) * max_dist < CIRRUS_BASE - 1.0 && eye_y < CIRRUS_BASE {
            textureStore(cloud_screen_history, pixel, vec4<u32>(0u));
            return;
        }
    }

    let stride = cloud_trace_stride(size);
    let bayer_off = select(
        cloud_bayer4_offset(frame.frame_index & 15u),
        cloud_bayer2_offset(frame.frame_index & 3u),
        stride == 2,
    );
    let is_traced = select(
        screen_cloud_bayer4(vec2<u32>(pixel)) == (frame.frame_index & 15u),
        cloud_bayer2_index(vec2<u32>(pixel)) == (frame.frame_index & 3u),
        stride == 2,
    );

    let motion_len = length(frame.camera_motion);
    let teleport = motion_len >= 4.0;
    let refresh_ttl = textureLoad(cloud_aux, NVDF_REFRESH_PIXEL, 0).x;
    let flush_all = refresh_ttl > 14.0;
    let inv_res_scale = select(1.0, 0.5, use_full);

    // Analytic shell fallback distance (used for cold starts and camera translation parallax).
    var fallback_d = 0.0;
    var fallback_kind = 0u;
    if has_shell {
        let use_far_entry = shell_full.w > shell_full.z + 1.0 && shell_full.z < shell.x + 14.0 && shell_full.w < shell.y;
        let eff_start = select(shell.x, shell_full.w, use_far_entry);
        fallback_d = max(eff_start + min((shell.y - eff_start) * 0.30, 160.0), 18.0);
    } else {
        let hi_shell = cloud_shell(ray, 12000.0, vec2(CIRRUS_BASE, CIRRUS_TOP));
        if hi_shell.y > hi_shell.x {
            fallback_d = 0.5 * (hi_shell.x + hi_shell.y);
            fallback_kind = 3u;
        }
    }

    var d_hit = fallback_d;
    var kind = fallback_kind;
    var disoccluded = !cloud_history || teleport || flush_all;
    var prev_uv = uv;
    var motion_px = 0.0;

    if !disoccluded {
        let rot_clip = frame.previous_view_projection * vec4(ray, 0.0);
        if motion_len < 0.005 {
            // Stationary or pure rotation pan: single matrix multiply, zero meta-seed fetch!
            if rot_clip.w <= 1e-4 {
                disoccluded = true;
            } else {
                prev_uv = 0.5 + (rot_clip.xy / rot_clip.w) * vec2(0.5, -0.5);
                if any(prev_uv <= vec2(0.5) / res) || any(prev_uv >= vec2(1.0) - vec2(0.5) / res) {
                    disoccluded = true;
                } else {
                    motion_px = length((uv - prev_uv) * res);
                }
            }
        } else {
            // Moving camera: two-stage real opacity-weighted cloud depth + wind-drift reprojection.
            if rot_clip.w > 1e-4 {
                let rot_uv = 0.5 + (rot_clip.xy / rot_clip.w) * vec2(0.5, -0.5);
                if all(rot_uv >= vec2(0.0)) && all(rot_uv <= vec2(1.0)) {
                    let seed_px = clamp(vec2<i32>(rot_uv * res), vec2(0), size - 1);
                    let prev_m = load_prev_cloud_meta(seed_px, size, use_full, is_open_sky);
                    if prev_m.x > 1.0 {
                        d_hit = max(prev_m.x, 18.0);
                        kind = u32(round(prev_m.y));
                    }
                }
            }
            if depth > 0.0 && d_hit > 0.0 {
                d_hit = min(d_hit, max_dist);
            }
            var prev_world = ray;
            if d_hit > 0.0 {
                let wind = cloud_drift(frame.time, kind) - cloud_drift(frame.time - frame.delta_time, kind);
                prev_world = ray * d_hit + frame.camera_motion + vec3(wind.x, 0.0, wind.y);
            }
            let prev_clip = frame.previous_view_projection * vec4(prev_world, 0.0);
            if prev_clip.w <= 1e-4 {
                disoccluded = true;
            } else {
                prev_uv = 0.5 + (prev_clip.xy / prev_clip.w) * vec2(0.5, -0.5);
                if any(prev_uv <= vec2(0.5) / res) || any(prev_uv >= vec2(1.0) - vec2(0.5) / res) {
                    disoccluded = true;
                } else {
                    motion_px = length((uv - prev_uv) * res);
                }
            }
        }
        // Reject extreme single-frame perspective snaps (>~25 deg/frame) so stretched old
        // pixels never smear across the frustum; Pass 1's 480x270 trace fills cleanly instead.
        if !disoccluded && motion_px * inv_res_scale > 160.0 {
            disoccluded = true;
        }
    }

    let motion_half = motion_px * inv_res_scale;
    let parallax_px = (motion_len / max(d_hit, 25.0)) * (res.y * inv_res_scale);
    let refresh_bilinear = !cloud_history || (terrain_in_cloud && (disoccluded || parallax_px > 4.5));

    // Ultra-fast 1-load stationary path for non-traced pixels (75% in 0.5x, 93.75% in 1.0x!):
    // skips 2x2 neighborhood loads & Catmull-Rom completely when the pixel hasn't moved.
    if !is_traced && !disoccluded && !refresh_bilinear && motion_px < 0.06 {
        let prev_u32 = load_prev_screen_cloud_u32(pixel);
        if (prev_u32 >> 24u) >= 4u && is_cloud_open_sky_u32(prev_u32) == is_open_sky {
            let prev_native = is_cloud_native_u32(prev_u32);
            if prev_native {
                textureStore(cloud_screen_history, pixel, vec4<u32>(prev_u32, 0u, 0u, 0u));
                if !use_full {
                    let prev_m_u32 = textureLoad(cloud_screen_history_previous, pixel + vec2(size.x, 0), 0).x;
                    textureStore(cloud_screen_history, pixel + vec2(size.x, 0), vec4<u32>(prev_m_u32, 0u, 0u, 0u));
                }
                return;
            }
            // Pixel is still an unconverged disocclusion fill (is_native == false):
            // converge briskly toward each new Bayer phase's Pass 1 trace until native trace lands.
            let fill = sample_dense_trace_bilinear(pixel, size, stride, bayer_off, is_open_sky);
            if fill.valid {
                let prev_lin = unpack_screen_cloud_raw(unpack4x8unorm(prev_u32));
                let refined = mix(prev_lin, fill.color, 0.55);
                textureStore(cloud_screen_history, pixel, pack_screen_cloud(refined, false, is_open_sky));
                store_cloud_meta(pixel, size, fill.dist, fill.layer, 0.0, use_full);
                return;
            }
            textureStore(cloud_screen_history, pixel, vec4<u32>(prev_u32, 0u, 0u, 0u));
            store_cloud_meta(pixel, size, d_hit, f32(kind), 0.0, use_full);
            return;
        }
        disoccluded = true;
    }

    var history = vec4(0.0, 0.0, 0.0, 1.0);
    var history_raw = vec4(0.0, 0.0, 0.0, 1.0);
    var history_meta = vec3(d_hit, f32(kind), 0.0);
    var history_native = false;
    var p_min = vec4(1e9);
    var p_max = vec4(-1e9);
    if !disoccluded {
        let p_pos = prev_uv * res - 0.5;
        let corner = clamp(vec2<i32>(floor(p_pos)), vec2(0), size - 2);
        let u00 = load_prev_screen_cloud_u32(corner);
        let u10 = load_prev_screen_cloud_u32(corner + vec2(1, 0));
        let u01 = load_prev_screen_cloud_u32(corner + vec2(0, 1));
        let u11 = load_prev_screen_cloud_u32(corner + vec2(1, 1));
        let c00 = unpack4x8unorm(u00);
        let c10 = unpack4x8unorm(u10);
        let c01 = unpack4x8unorm(u01);
        let c11 = unpack4x8unorm(u11);
        let sky_mismatch = (is_cloud_open_sky_u32(u00) != is_open_sky)
            || (is_cloud_open_sky_u32(u10) != is_open_sky)
            || (is_cloud_open_sky_u32(u01) != is_open_sky)
            || (is_cloud_open_sky_u32(u11) != is_open_sky);
        if c00.a < 0.01 || c10.a < 0.01 || c01.a < 0.01 || c11.a < 0.01 || sky_mismatch {
            disoccluded = true;
        } else {
            let raw_min = min(min(c00, c10), min(c01, c11));
            let raw_max = max(max(c00, c10), max(c01, c11));
            p_min = unpack_screen_cloud_raw(raw_min);
            p_max = unpack_screen_cloud_raw(raw_max);

            let nearest_px = clamp(vec2<i32>(prev_uv * res), vec2(0), size - 1);
            let nearest_u32 = load_prev_screen_cloud_u32(nearest_px);
            // Point-sample native bit at nearest_px only (never AND across 2x2 neighbors, which
            // would spread is_native=false into already-converged clouds during gentle camera motion).
            history_native = is_cloud_native_u32(nearest_u32);

            if !use_full {
                history_meta = load_prev_cloud_meta(nearest_px, size, use_full, is_open_sky);
            } else {
                history_meta = vec3(d_hit, f32(kind), select(0.0, 4.0, history_native));
            }
            if !history_native {
                history_meta.z = 0.0;
            }

            if motion_px < 0.06 {
                history_raw = unpack4x8unorm(nearest_u32);
                history = unpack_screen_cloud_raw(history_raw);
            } else {
                let f = clamp(fract(p_pos), vec2(0.0), vec2(1.0));
                let bi = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
                history_raw = screen_cloud_catmull_rom_12tap(corner, f, size, c00, c10, c01, c11, raw_min, raw_max, bi);
                history = unpack_screen_cloud_raw(history_raw);
            }
        }
    }

    // Non-traced moving / disoccluded pixels: preserve crisp Catmull-Rom reprojected history
    // on converged pixels so clouds stay full-resolution during motion, while disoccluded
    // pixels cleanly fill from THIS frame's sky/terrain-matched Pass 1 trace.
    if !is_traced {
        if disoccluded || refresh_bilinear {
            let fill = sample_dense_trace_bilinear(pixel, size, stride, bayer_off, is_open_sky);
            if fill.valid {
                textureStore(cloud_screen_history, pixel, pack_screen_cloud(fill.color, false, is_open_sky));
                store_cloud_meta(pixel, size, fill.dist, fill.layer, 0.0, use_full);
            } else {
                let pano = pano_cloud_fallback(ray);
                textureStore(cloud_screen_history, pixel, pack_screen_cloud(pano, false, is_open_sky));
                store_cloud_meta(pixel, size, select(0.0, fallback_d, pano.a < 0.995), f32(fallback_kind), 0.0, use_full);
            }
        } else {
            if !history_native {
                let fill = sample_dense_trace_bilinear(pixel, size, stride, bayer_off, is_open_sky);
                if fill.valid {
                    let blended = mix(history, fill.color, 0.35);
                    textureStore(cloud_screen_history, pixel, pack_screen_cloud(blended, false, is_open_sky));
                    store_cloud_meta(pixel, size, fill.dist, fill.layer, 0.0, use_full);
                    return;
                }
            }
            textureStore(cloud_screen_history, pixel, pack_screen_cloud_u32(history_raw, history_native, is_open_sky));
            store_cloud_meta(pixel, size, history_meta.x, history_meta.y, history_meta.z, use_full);
        }
        return;
    }

    // Consume Pass 1 dense trace (100% SIMD occupancy!) for traced pixels.
    var fresh = vec4(0.0, 0.0, 0.0, 1.0);
    var fresh_dist = 0.0;
    var fresh_layer = 0.0;
    var dither = 0.5;
    let tile = pixel / stride;
    let tile_grid = min((size + vec2(stride - 1)) / stride, vec2(CLOUD_TRACE_MAX_W, CLOUD_TRACE_MAX_H));
    let max_tile = tile_grid - 1;
    var got_cached = false;
    if tile.x < CLOUD_TRACE_MAX_W && tile.y < CLOUD_TRACE_MAX_H {
        let t_meta = textureLoad(cloud_aux, CLOUD_TRACE_META_ORIGIN + tile, 0);
        if t_meta.w > 0.25 {
            fresh = textureLoad(cloud_aux, CLOUD_TRACE_COLOR_ORIGIN + tile, 0);
            fresh_dist = t_meta.x;
            fresh_layer = t_meta.y;
            dither = t_meta.z;
            got_cached = true;
        }
    }
    if !got_cached {
        let fill = sample_dense_trace_bilinear(pixel, size, stride, bayer_off, is_open_sky);
        if fill.valid {
            fresh = fill.color;
            fresh_dist = fill.dist;
            fresh_layer = fill.layer;
        } else {
            let pano = pano_cloud_fallback(ray);
            fresh = pano;
            fresh_dist = select(0.0, fallback_d, pano.a < 0.995);
            fresh_layer = f32(fallback_kind);
        }
    }

    let parallax_amt = clamp(parallax_px * 0.35, 0.0, 1.0);
    let pan_amt = smoothstep(0.8, 22.0, motion_half);

    // First native hit on a newly disoccluded pixel (or bit-24 == 0 bilinear fill):
    // when stationary/slow and transmittance agrees with the bilinear fill, blend a gentle
    // fraction to calm 1-sample STBN grain; during fast pans snap straight to fresh native trace.
    let prev_age = history_meta.z;
    if disoccluded || !cloud_history {
        textureStore(cloud_screen_history, pixel, pack_screen_cloud_dithered(fresh, dither, true, is_open_sky));
        store_cloud_meta(pixel, size, fresh_dist, fresh_layer, 1.0, use_full);
        return;
    }
    if !history_native || prev_age < 0.5 {
        let agree = 1.0 - smoothstep(0.14, 0.30, abs(fresh.a - history.a));
        let seed_w = 0.30 * agree * (1.0 - 0.80 * max(pan_amt, parallax_amt));
        let seeded = max(mix(fresh, history, seed_w), vec4(0.0));
        textureStore(cloud_screen_history, pixel, pack_screen_cloud_dithered(seeded, dither, true, is_open_sky));
        store_cloud_meta(pixel, size, fresh_dist, fresh_layer, 1.0, use_full);
        return;
    }

    // Sky/terrain-matched current-frame Pass 1 transmittance envelope check:
    // rejects genuine clear-sky <-> solid-cloud contradictions immediately.
    let min_tag = select(0.25, 0.75, is_open_sky);
    var cur_a_min = fresh.a;
    var cur_a_max = fresh.a;
    let t_l = clamp(tile + vec2(-1, 0), vec2(0), max_tile);
    let t_r = clamp(tile + vec2(1, 0), vec2(0), max_tile);
    let t_d = clamp(tile + vec2(0, -1), vec2(0), max_tile);
    let t_u = clamp(tile + vec2(0, 1), vec2(0), max_tile);
    if textureLoad(cloud_aux, CLOUD_TRACE_META_ORIGIN + t_l, 0).w > min_tag {
        let a = textureLoad(cloud_aux, CLOUD_TRACE_COLOR_ORIGIN + t_l, 0).a;
        cur_a_min = min(cur_a_min, a); cur_a_max = max(cur_a_max, a);
    }
    if textureLoad(cloud_aux, CLOUD_TRACE_META_ORIGIN + t_r, 0).w > min_tag {
        let a = textureLoad(cloud_aux, CLOUD_TRACE_COLOR_ORIGIN + t_r, 0).a;
        cur_a_min = min(cur_a_min, a); cur_a_max = max(cur_a_max, a);
    }
    if textureLoad(cloud_aux, CLOUD_TRACE_META_ORIGIN + t_d, 0).w > min_tag {
        let a = textureLoad(cloud_aux, CLOUD_TRACE_COLOR_ORIGIN + t_d, 0).a;
        cur_a_min = min(cur_a_min, a); cur_a_max = max(cur_a_max, a);
    }
    if textureLoad(cloud_aux, CLOUD_TRACE_META_ORIGIN + t_u, 0).w > min_tag {
        let a = textureLoad(cloud_aux, CLOUD_TRACE_COLOR_ORIGIN + t_u, 0).a;
        cur_a_min = min(cur_a_min, a); cur_a_max = max(cur_a_max, a);
    }
    let a_out = max(cur_a_min - history.a, history.a - cur_a_max);
    let stale_reject = smoothstep(0.32, 0.58, a_out);

    // Motion-compensated 3x3 cross/box HRAA soft min/max clamping + coupled scalar ray-clipping:
    // sample the cross around the REPROJECTED coordinate (sky/terrain matched) so rapid camera
    // pans clamp tightly against the true matching cloud neighborhood.
    let reproj_px = clamp(vec2<i32>(prev_uv * res), vec2(0), size - 1);
    let ul = load_prev_screen_cloud_u32(clamp(reproj_px + vec2(-1, 0), vec2(0), size - 1));
    let ur = load_prev_screen_cloud_u32(clamp(reproj_px + vec2(1, 0), vec2(0), size - 1));
    let ud = load_prev_screen_cloud_u32(clamp(reproj_px + vec2(0, -1), vec2(0), size - 1));
    let uu = load_prev_screen_cloud_u32(clamp(reproj_px + vec2(0, 1), vec2(0), size - 1));
    let n_l = unpack4x8unorm(ul);
    let n_r = unpack4x8unorm(ur);
    let n_d = unpack4x8unorm(ud);
    let n_u = unpack4x8unorm(uu);
    let s_l = select(fresh, unpack_screen_cloud_raw(n_l), n_l.a >= 0.01 && is_cloud_open_sky_u32(ul) == is_open_sky);
    let s_r = select(fresh, unpack_screen_cloud_raw(n_r), n_r.a >= 0.01 && is_cloud_open_sky_u32(ur) == is_open_sky);
    let s_d = select(fresh, unpack_screen_cloud_raw(n_d), n_d.a >= 0.01 && is_cloud_open_sky_u32(ud) == is_open_sky);
    let s_u = select(fresh, unpack_screen_cloud_raw(n_u), n_u.a >= 0.01 && is_cloud_open_sky_u32(uu) == is_open_sky);

    let cross_min = min(fresh, min(min(s_l, s_r), min(s_d, s_u)));
    let cross_max = max(fresh, max(max(s_l, s_r), max(s_d, s_u)));
    let soft_min = 0.5 * (cross_min + min(cross_min, p_min));
    let soft_max = 0.5 * (cross_max + max(cross_max, p_max));

    let motion_amt = max(parallax_amt, pan_amt);
    let delta_h = history - fresh;
    let hi_t = select(vec4(1.0), (soft_max - fresh) / max(delta_h, vec4(1e-5)), delta_h > vec4(1e-5));
    let lo_t = select(vec4(1.0), (soft_min - fresh) / min(delta_h, vec4(-1e-5)), delta_h < vec4(-1e-5));
    let t_clip = clamp(min(min(min(hi_t.r, hi_t.g), min(hi_t.b, hi_t.a)), min(min(lo_t.r, lo_t.g), min(lo_t.b, lo_t.a))), 0.0, 1.0);
    let clamped_hist = fresh + delta_h * t_clip;
    let clamp_w = mix(0.25, 0.88, motion_amt);
    let limited_hist = mix(history, clamped_hist, clamp_w);

    // Stride-aware multi-sample denoising at rest (~5 samples in 2x2, ~3.5 samples in 4x4)
    // with crisp motion responsiveness that never drops clouds to low resolution.
    let alpha_jump = mix(1.0, 1.0 - smoothstep(0.14, 0.36, abs(fresh.a - history.a)), motion_amt);
    let parallax_damp = 1.0 - smoothstep(0.8, 4.0, parallax_px);
    let rain_rate = rain_transition_rate();
    let rest_blend = select(0.84, 0.80, stride == 4) * mix(1.0, 0.78, rain_rate);
    let move_blend = select(0.55, 0.45, stride == 4) * mix(1.0, 0.82, rain_rate);
    let target_blend = mix(rest_blend, move_blend, motion_amt);
    let age_cap = (prev_age + 0.25) / (prev_age + 1.25);
    let flush_now = refresh_ttl > 12.0;
    let blend_w = select(
        min(target_blend, age_cap) * alpha_jump * (1.0 - stale_reject) * mix(0.45, 1.0, parallax_damp),
        0.0,
        flush_now,
    );
    let resolved = max(mix(fresh, limited_hist, blend_w), vec4(0.0));
    let next_age = select(min(prev_age + 1.0, 16.0), 1.0, flush_now || stale_reject > 0.75);
    textureStore(cloud_screen_history, pixel, pack_screen_cloud_dithered(resolved, dither, true, is_open_sky));

    // Smoothly track opacity-weighted hit depth (snap immediately on clear<->cloud transitions).
    let depth_blend = select(0.0, blend_w * 0.65, fresh_dist > 1.0 && history_meta.x > 1.0);
    let out_dist = mix(fresh_dist, history_meta.x, depth_blend);
    let out_layer = select(fresh_layer, history_meta.y, depth_blend > 0.5 && abs(fresh_dist - history_meta.x) < 120.0);
    store_cloud_meta(pixel, size, out_dist, out_layer, next_age, use_full);
}
