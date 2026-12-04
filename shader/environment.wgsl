const ENV_WIDTH: f32 = 384.0;
const ENV_HEIGHT: f32 = 384.0;
const ENV_SIZE: f32 = 384.0;
// Camera-centered rational warp covers +/-4.14 km in 194x96 texels with ~3.4m/texel
// precision near the player and zero procedural FBM fallback on 32-64 chunk horizons.
const CLOUD_SHADOW_WARP_K: f32 = 360.0;
const CLOUD_SHADOW_MAX_S: f32 = 0.92;
const CLOUD_MAP_WIDTH: f32 = 194.0;
const CLOUD_MAP_HEIGHT: f32 = 96.0;
const CLOUD_MAP_ORIGIN: vec2<f32> = vec2(384.0, 0.0);

fn cloud_shadow_map_uv(projected: vec2<f32>) -> vec2<f32> {
    let s = clamp(projected / (abs(projected) + vec2(CLOUD_SHADOW_WARP_K)),
        vec2(-CLOUD_SHADOW_MAX_S), vec2(CLOUD_SHADOW_MAX_S));
    return 0.5 + s * (0.5 / CLOUD_SHADOW_MAX_S);
}

fn cloud_shadow_map_world_xz(shadow_uv: vec2<f32>) -> vec2<f32> {
    let s = clamp((shadow_uv * 2.0 - 1.0) * CLOUD_SHADOW_MAX_S,
        vec2(-CLOUD_SHADOW_MAX_S), vec2(CLOUD_SHADOW_MAX_S));
    return s * CLOUD_SHADOW_WARP_K / (vec2(1.0) - abs(s));
}
const CLOUD_MIN_ELEVATION: f32 = -0.08;
const CLOUD_ELEVATION_SPAN: f32 = 0.5 * PI - CLOUD_MIN_ELEVATION;
const CLOUD_MIN_Y: f32 = -0.08;

// Conflict-free Nubis3 3D NVDF + JFA SDF + 3-param Beer Shadow Map + 16 km RGBA Weather Map
// + Dense Quarter-Res Trace Scratch Band packed into cloud_aux (1024x768):
//   [0..384, 0..384):     pole-free Lambert Azimuthal Disk temporal cloud aux (reflections/SH)
//   [384..578, 0..96):    camera-centered cloud shadow & coverage map
//   [384..416, 128..160): octahedral directional skylight atlas
//   (384, 200):           NVDF metadata (anchor_x, anchor_z, weather_key, valid)
//   (385, 200):           Panorama fast-refresh TTL counter (frames remaining after jump)
//   (386, 200):           Weather Map metadata (wm_anchor_x, wm_anchor_z, weather_key, valid)
//   (387, 200):           Beer Shadow Map metadata (bsm_anchor_x, bsm_anchor_z, weather_key, valid)
//   [640..896, 0..256):   256x256 16 km world-space RGBA Weather Map (62.5 m/texel)
//     .r = coverage, .g = precipitation/absorption, .b = cloud_type, .a = base_lift
//   [896..1024, 0..128):  128x128 6.4 km Light-Space 3-Param Beer Shadow Map (50 m/texel)
//     .r = s_front (m from CLOUD_TOP), .g = mean_ext, .b = total_tau, .a = s_back
//   [0..1024, 384..448):  64x16x64 3D NVDF (16 horizontal 64x64 Y-slices, unified 168..648 m troposphere)
//     .r = dimensional_profile, .g = detail_type, .b = JFA sdf_dist, .a = voxel_sun_depth
//   [0..512, 448..768):   Dense 1/4x1/4 screen-space cloud trace color (linear HDR rgb, transmittance)
//   [512..1024, 448..768): Dense 1/4x1/4 screen-space cloud trace meta (hit_dist, layer, dither, valid)
const NVDF_ORIGIN = vec2<i32>(0, 384);
const NVDF_META_PIXEL = vec2<i32>(384, 200);
const NVDF_REFRESH_PIXEL = vec2<i32>(385, 200);
const WEATHER_META_PIXEL = vec2<i32>(386, 200);
const BSM_META_PIXEL = vec2<i32>(387, 200);
const WEATHER_MAP_ORIGIN = vec2<i32>(640, 0);
const WEATHER_MAP_RES: f32 = 256.0;
const WEATHER_MAP_EXTENT: f32 = 16000.0;
const WEATHER_MAP_CELL: f32 = 62.5;
const BSM_ORIGIN = vec2<i32>(896, 0);
const BSM_RES: f32 = 128.0;
const BSM_EXTENT: f32 = 6400.0;
const BSM_CELL: f32 = 50.0;
const CLOUD_TRACE_COLOR_ORIGIN = vec2<i32>(0, 448);
const CLOUD_TRACE_META_ORIGIN = vec2<i32>(512, 448);
const CLOUD_TRACE_MAX_W: i32 = 512;
const CLOUD_TRACE_MAX_H: i32 = 320;
const NVDF_RES_XZ: f32 = 64.0;
const NVDF_RES_Y: f32 = 16.0;
const NVDF_CELL_XZ: f32 = 64.0;
const NVDF_BASE_Y: f32 = 168.0;
const NVDF_TOP_Y: f32 = 648.0;
const NVDF_CELL_Y: f32 = 30.0;

fn bsm_anchor_cell(cam_xz: vec2<f32>) -> vec2<f32> {
    return floor(cam_xz * (1.0 / BSM_CELL));
}

fn bsm_snap_anchor(cam_xz: vec2<f32>) -> vec2<f32> {
    return bsm_anchor_cell(cam_xz) * BSM_CELL;
}

fn bsm_pixel_world_xz(local_px: vec2<i32>, anchor: vec2<f32>) -> vec2<f32> {
    return anchor + (vec2<f32>(local_px) - vec2(BSM_RES * 0.5 - 0.5)) * BSM_CELL;
}

fn bsm_read_meta(aux_tex: texture_2d<f32>) -> vec4<f32> {
    let raw = textureLoad(aux_tex, BSM_META_PIXEL, 0);
    return vec4(raw.xy * BSM_CELL, raw.z, raw.w);
}

// Hardware-bilinear lookup into the 6.4 km 3-parameter Beer Shadow Map packed in cloud_aux.
// Returns .a < 0.0 sentinel if uninitialized or outside +/-3.2 km.
fn bsm_sample_raw(aux_tex: texture_2d<f32>, bsm_meta: vec4<f32>, top_xz: vec2<f32>) -> vec4<f32> {
    if bsm_meta.w <= 0.5 {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    let local_px = (top_xz - bsm_meta.xy) * (1.0 / BSM_CELL) + vec2(BSM_RES * 0.5);
    if any(local_px < vec2(0.5)) || any(local_px > vec2(BSM_RES - 0.5)) {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    let clamped = clamp(local_px, vec2(0.5), vec2(BSM_RES - 0.5));
    let uv = (vec2<f32>(BSM_ORIGIN) + clamped) / vec2<f32>(textureDimensions(aux_tex));
    return textureSampleLevel(aux_tex, cloud_noise_atlas_sampler, uv, 0.0);
}

// 1-fetch Beer Shadow Map optical depth (density-meters) from CLOUD_TOP down to `world`.
// Returns < 0.0 if outside the 6.4 km BSM domain or light is below horizon.
fn bsm_sample_optical_depth(aux_tex: texture_2d<f32>, bsm_meta: vec4<f32>, world: vec3<f32>,
    radial_alt: f32, light: vec3<f32>) -> f32 {
    if bsm_meta.w <= 0.5 || light.y <= 0.04 {
        return -1.0;
    }
    let inv_ly = 1.0 / max(light.y, 0.09);
    let s = max(NVDF_TOP_Y - radial_alt, 0.0) * inv_ly;
    let top_xz = world.xz + light.xz * s;
    let bsm = bsm_sample_raw(aux_tex, bsm_meta, top_xz);
    if bsm.a < 0.0 {
        return -1.0;
    }
    let linear_tau = clamp((s - bsm.r) * bsm.g, 0.0, bsm.b);
    let u = clamp((s - bsm.r) / max(bsm.a - bsm.r, 12.0), 0.0, 1.0);
    let smooth_tau = bsm.b * (u * u * (3.0 - 2.0 * u));
    return mix(linear_tau, smooth_tau, 0.35);
}

// Exact inverse of the 4x4 Bayer index used in cloud_screen_compute.wgsl:
// maps phase in 0..15 to the unique (x, y) offset inside each 4x4 pixel tile.
fn cloud_bayer4_offset(phase: u32) -> vec2<i32> {
    let b0 = (phase >> 2u) & 3u;
    let b1 = phase & 3u;
    let y0 = (b0 >> 1u) & 1u;
    let x0 = (b0 & 1u) ^ y0;
    let y1 = (b1 >> 1u) & 1u;
    let x1 = (b1 & 1u) ^ y1;
    return vec2<i32>(i32(x0 | (x1 << 1u)), i32(y0 | (y1 << 1u)));
}

// Optimal 2x2 Bayer checkerboard bijection (used for 4-frame full-screen convergence).
fn cloud_bayer2_index(p: vec2<u32>) -> u32 {
    let x = p.x & 1u;
    let y = p.y & 1u;
    return (x ^ y) | (y << 1u);
}

fn cloud_bayer2_offset(phase: u32) -> vec2<i32> {
    let p = phase & 3u;
    let y = (p >> 1u) & 1u;
    let x = (p & 1u) ^ y;
    return vec2<i32>(i32(x), i32(y));
}

// Use 2x2 dense trace (4-frame full convergence, 480x270 at 1080p half-res) whenever
// the tile grid fits inside cloud_aux's 512x320 trace band; otherwise fall back to 4x4.
fn cloud_trace_stride(size: vec2<i32>) -> i32 {
    return select(4, 2, size.x <= CLOUD_TRACE_MAX_W * 2 && size.y <= CLOUD_TRACE_MAX_H * 2);
}

fn weather_map_anchor_cell(cam_xz: vec2<f32>) -> vec2<f32> {
    return floor(cam_xz * (1.0 / WEATHER_MAP_CELL));
}

fn weather_map_snap_anchor(cam_xz: vec2<f32>) -> vec2<f32> {
    return weather_map_anchor_cell(cam_xz) * WEATHER_MAP_CELL;
}

fn weather_map_pixel_world_xz(local_px: vec2<i32>, anchor: vec2<f32>) -> vec2<f32> {
    return anchor + (vec2<f32>(local_px) - vec2(WEATHER_MAP_RES * 0.5 - 0.5)) * WEATHER_MAP_CELL;
}

// Reconstructs world-meter anchor from fp16-safe integer cell index stored in .xy.
fn weather_map_read_meta(aux_tex: texture_2d<f32>) -> vec4<f32> {
    let raw = textureLoad(aux_tex, WEATHER_META_PIXEL, 0);
    return vec4(raw.xy * WEATHER_MAP_CELL, raw.z, raw.w);
}

// Hardware-bilinear lookup into the 16 km 2D world-space RGBA Weather Map packed in cloud_aux.
// Returns .x < 0.0 sentinel if uninitialized (frame 0) or outside the +/-8 km tile.
fn weather_map_sample_raw(aux_tex: texture_2d<f32>, wm_meta: vec4<f32>, world_xz: vec2<f32>) -> vec4<f32> {
    if wm_meta.w <= 0.5 {
        return vec4(-1.0, 0.0, 0.0, 0.0);
    }
    let local_px = (world_xz - wm_meta.xy) * (1.0 / WEATHER_MAP_CELL) + vec2(WEATHER_MAP_RES * 0.5);
    if any(local_px < vec2(0.5)) || any(local_px > vec2(WEATHER_MAP_RES - 0.5)) {
        return vec4(-1.0, 0.0, 0.0, 0.0);
    }
    let clamped = clamp(local_px, vec2(0.5), vec2(WEATHER_MAP_RES - 0.5));
    let uv = (vec2<f32>(WEATHER_MAP_ORIGIN) + clamped) / vec2<f32>(textureDimensions(aux_tex));
    return textureSampleLevel(aux_tex, cloud_noise_atlas_sampler, uv, 0.0);
}

fn nvdf_anchor_cell(cam_xz: vec2<f32>) -> vec2<f32> {
    return floor(cam_xz * (1.0 / NVDF_CELL_XZ));
}

fn nvdf_snap_anchor(cam_xz: vec2<f32>) -> vec2<f32> {
    return nvdf_anchor_cell(cam_xz) * NVDF_CELL_XZ;
}

fn nvdf_voxel_to_pixel(v: vec3<i32>) -> vec2<i32> {
    return NVDF_ORIGIN + vec2<i32>(v.y * 64 + v.x, v.z);
}

fn nvdf_pixel_to_voxel(pixel: vec2<i32>) -> vec3<i32> {
    let rel = pixel - NVDF_ORIGIN;
    return vec3<i32>(rel.x & 63, rel.x >> 6, rel.y);
}

fn nvdf_voxel_world_pos(v: vec3<i32>, anchor: vec2<f32>) -> vec3<f32> {
    return vec3(
        anchor.x + (f32(v.x) - 31.5) * NVDF_CELL_XZ,
        NVDF_BASE_Y + (f32(v.y) + 0.5) * NVDF_CELL_Y,
        anchor.y + (f32(v.z) - 31.5) * NVDF_CELL_XZ,
    );
}

fn nvdf_read_meta(aux_tex: texture_2d<f32>) -> vec4<f32> {
    let raw = textureLoad(aux_tex, NVDF_META_PIXEL, 0);
    return vec4(raw.xy * NVDF_CELL_XZ, raw.z, raw.w);
}

fn nvdf_in_bounds(world_pos: vec3<f32>, anchor: vec2<f32>) -> bool {
    return abs(world_pos.x - anchor.x) < 1984.0
        && abs(world_pos.z - anchor.y) < 1984.0
        && world_pos.y >= NVDF_BASE_Y
        && world_pos.y <= NVDF_TOP_Y;
}

fn nvdf_sample_slice(aux_tex: texture_2d<f32>, local_xz: vec2<f32>, slice_y: i32) -> vec4<f32> {
    let sy = clamp(slice_y, 0, 15);
    let clamped_xz = clamp(local_xz, vec2(0.5), vec2(NVDF_RES_XZ - 0.5));
    let origin = vec2<f32>(f32(NVDF_ORIGIN.x + sy * 64), f32(NVDF_ORIGIN.y));
    let uv = (origin + clamped_xz) / vec2<f32>(textureDimensions(aux_tex));
    return textureSampleLevel(aux_tex, cloud_noise_atlas_sampler, uv, 0.0);
}

fn nvdf_sample_trilinear(aux_tex: texture_2d<f32>, world_pos: vec3<f32>, anchor: vec2<f32>) -> vec4<f32> {
    let local_xz = (world_pos.xz - anchor) * (1.0 / NVDF_CELL_XZ) + vec2(32.0);
    let local_y = clamp((world_pos.y - NVDF_BASE_Y) * (1.0 / NVDF_CELL_Y), 0.5, NVDF_RES_Y - 0.5);
    let y0 = i32(floor(local_y - 0.5));
    let fy = clamp(local_y - 0.5 - f32(y0), 0.0, 1.0);
    let s0 = nvdf_sample_slice(aux_tex, local_xz, y0);
    let s1 = nvdf_sample_slice(aux_tex, local_xz, y0 + 1);
    return mix(s0, s1, fy);
}

fn cloud_shadow_from_aux(aux_tex: texture_2d<f32>, position: vec3<f32>) -> f32 {
    if frame.light_direction.y <= 0.05 {
        return 1.0;
    }
    if frame.camera_position.y + position.y > NVDF_BASE_Y - 8.0 {
        return -1.0;
    }
    let projected = position.xz - frame.light_direction.xz * (position.y / frame.light_direction.y);
    let uv = cloud_shadow_map_uv(projected);
    let cell = vec2(0.5) + uv * vec2(CLOUD_MAP_WIDTH - 1.0, CLOUD_MAP_HEIGHT - 1.0)
        + CLOUD_MAP_ORIGIN;
    return textureSampleLevel(aux_tex, cloud_noise_atlas_sampler,
        cell / vec2<f32>(textureDimensions(aux_tex)), 0.0).r;
}

// Pole-free, crease-free Lambert Azimuthal Equal-Area Disk hemisphere map (768x768):
// covers direction.y in [-0.08, +1.0] with zenith (0, 1, 0) at (0.5, 0.5).
// 100% rotationally isotropic in azimuth — zero zenith pole spokes AND zero 45-degree
// octahedral cardinal-direction V-chevron creases at N/S/E/W.
const CLOUD_DISK_RADIUS: f32 = 0.495;

fn cloud_map_texel(direction: vec3<f32>) -> vec2<f32> {
    let y_remapped = clamp((direction.y - CLOUD_MIN_Y) / (1.0 - CLOUD_MIN_Y), 0.0, 1.0);
    let rho = sqrt(max(1.0 - y_remapped, 0.0));
    let xz_len = length(direction.xz);
    let dir_xz = select(vec2(0.0, 0.0), direction.xz / xz_len, xz_len > 1e-6);
    let uv = clamp(vec2(0.5) + dir_xz * (rho * CLOUD_DISK_RADIUS), vec2(0.0), vec2(1.0));
    return vec2(0.5) + uv * vec2(ENV_WIDTH - 1.0, ENV_HEIGHT - 1.0);
}

fn cloud_map_direction(texel: vec2<f32>) -> vec3<f32> {
    let uv = clamp((texel - vec2(0.5)) / vec2(ENV_WIDTH - 1.0, ENV_HEIGHT - 1.0), vec2(0.0), vec2(1.0));
    let d = (uv - vec2(0.5)) * (1.0 / CLOUD_DISK_RADIUS);
    let r2 = dot(d, d);
    let y_remapped = clamp(1.0 - r2, 0.0, 1.0);
    let dy = clamp(y_remapped * (1.0 - CLOUD_MIN_Y) + CLOUD_MIN_Y, -1.0, 1.0);
    let d_len = length(d);
    let horiz = sqrt(max(1.0 - dy * dy, 0.0));
    let xz = select(vec2(0.0, 0.0), d * (horiz / d_len), d_len > 1e-6);
    return vec3(xz.x, dy, xz.y);
}
