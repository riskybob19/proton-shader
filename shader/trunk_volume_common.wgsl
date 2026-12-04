override trunk_leaf_density: f32 = 1.0;

// Scrolled 128x32x128 3D world-space trunk-proximity volume packed in world_volumes
// rows y = 512..767 (512x256 rgba16float = 8 tiles of 128x128 x 4 stacked Y slices).
// Voxel resolution = 1.0 block: +/-64 blocks horizontally (4 chunks), -10..+21 blocks vertically
// around snapped integer camera (biased upward for tall tree canopies).
// Stored values: 1.0 = confirmed log block; 0.71..0.91 = occluded upward trunk-spine continuation;
// 0.0..0.70 = smooth 3D Euclidean radial proximity falloff.
const TRUNK_VOL_XZ: i32 = 128;
const TRUNK_VOL_HALF_XZ: i32 = 64;
const TRUNK_VOL_Y: i32 = 32;
const TRUNK_VOL_Y_MIN: i32 = -10;
const TRUNK_VOL_Y_OFF: i32 = 512;

fn trunk_vol_anchor(cam_pos: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(cam_pos));
}

fn trunk_vol_load_tile(tex: texture_2d<f32>, vx: i32, tile_y: i32, vz: i32) -> vec4<f32> {
    if vx < 0 || vx >= TRUNK_VOL_XZ || vz < 0 || vz >= TRUNK_VOL_XZ || tile_y < 0 || tile_y >= 8 {
        return vec4(0.0);
    }
    let ty_u = u32(tile_y);
    let tx = i32(ty_u & 3u) * TRUNK_VOL_XZ + vx;
    let ty = TRUNK_VOL_Y_OFF + i32(ty_u >> 2u) * TRUNK_VOL_XZ + vz;
    return textureLoad(tex, vec2<i32>(tx, ty), 0);
}

fn trunk_vol_load_voxel(tex: texture_2d<f32>, v: vec3<i32>) -> f32 {
    if v.x < 0 || v.x >= TRUNK_VOL_XZ || v.y < 0 || v.y >= TRUNK_VOL_Y || v.z < 0 || v.z >= TRUNK_VOL_XZ {
        return 0.0;
    }
    let vy_u = u32(v.y);
    let data = trunk_vol_load_tile(tex, v.x, i32(vy_u >> 2u), v.z);
    let ch = vy_u & 3u;
    if ch == 0u { return data.r; }
    if ch == 1u { return data.g; }
    if ch == 2u { return data.b; }
    return data.a;
}

// Loads 4 consecutive vertical voxels (py0..py0+3) in 1 textureLoad when 4-aligned,
// or 2 textureLoads when crossing a 4-layer tile boundary (handles arbitrary delta.y scroll).
fn trunk_vol_load_y4(tex: texture_2d<f32>, vx: i32, py0: i32, vz: i32) -> vec4<f32> {
    if vx < 0 || vx >= TRUNK_VOL_XZ || vz < 0 || vz >= TRUNK_VOL_XZ || py0 <= -4 || py0 >= TRUNK_VOL_Y {
        return vec4(0.0);
    }
    let shifted = u32(py0 + 32);
    let t0 = i32(shifted >> 2u) - 8;
    let rem = shifted & 3u;
    let d0 = trunk_vol_load_tile(tex, vx, t0, vz);
    if rem == 0u {
        return d0;
    }
    let d1 = trunk_vol_load_tile(tex, vx, t0 + 1, vz);
    if rem == 1u {
        return vec4(d0.gba, d1.r);
    }
    if rem == 2u {
        return vec4(d0.ba, d1.rg);
    }
    return vec4(d0.a, d1.rgb);
}

// Hardware-bilinear 4-slice tile fetch inside world_volumes (512x768, 8 tiles of 128x128 at y=512..767).
// Clamps strictly to [0.5, 127.5] within the tile so adjacent Y-layer tiles never bleed across seams.
fn trunk_vol_sample_tile(tex: texture_2d<f32>, tx: f32, tile_y: i32, tz: f32) -> vec4<f32> {
    let ty_u = u32(tile_y);
    let ox = f32((ty_u & 3u) * 128u);
    let oy = f32(TRUNK_VOL_Y_OFF) + f32((ty_u >> 2u) * 128u);
    let uv = vec2((ox + tx) * (1.0 / 512.0), (oy + tz) * (1.0 / 768.0));
    return textureSampleLevel(tex, cloud_noise_atlas_sampler, uv, 0.0);
}

// Hardware 4-channel trilinear sample of 3D trunk proximity in [0, 1] at world_pos:
// replaces 4-8 manual textureLoad() calls with 1 hardware bilinear fetch (75% of heights)
// or 2 fetches (25% of heights crossing a 4-slice Y boundary) — exact same trilinear output.
fn trunk_vol_sample_tex(tex: texture_2d<f32>, world_pos: vec3<f32>, anchor: vec3<i32>) -> vec2<f32> {
    let rel = world_pos - vec3<f32>(anchor);
    let max_xz = max(abs(rel.x), abs(rel.z));
    if max_xz >= 62.5 || rel.y <= -9.6 || rel.y >= 21.2 {
        return vec2(0.0, 0.0);
    }
    let xz_w = 1.0 - smoothstep(50.0, 62.5, max_xz);
    let y_lo_w = smoothstep(-9.6, -7.2, rel.y);
    let y_hi_w = 1.0 - smoothstep(18.0, 21.2, rel.y);
    let vol_w = xz_w * y_lo_w * y_hi_w;

    let tx = clamp(rel.x + f32(TRUNK_VOL_HALF_XZ), 0.5, 127.5);
    let tz = clamp(rel.z + f32(TRUNK_VOL_HALF_XZ), 0.5, 127.5);
    let fy = rel.y + (f32(-TRUNK_VOL_Y_MIN) - 0.5);
    let by = i32(floor(fy));
    let ty = fract(fy);
    if by < -1 || by >= TRUNK_VOL_Y {
        return vec2(0.0, 0.0);
    }
    if by < 0 {
        return vec2(trunk_vol_sample_tile(tex, tx, 0, tz).r * ty, vol_w);
    }
    let vy_u = u32(by);
    let t0 = i32(vy_u >> 2u);
    let ch = vy_u & 3u;
    let d0 = trunk_vol_sample_tile(tex, tx, t0, tz);
    var prox = 0.0;
    if ch == 0u {
        prox = mix(d0.r, d0.g, ty);
    } else if ch == 1u {
        prox = mix(d0.g, d0.b, ty);
    } else if ch == 2u {
        prox = mix(d0.b, d0.a, ty);
    } else if t0 + 1 < 8 {
        let d1 = trunk_vol_sample_tile(tex, tx, t0 + 1, tz);
        prox = mix(d0.a, d1.r, ty);
    } else {
        prox = d0.a * (1.0 - ty);
    }
    return vec2(prox, vol_w);
}

// Maps raw 3D trunk proximity [0..1] to continuous branch-core optical density factor.
// Calibrated for both 5x5 oak/birch and 7x7 spruce/dark-oak/jungle crowns:
//   d = 1 blk (touching trunk): prox ~ 0.60..0.70 -> core ~ 0.85..0.96 (dense woody branches)
//   d = 2 blk (mid crown):      prox ~ 0.32..0.40 -> core ~ 0.20..0.36 (smooth transition)
//   d >= 3 blk (outer tips):    prox <= 0.16 -> core = 0.0 (bright airy outer shell)
fn trunk_branch_core(trunk_prox: f32) -> f32 {
    return clamp(smoothstep(0.16, 0.72, trunk_prox) * trunk_leaf_density, 0.0, 1.5);
}

// Zero-cost distant canopy branch-core proxy (0 VRAM, 0 texture fetches, works out to 220m+):
// Combines Minecraft's 3D baked vertex AO (sharp drop where leaves touch opaque trunks/boughs)
// with 3D skylight enclosure (2-4 block inward gradient from outer crown rim to shaded core).
fn trunk_distant_branch_core(mesh_ao: f32, sky: f32, normal_y: f32) -> f32 {
    let ao_core = smoothstep(0.92, 0.44, mesh_ao);
    let sky_core = smoothstep(0.97, 0.74, sky);
    let under_w = mix(0.62, 1.0, smoothstep(0.45, -0.45, normal_y));
    let raw = (0.52 * ao_core + 0.48 * sky_core) * under_w;
    return clamp(raw * trunk_leaf_density, 0.0, 1.35);
}
