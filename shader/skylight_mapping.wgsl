override directional_skylight: bool = true;

// Packed into the unused strip of cloud_aux (cols 384..415, rows 128..159),
// freeing a full persistent [[resource]] slot with zero VRAM overhead.
const SKYLIGHT_ATLAS_OFFSET: vec2<f32> = vec2(384.0, 128.0);
const SKYLIGHT_ATLAS_SIZE: f32 = 32.0;
// 6-face Valve Ambient Cube (+X, -X, +Y, -Y, +Z, -Z) packed into 6 consecutive texels
// (48 bytes = 1 single L1 cache line) immediately adjacent to the octahedral atlas.
const SKYLIGHT_CUBE_ORIGIN: vec2<i32> = vec2<i32>(416, 128);

fn ambient_cube_axis(face: u32) -> vec3<f32> {
    switch face {
        case 0u: { return vec3( 1.0,  0.0,  0.0); }
        case 1u: { return vec3(-1.0,  0.0,  0.0); }
        case 2u: { return vec3( 0.0,  1.0,  0.0); }
        case 3u: { return vec3( 0.0, -1.0,  0.0); }
        case 4u: { return vec3( 0.0,  0.0,  1.0); }
        default: { return vec3( 0.0,  0.0, -1.0); }
    }
}

fn octahedral_fold(plane: vec2<f32>) -> vec2<f32> {
    let signs = select(vec2(-1.0), vec2(1.0), plane >= vec2(0.0));
    return (1.0 - abs(plane.yx)) * signs;
}

fn skylight_atlas_uv(oct_uv: vec2<f32>, aux_size: vec2<f32>) -> vec2<f32> {
    let cell = SKYLIGHT_ATLAS_OFFSET + vec2(0.5) + oct_uv * (SKYLIGHT_ATLAS_SIZE - 1.0);
    return cell / aux_size;
}
