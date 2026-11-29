override shadows: bool = true;
override classic_shadow_map: bool = true;

// Unified multi-scale shadow cascade distances (single source of truth shared across
// material.wgsl, world_lighting.wgsl, contact_ao.wgsl, and heightfield_compute.wgsl):
//   Tier 0 (0..22m):     Bend Studio near contact shadows
//   Tier 1 (0..112m):    2048x2048 native 3D shadow map (+65% texel density, -40% shadow frustum)
//   Tier 2/3 (74..512m): Linear-Z Hi-Z SSRT + Decima scrolled world-space heightfield cache
const SHADOW_MAP_DIST: f32 = 112.0;
const SHADOW_MAP_DIST_SQ: f32 = 12544.0;
const SHADOW_FADE_START: f32 = 88.0;
const SHADOW_FADE_END: f32 = 108.0;
const SHADOW_FADE_START_SQ: f32 = SHADOW_FADE_START * SHADOW_FADE_START;
const SHADOW_FADE_END_SQ: f32 = SHADOW_FADE_END * SHADOW_FADE_END;
const SHADOW_ASSIST_START: f32 = 74.0;

fn pack_shadow_active() -> bool {
    return shadows && frame.has_shadow != 0u;
}

fn pack_shadow_edge_fade(position: vec3<f32>, projected: vec3<f32>) -> f32 {
    // Reuse already-projected shadow UV + squared distance (eliminates a redundant
    // mat4*vec4 multiply, division, and sqrt() on every shadowed terrain pixel).
    let edge_xy = abs(projected.xy * 2.0 - vec2(1.0));
    let clip_fade = smoothstep(0.84, 0.99, max(edge_xy.x, edge_xy.y));
    let radial_fade = smoothstep(SHADOW_FADE_START_SQ, SHADOW_FADE_END_SQ, dot(position, position));
    return max(clip_fade, radial_fade);
}

fn pack_shadow_texel() -> f32 {
    return frame.shadow_center_texel;
}

fn pack_shadow_depth_per_block() -> f32 {
    let projection = frame.shadow_view_proj;
    return length(vec3(projection[0].z, projection[1].z, projection[2].z));
}
