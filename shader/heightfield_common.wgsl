override cached_distant_shadows: bool = true;

// Decima-inspired scrolled world-space terrain heightfield cache:
// 512x512 rgba16float @ 2m/texel = 1024x1024m (+/-512m around snapped camera anchor).
// Channels: .r = cached world Y, .g = confidence (0..1), .b = source (1=shadow, 0.5=depth), .a = age.
const HF_SIZE: f32 = 512.0;
const WORLD_VOL_HEIGHT: f32 = 768.0;
const HF_CELL_SIZE: f32 = 2.0;
const HF_EXTENT: f32 = 1024.0;

fn hf_anchor(camera_xz: vec2<f32>) -> vec2<f32> {
    return floor(camera_xz * (1.0 / HF_CELL_SIZE));
}

fn hf_world_to_uv(world_xz: vec2<f32>, anchor: vec2<f32>) -> vec2<f32> {
    let cell = world_xz * (1.0 / HF_CELL_SIZE) - anchor + 0.5 * HF_SIZE;
    return cell * (1.0 / HF_SIZE);
}

// Exact ray-sphere exit distance along `light` from camera-relative `position` out of a sphere
// of `radius` around the camera (e.g. 88m, overlapping the 88..108m shadow-map fade zone).
// Returns `min_start` when `position` is already outside the sphere.
fn hf_shadow_map_exit(position: vec3<f32>, light: vec3<f32>, radius: f32, min_start: f32) -> f32 {
    let c = dot(position, position) - radius * radius;
    if c >= 0.0 {
        return min_start;
    }
    let b = dot(position, light);
    let disc = max(b * b - c, 0.0);
    return max(-b + sqrt(disc), min_start);
}

// Unified Decima world-space terrain heightfield shadow march (returns 0..1 occlusion):
// marches `steps` quadratically-spaced probes along `frame.light_direction` starting at `d_start`
// across the 1024x1024m (+/-512m) scrolled heightfield cache. Active down to light.y > 0.0005 so
// sunrise/sunset light never leaks through mountains behind the 112m shadow map.
fn hf_trace_occlusion(hf_tex: texture_2d<f32>, hf_samp: sampler, anchor: vec2<f32>,
    world_origin: vec3<f32>, d_start: f32, max_march: f32, steps: u32,
    jitter: f32, base_bias: f32, penumbra_pad: f32) -> f32 {
    let light = frame.light_direction;
    if !cached_distant_shadows || frame.dimension != 0 || light.y <= 0.0005 || world_origin.y >= 320.0 {
        return 0.0;
    }
    let max_span = min(max_march, max(55.0, (320.0 - world_origin.y) / max(light.y, 0.035)));
    if max_span <= 4.0 {
        return 0.0;
    }
    let inv_steps = 1.0 / f32(steps);
    let y_scale = HF_SIZE / WORLD_VOL_HEIGHT;
    var blocked = 0.0;
    for (var i = 0u; i < steps; i += 1u) {
        let t = (f32(i) + 0.20 + 0.80 * jitter) * inv_steps;
        let d = d_start + max_span * (0.24 * t + 0.76 * t * t);
        let sample_w = world_origin + light * d;
        let uv = hf_world_to_uv(sample_w.xz, anchor);
        if any(uv <= vec2(0.01)) || any(uv >= vec2(0.99)) {
            break;
        }
        let hf = textureSampleLevel(hf_tex, hf_samp, vec2(uv.x, uv.y * y_scale), 0.0);
        if hf.g > 0.30 {
            let bias = base_bias + 0.0045 * d;
            let excess = hf.r - sample_w.y;
            if excess > bias {
                let penumbra = smoothstep(bias, bias + penumbra_pad + 0.007 * d, excess);
                let conf = smoothstep(0.30, 0.65, hf.g);
                blocked = max(blocked, penumbra * conf);
                if blocked >= 0.98 {
                    break;
                }
            }
        }
    }
    return smoothstep(0.0, 0.65, blocked);
}
