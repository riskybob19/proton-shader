override wet_surfaces: bool = true;

struct WetSurface {
    darkening: f32,
    film: f32,
    normal: vec3<f32>,
}

fn wet_ripple_height(uv: vec2<f32>) -> f32 {
    let t = 0.10 * frame.time;
    let a = textureSampleLevel(surface_noise, surface_noise_sampler, uv + vec2(0.6, 0.8) * t, 0.0).g;
    let b = textureSampleLevel(surface_noise, surface_noise_sampler, uv + vec2(-0.385, -0.923) * t, 0.0).g;
    return 0.5 * (a + b);
}

// Procedural dual-harmonic concentric raindrop splash rings on puddles (primary impact
// wave + trailing capillary ripple, varied phase/speed per cell).
fn rain_splash_slope(world_xz: vec2<f32>, scale: f32, speed: f32, seed: vec2<f32>) -> vec2<f32> {
    let scaled = world_xz * scale + seed;
    let cell = floor(scaled);
    let local = fract(scaled) - 0.5;
    let h1 = fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453);
    let h2 = fract(sin(dot(cell, vec2(269.5, 183.3))) * 43758.5453);
    let phase = fract(frame.time * speed + h1 * 1.37);
    let center = (vec2(h1, h2) - 0.5) * 0.46;
    let delta = local - center;
    let dist = length(delta);
    let radius = phase * 0.47;
    let dr1 = (dist - radius) * 26.0;
    let dr2 = (dist - radius * 0.72) * 34.0;
    let om_phase = 1.0 - phase;
    let fade = om_phase * om_phase * smoothstep(0.0, 0.08, phase);
    let primary = sin((dist - radius) * 40.0) * exp(-dr1 * dr1);
    let capillary = 0.45 * sin((dist - radius * 0.72) * 62.0) * exp(-dr2 * dr2);
    return delta / max(dist, 0.02) * ((primary + capillary) * fade * 0.19);
}

fn apply_wet_surface(input: MaterialInput, normal: vec3<f32>, porosity: f32) -> WetSurface {
    if !wet_surfaces {
        return WetSurface(1.0, 0.0, normal);
    }

    let world = input.position + frame.camera_position;
    var darkening = 1.0;
    var film = 0.0;
    var wet_normal = normal;

    let smooth_wet = rain_wet();
    if smooth_wet <= 0.001 || frame.temperature < 0.15
        || frame.downfall <= 0.0 || input.normal.y < 0.95 || input.light.y < 0.72 {
        return WetSurface(darkening, film, wet_normal);
    }

    // Two-octave puddle field at natural Minecraft block scale (~6-10m puddle clusters with ~2-3m
    // organic lobes) using .a (ch1 med 0.533) + rotated .r (ch0 med 0.427) of LA surface_noise.
    // Standing liquid puddles retain mirror smoothness for crisp Terrain SSR & distinct wet/dry rims.
    let broad = textureSampleLevel(surface_noise, surface_noise_sampler, world.xz * 0.062, 0.0).a;
    let rot_xz = vec2(world.x * 0.80 - world.z * 0.60, world.x * 0.60 + world.z * 0.80);
    let detail = textureSampleLevel(surface_noise, surface_noise_sampler, rot_xz * 0.185 + vec2(0.37, 0.61), 0.0).r;
    let puddle_field = 0.70 * broad + 0.30 * detail;

    let exposure = smoothstep(0.72, 0.96, input.light.y);
    let wet = smooth_wet * exposure;
    let pool_lo = mix(0.45, 0.51, porosity);
    let pool_hi = pool_lo + 0.055;
    let wet_rim = smoothstep(pool_lo - 0.12, pool_lo + 0.01, puddle_field) * wet;
    let meniscus = smoothstep(pool_lo - 0.05, pool_lo + 0.005, puddle_field)
        * (1.0 - smoothstep(pool_lo + 0.015, pool_hi + 0.025, puddle_field)) * wet;
    let pool = smoothstep(pool_lo, pool_hi, puddle_field) * wet;
    let damp_sheen = wet_rim * (0.36 * (1.0 - 0.40 * porosity));
    let rain_film = max(pool * mix(0.98, 0.90, porosity), damp_sheen);
    film = max(film, rain_film);
    // Capillary puddle-rim darkening mimics water wicked into porous stone/dirt at puddle edges.
    darkening *= 1.0 - wet * (0.07 + 0.14 * porosity) - wet_rim * (0.14 + 0.24 * porosity) - meniscus * 0.14 * porosity;

    wet_normal = normalize(mix(normal, input.normal, rain_film));
    if rain_film > 0.05 && frame.rain > 0.0 && dot(input.position, input.position) < 900.0 {
        let uv = world.xz * 0.30;
        let h = wet_ripple_height(uv);
        let wind_slope = vec2(wet_ripple_height(uv + vec2(0.03, 0.0)) - h,
            wet_ripple_height(uv + vec2(0.0, 0.03)) - h);
        let splash = rain_splash_slope(world.xz, 1.35, 1.30, vec2(0.0, 0.0))
            + rain_splash_slope(world.xz, 1.85, 1.62, vec2(17.3, 9.1))
            + rain_splash_slope(world.xz, 2.35, 1.12, vec2(-11.4, 23.7)) * 0.65;
        let ripple = normalize(vec3(wind_slope.x + splash.x, 1.0, wind_slope.y + splash.y));
        wet_normal = normalize(mix(wet_normal, ripple, 0.46 * rain_film * frame.rain));
    }
    return WetSurface(darkening, film, wet_normal);
}
