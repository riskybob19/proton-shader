override underwater_marine_snow: bool = false;
override full_res_clouds: bool = true;
override native_water_mirror: bool = false;

const MARINE_SHELL_DISTS = array<f32, 3>(3.2, 6.8, 12.5);
const MARINE_CELL_SCALES = array<f32, 3>(1.45, 1.05, 0.72);
const MARINE_SHELL_RADII = array<f32, 3>(0.055, 0.062, 0.070);

fn marine_snow_hash3(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

// Zero-VRAM 3D world-space parallax marine snow / drifting plankton illuminated
// by underwater sunlight and volumetric god-ray shafts.
fn underwater_marine_snow_glow(ray: vec3<f32>, max_dist: f32, shaft_tint: vec3<f32>) -> vec3<f32> {
    if !underwater_marine_snow || !use_underwater_fog() || max_dist < 0.8 {
        return vec3(0.0);
    }
    let access = smoothstep(0.02, 0.85, frame.eye_light_smooth.y);
    let sun_lit = direct_atmosphere_light() * (cloud_shadow(vec3(0.0)) * access);
    let amb_lit = sky_ambient_irradiance() * (0.28 * access)
        + vec3(0.14, 0.22, 0.26) * (frame.eye_light_smooth.x * frame.eye_light_smooth.x);
    let base_illum = sun_lit * 0.55 + amb_lit + shaft_tint * 1.35;
    if dot(base_illum, frame.luminance) < 1e-4 {
        return vec3(0.0);
    }

    // 3 concentric world-anchored parallax shells (3.2m, 6.8m, 12.5m)
    var accum = 0.0;
    for (var s = 0u; s < 3u; s += 1u) {
        let d = MARINE_SHELL_DISTS[s];
        if d >= max_dist - 0.25 {
            continue;
        }
        let drift = vec3(
            0.14 * sin(frame.time * 0.28 + f32(s) * 2.1),
            -0.065 * frame.time + 0.08 * cos(frame.time * 0.22 + f32(s)),
            0.14 * cos(frame.time * 0.24 + f32(s) * 1.7),
        );
        let world_p = frame.camera_position + ray * d + drift;
        let scaled = world_p * MARINE_CELL_SCALES[s];
        let cell = floor(scaled);
        let local = fract(scaled);
        let rnd = marine_snow_hash3(cell + vec3(f32(s) * 19.7));
        // Keep density tasteful (~38% of cells populated) so water feels alive, not noisy.
        if rnd.z > 0.38 {
            continue;
        }
        let center = 0.18 + 0.64 * rnd;
        let wobble = 0.06 * vec3(
            sin(frame.time * (0.8 + rnd.x) + rnd.y * TAU),
            cos(frame.time * (0.7 + rnd.y) + rnd.z * TAU),
            sin(frame.time * (0.9 + rnd.z) + rnd.x * TAU),
        );
        let dist_to_speck = length(local - (center + wobble));
        let speck = 1.0 - smoothstep(MARINE_SHELL_RADII[s] * 0.35, MARINE_SHELL_RADII[s], dist_to_speck);
        let depth_fade = exp(-0.095 * d) * smoothstep(d + 0.15, d + 1.2, max_dist);
        let twinkle = 0.55 + 0.45 * sin(frame.time * (1.8 + 2.0 * rnd.x) + rnd.y * TAU);
        accum += speck * depth_fade * twinkle * (0.55 + 0.45 * (1.0 - f32(s) * 0.25));
    }
    return base_illum * (accum * 0.26 * vec3(0.76, 0.96, 1.0));
}

fn decode_screen_cloud_rgb(enc: vec3<f32>) -> vec3<f32> {
    let e2 = clamp(enc * enc, vec3(0.0), vec3(0.994));
    return (1.5 * e2) / max(vec3(1.0) - e2, vec3(0.006));
}

fn load_screen_cloud(px: vec2<i32>) -> vec4<f32> {
    return unpack4x8unorm(textureLoad(cloud_screen_history, px, 0).x);
}

// Screen-space cloud resolve over r32uint: direct 1:1 native pixel load when full_res_clouds
// is enabled, or sharp 12-tap clamped cross Catmull-Rom from the top-left 0.5x quadrant
// (automatically falling back to valid-masked 2x2 bilinear on terrain/foliage silhouettes).
fn sample_screen_cloud_bilateral(uv: vec2<f32>) -> vec4<f32> {
    let tex_size = vec2<i32>(textureDimensions(cloud_screen_history));
    if use_full_res_clouds(full_res_clouds, tex_size) {
        let px = clamp(vec2<i32>(uv * vec2<f32>(tex_size)), vec2(0), tex_size - 1);
        let raw = load_screen_cloud(px);
        if raw.a < 0.01 {
            return vec4(0.0, 0.0, 0.0, -1.0);
        }
        return vec4(decode_screen_cloud_rgb(raw.rgb), clamp((raw.a - 0.02) * (1.0 / 0.98), 0.0, 1.0));
    }

    let sc_size = max(tex_size / 2, vec2(1));
    let max_px = sc_size - 1;
    let pos = uv * vec2<f32>(sc_size) - 0.5;
    let base = vec2<i32>(floor(pos));
    let f = clamp(fract(pos), vec2(0.0), vec2(1.0));
    let r00 = load_screen_cloud(clamp(base, vec2(0), max_px));
    let r10 = load_screen_cloud(clamp(base + vec2(1, 0), vec2(0), max_px));
    let r01 = load_screen_cloud(clamp(base + vec2(0, 1), vec2(0), max_px));
    let r11 = load_screen_cloud(clamp(base + vec2(1, 1), vec2(0), max_px));

    if min(min(r00.a, r10.a), min(r01.a, r11.a)) >= 0.01 {
        let min_c = min(min(r00, r10), min(r01, r11));
        let max_c = max(max(r00, r10), max(r01, r11));
        // Clear-sky & uniform-interior fast path: skips all 8 outer Catmull-Rom loads + cubic math.
        if (max_c.a - min_c.a) < 1e-4 && all((max_c.rgb - min_c.rgb) < vec3(1e-4)) {
            return vec4(decode_screen_cloud_rgb(r00.rgb), clamp((r00.a - 0.02) * (1.0 / 0.98), 0.0, 1.0));
        }
        let t0 = load_screen_cloud(clamp(base + vec2(0, -1), vec2(0), max_px));
        let t1 = load_screen_cloud(clamp(base + vec2(1, -1), vec2(0), max_px));
        let b0 = load_screen_cloud(clamp(base + vec2(0, 2), vec2(0), max_px));
        let b1 = load_screen_cloud(clamp(base + vec2(1, 2), vec2(0), max_px));
        let l0 = load_screen_cloud(clamp(base + vec2(-1, 0), vec2(0), max_px));
        let l1 = load_screen_cloud(clamp(base + vec2(-1, 1), vec2(0), max_px));
        let r0 = load_screen_cloud(clamp(base + vec2(2, 0), vec2(0), max_px));
        let r1 = load_screen_cloud(clamp(base + vec2(2, 1), vec2(0), max_px));
        if min(min(min(t0.a, t1.a), min(b0.a, b1.a)), min(min(l0.a, l1.a), min(r0.a, r1.a))) >= 0.01 {
            let f2 = f * f;
            let f3 = f2 * f;
            let w0 = f2 - 0.5 * (f3 + f);
            let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
            let w3 = 0.5 * (f3 - f2);
            let w2 = 1.0 - w0 - w1 - w3;
            let w12 = w1 + w2;
            let sum = (t0 * w1.x + t1 * w2.x) * w0.y
                + (l0 * w0.x + r00 * w1.x + r10 * w2.x + r0 * w3.x) * w1.y
                + (l1 * w0.x + r01 * w1.x + r11 * w2.x + r1 * w3.x) * w2.y
                + (b0 * w1.x + b1 * w2.x) * w3.y;
            let norm = w12.x + w12.y - w12.x * w12.y;
            let cr = clamp(max(sum / max(norm, 1e-5), vec4(0.0)), min_c, max_c);
            return vec4(decode_screen_cloud_rgb(cr.rgb), clamp((cr.a - 0.02) * (1.0 / 0.98), 0.0, 1.0));
        }
        let bi = mix(mix(r00, r10, f.x), mix(r01, r11, f.x), f.y);
        return vec4(decode_screen_cloud_rgb(bi.rgb), clamp((bi.a - 0.02) * (1.0 / 0.98), 0.0, 1.0));
    }

    // Silhouette fallback: valid-masked 2x2 bilinear ignoring terrain sentinels (a < 0.01).
    let w00 = select(0.0, (1.0 - f.x) * (1.0 - f.y), r00.a >= 0.01);
    let w10 = select(0.0, f.x * (1.0 - f.y), r10.a >= 0.01);
    let w01 = select(0.0, (1.0 - f.x) * f.y, r01.a >= 0.01);
    let w11 = select(0.0, f.x * f.y, r11.a >= 0.01);
    let w_sum = w00 + w10 + w01 + w11;
    if w_sum <= 1e-4 {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    let raw = (r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11) / w_sum;
    return vec4(decode_screen_cloud_rgb(raw.rgb), clamp((raw.a - 0.02) * (1.0 / 0.98), 0.0, 1.0));
}

fn post(input: PostInput) -> vec4<f32> {
    // Compute screen-space depth gradient in uniform control flow to guard the
    // hardware bilinear fog fast-path against silhouette depth cancellation.
    let depth_grad = abs(dpdx(input.depth)) + abs(dpdy(input.depth));
    // Horizon draws the End backdrop separately from its ordinary sky stage (dimension 1 = End).
    // Use translation-free infinity unprojection so view-bobbing eye translation never shifts the sky.
    if frame.dimension == 1 && input.depth <= 0.0 {
        let direction = horizon_view_direction(input.uv);
        return vec4(end_sky(direction, input.color.rgb), 1.0);
    }
    let sky = input.depth <= 0.0;
    var base_input = input.color;
    // Composite half-res screen-space clouds (cloud_screen_history) via valid-masked bilinear
    // upsampling onto Overworld open-sky pixels (razor-sharp 1080p terrain/foliage silhouettes),
    // preserving rain/snow/particles blended over sky.wgsl.
    if sky && frame.dimension == 0 && frame.eye_in < 2u && volumetric_clouds && cloud_cover > 0.0 {
        let ray = horizon_view_direction(input.uv);
        let above_clouds = frame.camera_position.y >= CLOUD_BASE - 8.0;
        var sc = sample_screen_cloud_bilateral(input.uv);
        let has_clouds = sc.a >= 0.0 && (above_clouds || ray.y >= -0.075);
        if !has_clouds {
            sc = vec4(0.0, 0.0, 0.0, 1.0);
        }
        // Shade BOTH open sky AND unloaded below-horizon void (ray.y < 0) with full atmospheric
        // haze over a virtual Y=63 fog-filled horizon plane — eliminating the sharp dark band
        // between the render-distance chunk border and the horizon!
        if has_clouds || ray.y < -0.04 {
            let atmo_sample = atmosphere_sample(ray);
            let base_atmo = atmo_sample.rgb;
            var aurora = vec3(0.0);
            if sc.a > 0.001 && ray.y > 0.015 {
                let a_px = floor(input.uv * vec2<f32>(frame.resolution));
                let a_ign = fract(52.9829189 * fract(dot(a_px, vec2(0.06711056, 0.00583715))));
                let a_jitter = fract(a_ign + f32(frame.frame_index & 63u) * 0.61803399);
                aurora = aurora_volume_jittered(ray, a_jitter);
            }
            let atmo_all = base_atmo + aurora;
            var celestial = vec3(0.0);
            if sc.a > 0.001 && ray.y > -0.05 {
                celestial = sky_celestial_atmo(ray, atmo_sample);
            }
            var sky_rainbow = vec3(0.0);
            let map_max = vec2<i32>(i32(ENV_WIDTH) - 1, i32(ENV_HEIGHT) - 1);
            if rainbows && max(rain_wet(), rain_fog()) > 0.001 && ray.y >= -0.072 {
                let cell = clamp(vec2<i32>(cloud_map_texel(ray)), vec2(0), map_max);
                let cloud_distance = textureLoad(cloud_aux, cell, 0).r;
                let visible_distance = mix(cloud_distance, 2600.0, smoothstep(0.90, 1.0, sc.a));
                sky_rainbow = rainbow_color(ray, visible_distance);
            }
            let bg_sky = atmo_all + celestial;
            var native_sky = bg_sky * sc.a + sc.rgb + sky_rainbow;

            let sky_access = air_fog_sky_access();
            // At/above cloud altitude, ground-level horizon air fog sits physically BEHIND
            // foreground clouds (never painting a horizon stripe through opaque clouds).
            let cloud_above_fog = smoothstep(CLOUD_BASE - 36.0, CLOUD_BASE - 8.0, frame.camera_position.y);
            var haze = AirFog(vec3(0.0), vec3(1.0));
            if fog_strength > 0.0 && sky_access > 0.0 {
                haze = raymarch_air_fog(ray, air_fog_sky_distance(ray), 0.5, sky_access, true);
                let bg_hazed = bg_sky * haze.transmittance + haze.scattering;
                let cloud_front = bg_hazed * sc.a + sc.rgb + sky_rainbow;
                let fog_front = native_sky * haze.transmittance + haze.scattering;
                native_sky = mix(fog_front, cloud_front, cloud_above_fog);
            }
            if ray.y < 0.0 {
                let cave = (1.0 - smoothstep(49.0, 63.0, frame.camera_position.y))
                    * (1.0 - smoothstep(0.03, 0.30, frame.eye_light_smooth.y));
                native_sky *= 1.0 - cave * smoothstep(0.0, -0.08, ray.y);
            }
            var final_sky = native_sky;
            // Extract rain/snow streaks blended over sky.wgsl during active precipitation.
            if frame.rain > 0.001 {
                var pano_sky: vec3<f32>;
                if !native_water_mirror {
                    // Matches sky.wgsl's fast 1-fetch path bit-for-bit.
                    pano_sky = select(base_atmo, max(sample_environment(ray).rgb, vec3(0.0)), above_clouds || ray.y >= -0.08);
                } else {
                    var pano_cloud = vec3(0.0);
                    var pano_a = 1.0;
                    var pano_extra = vec3(0.0);
                    let p_fade = select(0.0, 1.0 - smoothstep(-0.072, -0.032, ray.y), above_clouds);
                    if ray.y >= -0.05 && !(above_clouds && ray.y <= -0.072) {
                        let pano_raw = max(sample_environment(ray), vec4(0.0));
                        pano_cloud = max(pano_raw.rgb - base_atmo * pano_raw.a, vec3(0.0)) * (1.0 - p_fade);
                        pano_a = mix(pano_raw.a, 1.0, p_fade);
                        if rainbows && max(rain_wet(), rain_fog()) > 0.001 && p_fade < 0.999 {
                            let cell = clamp(vec2<i32>(cloud_map_texel(ray)), vec2(0), map_max);
                            let cloud_distance = textureLoad(cloud_aux, cell, 0).r;
                            let visible_distance = mix(cloud_distance, 2600.0, smoothstep(0.90, 1.0, pano_a));
                            pano_extra += rainbow_color(ray, visible_distance) * (1.0 - p_fade);
                        }
                    }
                    let pano_cel = select(vec3(0.0), sky_celestial_atmo(ray, atmo_sample), pano_a > 0.001 && ray.y > -0.05);
                    let pano_bg = base_atmo + pano_cel;
                    pano_sky = pano_bg * pano_a + pano_cloud + pano_extra;
                    if fog_strength > 0.0 && sky_access > 0.0 {
                        let p_bg_hazed = pano_bg * haze.transmittance + haze.scattering;
                        let p_cloud_front = p_bg_hazed * pano_a + pano_cloud + pano_extra;
                        let p_fog_front = pano_sky * haze.transmittance + haze.scattering;
                        pano_sky = mix(p_fog_front, p_cloud_front, cloud_above_fog);
                    }
                }
                let rain_delta = max(input.color.rgb - pano_sky, vec3(0.0));
                final_sky = native_sky + rain_delta;
            }
            base_input = vec4(final_sky, 1.0);
        }
    }
    if sky && !use_underwater_fog() {
        return base_input;
    }
    let world = fog_position(input.uv, input.depth);
    let ray_length = length(world);
    let guide = build_half_res_guide(input.uv, input.depth, depth_grad, ray_length);
    var terrain = base_input;
    if !sky {
        terrain = terrain_effects(input, world, ray_length, guide);
    }
    if !use_volume_composite() {
        return terrain;
    }
    let ray = world / max(ray_length, 1e-6);
    let distance = fog_distance(ray_length, input.depth);

    // Sample screen-space clouds in front of terrain when camera or actual terrain world
    // altitude reaches the cloud deck. When the camera is below the cloud deck, composite
    // clouds onto terrain BEFORE air fog (matching the open-sky fog_front path) so distant
    // LOD peaks never get raw unfogged storm clouds stamped over hundreds of meters of rain
    // fog; when flying at/above cloud altitude, blend smoothly to cloud_front after fog.
    var terrain_sc = vec4(0.0, 0.0, 0.0, -1.0);
    var terrain_cloud_above_fog = 0.0;
    if !sky && !use_underwater_fog() && frame.dimension == 0 && frame.eye_in < 2u
        && volumetric_clouds && cloud_cover > 0.0 {
        let cam_y = frame.camera_position.y;
        let terrain_y = cam_y + ray.y * distance;
        if max(cam_y, terrain_y) >= CLOUD_BASE - 1.0 {
            terrain_sc = sample_screen_cloud_bilateral(input.uv);
            if terrain_sc.a >= 0.0 {
                terrain_cloud_above_fog = smoothstep(CLOUD_BASE - 36.0, CLOUD_BASE - 8.0, cam_y);
                let clouded_terrain = terrain.rgb * terrain_sc.a + terrain_sc.rgb;
                terrain = vec4(mix(clouded_terrain, terrain.rgb, terrain_cloud_above_fog), terrain.a);
            }
        }
    }

    var rainbow = vec3(0.0);
    if !sky && frame.eye_in == 0u && distance > 250.0 {
        rainbow = rainbow_color(ray, distance);
    }

    var color = vec3(0.0);
    var scattering = vec3(0.0);
    var total = 0.0;
    var best_scattering = vec3(0.0);
    if guide.all_match {
        let fog_tap = textureSampleLevel(fog_scattering, linear_sampler, input.uv, 0.0);
        // Reject bilinear fast-path if any tap in the 2x2 footprint was a sky sentinel (a < 0)
        // so half-res sky texels can never pull terrain silhouettes toward black.
        if sky || fog_tap.a >= 0.0 {
            let bs = fog_tap.rgb;
            // On smooth foreground/midground terrain (<140m), Rayleigh chromatic dispersion is <0.5%,
            // so reuse half-res fog_scattering.a directly (eliminates 4 sky_lighting loads + 5 exp()
            // calls on ~70% of full-res pixels). Keep exact full-res RGB transmittance underwater, on
            // silhouettes (!guide.all_match), and on distant (>140m) mountains.
            var trans: vec3<f32>;
            if !sky && !use_underwater_fog() && distance < 140.0 {
                trans = vec3(clamp(fog_tap.a, 0.0, 1.0));
            } else {
                trans = fog_transmittance_at(ray, input.depth, distance);
            }
            let cloud_vis = clamp(dot(trans, vec3(0.333333)), 0.0, 1.0);
            color = terrain.rgb * trans + bs + rainbow * cloud_vis;
            best_scattering = bs;
            total = -1.0;
        }
    }
    if total == 0.0 {
        let analytic_trans = fog_transmittance_at(ray, input.depth, distance);
        var best_diff = 1e30;
        let inv_depth = 1.0 / max(input.depth, 1e-8);
        for (var tap = 0u; tap < 4u; tap += 1u) {
            let td = guide.depths[tap];
            if (td <= 0.0) == sky {
                let offset = vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
                let diff = select(abs(td - input.depth) * inv_depth, 0.0, sky);
                let axis_weight = select(1.0 - guide.frac, guide.frac, offset == vec2(1));
                let depth_weight = select(1.0 - smoothstep(0.0, 0.16, diff), 1.0, sky);
                let weight = axis_weight.x * axis_weight.y * depth_weight;
                let is_best = diff < best_diff;
                if weight <= 0.0 && !is_best {
                    continue;
                }
                let cell = clamp(guide.corner + offset, vec2(0), guide.size - 1);
                let tap_fog = textureLoad(fog_scattering, cell, 0);
                if !sky && tap_fog.a < 0.0 {
                    continue;
                }
                let volume = tap_fog.rgb;
                if is_best {
                    best_diff = diff;
                    best_scattering = volume;
                }
                if weight <= 0.0 {
                    continue;
                }
                scattering += weight * volume;
                total += weight;
            }
        }
        let cloud_vis = clamp(dot(analytic_trans, vec3(0.333333)), 0.0, 1.0);
        if total > 0.001 {
            let resolved_scatter = scattering / total;
            color = terrain.rgb * analytic_trans + resolved_scatter + rainbow * cloud_vis;
        } else if best_diff < 0.35 {
            color = terrain.rgb * analytic_trans + best_scattering + rainbow * cloud_vis;
        } else if use_underwater_fog() {
            let fog = raymarch_underwater(ray, distance, 0.5);
            color = terrain.rgb * fog.transmittance + fog.scattering;
        } else if !sky && fog_strength > 0.0 && air_fog_sky_access() > 0.0 {
            let fog = raymarch_air_fog(ray, distance, 0.5, air_fog_sky_access(), false);
            color = terrain.rgb * fog.transmittance + fog.scattering + rainbow;
        } else {
            color = terrain.rgb + rainbow;
        }
    }
    if terrain_sc.a >= 0.0 && terrain_cloud_above_fog > 0.001 {
        color = mix(color, color * terrain_sc.a + terrain_sc.rgb, terrain_cloud_above_fog);
    }
    if use_underwater_fog() {
        let shaft_hint = select(best_scattering, scattering / max(total, 1e-4), total > 0.001);
        color += underwater_marine_snow_glow(ray, distance, shaft_hint);
    } else if !sky && frame.dimension == 0 && frame.eye_in == 0u
        && frame.blindness <= 0.0 && frame.darkness <= 0.0 {
        // Smooth radial-Chebyshev render-distance horizon veil: blends unloaded chunk
        // borders seamlessly into the live atmospheric horizon while preserving tall peaks.
        let sky_access = air_fog_sky_access();
        let end = min(max(frame.fog_render.y, 16.0), max(frame.render_distance, 32.0));
        let ax = abs(world.x);
        let az = abs(world.z);
        let v_band = max(32.0, end * 0.25);
        if sky_access > 0.001 && (max(ax, az) >= end * 0.50 || -world.y >= end - v_band) {
            let r_cheb = max(ax, az);
            let r_eucl = sqrt(ax * ax + az * az);
            let r_norm = clamp(mix(r_eucl, r_cheb, 0.55) / end, 0.0, 1.0);
            let edge_band = smoothstep(0.68, 0.99, r_norm);
            let peak_keep = 1.0 - (0.72 * (1.0 - 0.65 * frame.rain)) * smoothstep(0.0, 0.22, ray.y);
            let v_fade = 1.0 - smoothstep(0.0, v_band, world.y + end);
            let border = clamp(max(edge_band * edge_band * peak_keep, v_fade), 0.0, 1.0);
            if border > 0.002 {
                let atmo_only = atmosphere(ray);
                let horizon_dir = normalize(vec3(ray.x, min(ray.y, -0.08), ray.z));
                let horizon_atmo = atmosphere(horizon_dir);
                let sun_twilight = textureLoad(sky_lighting, FOG_PARAMS_C_CELL, 0).r;
                let low_mix = smoothstep(0.16, 0.02, ray.y);
                let h_weight = clamp(max(max(sun_twilight, frame.rain), low_mix), 0.0, 1.0);
                var border_fog_color = mix(atmo_only, horizon_atmo, h_weight * h_weight);
                if fog_strength > 0.0 {
                    let sky_dist = air_fog_sky_distance(ray);
                    let rim_haze = raymarch_air_fog(ray, sky_dist, 0.5, sky_access, true);
                    border_fog_color = border_fog_color * rim_haze.transmittance + rim_haze.scattering;
                }
                let cave = (1.0 - smoothstep(49.0, 63.0, frame.camera_position.y))
                    * (1.0 - smoothstep(0.03, 0.30, frame.eye_light_smooth.y));
                color = mix(color, border_fog_color * (1.0 - cave), border * sky_access);
            }
        }
    }
    return vec4(color, 1.0);
}
