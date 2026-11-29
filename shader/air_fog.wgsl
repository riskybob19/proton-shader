override colored_shafts: bool = false;

// Unified terrain shadow visibility for volumetric air fog & crepuscular sunbeams:
// combines the 112m 3D shadow map with the 1024m Decima scrolled terrain heightfield
// (world_volumes) so distant mountains block volumetric Mie forward-scattering and god rays
// cleanly instead of leaking sunlight through solid mountain walls.
fn fog_terrain_visibility(position: vec3<f32>, jitter: f32) -> vec3<f32> {
    if !shadows {
        return vec3(1.0);
    }
    var light = vec3(1.0);
    let sm_active = pack_shadow_active();
    if sm_active {
        let p = pack_shadow_position(position);
        if all(p.xy >= vec2(0.0)) && all(p.xy <= vec2(1.0)) && p.z > 0.0 && p.z < 1.0 {
            let fade = pack_shadow_edge_fade(position, p);
            if fade < 1.0 {
                let solid = pack_shadow_compare(p.xy, p.z, false);
                var sm_vis = vec3(solid);
                if colored_shafts {
                    sm_vis = shadow_transmission(p.xy, p.z, solid);
                }
                light = mix(sm_vis, vec3(1.0), fade);
                if max(light.r, max(light.g, light.b)) <= 0.01 {
                    return vec3(0.0);
                }
            }
        }
    }
    if cached_distant_shadows && frame.light_direction.y > 0.0005 {
        let anchor = hf_anchor(frame.camera_position.xz);
        let world_origin = frame.camera_position + position;
        let d_start = select(4.0, hf_shadow_map_exit(position, frame.light_direction, 84.0, 4.0), sm_active);
        let hf_occ = hf_trace_occlusion(world_volumes, linear_sampler, anchor,
            world_origin, d_start, 420.0, 12u, jitter, 0.90, 1.40);
        light *= 1.0 - hf_occ;
    }
    return light;
}

fn fog_shadow(position: vec3<f32>, jitter: f32) -> vec3<f32> {
    // RDR2 unified atmosphere: cast both live volumetric cloud shadows AND full-range
    // mountain/terrain shadows (112m shadow map + 512m Decima heightfield) through the air column.
    let cloud_vis = select(1.0, cloud_shadow_fast(position), volumetric_clouds && cloud_cover > 0.0);
    if cloud_vis <= 0.01 {
        return vec3(0.0);
    }
    return fog_terrain_visibility(position, jitter) * cloud_vis;
}

fn fog_position(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    return view_position(uv, select(depth, 1.0, depth <= 0.0));
}

fn fog_distance(ray_length: f32, depth: f32) -> f32 {
    return select(ray_length, max(frame.render_distance, 32.0), depth <= 0.0);
}

// Sub-cloud volumetric crepuscular god rays rendered in front of terrain inside the
// half-resolution fog pass. Uses 8 cached 1-fetch bilinear lookups into cloud_aux so
// sunlit cloud breaks cut visibly across forests and valleys at negligible GPU cost.
fn cloud_terrain_sunbeams(ray: vec3<f32>, distance: f32, jitter: f32, sky_access: f32) -> vec3<f32> {
    if !volumetric_clouds || cloud_cover <= 0.04 || frame.light_direction.y < 0.055 || distance <= 16.0 {
        return vec3(0.0);
    }
    if frame.camera_position.y >= CLOUD_BASE - 8.0 {
        return vec3(0.0);
    }
    var extent = min(distance, 370.0);
    if ray.y > 0.002 {
        extent = min(extent, (CLOUD_BASE - frame.camera_position.y) / ray.y);
    }
    if extent <= 16.0 {
        return vec3(0.0);
    }
    var illumination = 0.0;
    var shadow_sum = 0.0;
    const STEPS: u32 = 8u;
    let inv_steps = 1.0 / f32(STEPS);
    for (var i = 0u; i < STEPS; i += 1u) {
        let t0 = f32(i) * inv_steps;
        let t1 = f32(i + 1u) * inv_steps;
        let tm = mix(t0, t1, jitter);
        let d = extent * mix(tm, tm * tm, 0.35);
        let w0 = mix(t0, t0 * t0, 0.35);
        let w1 = mix(t1, t1 * t1, 0.35);
        let dt = w1 - w0;
        let pos = ray * d;
        let cloud_v = cloud_shadow_fast(pos);
        var terrain_v = 1.0;
        if cloud_v > 0.05 && shadows {
            let tv = fog_terrain_visibility(pos, fract(jitter + f32(i) * 0.381966));
            terrain_v = max(tv.r, max(tv.g, tv.b));
        }
        let vis = cloud_v * terrain_v;
        let shaft_vis = smoothstep(0.32, 0.90, vis);
        let shaft = shaft_vis * shaft_vis;
        let world_y = frame.camera_position.y + pos.y;
        let alt_fade = exp(-max(world_y - 63.0, 0.0) * 0.0045) * smoothstep(0.0, 20.0, CLOUD_BASE - world_y);
        let dist_fade = (1.0 - exp(-d * 0.016)) * exp(-d * 0.0014);
        illumination += shaft * alt_fade * dist_fade * dt;
        shadow_sum += (1.0 - cloud_v) * dt;
    }
    let cloud_contrast = smoothstep(0.03, 0.28, shadow_sum);
    if cloud_contrast <= 0.001 {
        return vec3(0.0);
    }
    let cos_vl = clamp(dot(ray, frame.light_direction), -1.0, 1.0);
    let phase = 0.55 * photon_phase(cos_vl, 0.72) + 0.35 * photon_phase(cos_vl, 0.22) + 0.012;
    let stratus = cumulus_stratus();
    let humidity = cloud_weather().y;
    let mist = mix(0.60, 1.45, clamp(humidity * 0.65 + 0.50 * stratus + 0.35 * frame.rain, 0.0, 1.0))
        * (1.0 - 0.50 * frame.thunder);
    let cloud_mask = smoothstep(0.08, 0.45, cloud_cover);
    let path_scale = clamp(extent * (1.0 / 280.0), 0.0, 1.0);
    let beam_color = mix(direct_atmosphere_light(), vec3(0.88, 0.93, 1.0) * dot(direct_atmosphere_light(), frame.luminance), 0.25 * frame.rain);
    let vis_mask = clamp(1.0 - frame.blindness - frame.darkness, 0.0, 1.0);
    return beam_color * (illumination * 0.24 * phase * mist * cloud_mask * cloud_contrast * path_scale * sky_access * vis_mask * clamp(fog_strength, 0.0, 1.5));
}

fn fog_at(ray: vec3<f32>, depth: f32, distance: f32, pixel: vec2<f32>) -> AirFog {
    // Animate IGN with the R1 golden-ratio sequence so TAA dissolves volumetric
    // fog shadow dither cleanly instead of locking a static grid onto the screen.
    let ign = fract(52.9829189 * fract(dot(floor(pixel), vec2(0.06711056, 0.00583715))));
    let jitter = fract(ign + f32(frame.frame_index & 63u) * 0.61803399);
    if use_underwater_fog() {
        return raymarch_underwater(ray, distance, jitter);
    }
    if depth <= 0.0 || fog_strength <= 0.0 {
        return AirFog(vec3(0.0), vec3(1.0));
    }
    let sky_access = air_fog_sky_access();
    if sky_access <= 0.0 {
        return AirFog(vec3(0.0), vec3(1.0));
    }
    var fog = raymarch_air_fog(ray, distance, jitter, sky_access, false);
    fog.scattering += fog.transmittance * cloud_terrain_sunbeams(ray, distance, jitter, sky_access);
    return fog;
}

fn fog_transmittance_at(ray: vec3<f32>, depth: f32, distance: f32) -> vec3<f32> {
    if use_underwater_fog() {
        let travel = min(distance, 64.0);
        if travel <= 0.0 {
            return vec3(1.0);
        }
        return exp(-jerlov_underwater_optics().extinction * travel);
    }
    if depth <= 0.0 || fog_strength <= 0.0 {
        return vec3(1.0);
    }
    let sky_access = air_fog_sky_access();
    if sky_access <= 0.0 {
        return vec3(1.0);
    }
    return air_fog_transmittance(ray, distance, sky_access);
}

fn use_volume_composite() -> bool {
    return frame.dimension == 0 && (use_underwater_fog()
        || (frame.eye_in == 0u && (fog_strength > 0.0 || (volumetric_clouds && cloud_cover > 0.0)
            || (rainbows && frame.wetness > 0.0))));
}
