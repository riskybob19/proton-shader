# Proton — Native Horizon Shader

Proton is a native WGSL shader pack for **Horizon** (Shader API `0.2`), based on **Photon** by SixthSurge and expanded with a 3-cascade GPU FFT ocean engine, volumetric clouds, far-reaching mountain shadows, and custom post-processing.

![River Valley & Volumetric Clouds](screenshots/screenshot1.png)

| ![Aurora Borealis & Snowy Peaks](screenshots/screenshot2.png) | ![Morning Mist & Forest Sunbeams](screenshots/screenshot3.png) |
| --- | --- |
| ![Autumn Canopy & Sunset Rays](screenshots/screenshot4.png) | ![Sunlit Village & Cumulus Sky](screenshots/screenshot5.png) |

![Starry Night Village & Blocklight](screenshots/screenshot6.png)

## Highlights
- **3-Cascade GPU FFT Ocean & Water Optics** — Real-time 2D IFFT Elfouhaily + TMA ocean spectrum with Lutz hexagonal aperiodic blending, choppy crest sharpening, exact Jacobian FFT caustics, depth-based absorption & multi-scattering, backlit crest translucency, and reflections.
- **Volumetric Clouds & Atmosphere** — 3D clouds with live terrain shadows, crepuscular god rays, biome mist, rainbows, auroras, heat shimmer, and a starry night sky with Milky Way.
- **Far-Reaching Shadows & Contact Shading** — Crisp shadow maps seamlessly blended into 1024 m distant terrain and mountain shadows, paired with grounded contact AO.
- **Indirect Light & Smooth Blocklight** — Soft bounced lighting in shade and caves, backlit foliage translucency, rain puddles, and smooth coloured blocklight with no diamond falloff.
- **Nether & End** — Atmospheric Nether haze with lava that cools where it touches solid blocks, plus a custom End sky and sun.
- **Post-Processing & Spatial Upscaling** — Temporal anti-aliasing, built-in spatial upscalers (SGSR 1, FSR 1, Catmull-Rom) for `<100%` render scale, bloom, sun lens glow, and film-inspired colour grading.

## Installation
1. Download the latest `proton-2.0.0.hshader` from the [**Releases**](https://github.com/riskybob19/proton-shader/releases) page.
2. Place it in your Horizon `shaderpacks` folder and select **Proton** in-game.

## Requirements
- **Horizon** (latest, Shader API `0.2`)
- Works on any GPU supported by Horizon; hardware ray tracing is optional (used for RT reflections when enabled).

## Credits & License
- **SixthSurge (Benjamin Stott)** — Original author of [**Photon Shaders**](https://github.com/sixthsurge/photon), upon which Proton is based. Distributed under the [Photon Shaders License](LICENSE).
- **Eric Bruneton** — Precomputed atmospheric scattering LUT mapping.
