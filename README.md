# Proton

Proton is a native WGSL shader pack for **Horizon** (Shader API `0.2`), designed for realistic lighting, natural atmosphere, and strong real-time performance.

![River Valley & Volumetric Clouds](screenshots/screenshot1.png)

| ![Aurora Borealis & Snowy Peaks](screenshots/screenshot2.png) | ![Morning Mist & Forest Sunbeams](screenshots/screenshot3.png) |
| --- | --- |
| ![Autumn Canopy & Sunset Rays](screenshots/screenshot4.png) | ![Sunlit Village & Cumulus Sky](screenshots/screenshot5.png) |

![Starry Night Village & Blocklight](screenshots/screenshot6.png)

## Features
- **Sky, Night & Auroras** — Physically based daytime and twilight skies, a deep starry night sky with realistic star colors and twinkling, a detailed moon, the Milky Way, and layered volumetric auroras.
- **Volumetric Clouds & Sunbeams** — Multi-layered 3D clouds spanning cumulus, stratus, and storm formations with live terrain shadows, volumetric god rays, biome mist, rainbows, and heat shimmer.
- **Ocean & Water** — GPU-simulated ocean waves with natural motion across distances, sharp underwater caustics, depth-based color absorption, backlit wave crests, and reflections.
- **Lighting & Shadows** — Crisp near-field shadow maps seamlessly blended into distant mountain shadows, grounded contact shading, softly backlit foliage, rain puddles, and smooth colored blocklight.
- **Nether & End** — Atmospheric Nether haze with cooling lava along solid edges, plus a custom End sky and lighting.
- **Post-Processing & Upscaling** — Temporal anti-aliasing, built-in spatial upscaling (SGSR, FSR, Catmull-Rom) for lower render scales, bloom, sun lens glow, filmic color grading, and band-free sky dithering.

## Installation
1. Download `proton-2.0.0.hshader` from the [**Releases**](https://github.com/riskybob19/proton-shader/releases) page.
2. Place it in your Horizon `shaderpacks` folder and select **Proton** in-game.
3. For the cleanest skies, set **Video Settings → Vignette: Off** in Minecraft.

## Requirements
- **Horizon** (latest, Shader API `0.2`)
- Works on any GPU supported by Horizon; hardware ray tracing is optional.

## Credits & License
- Milky Way sky map adapted from the public-domain [NASA SVS #4851](https://svs.gsfc.nasa.gov/4851) star map (NASA/GSFC Scientific Visualization Studio / Ernie Wright).
- Distributed under the [Proton Shaders License](LICENSE).
