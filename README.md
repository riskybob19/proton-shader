# Proton — Native Horizon Shader

Proton is a **100% original**, high-performance native WGSL shader pack built from the ground up for **Horizon** (Shader API `0.2`), featuring a 3-cascade GPU FFT ocean engine, volumetric Nubis clouds, Bortle-1 night skies with volumetric auroras, 8-wavelength spectral atmosphere, and 1024 m distant mountain shadows.

![River Valley & Volumetric Clouds](screenshots/screenshot1.png)

| ![Aurora Borealis & Snowy Peaks](screenshots/screenshot2.png) | ![Morning Mist & Forest Sunbeams](screenshots/screenshot3.png) |
| --- | --- |
| ![Autumn Canopy & Sunset Rays](screenshots/screenshot4.png) | ![Sunlit Village & Cumulus Sky](screenshots/screenshot5.png) |

![Starry Night Village & Blocklight](screenshots/screenshot6.png)

## Highlights
- **Bortle-1 Night Sky & Volumetric Auroras** — Equal-angle cube-face Moffat ($\beta = 3$) atmospheric-seeing starfield with Yale Bright Star Catalog blackbody colors, foreground sky-veil contrast masking, TAA-safe Kolmogorov chromatic twinkling, Lommel-Seeliger lunar regolith with earthshine & Mie aureole, public-domain NASA SVS #4851 Milky Way, and curved-shell Lawlor & Genetti (2011) 3-line spectroscopic auroras.
- **Volumetric Nubis Clouds & Live Spectral Atmosphere** — Multi-formation weather-map cloud synthesis (stratus, humilis, mediocris, congestus, cumulonimbus anvils) driven by Sundqvist relative-humidity cloud fractions, 64³ 4-channel Alligator / Curly-Alligator 3D noise, BSM-free 3D exponential solar lighting, screen-space temporal reconstruction, terrain-shadowed volumetric sunbeams, and a live 8-wavelength Rayleigh / Mie / Chappuis ozone atmosphere with Earth's shadow, Belt of Venus twilight, airglow, and Zodiacal light.
- **3-Cascade GPU FFT Ocean & Water Optics** — Real-time 2D IFFT Elfouhaily (1997) + TMA ocean spectrum with Lutz (HPG 2024) hexagonal aperiodic blending, Tessendorf choppy crest sharpening, exact 2×2 Jacobian FFT caustics, depth-based absorption & multi-scattering, backlit crest translucency, and water reflections.
- **Far-Reaching Shadows & Contact Shading** — Crisp 2048² 112 m shadow maps seamlessly blended into a scrolled 1024 m Decima terrain heightfield shadow cache, paired with a 3D trunk-proximity branch density volume and half-resolution GTAO + contact shadows.
- **Physical Foliage, Terrain & Lighting** — Correlated canopy subsurface scattering, rough diffuse & micro-shadowing, Born & Wolf conductor Fresnel, rain puddles, smooth coloured blocklight, and custom Nether & End atmospheres.
- **Post-Processing & Spatial Upscaling** — 18-DOP shared-memory TAA, built-in spatial upscalers (SGSR 1, FSR 1, Catmull-Rom) for `<100%` render scale, bloom, sun lens glow, **RDR2 Filmic** & **Khronos PBR Neutral** color grading, and exact sRGB Spatiotemporal Blue Noise (STBN) dithering.

## Installation
1. Download the latest `proton-2.0.0.hshader` from the [**Releases**](https://github.com/riskybob19/proton-shader/releases) page.
2. Place it in your Horizon `shaderpacks` folder and select **Proton** in-game.
3. **Recommended Minecraft setting:** Turn **Video Settings → Vignette: Off** so Proton's sRGB Spatiotemporal Blue Noise dithering produces completely band-free day and night skies.

## Requirements
- **Horizon** (latest, Shader API `0.2`)
- Works on any GPU supported by Horizon; hardware ray tracing is optional (used for RT reflections when enabled).

## Asset Provenance & License
- All shader code and procedural noise textures (`surface-noise.png`, `weather-noise.png`, `cloud-noise.png`) are 100% original work.
- `galaxy.png` is resized from the public-domain [NASA SVS #4851](https://svs.gsfc.nasa.gov/4851) star map (credit: NASA/GSFC Scientific Visualization Studio / Ernie Wright).
- Distributed under the [Proton Shaders License](LICENSE).
