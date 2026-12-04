# Proton 2.0 for Horizon

An original, high-performance native WGSL shader pack for **Horizon Shader API `0.2`**, authored by **rickbob19**.

## Installation
1. Copy `proton-2.0.0.hshader` into `~/.local/share/horizon/shaderpacks/` (or your platform's Horizon shaderpacks directory).
2. Select **Proton** in Horizon's Shader Packs menu.
3. **Recommended Minecraft setting:** Turn **Video Settings → Vignette: Off**. Horizon draws Minecraft's undithered 8-bit camera vignette overlay after shader tonemapping; disabling it lets Proton's exact sRGB Spatiotemporal Blue Noise dithering produce completely band-free day and night skies.

## Key Features
- **Live 8-Wavelength Spectral Atmosphere:** Real-time Rayleigh, two-layer hygroscopic Mie aerosols, and Chappuis ozone scattering with unified space-to-ground spectral transmittance, Earth's shadow, Belt of Venus twilight, mesospheric van Rhijn airglow, and analytic Zodiacal light.
- **Bortle-1 Night Sky & Volumetric Auroras:** Equal-angle cube-face Moffat ($\beta = 3$) atmospheric-seeing starfield with Yale Bright Star Catalog blackbody colors, foreground sky-veil contrast masking, TAA-safe Kolmogorov chromatic twinkling, Lommel-Seeliger lunar regolith with earthshine & Mie aureole, public-domain NASA SVS #4851 Milky Way, and curved-shell Lawlor & Genetti (2011) 3-line spectroscopic auroras.
- **Volumetric Nubis Clouds & Crepuscular Rays:** Multi-formation weather-map cloud synthesis (stratus, humilis, mediocris, congestus, cumulonimbus anvils) driven by Sundqvist relative-humidity cloud fractions, 64³ 4-channel Alligator / Curly-Alligator 3D noise, BSM-free 3D exponential Nubis solar lighting, screen-space temporal reconstruction, and terrain-shadowed volumetric sunbeams.
- **Decima Distant Shadows & 3D Trunk-Proximity Volume:** Scrolled 1024 m terrain heightfield shadow cache paired with a 2048² 112 m shadow map, 3D trunk-proximity branch density volume, and half-resolution GTAO + contact shadows.
- **Physical Foliage, Terrain & Water Optics:** PROSPECT / SGGX / Vicini correlated canopy subsurface scattering, Portsmouth EON rough diffuse, Chan micro-shadowing, Born & Wolf conductor Fresnel from CRC/RefractiveIndex.info $(n, k)$ tables, 4-component directional Gerstner/trochoidal gravity waves, dispersive capillary ripples, Pope & Fry / Jerlov oceanic & coastal water absorption, Snell's window, and Hi-Z screen-space DDA reflections.
- **Display & Post-Processing:** 18-DOP shared-memory TAA with Catmull-Rom reconstruction, SGSR 1 / FSR 1 upscaling, Chimitt-Chan atmospheric heat haze, **RDR2 Filmic** & **Khronos PBR Neutral** color grading, analytic HDR display output, Kirk & O'Brien mesopic Purkinje shift, and exact IEC 61966-2-1 sRGB `±1.0` LSB Spatiotemporal Blue Noise (STBN) TPDF dithering.

## Asset Provenance
All procedural noise textures (`surface-noise.png`, `weather-noise.png`, `cloud-noise.png`) are deterministically generated from scratch by `tools/generate_assets.py`. `galaxy.png` is resized directly from the public-domain [NASA SVS #4851](https://svs.gsfc.nasa.gov/4851) star map (credit: NASA/GSFC Scientific Visualization Studio / Ernie Wright). See [LICENSE](LICENSE) for full terms.
