# Changelog

All notable changes to **Nano3D** (`@iamsopradayou/nano3d`) are documented in this file.

> **License:** Proprietary Commercial License (All Rights Reserved) © 2026 Tarasevich Rustem. See [LICENSE](./LICENSE).

## [1.0.0] - 2026-12-29

### Added
- **Zero-WASM WebGPU Micro-Kernel (`@iamsopradayou/nano3d`, `21.99 KB gzip` / `19.49 KB brotli`):**
  - Unified GPU Mega-Buffer + bindless `texture_2d_array` with GPU compute mipmap generation and `16×` anisotropic filtering.
  - Two-Level GPU Culling (Instance LOD + Cluster Frustum + Backface Cone + Exact Full-Active-Bone Convex AABB).
  - Two-Phase Reverse-Z Hi-Z Occlusion Culling (`firstInstance = 0`, 100% WebGPU 1.0 compatible) + Alpha-Mask foliage cutout.
  - Visibility Buffer (`r32uint`, 2 `drawIndirect` calls) + Fullscreen Analytic-Derivative GGX PBR Resolve + Dynamic Sunset/Night/Noon IBL + HDR `rgba16float` + Dynamic Resolution Scaling (`setRenderScale`).
  - Zero-GC `SceneSoA` with Animation Crossfade Blending, Upper/Lower Body Bone Masks, Frame Events, Direct Bone Override (IK/ragdoll), and automatic Bone-Slice Recycling.
  - Orbit & FPS Camera with mouse drag/pan, wheel, macOS trackpad pinch-to-zoom, and multi-touch support.
- **AOT Model Compiler (`nano3d-convert`: `glTF` / `GLB` / `OBJ + MTL` → `.n3d`):**
  - Global-Q12/Q14 deduplicated physical positions (0% seam cracks), HWM index coding, signed 8-bit octahedral normals, ONB tangents.
  - Automatic 3-level Half-Edge Garland–Heckbert QEM Cluster-LOD generation (0 extra vertices, works on static & skinned meshes).
  - Browser-native AVIF PBR texture packing (Albedo, RGBA Alpha, NormalXY, ORM) with `avifdec` PSNR audit (`>= 31 dB`), `KHR_materials_emissive_strength`, and `doubleSided` backface emission.
- **10 Tree-Shakeable Modules:**
  - `@iamsopradayou/nano3d/compress` (`GPUBlockCompressor`): Zero-WASM GPU Compute AVIF → `bc3-rgba-unorm` (DXT5nm) / `etc2-rgba8unorm` (T-Mode) / `bc1-rgba-unorm` (4×–8× VRAM reduction, 39.9–42.2 dB hardware PSNR).
  - `@iamsopradayou/nano3d/impostor` (`ImpostorPlugin`): GPU-baked 8×8 Hemi-Octahedral 3D Impostors + 1-draw 3-angle blended rendering (50,044 objects at 60 FPS).
  - `@iamsopradayou/nano3d/gi` (`GIPlugin`): Real-Time 32-bit Visibility-Bitmask Multi-Bounce SSGI + 2-Pass À-Trous Denoiser + `GI Only` debug visualizer + HiDPI quarter-res High Optimization mode.
  - `@iamsopradayou/nano3d/csm` (`CSMPlugin`): 3-Cascade texel-snapped directional shadows + 8-tap rotated Vogel-disk PCF.
  - `@iamsopradayou/nano3d/transparent` (`TransparentPlugin`): Weighted Blended OIT (McGuire & Bavoil) for static & skinned translucent meshes.
  - `@iamsopradayou/nano3d/particles` (`ParticlePlugin`): 100% GPU Compute particle system up to 100k particles with Reverse-Z soft depth fade & HDR bloom.
  - `@iamsopradayou/nano3d/postfx` (`PostFXPlugin`): Half-res Reverse-Z GTAO + 5-step Contact Shadows + 4-level Dual-Kawase HDR Bloom + AgX Punchy / ACES + FXAA + exact DRS UV compositing.
  - `@iamsopradayou/nano3d/physics`: `SpatialWorld`, zero-WASM `CapsuleController`, and `syncRigidBodiesToSoA` Rapier/Jolt bridge.
  - `@iamsopradayou/nano3d/audio`: `Audio3D` WebAudio HRTF panner + procedural synth SFX.
  - `@iamsopradayou/nano3d/inspector` (`InspectorPlugin`): Dev-only `F1` Live GPU Profiler (`timestamp-query` per-pass breakdown), VRAM accounting, Live FX/Lighting sliders, and `Alt+Click` entity picker.
- **Flagship Showcase (`examples/open-world-racing/` — Nano Horizon):**
  - Seamless open-world WebGPU 3D racing with Poly Haven PBR terrain/highway surfaces, Gerstner ocean water with shoreline foam & caustics, 65k GPU-compute wind/car-wake grass field, Retina 60 FPS High Optimization mode, playable Lamborghini Aventador / 1975 Porsche 911 Turbo / BMW M4 Competition, and 5 studio spinning-wheel traffic cars.
- **Full TypeScript Declarations** (`types/index.d.ts`, `types/modules.d.ts`) and automated Node + Chrome Apple Metal WebGPU verification suites.
