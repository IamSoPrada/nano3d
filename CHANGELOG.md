# Changelog

All notable changes to **Nano3D** (`@iamsopradayou/nano3d`) are documented in this file.

> **License:** Proprietary Commercial License (All Rights Reserved) © 2026 Tarasevich Rustem. See [LICENSE](./LICENSE).

## [1.1.2] - 2026-12-30

### Fixed
- **Nano Horizon Vehicle Rigging (`examples/open-world-racing/`):**
  - Removed `+18.523°` of baked artist steering yaw on Porsche 911 (930) Turbo front wheels in `porsche_911.n3d` (`porsche_wheel_fl`, `porsche_wheel_fr`) and silver traffic Porsche 911 in `traffic_fleet.n3d` (`traffic_ev_suv_wheel_fl`, `traffic_ev_suv_wheel_fr`) via exact $SO(3)$ tire-tread axis alignment (`lateral wobble 60.06 mm -> 0.015–0.022 mm`, `radial runout -> 0.025–0.029 mm`).
  - Symmetrized front axle hub offsets (`x: ±0.769, y: 0.3188, z: 1.2445`) in `assets/cars-meta.json` to compensate for kingpin scrub-radius shift and center both front Fuchs wheels inside the Porsche 911 fender arches.
- **Asset Pipeline Tooling (`tools/upgrade-n3d.mjs`, `build-hq-traffic.mjs`):**
  - Added `--straighten-wheels` (`straightenWheelRawMesh`) to `tools/upgrade-n3d.mjs` and automatic wheel un-steering + kingpin scrub-radius compensation to `examples/open-world-racing/build-hq-traffic.mjs`.

## [1.1.1] - 2026-12-30

### Added
- **Backward-Compatible `.n3d v1` Extensions:**
  - Full sRGB `emissiveTexture` (`map_Ke` in MTL) packing and GPU sampling across Core PBR resolve, `ImpostorPlugin`, and `TransparentPlugin` (encoded in upper `mFlags` bits `(emissiveTex + 1) << 3`, 100% compatible with existing `.n3d` files).
  - Multi-skin & rigid scene-node animation channels via signed `skinIdx` (`0..127` skin index, `-1` rigid node; `0` in legacy `.n3d` files), enabling simultaneous multi-character GLBs and animated rigid props (doors, wheels).
- **Resource Removal APIs & Asset Migration Tooling:**
  - `engine.removePointLight(id)`, `engine.clearPointLights()`, `particles.removeEmitter(em)`, `particles.clearEmitters()`, `impostors.freeMesh(meshId)`, and `engine.resize(cssWidth?, cssHeight?)`.
  - Lossless in-place `.n3d` asset upgrader (`tools/upgrade-n3d.mjs` / `npm run upgrade:n3d`) that rebuilds MikkTSpace tangents and boundary-protected QEM `LOD1/LOD2` directly from `LOD0` while preserving embedded AVIF blobs byte-for-byte (`0.00 dB` generation loss); all 9 **Nano Horizon** `.n3d` packs upgraded.
  - Fast headless Chrome WebGPU WGSL shader & pipeline compilation audit (`npm run test:wgsl`, wired into GitHub Actions CI) + 22 deterministic regression checks in `npm test`.

### Fixed
- **Converter (`src/converter/`):**
  - Corrected MikkTSpace/glTF tangent handedness (`+V` down vs OpenGL `+G` up) for models without `TANGENT`.
  - Ignored `metallicRoughnessTexture` R-channel when `occlusionTexture` is absent (`R = 255` per glTF 2.0 spec) so ambient light never drops to zero; zeroed `emissiveFactor` when a referenced `emissiveTexture` is unreadable.
  - Protected open boundaries of `doubleSided: true` foliage/cards during Half-Edge QEM `LOD1` & `LOD2` simplification (`25×` silhouette boundary quadric on canonical front sheet, `0` inverted backface normals).
  - Preserved reflection sign (`det < 0 -> sx = -sx`) and unit quaternion normalization when decomposing mirrored glTF `matrix` transforms.
- **Core Micro-Kernel (`src/engine/`, `21.99 KB gzip` / `19.48 KB brotli` / `0 B WASM`):**
  - Non-uniform & negative scale safe cluster backface-cone guard, automatic triangle winding flip (`det(M) < 0`), and signed cofactor normal matrix in `SHADER_CORE`.
  - Zenith sun shadow safety (`sunDir = [0, 1, 0]`), IEC 61966-2-1 linear→sRGB encoding in SDR output, `premultiplyAlpha: 'none'` on texture upload (eliminating dark foliage fringes), and bounded atomic clamping on all indirect draw/cull queues (`>16,384` alpha-mask clusters safe).
  - `SceneSoA` pre-first-keyframe clamping, smooth crossfade-out from finished one-shot (`loop: false`) clips without frame-0 snap, and standalone `playOverlay` playback without an active base clip.
  - `unloadAsset` now preserves custom `registerMesh` geometry and remaining assets' impostor slots while recycling unloaded impostor slots; `dispose()` no longer triggers `onDeviceLost`; CSS-less canvases no longer grow across `resize()` calls at `DPR > 1`.
- **Modern Game Pack & DevTools (`src/modules/`):**
  - `ImpostorPlugin`: eliminated double-gamma darkening in `bake_fs`, added IEC sRGB SDR output, cofactor normal matrix, and slot recycling.
  - `GPUBlockCompressor`: loaded all 16 silicon-verified Khronos OpenGL ES 3.0 Table C.12 EAC modifier tables for ETC2 (`avg 40.39 dB / min 36.30 dB` hardware PSNR on Apple Metal).
  - `CapsuleController`: adaptive sub-stepping + swept vertical AABB CCD (`0/50` tunneling through `0.2 m` slabs from `10 m @ 20 FPS` and `40 m @ 60 FPS`).
  - `PostFXPlugin`: IEC sRGB encoding on `tonemap: 'aces'` and visible `contactShadows` when `gtao: false`.
  - `ParticlePlugin`: FPS-independent spawn probability & drag, configurable `floorY` (`null` by default), and distance-invariant linear view-space soft depth fade (`softDistance`).
  - `QualityPlugin`: CPU-bottleneck and 30 Hz VSync-cap detection/rollback so Adaptive DRS never spirals to `minScale` when GPU has headroom.
  - `GIPlugin`: close-range (`< 0.9 m` down to `< 1 mm` at 1080p/4K) derivative scaling in normal reconstruction and physical receiver-albedo modulation on reflected indirect bounce.
  - `InspectorPlugin`: translated entire UI to English matching TypeScript definitions and documentation.

## [1.1.0] - 2026-12-29

### Added
- **Retina/HiDPI & Adaptive DRS Module (`@iamsopradayou/nano3d/quality`, `QualityPlugin`, `1.13 KB gzip`):**
  - Automatic HiDPI/Retina/4K detection (`dpr >= 1.75` or `>= 2560×1440`) with `'auto'`, `'performance'`, `'balanced'`, and `'ultra'` quality presets.
  - Hysteresis-stabilized Adaptive Dynamic Resolution Scaling targeting 60 FPS without oscillation.
  - Order-independent `setFastMode(bool)` broadcast across `GIPlugin`, `PostFXPlugin`, and custom game plugins.
- **Engine Lifecycle & IK Hooks (`src/engine/`):**
  - `engine.onPostAnimate(fn)` hook for CPU IK / look-at / ragdoll bone overrides layered cleanly over animations.
  - `engine.onDeviceLost(fn)` WebGPU device-loss handler + `engine.unloadAsset(asset)` with texture-layer/material recycling and GPU Mega-Buffer compaction.
  - Generational entity handles in `SceneSoA` (`isAlive`, `handleAt`, double-`despawn` & stale-handle protection).
- **Testing & Attributions:**
  - 14 deterministic regression tests in `npm test`, standalone `npm run bench:cpu` (including `THREE.InstancedMesh + Skeleton`), strict `npm run typecheck` (without `skipLibCheck`), cross-platform Chrome launcher (`test/find-chrome.mjs`), and [THIRD_PARTY.md](./THIRD_PARTY.md).

### Fixed
- **glTF/OBJ/Geometry Converter (`src/converter/`):**
  - `spawnAssetNodes` now resolves full glTF parent-child node hierarchies.
  - Skeleton import preserves ancestor `Armature` transforms (e.g. Blender/Mixamo `0.01` scale), topologically sorts out-of-order joints (`parents[j] < j`), and throws explicit errors on `>256` joints / joint indices `>255` instead of truncating.
  - Proper Hermite resampling for `CUBICSPLINE` animations and `STEP` keyframe handling.
  - Strict error on unsupported `extensionsRequired` (Draco, Meshopt, KTX2) plus explicit warnings for `emissiveTexture`, `COLOR_0`, `TEXCOORD_1`, and morph targets.
  - Removed 8-bone cap per skinned cluster (`activeBones` preserves all active bones up to `u8 = 255`); validated `--q` in `[8, 14]` to prevent Int16 overflow; real seam-crack and per-LOD error audits; fixed OBJ negative index caching.
- **Core, Modules, Types & CI:**
  - Conservative full-footprint Reverse-Z Hi-Z copy & mip reduction (0% missed depth pixels at 1080p/non-PoT resolutions).
  - Non-looping (`loop: false`) animation events now fire strictly once.
  - `ParticlePlugin.burst()` supports up to 8 concurrent bursts per frame (with overflow queue).
  - `Audio3D` aligned with `API.md` & `types/modules.d.ts` (`loadClip`, `play(..., { loop, volume, rate })`, `masterGain`, `dispose`).
  - Honest allocated + used texture array VRAM reporting in `WebGPURenderer` and `InspectorPlugin`.
  - Fixed `package.json` `three` version (`^0.188.0`) for clean `npm ci` and fixed `TS2846` in `types/modules.d.ts`.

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
