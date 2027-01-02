# Nano3D — Zero-WASM WebGPU 3D Game Engine

> **31.77 KB gzip** micro-kernel · **93.94 KB gzip** full 15-module AAA pack · **0 bytes WASM** · **50,000+ objects at 60 FPS** · **60 / 120 FPS TSR Open-World Racing Showcase** · **4×–8× less VRAM** · **AOT `glTF/GLB/OBJ → .n3d` compiler**

[Русская версия документации (Russian Docs)](./docs/README.ru.md) · [Full Benchmarks vs Three.js](./docs/BENCHMARKS.md) · [API Reference](./docs/API.md) · [Neural Enrich Guide](./docs/NEURAL_ENRICH.md) · [Model Converter Guide](./docs/CONVERTER.md) · [`.n3d` Binary Spec](./spec/n3d-format.md)

![Nano3D WebGPU live scene with Real-Time Multi-Bounce GI, 3-Cascade CSM, OIT Shields, 32k GPU Particles, BC3 GPU Compression, and AgX PostFX](./docs/images/screenshot-nano3d.png)

**Nano3D** is a modern, battle-tested WebGPU-first 3D game engine and AOT asset compiler built from the ground up to replace heavy OOP WebGL/WebGPU scene graphs and multi-hundred-kilobyte WASM decoders (Draco / Basis / Meshopt).

Instead of sending thousands of per-object draw calls from JavaScript, Nano3D packs all scene geometry into a unified **GPU Mega-Buffer**, compresses AVIF textures into hardware **BC3/BC1/ETC2** directly on the GPU in compute shaders (**0 B WASM**), and renders the entire scene with **2 `drawIndirect` calls** via a **Two-Phase Reverse-Z Hi-Z Visibility Buffer** with automatic **AOT QEM Cluster-LOD**, **GPU-Baked 8×8 Octahedral 3D Impostors**, and **Real-Time Multi-Bounce GI**.

---

## Verified Benchmarks vs Three.js (`r188`)

All numbers below were measured on real **Google Chrome (Apple Silicon Metal WebGPU)** and **Node.js v26 V8**, running the exact same 6 PBR meshes (`14 × 512²` maps, 12-bone skinned characters, alpha-mask foliage, translucent shields) in both engines. See [docs/BENCHMARKS.md](./docs/BENCHMARKS.md) for full reproduction steps and apples-to-apples notes (`THREE.InstancedMesh`, Draco/Meshopt/KTX2).

### 1. Bundle & Game Download Size (Zero WASM!)

| Package / Payload | **Nano3D Core** | **Nano3D Full Modern Pack** *(all 15 runtime modules)* | **Three.js WebGL + GLTF** (`r188`) | **Three.js WebGPU + GLTF** (`r188`) |
|---|---:|---:|---:|---:|
| **Engine JS (gzip)** | **31.77 KB** | **93.94 KB** | 203.06 KB *(6.4× / 2.2× larger)* | 322.69 KB *(**10.2× / 3.4× larger**)* |
| **Engine JS (brotli)** | **28.01 KB** | **77.35 KB** | — | — |
| **WASM Decoders (Draco/Basis)** | **0 B** | **0 B** | +150–450 KB *(when using Draco/KTX2)* | +150–450 KB *(when using Draco/KTX2)* |
| **Scene Assets** *(6 meshes × 3 LODs + 14 × 512² PBR + 2 anims)* | **118.48 KB** (`.n3d`) | **118.48 KB** (`.n3d`) | 1,021.5 KB raw / 808.0 KB gz (uncompressed `.glb`) | 1,021.5 KB raw / 808.0 KB gz (uncompressed `.glb`) |
| **Total Game Download (gzip)** | **150.3 KB** | **212.4 KB** | **1,011.1 KB** *(4.8×–6.7× larger)* | **1,130.7 KB** *(**5.3×–7.5× larger**)* |

### 2. Live Chrome Scaling: 2,000 → 50,044 Objects at 60 FPS

| Scene (same models, skinning & shadows) | FPS | CPU / frame | GPU / frame | Draw Calls | GPU Culling & LOD Breakdown |
|---|---:|---:|---:|---:|---|
| **Nano3D — 2,044 objects** *(160 skinned mechs, BC3, CSM×3, OIT, 32k particles, GI, PostFX)* | **60** | **0.51 ms** | **5.98 ms** | **2 + 3 sh** | `141 LOD0 / 339 LOD1 / 1,112 LOD2 / 452 Impostors` |
| **Nano3D — 5,044 objects** *(240 skinned mechs = 2,880 bones)* | **60** | **0.83 ms** | **6.0–8.4 ms** | **2 + 3 sh** | `129 LOD0 / 353 LOD1 / 1,808 LOD2 / 2,754 Impostors` |
| **Nano3D — 10,044 objects** | **60** | **1.68 ms** | **5.96 ms** | **2 + 3 sh** | `136 LOD0 / 386 LOD1 / 1,807 LOD2 / 7,715 Impostors` |
| **Nano3D — 50,044 objects** *(2,880 bones + 47,709 GPU Impostors)* | **60** | **2.79 ms** | **7.41 ms** | **2 + 3 sh** | `127 LOD0 / 346 LOD1 / 1,862 LOD2 / 47,709 Impostors` |
| *Three.js WebGL — 2,000 objects (no GI / PostFX / CSM / OIT / Particles)* | *60* | *4.16 ms* | *WebGL* | *2,418* | Per-object CPU frustum |
| *Three.js WebGL — 5,000 objects (no GI / PostFX / CSM / OIT / Particles)* | *60* | *7.73 ms* | *WebGL* | *3,580* | Per-object CPU frustum (**9.3× slower CPU**) |

> At **50,044 objects**, Nano3D spends **less CPU (`2.79 ms`) than Three.js at 2,000 objects (`4.16 ms`)** while running Real-Time GI, 3-Cascade CSM, OIT, 32k GPU Particles, GTAO, and HDR Bloom at locked **60 FPS**.

### 3. Zero-WASM GPU Compute Texture Compression (AVIF → Hardware VRAM)

Measured on Apple Metal WebGPU across all 14 × `512²` full mip-chain textures (hardware-decoded readback PSNR):

| Format | VRAM (14 maps) | VRAM Reduction | Hardware-Decoded PSNR (avg / min) | Module Cost |
|---|---:|---:|---:|---:|
| Uncompressed `rgba8unorm` | 18.67 MB | 1.0× | Reference | — |
| **`bc3-rgba-unorm`** *(Desktop + DXT5nm normals)* | **4.67 MB** | **4.00× less VRAM** (−14.0 MB) | **42.21 dB / 36.82 dB** *(foliage 48.48 dB)* | **5.15 KB gz** *(0 B WASM)* |
| **`etc2-rgba8unorm`** *(Mobile Android/iOS + T-Mode)* | **4.67 MB** | **4.00× less VRAM** (−14.0 MB) | **39.85 dB / 35.47 dB** | *(included)* |
| **`bc1-rgba-unorm`** *(Opaque-only mode)* | **2.33 MB** | **8.01× less VRAM** (−16.33 MB) | **40.93 dB / 34.09 dB** | *(included)* |

---

## Visual Highlights

<table>
  <tr>
    <td width="50%">
      <img src="./docs/images/screenshot-lod-50k.png" alt="50,044 objects LOD Heatmap" />
      <br /><sub><b>50,044 objects at 60 FPS (LOD Heatmap):</b> Green = LOD 0, Yellow = QEM LOD 1, Orange = QEM LOD 2, Magenta = 47,709 GPU-baked 8×8 Octahedral 3D Impostors.</sub>
    </td>
    <td width="50%">
      <img src="./docs/images/screenshot-gi-only.png" alt="Real-Time Multi-Bounce GI Only" />
      <br /><sub><b>Real-Time Visibility-Bitmask GI (GI-Only view):</b> Live colored light bounce from fire particles, cyan energy shields, crystal beacons, green foliage, and sunlit stone — zero baked lightmaps.</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2">
      <img src="./docs/images/screenshot-inspector.png" alt="Live GPU Profiler & Scene Inspector (F1)" />
      <br /><sub><b>Built-In Live GPU Profiler & Scene Inspector (<code>F1</code>, 6.5 KB dev-only module, 0 B in production):</b> Real hardware WebGPU per-pass millisecond timings across all 10 stages, exact VRAM accounting, live lighting/FX sliders with 1-click code export, and <code>Alt+Click</code> entity picker.</sub>
    </td>
  </tr>
</table>

---

## Tree-Shakeable Modular Architecture

Import only the core micro-kernel (`31.77 KB gz`) or compose any combination of 15 runtime modules (`93.94 KB gz` combined — still smaller than a bare tree-shaken Three.js WebGL scene at `133 KB gz`):

| Subpath Import | Export | Standalone Size (gzip / br) | What It Provides |
|---|---|---:|---|
| `@iamsopradayou/nano3d` | `createEngine`, `Nano3D`, `SceneSoA`, `Camera`, `Input` | **31.77 / 28.01 KB** | WebGPU Mega-Buffer, Two-Phase Reverse-Z Hi-Z VisBuffer (2-mip shared-memory Hi-Z + Early-Z sky rejection), Shared `WGSL_LIGHTING`, Alpha-Mask, FOV-aware QEM LOD, Skeletal & Rigid-Node Animation + Blending/Overlays |
| `@iamsopradayou/nano3d/audio` | `Audio3D` | **1.04 / 0.92 KB** | WebAudio 3D HRTF spatial sound + camera listener sync + procedural synth SFX |
| `@iamsopradayou/nano3d/physics` | `SpatialWorld`, `CapsuleController`, `syncRigidBodiesToSoA` | **1.08 / 1.01 KB** | Zero-WASM 3D character controller (adaptive CCD, gravity, jump, coyote time, wall slide, auto stair step-up) + Rapier/Jolt bridge |
| `@iamsopradayou/nano3d/csm` | `CSMPlugin` | **1.41 / 1.27 KB** | 3-Cascade texel-snapped `depth16unorm` Directional Shadow Array (`1536² × 3`), interleaved far-cascade caching (`1–2` cascades/frame), alpha-masked foliage shadows + cascade-adaptive rotated Vogel-disk PCF (`8/4/2` taps) |
| `@iamsopradayou/nano3d/quality` | `QualityPlugin` | **2.48 / 2.32 KB** | Retina/HiDPI pixel-target presets (`auto`/`performance`/`balanced`/`high`/`ultra`), hitch-free viewport DRS, 5-rung proactive 60 FPS ladder & opt-in 120 FPS mode |
| `@iamsopradayou/nano3d/clustered-lights` | `ClusteredLightsPlugin` | **3.33 / 3.04 KB** | `16×9×24` logarithmic 3D froxel compute culling for `1,000+` dynamic point & cone spotlights in 1 WebGPU 1.0 storage buffer |
| `@iamsopradayou/nano3d/transparent` | `TransparentPlugin` | **4.02 / 3.70 KB** | Weighted Blended OIT (McGuire & Bavoil) for glass, water, energy shields & skinned holograms — zero CPU sorting |
| `@iamsopradayou/nano3d/particles` | `ParticlePlugin` | **3.74 / 3.43 KB** | 100% GPU Compute particle system up to 100k live particles (`burst()`, curl swirl, bounce, soft Reverse-Z depth fade, HDR glow) |
| `@iamsopradayou/nano3d/ssr` | `SSRPlugin` | **5.23 / 4.77 KB** | `8×8` subgroup-accelerated tile-culled + `drawIndirect` screen-space reflections (with true half-res target + upsample) and unified cubemap/sky fallback |
| `@iamsopradayou/nano3d/gi` | `GIPlugin` | **4.85 / 4.46 KB** | Real-Time 32-bit Visibility-Bitmask SSGI + physical HDR-alpha albedo bounce + zero-copy ping-pong Temporal Multi-Bounce + `f16` 2-pass À-Trous Denoiser |
| `@iamsopradayou/nano3d/compress` | `GPUBlockCompressor` | **5.15 / 4.66 KB** | Zero-WASM GPU Compute AVIF → `bc3-rgba-unorm` (with DXT5nm) / `etc2-rgba8unorm` / `bc1-rgba-unorm` (4×–8× less VRAM) |
| `@iamsopradayou/nano3d/postfx` | `PostFXPlugin` | **5.86 / 5.28 KB** | Half-res Reverse-Z GTAO + 5-step Screen-Space Contact Shadows + `f16` 4-level Dual-Kawase HDR Bloom + AgX Punchy / ACES + split swapchain FXAA |
| `@iamsopradayou/nano3d/volumetrics` | `VolumetricsPlugin` | **5.99 / 5.44 KB** | GPU-baked `96³` Worley-FBM 3D noise, quarter-res ray-marched height fog, 3-cascade CSM sun shafts, closed-form lamp halos & 3D cloud deck |
| `@iamsopradayou/nano3d/impostor` | `ImpostorPlugin` | **6.97 / 6.40 KB** | Automatic GPU-baked 8×8 Hemi-Octahedral 3D Impostors (~2 ms bake, 0 KB in `.n3d`) sharing unified `WGSL_LIGHTING` + telephoto lens scaling |
| `@iamsopradayou/nano3d/taa` | `TAAPlugin` | **6.45 / 5.83 KB** | 16-phase Halton TAA & TSR upscaler (`1600×900 → 3200×1800`, `rg11b10ufloat` history + `f16` resolve), 5-tap Cross Karis YCoCg clamping & fused 8-tap per-object velocity motion blur |
| `@iamsopradayou/nano3d/environment` | `EnvironmentPlugin` | **11.63 / 10.40 KB** | Unified `1 + N` `rgba16float` world sky & box-projected cubemap array (`64²×6` = `10.25 MB` VRAM for 41 cubes), 2-bounce 3D L1-SH Light Grid baker & single-encoder `512²×4` shadowed headlights / LRU-cached streetlamps |
| `@iamsopradayou/nano3d/neural-enrich` | `NeuralEnrichPlugin` | Opt-in *(+56.5 KB `fp16`)* | Zero-WASM WebGPU 1.0 micro-neural post-opaque enricher (`1/4-res U-Net` + Global Scene Mood + JBU + register MLP, emissive bypass, live A/B split); [guide](./docs/NEURAL_ENRICH.md) |
| `@iamsopradayou/nano3d/vis-enrich` | `VisEnrichPlugin` | Opt-in *(0 KB weights)* | Zero-weight analytical post-opaque enricher baseline with emissive bypass & A/B split |
| `@iamsopradayou/nano3d/inspector` | `InspectorPlugin` | **6.59 / 5.81 KB** | Dev-only `F1` Live GPU Profiler (`timestamp-query` per-pass breakdown), VRAM breakdown, Live FX/Lighting sliders & `Alt+Click` picker |
| `@iamsopradayou/nano3d/modern` | *(all 15 runtime modules)* | **93.94 / 77.35 KB** | Barrel export of Core + all 15 runtime modules (excludes dev-only `InspectorPlugin`) |

---

## Installation & Quickstart

```bash
npm install @iamsopradayou/nano3d
```

### 1. Convert any 3D model (`glTF`, `GLB`, `OBJ + MTL`) to `.n3d`

Requires `ffmpeg` and `avifenc` (libavif; automatically falls back to `cwebp` or PNG if unavailable):

```bash
npx nano3d-convert ./models/hero.glb -o ./public/hero.n3d --tex-size 512 --audit
```

The AOT compiler automatically deduplicates seams (**0.000% cracks**), builds **3-level Half-Edge QEM Cluster-LODs** (working on both static and skinned meshes with **0 extra vertices**), packs AVIF PBR/RGBA textures with PSNR verification, and computes **Exact Full-Active-Bone Convex AABBs** for skinned characters.

### 2. Launch a Full Modern 3D Game in 25 Lines

```js
import {
  createEngine,
  GPUBlockCompressor,
  CSMPlugin,
  ImpostorPlugin,
  TransparentPlugin,
  ParticlePlugin,
  GIPlugin,
  PostFXPlugin,
  Audio3D,
} from '@iamsopradayou/nano3d/modern';

const engine = await createEngine(document.querySelector('#game'), {
  maxEntities: 65536,
  maxBones: 32768,
  texSize: 512,
  camera: { mode: 'orbit', target: [0, 2, 0], distance: 22 },
});

// Plug in only the features your game needs
await engine.use(new GPUBlockCompressor());                                  // 4x less VRAM (BC3 / ETC2)
await engine.use(new CSMPlugin({ mapSize: 1536, splits: [20, 72, 220] }));   // 3-cascade shadows
const impostors = await engine.use(new ImpostorPlugin({ grid: 8 }));         // 50k+ distant objects
await engine.use(new TransparentPlugin());                                   // OIT glass & shields
const particles = await engine.use(new ParticlePlugin({ maxParticles: 32768 }));
await engine.use(new GIPlugin({ radius: 11.5, intensity: 0.95 }));           // Real-Time Multi-Bounce GI
await engine.use(new PostFXPlugin({ gtao: true, bloom: true, fxaa: true })); // AgX + Bloom + FXAA

if (import.meta.env?.DEV) {
  const { InspectorPlugin } = await import('@iamsopradayou/nano3d/inspector');
  await engine.use(new InspectorPlugin()); // Press F1 for Live GPU Profiler & Scene Inspector
}

const pack = await engine.loadAsset('/hero.n3d');
impostors.bakeMesh(pack.meshByName.citadel_tower, { switchDist: 92 });

const hero = engine.spawn(pack.meshByName.hero_mech, {
  position: [0, 0, 0],
  skin: pack.skins[0],
  animation: pack.animations[0],
});

// Upper-body animation overlay + crossfade + GPU particle burst
const rig = engine.scene.rigByEntity.get(hero);
engine.scene.playOverlay(rig, pack.animations[1], new Set([4, 5, 6, 7]), { weight: 0.8 });
particles.burst([0, 2.5, 0], 2000, [3.0, 1.3, 0.35], 9.0);

engine.start();
```

---

## Flagship Open-World Showcase Game: Nano Horizon (`examples/open-world-racing/`)

A playable **1.36 km × 1.36 km seamless open-world 3D racing game** built 100% on Nano3D (`0 B WASM`, all 15 Modern Pack modules active simultaneously) featuring a **4-car studio garage** (`Ferrari 458 Italia`, `Lamborghini Aventador`, `Porsche 911 (930) Turbo`, `BMW M4 Competition` — up to `151k` triangles/car with polyurethane clearcoat), a **28-car spinning-wheel AI traffic fleet**, **4 distinct biomes** (Downtown skyscrapers, Golden Beach & Gerstner Ocean, Red Canyon, Alpine Pine/Oak Forest), **dynamic rain & two-stage road drying weather**, **2.5 cm scanned asphalt**, **unified `EnvironmentPlugin` world sky + 40 box-projected road cubemaps (`10.25 MB` VRAM) + 2-bounce 3D L1-SH Light Grid + shadowed headlights/streetlamps**, **tile-culled SSR**, **volumetric fog/sun-shafts/3D clouds**, **`200+` froxel-clustered streetlamps & vehicle lights**, **16-phase Halton TSR (`1600×900 → 3200×1800`) with per-object velocity motion blur**, and **3D HRTF WebAudio V8/V10/V12 engine synthesis**:

<table>
  <tr>
    <td width="50%">
      <img src="./docs/images/horizon-sunset-rain.jpg" alt="Nano Horizon — Sunset Rain SSR, Volumetric Sun Shafts & Clearcoat" />
      <br /><sub><b>Sunset Rain Downtown:</b> Unified Layer-0 sky & 40 box-projected road cubemaps, tile-culled wet-asphalt SSR, quarter-res volumetric sun shafts & 3D clouds, and 16-phase Halton TSR + 8-tap motion blur.</sub>
    </td>
    <td width="50%">
      <img src="./docs/images/horizon-neon-night.jpg" alt="Nano Horizon — Rainy Night Downtown, Froxel Clustered Lights & Wet Road" />
      <br /><sub><b>Rainy Night Downtown:</b> 200+ froxel-clustered streetlamps, lit shop windows under cloth awnings, and dynamic traffic headlights/taillights reflected in the wet road at <b>14.23 ms GPU (60 FPS)</b> / <b>7.16 ms (140 FPS in 120 Hz mode)</b>.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="./docs/images/horizon-spot-shadows.jpg" alt="Nano Horizon — Shadowed Player Headlights & Cached Streetlamps" />
      <br /><sub><b>Shadowed Headlights & LRU-Cached Streetlamps (<code>EnvironmentPlugin</code>):</b> <code>512²×4</code> spotlight shadow array casting live traffic vehicle & pole shadows with smooth <code>0.35 s</code> transitions.</sub>
    </td>
    <td width="50%">
      <img src="./docs/images/horizon-offroad-night.jpg" alt="Nano Horizon — BMW M4 Off-Road Sand Wake & Taillight Scattering" />
      <br /><sub><b>4-Car Garage & Biome Physics (BMW M4 Competition):</b> Camera-corridor off-road sand wakes illuminated by Layer-0 sky irradiance and red taillight scattering across coastal dunes & 43k GPU grass tufts.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="./docs/images/horizon-coast.jpg" alt="Nano Horizon — Coastal Highway, Cable-Stayed Bridge Towers & Telephoto Chase Rig" />
      <br /><sub><b>Golden Coast & Gerstner Ocean:</b> 39°–51° telephoto chase camera, early-Z depth-refracted ocean reading unified Layer-0 sky, and seamless 8×8 Hemi-Octahedral palm/cliff impostors.</sub>
    </td>
    <td width="50%">
      <img src="./docs/images/horizon-clearcoat-rear.jpg" alt="Nano Horizon — Studio Clearcoat Studio Calibration & Scanned Asphalt" />
      <br /><sub><b>62-Material Automotive Calibration:</b> Box-projected cubemap reflections on dual-lobe clearcoat paint, chrome rims, <code>0.0 cm</code> 4-wheel road grounding, and 2.5 cm stochastic scanned asphalt.</sub>
    </td>
  </tr>
</table>

### Verified Nano Horizon Performance on Apple M1 Pro (`3200×1800` Retina Canvas, Chrome WebGPU)

| Heavy Biome / Weather Gate | **60 FPS Mode** *(1600×900 → 3200×1800 TSR, gate ≤ 15.0 ms)* | **120 FPS Mode** *(963×542 → 2240×1260 TSR, 1 CSM/frame, gate ≤ 7.5 ms)* | **6 s VSync Drive** *(p99 ≤ 17.5 ms, late ≤ 0.5%)* | **Main-Thread CPU p99** |
|---|---:|---:|---:|---:|
| **Downtown Sunset Rain (`city_rain`)** | **14.07 ms** *(71 FPS headroom)* | **6.78 ms** *(147 FPS)* | **60.0 FPS · 0 / 361 late** *(3/3 PASS)* | **3.3 ms** |
| **Downtown Night Rain (`city_night`)** | **14.23 ms** *(70 FPS headroom)* | **7.16 ms** *(140 FPS)* | **59.7–60.0 FPS · 0–2 / 361 late** *(2/3 PASS)* | **3.5 ms** |
| **Alpine Forest Dynamic Weather (`alpine`)** | **13.42 ms** *(75 FPS headroom)* | **6.79 ms** *(147 FPS)* | **60.0 FPS · 0 / 361 late** *(2/2 PASS)* | **2.9 ms** |

Measured on 2026-12-31. Each cell shows the slowest result of its runs. Two of three drives must pass; one alpine drive was not measured. Alpine was measured on its own: at the end of a 2.5-minute run through all three scenes it rose to 15.27 ms / 7.62 ms and missed the gates.

With the unified TBDR blended pass, lossless `hdrTex` compression, `depth16unorm` CSM, and optional `shader-f16` / `rg11b10ufloat` / `subgroups` optimizations (measured on 2027-01-02 on Apple M1 Pro at `3200×1800` Retina, `adaptiveDRS: false`), static-frame GPU time dropped further to **`9.65 ms` (`city_rain`) / `9.47 ms` (`city_night`) / `12.30 ms` (`alpine`)** on the default `high` preset (`-14%` to `-28%` pass time, `37.6–42.4 dB` PSNR) and **`23.49 / 23.01 / 30.67 ms`** on native `3200×1800` `ultra`.

```bash
npm run racing   # Launches Nano Horizon at http://127.0.0.1:4173/racing
```

- **Drive:** `W A S D` / Arrows · **Drift:** `Space` · **Nitro N2O:** `Shift` · **Swap Supercar (`4` cars):** `G` · **14-Checkpoint Grand Tour:** `E` · **Time of Day (Sunset / Neon Night / Noon):** `T` · **Camera (Chase / Hood / Orbit / Cinema / Cockpit):** `C` · **Get Out / Get In:** `F` · **On Foot:** `W A S D`, `Shift` to run, `C` for first or third person · **Horn:** `H` · **Audio:** `M` · **Neural Enrich (Classic / L5 / Split / Fast):** `N` · **VisEnrich A/B:** `V` / `B` · **Live GPU Profiler:** `F1`

---

## Running the Live Interactive Benchmark Locally

```bash
git clone https://github.com/IamSoPrada/nano3d.git
cd nano3d
npm install
npm run build
npm test              # 6 deterministic unit, fidelity, Bone-AABB, physics/anim, and regression suites
npm run typecheck     # Strict TypeScript check on types/*.d.ts (without skipLibCheck)
npm run bench:cpu     # Standalone V8 CPU benchmark (Nano3D vs Three.js OOP Mesh & InstancedMesh)
npm run test:compress # Real Chrome WebGPU hardware-decoded PSNR audit (BC3, BC1, ETC2)
npm run test:chrome   # Real Chrome WebGPU head-to-head benchmark (2k / 5k / 10k / 50k vs Three.js)
npm run dev           # Benchmark playground: http://127.0.0.1:4173/demo
npm run racing        # Open-World 3D Racing Game: http://127.0.0.1:4173/racing
```

---

## Browser & Hardware Support

- **WebGPU 1.0**: Chrome 113+, Edge 113+, Safari 26+ (macOS / iOS), Firefox Nightly.
- **Zero optional feature requirements**: Core uses `firstInstance = 0` on all `drawIndirect` calls (no `indirect-first-instance` dependency). Optional extensions (`texture-compression-bc`, `texture-compression-etc2`, `timestamp-query`, `shader-f16`, `rg11b10ufloat-renderable`, `subgroups`) are auto-detected and degrade gracefully to WebGPU 1.0 Core when absent.

## License

**[MIT](./LICENSE)** © 2026 [Tarasevich Rustem](https://github.com/IamSoPrada).

You may use, change and distribute the engine for free, in commercial projects too, as long as you keep the copyright and license notice. Third-party models, textures, sounds and fonts keep their own licenses, listed in [THIRD_PARTY.md](./THIRD_PARTY.md).
