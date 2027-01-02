# Nano3D API Reference

Full TypeScript declarations ship in [`types/index.d.ts`](../types/index.d.ts) and [`types/modules.d.ts`](../types/modules.d.ts) with automatic IDE autocomplete across all subpath exports.

---

## Core Engine (`@iamsopradayou/nano3d`)

### `createEngine(canvas, options?) → Promise<Nano3D>`

Initializes WebGPU device, Visibility Buffer, Reverse-Z Hi-Z pyramid, `SceneSoA`, `Camera`, and `Input`.

| Option | Default | Description |
|---|---:|---|
| `maxEntities` | `16384` | Maximum concurrent entities in `SceneSoA` (use `65536` for 50k+ worlds) |
| `maxBones` | `32768` | Total bone matrix slots across all active skinned rigs (recycled on `despawn`) |
| `maxClustersPerFrame` | `262144` | GPU cluster queue capacity (minimum `1024`; partitioned proportionally across Phase-1/Phase-2 opaque & alpha-mask queues) |
| `texSize` | `512` | Uniform `texture_2d_array` resolution (`256`, `512`, `1024`, `2048`) |
| `maxTexLayers` | `64` | Texture array layer capacity |
| `renderScale` | `1.0` | Dynamic Resolution Scale (viewport-scaled with zero texture reallocation via `renderer.setRenderScale(s)`, floored by `minRenderPixels` default `960×540`) |
| `lodErrorPx` | `2.0` | Max screen-space geometric error in pixels for GPU Cluster-LOD switching |
| `enableInput` | `true` | Attach built-in keyboard + mouse orbit/pan + wheel/trackpad pinch/touch `Input` |
| `camera` | `{ mode: 'orbit' }` | Initial `CameraOptions` (`fov`, `near`, `far`, `mode: 'orbit'|'fps'`, `position`, `target`, `yaw`, `pitch`, `distance`, `moveSpeed`) |

### `Nano3D` Methods

- `await engine.use(plugin)` — Initializes and attaches any plugin (`GPUBlockCompressor`, `CSMPlugin`, `ImpostorPlugin`, `TransparentPlugin`, `ParticlePlugin`, `GIPlugin`, `PostFXPlugin`, `InspectorPlugin`).
- `await engine.loadAsset(urlOrArrayBuffer)` — Decodes `.n3d` natively via `DecompressionStream('gzip')` + `createImageBitmap(AVIF)` and uploads meshes, materials, and textures to GPU. Returns `{ meshIds, meshByName, materialIds, texLayers, skins, animations, nodes, meshes }`.
- `engine.unloadAsset(asset) → boolean` — Despawns entities referencing `asset`, recycles its texture layers, material slots, and baked impostor slots (preserving custom `registerMesh` meshes and remaining assets' impostors), and compacts GPU Mega-Buffers cleanly.
- `engine.spawn(meshId, opts?) → entityId` — Spawns static or skinned entity (`{ position, rotation, euler, scale, material, visible, castShadow, noMotionBlur, skin, animation }`), returning a generational entity handle (`scene.setNoMotionBlur(id, bool)` toggles per-entity motion-blur exclusion, e.g. for player vehicles; `renderer.setMaterialClearcoat(matId, clearcoat)` sets `0..1` physical automotive clearcoat specular + `normalTex` SSR reflectivity weight without bounding boxes; `renderer.setEnvironmentProbes(cubeArrayTex, envUbo)` binds an optional `texture_cube_array<f32>` + corridor-box uniform buffer for local specular/clearcoat & mip-7 diffuse irradiance reflections).
- `engine.spawnAssetNodes(asset, rootOffsetOrOptions?) → AssetNodeGroup` — Spawns all scene nodes defined inside an `.n3d` asset, resolving the full glTF parent-child hierarchy (including mirrored/negative-scale parents, multi-skin characters, and rigid node animations). Accepts `[x, y, z]` or `{ position, rotation, euler, scale }` and returns an `entityId[]` array augmented with `.setPosition(x, y, z)`, `.setRotationEuler(rx, ry, rz)`, `.setRotationQuat(x, y, z, w)`, `.setScale(x, y?, z?)`, `.rig`, and `.rigs` (also accepted directly by `scene.setPosition(group, ...)` / `setRotation*` / `setScale`, while per-entity `scene.setPosition(nodeEntityId, ...)` updates that node's local transform without being overwritten by animations). Edits of single entities are kept when the whole group moves. Edits made while the group or a parent node has zero scale are dropped.
- `engine.addPointLight(position, color, intensity, radius) → lightId` — Adds dynamic point light (up to 64 active lights, recycling freed handles).
- `engine.removePointLight(lightId) → boolean` / `engine.clearPointLights()` — Removes one or all point lights and recycles their slots.
- `engine.onUpdate(fn: (dt, elapsedSec) => void)` — Registers per-frame gameplay callback before animations (returns unsubscribe function).
- `engine.onPostAnimate(fn: (dt, elapsedSec) => void)` — Registers post-animation callback for CPU IK / look-at / ragdoll overrides (`setBoneRotation` / `setBonePosition`) that automatically re-evaluate dirty rigs before rendering.
- `engine.onDeviceLost(fn: (info) => void)` — Registers callback invoked if the WebGPU device is lost unexpectedly (not triggered by intentional `engine.dispose()`).
- `engine.onDisplayHz(fn: (hz) => void)` — Measures live `requestAnimationFrame` refresh rate (`engine.displayHz`, e.g. `60` vs `120` Hz) while pacing `engine.start()` cleanly to `engine.maxFps` (default `60`, skipping every other rAF tick evenly on `120 Hz` ProMotion screens to eliminate `8 ms / 16 ms` judder).
- `engine.start()` / `engine.stop()` / `engine.step(dt)` / `engine.getStats()` / `engine.dispose()`.
- `engine.resize(cssWidth?, cssHeight?)` — Fits the drawing buffer to the displayed canvas size (called once at engine start; call it again when the window or the canvas layout changes). A canvas without CSS size keeps its original size (its `width` × `height` attributes, or the size you pass here) at any `devicePixelRatio`. The engine declares that size with inline `contain: size`, `contain-intrinsic-size`, and `aspect-ratio`, so any CSS size takes over while it is set, and the original size returns when it is removed.

### `SceneSoA` — Zero-GC Entities & Skinned Animation

- **Transforms & Lifecycles:** `setPosition(id, x, y, z)`, `setRotationEuler(id, rx, ry, rz)`, `setRotationQuat(id, x, y, z, w)`, `setScale(id, x, y?, z?)`, `setVisible(id, vis)`, `isAlive(id)`, `despawn(id) → boolean` (generational handles — safe against double-despawn and stale handles; recycles both entity slot and bone-matrix slice!).
- **Animation Crossfade:** `scene.playAnimation(rig, clip, { fade: 0.25, speed: 1, loop: true })`.
- **Upper/Lower Body Masking:** `scene.playOverlay(rig, aimClip, new Set([4, 5, 6, 7]), { weight: 0.85 })`. A new overlay replaces the old one; joints outside the new mask return to the base clip or rest pose.
- **Frame Events:** `scene.onAnimEvent(rig, 'march', 0.5, (rig) => audio.playSynth('step'))`.
- **Direct Bone Override (IK / Look-At / Ragdoll):** `scene.setBoneRotation(rig, jointIdx, qx, qy, qz, qw)`, `scene.setBonePosition(rig, jointIdx, x, y, z)` (call inside `engine.onPostAnimate(...)` to layer over animations). On a joint that no playing clip or overlay drives, one call is enough: the value stays through crossfades and overlays until you set another one. `rig.restPos` and `rig.restRot` never change, so you can compute an override from them every frame.

### Debug Modes (`engine.renderer.debugMode`)

- `0` — Full PBR (+ GI + PostFX)
- `1` — Cluster ID colors
- `2` — World-space Normals
- `3` — CSM Shadow Cascade tint (Red = Near, Green = Mid, Blue = Far)
- `4` — Nanite-lite LOD & Impostor Heatmap (Green = LOD 0, Yellow = LOD 1, Orange = LOD 2, Magenta = Octahedral Impostors)
- `5` — Pure Real-Time GI Indirect Radiance (`GI Only`, requires `GIPlugin`)

---

## Tree-Shakeable Modules

### `GPUBlockCompressor` (`@iamsopradayou/nano3d/compress`)
Attach **before** `loadAsset()` to compress incoming AVIF textures on GPU into hardware VRAM formats (4×–8× less VRAM, 0 B WASM):
```js
import { GPUBlockCompressor } from '@iamsopradayou/nano3d/compress';
await engine.use(new GPUBlockCompressor({ format: 'auto' })); // 'auto' | 'bc3' | 'etc2' | 'bc1'
```

### `CSMPlugin` (`@iamsopradayou/nano3d/csm`)
3-Cascade texel-snapped `depth16unorm` directional shadows (`texture_depth_2d_array`, `2×` less VRAM & bandwidth than `depth32float`) with cascade-adaptive rotated Vogel-disk PCF (`8/4/2` taps) and interleaved far-cascade caching (`0+1, 0+2, 0+1, 0`, `cacheFarCascades: true` by default; call `csm.invalidate()` to force an immediate 3-cascade refresh, also triggered automatically on teleports, sun changes, and canvas resizes):
```js
import { CSMPlugin } from '@iamsopradayou/nano3d/csm';
const csm = await engine.use(new CSMPlugin({ mapSize: 1536, splits: [20, 72, 220], cacheFarCascades: true }));
```

### `ImpostorPlugin` (`@iamsopradayou/nano3d/impostor`)
GPU-baked 8×8 (64-angle) Hemi-Octahedral 3D Impostors with seamless handoff from Cluster-LOD 2:
```js
import { ImpostorPlugin } from '@iamsopradayou/nano3d/impostor';
const impostors = await engine.use(new ImpostorPlugin({ grid: 8, atlasSize: 1024, maxSlots: 8 }));
const pack = await engine.loadAsset('/world.n3d');
impostors.bakeMesh(pack.meshByName.pine_tree, { switchDist: 85, detail: 2 });
// impostors.freeMesh(pack.meshByName.pine_tree) recycles the atlas slot (also called automatically by engine.unloadAsset)
```
`detail: 2` doubles the pixels per side of every baked view. Use it for trees that switch close to the camera. It takes 4 neighbouring atlas slots instead of 1, so raise `maxSlots` to match: a slot of a 1024 px atlas takes about 12 MB of VRAM.

### `TransparentPlugin` (`@iamsopradayou/nano3d/transparent`)
Weighted Blended OIT (McGuire & Bavoil) for `alphaMode === 2` materials (glass, shields, water, skinned holograms):
```js
import { TransparentPlugin } from '@iamsopradayou/nano3d/transparent';
await engine.use(new TransparentPlugin({ maxClusters: 32768 }));
```
With `EnvironmentPlugin` active, a transparent material with a clearcoat above `0` also mirrors the environment, for example a windscreen.

### `ParticlePlugin` (`@iamsopradayou/nano3d/particles`)
100% GPU Compute FPS-independent particle simulation & linear view-space soft Reverse-Z depth-faded HDR billboards:
```js
import { ParticlePlugin } from '@iamsopradayou/nano3d/particles';
const particles = await engine.use(new ParticlePlugin({ maxParticles: 65536, floorY: null, softDistance: 0.4 }));
const em = particles.addEmitter({ position: [0, 1, 0], velocity: [0, 3, 0], colorStart: [3, 1.4, 0.3, 0.9], colorEnd: [1, 0.2, 0, 0] });
particles.burst([4, 1.5, -2], 1500, [3.2, 1.2, 0.3], 8.5);
// particles.removeEmitter(em) / particles.clearEmitters()
```

### `GIPlugin` (`@iamsopradayou/nano3d/gi`)
Real-Time 32-bit Visibility-Bitmask Multi-Bounce SSGI + 2-Pass À-Trous Denoiser (use alongside `PostFXPlugin`). Call `gi.setFastMode(true)` for quarter-resolution 24-step HiDPI/Retina mode (8× faster):
```js
import { GIPlugin } from '@iamsopradayou/nano3d/gi';
const gi = await engine.use(new GIPlugin({ radius: 11.5, intensity: 0.95, multiBounce: 0.5, fastMode: false }));
```
With `beforeBlend: true` the bounce light is added before water, fog, glass and smoke instead of after them. It then shares their render pass, which is faster on tile-based GPUs, but particles and OIT surfaces stop bouncing light. Default: `false`.

**Custom draw passes, in frame order:**

| Hook | Use it for |
| :--- | :--- |
| `onBeforeOpaque(enc, scene, camera, dt)` | Compute that needs only the mesh depth |
| `onOpaque(enc, targetView, depthTex, scene, camera, dt)` | Opaque draws, and anything that writes depth or normals |
| `onBeforeBlend(enc, targetView, depthTex, scene, camera, dt)` | Compute that reads the final depth and normals |
| `onAfterOpaque(enc, targetView, depthTex, scene, camera, dt)` | Blended draws |
| `onAfterAO(enc, aoTex)` | Compute that edits the half-resolution AO of `PostFXPlugin` (r = AO, g = contact shadow) |

The renderer merges consecutive render passes when they use the same attachment views and load what the previous one stored. Any compute pass or copy in between ends the merge. Pass the `targetView` argument, `engine.renderer.depthView` and `engine.renderer.normalView` themselves: a view from your own `createView()` call never merges. All built-in blended plugins attach `{ view: engine.renderer.depthView, depthReadOnly: true }` so custom `onAfterOpaque` passes with the same read-only depth attachment merge into one single blended pass on tile-based GPUs. A plugin that writes depth or normals in `onAfterOpaque` still draws, but SSR and volumetrics have already read both by then, so move it to `onOpaque`.

**Optional hardware features:** `WebGPURenderer` auto-detects `shader-f16` (`renderer.supportsF16`, helper `renderer.f16Header()`), `rg11b10ufloat-renderable` (`renderer.supportsRG11B10Render`), and `subgroups` (`renderer.supportsSubgroups`), falling back transparently to WebGPU 1.0 Core when absent. `renderer.hdrTex` intentionally omits `STORAGE_BINDING` so tile-based GPUs (such as Apple Silicon) keep hardware lossless framebuffer compression active.

**Alpha of the color target:** in HDR mode (`engine.renderer.hdrMode`) the alpha channel of the color target holds the diffuse albedo luminance of the visible surface, and `GIPlugin` multiplies the bounce light by it. An opaque pass must write `dot(albedo, vec3f(0.2126, 0.7152, 0.0722)) * (1.0 - metallic)` to alpha; with `1.0` the surface receives bounce light as if it were white. A blended pass must keep the existing value: `alpha: { srcFactor: 'zero', dstFactor: 'one' }`. A blended pass that hides the surface, such as fog or water, may reduce it instead: `alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha' }`.

### `TAAPlugin` (`@iamsopradayou/nano3d/taa`)
16-phase Halton(2, 3) Temporal Anti-Aliasing & Temporal Super-Resolution Upscaler (`internal -> full canvas` resolution, `rg11b10ufloat` history when supported + `f16` resolve) with per-entity motion vectors (`visTex` + `prevInstanceBuf` guarded by `meshDepthTex`), 5-tap bicubic Catmull-Rom history sampling, 5-tap Cross Karis-weighted YCoCg variance clamping, and optional fused 8-tap velocity motion blur (`motionBlur: 0..1`, automatically excluding `noMotionBlur: true` entities without touching TAA history):
```js
import { TAAPlugin } from '@iamsopradayou/nano3d/taa';
const taa = await engine.use(new TAAPlugin({ historyWeight: 0.92, motionBlur: 0.65 }));
// taa.resetHistory() forces an immediate history flush (also triggered automatically on teleports, camera cuts, sun changes, and resizes)
```

### `ClusteredLightsPlugin` (`@iamsopradayou/nano3d/clustered-lights`)
`16×9×24` logarithmic 3D froxel clustered lighting supporting `1,000+` dynamic point & cone spotlights in a single packed WebGPU 1.0 storage buffer (preserving `engine.addPointLight(...)` indices and degrading seamlessly to the 64-light UBO path when disabled):
```js
import { ClusteredLightsPlugin } from '@iamsopradayou/nano3d/clustered-lights';
const clustered = await engine.use(new ClusteredLightsPlugin({ maxLights: 2048 }));
// Downward streetlamp cone spotlight (outerCos=0.30, innerCos=0.86):
engine.addPointLight([10, 8.85, -20], [1.0, 0.68, 0.36], 950, 46, {
  dir: [0, -1, 0], innerCos: 0.86, outerCos: 0.30, softBias: 4.0,
});
```

### `SSRPlugin` (`@iamsopradayou/nano3d/ssr`)
Tile-culled (`8×8` compute + `drawIndirect`) screen-space reflections reading `renderer.normalTex` (`requiresNormals: true`) and reprojected previous-frame linear HDR (`TAAPlugin.outputTex`), with 28-step geometric ray marching (`×1.21` up to `9 m`), radiance clamped `<= 14.0`, smooth screen-edge fade to analytical sky, complete pass skip when dry, and RGB-only `writeMask` preserving HDR alpha for `GIPlugin`:
```js
import { SSRPlugin } from '@iamsopradayou/nano3d/ssr';
const ssr = await engine.use(new SSRPlugin({ maxSteps: 28, maxRadiance: 14.0, wetness: 1.0 }));
ssr.wetness = 0.0; // dry weather: skips SSR compute & indirect draw passes completely
```

### `VolumetricsPlugin` (`@iamsopradayou/nano3d/volumetrics`)
Quarter-resolution (`1/4` viewport) volumetric height fog (`16` steps, 3-cascade CSM sun shafts + headlight scatter), closed-form analytic streetlamp airlight halos (`0` ray steps), and `420–980 m` 3D Worley-FBM clouds (`24 + 3` steps) with depth-aware bilateral upsampling before transparency and TAA:
```js
import { VolumetricsPlugin } from '@iamsopradayou/nano3d/volumetrics';
const volumetrics = await engine.use(new VolumetricsPlugin({
  fogDensity: 0.0020, sunShaftStrength: 1.55, cloudCoverage: 0.44, maxHaloLights: 32,
}));
```

### `EnvironmentPlugin` (`@iamsopradayou/nano3d/environment`)
Unified world sky & local reflection/irradiance cubemap array (`Layer 0` = pure sky + ground bounce without solar/lunar disc or stars, `ambientIntensity` baked once; `Layers 1..N` = box-projected local probes; mips `0..M-2` = GGX specular by roughness, mip `M-1` = cosine-weighted diffuse irradiance `E(N) / π`), with optional 2-bounce 3D L1-SH light grid (`bakeLightGrid`) and `512×512×4` shadowed spotlights (`spotShadowsMode: 'ultra'`):
```js
import { EnvironmentPlugin } from '@iamsopradayou/nano3d/environment';
const env = await engine.use(new EnvironmentPlugin({
  probeSize: 64, // 64^2 x 6 mips (~10.25 MB for 1+40 cubemaps) or 128^2 x 7 mips (~41 MB, sharp reflections in car paint)
  probes: [{ p: [0, 3.5, 276], t: [1, 0] }],
  getAnchor: () => [player.x, player.y + 0.8, player.z],
}));
await env.bakeAll(); // startup bake; env.rebakeTimeOfDay() updates Layer 0 + nearest probes immediately
```

### `PostFXPlugin` (`@iamsopradayou/nano3d/postfx`)
Half-res Reverse-Z GTAO + 5-step Screen-Space Contact Shadows + 4-level Dual-Kawase HDR Bloom + AgX Punchy / ACES + FXAA (`postfx.setFastMode(true)` switches GTAO & contact shadows to fast HiDPI mode):
```js
import { PostFXPlugin } from '@iamsopradayou/nano3d/postfx';
await engine.use(new PostFXPlugin({ gtao: true, contactShadows: true, bloom: true, bloomIntensity: 0.32, tonemap: 'agx', fxaa: true }));
```

### `QualityPlugin` (`@iamsopradayou/nano3d/quality`)
Pixel-budget smart presets (`'performance'` `<= 1280×720` with TAA + ClusteredLights and SSR/Volumetrics/MotionBlur disabled; `'balanced'` `~1600×900` with all effects at budget steps; `'high'` / `'auto'` the same `~1600×900` with the full steps and mesh detail of `'ultra'`, rebuilt to the whole canvas by TAA; `'ultra'` native `1.0` with full steps, all floored at `960×540`) + hitch-free 5-rung proactive Adaptive Quality & DRS ladder (`SSR steps -> SSR resolution -> active lamp count -> fog/cloud steps -> internal resolution` above `14.5 ms` GPU, restoring internal resolution first below `12.0 ms` after `2.5 s` staggered onto cascade-0-only frames):
```js
import { QualityPlugin } from '@iamsopradayou/nano3d/quality';
const quality = await engine.use(new QualityPlugin({
  preset: 'auto',      // same as 'high': ~1600x900 internal pixels across both 1x and Retina/4K displays
  adaptiveDRS: true,   // proactive zero-hitch viewport scaling to hold 60 FPS
  targetFps: 60,
}));
quality.setPreset('ultra'); // live switch back to 100% native res + full-res GI/GTAO
// Opt-in 120 FPS mode (when engine.displayHz >= 110): caps canvas to 2240x1260, targets 960x540 internal TSR,
// switches CSMPlugin to 1 cascade/frame in peak & average, and scales GPU step-down/up gates to 7.25 / 6.0 ms:
quality.setTargetFps(120);
```

### `SpatialWorld`, `CapsuleController`, `syncRigidBodiesToSoA` (`@iamsopradayou/nano3d/physics`)
Zero-WASM 3D collision & character controller + zero-alloc Rapier/Jolt sync bridge:
```js
import { SpatialWorld, CapsuleController, syncRigidBodiesToSoA } from '@iamsopradayou/nano3d/physics';
const world = new SpatialWorld(4.0);
world.upsertAABB(1, 0, 1, -10, 2, 1, 2);
const player = new CapsuleController(world, { position: [0, 0, 0], stepHeight: 0.45, groundHeightFn: (x, z) => 0 });
engine.onUpdate((dt) => player.step(dt, wishX, wishZ, jumpPressed));
```

### `Audio3D` (`@iamsopradayou/nano3d/audio`)
WebAudio HRTF spatial panner + procedural synth SFX:
```js
import { Audio3D } from '@iamsopradayou/nano3d/audio';
const audio = new Audio3D();
await audio.loadClip('engine', '/sfx/engine.ogg');
audio.setListener(engine.camera);
audio.play('engine', [0, 1, 0], { loop: true, volume: 0.6 });
audio.playSynth('explosion', [5, 2, -4], 0.5);
```

### `NeuralEnrichPlugin` (`@iamsopradayou/nano3d/neural-enrich` — Opt-In)
Zero-WASM WebGPU 1.0 micro-neural post-opaque enricher (`log1p(HDR)` → `1/4-res Micro-U-Net` + `Global Scene Mood` → `4-tap JBU` → fused `28→20→6` register MLP, peak-channel emissive bypass, `1-frame-in / 1-frame-out`). Ships with universal `56.5 KB` `fp16` weights (`presets/neural-enrich/l5-default.{bin,json}`) trained across 4 domains. Full guide and benchmarks: [`docs/NEURAL_ENRICH.md`](./NEURAL_ENRICH.md).
```js
import { NeuralEnrichPlugin } from '@iamsopradayou/nano3d/neural-enrich';
const neural = await engine.use(new NeuralEnrichPlugin({
  enabled: true,        // default: false (0 GPU work when disabled)
  structure: 1.0,       // multiplicative AO/contact shading (0..2)
  tone: 1.0,            // additive GI/SSS/tone residual (0..2)
  emissiveBypass: 1.6,  // peak-channel emissive bypass threshold
  splitPos: -1,         // -1 = full ON, 0..1 = live A/B split-screen divider
}));
neural.setMaterialMask(glassMatId, 0.0);
```
Companion opt-in subpaths: `@iamsopradayou/nano3d/neural-enrich-v2` (compact `~10.8 KB` DW-Sep alternative, custom weights required) and `@iamsopradayou/nano3d/vis-enrich` (zero-weight analytical enhancer baseline).

### `InspectorPlugin` (`@iamsopradayou/nano3d/inspector` — Dev-Only)
Live `F1` WebGPU Hardware Profiler (`timestamp-query` per-pass breakdown), VRAM accounting, Live Lighting/FX/LOD sliders with 1-click JS config export, and `Alt+Click` entity picker (`0 B` in prod when imported behind `if (DEV)`):
```js
const { InspectorPlugin } = await import('@iamsopradayou/nano3d/inspector');
await engine.use(new InspectorPlugin({ open: false, hotkey: 'F1' }));
```

### Shared WGSL and Math (`@iamsopradayou/nano3d/modern`)
A game can write its own plugin that shades like the engine. The Modern Pack exports `WGSL_OCT_NORMAL`, `WGSL_CLUSTER_LIGHTS`, `WGSL_ENV_CUBE`, `WGSL_LIGHTING` (it already contains the cluster and cubemap parts), `mat4FromTRS` and `quatFromEulerYXZ`:
```js
import { WGSL_LIGHTING, WGSL_OCT_NORMAL, mat4FromTRS, quatFromEulerYXZ } from '@iamsopradayou/nano3d/modern';
const shader = `${WGSL_OCT_NORMAL}${WGSL_LIGHTING} /* your bindings and entry points */`;
```
The minified `dist/nano3d-modern.min.js` has the same exports.
