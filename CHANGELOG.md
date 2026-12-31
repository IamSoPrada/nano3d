# Changelog

All notable changes to **Nano3D** (`@iamsopradayou/nano3d`) are documented in this file.

> **License:** Proprietary Commercial License (All Rights Reserved) © 2026 Tarasevich Rustem. See [LICENSE](./LICENSE).

## [Unreleased]

### Added
- **Architectural Glass & Wider Reflections (`src/engine/shaders.wgsl.js`, `src/modules/ssr.js`, `+0.10 KB` gzip Core -> `30.33 KB`, `+0.19 KB` Modern Pack -> `88.90 KB`):** A material clearcoat above `1.0` now means architectural glass: reflectance at normal incidence rises from `0.045` at `1.0` to `0.28` at `2.0`. Screen-space reflections also reach coated surfaces away from the player's car. Gain: shop windows in Nano Horizon reflect the street instead of looking flat. Known limit: the player's own car is not mirrored in them.
- **Recorded Engine Sounds for All Four Cars (`examples/open-world-racing/audio-engine.js`, `examples/open-world-racing/build-car-audio.mjs`, `examples/open-world-racing/assets/audio/cars/`):** Idle, mid and high loops plus an exhaust pop per car, cut from recordings of these makes and cross-faded by RPM. Authors and licences are listed in `THIRD_PARTY.md`.
- **Cloth Awnings (`examples/open-world-racing/awning-cloth.js`):** Striped awnings on the hotel and the corner shops move in wind gusts and in the wake of the player's car. They do not cast shadows yet.
- **CC0 Street Furniture, Facades & Three-Segment Grass (`examples/open-world-racing/build-urban-props.mjs`, `examples/open-world-racing/build-arch-buildings.mjs`, `examples/open-world-racing/grass-field.js`):** Street furniture and facade textures come from Poly Haven, grass blades have three segments.

### Removed
- **Ramps (`examples/open-world-racing/world-data.mjs`):** The ramps on the road are gone.

### Fixed
- **Freeze on the First Throttle Press (`examples/open-world-racing/audio-engine.js`):** Engine sounds were marked as loaded before they had been decoded. Decoding now runs once and is guarded against re-entry.
- **Bridge Stay Cables (`examples/open-world-racing/build-assets.mjs`, `examples/open-world-racing/assets/horizon_world.n3d`):** The cables of the coastal bridge towers were built from upright bars and looked like planks hanging in the air. Each cable is now one slanted bar from the tower to a concrete anchor block in the ground.

## [1.2.0] - 2026-12-31

### Added
- **`EnvironmentPlugin`, Unified World Sky & Shared `WGSL_LIGHTING`, 2-Bounce 3D L1-SH Light Grid, Shadowed Headlights/Streetlamps & Off-Road Wheel Dust Fix (`@iamsopradayou/nano3d/environment`, `src/modules/environment.js`, `src/engine/renderer.js`, `src/engine/shaders.wgsl.js`, `src/modules/impostor.js`, `src/modules/ssr.js`, `src/modules/gi.js`, `src/modules/transparent.js`, `src/modules/quality.js`, `examples/open-world-racing/*`, `+1.33 KB` gzip Core -> `30.22 KB`, `+15.20 KB` Modern Pack -> `88.72 KB`):** Added `EnvironmentPlugin` (`11.56 KB` standalone gzip) and `renderer.setEnvironment(...)` unifying all world diffuse & specular lighting into a single `1 + N` `rgba16float` cubemap array (`Layer 0` pure procedural sky + lower-hemisphere ground bounce baked from `getSkyShaderWGSL()` without solar/lunar disc or stars and with `ambientIntensity` baked once; `Layers 1..40` box-projected road probes at default `64×64` 6-mip = `10.25 MB` VRAM vs `41.00 MB` at `128×128` 7-mip, `-30.75 MB / 4.0×` VRAM savings, `1.17 s` startup bake, `~95 ms` synchronous `224×126` time-of-day switch, `< 0.15 ms` 1-step/frame gradual weather sky update, and `renderer.offscreenCapture` isolation so probe bakes never touch the swapchain or corrupt `instanceBuf`, `Hi-Z`, or `TAA` reprojection matrices across automatic weather cycles). Extracted single shared `WGSL_LIGHTING` (GGX BRDF, clearcoat, CSM PCF shadows, clustered/point lights, spotlight shadows, and strict partition-of-unity `SSR -> road probes -> Layer 0` specular & `3D SH grid -> road probes -> Layer 0` diffuse with legacy fallback) across Core, `ImpostorPlugin`, `TerrainRoadPlugin`, `GrassFieldPlugin`, `SSRPlugin`, and `OceanWaterPlugin`, verified via GPU HDR pixel-readback parity (`Core ↔ Road <= 1.5%`, `Core ↔ Impostor <= 5.0%`). Added Stage 3 2-bounce 3D L1-SH Light Grid (`bakeLightGrid`, `13×3×13 = 507` points = `12.17 KB` VRAM on a `96×96 m` Downtown block with interior/underground dilation, `12 m` border fade, and `GIPlugin` block attenuation), Stage 4 `512×512×4` `depth32float` spotlight shadow array (`2` dynamic player headlights + `2` LRU-cached static streetlamps with dynamic vehicle overlay and `0.35 s` click-free fade, enabled in `ultra` at `+1.26–1.43 ms` and measured in `balanced` at `+0.79–1.90 ms`), camera-corridor & taillight-lit off-road sand/dirt wheel wakes in `RoadFxPlugin`, and Reverse-Z OIT glass depth bias (`+3e-5 * w`) eliminating coplanar curved window z-fighting (`13.01 ms` `city_rain`, `12.90–13.13 ms` `city_night`, `14.70 ms` `alpine` at `1600×900 -> 3200×1800` 60 FPS and `6.52 / 6.23 / 7.43 ms` in 120 FPS mode on Apple M1 Pro, `9/9` VSync drives at `60.0 FPS` with `0/361` late frames).
- **Box-Projected Cubemap Environment Probe Hook, Telephoto Impostor Lens Compensation, Hybrid Motion Blur & Nano Horizon Cinematic Realism (`src/engine/renderer.js`, `src/engine/shaders.wgsl.js`, `src/modules/taa.js`, `src/modules/ssr.js`, `src/modules/impostor.js`, `src/modules/quality.js`, `examples/open-world-racing/*`, `+0.56 KB` gzip Core -> `28.89 KB`, `+0.78 KB` Modern Pack -> `73.52 KB`):** Added `renderer.setEnvironmentProbes(cubeArrayTex, envUbo)` with box-projected specular/clearcoat & mip-7 diffuse irradiance cubemap-array lookup in `SHADER_CORE` (eliminating pink/lilac analytical SSR sky wash-out on automotive clearcoat in rain while keeping zero-probe scenes unchanged), focal-length-scaled impostor switch distances (`clamp(projFocalY / 2.42, 1.0, 1.42)`) across `SHADER_CORE` and `ImpostorPlugin` so telephoto lenses (`< 45°` vertical FOV) preserve crisp 3D silhouettes, high-speed current-frame HDR + reused AO + per-tap vehicle-mask sampling in `TAAPlugin` motion blur (preventing double-drawn camera-locked highlights and car-silhouette bleed), deterministic `degradeLevel = 0` reset in `QualityPlugin.setAdaptiveDRS(false)`, and full Nano Horizon cinematic upgrade (`ChaseCamera` `39–51°` telephoto rig, `0.0 cm` 4-wheel road grounding, 62-material calibration across all 4 garage cars + traffic fleet + day/night building windows, 40 road-anchored `128²×8` GGX cubemap probes baked at `512×288` in `~0.4 s`, 2.5 cm stochastic scanned asphalt, fused single-pass `CarOcclusionPlugin` + zero-GC `RoadFxPlugin` tyre marks/sun-lit smoke/rain spray/twin exhaust flames/sparks, live backlit `TitleIntro` fly-in, and 4-angle `CinematicDirector`; `12.47 ms` in `city_rain`, `12.84 ms` in `city_night`, and `14.62 ms` in `alpine` at `1600×900 -> 3200×1800` 60 FPS and `6.30 / 6.50 / 7.36 ms` in 120 FPS mode on Apple M1 Pro, `9/9` VSync drives at `60.0 FPS` with `0/361` late frames and `CPU p99 1.0–1.4 ms`).
- **120 FPS Mode, Peak-1-Cascade CSM Schedule & 120 Hz Even Frame-Pacing (`src/engine/index.js`, `src/modules/csm.js`, `src/modules/quality.js`, `examples/open-world-racing/game.js`, `+0.23 KB` gzip Core -> `28.33 KB`, `+0.64 KB` Modern Pack -> `72.74 KB`):** Added live `requestAnimationFrame` refresh-rate measurement (`engine.displayHz` / `engine.onDisplayHz`) with even 2:1 frame-pacing on `120 Hz` displays in default `60 FPS` mode (eliminating `8 ms / 16 ms` judder), opt-in `QualityPlugin.setTargetFps(120)` (offered in UI only when `displayHz >= 110`) capping output canvas to `2240×1260` (`engine.maxCanvasPixels`) with `~960×540` internal TSR and automatically rescaled `7.25 / 6.0 ms` GPU thresholds, and `CSMPlugin.maxCascadesPerFrame = 1` 6-frame shadow schedule (`0, 1, 0, 0, 2, 0`) guaranteeing strictly `1` shadow cascade/frame in both peak and average (`6.06 ms / 165 FPS` in `city_night` and `6.95 ms / 144 FPS` in `alpine` with all effects active in rain on Apple M1 Pro).
- **Material Clearcoat, 8-Tap Velocity Motion Blur, 5-Rung Quality Ladder & Pipeline Warmup (`src/engine/renderer.js`, `src/engine/shaders.wgsl.js`, `src/engine/scene-soa.js`, `src/modules/taa.js`, `src/modules/ssr.js`, `src/modules/gi.js`, `src/modules/quality.js`, `examples/open-world-racing/game.js`, `+0.36 KB` gzip Core -> `28.10 KB`, `+1.47 KB` Modern Pack -> `72.10 KB`):** Added `NaN`-proof integer-Schlick automotive polyurethane clearcoat (`mat.clearcoat` / `renderer.setMaterialClearcoat`, GGX solar clearcoat lobe + `normalTex.ba` SSR reflectivity weight without bounding boxes), per-entity `noMotionBlur` flag (`SceneSoA` bit `4` / `scene.setNoMotionBlur`) with fused 8-tap velocity motion blur in `TAAPlugin` (`taa_display_fs` `@location(1)` swapchain output only, keeping temporal HDR history unblurred and player vehicle sharp), `QualityPlugin` Stage 8 presets (`performance` `<= 1280×720` without SSR/Volumetrics/MotionBlur, `balanced` `~1600×900`, `ultra` `1.0`) + 5-rung proactive step-down / reverse step-up ladder (`SSR steps -> SSR resolution -> active lamp count -> fog/cloud steps -> internal resolution`), earlier botanical tree impostor handoff (`78 -> 62 m`) + TAA-paired `2×2×3` fast-mode GI, loading-screen WebGPU/Canvas2D pipeline warmup, offscreen-baked static minimap road layer, and elimination of the `133–167 ms` first-collision Chromium `AudioService` main-thread hitch (`11.46 ms` in `city_night` and `13.43 ms` in `alpine` at `1600×900 -> 3200×1800` in rain on Apple M1 Pro, `6/6` VSync drives at `60.0 FPS`, `0/361` late frames, `first 16.8 ms`).
- **`VolumetricsPlugin` Quarter-Resolution Fog, CSM Sun Shafts, Analytic Lamp Halos & 3D Clouds (`@iamsopradayou/nano3d/volumetrics`, `src/modules/volumetrics.js`, `src/engine/renderer.js`, `src/engine/shaders.wgsl.js`, `src/modules/impostor.js`, `+0.05 KB` gzip Core -> `27.74 KB`, `+4.45 KB` Modern Pack -> `70.63 KB`):** GPU-baked `96³` tileable Worley-FBM 3D noise texture, quarter-resolution (`[renderW >> 2, renderH >> 2]`) ray-marched compute pass with 16-step exponential height fog + 3-cascade CSM sun-shaft visibility + dual-lobe Mie scattering + directional headlight scattering, closed-form Cauchy-Lorentz analytic streetlamp airlight halos (0 ray steps), 24-step + 3-sun-tap volumetric 3D cloud deck (`420–980 m`) temporally denoised via frame-jittered IGN offsets and `TAAPlugin`, viewport-clipped depth-aware bilateral `2×2` premultiplied HDR composite before transparency & TAA, and `replacesCoreFog` disabling legacy surface fog (`11.52 ms` in `city_night`, `13.09 ms` in `alpine` at `1600×900 -> 3200×1800` in rain on Apple M1 Pro, `6/6` VSync drives at `60.0 FPS` with `0/361` late frames).
- **`SSRPlugin` & `requiresNormals` G-Buffer Target (`@iamsopradayou/nano3d/ssr`, `src/modules/ssr.js`, `src/engine/renderer.js`, `src/engine/shaders.wgsl.js`, `src/modules/impostor.js`, `+0.53 KB` gzip Core -> `27.69 KB`, `+4.07 KB` Modern Pack -> `66.18 KB`):** Added optional second resolve color attachment (`renderer.normalTex`, zero-centered `+Y`-pole octahedral normal + roughness + reflectivity weight) requested via `plugin.requiresNormals`, and `8×8` compute tile-culled + `drawIndirect` screen-space reflections (`firstInstance = 0`, complete pass skip when dry) ray-marching 28 steps (`×1.21` up to `9 m`) with 5-step binary refinement over reprojected previous-frame linear HDR (`TAAPlugin.outputTex`), radiance clamped `<= 14.0`, smooth screen-edge fade to analytical sky, and RGB-only `writeMask` preserving `hdrTex.a` for `GIPlugin` (`11.97 ms` in `city_night`, `14.02 ms` pre-trim in `alpine` at maximum rain wetness on Apple M1 Pro, `60.0 FPS` VSync).
- **`ClusteredLightsPlugin` (`@iamsopradayou/nano3d/clustered-lights`, `src/modules/clustered-lights.js`, `src/engine/shaders.wgsl.js`, `src/engine/renderer.js`, `+0.68 KB` gzip Core -> `27.16 KB`, `+3.43 KB` Modern Pack -> `62.11 KB`):** `16×9×24` logarithmic 3D froxel clustered lighting supporting `1,000+` dynamic point & cone spotlights in a single packed WebGPU 1.0 storage buffer (fitting inside the 8-storage-buffer fragment stage limit alongside Core's 7 visibility-buffer geometry bindings), workgroup-cached view-space sphere-AABB + analytic sphere-cone compute culling, shared `WGSL_CLUSTER_LIGHTS` across Core, `TerrainRoadPlugin`, and `GrassFieldPlugin`, and automatic fallback to the 64-light UBO path (`+0.26–0.30 ms` GPU cost for 200+ streetlamps, dual player headlights, and moving traffic fleet lights on Apple M1 Pro: `10.03–10.43 ms` in `city_night`, `11.59 ms` in `alpine`, `60.0 FPS` VSync).
- **`TAAPlugin` Temporal Anti-Aliasing & TSR Upscaler (`@iamsopradayou/nano3d/taa`, `src/modules/taa.js`, `src/engine/renderer.js`, `src/modules/postfx.js`, `src/modules/gi.js`, `+0.36 KB` gzip Core -> `26.48 KB`, `+5.18 KB` Modern Pack -> `58.68 KB`):** 16-phase zero-mean Halton(2, 3) subpixel projection jitter (keeping jittered `frame.prevViewProj` for conservative Hi-Z occlusion while passing unjittered matrices to GI and TAA reprojection), viewport-scoped `onAfterResolve` mesh-depth guard (`meshDepthTex == depthTex` so terrain, grass, and impostors never inherit background mesh velocity from `visTex`), 5-tap closest-depth velocity dilation at internal resolution with reduced history weight on skinned meshes and OIT transparency, and single-pass MRT full-canvas TSR history + Bloom + AgX/ACES swapchain output (eliminating a full-canvas HDR DRAM round-trip; `9.77 ms` in `city_night` and `11.29 ms` in `alpine` at `1600×900 -> 3200×1800` on Apple M1 Pro, `6/6` VSync drives at `60.0 FPS` with `0/361` late frames).

### Performance
- **Hitch-Free Viewport Scaling & Proactive Pixel-Budget DRS (`src/engine/renderer.js`, `src/engine/shaders.wgsl.js`, `src/modules/quality.js`, `src/modules/postfx.js`, `src/modules/gi.js`, `+0.39 KB` gzip Core -> `26.12 KB`, `+1.66 KB` Modern Pack -> `53.50 KB`):** Allocated HDR/depth/visibility/Hi-Z/PostFX/GI targets once at maximum canvas resolution and rendered internal scales via `setViewport` + `setScissorRect` with viewport-edge UV clamping (`0` textures or bind groups recreated on `setRenderScale`, eliminating `33–34 ms` DRS resize hitches and preserving GI/TAA temporal history across scale changes). Switched `QualityPlugin` presets from fixed display ratios to internal pixel targets (`~1600×900` `balanced`, `~1280×720` `performance`, `960×540` pixel floor), increased GPU timestamp polling to every 5 frames (coprime to the 4-frame CSM schedule), and added proactive scale step-down above `14.5 ms` GPU before frame drops (`< 12.0 ms` step-up staggered onto cascade-0-only frames).
- **`CSMPlugin` & `WebGPURenderer` (`src/modules/csm.js`, `src/engine/renderer.js`, `+0.03 KB` gzip Core, `+0.62 KB` Modern Pack):** Interleaved far-cascade shadow updates (`0+1, 0+2, 0+1, 0`, capping active shadow cull & render passes at `<= 2` cascades/frame while rendering cascade `0` every frame) with frozen per-cascade `csmViewProj` UBO matrices on skipped frames, rotation-padded cascade bounding spheres + coverage guard, and automatic full-cascade invalidation on camera teleports, sun/time-of-day changes, canvas resizes, and shadow texture rebuilds (`csm.invalidate()`). GPU frame time at 3200×1800 (1600×900 internal) on Apple M1 Pro dropped further from `8.42 ms -> 6.93 ms` in `city_night` and `12.45 ms -> 8.27 ms` in `alpine` (`3/3` drives at `60.0 FPS` with `0/361` late frames).
- **`PostFXPlugin` (`src/modules/postfx.js`, `+0.12 KB` gzip Modern Pack, `+0.00 KB` Core):** Separated internal-resolution AgX/ACES tonemapping (`tone_fs` -> `rgba8unorm` with luma in alpha) from swapchain FXAA (`aa_fs`) when `fxaa` is enabled, avoiding 5–9 redundant AO/bloom/tonemap evaluations per canvas pixel and keeping the closing GPU timestamp query on the final pass (single-pass path preserved when `fxaa: false`). Combined with read-only hardware early-Z (`depthCompare: 'greater'`, `depthReadOnly: true`) and frustum water-patch culling in `OceanWaterPlugin`, GPU frame time at 3200×1800 (1600×900 internal) on Apple M1 Pro dropped from `12.08 ms -> 8.42 ms` (`-3.66 ms`) in `city_night` and `16.65 ms -> 12.45 ms` (`-4.20 ms`) in `alpine`.

## [1.1.4] - 2026-12-30

### Added
- **Regression Tests (`test/regressions.mjs`, `test/test-wgsl-ci.mjs`):** Checks for every fix below, including random clip changes and group moves against independent reference math, the packed and installed npm package, canvas sizes at `devicePixelRatio` 1 and 2, and GI bounce and the HDR alpha of the opaque, glass, particle, and impostor passes read back from the GPU.

### Fixed
- **Command-Line Tools (`npx nano3d-convert`, `npx nano3d-upgrade`):** Both did nothing and exited with code `0` when started through `node_modules/.bin`.
- **`nano3d-upgrade` Backups:** A second run no longer replaces the backup of the original file; later backups are `.bak1`, `.bak2`, and so on.
- **Old Multi-Skin Files (`format.js`, `upgrade-n3d.mjs`):** In files from `v1.1.2` and earlier, a clip without skin information drives only skins with the same skeleton, not every skin. The upgrader warns when the file cannot say which skin was meant.
- **Zero Scale (`math.js`, `scene-soa.js`):** Scale `0` on a node, parent, or group hides it. It was turned into `1`.
- **Animation Mixer (`scene-soa.js`):**
  - `setBonePosition` / `setBoneRotation` on a joint that no clip drives survives crossfades and overlays. The rest pose of the rig stays unchanged.
  - A joint driven only by the old clip fades back to its rest pose after a crossfade.
  - Replacing or stopping an overlay releases the joints of its mask.
  - A crossfade started during another crossfade no longer jumps.
  - Changing `rig.time` of a paused rig updates the pose while an overlay plays.
  - Assigning `rig.anim` directly releases the joints of the old clip.
- **Asset Groups (`scene-soa.js`):** Edits of single entities are kept when the group moves. Moving one node of an animated asset re-evaluates only its subtree (300 nodes: 27 ms → 0.5 ms for moving all of them). Rotating or scaling a node under a non-uniformly scaled parent every frame no longer distorts it. Edits under a parent flattened on one axis are dropped; they could store coordinates around 10¹¹.
- **Skins (`scene-soa.js`):** `attachSkin` on an entity that already has a skin frees the old bones. When there is no room for the new skin, it throws `Max bones` and keeps the old one. A skinned entity of a node-animated asset keeps following the asset.
- **Canvas Without CSS (`index.js`):** CSS sizes set after engine start, such as fullscreen styles or `max-width`, now take effect, and the original size returns when they are removed. When the page changes `canvas.width` / `canvas.height` and creates the engine again, the new size is used.
- **`GIPlugin` (`gi.js`):** Bounce light on a surface no longer depends on whether direct light reaches it, and colored sunlight no longer tints it. The albedo now comes from the material instead of an estimate from brightness: every opaque pass writes it to the alpha channel of the HDR target. Custom `onAfterOpaque` passes must do the same (see `docs/API.md`); the road, terrain, and grass of the racing example do.
- **Docs:** Updated the install tag and all bundle sizes.

## [1.1.3] - 2026-12-30

### Added
- **CLI Upgrader Packaging (`npx nano3d-upgrade`):**
  - Packaged `tools/upgrade-n3d.mjs` in `package.json` (`"files"` and `"bin": { "nano3d-upgrade": "tools/upgrade-n3d.mjs" }`) with `-o <out.n3d>`, `--keep-tangents` (preserving authored corner tangents), automatic `<file>.n3d.bak` backup on in-place runs (`--no-backup` to skip), shared-skeleton multi-skin track expansion, and documented re-conversion criteria in `docs/CONVERTER.md`.
- **Dynamic Root & Per-Node Transforms on `spawnAssetNodes` (`AssetNodeGroup`):**
  - `engine.spawnAssetNodes(asset, rootOffsetOrOptions)` now accepts `[x, y, z]` or `{ position, rotation, euler, scale }` and returns an `entityId[]` array augmented with `.setPosition`, `.setRotationEuler`, `.setRotationQuat`, `.setScale`, `.rig`, and `.rigs` (also accepted directly by `scene.setPosition(group, ...)` / `setRotation*` / `setScale`).
- **Build-Time WGSL Identifier Minifier (`tools/build-bundle.mjs`):**
  - Restored descriptive, human-readable WGSL struct, binding, variable, and function names in `src/engine/shaders.wgsl.js` while automatically minifying non-entry WGSL identifiers during `npm run build`.

### Fixed
- **Urgent Regressions from `v1.1.1`:**
  - **Legacy Multi-Skin `.n3d` Compatibility (`format.js`, `scene-soa.js`, `cli.mjs`):** Restored 100% animation playback across all skins on pre-`v1.1.1` multi-skin `.n3d` files (e.g. separate body & head skins sharing a skeleton where the channel `skinIdx` byte was `0`), while using header flag bit `8` (`explicitSkinIdx`) for explicit multi-skin routing in new `.n3d` builds.
  - **Transforming Node-Animated Assets (`scene-soa.js`):** `scene.setPosition` / `setRotation*` / `setScale` on entities returned by `spawnAssetNodes` now updates the node's local/rest transform inside the active node rig instead of being overwritten every frame by `evaluateRig`, and propagates parent transforms to animated child nodes (e.g. moving a car body moves its spinning wheels).
- **Core Rendering, Camera, Hierarchy & Lifecycle (`src/engine/`):**
  - **Top-Down / Bottom-Up `mat4LookAt` (`math.js`):** Added right-handed orthogonal fallback when view direction is collinear with `up` (`[0, ±H, 0] -> [0, 0, 0]`), preventing singular view/frustum matrices.
  - **Standalone `playOverlay` Weight Stability (`scene-soa.js`):** Reset masked overlay joints to rest/base pose each step so partial weights (e.g. `weight: 0.3`) never accumulate toward `100%` when no base clip is playing, and cleanly restore rest/base pose when stopped (`playOverlay(rig, null, null)`).
  - **Alpha-Tested Foliage & Grille Shadows (`renderer.js`, `shaders.wgsl.js`):** Added dedicated alpha-masked shadow culling & depth-cutout shadow pipeline (`shadow_mask_vs` / `shadow_mask_fs`, single- & double-sided aware) across all `1..3` shadow cascades while keeping opaque casters on fast depth-only hardware early-Z.
  - **FOV-Aware GPU Cluster-LOD (`shaders.wgsl.js`):** Replaced hardcoded `60°` FOV constant (`0.866`) with exact vertical projection focal scale from `frame.viewProj`, keeping screen-space pixel error invariant across telephoto (`fov = 20°`) and wide-angle cameras.
  - **Small `maxClustersPerFrame` Partitioning (`renderer.js`, `shaders.wgsl.js`):** Clamped `maxClustersPerFrame >= 1024` and partitioned Phase-1 opaque, Phase-2 rescued opaque, and alpha-mask queues proportionally (`62.5% / 25% / 12.5%`), fixing vanished opaque/masked geometry at `maxClustersPerFrame <= 65536`.
  - **Mirrored Parent Hierarchy (`math.js`, `scene-soa.js`):** Replaced quaternion-only `composeTRS` with exact $4\times 4$ matrix composition and signed polar TRS decomposition (`det < 0 -> sx = -sx`), fixing inverted tilt on rotated child nodes inside negatively-scaled parents.
  - **CSS-less Canvas DPR Sizing (`index.js`):** Pinned CSS dimensions when an unstyled DOM `<canvas>` backing store scales by `devicePixelRatio > 1`, preventing initial 2× on-screen expansion.
  - **Failed Texture Layer Rollback (`renderer.js`, `index.js`):** Recycled allocated `texture_2d_array` layers (and sibling layers in multi-texture assets via `Promise.allSettled`) when `createImageBitmap` or texture upload throws.
- **Converter & Modern Pack Modules (`src/converter/`, `src/modules/`):**
  - **Wavefront OBJ `map_Ke` (`parse-obj.mjs`):** Defaulted `emissive` to `[1, 1, 1]` when `map_Ke` is present without `Ke`, and emitted a warning while resetting `emissive` to `[0, 0, 0]` when a referenced `map_Ke` texture file is missing.
  - **`QualityPlugin` / `WebGPURenderer` GPU Timing:** Recorded the closing GPU timestamp query after all `onAfterOpaque` passes (transparent OIT, impostors, particles) when `PostFXPlugin` is absent.
  - **`ParticlePlugin` SDR Output (`particles.js`):** Applied ACES + IEC 61966-2-1 sRGB encoding when rendering directly to SDR swapchain without `PostFXPlugin`.
  - **`GIPlugin` Surface Albedo (`gi.js`):** Estimated receiver albedo against physical sky + solar irradiance rather than raw pixel brightness so brightly-lit dark grey surfaces no longer bounce white light.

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
