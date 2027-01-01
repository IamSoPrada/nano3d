# `.n3d` AOT Model Converter Guide (`nano3d-convert`)

Nano3D converts standard 3D assets from **Blender**, **Mixamo**, **Sketchfab**, **Maya**, or **Substance** (`.glb`, `.gltf`, `.obj + .mtl`) into compact, zero-WASM `.n3d` binary containers ready for direct streaming into WebGPU Mega-Buffers.

## Prerequisites

- **Node.js `>= 20`**
- **`ffmpeg`** (for texture decoding, resizing, and ORM channel merging)
- **`avifenc` + `avifdec`** (`libavif`, e.g. `brew install libavif` on macOS or `apt install libavif-bin` on Linux) — recommended for 10×–16× texture savings; automatically falls back to `cwebp` or PNG if absent.

## CLI Usage

```bash
# Basic conversion (512px AVIF PBR maps, Q12 geometry, 3-level automatic QEM Cluster-LODs)
npx nano3d-convert character.glb -o public/character.n3d

# High-detail hero/vehicle with 1024px maps, Q14 geometry, and strict PSNR >= 31 dB audit
npx nano3d-convert supercar.glb -o public/supercar.n3d --tex-size 1024 --q 14 --audit

# Wavefront OBJ + MTL prop
npx nano3d-convert tree.obj -o public/tree.n3d --audit

# Disable automatic QEM LOD generation (keep LOD 0 only)
npx nano3d-convert ui_prop.glb -o public/ui_prop.n3d --no-lod
```

### CLI Options

| Flag | Default | Description |
|---|---:|---|
| `-o <file>` | `<input>.n3d` | Output `.n3d` file path |
| `--tex-size <px>` | `512` | Uniform square texture size for `texture_2d_array` (`256`, `512`, `1024`, `2048`) |
| `--q <bits>` | `12` | Position quantization precision (`12` = 4,096 steps, `14` = 16,384 steps) |
| `--quality <0-100>` | auto (`40–48`) | Base AVIF quality override |
| `--no-lod` | off | Skip automatic Half-Edge QEM LOD 1 / LOD 2 cluster generation |
| `--audit` | off | Verify every encoded AVIF map via `avifdec` (auto-promotes quality/YUV444 until PSNR `>= 31 dB`) |

## Use from a Script

Asset scripts can call the converter without the command line:
```js
import { convertFile } from '@iamsopradayou/nano3d/converter';
const report = convertFile('character.glb', 'public/character.n3d', { texSize: 1024, quantBits: 14, auditPsnr: true });
```
The same entry exports `packN3D`, `serializeN3D`, `parseGLTF`, `parseOBJ`, `computeMissingNormals`, `encodeOct8` and `decodeOct8`. It runs in Node.js only.

## What the Converter Does Automatically

1. **Zero-Crack Physical Position Deduplication:** Splits unique 3D positions from per-corner attributes (UVs, normals, tangents) so UV/smoothing seams mathematically have **0.000% cracks**.
2. **Half-Edge Garland–Heckbert QEM Cluster-LODs:** Automatically builds **LOD 0 (100%) → LOD 1 (~45%) → LOD 2 (~18%)** with boundary/material-seam preservation and **0 extra vertices** — works identically on both static meshes and skinned animated characters.
3. **Exact Full-Active-Bone Convex AABBs:** Computes bind-pose local AABBs for every active bone per 128-triangle skinned cluster so GPU culling has **0.00% pop-out** at any FK/IK/ragdoll angle.
4. **PBR Texture Optimization:**
   - Packs `Occlusion (R) + Roughness (G) + Metallic (B)` into one ORM map (defaulting `R = 255` when no `occlusionTexture` is bound, per glTF 2.0 spec).
   - Packs `Normal XY` with constant `B = 128` (WGSL reconstructs exact `Nz`) and computes MikkTSpace-compatible `+Y`-up tangents when `TANGENT` is absent.
   - Encodes sRGB `emissiveTexture` maps (`map_Ke` in MTL) alongside `KHR_materials_emissive_strength` HDR multipliers, preserves crisp RGBA alpha for `MASK` (cutout foliage) and `BLEND` (glass/shields) materials via `--yuv 444 --qalpha`, and emits boundary-protected flipped backfaces across LOD 0/1/2 for `doubleSided: true` materials.

## Blender Export Checklist

- Export as **glTF Binary (`.glb`)** with **+Y Up**, **Apply Modifiers**, **Tangents** (optional — Nano3D computes MikkTSpace-compatible tangents if omitted), and **Animation** enabled.
- Use **Principled BSDF** materials (`Base Color`, `Roughness`, `Metallic`, `Normal Map`, `Emission Strength > 1.0` for HDR glow, `Alpha Clip` for foliage, `Alpha Blend` for glass/shields).

---

## Upgrading Existing `.n3d` Assets (`npx nano3d-upgrade`)

Nano3D ships an AVIF-lossless `.n3d` geometry/LOD upgrader (`npx nano3d-upgrade`, backed by `tools/upgrade-n3d.mjs`) that rebuilds `LOD1`/`LOD2` clusters and MikkTSpace tangents directly from embedded `LOD0` geometry while keeping embedded AVIF/WebP/PNG texture blobs byte-for-byte identical (`0.00 dB` texture generation loss). By default, in-place CLI runs create a `<file>.n3d.bak` backup (`--no-backup` to skip, or `-o <output.n3d>` to write a new file). An existing backup is never replaced: later runs write `<file>.n3d.bak1`, `<file>.n3d.bak2`, and so on.

```bash
# Upgrade an existing .n3d (creates hero.n3d.bak backup by default)
npx nano3d-upgrade public/hero.n3d

# Preserve authored glTF corner tangents instead of recomputing MikkTSpace tangents, writing to a separate file
npx nano3d-upgrade public/hero.n3d -o public/hero_upgraded.n3d --keep-tangents
```

### What `npx nano3d-upgrade` Fixes Without Source Files
- **`doubleSided: true` `LOD1` & `LOD2` silhouettes:** Separates front and back sheets before Half-Edge QEM simplification so open foliage/card boundaries stay intact with `0` flipped normals.
- **Un-authored tangent relief:** Recomputes glTF 2.0 / MikkTSpace `+Y`-up tangents for models originally exported without `TANGENT` (pass `--keep-tangents` if the source GLB already had custom authored MikkTSpace tangents).
- **Shared-skeleton multi-skin animations:** Files made before `v1.1.3` do not say which skin a clip belongs to when all its channels point at skin `0`. The upgrader (and the runtime, without upgrading) lets such a clip drive every skin with the same skeleton: same joint count, parents, and rest pose. Skins with another skeleton stay still. The upgrader prints a warning for these files: if only one of the matching skins should move, re-convert from the source model.

### When Full Re-Conversion (`npx nano3d-convert`) from `.glb` / `.gltf` / `.obj` Is Required
Because `.n3d` packs merged runtime textures and compiled tracks rather than original unmerged source assets, **re-run `npx nano3d-convert` on your original `.glb` / `.gltf` / `.obj`** if the asset was compiled before `v1.1.1` and used any of the following:
1. **`metallicRoughnessTexture` without `occlusionTexture`:** Pre-`v1.1.1` copied the `metallicRoughnessTexture` R-channel into `ORM.R` instead of filling `R = 255` (white AO).
2. **`emissiveTexture` (`map_Ke` in MTL):** Pre-`v1.1.1` discarded `emissiveTexture` image data during conversion.
3. **Multi-skin GLBs with independent/different skeletons or rigid non-skinned node animations:** Pre-`v1.1.1` discarded rigid node animation tracks (doors, wheels, props) and mapped joint indices only against the first matching skin.
