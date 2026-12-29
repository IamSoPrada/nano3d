# `.n3d` v1 Binary Asset Specification

`.n3d` (Nano3D Asset Container) is a browser-native, zero-WASM 3D asset format designed for direct streaming into WebGPU Mega-Buffers and `texture_2d_array` buckets.

## Top-Level Layout (Little-Endian)

| Offset | Type | Field | Description |
|---:|---|---|---|
| 0 | `u32` | `magic` | `0x3144334E` (`"N3D1"`) |
| 4 | `u32` | `flags` | `bit0`: gzip body (`1`), `bit1`: has skins, `bit2`: has animations |
| 8 | `u32` | `bodyCompLen` | Byte length of the gzip-compressed scene/geometry block |
| 12 | `u32` | `texCount` | Number of texture entries in the trailing texture table |
| 16 | `u8[bodyCompLen]` | `bodyGzip` | Gzip stream decoded natively via `DecompressionStream('gzip')` |
| `16+bodyCompLen` | `TexEntry[texCount]` | `texTable` | 20 bytes/entry: `width(u16)`, `height(u16)`, `codec(u8: 0=avif,1=webp,2=png)`, `usage(u8: 0=albedo,1=normalXY,2=orm)`, `flags(u16: bit0=yuv444, bit1=hasAlpha)`, `offset(u32)`, `length(u32)`, `reserved(u32)` |
| trailing | `u8[]` | `texBlobs` | Raw AVIF/WebP/PNG blobs (never double-compressed) |

## Decompressed Body Layout

### 1. Header (32 bytes)
`u32`: `meshCount`, `materialCount`, `skinCount`, `animCount`, `nodeCount`, `totalClusters`, `totalPhysPos`, `totalCorners`

### 2. Materials (`materialCount × 48 bytes`)
- `baseColor[4]` (`f32×4`), `emissive[3]` (`f32×3`, HDR pre-multiplied by `KHR_materials_emissive_strength` when present)
- `metallic` (`f32`), `roughness` (`f32`), `normalScale` (`f32`), `alphaCutoff` (`f32`)
- `albedoTex` (`i16`), `normalTex` (`i16`), `ormTex` (`i16`), `flags` (`u16`: `bits 0..1` alphaMode `0=opaque,1=mask,2=blend`, `bit2` doubleSided — AOT compiler emits flipped backface geometry across all LOD levels when `doubleSided` is set; `bits 3..15` `emissiveTex + 1` where `0` = none)

### 3. Meshes (`meshCount`)
Per mesh header:
- `bboxMin[3]` (`f32×3`), `bboxMax[3]` (`f32×3`), `uvMin[2]` (`f32×2`), `uvMax[2]` (`f32×2`)
- `physCount` (`u32`), `cornerCount` (`u32`), `triCount` (`u32`), `clusterCount` (`u32`)
- `quantBits` (`u8`: `12` or `14`), `predictor` (`u8`: `0=1D-delta`, `1=parallelogram`), `flags` (`u8`: `bit0=skinned`), `skinIdx` (`i8`)
- `nameLen` (`u16`) + UTF-8 name bytes

Streams (all SoA planar for maximum gzip efficiency and zero-GC TypedArray decoding):
1. **Physical positions** (`physCount`): planar `dx[physCount]`, `dy[physCount]`, `dz[physCount]` as `i16` residuals (decoded via 1D prefix sum or batch-independent parallelogram using `predTable` when `predictor == 1`).
2. **Skin weights** (if `flags & 1`): planar `joints[4][physCount]` (`u8`) + `weights[4][physCount]` (`u8`).
3. **Corners** (`cornerCount`):
   - `physIdxDelta` (`i32[cornerCount]`, 1D delta to deduplicated physical position → **0.000% seam cracks**)
   - `octNx`, `octNy` (`i8[cornerCount]` × 2 — signed 8-bit octahedral normal, P99 error `< 0.78°`)
   - `tanAngleSign` (`u8[cornerCount]` — 7-bit tangent angle in ONB + 1-bit bitangent sign)
   - `uvDeltaU`, `uvDeltaV` (`i16[cornerCount]` × 2 — 12-bit quantized UVs, 1D delta)
4. **Clusters** (`clusterCount`, each `<= 128` tris):
   - Per cluster: `triCount` (`u16`), `materialIdx` (`u16`), `aabbMin[3]` (`f32×3`), `aabbMax[3]` (`f32×3`), `coneAxis[3]` (`i8×3`), `coneCutoff` (`i8`), `activeBoneCount` (`u8`, `0..255`), `lodLevel` (`u8`), `lodErrU16` (`u16`)
   - If `activeBoneCount > 0`: `activeBoneCount` entries of `{ boneIdx(u16), pad(u16), localMin(f32×3), localMax(f32×3) }` for **Exact Full-Active-Bone Convex AABB** GPU culling (`0.00%` false-negative culling under arbitrary FK/IK/ragdoll).
   - **Indices** (`triCount × 3`): High-Water-Mark (`HWM`) zigzag `i32` stream (each index encoded as `hwm - idx`, updating `hwm = max(hwm, idx + 1)`).

### 4. Skins (`skinCount`)
- `jointCount` (`u16`), `pad` (`u16`)
- `parents` (`i16[jointCount]`), `invBindMatrices` (`f32[16 * jointCount]`), `restPos` (`f32[3 * jointCount]`), `restRot` (`f32[4 * jointCount]`), `restScale` (`f32[3 * jointCount]`)

### 5. Animations (`animCount`)
- `nameLen` (`u16`), `channelCount` (`u16`), `duration` (`f32`), UTF-8 name (4-byte aligned)
- Per channel: `jointIdx` (`u16`), `path` (`u8: 0=pos,1=rot,2=scale`), `skinIdx` (`i8: 0..127` skin index, `-1` rigid scene node; `0` in legacy v1 files), `keyCount` (`u32`), `times` (`f32[keyCount]`), `values` (`f32[keyCount * stride]`)

### 6. Scene Nodes (`nodeCount`)
- `meshIdx` (`i16`), `skinIdx` (`i16`), `parentIdx` (`i16`), `pad` (`u16`), `pos[3]`, `rot[4]`, `scale[3]` (`f32×10`)
