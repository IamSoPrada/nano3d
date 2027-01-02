# Neural Enrich (`@iamsopradayou/nano3d/neural-enrich`)

An opt-in, **zero-WASM**, **WebGPU 1.0** 3D-guided micro-neural post-opaque enricher inspired by DLSS 5-class neural rendering.

- **Weights bundled:** `presets/neural-enrich/l5-default.bin` (**56.5 KB** packed `fp16`, `28,906` parameters — zero ONNX, zero WebGPU extensions required; `unpack2x16float` core path + automatic `shader-f16` `vec4h` fast path).
- **Tree-shakeable & opt-in:** Not included in `@iamsopradayou/nano3d` core or `@iamsopradayou/nano3d/modern`. When `enabled: false` (default), it performs **0 GPU dispatches and 0 copies**.
- **Deterministic & anchored:** Strictly `1-frame-in / 1-frame-out` (no temporal feedback hallucinations), reading Nano3D's linear `hdrTex`, Reverse-Z `depthTex`, oct-Y `normalTex`, `visTex` material flags, and optional `TransparentPlugin.revealTex`.
- **Peak-channel emissive bypass:** Saturated taillights, neon signs, headlights, and sky stay crisp and untouched above `emissiveBypass`.

---

## Quickstart (3 Lines)

```js
import { NeuralEnrichPlugin } from '@iamsopradayou/nano3d/neural-enrich';

const neural = await engine.use(new NeuralEnrichPlugin({
  enabled: true,        // default: false (opt-in)
  structure: 1.0,       // multiplicative AO / contact shading strength (0..2)
  tone: 1.0,            // additive GI / color bleed / SSS residual strength (0..2)
  emissiveBypass: 1.6,  // peak-channel HDR bypass threshold
  splitPos: -1,         // -1 = full ON, or 0..1 for live A/B split-screen divider
}));
```

When `weightsUrl` and `metaUrl` are omitted, the plugin automatically loads the bundled universal preset (`presets/neural-enrich/l5-default.bin` + `.json`) via `import.meta.url`.

> **Tip:** `NeuralEnrichPlugin` replaces the heavy classic combo (`GIPlugin` + `PostFXPlugin` GTAO/contact shadows). Disable those when enabling `neural`, or use `splitPos: 0.5` to compare live side by side. Keep `PostFXPlugin` enabled for bloom and AgX/ACES tonemapping.

```js
// Live A/B split-screen toggle
neural.splitPos = 0.5;   // left = raw HDR, right = L5 Neural Enrich
neural.splitPos = -1;    // full screen ON

// Per-material artistic masking (0 = untouched, 1 = full effect)
neural.setMaterialMask(carGlassMatId, 0.0);
neural.setMaterialMask(foliageMatId, 1.0);
```

---

## How It Works (L5 Architecture)

1. **`down_q_cs`** — Area-downsamples 12 HDR + G-buffer features (`log1p(softClampPeak(HDR))`, `distNorm`, view-space normal, roughness, metallic, clearcoat, foliage SSS flag, surface kind) to `1/4` resolution.
2. **`mood_cs`** — Single-workgroup reduction computes a 4-float **Global Scene Mood** (`mean(log1p(HDR).rgb, distNorm)`), letting the network adapt automatically across noon, sunset, neon night, and dark interiors without any game-specific flags.
3. **Quarter-Res Micro-U-Net** — `1/4 → 1/8 → 1/16 → 1/8 → 1/4` (`12 → 16 → 24 → 24 → 20 → 12` channels, `>80 px` receptive field) using `10×10` workgroup SRAM tiling and optional `shader-f16` `vec4h` arithmetic.
4. **`decode_cs`** — 4-tap depth-guided **Joint-Bilateral Upsample** fused with a register-only `1×1` MLP (`28 → 20 → 6`) predicting residual `dm` (multiplicative shading) and `da` (additive GI bounce / SSS / tone), followed by peak-channel emissive & sky bypass.

---

## Cross-Game OOD Benchmarks

The default preset `l5-default.bin` was trained offline on **54 captures (44 train + 10 frozen out-of-distribution validation shots)** across **4 completely different 3D worlds** with zero game IDs, against an offline 48-tap 4-octave multi-scale GI + wide contact AO + dual-lobe foliage SSS + Kodak-2383-inspired split-tone target:

| Held-out OOD Domain | Shots | Fast (No GI/AO) | Full Classic (GI+GTAO+Contact) | **L5 Universal (`56.5 KB`)** | vs Classic | Wins |
|---|---:|---:|---:|---:|---:|---:|
| **Nano Horizon** *(open-world racing, day/sunset/night/rain)* | 6 | 32.75 dB | 35.47 dB | **35.69 dB** | **+0.23 dB** | **4/6** |
| **Khronos `Sponza`** *(architectural vaulted GI atrium)* | 2 | 44.93 dB | 50.22 dB | **49.34 dB** | −0.88 dB | **1/2** (`50.53`, +2.04 dB) |
| **Khronos Props** *(`DamagedHelmet`, `FlightHelmet`, `Lantern`)* | 1 | 42.54 dB | 43.49 dB | **43.31 dB** | −0.18 dB | 0/1 |
| **Nano3D `demo`** *(mechs, towers, foliage, OIT shields)* | 1 | 27.27 dB | 28.16 dB | **35.98 dB** | **+7.82 dB** | **1/1** |
| **Overall (10 OOD)** | **10** | **35.62 dB** | **38.49 dB** | **39.21 dB** | **+0.73 dB** | **6/10** |
| **Macro (4-domain mean)** | **4** | — | **39.34 dB** | **41.08 dB** | **+1.74 dB** | — |

**GPU compute time (real Chrome Metal-3 WebGPU, `shader-f16` active, `1280×720`):** ~`4.9–5.7 ms` total across all 9 compute passes. Verified with **0 WebGPU validation errors** sequentially across `Sponza`, `Props`, `Demo`, and `Nano Horizon`.

---

## Options & Alternative Subpaths

| Option | Default | Description |
|---|---:|---|
| `enabled` | `false` | Opt-in toggle (`false` = zero GPU work) |
| `weightsUrl` | bundled `l5-default.bin` | URL to packed `fp16` little-endian `.bin` weights |
| `metaUrl` | bundled `l5-default.json` | URL to layer offset metadata JSON |
| `structure` | `1.0` | Multiplicative AO / contact shading multiplier (`0..2`) |
| `tone` | `1.0` | Additive GI bounce / SSS / color grading multiplier (`0..2`) |
| `emissiveBypass` | `1.6` | Peak-channel HDR threshold where emissives bypass the network |
| `splitPos` | `-1` | `-1` for full frame, `0..1` for vertical cyan A/B split divider |

**Companion opt-in modules:**
- `@iamsopradayou/nano3d/neural-enrich-v2` (`NeuralEnrichV2Plugin`) — compact depthwise-separable `~10.8 KB` alternative (`~2.6 ms` at 720p). Requires custom `weightsUrl` / `metaUrl`.
- `@iamsopradayou/nano3d/vis-enrich` (`VisEnrichPlugin`) — zero-weight analytical shader baseline (`aoStrength`, `giStrength`, `sssStrength`, `specularStrength`, `emissiveBypass`, `splitPos`).

---

## Using Custom Weights for Your Own Game

You can override the default preset to ship a stylized or game-specific look without changing engine code:

```js
await engine.use(new NeuralEnrichPlugin({
  enabled: true,
  weightsUrl: '/assets/my-game-l5.bin',
  metaUrl: '/assets/my-game-l5.json',
}));
```

Keep the exact channel layout (`enc1 12→16`, `enc2 16→24`, `bot1 24→24`, `bot2 24→24`, `up2 24+24→20`, `up1 20+16→12`, `mlp1 28→20`, `mlp2 20→6`), pack weights as little-endian `fp16`, and record `{ wOff, bOff }` in the companion JSON.

---

## Honest Limitations

- **Bundler note for `l5-default.bin`:** When using a strict bundler that does not copy `import.meta.url` assets from `node_modules`, copy `presets/neural-enrich/l5-default.{bin,json}` into your `public/assets/` folder and pass explicit `weightsUrl` / `metaUrl`.
- **Single-frame spatial filter:** Because it is strictly `1-frame-in / 1-frame-out`, it does **not** perform temporal super-resolution or hallucinate occluded geometry; pair it with `TAAPlugin` for anti-aliasing and motion blur.
- **Cost vs classic GI on low-end GPUs:** At `1280×720` on Apple M1 Pro it runs in `~4.9–5.7 ms`; on older mobile GPUs test frame budgets carefully or fall back to `VisEnrichPlugin` / `enabled: false`.
