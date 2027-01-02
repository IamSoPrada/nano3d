/**
 * Nano3D Module: Semantic Visibility-Locked Scene Enrichment (`@iamsopradayou/nano3d/vis-enrich`).
 *
 * Honest, Zero-WASM, WebGPU 1.0 core-compatible opt-in plugin distilled from the
 * DLSS 5-analog break_cliche Steelman evaluation:
 * - Zero neural claims, zero hash-grids, zero 4D buckets, zero online SGD.
 * - Strictly 1-frame-in / 1-frame-out, locked to Nano3D's `visTex` material IDs + `depthTex` + oct-Y `normalTex`.
 * - Enriches micro-contact darkening (±2 px across material/surface seams, including procedural road/terrain),
 *   normal/material-locked 5x5 rational bilateral denoising with soft HDR rolloff + emissive bypass,
 *   local micro-contrast clarity, and flag-gated analytic SSS (foliage/alpha-mask) + clearcoat Fresnel sheen.
 * - Guards transparent pixels via `TransparentPlugin.revealTex` so glass/water never inherit background materials.
 * - Exposes artistic knobs (`structure`, `tone`, `denoise`, `emissiveBypass`, `splitPos`, per-`matId` masks).
 * - When `enabled === false`, performs zero GPU work and zero texture copies.
 */

import { WGSL_OCT_NORMAL } from '../engine/shaders.wgsl.js';

const SHADER_VIS_ENRICH = /* wgsl */ `
${WGSL_OCT_NORMAL}

struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct ClusterMeta { aabbMinTri: vec4f, aabbMaxMat: vec4f, counts: vec4u, extra: vec4u }
struct InstanceData { model: mat4x4f, info: vec4u }
struct MaterialData { baseColor: vec4f, emissiveRough: vec4f, pbrParams: vec4f, texLayers: vec4i }
struct MaterialBuffer { items: array<MaterialData, 256> }

struct EnrichParams {
  knobs: vec4f,   // x=structure, y=tone, z=denoise, w=emissiveBypass
  misc: vec4f,    // x=splitPos (-1=full ON, 0..1=split X), y=hasReveal, z=rw, w=rh
  matMasks: array<vec4f, 64>, // 256 per-material semantic weights (0..1)
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> cfg: EnrichParams;
@group(0) @binding(2) var hdrTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@group(0) @binding(4) var visTex: texture_2d<u32>;
@group(0) @binding(5) var normalTex: texture_2d<f32>;
@group(0) @binding(6) var revealTex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> drawQueue: array<vec2u>;
@group(0) @binding(8) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(9) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(10) var<uniform> materials: MaterialBuffer;
@group(0) @binding(11) var outHdr: texture_storage_2d<rgba16float, write>;

const SKY_GROUP: u32 = 0xffffffffu;
const PROC_GROUP: u32 = 0xfffffffeu;

fn luma(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn peak(c: vec3f) -> f32 {
  return max(c.r, max(c.g, c.b));
}

fn softClampHdr(c: vec3f, cap: f32) -> vec3f {
  // Use peak channel (not BT.709 luma) so saturated red taillights and blue neon never crush!
  let l = peak(c);
  if (l <= cap) { return c; }
  let s = cap + (l - cap) / (1.0 + (l - cap) / max(cap, 0.25));
  return c * (s / max(l, 1e-4));
}

fn worldFromDepth(uv: vec2f, z: f32) -> vec3f {
  let ndcX = uv.x * 2.0 - 1.0;
  let ndcY = 1.0 - uv.y * 2.0;
  let xyz = frame.invViewProj[0].xyz * ndcX + frame.invViewProj[1].xyz * ndcY + frame.invViewProj[2].xyz * z + frame.invViewProj[3].xyz;
  let w = frame.invViewProj[2].w * z + frame.invViewProj[3].w;
  return xyz / max(abs(w), 1e-6);
}

fn decodeMatId(visId: u32, z: f32) -> u32 {
  if (z <= 1e-5) { return SKY_GROUP; }
  if (visId == ~0u) { return PROC_GROUP; }
  let pair = drawQueue[visId >> 7u];
  let inst = instances[pair.x];
  let cl = clusters[pair.y];
  return min(select(inst.info.z, bitcast<u32>(cl.aabbMaxMat.w), inst.info.z == ~0u), 255u);
}

fn getMatMask(groupId: u32) -> f32 {
  if (groupId >= 256u) { return 1.0; }
  return cfg.matMasks[groupId >> 2u][groupId & 3u];
}

@compute @workgroup_size(8, 8)
fn vis_enrich_cs(@builtin(global_invocation_id) gid: vec3u) {
  let rw = u32(cfg.misc.z);
  let rh = u32(cfg.misc.w);
  if (gid.x >= rw || gid.y >= rh) { return; }

  let px = vec2i(gid.xy);
  let raw = textureLoad(hdrTex, gid.xy, 0);
  let splitPos = cfg.misc.x;
  let uSplit = (f32(gid.x) + 0.5) / cfg.misc.z;

  // Live A/B split-screen mode: left side is pure unmodified HDR, right side is enriched.
  if (splitPos >= 0.0 && splitPos <= 1.0) {
    let pxSplit = splitPos * cfg.misc.z;
    if (abs(f32(gid.x) + 0.5 - pxSplit) <= 1.0) {
      textureStore(outHdr, gid.xy, vec4f(2.6, 2.0, 0.25, raw.a));
      return;
    }
    if (uSplit < splitPos) {
      textureStore(outHdr, gid.xy, raw);
      return;
    }
  }

  let zC = textureLoad(depthTex, gid.xy, 0);
  if (zC <= 1e-5) {
    textureStore(outHdr, gid.xy, raw);
    return;
  }

  let visC = textureLoad(visTex, gid.xy, 0).r;
  let groupC = decodeMatId(visC, zC);
  let maskW = clamp(getMatMask(groupC), 0.0, 1.0);

  // Guard transparent glass/water pixels so they never inherit background visTex material IDs.
  var revealW = 1.0;
  if (cfg.misc.y > 0.5) {
    let rv = textureLoad(revealTex, gid.xy, 0).r;
    revealW = smoothstep(0.65, 0.98, rv);
  }
  let effMask = maskW * revealW;
  if (effMask <= 0.002) {
    textureStore(outHdr, gid.xy, raw);
    return;
  }

  let nrmPacked = textureLoad(normalTex, gid.xy, 0);
  let N = decodeNormalOctY(nrmPacked.rg);
  let roughness = clamp(nrmPacked.b, 0.04, 1.0);

  let rawC = raw.rgb;
  let emitCap = max(cfg.knobs.w, 0.5);

  // Smooth emissive bypass using PEAK channel so pure red taillights & blue neon stay bit-exact!
  let isMesh = groupC < 256u;
  var matEmitPeak = 0.0;
  var metallic = 0.0;
  var clearcoat = 0.0;
  var isFoliageSSS = false;
  if (isMesh) {
    let mat = materials.items[groupC];
    matEmitPeak = peak(mat.emissiveRough.rgb);
    metallic = clamp(mat.pbrParams.x, 0.0, 1.0);
    clearcoat = clamp(mat.pbrParams.w, 0.0, 2.0);
    isFoliageSSS = ((mat.texLayers.w & 7) == 5) && metallic < 0.2;
  }
  let emitBypass = max(smoothstep(emitCap * 0.65, emitCap * 1.15, peak(rawC)), smoothstep(0.45, 0.95, matEmitPeak));
  let structW = max(cfg.knobs.x, 0.0) * effMask * (1.0 - emitBypass);
  let toneW = max(cfg.knobs.y, 0.0) * effMask * (1.0 - emitBypass);
  let denoiseAmt = clamp(cfg.knobs.z, 0.0, 1.0) * effMask * (1.0 - emitBypass);

  if (structW <= 0.002 && toneW <= 0.002 && denoiseAmt <= 0.002) {
    textureStore(outHdr, gid.xy, raw);
    return;
  }

  let maxP = vec2i(i32(rw) - 1, i32(rh) - 1);
  let safeC = softClampHdr(rawC, emitCap);
  let lumaSafeC = luma(safeC);

  // 1) Cross-material / depth-seam micro-contact darkening (±2 px) + 5x5 visTex-locked bilateral filter.
  //    In Reverse-Z, z_j > z_i means neighbor j is closer to the camera (occluder in front of i).
  var bilSum = safeC * 1.0;
  var bilW = 1.0;
  var detailSum = vec3f(0.0);
  var detailW = 0.0;
  var contactOcc = 0.0;

  // Approximate metric tolerance scales with Reverse-Z depth so near cars and far buildings behave cleanly.
  let zRelTol = max(zC * 0.14, 1e-4);
  let lumaTol = max(lumaSafeC * 0.35 + 0.08, 0.08);
  let inv2Luma2 = 1.0 / (2.0 * lumaTol * lumaTol);

  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let q = clamp(px + vec2i(dx, dy), vec2i(0), maxP);
      let qU = vec2u(q);
      let zJ = textureLoad(depthTex, qU, 0);
      if (zJ <= 1e-5) { continue; }

      let d2 = f32(dx * dx + dy * dy);
      let spatial = exp(-d2 * 0.28);
      let visJ = textureLoad(visTex, qU, 0).r;
      let groupJ = decodeMatId(visJ, zJ);
      let dz = zJ - zC; // >0 => neighbor is closer (possible contact occluder)

      // Cross-surface micro-contact darkening strictly across different surfaces/materials.
      if (groupJ != groupC && dz > 0.0) {
        let seamRatio = dz / max(zC, 1e-4);
        // Ignore huge foreground silhouettes (e.g. pole against far building); keep tight contact crevices.
        let nearHit = smoothstep(0.002, 0.025, seamRatio) * (1.0 - smoothstep(0.18, 0.65, seamRatio));
        contactOcc = max(contactOcc, nearHit * spatial);
      }

      // Bilateral denoising and micro-clarity stay STRICTLY inside the same semantic group (no seam bleed).
      if (groupJ == groupC && abs(dz) < zRelTol) {
        let nJ = decodeNormalOctY(textureLoad(normalTex, qU, 0).rg);
        let nw = pow(max(dot(N, nJ), 0.0), 10.0);
        let colJ = softClampHdr(textureLoad(hdrTex, qU, 0).rgb, emitCap);
        let dl = luma(colJ) - lumaSafeC;
        let rwgt = exp(-(dl * dl) * inv2Luma2);
        let w = spatial * nw * rwgt;
        bilSum += colJ * w;
        bilW += w;
        if (d2 <= 2.0) {
          detailSum += colJ * nw;
          detailW += nw;
        }
      }
    }
  }

  let denoised = bilSum / max(bilW, 1e-4);
  var col = mix(rawC, denoised, denoiseAmt * 0.72);

  // 2) Micro-clarity (edge-locked within same matId, zero halo across seams) + cross-mat contact shadow.
  if (detailW > 0.01) {
    let localMean = detailSum / detailW;
    let hiFreq = clamp(safeC - localMean, vec3f(-0.18), vec3f(0.18));
    // Boost micro-texture gently without amplifying raw fireflies
    col += hiFreq * (0.38 * structW * (1.0 - roughness * 0.35));
  }
  let contactFactor = 1.0 - clamp(contactOcc * 0.34 * structW, 0.0, 0.42);
  col *= contactFactor;

  let uv = (vec2f(gid.xy) + 0.5) / vec2f(cfg.misc.z, cfg.misc.w);
  let worldPos = worldFromDepth(uv, zC);
  let V = normalize(frame.camPosTime.xyz - worldPos);
  let L = normalize(frame.sunDirInt.xyz);
  let sunKey = clamp(frame.sunDirInt.w * 0.28, 0.08, 1.0);
  let ndv = clamp(dot(N, V), 0.0, 1.0);

  // 3) Honest flag-gated analytic material enrichment (Tone knob):
  //    Never touch highlights above emitCap — roll off gracefully so taillights/white paint keep natural hue.
  let hlGuard = 1.0 - smoothstep(emitCap * 0.55, emitCap * 1.1, peak(col));
  let effTone = toneW * hlGuard;

  if (effTone > 0.002) {
    if (isFoliageSSS) {
      let backLit = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0);
      let wrap = clamp((dot(N, L) + 0.45) / 1.45, 0.0, 1.0);
      let sssTint = max(safeC, vec3f(0.02)) * vec3f(1.22, 1.15, 0.62);
      col += sssTint * (backLit * 0.38 + wrap * 0.14) * sunKey * effTone;
    }

    if (clearcoat > 0.05 || (metallic > 0.45 && roughness < 0.45)) {
      let fresnel = pow(1.0 - ndv, 4.0);
      let specMask = clamp(clearcoat * 0.55 + metallic * 0.45, 0.0, 1.0) * (1.0 - roughness * 0.85);
      let sheenGain = 1.0 + fresnel * specMask * 0.22 * effTone;
      col *= sheenGain;
    }

    let lumNow = luma(col);
    let midWeight = smoothstep(0.02, 0.18, lumNow) * (1.0 - smoothstep(0.65, 1.35, lumNow));
    let richGain = mix(1.0, 1.0 + 0.14 * clamp(effTone, 0.0, 1.5), midWeight);
    col *= richGain;
  }

  col = max(col, vec3f(0.0));
  textureStore(outHdr, gid.xy, vec4f(col, raw.a));
}
`;

export class VisEnrichPlugin {
  /**
   * @param {object} [opts]
   * @param {boolean} [opts.enabled=false] Opt-in flag; false = zero GPU work / zero copies.
   * @param {number}  [opts.structure=1.0] Micro-contact darkening + edge-locked micro-clarity (0..2).
   * @param {number}  [opts.tone=1.0] Material-gated SSS/clearcoat/midtone enrichment (0..2).
   * @param {number}  [opts.denoise=0.45] VisTex-locked 5x5 bilateral denoise strength (0..1).
   * @param {number}  [opts.emissiveBypass=1.6] Luminance threshold for emissive bypass.
   * @param {number}  [opts.splitPos=-1] -1 for full-screen, or 0..1 for live A/B split-screen.
   */
  constructor(opts = {}) {
    this.name = 'vis-enrich';
    this.requiresHDR = true;
    this.requiresNormals = true;

    this.enabled = opts.enabled ?? false;
    this.structure = opts.structure ?? 1.0;
    this.tone = opts.tone ?? 1.0;
    this.denoise = opts.denoise ?? 0.45;
    this.emissiveBypass = opts.emissiveBypass ?? 1.6;
    this.splitPos = opts.splitPos ?? -1;

    // 256 per-material semantic mask weights (1.0 = active, 0.0 = untouched)
    this._matMasks = new Float32Array(256);
    this._matMasks.fill(1.0);

    // UBO layout: knobs (vec4) + misc (vec4) + matMasks (64 * vec4) = 264 floats = 1056 bytes
    this._uboData = new Float32Array(264);
    this._uboDirty = true;

    this.r = null;
    this.pipe = null;
    this.ubo = null;
    this._outTex = null;
    this._outView = null;
    this._dummyReveal = null;
    this._dummyRevealView = null;
    this._bg = null;
    this._bgKey = '';
  }

  setMaterialMask(matId, weight) {
    const id = matId | 0;
    if (id < 0 || id >= 256) return;
    this._matMasks[id] = Math.max(0, Math.min(1, weight));
    this._uboDirty = true;
  }

  resetMaterialMasks(value = 1.0) {
    this._matMasks.fill(Math.max(0, Math.min(1, value)));
    this._uboDirty = true;
  }

  async init(engine) {
    const r = engine?.renderer || engine;
    if (!r?.device) throw new Error('VisEnrichPlugin.init(engine) requires an Engine with an active WebGPU device');
    this.r = r;
    const d = r.device;

    const mod = d.createShaderModule({ code: SHADER_VIS_ENRICH, label: 'vis-enrich-cs' });
    this.pipe = await d.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod, entryPoint: 'vis_enrich_cs' },
    });

    this.ubo = d.createBuffer({
      size: this._uboData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._dummyReveal = d.createTexture({
      size: [1, 1],
      format: 'r8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    d.queue.writeTexture({ texture: this._dummyReveal }, new Uint8Array([255]), { bytesPerRow: 1 }, [1, 1]);
    this._dummyRevealView = this._dummyReveal.createView();

    this.onResize(r.allocW || r.width || 2, r.allocH || r.height || 2);
  }

  onResize(allocW, allocH) {
    if (!this.r?.device) return;
    const w = Math.max(2, allocW | 0);
    const h = Math.max(2, allocH | 0);
    this._outTex?.destroy();
    this._outTex = this.r.device.createTexture({
      size: [w, h],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    this._outView = this._outTex.createView();
    this._bg = null;
    this._bgKey = '';
  }

  _writeUbo(rw, rh, hasReveal) {
    const f = this._uboData;
    f[0] = this.structure;
    f[1] = this.tone;
    f[2] = this.denoise;
    f[3] = this.emissiveBypass;
    f[4] = this.splitPos;
    f[5] = hasReveal ? 1.0 : 0.0;
    f[6] = rw;
    f[7] = rh;
    f.set(this._matMasks, 8);
    this.r.device.queue.writeBuffer(this.ubo, 0, f);
    this._uboDirty = false;
  }

  _getBindGroup(revealTex) {
    const r = this.r;
    const rev = revealTex || this._dummyReveal;
    const key = [
      r.hdrTex, r.depthTex, r.visTex, r.normalTex, rev,
      r.visAndOccBuf, r.instanceBuf, r.clusterBuf, r.matUbo, this._outTex,
    ];
    const sig = key.map((x, i) => (x ? `${i}:${x === rev ? (revealTex ? 'R' : 'D') : 'ok'}` : `${i}:0`)).join('|');
    if (this._bg && this._bgKey === sig &&
        this._bgRefs?.[0] === r.hdrTex &&
        this._bgRefs?.[1] === r.depthTex &&
        this._bgRefs?.[2] === r.visTex &&
        this._bgRefs?.[3] === r.normalTex &&
        this._bgRefs?.[4] === rev &&
        this._bgRefs?.[5] === r.visAndOccBuf &&
        this._bgRefs?.[6] === r.instanceBuf &&
        this._bgRefs?.[7] === r.clusterBuf &&
        this._bgRefs?.[8] === r.matUbo &&
        this._bgRefs?.[9] === this._outTex) {
      return this._bg;
    }
    this._bg = r._bg(this.pipe, 0, [
      [0, r.frameUbo],
      [1, this.ubo],
      [2, r.hdrTex.createView()],
      [3, r.depthView || r.depthTex.createView()],
      [4, r.visTex.createView()],
      [5, r.normalView || r.normalTex.createView()],
      [6, rev === this._dummyReveal ? this._dummyRevealView : rev.createView()],
      [7, r.visAndOccBuf],
      [8, r.instanceBuf],
      [9, r.clusterBuf],
      [10, r.matUbo],
      [11, this._outView],
    ]);
    this._bgKey = sig;
    this._bgRefs = key;
    return this._bg;
  }

  onAfterOpaque(enc) {
    if (!this.enabled || !this.pipe || !this._outTex || !this.r?.hdrTex || !this.r?.normalTex) return;
    if (!this.r.visAndOccBuf || !this.r.instanceBuf || !this.r.clusterBuf || !this.r.matUbo) return;

    const r = this.r;
    const rw = r.renderW || r.width || 2;
    const rh = r.renderH || r.height || 2;
    const transPlugin = r.plugins.find((p) => p.revealTex);
    const revealTex = transPlugin?.revealTex || null;

    this._writeUbo(rw, rh, Boolean(revealTex));

    const cp = enc.beginComputePass({ label: 'vis-enrich-pass' });
    cp.setPipeline(this.pipe);
    cp.setBindGroup(0, this._getBindGroup(revealTex));
    cp.dispatchWorkgroups(Math.ceil(rw / 8), Math.ceil(rh / 8), 1);
    cp.end();

    enc.copyTextureToTexture(
      { texture: this._outTex },
      { texture: r.hdrTex },
      [Math.min(rw, this._outTex.width, r.hdrTex.width), Math.min(rh, this._outTex.height, r.hdrTex.height), 1],
    );
  }

  dispose() {
    this._outTex?.destroy();
    this._dummyReveal?.destroy();
    this.ubo?.destroy();
    this._outTex = null;
    this._outView = null;
    this._dummyReveal = null;
    this._dummyRevealView = null;
    this.ubo = null;
    this._bg = null;
    this._bgRefs = null;
  }

  destroy() { this.dispose(); }
}
