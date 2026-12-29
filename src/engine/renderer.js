/**
 * Nano3D Production WebGPU Renderer (Core v2 — Extensible Micro-Kernel):
 * - Bindless Mega-Buffer + texture_2d_array (AVIF -> GPU Mipmaps)
 * - Two-Phase Reverse-Z Hi-Z Occlusion + Alpha-Mask Foliage Cutout + 1..3 Cascade Shadow Array
 * - Composable Plugin Hooks: CSM, Transparent/OIT, GPU Compute Particles, PostFX (GTAO/Bloom/AgX/FXAA)
 */
import { mat4LookAt, mat4Mul, mat4OrthoWebGPU } from './math.js';
import { INSTANCE_STRIDE_F32 } from './scene-soa.js';
import {
  SHADER_CULL, SHADER_CLUSTER_CULL, SHADER_UTILS, SHADER_VIS_AND_SHADOW, SHADER_RESOLVE,
} from './shaders.wgsl.js';

const MAX_MATERIALS = 128;
const MAX_LIGHTS = 64;
const SHADOW_SIZE = 2048;
const FRAME_UBO_BYTES = 592;
const F32 = Float32Array, U32 = Uint32Array;
const _f32 = new F32(1);
const _u32 = new U32(_f32.buffer);
const f2u = (v) => ((_f32[0] = v), _u32[0]);

export class WebGPURenderer {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.texSize = opts.texSize ?? 512;
    this.maxTexLayers = opts.maxTexLayers ?? 64;
    this.maxEntities = opts.maxEntities ?? 16384;
    this.maxBones = opts.maxBones ?? 32768;
    this.maxClustersPerFrame = opts.maxClustersPerFrame ?? 262144;
    this.renderScale = opts.renderScale ?? 1.0;
    this.lodErrorPx = opts.lodErrorPx ?? 2.0;
    this.debugMode = 0;
    this.hdrMode = false;
    this.dxt5nm = false;
    this.texFormat = 'rgba8unorm';
    this.texCompressor = null;

    this.sunDir = new F32([0.55, 0.82, 0.42]);
    this.sunColor = new F32([1.0, 0.96, 0.88]);
    this.sunIntensity = 3.2;
    this.ambientIntensity = 0.85;
    this.shadowRadius = opts.shadowRadius ?? 55;

    this.lights = [];
    this._lightsDirty = true;
    this.plugins = [];

    this._physArr = [];
    this._cornerArr = [];
    this._indexArr = [];
    this._clusterArr = [];
    this._boneBoundArr = [];
    this._meshArr = [];
    this._meshInfos = [];
    this._matData = new ArrayBuffer(MAX_MATERIALS * 64);
    this._matF32 = new F32(this._matData);
    this._matI32 = new Int32Array(this._matData);
    this._matAlpha = new Uint8Array(MAX_MATERIALS);
    this._matCnt = 0;
    this._freeMats = [];
    this._texCur = 0;
    this._usedTexCnt = 0;
    this._freeTexLayers = [];
    this._megaDirty = false;
    this._matDirty = true;
    this.isDeviceLost = false;
    this.onDeviceLost = null;

    this.stats = {
      drawCalls: 2, shadowDrawCalls: 1, totalClusters: 0, visibleClusters: 0,
      hizOccluded: 0, frustumCulled: 0, p2Rescued: 0, gpuMs: 0, cpuEncodeMs: 0,
      texFormat: 'rgba8unorm', vramTexturesMB: 0, vramTexturesUsedMB: 0,
      vramSavedMB: 0, vramSavedUsedMB: 0, texLayersUsed: 0, texLayersAllocated: this.maxTexLayers,
      compressMs: 0, lod0: 0, lod1: 0, lod2: 0, impostors: 0,
    };

    this._frameBuf = new ArrayBuffer(FRAME_UBO_BYTES);
    this._frameF32 = new F32(this._frameBuf);
    this._frameU32 = new U32(this._frameBuf);
    this._prevViewProj = new F32(16);
    this._hasPrevVP = false;
    this._csmMatrices = [new F32(16), new F32(16), new F32(16)];
    this._csmSplits = new F32([18, 68, 240, 1]);
    this._lightView = new F32(16);
    this._lightProj = new F32(16);

    this._ctrlReset = new U32(40);
    for (const k of [0, 4, 8, 28, 32, 36]) this._ctrlReset[k] = 384;
    this._readbackPending = false;
    this._frameNum = 0;
  }

  async init() {
    if (!navigator.gpu) throw new Error('No WebGPU');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No GPU adapter');

    const features = [];
    this._hasTs = adapter.features.has('timestamp-query');
    this.supportsBC = adapter.features.has('texture-compression-bc');
    this.supportsETC2 = adapter.features.has('texture-compression-etc2');
    if (this._hasTs) features.push('timestamp-query');
    if (this.supportsBC) features.push('texture-compression-bc');
    if (this.supportsETC2) features.push('texture-compression-etc2');

    this.device = await adapter.requestDevice({ requiredFeatures: features });
    this.device.lost.then((info) => {
      this.isDeviceLost = true;
      this.onDeviceLost?.(info);
    });
    this.context = this.canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });

    const d = this.device;
    const U = GPUBufferUsage, T = GPUTextureUsage;
    const mkB = (size, usage) => d.createBuffer({ size, usage });
    this.frameUbo = mkB(FRAME_UBO_BYTES, U.UNIFORM | U.COPY_DST);
    this.matUbo = mkB(MAX_MATERIALS * 64, U.UNIFORM | U.COPY_DST);
    this.lightUbo = mkB(MAX_LIGHTS * 32, U.UNIFORM | U.COPY_DST);
    this.ctrlArgs = mkB(160, U.STORAGE | U.INDIRECT | U.COPY_DST | U.COPY_SRC);
    this.dispArgs = mkB(48, U.STORAGE | U.INDIRECT | U.COPY_DST);
    this._ctrlReadback = mkB(160, U.MAP_READ | U.COPY_DST);

    const shCap = Math.floor(this.maxClustersPerFrame / 3);
    const mkU4 = (arr) => { const b = mkB(16, U.UNIFORM | U.COPY_DST); d.queue.writeBuffer(b, 0, new Uint32Array(arr)); return b; };
    this._cascadeUbos = [[0, 9, 0, shCap], [1, 33, shCap, shCap], [2, 37, shCap * 2, shCap]].map(mkU4);
    this._visP1Ubo = mkU4([0, 0, 0, 0]);
    this._visP2Ubo = mkU4([0, 0, this.maxClustersPerFrame - 65536, 0]);
    this._visMaskUbo = mkU4([0, 0, this.maxClustersPerFrame - 16384, 0]);

    this.instanceBuf = mkB(this.maxEntities * INSTANCE_STRIDE_F32 * 4, U.STORAGE | U.COPY_DST);
    this.boneBuf = mkB(Math.max(64, this.maxBones * 64), U.STORAGE | U.COPY_DST);
    this.candQueueBuf = mkB(this.maxClustersPerFrame * 8, U.STORAGE);
    this.visAndOccBuf = mkB(this.maxClustersPerFrame * 16, U.STORAGE);
    this.shadowQueueBuf = mkB(this.maxClustersPerFrame * 8, U.STORAGE);

    if (this._hasTs) {
      this._querySet = d.createQuerySet({ type: 'timestamp', count: 2 });
      this._queryResolveBuf = mkB(16, U.QUERY_RESOLVE | U.COPY_SRC);
      this._queryReadBuf = mkB(16, U.MAP_READ | U.COPY_DST);
    }

    this.texMips = Math.floor(Math.log2(this.texSize)) + 1;
    this.texArray = d.createTexture({
      size: [this.texSize, this.texSize, this.maxTexLayers], mipLevelCount: this.texMips, format: 'rgba8unorm',
      usage: T.TEXTURE_BINDING | T.STORAGE_BINDING | T.COPY_DST | T.RENDER_ATTACHMENT,
    });
    this.texSampler = d.createSampler({
      addressModeU: 'repeat', addressModeV: 'repeat',
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 16,
    });
    this.shadowTex = d.createTexture({ size: [SHADOW_SIZE, SHADOW_SIZE, 1], format: 'depth32float', usage: T.RENDER_ATTACHMENT | T.TEXTURE_BINDING });
    this.shadowSampler = d.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });

    await this._initPipelines();
    this._ensureDefaultMegaBuffers();
    this._updateTexVramStats();
    this.resize(this.canvas.width || 1280, this.canvas.height || 720);
  }

  async _initPipelines() {
    const d = this.device;
    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };
    const [modCull, modCluster, modUtil, modVis, modRes] = await Promise.all([
      mkMod('cull', SHADER_CULL),
      mkMod('cluster', SHADER_CLUSTER_CULL),
      mkMod('util', SHADER_UTILS),
      mkMod('vis', SHADER_VIS_AND_SHADOW),
      mkMod('resolve', SHADER_RESOLVE),
    ]);

    const mkC = (module, entryPoint) => d.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } });
    const mkVis = (vs, fs) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: modVis, entryPoint: vs },
      fragment: { module: modVis, entryPoint: fs, targets: [{ format: 'r32uint' }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    });
    const mkRes = (format) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: modRes, entryPoint: 'rv' },
      fragment: { module: modRes, entryPoint: 'rf', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });

    const [
      instCull, prepP1, prepP2, clP1, clP2, shCull, hizCopy, hizRed, mipGen,
      visPipe, visMaskPipe, shPipe, resSdr, resHdr,
    ] = await Promise.all([
      mkC(modCull, 'ic'), mkC(modCull, 'p1'), mkC(modCull, 'p2'),
      mkC(modCluster, 'c1'), mkC(modCluster, 'c2'), mkC(modCluster, 'sc'),
      mkC(modUtil, 'hc'), mkC(modUtil, 'hr'), mkC(modUtil, 'mg'),
      mkVis('vv', 'vf'), mkVis('mv', 'mf'),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: modVis, entryPoint: 'shv' },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 1.5 },
      }),
      mkRes(this.format), mkRes('rgba16float'),
    ]);

    this._pInstCull = instCull; this._pPrepP1 = prepP1; this._pPrepP2 = prepP2;
    this._pClP1 = clP1; this._pClP2 = clP2; this._pShCull = shCull;
    this._pHizCopy = hizCopy; this._pHizRed = hizRed; this._pMipGen = mipGen;
    this._pVis = visPipe; this._pVisMask = visMaskPipe; this._pShadow = shPipe;
    this._pResolveSdr = resSdr; this._pResolveHdr = resHdr;
    this._pResolve = resSdr;

    this._bgShCascadeCull = this._cascadeUbos.map((u) => this._bg(this._pShCull, 1, [[0, u]]));
    this._bgShCascadeDraw = this._cascadeUbos.map((u) => this._bg(this._pShadow, 1, [[3, u]]));
    this._bgVisP1Param = this._bg(this._pVis, 1, [[3, this._visP1Ubo]]);
    this._bgVisP2Param = this._bg(this._pVis, 1, [[3, this._visP2Ubo]]);
    this._mkVisMaskBg();
  }

  _v(t, d) { return t.createView(d); }
  _v2a(t) { return this._v(t, { dimension: '2d-array' }); }

  _mkVisMaskBg() {
    this._bgVisMaskMat = this._bg(this._pVisMask, 1, [
      [0, this.matUbo], [1, this._v2a(this.texArray)], [2, this.texSampler], [3, this._visMaskUbo],
    ]);
  }

  attachPlugin(plugin) {
    this.plugins.push(plugin);
    if (plugin.requiresHDR) {
      this.hdrMode = true;
      this._pResolve = this._pResolveHdr;
      this._rebuildScreenBindGroups();
      this._rebuildMegaBindGroups();
    }
    if (this.width && this.height) plugin.onResize?.(this.renderW, this.renderH, this.width, this.height);
  }

  setShadowTextureArray(tex, cascadeCount) {
    this.shadowTex?.destroy();
    this.shadowTex = tex;
    this._csmSplits[3] = cascadeCount;
    this.stats.shadowDrawCalls = cascadeCount;
    if (this.depthTex) this._rebuildScreenBindGroups();
  }

  setTextureArray(tex, format, dxt5nm = false) {
    this.texArray?.destroy();
    this.texArray = tex;
    this.texFormat = format;
    this.dxt5nm = !!dxt5nm;
    this.stats.texFormat = format;
    this._updateTexVramStats();
    if (this._pVisMask) this._mkVisMaskBg();
    if (this.depthTex) this._rebuildScreenBindGroups();
    for (const p of this.plugins) p.onTextureArrayRebuilt?.();
  }

  setRenderScale(scale) {
    const s = Math.max(0.5, Math.min(1.0, scale));
    if (Math.abs(s - this.renderScale) < 0.01) return;
    this.renderScale = s;
    const w = this.width, h = this.height;
    this.width = 0; // force resize rebuild
    this.resize(w, h);
  }

  _ensureDefaultMegaBuffers() {
    const mk = () => this.device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.megaPhysBuf = mk(); this.megaCornerBuf = mk(); this.megaIndexBuf = mk();
    this.clusterBuf = mk(); this.boneBoundBuf = mk(); this.meshMetaBuf = mk();
  }

  resize(width, height) {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    const rw = Math.max(2, Math.floor(w * this.renderScale));
    const rh = Math.max(2, Math.floor(h * this.renderScale));
    if (this.width === w && this.height === h && this.renderW === rw && this.renderH === rh) return;
    this.width = w; this.height = h;
    this.renderW = rw; this.renderH = rh;
    this.canvas.width = w; this.canvas.height = h;

    this.depthTex?.destroy();
    this.visTex?.destroy();
    this.hizTex?.destroy();
    this.hdrTex?.destroy();

    const d = this.device, T = GPUTextureUsage;
    const u = (a, b, c) => d.createTexture({ size: a, format: b, usage: c });
    this.depthTex = u([rw, rh], 'depth32float', T.RENDER_ATTACHMENT | T.TEXTURE_BINDING);
    this.visTex = u([rw, rh], 'r32uint', T.RENDER_ATTACHMENT | T.TEXTURE_BINDING);
    this.hdrTex = u([rw, rh], 'rgba16float', T.RENDER_ATTACHMENT | T.TEXTURE_BINDING | T.STORAGE_BINDING);

    this.hizW = Math.max(2, 1 << Math.floor(Math.log2(Math.max(2, rw >> 1))));
    this.hizH = Math.max(2, 1 << Math.floor(Math.log2(Math.max(2, rh >> 1))));
    this.hizMips = Math.floor(Math.log2(Math.max(this.hizW, this.hizH))) + 1;
    this.hizTex = d.createTexture({
      size: [this.hizW, this.hizH], mipLevelCount: this.hizMips, format: 'r32float',
      usage: T.TEXTURE_BINDING | T.STORAGE_BINDING | T.COPY_DST,
    });

    this._rebuildScreenBindGroups();
    this._rebuildMegaBindGroups();
    for (const p of this.plugins) p.onResize?.(rw, rh, w, h);
  }

  _bg(pipe, grp, pairs) {
    return this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(grp),
      entries: pairs.map(([binding, r]) => ({ binding, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
    });
  }

  _rebuildScreenBindGroups() {
    if (!this.hizTex) return;
    const hm = (m) => this._v(this.hizTex, { baseMipLevel: m, mipLevelCount: 1 });
    this._bgHizCopy = this._bg(this._pHizCopy, 0, [[0, this._v(this.depthTex)], [1, hm(0)]]);
    this._bgHizReduce = [];
    for (let m = 1; m < this.hizMips; m++) this._bgHizReduce.push(this._bg(this._pHizRed, 0, [[0, hm(m - 1)], [1, hm(m)]]));
    this._bgResolveTex = this._bg(this._pResolve, 1, [
      [0, this._v(this.visTex)], [1, this._v2a(this.texArray)], [2, this.texSampler],
      [3, this._v2a(this.shadowTex)], [4, this.shadowSampler],
    ]);
  }

  _rebuildMegaBindGroups() {
    if (!this.hizTex) return;
    const hv = this.hizTex.createView();
    const { frameUbo: fu, instanceBuf: ib, clusterBuf: cb, boneBoundBuf: bb, boneBuf: bn, candQueueBuf: cq, visAndOccBuf: vo, ctrlArgs: ca, dispArgs: da } = this;
    this._bgInstCull = this._bg(this._pInstCull, 0, [[0, fu], [1, ib], [2, this.meshMetaBuf], [3, cq], [4, ca]]);
    this._bgPrepP1 = this._bg(this._pPrepP1, 0, [[0, fu], [4, ca], [5, da]]);
    this._bgPrepP2 = this._bg(this._pPrepP2, 0, [[0, fu], [4, ca], [5, da]]);
    this._bgClP1 = this._bg(this._pClP1, 0, [[0, fu], [1, ib], [2, cb], [3, bb], [4, bn], [5, cq], [6, vo], [7, ca], [8, hv]]);
    this._bgClP2 = this._bg(this._pClP2, 0, [[0, fu], [1, ib], [2, cb], [3, bb], [4, bn], [6, vo], [7, ca], [8, hv]]);
    this._bgShCull = this._bg(this._pShCull, 0, [[0, fu], [1, ib], [2, cb], [3, bb], [4, bn], [5, cq], [6, this.shadowQueueBuf], [7, ca]]);
    const gb = [[0, fu], [1, this.megaPhysBuf], [2, this.megaCornerBuf], [3, this.megaIndexBuf], [4, cb], [5, ib], [6, bn]];
    this._bgVis = this._bg(this._pVis, 0, [...gb, [7, vo]]);
    this._bgVisMask = this._bg(this._pVisMask, 0, [...gb, [7, vo]]);
    this._bgShadow = this._bg(this._pShadow, 0, [...gb, [7, this.shadowQueueBuf]]);
    this._bgResolveGeo = this._bg(this._pResolve, 0, [
      [0, fu], [1, this.matUbo], [2, this.lightUbo],
      [3, this.megaPhysBuf], [4, this.megaCornerBuf], [5, this.megaIndexBuf],
      [6, cb], [7, ib], [8, bn], [9, vo],
    ]);
  }

  async uploadTextureBlob(texEntry) {
    let layer;
    if (this._freeTexLayers.length) layer = this._freeTexLayers.pop();
    else {
      if (this._texCur >= this.maxTexLayers) throw new Error('Max tex');
      layer = this._texCur++;
    }
    this._usedTexCnt++;
    const bitmap = await createImageBitmap(new Blob([texEntry.bytes], { type: texEntry.mimeType }), {
      resizeWidth: this.texSize, resizeHeight: this.texSize, resizeQuality: 'high', colorSpaceConversion: 'none',
    });

    if (this.texCompressor) {
      const t0 = performance.now();
      this.texCompressor.compressBitmapToLayer(bitmap, layer, texEntry.usage ?? 0);
      this.stats.compressMs += performance.now() - t0;
      bitmap.close();
      this._updateTexVramStats();
      return layer;
    }

    this.device.queue.copyExternalImageToTexture(
      { source: bitmap },
      { texture: this.texArray, origin: [0, 0, layer], mipLevel: 0 },
      [this.texSize, this.texSize, 1],
    );
    bitmap.close();

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this._pMipGen);
    let dim = this.texSize;
    const mv = (m) => this._v(this.texArray, { dimension: '2d', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
    for (let m = 1; m < this.texMips; m++) {
      dim = Math.max(1, dim >> 1);
      pass.setBindGroup(0, this._bg(this._pMipGen, 0, [[0, mv(m - 1)], [1, mv(m)]]));
      pass.dispatchWorkgroups(Math.ceil(dim / 8), Math.ceil(dim / 8), 1);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this._updateTexVramStats();
    return layer;
  }

  _updateTexVramStats() {
    let rawLayer = 0, curLayer = 0;
    const isBc1 = this.texFormat === 'bc1-rgba-unorm';
    const isComp = this.texFormat !== 'rgba8unorm';
    for (let m = 0; m < this.texMips; m++) {
      const d = Math.max(1, this.texSize >> m);
      rawLayer += d * d * 4;
      const b = Math.max(1, (d + 3) >> 2);
      curLayer += isComp ? b * b * (isBc1 ? 8 : 16) : d * d * 4;
    }
    const alloc = this.maxTexLayers, used = this._usedTexCnt;
    this.stats.texLayersUsed = used;
    this.stats.texLayersAllocated = alloc;
    this.stats.vramTexturesMB = +((alloc * curLayer) / 1048576).toFixed(2);
    this.stats.vramTexturesUsedMB = +((used * curLayer) / 1048576).toFixed(2);
    this.stats.vramSavedMB = +((alloc * (rawLayer - curLayer)) / 1048576).toFixed(2);
    this.stats.vramSavedUsedMB = +((used * (rawLayer - curLayer)) / 1048576).toFixed(2);
  }

  addMaterial(mat, texLayerMap) {
    let id;
    if (this._freeMats.length) id = this._freeMats.pop();
    else {
      if (this._matCnt >= MAX_MATERIALS) throw new Error('Max mat');
      id = this._matCnt++;
    }
    const o = id * 16;
    const f = this._matF32, i32 = this._matI32;
    f[o] = mat.baseColor[0]; f[o + 1] = mat.baseColor[1]; f[o + 2] = mat.baseColor[2]; f[o + 3] = mat.baseColor[3];
    f[o + 4] = mat.emissive[0]; f[o + 5] = mat.emissive[1]; f[o + 6] = mat.emissive[2]; f[o + 7] = mat.roughness;
    f[o + 8] = mat.metallic; f[o + 9] = mat.normalScale; f[o + 10] = mat.alphaCutoff; f[o + 11] = 1.0;
    i32[o + 12] = mat.albedoTex >= 0 ? texLayerMap[mat.albedoTex] : -1;
    i32[o + 13] = mat.normalTex >= 0 ? texLayerMap[mat.normalTex] : -1;
    i32[o + 14] = mat.ormTex >= 0 ? texLayerMap[mat.ormTex] : -1;
    i32[o + 15] = (mat.alphaMode & 3) | (mat.doubleSided ? 4 : 0);
    this._matAlpha[id] = mat.alphaMode & 3;
    this._matDirty = true;
    return id;
  }

  registerMesh(mesh, materialIdMap, reuseId = -1) {
    const meshId = reuseId >= 0 ? reuseId : (this._meshArr.length >> 4);
    const physBase = this._physArr.length / 5, cornerBase = this._cornerArr.length / 4;
    const pp = mesh.physPositions, ps = mesh.physSkinPacked, cu = mesh.cornersU32;
    for (let i = 0; i < mesh.physCount; i++) {
      this._physArr.push(f2u(pp[i * 4]), f2u(pp[i * 4 + 1]), f2u(pp[i * 4 + 2]), ps[i * 2], ps[i * 2 + 1]);
    }
    for (let i = 0; i < mesh.cornerCount; i++) {
      const o = i * 4;
      this._cornerArr.push((cu[o] + physBase) >>> 0, cu[o + 1], cu[o + 2], cu[o + 3]);
    }

    const byLod = [[], [], []];
    for (const cl of mesh.clusters) byLod[Math.min(2, cl.lodLevel || 0)].push(cl);
    const mn = mesh.bboxMin, mx = mesh.bboxMax;
    const diag = Math.hypot(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]) || 1;
    const cx = (mn[0] + mx[0]) * 0.5, cy = (mn[1] + mx[1]) * 0.5, cz = (mn[2] + mx[2]) * 0.5, radius = diag * 0.5;

    const lodStarts = [0, 0, 0], lodCounts = [0, 0, 0], lodErrs = [0, 0, 0];
    let lodLevels = 1;
    for (let lv = 0; lv < 3; lv++) {
      lodStarts[lv] = this._clusterArr.length / 16;
      lodCounts[lv] = byLod[lv].length;
      if (lodCounts[lv]) lodLevels = lv + 1;
      for (const cl of byLod[lv]) {
        const idxOff = this._indexArr.length;
        for (let k = 0; k < cl.indices.length; k++) this._indexArr.push((cl.indices[k] + cornerBase) >>> 0);
        const bbOff = this._boneBoundArr.length / 8;
        for (const b of cl.activeBones) {
          this._boneBoundArr.push(f2u(b.min[0]), f2u(b.min[1]), f2u(b.min[2]), b.boneIdx >>> 0, f2u(b.max[0]), f2u(b.max[1]), f2u(b.max[2]), 0);
        }
        const ca = cl.coneAxis;
        const cone = (ca[0] & 255) | ((ca[1] & 255) << 8) | ((ca[2] & 255) << 16) | ((cl.coneCutoff & 255) << 24);
        const matId = materialIdMap[cl.materialIdx] ?? 0;
        if (cl.lodErrFrac > lodErrs[lv]) lodErrs[lv] = cl.lodErrFrac;
        this._clusterArr.push(
          f2u(cl.aabbMin[0]), f2u(cl.aabbMin[1]), f2u(cl.aabbMin[2]), cl.triCount >>> 0,
          f2u(cl.aabbMax[0]), f2u(cl.aabbMax[1]), f2u(cl.aabbMax[2]), matId >>> 0,
          idxOff >>> 0, cone >>> 0, bbOff >>> 0, cl.activeBones.length >>> 0,
          meshId >>> 0, (this._matAlpha[matId] ?? 0) >>> 0, lv >>> 0, 0,
        );
      }
    }

    const e1 = lodCounts[1] ? Math.max(diag * 0.008, lodErrs[1] * diag) : 1e9;
    const e2 = lodCounts[2] ? Math.max(e1 * 1.8, lodErrs[2] * diag) : 1e9;
    const meta = [
      lodStarts[0] >>> 0, lodStarts[1] >>> 0, lodStarts[2] >>> 0, 0xffffffff,
      lodCounts[0] >>> 0, lodCounts[1] >>> 0, lodCounts[2] >>> 0, lodLevels >>> 0,
      f2u(e1), f2u(e2), f2u(1e9), f2u(radius), f2u(cx), f2u(cy), f2u(cz), mesh.isSkinned ? 1 : 0,
    ];
    const mo = meshId * 16;
    if (mo + 16 <= this._meshArr.length) for (let k = 0; k < 16; k++) this._meshArr[mo + k] = meta[k];
    else this._meshArr.push(...meta);
    this._meshInfos[meshId] = { meshId, lod0Start: lodStarts[0], lod0Count: lodCounts[0], center: [cx, cy, cz], radius, isSkinned: mesh.isSkinned };
    this._megaDirty = true;
    return meshId;
  }

  unloadAsset(asset, remainingAssets = []) {
    for (const l of asset.texLayers) { this._freeTexLayers.push(l); this._usedTexCnt = Math.max(0, this._usedTexCnt - 1); }
    for (const m of asset.materialIds) this._freeMats.push(m);
    for (const mid of asset.meshIds) {
      const o = mid * 16;
      if (o + 16 <= this._meshArr.length) for (let k = 0; k < 16; k++) this._meshArr[o + k] = 0;
      this._meshInfos[mid] = null;
    }
    this._physArr = []; this._cornerArr = []; this._indexArr = []; this._clusterArr = []; this._boneBoundArr = [];
    for (const a of remainingAssets) {
      for (let i = 0; i < a.meshes.length; i++) this.registerMesh(a.meshes[i], a.materialIds, a.meshIds[i]);
    }
    this._megaDirty = true;
    this._updateTexVramStats();
  }

  setMeshImpostor(meshId, slot, switchDist) {
    const o = meshId * 16;
    if (o + 15 >= this._meshArr.length) return;
    this._meshArr[o + 3] = slot >>> 0;
    this._meshArr[o + 10] = f2u(switchDist);
    this._megaDirty = true;
  }

  flushMegaBuffers() {
    if (this._matDirty) { this.device.queue.writeBuffer(this.matUbo, 0, this._matData); this._matDirty = false; }
    if (!this._megaDirty) return;
    this._megaDirty = false;
    const d = this.device, U = GPUBufferUsage;
    const upload = (arr, oldBuf) => {
      oldBuf?.destroy();
      const u32 = new U32(Math.max(16, arr.length));
      if (arr.length) u32.set(arr);
      const buf = d.createBuffer({ size: u32.byteLength, usage: U.STORAGE | U.COPY_DST });
      d.queue.writeBuffer(buf, 0, u32);
      return buf;
    };
    this.megaPhysBuf = upload(this._physArr, this.megaPhysBuf);
    this.megaCornerBuf = upload(this._cornerArr, this.megaCornerBuf);
    this.megaIndexBuf = upload(this._indexArr, this.megaIndexBuf);
    this.clusterBuf = upload(this._clusterArr, this.clusterBuf);
    this.boneBoundBuf = upload(this._boneBoundArr, this.boneBoundBuf);
    this.meshMetaBuf = upload(this._meshArr, this.meshMetaBuf);
    this._rebuildMegaBindGroups();
    for (const p of this.plugins) p.onMegaRebuilt?.();
  }

  addPointLight(position, color = [1, 0.85, 0.7], intensity = 10, radius = 16) {
    const id = this.lights.length;
    this.lights.push({ position: [...position], color: [...color], intensity, radius });
    this._lightsDirty = true;
    return id;
  }

  render(scene, camera, elapsedSec, dt = 0.016) {
    if (this.isDeviceLost) return;
    const t0 = performance.now();
    this.flushMegaBuffers();

    const d = this.device;
    if (this._lightsDirty) {
      const lb = new F32(MAX_LIGHTS * 8);
      for (let i = 0; i < Math.min(this.lights.length, MAX_LIGHTS); i++) {
        const l = this.lights[i], o = i * 8;
        lb[o] = l.position[0]; lb[o + 1] = l.position[1]; lb[o + 2] = l.position[2]; lb[o + 3] = l.radius;
        lb[o + 4] = l.color[0]; lb[o + 5] = l.color[1]; lb[o + 6] = l.color[2]; lb[o + 7] = l.intensity;
      }
      d.queue.writeBuffer(this.lightUbo, 0, lb);
      this._lightsDirty = false;
    }

    const span = scene.flushTransforms();
    if (span.count > 0) {
      const byteOff = span.minIdx * INSTANCE_STRIDE_F32 * 4;
      d.queue.writeBuffer(this.instanceBuf, byteOff, scene.gpuInstanceBuf, byteOff, span.count * INSTANCE_STRIDE_F32 * 4);
    }
    if (scene.bonesDirty && scene.boneCursor > 0) {
      d.queue.writeBuffer(this.boneBuf, 0, scene.boneMatrices, 0, scene.boneCursor * 16);
      scene.bonesDirty = false;
    }

    // Default single shadow matrix (overwritten if CSMPlugin attaches!)
    const sLen = Math.hypot(this.sunDir[0], this.sunDir[1], this.sunDir[2]) || 1;
    const sx = this.sunDir[0] / sLen, sy = this.sunDir[1] / sLen, sz = this.sunDir[2] / sLen;
    let csmPlugin = null;
    for (const p of this.plugins) {
      p.onBeforeRender?.(scene, camera, elapsedSec, dt);
      if (p.updateCascades) csmPlugin = p;
    }

    if (csmPlugin) {
      csmPlugin.updateCascades(camera, sx, sy, sz, this._csmMatrices, this._csmSplits);
    } else {
      const r = this.shadowRadius;
      const cx = camera.target[0], cy = camera.target[1], cz = camera.target[2];
      mat4LookAt(this._lightView, cx + sx * r * 1.6, cy + sy * r * 1.6, cz + sz * r * 1.6, cx, cy, cz, 0, 1, 0);
      mat4OrthoWebGPU(this._lightProj, -r, r, -r, r, 1.0, r * 4.0);
      mat4Mul(this._csmMatrices[0], 0, this._lightProj, 0, this._lightView, 0);
      this._csmSplits[3] = 1;
    }

    // Pack FrameUniforms (592 bytes = 148 f32/u32)
    const f = this._frameF32, u = this._frameU32;
    if (!this._hasPrevVP) { this._prevViewProj.set(camera.viewProj); this._hasPrevVP = true; }
    f.set(camera.viewProj, 0);
    f.set(this._prevViewProj, 16);
    f.set(camera.invViewProj, 32);
    f.set(this._csmMatrices[0], 48);
    f.set(this._csmMatrices[1], 64);
    f.set(this._csmMatrices[2], 80);
    f.set(this._csmSplits, 96);
    f.set(camera.frustumPlanes, 100);
    f[124] = camera.position[0]; f[125] = camera.position[1]; f[126] = camera.position[2]; f[127] = elapsedSec;
    f[128] = this.renderW; f[129] = this.renderH; f[130] = 1 / this.renderW; f[131] = 1 / this.renderH;
    f[132] = sx; f[133] = sy; f[134] = sz; f[135] = this.sunIntensity;
    f[136] = this.sunColor[0]; f[137] = this.sunColor[1]; f[138] = this.sunColor[2]; f[139] = this.ambientIntensity;
    u[140] = scene.count; u[141] = this.lights.length; u[142] = this.hizW; u[143] = this.hizH;
    const lodBits = (Math.max(1, Math.min(255, Math.round(this.lodErrorPx * 10))) & 255) << 8;
    const modeFlags = (this.debugMode & 15) | (this.hdrMode ? 16 : 0) | (this.dxt5nm ? 32 : 0) | lodBits;
    u[144] = this.hizMips; u[145] = modeFlags; u[146] = this.maxClustersPerFrame; u[147] = this.maxClustersPerFrame;
    d.queue.writeBuffer(this.frameUbo, 0, this._frameBuf);
    d.queue.writeBuffer(this.ctrlArgs, 0, this._ctrlReset);
    this._prevViewProj.set(camera.viewProj);

    const enc = d.createCommandEncoder();
    const recordTs = this._hasTs && !this._readbackPending && (this._frameNum % 15 === 0);
    const numCascades = Math.max(1, Math.min(3, this._csmSplits[3] | 0));

    // 1. Instance Cull -> Prepare P1/Shadow Dispatch -> Cluster Cull Phase 1 + Shadow Cull (1 or 3 cascades!)
    {
      const cp = enc.beginComputePass(recordTs ? { timestampWrites: { querySet: this._querySet, beginningOfPassWriteIndex: 0 } } : undefined);
      cp.setPipeline(this._pInstCull);
      cp.setBindGroup(0, this._bgInstCull);
      cp.dispatchWorkgroups(Math.ceil(Math.max(1, scene.count) / 64), 1, 1);

      cp.setPipeline(this._pPrepP1);
      cp.setBindGroup(0, this._bgPrepP1);
      cp.dispatchWorkgroups(1, 1, 1);

      cp.setPipeline(this._pClP1);
      cp.setBindGroup(0, this._bgClP1);
      cp.dispatchWorkgroupsIndirect(this.dispArgs, 0);

      cp.setPipeline(this._pShCull);
      cp.setBindGroup(0, this._bgShCull);
      for (let c = 0; c < numCascades; c++) {
        cp.setBindGroup(1, this._bgShCascadeCull[c]);
        cp.dispatchWorkgroupsIndirect(this.dispArgs, 24);
      }
      cp.end();
    }

    // 2. Shadow Map Passes (1 layer in bare core, 3 texel-snapped cascades with CSMPlugin!)
    const shArgOffsets = [32, 128, 144];
    const vv = this._v(this.visTex), dv = this._v(this.depthTex);
    for (let c = 0; c < numCascades; c++) {
      const sp = enc.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
          view: this._v(this.shadowTex, { dimension: '2d', baseArrayLayer: c, arrayLayerCount: 1 }),
          depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store',
        },
      });
      sp.setPipeline(this._pShadow);
      sp.setBindGroup(0, this._bgShadow);
      sp.setBindGroup(1, this._bgShCascadeDraw[c]);
      sp.drawIndirect(this.ctrlArgs, shArgOffsets[c]);
      sp.end();
    }

    // 3. Visibility Buffer Phase 1 (Opaque Early-Z + Alpha-Mask Cutout Foliage!)
    {
      const vp1 = enc.beginRenderPass({
        colorAttachments: [{ view: vv, clearValue: { r: 0xffffffff, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: dv, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      vp1.setPipeline(this._pVis);
      vp1.setBindGroup(0, this._bgVis);
      vp1.setBindGroup(1, this._bgVisP1Param);
      vp1.drawIndirect(this.ctrlArgs, 0);

      vp1.setPipeline(this._pVisMask);
      vp1.setBindGroup(0, this._bgVisMask);
      vp1.setBindGroup(1, this._bgVisMaskMat);
      vp1.drawIndirect(this.ctrlArgs, 112);
      vp1.end();
    }

    // 4. Fresh Hi-Z Pyramid + Prepare P2 + Cluster Cull Phase 2 (Disocclusion)
    this._encodeHizBuild(enc);
    {
      const cp2 = enc.beginComputePass();
      cp2.setPipeline(this._pPrepP2);
      cp2.setBindGroup(0, this._bgPrepP2);
      cp2.dispatchWorkgroups(1, 1, 1);

      cp2.setPipeline(this._pClP2);
      cp2.setBindGroup(0, this._bgClP2);
      cp2.dispatchWorkgroupsIndirect(this.dispArgs, 12);
      cp2.end();
    }

    // 5. Visibility Buffer Phase 2 (0 pop-in disocclusion fill!)
    {
      const vp2 = enc.beginRenderPass({
        colorAttachments: [{ view: vv, loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: dv, depthLoadOp: 'load', depthStoreOp: 'store' },
      });
      vp2.setPipeline(this._pVis);
      vp2.setBindGroup(0, this._bgVis);
      vp2.setBindGroup(1, this._bgVisP2Param);
      vp2.drawIndirect(this.ctrlArgs, 16);
      vp2.end();
    }

    // 6. Refresh Hi-Z Pyramid for next frame's temporal oracle
    this._encodeHizBuild(enc);

    // 7. Fullscreen Visibility PBR Resolve (to HDR buffer if PostFX active, else directly to swapchain!)
    const swapView = this._v(this.context.getCurrentTexture());
    const colorTargetView = this.hdrMode ? this._v(this.hdrTex) : swapView;
    const hasPostFX = this.plugins.some((p) => p.onPostProcess);
    {
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: colorTargetView, clearValue: { r: 0.05, g: 0.07, b: 0.1, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
        ...(!hasPostFX && recordTs ? { timestampWrites: { querySet: this._querySet, endOfPassWriteIndex: 1 } } : {}),
      });
      rp.setPipeline(this._pResolve);
      rp.setBindGroup(0, this._bgResolveGeo);
      rp.setBindGroup(1, this._bgResolveTex);
      rp.draw(3, 1, 0, 0);
      rp.end();
    }

    // 8. Plugin Forward Passes over VisBuffer Depth (Transparent/OIT + 100k GPU Compute Particles!)
    for (const p of this.plugins) {
      p.onAfterOpaque?.(enc, colorTargetView, this.depthTex, scene, camera, dt);
    }

    // 9. Post-Processing Pass (GTAO + Dual-Kawase HDR Bloom + AgX + FXAA -> Swapchain!)
    if (hasPostFX) {
      for (const p of this.plugins) {
        p.onPostProcess?.(enc, this.hdrTex, this.depthTex, swapView, camera, recordTs ? this._querySet : null);
      }
    }

    const doStats = !this._readbackPending && (this._frameNum % 15 === 0);
    if (doStats) {
      enc.copyBufferToBuffer(this.ctrlArgs, 0, this._ctrlReadback, 0, 160);
      if (recordTs) {
        enc.resolveQuerySet(this._querySet, 0, 2, this._queryResolveBuf, 0);
        enc.copyBufferToBuffer(this._queryResolveBuf, 0, this._queryReadBuf, 0, 16);
      }
    }

    d.queue.submit([enc.finish()]);
    this.stats.cpuEncodeMs = performance.now() - t0;
    this._frameNum++;

    if (doStats) {
      this._readbackPending = true;
      const promises = [this._ctrlReadback.mapAsync(GPUMapMode.READ)];
      if (recordTs) promises.push(this._queryReadBuf.mapAsync(GPUMapMode.READ));
      Promise.all(promises).then(() => {
        const data = new U32(this._ctrlReadback.getMappedRange().slice(0));
        this._ctrlReadback.unmap();
        const st = this.stats;
        st.totalClusters = data[15];
        st.visibleClusters = data[1] + data[5] + data[29];
        st.hizOccluded = data[24]; st.frustumCulled = data[25]; st.p2Rescued = data[26];
        st.lod0 = data[20]; st.lod1 = data[21]; st.lod2 = data[22]; st.impostors = data[23];
        if (recordTs) {
          const ts = new BigInt64Array(this._queryReadBuf.getMappedRange().slice(0));
          this._queryReadBuf.unmap();
          st.gpuMs = Number(ts[1] - ts[0]) / 1e6;
        }
        this._readbackPending = false;
      }).catch(() => { this._readbackPending = false; });
    }
  }

  _encodeHizBuild(enc) {
    const cp = enc.beginComputePass();
    cp.setPipeline(this._pHizCopy);
    cp.setBindGroup(0, this._bgHizCopy);
    cp.dispatchWorkgroups(Math.ceil(this.hizW / 8), Math.ceil(this.hizH / 8), 1);

    cp.setPipeline(this._pHizRed);
    let mw = this.hizW, mh = this.hizH;
    for (let m = 1; m < this.hizMips; m++) {
      mw = Math.max(1, mw >> 1); mh = Math.max(1, mh >> 1);
      cp.setBindGroup(0, this._bgHizReduce[m - 1]);
      cp.dispatchWorkgroups(Math.ceil(mw / 8), Math.ceil(mh / 8), 1);
    }
    cp.end();
  }

  dispose() {
    this.depthTex?.destroy(); this.visTex?.destroy(); this.hizTex?.destroy();
    this.hdrTex?.destroy(); this.texArray?.destroy(); this.shadowTex?.destroy();
    this.device?.destroy();
  }
}
