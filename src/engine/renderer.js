/**
 * Nano3D Production WebGPU Renderer (Core v2 — Extensible Micro-Kernel):
 * - Bindless Mega-Buffer + texture_2d_array (AVIF -> GPU Mipmaps)
 * - Two-Phase Reverse-Z Hi-Z Occlusion + Alpha-Mask Foliage Cutout + 1..3 Cascade Shadow Array
 * - Composable Plugin Hooks: CSM, Transparent/OIT, GPU Compute Particles, PostFX (GTAO/Bloom/AgX/FXAA)
 */
import { mat4Invert, mat4LookAt, mat4Mul, mat4OrthoWebGPU } from './math.js';
import { INSTANCE_STRIDE_F32 } from './scene-soa.js';
import { SHADER_CORE } from './shaders.wgsl.js';

const MAX_MATERIALS = 256, MAX_LIGHTS = 64, SHADOW_SIZE = 2048, FRAME_UBO_BYTES = 592;
const FMT_RGBA = 'rgba8unorm', FMT_DEPTH = 'depth32float', FMT_SHADOW = 'depth16unorm', FMT_HDR = 'rgba16float';
const F32 = Float32Array, U32 = Uint32Array;
const _f32 = new F32(1), _u32 = new U32(_f32.buffer);
const f2u = (v) => ((_f32[0] = v), _u32[0]);
const fv = (a) => a.map(f2u);
const c8 = (x) => (x + 7) >> 3;
const clp = (x, a, b) => Math.max(a, Math.min(b, x));
const lg2 = (x) => Math.floor(Math.log2(x));

export class WebGPURenderer {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.texSize = opts.texSize ?? 512;
    this.maxTexLayers = opts.maxTexLayers ?? 64;
    this._maxEnt = opts.maxEntities ?? 16384;
    this._maxBn = opts.maxBones ?? 32768;
    this.maxClustersPerFrame = Math.max(1024, opts.maxClustersPerFrame ?? 262144);
    this.renderScale = opts.renderScale ?? 1.0;
    this.minRenderPixels = opts.minRenderPixels ?? (960 * 540);
    this.allocW = 0;
    this.allocH = 0;
    this.lodErrorPx = opts.lodErrorPx ?? 2.0;
    this.debugMode = 0;
    this.hdrMode = false;
    this.normalMode = false;
    this._skinned = false;
    this.normalTex = null;
    this.dxt5nm = false;
    this.texFormat = FMT_RGBA;
    this.texCompressor = null;

    this.sunDir = new F32([0.55, 0.82, 0.42]);
    this.sunColor = new F32([1.0, 0.96, 0.88]);
    this.sunIntensity = 3.2;
    this.ambientIntensity = 0.85;
    this.shadowRadius = opts.shadowRadius ?? 55;

    this.lights = [];
    this._freeLights = [];
    this._packedLights = 0;
    this._lightsDirty = true;
    this.plugins = [];

    this._clrMega();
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
    this._disposed = false;
    this.isDeviceLost = false;
    this.onDeviceLost = null;

    this.stats = {
      drawCalls: 2, shadowDrawCalls: 1, totalClusters: 0, visibleClusters: 0,
      hizOccluded: 0, frustumCulled: 0, p2Rescued: 0, gpuMs: 0, cpuEncodeMs: 0,
      texFormat: FMT_RGBA, compressMs: 0, lod0: 0, lod1: 0, lod2: 0, impostors: 0,
    };
    this.texMips = lg2(this.texSize) + 1;
    this._updateTexVramStats();

    this._frameBuf = new ArrayBuffer(FRAME_UBO_BYTES);
    this._frameF32 = new F32(this._frameBuf);
    this._frameU32 = new U32(this._frameBuf);
    this._prevViewProj = new F32(16);
    this.unjitViewProj = new F32(16);
    this.prevUnjitViewProj = new F32(16);
    this._jitVP = new F32(16);
    this._jitInvVP = new F32(16);
    this._hasPrevVP = false;
    this._hizValid = false;
    this.offscreenCapture = false;
    this._inRender = false;
    this.motionMode = false;
    this.prevEntityCount = 0;
    this._csmMatrices = [new F32(16), new F32(16), new F32(16)];
    this._csmSplits = new F32([18, 68, 240, 1]);
    this._lightView = new F32(16);
    this._lightProj = new F32(16);

    this._ctrlReset = new U32(52);
    for (const k of [0, 4, 8, 28, 32, 36, 40, 44, 48]) this._ctrlReset[k] = 384;
    this._readbackPending = false;
    this._frameNum = 0;
  }

  async init() {
    if (!navigator.gpu) throw new Error('No WebGPU');
    const adapter = (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }))
      || (await navigator.gpu.requestAdapter({ forceFallbackAdapter: true }));
    if (!adapter) throw new Error('No GPU adapter');

    const FT = ['timestamp-query', 'texture-compression-bc', 'texture-compression-etc2', 'shader-f16', 'rg11b10ufloat-renderable', 'subgroups'];
    const HF = FT.map((x) => adapter.features.has(x));
    [this._hasTs, this.supportsBC, this.supportsETC2, this.supportsF16, this.supportsRG11B10Render, this.supportsSubgroups] = HF;
    this.device = await adapter.requestDevice({ requiredFeatures: FT.filter((_, i) => HF[i]) });
    this.device.lost.then((info) => {
      this.isDeviceLost = true;
      if (!this._disposed && info?.reason !== 'destroyed') this.onDeviceLost?.(info);
    });
    this.context = this.canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });

    const d = this.device, U = GPUBufferUsage, T = GPUTextureUsage;
    const UU = U.UNIFORM | U.COPY_DST, US = U.STORAGE | U.COPY_DST, TA = T.RENDER_ATTACHMENT | T.TEXTURE_BINDING;
    const mkB = (size, usage) => d.createBuffer({ size, usage });
    this.frameUbo = mkB(FRAME_UBO_BYTES, UU);
    this.matUbo = mkB(MAX_MATERIALS * 64, UU);
    this.lightUbo = mkB(MAX_LIGHTS * 32, UU);
    this._dummyClusterBuf = mkB(64, US);
    this.clusterLightBuf = this._dummyClusterBuf;
    this.envSampler = d.createSampler({
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
    });
    this._dummyEnvTex = d.createTexture({ size: [1, 1, 6], format: FMT_HDR, usage: T.TEXTURE_BINDING });
    this._dummyEnvUbo = mkB(16 * 108, UU);
    this._dummyShTex = d.createTexture({ size: [1, 1, 1], dimension: '3d', format: FMT_HDR, usage: T.TEXTURE_BINDING });
    this._dummySpotShadowTex = d.createTexture({ size: [1, 1, 4], format: FMT_DEPTH, usage: TA });
    this.envTex = this._dummyEnvTex;
    this.envUbo = this._dummyEnvUbo;
    this.shTexR = this._dummyShTex;
    this.shTexG = this._dummyShTex;
    this.shTexB = this._dummyShTex;
    this.spotShadowTex = this._dummySpotShadowTex;
    this.ctrlArgs = mkB(208, US | U.INDIRECT | U.COPY_SRC);
    this.dispArgs = mkB(48, US | U.INDIRECT);
    this._ctrlReadback = mkB(208, U.MAP_READ | U.COPY_DST);

    const N = this.maxClustersPerFrame;
    const maskCap = N >>> 3, p2Cap = N >>> 2, p1Cap = N - maskCap - p2Cap;
    const shCap = Math.floor(N / 3);
    this._mkU4 = (arr) => { const b = mkB(16, UU); d.queue.writeBuffer(b, 0, new U32(arr)); return b; };
    this._cascadeUbos = [
      [0, (41 << 16) | 9, 0, shCap],
      [1, (45 << 16) | 33, shCap, shCap],
      [2, (49 << 16) | 37, shCap * 2, shCap],
    ].map(this._mkU4);
    this._shMaskUbos = [0, 1, 2].map((c) => this._mkU4([c, 0, N + c * shCap, shCap]));
    this._visP2Offset = p1Cap;
    this._visMaskUbo = this._mkU4([0, 0, N - maskCap, 0]);
    this._hizUbos = Array.from({ length: 14 }, () => mkB(16, UU));

    this.instanceBuf = mkB(this._maxEnt * INSTANCE_STRIDE_F32 * 4, US | U.COPY_SRC);
    this.boneBuf = mkB(Math.max(64, this._maxBn * 64), US);
    this.candQueueBuf = mkB(N * 8, U.STORAGE);
    this.visAndOccBuf = mkB(N * 16, U.STORAGE);
    this.shadowQueueBuf = mkB(N * 16, U.STORAGE);

    if (this._hasTs) {
      this._querySet = d.createQuerySet({ type: 'timestamp', count: 2 });
      this._queryResolveBuf = mkB(16, U.QUERY_RESOLVE | U.COPY_SRC);
      this._queryReadBuf = mkB(16, U.MAP_READ | U.COPY_DST);
    }

    this.texMips = lg2(this.texSize) + 1;
    this.texArray = d.createTexture({
      size: [this.texSize, this.texSize, this.maxTexLayers], mipLevelCount: this.texMips, format: FMT_RGBA,
      usage: TA | T.STORAGE_BINDING | T.COPY_DST,
    });
    const lin = { magFilter: 'linear', minFilter: 'linear' };
    this.texSampler = d.createSampler({
      addressModeU: 'repeat', addressModeV: 'repeat', ...lin, mipmapFilter: 'linear', maxAnisotropy: 8,
    });
    this.shadowTex = d.createTexture({ size: [SHADOW_SIZE, SHADOW_SIZE, 1], format: FMT_SHADOW, usage: TA });
    this.shadowSampler = d.createSampler({ compare: 'less', ...lin });

    await this._initPipelines();
    this._megaDirty = true;
    this.flushMegaBuffers();
    this._updateTexVramStats();
    this.resize(this.canvas.width || 1280, this.canvas.height || 720);
  }

  f16Header() {
    return this.supportsF16
      ? 'enable f16;\nalias H = f16;\nalias H2 = vec2<f16>;\nalias H3 = vec3<f16>;\nalias H4 = vec4<f16>;\n'
      : 'alias H = f32;\nalias H2 = vec2f;\nalias H3 = vec3f;\nalias H4 = vec4f;\n';
  }

  async _initPipelines() {
    const d = this.device;
    const mod = d.createShaderModule({ code: this.f16Header() + SHADER_CORE });
    for (const m of (await mod.getCompilationInfo()).messages) if (m.type === 'error') throw new Error(m.message);

    const primBack = { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' };
    const mkC = (entryPoint) => d.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint } });
    const mkVis = (vs, fs) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mod, entryPoint: vs },
      fragment: { module: mod, entryPoint: fs, targets: [{ format: 'r32uint' }] },
      primitive: primBack,
      depthStencil: { format: FMT_DEPTH, depthWriteEnabled: true, depthCompare: 'greater' },
    });
    const mkRes = (format, mrt, skinned) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'resolve_vs' },
      fragment: {
        module: mod,
        entryPoint: mrt ? 'resolve_mrt_fs' : 'resolve_fs',
        constants: { SKINNED: skinned },
        targets: mrt ? [{ format }, { format: 'rgba8unorm' }] : [{ format }],
      },
      primitive: { topology: 'triangle-list' },
      // Reverse-Z: sky has depth 0.0, geometry has depth > 0.0; resolve_vs outputs z = 0.0, so 'less' hardware-rejects 100% of sky pixels
      depthStencil: { format: FMT_DEPTH, depthWriteEnabled: false, depthCompare: 'less' },
    });
    const mkSky = (format, mrt) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'resolve_vs' },
      fragment: {
        module: mod,
        entryPoint: mrt ? 'sky_only_mrt_fs' : 'sky_only_fs',
        targets: mrt ? [{ format }, { format: 'rgba8unorm' }] : [{ format }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: FMT_DEPTH, depthWriteEnabled: false, depthCompare: 'equal' },
    });
    const shDepth = { format: FMT_SHADOW, depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 1.5 };

    let resAll;
    [
      this._pInstCull, this._pPrepP1, this._pPrepP2, this._pClP1, this._pClP2, this._pShCull,
      this._pHizCopy, this._pHizRed, this._pHizRed2, this._pMipGen, this._pVis, this._pVisMask, this._pShadow, this._pShadowMask,
      ...resAll
    ] = await Promise.all([
      ...[
        'instance_cull_cs', 'prepare_p1_cs', 'prepare_p2_cs', 'cluster_cull_p1_cs', 'cluster_cull_p2_cs',
        'shadow_cull_cs', 'hiz_copy_cs', 'hiz_reduce_cs', 'hiz_reduce2_cs', 'mip_gen_cs',
      ].map(mkC),
      mkVis('vis_vs', 'vis_fs'), mkVis('vis_mask_vs', 'vis_mask_fs'),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mod, entryPoint: 'shadow_vs' },
        primitive: primBack,
        depthStencil: shDepth,
      }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mod, entryPoint: 'shadow_mask_vs' },
        fragment: { module: mod, entryPoint: 'shadow_mask_fs', targets: [] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: shDepth,
      }),
      ...[0, 1].flatMap((sk) => [mkRes(this.format, false, sk), mkRes(FMT_HDR, false, sk), mkRes(FMT_HDR, true, sk)]),
      mkSky(this.format, false), mkSky(FMT_HDR, false), mkSky(FMT_HDR, true),
    ]);
    this._pResolves = resAll.slice(0, 6);
    this._pSkys = resAll.slice(6, 9);
    this._pickResolve();

    this._bgShCascadeCull = this._cascadeUbos.map((u) => this._bg(this._pShCull, 1, [[0, u]]));
    this._bgShCascadeDraw = this._cascadeUbos.map((u) => this._bg(this._pShadow, 1, [[0, u]]));
    this._bgVisP1Param = this._bg(this._pVis, 1, [[0, this._mkU4([0, 0, 0, 0])]]);
    this._bgVisP2Param = this._bg(this._pVis, 1, [[0, this._mkU4([0, 0, this._visP2Offset, 0])]]);
    this._bgHizCopyParam = this._bg(this._pHizCopy, 1, [[0, this._hizUbos[0]]]);
    this._bgHizRedParam = this._hizUbos.slice(1).map((b) => this._bg(this._pHizRed, 1, [[0, b]]));
    this._bgHizRed2Param = this._hizUbos.slice(1).map((b) => this._bg(this._pHizRed2, 1, [[0, b]]));
    this._mkVisMaskBg();
  }

  /**
   * Consecutive render passes over the same attachment views become one pass, so a tile-based GPU
   * loads and stores them once. Anything else recorded on the encoder closes the open pass first.
   * Returns a function that closes the last pass and restores the encoder.
   */
  _mergePasses(enc, setVp, target) {
    let open = null, end = null;
    const flush = () => { if (open) { open = null; end(); } };
    const orig = {};
    for (const k of ['beginComputePass', 'copyBufferToBuffer', 'copyBufferToTexture', 'copyTextureToBuffer', 'copyTextureToTexture', 'clearBuffer', 'resolveQuerySet']) {
      orig[k] = enc[k];
      enc[k] = (...a) => { flush(); return orig[k].apply(enc, a); };
    }
    const plain = (x) => !x.timestampWrites && !x.occlusionQuerySet;
    const fits = (a, b) => {
      const da = a.depthStencilAttachment, db = b.depthStencilAttachment;
      return plain(a) && plain(b) && a.colorAttachments.length === b.colorAttachments.length
        && a.colorAttachments.every((c, i) => {
          const n = b.colorAttachments[i];
          return c.view === n.view && c.storeOp === 'store' && n.storeOp === 'store' && n.loadOp === 'load' && !c.resolveTarget && !n.resolveTarget;
        })
        && da?.view === db?.view && !da?.depthReadOnly === !db?.depthReadOnly
        && (!db || db.depthReadOnly || (da.depthStoreOp === 'store' && db.depthStoreOp === 'store' && db.depthLoadOp === 'load'));
    };
    let desc = null, pass = null;
    orig.beginRenderPass = enc.beginRenderPass;
    enc.beginRenderPass = (d) => {
      if (!open || !fits(desc, d)) {
        flush();
        pass = orig.beginRenderPass.call(enc, d);
        end = pass.end.bind(pass);
        pass.end = () => {};
        open = pass; desc = d;
      }
      if (d.colorAttachments[0]?.view === target || d.depthStencilAttachment) setVp(pass);
      return pass;
    };
    return () => { flush(); Object.assign(enc, orig); };
  }

  _v(t, d) { return t.createView(d); }
  _v2a(t) { return this._v(t, { dimension: '2d-array' }); }

  _mkVisMaskBg() {
    const tv = this._v2a(this.texArray);
    this._bgVisMaskMat = this._bg(this._pVisMask, 1, [[0, this._visMaskUbo], [1, tv], [2, this.texSampler]]);
    this._bgShMaskDraw = this._shMaskUbos.map((u) => this._bg(this._pShadowMask, 1, [[0, u], [1, tv], [2, this.texSampler]]));
  }

  attachPlugin(plugin) {
    this.plugins.push(plugin);
    if (plugin.requiresNormals && !this.normalMode) {
      this.normalMode = true;
      this.hdrMode = true;
      if (this.allocW && this.allocH) {
        this.normalTex?.destroy();
        this.normalTex = this.device.createTexture({
          size: [this.allocW, this.allocH],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
        });
      }
    }
    if (plugin.requiresHDR) this.hdrMode = true;
    this._pickResolve();
    if (plugin.requiresMotion && !this.motionMode) {
      this.motionMode = true;
      this.prevInstanceBuf = this.device.createBuffer({
        size: this._maxEnt * INSTANCE_STRIDE_F32 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    }
    if (this.width && this.height) plugin.onResize?.(this.allocW, this.allocH, this.width, this.height);
  }

  setShadowTextureArray(tex, cascadeCount) {
    this.shadowTex?.destroy();
    this.shadowTex = tex;
    this._csmSplits[3] = cascadeCount;
    this.stats.shadowDrawCalls = cascadeCount;
    this._rebuildScreenBindGroups();
    for (const p of this.plugins) p.onShadowRebuilt?.();
  }

  setClusterLightBuffer(buf) {
    this.clusterLightBuf = buf || this._dummyClusterBuf;
    this._rebuildScreenBindGroups();
    for (const p of this.plugins) p.onClusterLightsRebuilt?.();
  }

  setEnvironment(state = null) {
    this.envTex = state?.envTex || this._dummyEnvTex;
    this.envUbo = state?.envUbo || this._dummyEnvUbo;
    this.shTexR = state?.shTexR || this._dummyShTex;
    this.shTexG = state?.shTexG || this._dummyShTex;
    this.shTexB = state?.shTexB || this._dummyShTex;
    this.spotShadowTex = state?.spotShadowTex || this._dummySpotShadowTex;
    this._rebuildScreenBindGroups();
    for (const p of this.plugins) p.onEnvironmentRebuilt?.();
  }

  setEnvironmentProbes(cubeArrayTex, envUbo) {
    this.setEnvironment(cubeArrayTex ? { envTex: cubeArrayTex, envUbo } : null);
  }

  setTextureArray(tex, format, dxt5nm = false) {
    this.texArray?.destroy();
    this.texArray = tex;
    this.texFormat = format;
    this.dxt5nm = !!dxt5nm;
    this.stats.texFormat = format;
    this._updateTexVramStats();
    if (this._pVisMask) this._mkVisMaskBg();
    this._rebuildScreenBindGroups();
    for (const p of this.plugins) p.onTextureArrayRebuilt?.();
  }

  _minScale(w = this.width, h = this.height) {
    return w * h >= this.minRenderPixels ? Math.min(1, Math.sqrt(this.minRenderPixels / (w * h))) : 0.25;
  }

  _syncScaleDims() {
    const w = this.width, h = this.height;
    if (!w || !h) return;
    const rw = clp(Math.round(w * this.renderScale), 2, w);
    const rh = clp(Math.round(h * this.renderScale), 2, h);
    const nextHizW = Math.max(2, 1 << lg2(Math.max(2, rw >> 1)));
    const nextHizH = Math.max(2, 1 << lg2(Math.max(2, rh >> 1)));
    if (nextHizW !== this.hizW || nextHizH !== this.hizH) this._hizValid = false;
    this.renderW = rw;
    this.renderH = rh;
    this.hizW = nextHizW;
    this.hizH = nextHizH;
    this.hizMips = Math.min(this._hizMaxMips || 14, lg2(Math.max(this.hizW, this.hizH)) + 1);
    if (this._hizUbos?.length) {
      const q = this.device.queue, tmp = new U32([rw, rh, this.hizW, this.hizH]);
      q.writeBuffer(this._hizUbos[0], 0, tmp);
      let sw = this.hizW, sh = this.hizH;
      for (let m = 1; m < this.hizMips; m++) {
        const dw = Math.max(1, sw >> 1), dh = Math.max(1, sh >> 1);
        tmp[0] = sw; tmp[1] = sh; tmp[2] = dw; tmp[3] = dh;
        q.writeBuffer(this._hizUbos[m], 0, tmp);
        sw = dw; sh = dh;
      }
    }
  }

  setRenderScale(scale) {
    const s = clp(scale, this._minScale(), 1);
    if (Math.abs(s - this.renderScale) < 0.004) return;
    this.renderScale = s;
    this._syncScaleDims();
  }

  resize(width, height) {
    const w = Math.max(1, width | 0), h = Math.max(1, height | 0);
    this.renderScale = clp(this.renderScale, this._minScale(w, h), 1);
    if (this.width === w && this.height === h && this.allocW === w && this.allocH === h) {
      this._syncScaleDims();
      return;
    }
    this.width = w; this.height = h;
    this.allocW = w; this.allocH = h;
    this._hizValid = false;
    this.canvas.width = w; this.canvas.height = h;

    for (const t of [this.depthTex, this.visTex, this.hizTex, this.hdrTex, this.normalTex]) t?.destroy();

    const d = this.device, T = GPUTextureUsage, TA = T.RENDER_ATTACHMENT | T.TEXTURE_BINDING;
    const u = (size, format, usage = TA) => d.createTexture({ size, format, usage });
    this.depthTex = u([w, h], FMT_DEPTH);
    this.visTex = u([w, h], 'r32uint');
    this.hdrTex = u([w, h], FMT_HDR, TA | T.COPY_SRC | T.COPY_DST);
    this.normalTex = this.normalMode ? u([w, h], 'rgba8unorm', TA | T.COPY_SRC) : null;

    const maxHizW = Math.max(2, 1 << lg2(Math.max(2, w >> 1)));
    const maxHizH = Math.max(2, 1 << lg2(Math.max(2, h >> 1)));
    this._hizMaxMips = lg2(Math.max(maxHizW, maxHizH)) + 1;
    this.hizTex = d.createTexture({
      size: [maxHizW, maxHizH], mipLevelCount: this._hizMaxMips, format: 'r32float',
      usage: T.TEXTURE_BINDING | T.STORAGE_BINDING | T.COPY_DST,
    });

    this._syncScaleDims();
    this._rebuildScreenBindGroups();
    this._rebuildMegaBindGroups();
    for (const p of this.plugins) p.onResize?.(w, h, w, h);
  }

  _bg(pipe, grp, pairs) {
    return this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(grp),
      entries: pairs.map((x, i) => {
        const [b, r] = Array.isArray(x) ? x : [i, x];
        return { binding: b, resource: r instanceof GPUBuffer ? { buffer: r } : r };
      }),
    });
  }

  /** The resolve without skinning code runs until the scene gets its first bone. */
  _pickResolve() {
    this._pResolve = this._pResolves[this._skinned * 3 + this.hdrMode + this.normalMode]; // normalMode implies hdrMode
    this._pSky = this._pSkys[this.hdrMode + this.normalMode];
    this._rebuildScreenBindGroups();
    this._rebuildMegaBindGroups();
  }

  _rebuildScreenBindGroups() {
    if (!this.hizTex) return;
    const hm = (m) => this._v(this.hizTex, { baseMipLevel: m, mipLevelCount: 1 });
    this.depthView = this._v(this.depthTex);
    this._vv = this._v(this.visTex);
    this._hv = this._v(this.hdrTex);
    this.normalView = this.normalTex ? this._v(this.normalTex) : null;
    this._bgHizCopy = this._bg(this._pHizCopy, 0, [this.depthView, hm(0)]);
    this._bgHizReduce = [];
    this._bgHizReduce2 = [];
    for (let m = 1; m < this._hizMaxMips; m++) {
      this._bgHizReduce.push(this._bg(this._pHizRed, 0, [hm(m - 1), hm(m)]));
      if (m + 1 < this._hizMaxMips) this._bgHizReduce2.push(this._bg(this._pHizRed2, 0, [hm(m - 1), hm(m), hm(m + 1)]));
    }
    const envCubeView = this._v(this.envTex, { dimension: 'cube-array' });
    this._bgResolveTex = this._bg(this._pResolve, 1, [
      this._vv, this._v2a(this.texArray), this.texSampler,
      this._v2a(this.shadowTex), this.shadowSampler, this.clusterLightBuf,
      envCubeView, this.envSampler, this.envUbo,
      this._v(this.shTexR, { dimension: '3d' }), this._v(this.shTexG, { dimension: '3d' }),
      this._v(this.shTexB, { dimension: '3d' }), this._v2a(this.spotShadowTex),
    ]);
    this._bgSky0 = this._bg(this._pSky, 0, [[0, this.frameUbo]]);
    this._bgSky1 = this._bg(this._pSky, 1, [[6, envCubeView], [7, this.envSampler], [8, this.envUbo]]);
  }

  _rebuildMegaBindGroups() {
    if (!this.hizTex) return;
    const hv = this.hizTex.createView();
    const { frameUbo: fu, instanceBuf: ib, clusterBuf: cb, boneBoundBuf: bb, boneBuf: bn, candQueueBuf: cq, visAndOccBuf: vo, ctrlArgs: ca, dispArgs: da, megaPhysBuf: mp, megaCornerBuf: mc, megaIndexBuf: mi } = this;
    const prep = [[0, fu], [8, ca], [10, da]];
    const cCore = [[0, fu], [3, bb], [4, cb], [5, ib], [6, bn], [8, ca]];
    this._bgInstCull = this._bg(this._pInstCull, 0, [[0, fu], [2, this.meshMetaBuf], [5, ib], [8, ca], [9, cq]]);
    this._bgPrepP1 = this._bg(this._pPrepP1, 0, prep);
    this._bgPrepP2 = this._bg(this._pPrepP2, 0, prep);
    this._bgClP1 = this._bg(this._pClP1, 0, [...cCore, [1, cq], [7, vo], [11, hv]]);
    this._bgClP2 = this._bg(this._pClP2, 0, [...cCore, [7, vo], [11, hv]]);
    this._bgShCull = this._bg(this._pShCull, 0, [...cCore, [1, cq], [7, this.shadowQueueBuf]]);
    const gb = [fu, mp, mc, mi, cb, ib, bn];
    this._bgVis = this._bg(this._pVis, 0, [...gb, vo]);
    this._bgVisMask = this._bg(this._pVisMask, 0, [...gb, vo, this.matUbo]);
    this._bgShadow = this._bg(this._pShadow, 0, [...gb, this.shadowQueueBuf]);
    this._bgShadowMask = this._bg(this._pShadowMask, 0, [...gb, this.shadowQueueBuf, this.matUbo]);
    this._bgResolveGeo = this._bg(this._pResolve, 0, [...gb, vo, this.matUbo, this.lightUbo]);
  }

  _freeTexLayer(layer) {
    this._freeTexLayers.push(layer);
    this._usedTexCnt = Math.max(0, this._usedTexCnt - 1);
    this._updateTexVramStats();
  }

  async uploadTextureBlob(texEntry) {
    let layer;
    if (this._freeTexLayers.length) layer = this._freeTexLayers.pop();
    else {
      if (this._texCur >= this.maxTexLayers) throw new Error('Max tex');
      layer = this._texCur++;
    }
    this._usedTexCnt++;
    try {
      const bitmap = await createImageBitmap(new Blob([texEntry.bytes], { type: texEntry.mimeType }), {
        resizeWidth: this.texSize, resizeHeight: this.texSize, resizeQuality: 'high',
        colorSpaceConversion: 'none', premultiplyAlpha: 'none',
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
        pass.dispatchWorkgroups(c8(dim), c8(dim), 1);
      }
      pass.end();
      this.device.queue.submit([enc.finish()]);
      this._updateTexVramStats();
      return layer;
    } catch (err) {
      this._freeTexLayer(layer);
      throw err;
    }
  }

  _updateTexVramStats() {
    let rawL = 0, curL = 0;
    const isBc1 = this.texFormat === 'bc1-rgba-unorm', isComp = this.texFormat !== FMT_RGBA;
    for (let m = 0; m < this.texMips; m++) {
      const d = Math.max(1, this.texSize >> m), b = Math.max(1, (d + 3) >> 2);
      rawL += d * d * 4;
      curL += isComp ? b * b * (isBc1 ? 8 : 16) : d * d * 4;
    }
    const alloc = this.maxTexLayers, used = this._usedTexCnt, mb = (x) => +(x / 1048576).toFixed(2), st = this.stats;
    st.texLayersUsed = used; st.texLayersAllocated = alloc;
    st.vramTexturesMB = mb(alloc * curL); st.vramTexturesUsedMB = mb(used * curL);
    st.vramSavedMB = mb(alloc * (rawL - curL)); st.vramSavedUsedMB = mb(used * (rawL - curL));
  }

  addMaterial(mat, texLayerMap) {
    let id;
    if (this._freeMats.length) id = this._freeMats.pop();
    else {
      if (this._matCnt >= MAX_MATERIALS) throw new Error('Max mat');
      id = this._matCnt++;
    }
    const o = id * 16, f = this._matF32, i32 = this._matI32;
    const emL = (mat.emissiveTex ?? -1) >= 0 ? texLayerMap[mat.emissiveTex] : -1;
    f.set(mat.baseColor, o); f.set(mat.emissive, o + 4);
    f[o + 7] = mat.roughness; f[o + 8] = mat.metallic; f[o + 9] = mat.normalScale; f[o + 10] = mat.alphaCutoff; f[o + 11] = clp(mat.clearcoat ?? 0, 0, 1);
    i32[o + 12] = mat.albedoTex >= 0 ? texLayerMap[mat.albedoTex] : -1;
    i32[o + 13] = mat.normalTex >= 0 ? texLayerMap[mat.normalTex] : -1;
    i32[o + 14] = mat.ormTex >= 0 ? texLayerMap[mat.ormTex] : -1;
    i32[o + 15] = (mat.alphaMode & 3) | (mat.doubleSided ? 4 : 0) | ((emL + 1) << 3);
    this._matAlpha[id] = mat.alphaMode & 3;
    this._matDirty = true;
    return id;
  }

  setMaterialClearcoat(matId, clearcoat) {
    if (matId >= 0 && matId < this._matCnt) {
      this._matF32[matId * 16 + 11] = clp(clearcoat, 0, 1);
      this._matDirty = true;
    }
  }

  registerMesh(mesh, materialIdMap = [], reuseId = -1) {
    const meshId = reuseId >= 0 ? reuseId : (this._meshArr.length >> 4);
    const prev = reuseId >= 0 ? this._meshInfos[reuseId] : null;
    const _impSlot = prev ? prev._impSlot : 0xffffffff, _impDist = prev ? prev._impDist : 1e9;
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
        for (const b of cl.activeBones) this._boneBoundArr.push(...fv(b.min), b.boneIdx, ...fv(b.max), 0);
        const ca = cl.coneAxis;
        const cone = (ca[0] & 255) | ((ca[1] & 255) << 8) | ((ca[2] & 255) << 16) | ((cl.coneCutoff & 255) << 24);
        const matId = materialIdMap[cl.materialIdx] ?? cl.materialIdx ?? 0;
        if (cl.lodErrFrac > lodErrs[lv]) lodErrs[lv] = cl.lodErrFrac;
        this._clusterArr.push(
          ...fv(cl.aabbMin), cl.triCount, ...fv(cl.aabbMax), matId,
          idxOff, cone >>> 0, bbOff, cl.activeBones.length,
          meshId, this._matAlpha[matId] ?? 0, lv, 0,
        );
      }
    }

    const e1 = lodCounts[1] ? Math.max(diag * 0.008, lodErrs[1] * diag) : 1e9;
    const e2 = lodCounts[2] ? Math.max(e1 * 1.8, lodErrs[2] * diag) : 1e9;
    const meta = [
      ...lodStarts, _impSlot >>> 0, ...lodCounts, lodLevels,
      ...fv([e1, e2, _impDist, radius, cx, cy, cz]), mesh.isSkinned ? 1 : 0,
    ];
    const mo = meshId * 16;
    if (mo + 16 <= this._meshArr.length) for (let k = 0; k < 16; k++) this._meshArr[mo + k] = meta[k];
    else this._meshArr.push(...meta);
    this._meshInfos[meshId] = {
      meshId, _mesh: mesh, _mats: materialIdMap, lod0Start: lodStarts[0], lod0Count: lodCounts[0],
      center: [cx, cy, cz], radius, isSkinned: mesh.isSkinned, _impSlot: _impSlot >>> 0, _impDist,
    };
    this._megaDirty = true;
    return meshId;
  }

  _clrMega() {
    this._physArr = []; this._cornerArr = []; this._indexArr = []; this._clusterArr = []; this._boneBoundArr = [];
  }

  unloadAsset(asset) {
    for (const l of asset.texLayers) { this._freeTexLayers.push(l); this._usedTexCnt = Math.max(0, this._usedTexCnt - 1); }
    for (const m of asset.materialIds) this._freeMats.push(m);
    for (const mid of asset.meshIds) {
      for (const p of this.plugins) p.onMeshUnloaded?.(mid);
      const o = mid * 16;
      if (o + 16 <= this._meshArr.length) this._meshArr.fill(0, o, o + 16);
      this._meshInfos[mid] = null;
    }
    this._clrMega();
    for (let mid = 0; mid < this._meshInfos.length; mid++) {
      const info = this._meshInfos[mid];
      if (info) this.registerMesh(info._mesh, info._mats, mid);
    }
    this._megaDirty = true;
    this._updateTexVramStats();
  }

  setMeshImpostor(meshId, slot, switchDist) {
    const o = meshId * 16;
    if (o + 15 >= this._meshArr.length) return;
    this._meshArr[o + 3] = slot >>> 0;
    this._meshArr[o + 10] = f2u(switchDist);
    const info = this._meshInfos[meshId];
    if (info) { info._impSlot = slot >>> 0; info._impDist = switchDist; }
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
    for (const [k, a] of [['megaPhysBuf', this._physArr], ['megaCornerBuf', this._cornerArr], ['megaIndexBuf', this._indexArr], ['clusterBuf', this._clusterArr], ['boneBoundBuf', this._boneBoundArr], ['meshMetaBuf', this._meshArr]]) {
      this[k] = upload(a, this[k]);
    }
    this._rebuildMegaBindGroups();
    for (const p of this.plugins) p.onMegaRebuilt?.();
  }

  addPointLight(position, color = [1, 0.85, 0.7], intensity = 10, radius = 16, spot = null) {
    const item = {
      position: [...position],
      color: [...color],
      intensity,
      radius,
      dir: spot?.dir ? [...spot.dir] : null,
      innerCos: spot?.innerCos ?? -1,
      outerCos: spot?.outerCos ?? -1,
      softBias: spot?.softBias ?? 0.15,
    };
    const id = this._freeLights.length ? this._freeLights.pop() : this.lights.length;
    this.lights[id] = item;
    this._lightsDirty = true;
    return id;
  }

  removePointLight(index) {
    if (index < 0 || index >= this.lights.length || !this.lights[index]) return false;
    this.lights[index] = null;
    this._freeLights.push(index);
    this._lightsDirty = true;
    return true;
  }

  clearPointLights() {
    this.lights.length = 0;
    this._freeLights.length = 0;
    this._lightsDirty = true;
  }

  render(scene, camera, elapsedSec, dt = 0.016) {
    if (this.isDeviceLost) return;
    const t0 = performance.now();
    this.flushMegaBuffers();

    const d = this.device;
    if (this._lightsDirty) {
      const lb = new F32(MAX_LIGHTS * 8);
      let nL = 0;
      for (let i = 0; i < this.lights.length && nL < MAX_LIGHTS; i++) {
        const l = this.lights[i];
        if (!l) continue;
        const o = nL++ * 8;
        lb.set(l.position, o); lb[o + 3] = l.radius;
        lb.set(l.color, o + 4); lb[o + 7] = l.intensity;
      }
      this._packedLights = nL;
      d.queue.writeBuffer(this.lightUbo, 0, lb);
      this._lightsDirty = false;
    }

    const flushScene = () => {
      const span = scene.flushTransforms();
      if (span.count > 0) {
        const byteOff = span.minIdx * INSTANCE_STRIDE_F32 * 4;
        d.queue.writeBuffer(this.instanceBuf, byteOff, scene.gpuInstanceBuf, byteOff, span.count * INSTANCE_STRIDE_F32 * 4);
      }
      if (scene.bonesDirty && scene.boneCursor > 0) {
        d.queue.writeBuffer(this.boneBuf, 0, scene.boneMatrices, 0, scene.boneCursor * 16);
        scene.bonesDirty = false;
      }
    };
    flushScene();

    const offscreen = !!this.offscreenCapture;
    const prevInRender = this._inRender;
    this._inRender = true;

    const sLen = Math.hypot(this.sunDir[0], this.sunDir[1], this.sunDir[2]) || 1;
    const sx = this.sunDir[0] / sLen, sy = this.sunDir[1] / sLen, sz = this.sunDir[2] / sLen;
    let csmPlugin = null, taaPlugin = null;
    for (const p of this.plugins) {
      p.onBeforeRender?.(scene, camera, elapsedSec, dt);
      if (p.updateCascades) csmPlugin = p;
      if (!offscreen && p.onResolveTAA && p.enabled !== false) taaPlugin = p;
    }
    flushScene();
    if (this._skinned !== scene.boneCursor > 0) {
      this._skinned = !this._skinned;
      this._pickResolve();
    }

    let cascadeMask = 1;
    if (csmPlugin) {
      cascadeMask = csmPlugin.updateCascades(camera, sx, sy, sz, this._csmMatrices, this._csmSplits) ?? 7;
    } else {
      const r = this.shadowRadius, cx = camera.target[0], cy = camera.target[1], cz = camera.target[2];
      const upZ = Math.abs(sy) > 0.99 ? 1 : 0;
      mat4LookAt(this._lightView, cx + sx * r * 1.6, cy + sy * r * 1.6, cz + sz * r * 1.6, cx, cy, cz, 0, 1 - upZ, upZ);
      mat4OrthoWebGPU(this._lightProj, -r, r, -r, r, 1.0, r * 4.0);
      mat4Mul(this._csmMatrices[0], 0, this._lightProj, 0, this._lightView, 0);
      this._csmSplits[3] = 1;
    }

    const rw = this.hdrMode ? this.renderW : this.width, rh = this.hdrMode ? this.renderH : this.height;
    const f = this._frameF32, u = this._frameU32;
    if (!offscreen) {
      if (!this._hasPrevVP) {
        this._prevViewProj.set(camera.viewProj);
        this.unjitViewProj.set(camera.viewProj);
        this.prevUnjitViewProj.set(camera.viewProj);
        this._hasPrevVP = true;
      } else {
        this.prevUnjitViewProj.set(this.unjitViewProj);
        this.unjitViewProj.set(camera.viewProj);
      }
    }

    let vpMat = camera.viewProj, invVpMat = camera.invViewProj;
    if (taaPlugin?.getJitter) {
      const [jx, jy] = taaPlugin.getJitter(rw, rh, camera, this);
      if (jx || jy) {
        const src = camera.viewProj, dst = this._jitVP;
        for (let c = 0; c < 16; c += 4) {
          const w = src[c + 3];
          dst[c] = src[c] + jx * w;
          dst[c + 1] = src[c + 1] + jy * w;
          dst[c + 2] = src[c + 2];
          dst[c + 3] = w;
        }
        mat4Invert(this._jitInvVP, dst);
        vpMat = dst;
        invVpMat = this._jitInvVP;
      }
    }

    const prevVpForCull = offscreen ? vpMat : this._prevViewProj;
    const useHiz = !offscreen && this._hizValid;
    f.set(vpMat, 0); f.set(prevVpForCull, 16); f.set(invVpMat, 32);
    f.set(this._csmMatrices[0], 48); f.set(this._csmMatrices[1], 64); f.set(this._csmMatrices[2], 80);
    f.set(this._csmSplits, 96); f.set(camera.frustumPlanes, 100);
    f.set(camera.position, 124); f[127] = elapsedSec;
    f[128] = rw; f[129] = rh; f[130] = 1 / rw; f[131] = 1 / rh;
    f[132] = sx; f[133] = sy; f[134] = sz; f[135] = this.sunIntensity;
    f.set(this.sunColor, 136); f[139] = this.ambientIntensity;
    u[140] = scene.count; u[141] = this._packedLights; u[142] = useHiz ? this.hizW : 0; u[143] = useHiz ? this.hizH : 0;
    const lodBits = (clp(Math.round(this.lodErrorPx * 10), 1, 255) & 255) << 8;
    const extFog = this.plugins.some((p) => p.replacesCoreFog && p.enabled !== false);
    const modeFlags = (this.debugMode & 15) | (this.hdrMode ? 16 : 0) | (this.dxt5nm ? 32 : 0) | (extFog ? 64 : 0) | lodBits;
    u[144] = this.hizMips; u[145] = modeFlags; u[146] = this.maxClustersPerFrame; u[147] = this.maxClustersPerFrame;
    d.queue.writeBuffer(this.frameUbo, 0, this._frameBuf);
    d.queue.writeBuffer(this.ctrlArgs, 0, this._ctrlReset);
    if (!offscreen) this._prevViewProj.set(vpMat);

    const enc = d.createCommandEncoder();
    const doStats = !offscreen && !this._readbackPending && (this._frameNum % 5 === 0);
    const recordTs = this._hasTs && doStats;
    const numCascades = clp(this._csmSplits[3] | 0, 1, 3);

    const stepC = (cp, pipe, bg, x, ind) => {
      cp.setPipeline(pipe); cp.setBindGroup(0, bg);
      ind != null ? cp.dispatchWorkgroupsIndirect(this.dispArgs, ind) : cp.dispatchWorkgroups(x, 1, 1);
    };
    const stepR = (rp, pipe, bg0, bg1, off) => {
      rp.setPipeline(pipe); rp.setBindGroup(0, bg0); rp.setBindGroup(1, bg1); rp.drawIndirect(this.ctrlArgs, off);
    };

    {
      const cp = enc.beginComputePass(recordTs ? { timestampWrites: { querySet: this._querySet, beginningOfPassWriteIndex: 0 } } : undefined);
      stepC(cp, this._pInstCull, this._bgInstCull, Math.ceil(Math.max(1, scene.count) / 64));
      stepC(cp, this._pPrepP1, this._bgPrepP1, 1);
      stepC(cp, this._pClP1, this._bgClP1, 0, 0);
      cp.setPipeline(this._pShCull); cp.setBindGroup(0, this._bgShCull);
      for (let c = 0; c < numCascades; c++) {
        if (!(cascadeMask & (1 << c))) continue;
        cp.setBindGroup(1, this._bgShCascadeCull[c]);
        cp.dispatchWorkgroupsIndirect(this.dispArgs, 24);
      }
      cp.end();
    }

    const cAtt = (view, clearValue) => ({ view, ...(clearValue ? { clearValue, loadOp: 'clear' } : { loadOp: 'load' }), storeOp: 'store' });
    const dAtt = (view, depthClearValue) => ({ view, ...(depthClearValue != null ? { depthClearValue, depthLoadOp: 'clear' } : { depthLoadOp: 'load' }), depthStoreOp: 'store' });
    const shArgOffsets = [32, 128, 144], shMaskOffsets = [160, 176, 192], vv = this._vv, dv = this.depthView;
    const setVp = (p) => { p.setViewport(0, 0, rw, rh, 0, 1); p.setScissorRect(0, 0, rw, rh); };
    let shDraws = 0;
    for (let c = 0; c < numCascades; c++) {
      if (!(cascadeMask & (1 << c))) continue;
      shDraws++;
      const sp = enc.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: dAtt(this._v(this.shadowTex, { dimension: '2d', baseArrayLayer: c, arrayLayerCount: 1 }), 1),
      });
      stepR(sp, this._pShadow, this._bgShadow, this._bgShCascadeDraw[c], shArgOffsets[c]);
      stepR(sp, this._pShadowMask, this._bgShadowMask, this._bgShMaskDraw[c], shMaskOffsets[c]);
      sp.end();
    }
    this.stats.shadowDrawCalls = shDraws;

    {
      const vp1 = enc.beginRenderPass({
        colorAttachments: [cAtt(vv, { r: 0xffffffff, g: 0, b: 0, a: 0 })],
        depthStencilAttachment: dAtt(dv, 0),
      });
      setVp(vp1);
      stepR(vp1, this._pVis, this._bgVis, this._bgVisP1Param, 0);
      stepR(vp1, this._pVisMask, this._bgVisMask, this._bgVisMaskMat, 112);
      vp1.end();
    }

    this._encodeHizBuild(enc);
    {
      const cp2 = enc.beginComputePass();
      stepC(cp2, this._pPrepP2, this._bgPrepP2, 1);
      stepC(cp2, this._pClP2, this._bgClP2, 0, 12);
      cp2.end();
    }

    {
      const vp2 = enc.beginRenderPass({ colorAttachments: [cAtt(vv)], depthStencilAttachment: dAtt(dv) });
      setVp(vp2);
      stepR(vp2, this._pVis, this._bgVis, this._bgVisP2Param, 16);
      vp2.end();
    }

    this._encodeHizBuild(enc);
    for (const p of this.plugins) p.onBeforeResolve?.(enc, scene, camera);

    const swapView = (!offscreen || !this.hdrMode) ? this._v(this.context.getCurrentTexture()) : null;
    const colorTargetView = this.hdrMode ? this._hv : swapView;
    const hasPostFX = !offscreen && this.plugins.some((p) => p.onPostProcess && p.enabled !== false);
    // Plugin compute that needs only the mesh depth runs here, so it does not split the opaque pass
    for (const p of this.plugins) p.onBeforeOpaque?.(enc, scene, camera, dt);
    const endMerge = this._mergePasses(enc, setVp, colorTargetView);
    {
      const cols = this.normalMode && this.normalView
        ? [cAtt(colorTargetView, { r: 0.05, g: 0.07, b: 0.1, a: 1 }), cAtt(this.normalView, { r: 128 / 255, g: 128 / 255, b: 1, a: 0 })]
        : [cAtt(colorTargetView, { r: 0.05, g: 0.07, b: 0.1, a: 1 })];
      const rp = enc.beginRenderPass({ colorAttachments: cols, depthStencilAttachment: dAtt(dv) });
      setVp(rp);
      rp.setPipeline(this._pSky);
      rp.setBindGroup(0, this._bgSky0);
      rp.setBindGroup(1, this._bgSky1);
      rp.draw(3, 1, 0, 0);
      rp.setPipeline(this._pResolve);
      rp.setBindGroup(0, this._bgResolveGeo);
      rp.setBindGroup(1, this._bgResolveTex);
      rp.draw(3, 1, 0, 0);
      rp.end();
    }

    for (const p of this.plugins) p.onAfterResolve?.(enc);

    for (const p of this.plugins) p.onOpaque?.(enc, colorTargetView, this.depthTex, scene, camera, dt);
    // Depth and normals are final: compute that reads them runs together, then all blended draws share a pass
    for (const p of this.plugins) p.onBeforeBlend?.(enc, colorTargetView, this.depthTex, scene, camera, dt);
    for (const p of this.plugins) p.onAfterOpaque?.(enc, colorTargetView, this.depthTex, scene, camera, dt);
    endMerge();
    if (hasPostFX || taaPlugin) {
      let postPlugin = null;
      for (const p of this.plugins) if (p.onPostProcess) postPlugin = p;
      if (taaPlugin && postPlugin?.onPostPrepare) {
        const prep = postPlugin.onPostPrepare(enc, this.hdrTex, this.depthTex, camera);
        taaPlugin.onResolveTAA(enc, this.hdrTex, this.depthTex, prep, scene, camera, swapView, recordTs ? this._querySet : null, dt);
      } else if (taaPlugin && !postPlugin) {
        taaPlugin.onResolveTAA(enc, this.hdrTex, this.depthTex, null, scene, camera, swapView, recordTs ? this._querySet : null, dt);
      } else {
        for (const p of this.plugins) p.onPostProcess?.(enc, this.hdrTex, this.depthTex, swapView, camera, recordTs ? this._querySet : null);
      }
    } else if (recordTs) {
      enc.beginComputePass({ timestampWrites: { querySet: this._querySet, endOfPassWriteIndex: 1 } }).end();
    }

    if (!offscreen && this.motionMode && this.prevInstanceBuf && scene.count > 0) {
      enc.copyBufferToBuffer(this.instanceBuf, 0, this.prevInstanceBuf, 0, scene.count * INSTANCE_STRIDE_F32 * 4);
      this.prevEntityCount = scene.count;
    }

    if (doStats) {
      enc.copyBufferToBuffer(this.ctrlArgs, 0, this._ctrlReadback, 0, 208);
      if (recordTs) {
        enc.resolveQuerySet(this._querySet, 0, 2, this._queryResolveBuf, 0);
        enc.copyBufferToBuffer(this._queryResolveBuf, 0, this._queryReadBuf, 0, 16);
      }
    }

    d.queue.submit([enc.finish()]);
    this._hizValid = !offscreen;
    this._inRender = prevInRender;
    if (!offscreen) {
      this.stats.cpuEncodeMs = performance.now() - t0;
      this._frameNum++;
    }

    if (doStats) {
      this._readbackPending = true;
      const promises = [this._ctrlReadback.mapAsync(GPUMapMode.READ)];
      if (recordTs) promises.push(this._queryReadBuf.mapAsync(GPUMapMode.READ));
      Promise.all(promises).then(() => {
        const data = new U32(this._ctrlReadback.getMappedRange().slice(0));
        this._ctrlReadback.unmap();
        const st = this.stats;
        [st.totalClusters, st.hizOccluded, st.frustumCulled, st.p2Rescued, st.lod0, st.lod1, st.lod2, st.impostors] =
          [data[15], data[24], data[25], data[26], data[20], data[21], data[22], data[23]];
        st.visibleClusters = data[1] + data[5] + data[29];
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
    cp.setBindGroup(1, this._bgHizCopyParam);
    cp.dispatchWorkgroups(c8(this.hizW), c8(this.hizH), 1);

    let mw = this.hizW, mh = this.hizH;
    let m = 1;
    // Reduce 2 power-of-two mips per dispatch via workgroup shared memory (halves GPU mip barriers!)
    cp.setPipeline(this._pHizRed2);
    while (m + 1 < this.hizMips && mw >= 4 && mh >= 4) {
      const w1 = mw >> 1, h1 = mh >> 1;
      cp.setBindGroup(0, this._bgHizReduce2[m - 1]);
      cp.setBindGroup(1, this._bgHizRed2Param[m - 1]);
      cp.dispatchWorkgroups(c8(w1), c8(h1), 1);
      mw = Math.max(1, w1 >> 1); mh = Math.max(1, h1 >> 1);
      m += 2;
    }
    if (m < this.hizMips) {
      cp.setPipeline(this._pHizRed);
      for (; m < this.hizMips; m++) {
        mw = Math.max(1, mw >> 1); mh = Math.max(1, mh >> 1);
        cp.setBindGroup(0, this._bgHizReduce[m - 1]);
        cp.setBindGroup(1, this._bgHizRedParam[m - 1]);
        cp.dispatchWorkgroups(c8(mw), c8(mh), 1);
      }
    }
    cp.end();
  }

  dispose() {
    this._disposed = true;
    for (const x of [this.depthTex, this.normalTex, this.prevInstanceBuf, this._dummyClusterBuf, this._dummyEnvTex, this._dummyEnvUbo, this._dummyShTex, this._dummySpotShadowTex, this.visTex, this.hizTex, this.hdrTex, this.texArray, this.shadowTex, this.device]) x?.destroy();
  }
}
