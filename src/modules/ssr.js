/**
 * Nano3D Module: Tile-Culled Screen-Space Reflections (`@iamsopradayou/nano3d/ssr`).
 *
 * - 8x8 GPU compute tile classification + single `drawIndirect` render pass (`firstInstance = 0`):
 *   evaluates rays ONLY on screen tiles containing wet/reflective pixels (`normalTex.a > 0.015`)
 *   and skips the pass completely on dry frames (`wetness == 0` with no dry clearcoat active).
 * - Reprojected previous-frame linear HDR reflection (`TAAPlugin.outputTex` or self-history fallback):
 *   28-step geometric ray march (`step *= 1.21` up to `9 m`) + 5-step binary hit refinement,
 *   radiance clamped to `<= 14.0` to prevent neon fireflies, smooth screen-edge fade to analytical sky,
 *   and per-frame IGN roughness jitter temporally resolved by `TAAPlugin`.
 * - Hardware RGB-only color write mask (`0x7`) preserves `hdrTex.a` (diffuse albedo luminance for `GIPlugin`).
 */
import { WGSL_OCT_NORMAL, WGSL_ENV_CUBE } from '../engine/shaders.wgsl.js';

const SHADER_SSR_CULL_SG = /* wgsl */ `
enable subgroups;
struct SSRParams {
  unjitVP: mat4x4f,
  prevUnjitVP: mat4x4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  skyGlow: vec4f,
  dims: vec4f,
  march: vec4f,
  misc: vec4f,
}

@group(0) @binding(0) var<uniform> ssr: SSRParams;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var normalTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> indirectArgs: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tileList: array<u32>;

var<workgroup> wgActive: atomic<u32>;

@compute @workgroup_size(8, 8)
fn ssr_cull_cs(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_invocation_id) sgId: u32,
) {
  if (lid == 0u) { atomicStore(&wgActive, 0u); }
  workgroupBarrier();

  let rw = u32(ssr.dims.x);
  let rh = u32(ssr.dims.y);
  var hit = false;
  if (gid.x < rw && gid.y < rh) {
    let z = textureLoad(depthTex, gid.xy, 0);
    if (z > 0.0 && textureLoad(normalTex, gid.xy, 0).a > ssr.misc.w) { hit = true; }
  }
  if (subgroupAny(hit) && sgId == 0u) {
    atomicOr(&wgActive, 1u);
  }
  workgroupBarrier();

  if (lid == 0u && atomicLoad(&wgActive) != 0u) {
    let slot = atomicAdd(&indirectArgs[1], 1u);
    tileList[slot] = (wid.x & 0xffffu) | ((wid.y & 0xffffu) << 16u);
  }
}
`;

const SHADER_SSR_CULL = /* wgsl */ `
struct SSRParams {
  unjitVP: mat4x4f,
  prevUnjitVP: mat4x4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  skyGlow: vec4f,
  dims: vec4f,    // x=rw, y=rh, z=histActW, w=histActH
  march: vec4f,   // x=maxSteps, y=stepGrow, z=maxStep, w=maxDist
  misc: vec4f,    // x=maxRadiance, y=frameIdx, z=hasValidHist, w=minReflThreshold
}

@group(0) @binding(0) var<uniform> ssr: SSRParams;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var normalTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> indirectArgs: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tileList: array<u32>;

var<workgroup> wgActive: atomic<u32>;

@compute @workgroup_size(8, 8)
fn ssr_cull_cs(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_index) lid: u32,
) {
  if (lid == 0u) {
    atomicStore(&wgActive, 0u);
  }
  workgroupBarrier();

  let rw = u32(ssr.dims.x);
  let rh = u32(ssr.dims.y);
  if (gid.x < rw && gid.y < rh) {
    let z = textureLoad(depthTex, gid.xy, 0);
    if (z > 0.0) {
      let reflW = textureLoad(normalTex, gid.xy, 0).a;
      if (reflW > ssr.misc.w) {
        atomicOr(&wgActive, 1u);
      }
    }
  }
  workgroupBarrier();

  if (lid == 0u && atomicLoad(&wgActive) != 0u) {
    let slot = atomicAdd(&indirectArgs[1], 1u);
    tileList[slot] = (wid.x & 0xffffu) | ((wid.y & 0xffffu) << 16u);
  }
}
`;

const SSR_SHARED_HEAD = `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(5) var envSampler: sampler;
@group(0) @binding(7) var envCube: texture_cube_array<f32>;
@group(0) @binding(8) var<uniform> envP: array<vec4f, 108>;
` + WGSL_OCT_NORMAL + WGSL_ENV_CUBE;

const SHADER_SSR_DRAW = SSR_SHARED_HEAD + /* wgsl */ `
struct SSRParams {
  unjitVP: mat4x4f,
  prevUnjitVP: mat4x4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  skyGlow: vec4f,
  dims: vec4f,
  march: vec4f,
  misc: vec4f,
}

@group(0) @binding(1) var<uniform> ssr: SSRParams;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var normalTex: texture_2d<f32>;
@group(0) @binding(4) var histTex: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> tileList: array<u32>;

struct TileVOut {
  @builtin(position) pos: vec4f,
}

@vertex
fn ssr_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> TileVOut {
  let packed = tileList[ii];
  let tx = f32(packed & 0xffffu);
  let ty = f32((packed >> 16u) & 0xffffu);

  var c = vec2f(0.0);
  switch (vi) {
    case 0u: { c = vec2f(0.0, 0.0); }
    case 1u: { c = vec2f(1.0, 0.0); }
    case 2u: { c = vec2f(1.0, 1.0); }
    case 3u: { c = vec2f(0.0, 0.0); }
    case 4u: { c = vec2f(1.0, 1.0); }
    default: { c = vec2f(0.0, 1.0); }
  }

  let px = min((tx + c.x) * 8.0, ssr.dims.x);
  let py = min((ty + c.y) * 8.0, ssr.dims.y);
  let uv = vec2f(px / ssr.dims.x, py / ssr.dims.y);
  return TileVOut(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0));
}

fn ignNoise(p: vec2f, frameIdx: f32) -> f32 {
  let q = p + 5.588238 * f32(u32(frameIdx) & 63u);
  return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715))));
}

fn loadDepth(ip: vec2i) -> f32 {
  let rMax = vec2i(ssr.dims.xy) - vec2i(1);
  return textureLoad(depthTex, clamp(ip, vec2i(0), rMax), 0);
}

fn unprojPoint(uv: vec2f, z: f32) -> vec4f {
  return frame.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
}

fn worldFromDepth(uv: vec2f, z: f32) -> vec3f {
  let w = unprojPoint(uv, z);
  return w.xyz / max(abs(w.w), 1e-6);
}

fn viewW(uv: vec2f, z: f32) -> f32 {
  return 1.0 / max(frame.invViewProj[2].w * z + frame.invViewProj[3].w, 1e-7);
}

fn toHistVpUv(uv: vec2f) -> vec2f {
  let texDim = vec2f(textureDimensions(histTex));
  let actDim = ssr.dims.zw;
  return clamp(uv * (actDim / texDim), vec2f(0.5) / texDim, (actDim - 0.5) / texDim);
}

fn sampleHistoryClamped(uv: vec2f) -> vec3f {
  let raw = max(textureSampleLevel(histTex, envSampler, toHistVpUv(uv), 0.0).rgb, vec3f(0.0));
  return min(raw, vec3f(ssr.misc.x));
}

fn evalAnalyticSky(rd: vec3f) -> vec3f {
  let up = max(rd.y, 0.0);
  var c = mix(ssr.skyZenith.rgb, ssr.skyHorizon.rgb, pow(1.0 - up, 3.2));
  let sunDir = normalize(frame.sunDirInt.xyz);
  let s = max(dot(rd, sunDir), 0.0);
  c += ssr.skyGlow.rgb * (pow(s, 8.0) * 0.35 + pow(s, 64.0) * 0.8);
  return min(mix(c * 0.14, c, smoothstep(-0.06, 0.05, rd.y)), vec3f(ssr.misc.x));
}

fn traceSSR(ro: vec3f, rd: vec3f, j: f32, rough: f32) -> vec4f {
  if (ssr.misc.z < 0.5) { return vec4f(0.0); }
  let isClearcoat = rough < 0.055;
  let isShortRay = rough > 0.18 || isClearcoat;
  let maxSteps = select(i32(ssr.march.x), min(i32(ssr.march.x), select(16, 20, isClearcoat)), isShortRay);
  let stepGrow = select(ssr.march.y, max(ssr.march.y, select(1.30, 1.24, isClearcoat)), isShortRay);
  let refineSteps = select(5, select(3, 4, isClearcoat), isShortRay);
  let maxStep = ssr.march.z;
  let maxDist = ssr.march.w;
  let thickBias = select(0.35, 2.35, isClearcoat);

  var t = 0.12 + 0.18 * j;
  var st = select(0.16, 0.20, isShortRay);
  var tp = 0.04;

  for (var i = 0; i < 48; i++) {
    if (i >= maxSteps) { break; }
    let p = ro + rd * t;
    let q = frame.viewProj * vec4f(p, 1.0);
    if (q.w < 0.2) { break; }
    let uv = vec2f(q.x / q.w * 0.5 + 0.5, 0.5 - q.y / q.w * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { break; }

    let z = loadDepth(vec2i(uv * ssr.dims.xy));
    if (z > 0.0) {
      let w = viewW(uv, z);
      if (w < q.w - 0.02 && q.w - w < st * 1.45 + thickBias) {
        var a = tp;
        var b = t;
        for (var k = 0; k < 5; k++) {
          if (k >= refineSteps) { break; }
          let m = (a + b) * 0.5;
          let pm = frame.viewProj * vec4f(ro + rd * m, 1.0);
          let um = vec2f(pm.x / pm.w * 0.5 + 0.5, 0.5 - pm.y / pm.w * 0.5);
          let zm = max(loadDepth(vec2i(um * ssr.dims.xy)), 1e-6);
          if (viewW(um, zm) < pm.w - 0.01) {
            b = m;
          } else {
            a = m;
          }
        }
        let pf = ro + rd * b;
        let qp = ssr.prevUnjitVP * vec4f(pf, 1.0);
        if (qp.w <= 0.05) { return vec4f(0.0); }
        let prevUv = vec2f(qp.x / qp.w * 0.5 + 0.5, 0.5 - qp.y / qp.w * 0.5);
        if (prevUv.x <= 0.0 || prevUv.x >= 1.0 || prevUv.y <= 0.0 || prevUv.y >= 1.0) {
          return vec4f(0.0);
        }
        let e = min(prevUv, vec2f(1.0) - prevUv);
        let fade = smoothstep(0.0, 0.08, e.x) * smoothstep(0.0, 0.06, e.y);
        return vec4f(sampleHistoryClamped(prevUv), fade);
      }
    }

    tp = t;
    t += st;
    st = min(st * stepGrow, maxStep);
    if (t > maxDist) { break; }
  }
  return vec4f(0.0);
}

@fragment
fn ssr_fs(@builtin(position) fragCoord: vec4f) -> @location(0) vec4f {
  let halfMode = ssr.skyZenith.w < 0.75;
  let rayCoord = select(fragCoord.xy, fragCoord.xy * 2.0, halfMode);
  let ip = clamp(vec2i(rayCoord), vec2i(0), vec2i(ssr.dims.xy) - vec2i(1));
  let nrmVal = textureLoad(normalTex, ip, 0);
  let reflW = nrmVal.a;
  if (reflW <= ssr.misc.w) {
    return vec4f(0.0);
  }
  let z = loadDepth(ip);
  if (z <= 0.0) {
    return vec4f(0.0);
  }

  let uv = rayCoord / ssr.dims.xy;
  let P = worldFromDepth(uv, z);
  let toCam = frame.camPosTime.xyz - P;
  let dist = length(toCam);
  if (dist > 255.0) {
    return vec4f(0.0);
  }
  let V = toCam / max(dist, 1e-4);
  let N = decodeNormalOctY(nrmVal.rg);
  let rough = nrmVal.b;

  let j1 = ignNoise(rayCoord, ssr.misc.y);
  let j2 = ignNoise(rayCoord.yx + vec2f(17.0, 31.0), ssr.misc.y);
  let spread = clamp((rough - 0.07) * 0.40, 0.0, 0.105);
  let Nr = normalize(N + vec3f(j1 - 0.5, 0.0, j2 - 0.5) * spread);
  let R0 = reflect(-V, Nr);
  let isClearcoat = rough < 0.055;
  if (isClearcoat && ssr.skyHorizon.w < 0.5) {
    return vec4f(0.0);
  }
  let isRoad = !isClearcoat && N.y > 0.85;
  let R = normalize(vec3f(R0.x, select(R0.y, max(R0.y, 0.014), isRoad), R0.z));

  let hit = traceSSR(P + N * (0.022 + dist * 0.0012), R, j2, rough);
  var missEnv: vec3f;
  if (envP[0].x > 0.5) {
    missEnv = min(evalEnvSpecular(P, R, rough), vec3f(ssr.misc.x));
  } else {
    missEnv = evalAnalyticSky(R) * select(select(0.90, 1.08, isClearcoat), 0.78, isRoad);
  }
  let reflCol = mix(missEnv, hit.rgb, hit.w);
  let distFade = select(1.0, 1.0 - smoothstep(190.0, 255.0, dist), envP[0].x < 0.5);
  if (halfMode) {
    return vec4f(reflCol * distFade, 1.0);
  }
  let wOut = clamp(reflW * distFade, 0.0, 0.95);
  return vec4f(reflCol * wOut, 0.0);
}
`;

const SHADER_SSR_HALF_UP = /* wgsl */ `
struct SSRParams {
  unjitVP: mat4x4f,
  prevUnjitVP: mat4x4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  skyGlow: vec4f,
  dims: vec4f,
  march: vec4f,
  misc: vec4f,
}

@group(0) @binding(0) var<uniform> ssr: SSRParams;
@group(0) @binding(1) var normalTex: texture_2d<f32>;
@group(0) @binding(2) var ssrHalfTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> tileList: array<u32>;

struct TileVOut {
  @builtin(position) pos: vec4f,
}

@vertex
fn ssr_up_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> TileVOut {
  let packed = tileList[ii];
  let tx = f32(packed & 0xffffu);
  let ty = f32((packed >> 16u) & 0xffffu);
  var c = vec2f(0.0);
  switch (vi) {
    case 0u: { c = vec2f(0.0, 0.0); }
    case 1u: { c = vec2f(1.0, 0.0); }
    case 2u: { c = vec2f(1.0, 1.0); }
    case 3u: { c = vec2f(0.0, 0.0); }
    case 4u: { c = vec2f(1.0, 1.0); }
    default: { c = vec2f(0.0, 1.0); }
  }
  let px = min((tx + c.x) * 8.0, ssr.dims.x);
  let py = min((ty + c.y) * 8.0, ssr.dims.y);
  let uv = vec2f(px / ssr.dims.x, py / ssr.dims.y);
  return TileVOut(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0));
}

@fragment
fn ssr_up_fs(@builtin(position) fragCoord: vec4f) -> @location(0) vec4f {
  let ip = vec2i(fragCoord.xy);
  let reflW = textureLoad(normalTex, ip, 0).a;
  if (reflW <= ssr.misc.w) { return vec4f(0.0); }
  let halfDim = max(vec2i(1), vec2i(ssr.dims.xy) >> vec2u(1u));
  let hp = clamp(ip >> vec2u(1u), vec2i(0), halfDim - vec2i(1));
  let refl = textureLoad(ssrHalfTex, hp, 0).rgb;
  return vec4f(refl * clamp(reflW, 0.0, 0.95), 0.0);
}
`;

export class SSRPlugin {
  constructor(opts = {}) {
    this.enabled = opts.enabled !== false;
    this.requiresHDR = true;
    this.requiresNormals = true;

    this.maxSteps = opts.maxSteps ?? 28;
    this.stepGrow = opts.stepGrow ?? 1.21;
    this.maxStep = opts.maxStep ?? 9.0;
    this.maxDist = opts.maxDist ?? 220.0;
    this.maxRadiance = opts.maxRadiance ?? 14.0;
    this.minReflThreshold = opts.minReflThreshold ?? 0.026;
    this.resolutionScale = opts.resolutionScale ?? 1.0;
    this.wetness = opts.wetness ?? 1.0;
    this.allowDryClearcoat = opts.allowDryClearcoat ?? false;

    this.skyZenith = new Float32Array(opts.skyZenith || [0.07, 0.12, 0.28, 1.0]);
    this.skyHorizon = new Float32Array(opts.skyHorizon || [0.42, 0.34, 0.30, 1.0]);
    this.skyGlow = new Float32Array(opts.skyGlow || [1.0, 0.62, 0.32, 1.0]);

    this.lastActive = false;
    this.indirectArgsBuf = null;
    this.tileListBuf = null;

    this._frameIdx = 0;
    this._hasSelfHist = false;
    this._selfHistTex = null;
    this._resetIndirect = new Uint32Array([6, 0, 0, 0]);
    this._uboF32 = new Float32Array(56); // 224 bytes
    this._cullBg = null;
    this._drawBgCache = new WeakMap();
  }

  setSkyColors(zenith, horizon, sunGlow) {
    if (zenith) this.skyZenith.set(zenith.subarray ? zenith.subarray(0, 3) : zenith.slice(0, 3));
    if (horizon) this.skyHorizon.set(horizon.subarray ? horizon.subarray(0, 3) : horizon.slice(0, 3));
    if (sunGlow) this.skyGlow.set(sunGlow.subarray ? sunGlow.subarray(0, 3) : sunGlow.slice(0, 3));
  }

  setFastMode(fast) {
    this.maxSteps = fast ? 28 : 36;
  }

  async init(engine) {
    this.engine = engine;
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage, T = GPUTextureUsage;

    this.ssrUbo = d.createBuffer({ size: 224, usage: U.UNIFORM | U.COPY_DST });
    this.indirectArgsBuf = d.createBuffer({
      size: 16,
      usage: U.STORAGE | U.INDIRECT | U.COPY_DST | U.COPY_SRC,
    });
    d.queue.writeBuffer(this.indirectArgsBuf, 0, this._resetIndirect);
    this.linSamp = d.createSampler({
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
    });

    this._blackTex = d.createTexture({ size: [1, 1], format: 'rgba16float', usage: T.TEXTURE_BINDING });

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };
    const [mCull, mDraw, mUp] = await Promise.all([
      mkMod('ssrCull', this.r.supportsSubgroups ? SHADER_SSR_CULL_SG : SHADER_SSR_CULL),
      mkMod('ssrDraw', SHADER_SSR_DRAW),
      mkMod('ssrUp', SHADER_SSR_HALF_UP),
    ]);

    const addBlendTarget = {
      format: 'rgba16float',
      blend: {
        color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
      },
      writeMask: 0x7, // RED | GREEN | BLUE — preserves HDR alpha for GIPlugin
    };
    const halfFmt = this.r.supportsRG11B10Render ? 'rg11b10ufloat' : 'rgba16float';
    this._halfFmt = halfFmt;

    [this.pCull, this.pDraw, this.pDrawHalf, this.pUp] = await Promise.all([
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mCull, entryPoint: 'ssr_cull_cs' } }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mDraw, entryPoint: 'ssr_vs' },
        fragment: { module: mDraw, entryPoint: 'ssr_fs', targets: [addBlendTarget] },
        primitive: { topology: 'triangle-list' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
      }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mDraw, entryPoint: 'ssr_vs' },
        fragment: { module: mDraw, entryPoint: 'ssr_fs', targets: [{ format: halfFmt }] },
        primitive: { topology: 'triangle-list' },
      }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mUp, entryPoint: 'ssr_up_vs' },
        fragment: { module: mUp, entryPoint: 'ssr_up_fs', targets: [addBlendTarget] },
        primitive: { topology: 'triangle-list' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
      }),
    ]);

    if (this.r.allocW && this.r.allocH) {
      this.onResize(this.r.allocW, this.r.allocH);
    }
  }

  onResize(allocW, allocH) {
    this.tileListBuf?.destroy();
    this._selfHistTex?.destroy();
    this._halfTex?.destroy();
    this._selfHistTex = null;
    this._hasSelfHist = false;

    const maxTiles = Math.max(16, Math.ceil(allocW / 8) * Math.ceil(allocH / 8));
    this.tileListBuf = this.r.device.createBuffer({
      size: maxTiles * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this._halfTex = this.r.device.createTexture({
      size: [Math.max(2, allocW >> 1), Math.max(2, allocH >> 1)],
      format: this._halfFmt || 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this._halfView = this._halfTex.createView();
    this._allocW = allocW;
    this._allocH = allocH;
    this._cullBg = null;
    this._upBg = null;
    this._drawBgCache = new WeakMap();
    this._halfBgCache = new WeakMap();
  }

  _getCullBg() {
    const r = this.r;
    if (this._cullBg && this._lastDepth === r.depthTex && this._lastNorm === r.normalTex) {
      return this._cullBg;
    }
    this._lastDepth = r.depthTex;
    this._lastNorm = r.normalTex;
    this._cullBg = r._bg(this.pCull, 0, [
      [0, this.ssrUbo],
      [1, r.depthTex.createView()],
      [2, r.normalTex.createView()],
      [3, this.indirectArgsBuf],
      [4, this.tileListBuf],
    ]);
    return this._cullBg;
  }

  onEnvironmentRebuilt() {
    this._drawBgCache = new WeakMap();
    this._halfBgCache = new WeakMap();
  }

  _getDrawBg(histTex, half = false) {
    const r = this.r;
    const cache = half ? this._halfBgCache : this._drawBgCache;
    let slot = cache.get(histTex);
    if (slot && slot.depth === r.depthTex && slot.norm === r.normalTex && slot.env === r.envTex && slot.envUbo === r.envUbo) {
      return slot.bg;
    }
    const bg = r._bg(half ? this.pDrawHalf : this.pDraw, 0, [
      [0, r.frameUbo],
      [1, this.ssrUbo],
      [2, r.depthTex.createView()],
      [3, r.normalTex.createView()],
      [4, histTex.createView()],
      [5, this.linSamp],
      [6, this.tileListBuf],
      [7, r.envTex.createView({ dimension: 'cube-array' })],
      [8, r.envUbo],
    ]);
    cache.set(histTex, { depth: r.depthTex, norm: r.normalTex, env: r.envTex, envUbo: r.envUbo, bg });
    return bg;
  }

  _getUpBg() {
    const r = this.r;
    if (this._upBg && this._lastUpNorm === r.normalTex) return this._upBg;
    this._lastUpNorm = r.normalTex;
    this._upBg = r._bg(this.pUp, 0, [
      [0, this.ssrUbo],
      [1, r.normalTex.createView()],
      [2, this._halfView],
      [3, this.tileListBuf],
    ]);
    return this._upBg;
  }

  onBeforeBlend(enc, _targetView, _depthTex, _scene, camera) {
    this._histNow = null;
    const r = this.r;
    if (!this.enabled || !this.pCull || !r.normalTex || !r.hdrMode) {
      this.lastActive = false;
      return;
    }
    // Completely skip SSR pass when road is dry and no dry clearcoat reflections are active
    if (this.wetness <= 0.005 && !this.allowDryClearcoat) {
      this.lastActive = false;
      return;
    }
    if (r.debugMode !== 0) {
      this.lastActive = false;
      return;
    }

    this.lastActive = true;
    this._frameIdx = (this._frameIdx + 1) >>> 0;
    const rw = r.renderW || 2, rh = r.renderH || 2;
    const q = r.device.queue;

    // Prefer TAAPlugin's resolved full-canvas HDR history (zero extra copy); fall back to self-history when TAA is absent
    const taa = r.plugins.find((p) => p.onResolveTAA && p.enabled !== false);
    let histTex = this._blackTex;
    let histActW = 1, histActH = 1, hasValidHist = 0;

    if (taa?.outputTex) {
      histTex = taa.outputTex;
      histActW = histTex.width;
      histActH = histTex.height;
      hasValidHist = taa.needsReset ? 0 : 1;
    } else {
      if (!this._selfHistTex && this._allocW && this._allocH) {
        this._selfHistTex = r.device.createTexture({
          size: [this._allocW, this._allocH],
          format: 'rgba16float',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
      }
      if (this._selfHistTex && this._hasSelfHist) {
        histTex = this._selfHistTex;
        histActW = rw;
        histActH = rh;
        hasValidHist = 1;
      }
    }

    const halfMode = this.resolutionScale < 0.75;
    const f = this._uboF32;
    f.set(r.unjitViewProj || camera.viewProj, 0);
    f.set(r.prevUnjitViewProj || camera.viewProj, 16);
    f.set(this.skyZenith, 32);
    f[35] = this.resolutionScale;
    f.set(this.skyHorizon, 36);
    f[39] = this.allowDryClearcoat ? 1.0 : 0.0;
    f.set(this.skyGlow, 40);
    f[44] = rw; f[45] = rh; f[46] = histActW; f[47] = histActH;
    f[48] = halfMode ? Math.min(this.maxSteps, 14) : this.maxSteps;
    f[49] = this.stepGrow; f[50] = this.maxStep; f[51] = halfMode ? Math.min(this.maxDist, 140) : this.maxDist;
    f[52] = this.maxRadiance; f[53] = this._frameIdx; f[54] = hasValidHist;
    f[55] = halfMode ? Math.max(this.minReflThreshold, 0.058) : this.minReflThreshold;

    q.writeBuffer(this.ssrUbo, 0, f);
    q.writeBuffer(this.indirectArgsBuf, 0, this._resetIndirect);

    // 1. Classify 8x8 screen tiles that contain at least 1 reflective pixel
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pCull);
    cp.setBindGroup(0, this._getCullBg());
    cp.dispatchWorkgroups(Math.ceil(rw / 8), Math.ceil(rh / 8), 1);
    cp.end();
    this._histNow = histTex;
    this._halfNow = halfMode;

    // In true half-res mode, trace 1/4 the rays into _halfTex before the blended pass!
    if (halfMode && this._halfView) {
      const hw = Math.max(1, rw >> 1), hh = Math.max(1, rh >> 1);
      const hp = enc.beginRenderPass({
        colorAttachments: [{ view: this._halfView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      });
      hp.setViewport(0, 0, hw, hh, 0, 1);
      hp.setScissorRect(0, 0, hw, hh);
      hp.setPipeline(this.pDrawHalf);
      hp.setBindGroup(0, this._getDrawBg(histTex, true));
      hp.drawIndirect(this.indirectArgsBuf, 0);
      hp.end();
    }
  }

  onAfterOpaque(enc, targetView) {
    if (!this._histNow) return;
    const r = this.r;
    // 2. Indirectly shade (or upsample in half-res mode) ONLY active reflective 8x8 tiles (RGB writeMask preserves HDR alpha)
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: r.depthView, depthReadOnly: true },
    });
    if (this._halfNow && this._halfView) {
      rp.setPipeline(this.pUp);
      rp.setBindGroup(0, this._getUpBg());
    } else {
      rp.setPipeline(this.pDraw);
      rp.setBindGroup(0, this._getDrawBg(this._histNow, false));
    }
    rp.drawIndirect(this.indirectArgsBuf, 0);
    rp.end();

    // Populate self-history fallback only when TAAPlugin is not attached
    if (this._histNow !== r.plugins.find((p) => p.onResolveTAA && p.enabled !== false)?.outputTex && this._selfHistTex) {
      enc.copyTextureToTexture({ texture: r.hdrTex }, { texture: this._selfHistTex }, [r.renderW || 2, r.renderH || 2, 1]);
      this._hasSelfHist = true;
    }
  }

  dispose() {
    this.ssrUbo?.destroy();
    this.indirectArgsBuf?.destroy();
    this.tileListBuf?.destroy();
    this._halfTex?.destroy();
    this._selfHistTex?.destroy();
    this._blackTex?.destroy();
  }
}
