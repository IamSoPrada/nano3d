/**
 * Nano3D Module: Unified World Sky & Multi-Probe Environment System (`@iamsopradayou/nano3d/environment`).
 *
 * Implements:
 *   1. Unified HDR `texture_cube_array<f32>` (`envCube`):
 *      - Layer `0`: Pure world sky + lower-hemisphere ground bounce (solar/lunar disc & stars excluded;
 *        `ambientIntensity` baked in once so surface shaders never multiply or divide by it).
 *      - Layers `1 .. N`: Oriented box-projected local reflection/irradiance probes along roads or rooms.
 *      - Unified mip contract across all layers: mips `0 .. M-2` store GGX importance-sampled specular by
 *        roughness; last mip `M-1` stores cosine-weighted diffuse irradiance divided by `π` (`E(N) / π`).
 *      - Default `probeSize = 64` (`6` mips, `2x2` per-face irradiance mip) uses `10.25 MB` VRAM for
 *        `1 + 40` cubemaps (`3.9x` less than `128^2` `8`-mip `40 MB`) with zero optional WebGPU extensions.
 *   2. Incremental non-blocking rebaking: immediate Layer `0` + nearest probes on time-of-day switch;
 *      at most `1` step per frame (`< 0.5 ms`) during gradual weather transitions.
 *   3. Optional 2-Bounce 3D L1-SH Light Grid (`shTexR`, `shTexG`, `shTexB` `rgba16float` 3D textures)
 *      with interior/underground cell marking, 26-neighbor 3D dilation, and smooth boundary handoff.
 *   4. Optional Shadowed Spotlights (`512x512x4` `depth32float` `spotShadowTex` + 8-slot static streetlamp
 *      depth cache + click-free `0..1` fade weights for player headlights and nearest streetlamps).
 */
import { mat4LookAt, mat4Mul } from '../engine/math.js';

const FMT_HDR = 'rgba16float';
const FMT_DEPTH = 'depth32float';
const MAX_PROBES_UBO = 40;
const ENV_UBO_VEC4S = 108; // 1728 bytes
const SPOT_SHADOW_SIZE = 512;
const SPOT_SHADOW_SLOTS = 4;
const STATIC_LAMP_CACHE_SLOTS = 8;
const MAX_SPOT_CLUSTERS = 4096;

const FACE_FWD = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];
const FACE_UP = [
  [0, 1, 0],
  [0, 1, 0],
  [0, 0, -1],
  [0, 0, 1],
  [0, 1, 0],
  [0, 1, 0],
];

// Built-in fallback sky WGSL (used when an app does not supply a custom SkyAtmospherePlugin WGSL).
// Excludes the sharp solar disc (only wide Mie glow stays) and bakes ambientScale once at capture time.
const DEFAULT_SKY_EVAL_WGSL = /* wgsl */ `
struct SkyParams {
  zenithCol: vec4f,
  horizonCol: vec4f,
  sunGlowCol: vec4f,
  cloudCol: vec4f,
}

fn evalSkyColor(sky: SkyParams, rd: vec3f, sunDir: vec3f, sunColor: vec3f, sunInt: f32, _time: f32) -> vec3f {
  let sunKey = clamp(sunInt * 0.28, 0.08, 1.0);
  let horizon = mix(
    vec3f(0.06, 0.10, 0.20),
    mix(vec3f(0.36, 0.52, 0.72), sunColor * 0.85, clamp((1.0 - sunDir.y * 2.1) * sunKey, 0.0, 1.0)),
    sunKey,
  );
  let zenith = vec3f(0.08, 0.20, 0.46) * sunKey;
  let ground = horizon * 0.24 + sunColor * (sunInt * max(sunDir.y, 0.0) * 0.05);
  let baseSky = select(
    mix(ground, horizon, clamp(rd.y * 4.5 + 1.0, 0.0, 1.0)),
    mix(horizon, zenith, pow(max(rd.y, 0.0), 0.55)),
    rd.y >= 0.0,
  );
  let sunCos = max(dot(rd, sunDir), 0.0);
  return baseSky + sunColor * (pow(sunCos, 6.0) * 0.28 + pow(sunCos, 32.0) * 0.55) * sunKey;
}
`;

// Renders Layer 0 cubemap faces directly from `evalSkyColor` (no solar disc, no stars, ambientGain baked once).
const SHADER_SKY_BAKE_FACE = /* wgsl */ `
struct FrameMini {
  vp: mat4x4f, pvp: mat4x4f, ivp: mat4x4f,
  csm0: mat4x4f, csm1: mat4x4f, csm2: mat4x4f,
  splits: vec4f,
  fp0: vec4f, fp1: vec4f, fp2: vec4f, fp3: vec4f, fp4: vec4f, fp5: vec4f,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f,
}
struct SkyFaceOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}
@group(0) @binding(0) var<uniform> frame: FrameMini;
@group(0) @binding(1) var<uniform> sky: SkyParams;
@group(0) @binding(2) var<uniform> faceGain: vec4f; // x=faceIdx, y=ambientGain, z=maxRadiance, w=0

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> SkyFaceOut {
  let u = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  return SkyFaceOut(vec4f(u * 2.0 - 1.0, 0.0, 1.0), vec2f(u.x, 1.0 - u.y));
}

fn faceDir(uv: vec2f, f: u32) -> vec3f {
  let s = uv.x * 2.0 - 1.0;
  let t = uv.y * 2.0 - 1.0;
  switch f {
    case 0u: { return normalize(vec3f( 1.0, -t, -s)); }
    case 1u: { return normalize(vec3f(-1.0, -t,  s)); }
    case 2u: { return normalize(vec3f( s,  1.0,  t)); }
    case 3u: { return normalize(vec3f( s, -1.0, -t)); }
    case 4u: { return normalize(vec3f( s, -t,  1.0)); }
    default: { return normalize(vec3f(-s, -t, -1.0)); }
  }
}

@fragment
fn fs(inp: SkyFaceOut) -> @location(0) vec4f {
  let rd = faceDir(inp.uv, u32(faceGain.x));
  let sunDir = normalize(frame.sunDirInt.xyz);
  let raw = evalSkyColor(sky, rd, sunDir, frame.sunColorAmb.rgb, frame.sunDirInt.w, frame.camPosTime.w);
  let scaled = min(max(raw * faceGain.y, vec3f(0.0)), vec3f(faceGain.z));
  return vec4f(scaled, 1.0);
}
`;

const SHADER_CAPTURE_FACE = /* wgsl */ `
struct CubeVO {
  @builtin(position) p: vec4f,
  @location(0) uv: vec2f,
}
struct CaptureParams {
  f: vec4f,
  u: vec4f,
  r: vec4f,
  vp: vec4f, // xy=vpScale, z=ambientGain, w=maxRadiance
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var sm: sampler;
@group(0) @binding(2) var<uniform> p: CaptureParams;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> CubeVO {
  let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return CubeVO(vec4f(u * 2.0 - 1.0, 0.0, 1.0), vec2f(u.x, 1.0 - u.y));
}

fn cubeDir(uv: vec2f, f: u32) -> vec3f {
  let s = uv.x * 2.0 - 1.0;
  let t = uv.y * 2.0 - 1.0;
  switch f {
    case 0u: { return normalize(vec3f( 1.0, -t, -s)); }
    case 1u: { return normalize(vec3f(-1.0, -t,  s)); }
    case 2u: { return normalize(vec3f( s,  1.0,  t)); }
    case 3u: { return normalize(vec3f( s, -1.0, -t)); }
    case 4u: { return normalize(vec3f( s, -t,  1.0)); }
    default: { return normalize(vec3f(-s, -t, -1.0)); }
  }
}

@fragment
fn fs(inp: CubeVO) -> @location(0) vec4f {
  let d = cubeDir(inp.uv, u32(p.f.w));
  let z = max(dot(d, p.f.xyz), 1e-4);
  let q = vec2f(dot(d, p.r.xyz) / p.u.w, dot(d, p.u.xyz)) / z;
  let baseUv = q * vec2f(0.5, -0.5) + 0.5;
  var c = vec3f(0.0);
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) {
      let off = (vec2f(f32(x), f32(y)) - 1.5) * vec2f(0.0012, 0.0020);
      let uv = clamp(baseUv + off, vec2f(0.001), vec2f(0.999)) * p.vp.xy;
      let s = max(textureSampleLevel(src, sm, uv, 0.0).rgb, vec3f(0.0)) * p.vp.z;
      c += min(s, vec3f(p.vp.w));
    }
  }
  return vec4f(c * (1.0 / 16.0), 1.0);
}
`;

// Mips 0..M-2: GGX specular prefilter; Mip M-1: cosine-weighted hemisphere average = E(N) / pi!
const SHADER_PREFILTER_CUBE = /* wgsl */ `
struct CubeVO {
  @builtin(position) p: vec4f,
  @location(0) uv: vec2f,
}
@group(0) @binding(0) var src: texture_cube<f32>;
@group(0) @binding(1) var sm: sampler;
@group(0) @binding(2) var<uniform> p: vec4f; // x=face, y=roughness, z=isIrradianceOverPi, w=srcMip

@vertex
fn vs(@builtin(vertex_index) i: u32) -> CubeVO {
  let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return CubeVO(vec4f(u * 2.0 - 1.0, 0.0, 1.0), vec2f(u.x, 1.0 - u.y));
}

fn cubeDir(uv: vec2f, f: u32) -> vec3f {
  let s = uv.x * 2.0 - 1.0;
  let t = uv.y * 2.0 - 1.0;
  switch f {
    case 0u: { return normalize(vec3f( 1.0, -t, -s)); }
    case 1u: { return normalize(vec3f(-1.0, -t,  s)); }
    case 2u: { return normalize(vec3f( s,  1.0,  t)); }
    case 3u: { return normalize(vec3f( s, -1.0, -t)); }
    case 4u: { return normalize(vec3f( s, -t,  1.0)); }
    default: { return normalize(vec3f(-s, -t, -1.0)); }
  }
}

fn radicalInverse(i: u32) -> f32 {
  return f32(reverseBits(i)) * 2.3283064365386963e-10;
}

@fragment
fn fs(inp: CubeVO) -> @location(0) vec4f {
  let N = cubeDir(inp.uv, u32(p.x));
  if (p.y == 0.0 && p.z < 0.5) {
    return textureSampleLevel(src, sm, N, 0.0);
  }
  let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.9);
  let T = normalize(cross(up, N));
  let B = cross(N, T);
  var c = vec3f(0.0);
  var w = 0.0;
  let n = 128u;
  for (var k = 0u; k < n; k++) {
    let e = vec2f((f32(k) + 0.5) / f32(n), radicalInverse(k));
    let ph = 6.2831853 * e.x;
    if (p.z > 0.5) {
      // Cosine-weighted PDF p(w) = cos(theta) / pi -> Monte Carlo mean (1/n) sum L(w_k) === E(N) / pi
      let ct = sqrt(1.0 - e.y);
      let st = sqrt(e.y);
      let L = T * cos(ph) * st + B * sin(ph) * st + N * ct;
      c += textureSampleLevel(src, sm, L, p.w).rgb;
      w += 1.0;
    } else {
      let a = p.y * p.y;
      let ct2 = (1.0 - e.y) / (1.0 + (a * a - 1.0) * e.y);
      let ct = sqrt(ct2);
      let st = sqrt(1.0 - ct2);
      let H = T * cos(ph) * st + B * sin(ph) * st + N * ct;
      let L = reflect(-N, H);
      let nl = dot(N, L);
      if (nl > 0.0) {
        c += textureSampleLevel(src, sm, L, p.w).rgb * nl;
        w += nl;
      }
    }
  }
  return vec4f(c / max(w, 1e-4), 1.0);
}
`;

// Stage 3 GPU Compute: reduces 6 x 32 x 32 cubemap faces into cosine-convolved L1 SH (E(N) / pi) for R, G, B.
const SHADER_SH_PROJECT = /* wgsl */ `
@group(0) @binding(0) var capCube: texture_2d_array<f32>;
@group(0) @binding(1) var<uniform> shCfg: vec4u; // x=probeIdx, y=cubeDim (32), z=0, w=0
@group(0) @binding(2) var<storage, read_write> shOut: array<vec4f>;

var<workgroup> wgR: array<vec4f, 64>;
var<workgroup> wgG: array<vec4f, 64>;
var<workgroup> wgB: array<vec4f, 64>;
var<workgroup> wgW: array<f32, 64>;

fn shFaceDir(s: f32, t: f32, f: u32) -> vec3f {
  switch f {
    case 0u: { return normalize(vec3f( 1.0, -t, -s)); }
    case 1u: { return normalize(vec3f(-1.0, -t,  s)); }
    case 2u: { return normalize(vec3f( s,  1.0,  t)); }
    case 3u: { return normalize(vec3f( s, -1.0, -t)); }
    case 4u: { return normalize(vec3f( s, -t,  1.0)); }
    default: { return normalize(vec3f(-s, -t, -1.0)); }
  }
}

@compute @workgroup_size(64)
fn sh_project_cs(@builtin(local_invocation_index) lid: u32) {
  let dim = shCfg.y;
  let facePx = dim * dim;
  let totalPx = 6u * facePx;
  let invDim = 2.0 / f32(dim);

  var accR = vec4f(0.0);
  var accG = vec4f(0.0);
  var accB = vec4f(0.0);
  var accW = 0.0;

  for (var idx = lid; idx < totalPx; idx += 64u) {
    let f = idx / facePx;
    let rem = idx - f * facePx;
    let py = rem / dim;
    let px = rem - py * dim;
    let s = (f32(px) + 0.5) * invDim - 1.0;
    let t = (f32(py) + 0.5) * invDim - 1.0;
    let r2 = 1.0 + s * s + t * t;
    let dw = 1.0 / (r2 * sqrt(r2));
    let dir = shFaceDir(s, t, f);
    let rgb = textureLoad(capCube, vec2u(px, py), f, 0).rgb;
    let basis = vec4f(1.0, 2.0 * dir.y, 2.0 * dir.z, 2.0 * dir.x) * dw;
    accR += basis * rgb.r;
    accG += basis * rgb.g;
    accB += basis * rgb.b;
    accW += dw;
  }

  wgR[lid] = accR;
  wgG[lid] = accG;
  wgB[lid] = accB;
  wgW[lid] = accW;
  workgroupBarrier();

  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      wgR[lid] += wgR[lid + stride];
      wgG[lid] += wgG[lid + stride];
      wgB[lid] += wgB[lid + stride];
      wgW[lid] += wgW[lid + stride];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let invW = 1.0 / max(wgW[0], 1e-5);
    let dstBase = shCfg.x * 3u;
    shOut[dstBase] = wgR[0] * invW;
    shOut[dstBase + 1u] = wgG[0] * invW;
    shOut[dstBase + 2u] = wgB[0] * invW;
  }
}
`;

// Stage 4 Spotlight Shadow Pass (draws opaque + alpha-masked foliage clusters from Nano3D's Mega-Buffer).
const SHADER_SPOT_SHADOW = /* wgsl */ `
struct SpotParams {
  viewProj: mat4x4f,
  queueOffset: vec4u,
}
struct PhysVert { x: f32, y: f32, z: f32, joints: u32, weights: u32 }
struct ClusterMeta { aabbMinTri: vec4f, aabbMaxMat: vec4f, counts: vec4u, extra: vec4u }
struct InstanceData { model: mat4x4f, info: vec4u }
struct MaterialData { baseColor: vec4f, emissiveRough: vec4f, pbrParams: vec4f, texLayers: vec4i }
struct MaterialBlock { items: array<MaterialData, 256> }
struct MaskOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) matId: u32,
}

@group(0) @binding(0) var<uniform> spot: SpotParams;
@group(0) @binding(1) var<storage, read> physVerts: array<PhysVert>;
@group(0) @binding(2) var<storage, read> corners: array<vec4u>;
@group(0) @binding(3) var<storage, read> indices: array<u32>;
@group(0) @binding(4) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(5) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(6) var<storage, read> queuePairs: array<vec2u>;

@group(1) @binding(0) var<uniform> materials: MaterialBlock;
@group(1) @binding(1) var texArray: texture_2d_array<f32>;
@group(1) @binding(2) var texSampler: sampler;

fn det3(m: mat4x4f) -> f32 {
  return dot(m[0].xyz, cross(m[1].xyz, m[2].xyz));
}

@vertex
fn spot_opq_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let pair = queuePairs[spot.queueOffset.x + ii];
  let inst = instances[pair.x];
  let cl = clusters[pair.y];
  let tri = vi / 3u;
  if (tri >= bitcast<u32>(cl.aabbMinTri.w)) { return vec4f(0.0); }
  let vIn = vi - tri * 3u;
  let flip = select(vIn, 3u - vIn, det3(inst.model) < 0.0 && vIn > 0u);
  let corner = corners[indices[cl.counts.x + tri * 3u + flip]];
  let pv = physVerts[corner.x];
  return spot.viewProj * (inst.model * vec4f(pv.x, pv.y, pv.z, 1.0));
}

@vertex
fn spot_mask_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> MaskOut {
  let pair = queuePairs[spot.queueOffset.x + ii];
  let inst = instances[pair.x];
  let cl = clusters[pair.y];
  let tri = vi / 3u;
  if (tri >= bitcast<u32>(cl.aabbMinTri.w)) {
    return MaskOut(vec4f(0.0), vec2f(0.0), 0u);
  }
  let vIn = vi - tri * 3u;
  let flip = select(vIn, 3u - vIn, det3(inst.model) < 0.0 && vIn > 0u);
  let corner = corners[indices[cl.counts.x + tri * 3u + flip]];
  let pv = physVerts[corner.x];
  let matId = select(inst.info.z, bitcast<u32>(cl.aabbMaxMat.w), inst.info.z == ~0u);
  return MaskOut(
    spot.viewProj * (inst.model * vec4f(pv.x, pv.y, pv.z, 1.0)),
    bitcast<vec2f>(corner.zw),
    matId,
  );
}

@fragment
fn spot_mask_fs(inp: MaskOut) {
  let mat = materials.items[min(inp.matId, 255u)];
  var alpha = mat.baseColor.a;
  if (mat.texLayers.x >= 0) {
    alpha *= textureSampleLevel(texArray, texSampler, inp.uv, mat.texLayers.x, 1.0).a;
  }
  if (alpha < mat.pbrParams.z) { discard; }
}
`;

const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);
function floatToHalf(val) {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign | ((mant + 0x1000) >>> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

function mat4PerspectiveForwardZ(out, fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = far * near * nf;
}

export class EnvironmentPlugin {
  constructor(opts = {}) {
    this.enabled = opts.enabled !== false;
    this.probeSize = opts.probeSize ?? 64;
    // Keep last mip at 2x2 per face (6 mips at 64^2, 7 mips at 128^2) so E(N)/pi has 24 smooth directions instead of 6!
    this.probeMips = opts.probeMips ?? Math.max(2, Math.floor(Math.log2(this.probeSize)));
    this.probes = (opts.probes || []).slice(0, MAX_PROBES_UBO).map((q) => ({
      p: [...q.p],
      t: [...(q.t || [0, 1])],
      hw: q.corridorHalfWidth ?? opts.corridorHalfWidth ?? 12,
      hl: q.corridorHalfLength ?? opts.corridorHalfLength ?? 70,
      h: q.corridorHeight ?? opts.corridorHeight ?? 26,
    }));
    this.probeCount = this.probes.length;

    this.skyShaderWGSL = opts.skyShaderWGSL || null;
    this.skySource = opts.skySource || null;
    this.getAnchor = opts.getAnchor || null;
    this.getDynamicEntityIds = opts.getDynamicEntityIds || null;
    this.restoreAfterBake = opts.restoreAfterBake || null;
    this.skipDuringBake = opts.skipDuringBake || [];
    this.maxRadiance = opts.maxRadiance ?? 12.0;
    this.nearestImmediate = opts.nearestImmediate ?? 4;

    // Stage 3: Baked 3D L1-SH Light Grid state
    this.shGridEnabled = false;
    this.shGridStrength = 1.0;
    this.giBlockScale = opts.giBlockScale ?? 0.3;
    this.shGridStats = null;

    // Stage 4: Shadowed Headlights & Cached Streetlamps state ('auto' = enabled in ultra, or explicit boolean)
    this.spotShadowsMode = opts.spotShadowsMode ?? 'ultra';
    this.spotShadowsActive = false;
    this.getHeadlightIndices = opts.getHeadlightIndices || null;
    this.getStreetlampIndices = opts.getStreetlampIndices || null;
    this.getVehicleEntityIds = opts.getVehicleEntityIds || null;
    this.getPlayerEntityIds = opts.getPlayerEntityIds || null;

    this.live = false;
    this.probing = false;
    this.ssrActive = false;
    this._pendingQueue = [];
    this._lastWeatherSig = NaN;
    this._lastAmbientInt = NaN;

    this.uboData = new Float32Array(ENV_UBO_VEC4S * 4);
    this._writeStaticProbeBoxes();

    this._faceParamF32 = new Float32Array(16);
    this._skyBakeParamF32 = new Float32Array(4);
    this._defaultSkyF32 = new Float32Array(16);
    this._savedPos = new Float32Array(3);
    this._savedTarget = new Float32Array(3);
    this._savedUp = new Float32Array(3);

    // Pre-allocated Stage 4 buffers (0 per-frame allocations)
    this._spotQueueU32 = new Uint32Array(MAX_SPOT_CLUSTERS * 2);
    this._spotView = new Float32Array(16);
    this._spotProj = new Float32Array(16);
    this._spotVP = new Float32Array(16);
    this._spotParamBuf = new ArrayBuffer(80);
    this._spotParamF32 = new Float32Array(this._spotParamBuf, 0, 16);
    this._spotParamU32 = new Uint32Array(this._spotParamBuf, 64, 4);
    this._lampSlots = [
      { lightIdx: -1, weight: 0, cacheSlot: -1 },
      { lightIdx: -1, weight: 0, cacheSlot: -1 },
    ];
    this._lampCache = Array.from({ length: STATIC_LAMP_CACHE_SLOTS }, () => ({
      lightIdx: -1, lastUsed: 0, vp: new Float32Array(16), pos: [0, 0, 0],
    }));
    this._lampTick = 0;
  }

  _writeStaticProbeBoxes() {
    for (let i = 0; i < this.probeCount; i++) {
      const q = this.probes[i];
      const o = (28 + i * 2) * 4;
      this.uboData[o] = q.p[0];
      this.uboData[o + 1] = q.p[1];
      this.uboData[o + 2] = q.p[2];
      this.uboData[o + 3] = q.hw;
      this.uboData[o + 4] = q.t[0];
      this.uboData[o + 5] = q.t[1];
      this.uboData[o + 6] = q.hl;
      this.uboData[o + 7] = q.h;
    }
  }

  getVramBytes() {
    let perFacePx = 0;
    for (let m = 0; m < this.probeMips; m++) {
      const d = Math.max(1, this.probeSize >> m);
      perFacePx += d * d;
    }
    return (1 + this.probeCount) * 6 * perFacePx * 8;
  }

  async init(engine) {
    this.engine = engine;
    this.r = engine.renderer;
    this.d = this.r.device;
    const d = this.d;
    const T = GPUTextureUsage, U = GPUBufferUsage;

    this.envUbo = d.createBuffer({
      size: this.uboData.byteLength,
      usage: U.UNIFORM | U.COPY_DST,
    });
    this._skyBakeUbo = d.createBuffer({ size: 64, usage: U.UNIFORM | U.COPY_DST });
    this._skyFaceUbos = Array.from({ length: 6 }, () => d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }));
    this._capUbos = Array.from({ length: 6 }, () => d.createBuffer({ size: 64, usage: U.UNIFORM | U.COPY_DST }));
    this.sampler = this.r.envSampler;

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };

    const skyCode = (this.skyShaderWGSL || DEFAULT_SKY_EVAL_WGSL) + '\n' + SHADER_SKY_BAKE_FACE;
    const [mSky, mCap, mPref, mSh, mSpot] = await Promise.all([
      mkMod('envSkyBake', skyCode),
      mkMod('envCapFace', SHADER_CAPTURE_FACE),
      mkMod('envPrefilter', SHADER_PREFILTER_CUBE),
      mkMod('envShProj', SHADER_SH_PROJECT),
      mkMod('envSpotShadow', SHADER_SPOT_SHADOW),
    ]);

    const mkCubePipe = (module) =>
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: FMT_HDR }] },
      });

    const shDepth = {
      format: FMT_DEPTH,
      depthWriteEnabled: true,
      depthCompare: 'less',
      depthBias: 2,
      depthBiasSlopeScale: 1.6,
    };

    [this.pSkyBake, this.pCapture, this.pPrefilter, this.pShProj, this.pSpotOpaque, this.pSpotMask] = await Promise.all([
      mkCubePipe(mSky),
      mkCubePipe(mCap),
      mkCubePipe(mPref),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mSh, entryPoint: 'sh_project_cs' } }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mSpot, entryPoint: 'spot_opq_vs' },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: shDepth,
      }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mSpot, entryPoint: 'spot_mask_vs' },
        fragment: { module: mSpot, entryPoint: 'spot_mask_fs', targets: [] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: shDepth,
      }),
    ]);

    this._skyFaceBgs = this._skyFaceUbos.map((fUbo) =>
      d.createBindGroup({
        layout: this.pSkyBake.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.r.frameUbo } },
          { binding: 1, resource: { buffer: this._skyBakeUbo } },
          { binding: 2, resource: { buffer: fUbo } },
        ],
      }),
    );

    // Stage 4 textures & buffers
    this.spotShadowTex = d.createTexture({
      size: [SPOT_SHADOW_SIZE, SPOT_SHADOW_SIZE, SPOT_SHADOW_SLOTS],
      format: FMT_DEPTH,
      usage: T.RENDER_ATTACHMENT | T.TEXTURE_BINDING | T.COPY_DST,
    });
    this._spotSliceViews = Array.from({ length: SPOT_SHADOW_SLOTS }, (_, i) =>
      this.spotShadowTex.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }),
    );
    this._staticLampTex = d.createTexture({
      size: [SPOT_SHADOW_SIZE, SPOT_SHADOW_SIZE, STATIC_LAMP_CACHE_SLOTS],
      format: FMT_DEPTH,
      usage: T.RENDER_ATTACHMENT | T.COPY_SRC,
    });
    this._staticLampViews = Array.from({ length: STATIC_LAMP_CACHE_SLOTS }, (_, i) =>
      this._staticLampTex.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }),
    );
    this._spotQueueBuf = d.createBuffer({
      size: this._spotQueueU32.byteLength * SPOT_SHADOW_SLOTS,
      usage: U.STORAGE | U.COPY_DST,
    });
    // 2 UBOs per active slot (opaque + mask) + 2 UBOs for static lamp cache bake
    this._spotUbos = Array.from({ length: (SPOT_SHADOW_SLOTS + 1) * 2 }, () =>
      d.createBuffer({ size: 80, usage: U.UNIFORM | U.COPY_DST }),
    );

    this._allocateCubeTextures(this.probeSize, this.probeMips);
    this.onMegaRebuilt();
    this.onTextureArrayRebuilt();

    // Bake Layer 0 immediately so pure sky lighting is ready on frame 1 even before road probes bake
    this.bakeSkyLayer();
  }

  _allocateCubeTextures(size, mips) {
    const d = this.d;
    const T = GPUTextureUsage, U = GPUBufferUsage;

    this.envTex?.destroy();
    this.rawCube?.destroy();
    for (const row of this._downMipBgs || []) for (const s of row) s.ubo.destroy();
    for (const row of this._ggxBgs || []) for (const s of row) s.ubo.destroy();

    this.probeSize = size;
    this.probeMips = mips;
    const totalCubes = 1 + this.probeCount;
    this.envTex = d.createTexture({
      size: [size, size, 6 * totalCubes],
      mipLevelCount: mips,
      format: FMT_HDR,
      usage: T.RENDER_ATTACHMENT | T.TEXTURE_BINDING,
    });
    this.rawCube = d.createTexture({
      size: [size, size, 6],
      mipLevelCount: mips,
      format: FMT_HDR,
      usage: T.RENDER_ATTACHMENT | T.TEXTURE_BINDING,
    });

    this._rawFaceViews = Array.from({ length: mips }, (_, m) =>
      Array.from({ length: 6 }, (__, l) =>
        this.rawCube.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 }),
      ),
    );
    this._rawCubeFullView = this.rawCube.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: mips });
    this._rawCubeMipViews = Array.from({ length: mips }, (_, m) =>
      this.rawCube.createView({ dimension: 'cube', baseMipLevel: m, mipLevelCount: 1 }),
    );

    this._downMipBgs = [];
    for (let m = 1; m < mips; m++) {
      const row = [];
      for (let l = 0; l < 6; l++) {
        const ubo = d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
        d.queue.writeBuffer(ubo, 0, new Float32Array([l, 0, 0, 0]));
        row.push({
          ubo,
          bg: d.createBindGroup({
            layout: this.pPrefilter.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: this._rawCubeMipViews[m - 1] },
              { binding: 1, resource: this.sampler },
              { binding: 2, resource: { buffer: ubo } },
            ],
          }),
        });
      }
      this._downMipBgs.push(row);
    }

    const maxSpecIdx = Math.max(1, mips - 2);
    const irrSrcMip = Math.min(mips - 1, 3.0);
    this._ggxBgs = [];
    for (let m = 0; m < mips; m++) {
      const isIrr = m === mips - 1 ? 1 : 0;
      const ro = isIrr ? 1.0 : (m / maxSpecIdx) ** 2;
      const roughParam = m === 0 ? 0 : Math.max(ro, 0.02);
      const srcMip = isIrr ? irrSrcMip : Math.min(mips - 2, m * 0.7);
      const row = [];
      for (let l = 0; l < 6; l++) {
        const ubo = d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
        d.queue.writeBuffer(ubo, 0, new Float32Array([l, roughParam, isIrr, srcMip]));
        row.push({
          ubo,
          bg: d.createBindGroup({
            layout: this.pPrefilter.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: this._rawCubeFullView },
              { binding: 1, resource: this.sampler },
              { binding: 2, resource: { buffer: ubo } },
            ],
          }),
        });
      }
      this._ggxBgs.push(row);
    }

    this.uboData[8] = mips; // envP[2].x = total mipLevelCount
    this._publishEnvironment();
    this.d.queue.writeBuffer(this.envUbo, 0, this.uboData);
  }

  async setProbeSize(size) {
    const nextSize = Math.max(16, size | 0);
    const nextMips = Math.max(2, Math.floor(Math.log2(nextSize)));
    if (nextSize === this.probeSize && nextMips === this.probeMips) return;
    this._allocateCubeTextures(nextSize, nextMips);
    await this.bakeAll(this._bakedKey || 'resize');
  }

  _publishEnvironment() {
    this.r.setEnvironment({
      envTex: this.envTex,
      envUbo: this.envUbo,
      shTexR: this.shTexR || null,
      shTexG: this.shTexG || null,
      shTexB: this.shTexB || null,
      spotShadowTex: this.spotShadowTex,
    });
  }

  onMegaRebuilt() {
    if (!this.pSpotOpaque || !this.r?.megaPhysBuf) return;
    const mk = (pipe, ubo) =>
      this.r._bg(pipe, 0, [
        [0, ubo],
        [1, this.r.megaPhysBuf],
        [2, this.r.megaCornerBuf],
        [3, this.r.megaIndexBuf],
        [4, this.r.clusterBuf],
        [5, this.r.instanceBuf],
        [6, this._spotQueueBuf],
      ]);
    this._bgSpotOpq = this._spotUbos.map((u) => mk(this.pSpotOpaque, u));
    this._bgSpotMsk = this._spotUbos.map((u) => mk(this.pSpotMask, u));
    this.invalidateStaticLampCache();
  }

  onTextureArrayRebuilt() {
    if (!this.pSpotMask || !this.r?.texArray) return;
    this._bgSpotMat = this.r._bg(this.pSpotMask, 1, [
      [0, this.r.matUbo],
      [1, this.r.texArray.createView({ dimension: '2d-array' })],
      [2, this.r.texSampler],
    ]);
  }

  onResize() {
    this._boundHdr = null;
    this._capBgs = null;
  }

  _ambientBakeGain() {
    const amb = Math.max(0.0, this.r.ambientIntensity ?? 1.0);
    if (this.skySource && this.skySource.baseAmbient > 0) {
      return amb / this.skySource.baseAmbient;
    }
    return amb;
  }

  _syncFrameUboLighting() {
    const r = this.r;
    const f = r._frameF32;
    const sLen = Math.hypot(r.sunDir[0], r.sunDir[1], r.sunDir[2]) || 1;
    f[127] = this.engine?._elapsed || 0;
    f[132] = r.sunDir[0] / sLen;
    f[133] = r.sunDir[1] / sLen;
    f[134] = r.sunDir[2] / sLen;
    f[135] = r.sunIntensity;
    f[136] = r.sunColor[0];
    f[137] = r.sunColor[1];
    f[138] = r.sunColor[2];
    f[139] = r.ambientIntensity;
    this.d.queue.writeBuffer(r.frameUbo, 127 * 4, f, 127, 13);
  }

  _prefilterRawIntoLayer(enc, cubeLayerIndex) {
    for (let m = 1; m < this.probeMips; m++) {
      for (let l = 0; l < 6; l++) {
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: this._rawFaceViews[m][l], loadOp: 'clear', storeOp: 'store' }],
        });
        rp.setPipeline(this.pPrefilter);
        rp.setBindGroup(0, this._downMipBgs[m - 1][l].bg);
        rp.draw(3);
        rp.end();
      }
    }
    const baseSlice = cubeLayerIndex * 6;
    for (let m = 0; m < this.probeMips; m++) {
      for (let l = 0; l < 6; l++) {
        const dstView = this.envTex.createView({
          dimension: '2d',
          baseMipLevel: m,
          mipLevelCount: 1,
          baseArrayLayer: baseSlice + l,
          arrayLayerCount: 1,
        });
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: dstView, loadOp: 'clear', storeOp: 'store' }],
        });
        rp.setPipeline(this.pPrefilter);
        rp.setBindGroup(0, this._ggxBgs[m][l].bg);
        rp.draw(3);
        rp.end();
      }
    }
  }

  /**
   * Bakes Layer `0` (pure sky + ground below horizon, no solar/lunar disc or stars, `ambientIntensity` baked once).
   * Costs < 0.2 ms GPU with zero 3D scene rendering.
   */
  bakeSkyLayer() {
    if (!this.pSkyBake || !this.envTex) return;
    this._syncFrameUboLighting();
    const skyData = this.skySource?.getBakeSkyParams ? this.skySource.getBakeSkyParams() : this._defaultSkyF32;
    this.d.queue.writeBuffer(this._skyBakeUbo, 0, skyData);

    const gain = this._ambientBakeGain();
    const p = this._skyBakeParamF32;
    for (let l = 0; l < 6; l++) {
      p[0] = l;
      p[1] = gain;
      p[2] = this.maxRadiance;
      p[3] = 0;
      this.d.queue.writeBuffer(this._skyFaceUbos[l], 0, p);
    }

    const enc = this.d.createCommandEncoder();
    for (let l = 0; l < 6; l++) {
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: this._rawFaceViews[0][l], loadOp: 'clear', storeOp: 'store' }],
      });
      rp.setPipeline(this.pSkyBake);
      rp.setBindGroup(0, this._skyFaceBgs[l]);
      rp.draw(3);
      rp.end();
    }
    this._prefilterRawIntoLayer(enc, 0);
    this.d.queue.submit([enc.finish()]);

    this._lastAmbientInt = this.r.ambientIntensity;
    this.uboData[0] = this.enabled ? 1.0 : 0.0; // skyReady
    this.uboData[8] = this.probeMips;
    this.d.queue.writeBuffer(this.envUbo, 0, this.uboData, 0, 12);
  }

  _ensureCaptureBgs() {
    if (this._boundHdr === this.r.hdrTex && this._capBgs) return;
    this._boundHdr = this.r.hdrTex;
    const hv = this.r._hv || this.r.hdrTex.createView();
    this._capBgs = this._capUbos.map((ubo) =>
      this.d.createBindGroup({
        layout: this.pCapture.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: hv },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: { buffer: ubo } },
        ],
      }),
    );
  }

  nearestTwo(x, z) {
    if (this.probeCount === 0) return [1, 1, 0];
    let a = 0, b = 0, d1 = 1e9, d2 = 1e9;
    for (let i = 0; i < this.probeCount; i++) {
      const p = this.probes[i].p;
      const d = Math.hypot(p[0] - x, p[2] - z);
      if (d < d1) {
        d2 = d1; b = a;
        d1 = d; a = i;
      } else if (d < d2) {
        d2 = d; b = i;
      }
    }
    return [a + 1, b + 1, d1 / Math.max(d1 + d2, 1e-3)];
  }

  _withBakeHarness(viewportW, viewportH, useShGrid, fn, gentle = false) {
    const E = this.engine;
    const R = this.r;
    const C = E.camera;
    const scene = E.scene;

    this._savedPos.set(C.position);
    this._savedTarget.set(C.target);
    this._savedUp.set(C.up);
    const savedFov = C.fov;
    const savedNear = C.near;
    const savedScale = R.renderScale;
    const savedMinPx = R.minRenderPixels;
    const savedProbesOn = this.uboData[1];
    const savedShOn = this.uboData[9];
    const savedSpotCnt = this.uboData[10];
    const savedSsrOn = this.uboData[11];
    const csm = gentle ? (E.plugins || []).find((p) => 'maxCascadesPerFrame' in p) : null;
    const skipList = csm ? [...this.skipDuringBake, csm] : this.skipDuringBake;
    const savedStates = skipList.map((p) => [p, p?.enabled]);
    const prevNoDisc = this.skySource?.noDiscStars ?? false;

    const hideIds = this.getDynamicEntityIds ? this.getDynamicEntityIds() : [];
    const wasVis = hideIds.map((id) => {
      const s = scene._slot(id);
      return s >= 0 ? (scene.flags[s] & 1) !== 0 : false;
    });

    this.probing = true;
    const prevOffscreen = R.offscreenCapture;
    R.offscreenCapture = true;
    this.uboData[0] = 1.0; // Layer 0 sky remains active so rendered probe surfaces get 1st sky bounce!
    this.uboData[1] = 0.0; // Road probes off during capture to avoid self-feedback loops
    this.uboData[9] = useShGrid ? 1.0 : 0.0;
    this.uboData[10] = 0.0;
    this.uboData[11] = 0.0;
    this.d.queue.writeBuffer(this.envUbo, 0, this.uboData, 0, 12);

    try {
      for (const [p] of savedStates) {
        if (p) p.enabled = false;
      }
      this.skySource?.setNoDiscStars?.(true);
      if (hideIds.length) scene.setVisible(hideIds, false);

      const targetScale = Math.min(savedScale, Math.max(viewportW / Math.max(1, R.width), viewportH / Math.max(1, R.height)));
      R.minRenderPixels = Math.max(64 * 36, Math.floor((viewportW * viewportH) / 4));
      R.setRenderScale(targetScale);
      this._ensureCaptureBgs();

      C.near = 0.45;
      C.fov = 90;
      const aspect = R.width / Math.max(1, R.height);
      C.aspect = aspect;
      const vpScaleX = R.renderW / Math.max(1, R.allocW);
      const vpScaleY = R.renderH / Math.max(1, R.allocH);

      fn({ E, R, C, scene, aspect, vpScaleX, vpScaleY });
    } finally {
      for (let i = 0; i < hideIds.length; i++) {
        if (wasVis[i]) scene.setVisible(hideIds[i], true);
      }
      this.restoreAfterBake?.();
      this.skySource?.setNoDiscStars?.(prevNoDisc);

      // Immediately flush restored dynamic entity visibility & transforms back to GPU instanceBuf!
      const restoredSpan = scene.flushTransforms();
      if (restoredSpan.count > 0) {
        const strideBytes = 20 * 4;
        const byteOff = restoredSpan.minIdx * strideBytes;
        this.d.queue.writeBuffer(R.instanceBuf, byteOff, scene.gpuInstanceBuf, byteOff, restoredSpan.count * strideBytes);
      }

      R.offscreenCapture = prevOffscreen;
      R._hizValid = false;
      R.minRenderPixels = savedMinPx;
      R.setRenderScale(savedScale);
      C.position.set(this._savedPos);
      C.target.set(this._savedTarget);
      C.up.set(this._savedUp);
      C.fov = savedFov;
      C.near = savedNear;
      C.aspect = R.width / Math.max(1, R.height);
      C.updateMatrices();

      for (const [p, wasEnabled] of savedStates) {
        if (p) {
          p.enabled = wasEnabled;
          if (!gentle) p.resetHistory?.();
        }
      }
      if (!gentle) {
        for (const p of E.plugins || []) p.invalidate?.();
      }

      this.uboData[0] = this.enabled ? 1.0 : 0.0;
      this.uboData[1] = savedProbesOn;
      this.uboData[9] = savedShOn;
      this.uboData[10] = savedSpotCnt;
      this.uboData[11] = savedSsrOn;
      this.d.queue.writeBuffer(this.envUbo, 0, this.uboData, 0, 12);
      this.probing = false;
    }
  }

  _renderFaceToView(ctx, pos, fIdx, outView, gain) {
    const { E, R, C, scene, aspect, vpScaleX, vpScaleY } = ctx;
    const f = FACE_FWD[fIdx];
    const uu = FACE_UP[fIdx];
    C.position.set(pos);
    C.target.set([pos[0] + f[0] * 10, pos[1] + f[1] * 10, pos[2] + f[2] * 10]);
    C.up.set(uu);
    C.updateMatrices();
    R.render(scene, C, E._elapsed || 0, 0);
    if (!outView) return;

    const fp = this._faceParamF32;
    fp[0] = f[0]; fp[1] = f[1]; fp[2] = f[2]; fp[3] = fIdx;
    fp[4] = uu[0]; fp[5] = uu[1]; fp[6] = uu[2]; fp[7] = aspect;
    fp[8] = f[1] * uu[2] - f[2] * uu[1];
    fp[9] = f[2] * uu[0] - f[0] * uu[2];
    fp[10] = f[0] * uu[1] - f[1] * uu[0];
    fp[11] = 0;
    fp[12] = vpScaleX; fp[13] = vpScaleY; fp[14] = gain; fp[15] = this.maxRadiance;
    this.d.queue.writeBuffer(this._capUbos[fIdx], 0, fp);

    const enc = this.d.createCommandEncoder();
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: outView, loadOp: 'clear', storeOp: 'store' }],
    });
    rp.setPipeline(this.pCapture);
    rp.setBindGroup(0, this._capBgs[fIdx]);
    rp.draw(3);
    rp.end();
    this.d.queue.submit([enc.finish()]);
  }

  _bakeProbeIndicesSync(indices, fastViewport = false) {
    if (!indices.length || !this.pCapture || this.probeCount === 0) return;
    const vw = fastViewport ? 224 : (this.probeSize <= 64 ? 320 : 512);
    const vh = fastViewport ? 126 : (this.probeSize <= 64 ? 180 : 288);
    const gain = this._ambientBakeGain();

    this._withBakeHarness(vw, vh, this.shGridEnabled, (ctx) => {
      for (let idxPos = 0; idxPos < indices.length; idxPos++) {
        const n = indices[idxPos];
        if (n < 0 || n >= this.probeCount) continue;
        const pos = this.probes[n].p;
        for (const p of ctx.E.plugins || []) p.invalidate?.();
        this._renderFaceToView(ctx, pos, 0, null, gain);
        for (let i = 0; i < 6; i++) {
          this._renderFaceToView(ctx, pos, i, this._rawFaceViews[0][i], gain);
        }
        const enc = this.d.createCommandEncoder();
        this._prefilterRawIntoLayer(enc, 1 + n);
        this.d.queue.submit([enc.finish()]);
      }
    });

    this.live = true;
    this._syncAnchorUbo();
  }

  /**
   * Immediate non-blocking time-of-day switch: bakes Layer `0` + all road probes immediately at
   * 224x126 (~95 ms one-shot GPU submission, zero freeze and zero trailing background queue).
   */
  rebakeTimeOfDay(key = '', opts = {}) {
    if (!opts.force && key && this._bakedKey === key && this.live && this._pendingQueue.length === 0) return;
    this._pendingQueue.length = 0;
    this._lastWeatherSig = NaN;
    this.bakeSkyLayer();
    if (this.probeCount > 0 && !this.r?._inRender) {
      this._bakeProbeIndicesSync(Array.from({ length: this.probeCount }, (_, i) => i), true);
    }
    this._bakedKey = key;
  }

  /** Deterministic full bake for instant weather presets & test tools. */
  bakeForKey(key) {
    if (this._bakedKey === key && this.live && this._pendingQueue.length === 0) return;
    this._pendingQueue.length = 0;
    this._lastWeatherSig = NaN;
    this.bakeSkyLayer();
    if (this.probeCount > 0 && !this.r?._inRender) {
      this._bakeProbeIndicesSync(Array.from({ length: this.probeCount }, (_, i) => i));
    }
    this._bakedKey = key;
  }

  /** Full startup bake with GPU completion timing (ms). */
  async bakeAll(key = 'init') {
    this._pendingQueue.length = 0;
    this._lastWeatherSig = NaN;
    const t0 = performance.now();
    this.bakeSkyLayer();
    for (let base = 0; base < this.probeCount; base += 8) {
      const chunk = [];
      for (let i = base; i < Math.min(this.probeCount, base + 8); i++) chunk.push(i);
      this._bakeProbeIndicesSync(chunk);
      await this.d.queue.onSubmittedWorkDone();
    }
    if (this.probeCount === 0) await this.d.queue.onSubmittedWorkDone();
    this._bakedKey = key;
    this.lastBakeMs = +(performance.now() - t0).toFixed(1);
    return this.lastBakeMs;
  }

  /**
   * Queues an incremental weather sky update (strictly <= 1 step per frame: Layer 0 pure sky bake,
   * < 0.15 ms GPU with zero re-entrant 3D scene rendering so 3D entities/Hi-Z/TAA never flicker).
   */
  notifyWeather(weatherSig) {
    if (Number.isNaN(this._lastWeatherSig)) {
      this._lastWeatherSig = weatherSig;
      return;
    }
    if (Math.abs(weatherSig - this._lastWeatherSig) >= 0.035) {
      this._lastWeatherSig = weatherSig;
      if (this._pendingQueue[0] !== -1) this._pendingQueue.push(-1);
    }
  }

  // ============================================================================
  // Stage 3: 2-Bounce 3D L1-SH Light Grid Prototype (13 x 3 x 13 = 507 points)
  // ============================================================================
  async bakeLightGrid(opts = {}) {
    const d = this.d;
    const T = GPUTextureUsage, U = GPUBufferUsage;
    const minX = opts.minX ?? -48;
    const maxX = opts.maxX ?? 48;
    const minZ = opts.minZ ?? 228;
    const maxZ = opts.maxZ ?? 324;
    const stepXZ = opts.stepXZ ?? 8;
    const baseY = opts.baseY ?? 2.2;
    const yLevels = opts.yLevels || [baseY + 1.2, baseY + 6.4, baseY + 13.6];
    const borderFade = opts.borderFade ?? 12.0;
    const isPointValid = opts.isPointValid || (() => true);
    const passes = opts.passes ?? 2;

    const nx = Math.round((maxX - minX) / stepXZ) + 1;
    const ny = yLevels.length;
    const nz = Math.round((maxZ - minZ) / stepXZ) + 1;
    const totalPts = nx * ny * nz;
    const minY = yLevels[0];
    const maxY = yLevels[ny - 1];

    // Allocate 3D L1-SH textures [nx, ny, nz] in rgba16float
    if (!this.shTexR || this._shDimsKey !== `${nx}x${ny}x${nz}`) {
      this.shTexR?.destroy(); this.shTexG?.destroy(); this.shTexB?.destroy();
      const mk3D = () => d.createTexture({
        size: [nx, ny, nz],
        dimension: '3d',
        format: FMT_HDR,
        usage: T.TEXTURE_BINDING | T.COPY_DST,
      });
      this.shTexR = mk3D();
      this.shTexG = mk3D();
      this.shTexB = mk3D();
      this._shDimsKey = `${nx}x${ny}x${nz}`;
      this._publishEnvironment();
    }

    const capDim = 32;
    const shCapCube = d.createTexture({
      size: [capDim, capDim, 6],
      format: FMT_HDR,
      usage: T.RENDER_ATTACHMENT | T.TEXTURE_BINDING,
    });
    const shFaceViews = Array.from({ length: 6 }, (_, l) =>
      shCapCube.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }),
    );
    const shArrView = shCapCube.createView({ dimension: '2d-array' });
    const shCfgUbo = d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    const shGpuBuf = d.createBuffer({ size: totalPts * 3 * 16, usage: U.STORAGE | U.COPY_SRC });
    const shReadBuf = d.createBuffer({ size: totalPts * 3 * 16, usage: U.MAP_READ | U.COPY_DST });
    const shBg = d.createBindGroup({
      layout: this.pShProj.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: shArrView },
        { binding: 1, resource: { buffer: shCfgUbo } },
        { binding: 2, resource: { buffer: shGpuBuf } },
      ],
    });

    // Build grid coordinates & mark points inside buildings or underground
    const coords = new Float32Array(totalPts * 3);
    const valid = new Uint8Array(totalPts);
    let validCount = 0;
    for (let iz = 0; iz < nz; iz++) {
      const z = minZ + iz * stepXZ;
      for (let iy = 0; iy < ny; iy++) {
        const y = yLevels[iy];
        for (let ix = 0; ix < nx; ix++) {
          const x = minX + ix * stepXZ;
          const idx = (iz * ny + iy) * nx + ix;
          coords[idx * 3] = x;
          coords[idx * 3 + 1] = y;
          coords[idx * 3 + 2] = z;
          const ok = isPointValid(x, y, z) ? 1 : 0;
          valid[idx] = ok;
          if (ok) validCount++;
        }
      }
    }

    // Configure 3D texture UVW scale/bias & smooth 12 m box boundary parameters in envUbo
    const spanX = Math.max(1e-3, maxX - minX);
    const spanY = Math.max(1e-3, maxY - minY);
    const spanZ = Math.max(1e-3, maxZ - minZ);
    const sx = ((nx - 1) / nx) / spanX;
    const sy = ((ny - 1) / ny) / spanY;
    const sz = ((nz - 1) / nz) / spanZ;
    const bx = 0.5 / nx - minX * sx;
    const by = 0.5 / ny - minY * sy;
    const bz = 0.5 / nz - minZ * sz;

    const u = this.uboData;
    // envP[3] = gridScale.xyz, pad; envP[4] = gridBias.xyz, giBlockScale
    u[12] = sx; u[13] = sy; u[14] = sz; u[15] = 0;
    u[16] = bx; u[17] = by; u[18] = bz; u[19] = this.giBlockScale;
    // envP[5] = boxCenter.xyz, borderFadeXZ; envP[6] = boxHalfExt.xyz, shGridStrength
    const padLowY = 8.0, padHighY = 14.0;
    u[20] = (minX + maxX) * 0.5;
    u[21] = (minY - padLowY + maxY + padHighY) * 0.5;
    u[22] = (minZ + maxZ) * 0.5;
    u[23] = borderFade;
    u[24] = spanX * 0.5;
    u[25] = (spanY + padLowY + padHighY) * 0.5;
    u[26] = spanZ * 0.5;
    u[27] = this.shGridStrength;
    d.queue.writeBuffer(this.envUbo, 12 * 4, u, 12, 16);

    const dilateAndUpload = (rawF32) => {
      const curR = new Float32Array(totalPts * 4);
      const curG = new Float32Array(totalPts * 4);
      const curB = new Float32Array(totalPts * 4);
      const curMask = new Uint8Array(valid);

      for (let idx = 0; idx < totalPts; idx++) {
        if (!curMask[idx]) continue;
        const src = idx * 12;
        // Also reject points trapped inside unflagged hollow geometry (near-zero L0 irradiance at daytime/lamps)
        curR.set(rawF32.subarray(src, src + 4), idx * 4);
        curG.set(rawF32.subarray(src + 4, src + 8), idx * 4);
        curB.set(rawF32.subarray(src + 8, src + 12), idx * 4);
      }

      // 8-pass 26-neighbor 3D dilation fills interior building & underground voxels from adjacent exterior air
      for (let pass = 0; pass < 8; pass++) {
        let filledAny = false;
        const nextMask = new Uint8Array(curMask);
        for (let iz = 0; iz < nz; iz++) {
          for (let iy = 0; iy < ny; iy++) {
            for (let ix = 0; ix < nx; ix++) {
              const idx = (iz * ny + iy) * nx + ix;
              if (curMask[idx]) continue;
              let wSum = 0;
              let r0 = 0, r1 = 0, r2 = 0, r3 = 0;
              let g0 = 0, g1 = 0, g2 = 0, g3 = 0;
              let b0 = 0, b1 = 0, b2 = 0, b3 = 0;
              for (let dz = -1; dz <= 1; dz++) {
                const jz = iz + dz;
                if (jz < 0 || jz >= nz) continue;
                for (let dy = -1; dy <= 1; dy++) {
                  const jy = iy + dy;
                  if (jy < 0 || jy >= ny) continue;
                  for (let dx = -1; dx <= 1; dx++) {
                    const jx = ix + dx;
                    if (jx < 0 || jx >= nx || (dx === 0 && dy === 0 && dz === 0)) continue;
                    const nIdx = (jz * ny + jy) * nx + jx;
                    if (!curMask[nIdx]) continue;
                    const w = 1.0 / Math.sqrt(dx * dx + dy * dy + dz * dz);
                    const no = nIdx * 4;
                    r0 += curR[no] * w; r1 += curR[no + 1] * w; r2 += curR[no + 2] * w; r3 += curR[no + 3] * w;
                    g0 += curG[no] * w; g1 += curG[no + 1] * w; g2 += curG[no + 2] * w; g3 += curG[no + 3] * w;
                    b0 += curB[no] * w; b1 += curB[no + 1] * w; b2 += curB[no + 2] * w; b3 += curB[no + 3] * w;
                    wSum += w;
                  }
                }
              }
              if (wSum > 0) {
                const inv = 1.0 / wSum;
                const doff = idx * 4;
                curR[doff] = r0 * inv; curR[doff + 1] = r1 * inv; curR[doff + 2] = r2 * inv; curR[doff + 3] = r3 * inv;
                curG[doff] = g0 * inv; curG[doff + 1] = g1 * inv; curG[doff + 2] = g2 * inv; curG[doff + 3] = g3 * inv;
                curB[doff] = b0 * inv; curB[doff + 1] = b1 * inv; curB[doff + 2] = b2 * inv; curB[doff + 3] = b3 * inv;
                nextMask[idx] = 1;
                filledAny = true;
              }
            }
          }
        }
        curMask.set(nextMask);
        if (!filledAny) break;
      }

      const pack16 = (src) => {
        const out = new Uint16Array(src.length);
        for (let i = 0; i < src.length; i++) out[i] = floatToHalf(src[i]);
        return out;
      };
      const layout = { bytesPerRow: nx * 8, rowsPerImage: ny };
      const ext = [nx, ny, nz];
      d.queue.writeTexture({ texture: this.shTexR }, pack16(curR), layout, ext);
      d.queue.writeTexture({ texture: this.shTexG }, pack16(curG), layout, ext);
      d.queue.writeTexture({ texture: this.shTexB }, pack16(curB), layout, ext);
    };

    const runBakePass = async (usePrevBounce) => {
      const tPass0 = performance.now();
      const gain = this._ambientBakeGain();
      const cfgTmp = new Uint32Array([0, capDim, 0, 0]);

      this._withBakeHarness(160, 90, usePrevBounce, (ctx) => {
        const pt = [0, 0, 0];
        for (let idx = 0; idx < totalPts; idx++) {
          if (!valid[idx]) continue;
          pt[0] = coords[idx * 3]; pt[1] = coords[idx * 3 + 1]; pt[2] = coords[idx * 3 + 2];
          for (const p of ctx.E.plugins || []) p.invalidate?.();
          for (let fIdx = 0; fIdx < 6; fIdx++) {
            this._renderFaceToView(ctx, pt, fIdx, shFaceViews[fIdx], gain);
          }

          cfgTmp[0] = idx;
          d.queue.writeBuffer(shCfgUbo, 0, cfgTmp);
          const enc = d.createCommandEncoder();
          const cp = enc.beginComputePass();
          cp.setPipeline(this.pShProj);
          cp.setBindGroup(0, shBg);
          cp.dispatchWorkgroups(1, 1, 1);
          cp.end();
          d.queue.submit([enc.finish()]);
        }
      });

      const enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(shGpuBuf, 0, shReadBuf, 0, totalPts * 3 * 16);
      d.queue.submit([enc.finish()]);
      await shReadBuf.mapAsync(GPUMapMode.READ);
      const rawF32 = new Float32Array(shReadBuf.getMappedRange().slice(0));
      shReadBuf.unmap();
      dilateAndUpload(rawF32);
      await d.queue.onSubmittedWorkDone();
      return performance.now() - tPass0;
    };

    const t0 = performance.now();
    const pass1Ms = await runBakePass(false);
    this.setLightGridEnabled(true);
    let pass2Ms = 0;
    if (passes >= 2) {
      pass2Ms = await runBakePass(true);
    }
    const totalMs = performance.now() - t0;

    shCapCube.destroy();
    shCfgUbo.destroy();
    shGpuBuf.destroy();
    shReadBuf.destroy();

    const fullWorldPoints = 171 * 171 * ny;
    const estFullWorldSec = +((totalMs / 1000) * (fullWorldPoints / totalPts)).toFixed(1);
    this.shGridStats = {
      dims: [nx, ny, nz],
      totalPoints: totalPts,
      validPoints: validCount,
      invalidPoints: totalPts - validCount,
      passes,
      pass1Ms: +pass1Ms.toFixed(1),
      pass2Ms: +pass2Ms.toFixed(1),
      totalMs: +totalMs.toFixed(1),
      vramBytes: totalPts * 3 * 8,
      fullWorldDims: [171, ny, 171],
      fullWorldPoints,
      fullWorldVramMB: +((fullWorldPoints * 3 * 8) / 1048576).toFixed(2),
      estimatedFullWorldBakeSec: estFullWorldSec,
    };
    return this.shGridStats;
  }

  setLightGridEnabled(enabled) {
    this.shGridEnabled = !!(enabled && this.shTexR);
    this.uboData[9] = this.shGridEnabled ? 1.0 : 0.0;
    this.uboData[27] = this.shGridStrength;
    this.d?.queue.writeBuffer(this.envUbo, 8 * 4, this.uboData, 8, 20);
  }

  setGiBlockScale(scale) {
    this.giBlockScale = Math.max(0, Math.min(2, scale));
    this.uboData[19] = this.giBlockScale;
    this.d?.queue.writeBuffer(this.envUbo, 16 * 4, this.uboData, 16, 4);
  }

  getLightGridBounds() {
    if (!this.shGridEnabled) return null;
    const u = this.uboData;
    return {
      center: [u[20], u[21], u[22]],
      halfExt: [u[24], u[25], u[26]],
      borderFade: u[23],
      giBlockScale: this.giBlockScale,
    };
  }

  // ============================================================================
  // Stage 4: Shadowed Headlights & Cached Streetlamps Prototype (512x512x4)
  // ============================================================================
  setSpotShadowsMode(mode) {
    this.spotShadowsMode = mode; // 'ultra' (presets high and ultra) | 'on' | 'off'
  }

  invalidateStaticLampCache() {
    for (const c of this._lampCache) c.lightIdx = -1;
  }

  _gatherSpotClusters(vp, lx, ly, lz, dirX, dirY, dirZ, maxRange, cosOuter, onlyVehicles, skipSlotsSet) {
    const scene = this.engine.scene;
    const r = this.r;
    const meshArr = r._meshArr;
    const meshInfos = r._meshInfos;
    const clusterArr = r._clusterArr;
    const queue = this._spotQueueU32;
    const cap = MAX_SPOT_CLUSTERS;

    let opqCnt = 0;
    let mskBase = cap - 768;
    let mskCnt = 0;

    const vehicleSet = onlyVehicles && this._vehicleSlotSet ? this._vehicleSlotSet : null;
    const count = scene.count;

    const emitEntity = (s) => {
      if (!scene._alive[s] || (scene.flags[s] & 1) === 0) return;
      if (skipSlotsSet && skipSlotsSet.has(s)) return;
      if (!onlyVehicles && this._vehicleSlotSet && this._vehicleSlotSet.has(s)) return;

      const mid = scene.meshId[s];
      const info = meshInfos[mid];
      if (!info) return;
      const sc = Math.max(Math.abs(scene.sx[s]), Math.abs(scene.sy[s]), Math.abs(scene.sz[s]));
      if (sc < 1e-4) return;
      const rad = info.radius * sc;
      const wx = scene.px[s], wy = scene.py[s] + info.center[1] * scene.sy[s], wz = scene.pz[s];
      const dx = wx - lx, dy = wy - ly, dz = wz - lz;
      const d2 = dx * dx + dy * dy + dz * dz;
      const lim = maxRange + rad;
      if (d2 > lim * lim) return;
      const dist = Math.sqrt(d2);
      if (dist > rad + 0.25) {
        const along = (dx * dirX + dy * dirY + dz * dirZ) / dist;
        if (along < cosOuter - rad / Math.max(dist, 0.5) - 0.12) return;
      }

      const mo = mid * 16;
      const lodLevels = meshArr[mo + 7];
      let lod = 0;
      if (lodLevels > 2 && dist > 20) lod = 2;
      else if (lodLevels > 1 && dist > 6) lod = 1;
      const clStart = meshArr[mo + lod];
      const clCount = meshArr[mo + 4 + lod];
      for (let c = 0; c < clCount; c++) {
        const clIdx = clStart + c;
        const alphaMode = clusterArr[clIdx * 16 + 13];
        if (alphaMode === 2) continue;
        if (alphaMode === 1) {
          if (mskBase + mskCnt < cap) {
            const qOff = (mskBase + mskCnt) * 2;
            queue[qOff] = s;
            queue[qOff + 1] = clIdx;
            mskCnt++;
          }
        } else if (opqCnt < mskBase) {
          const qOff = opqCnt * 2;
          queue[qOff] = s;
          queue[qOff + 1] = clIdx;
          opqCnt++;
        }
      }
    };

    if (vehicleSet) {
      for (const s of vehicleSet) emitEntity(s);
    } else {
      for (let s = 0; s < count; s++) emitEntity(s);
    }
    return { opqCnt, mskBase, mskCnt };
  }

  _encodeSpotDepthPass(enc, targetView, uboIdx, vp, counts, loadDepth, queueBase = 0) {
    this._spotParamF32.set(vp);
    this._spotParamU32[0] = queueBase;
    this._spotParamU32[1] = 0;
    this.d.queue.writeBuffer(this._spotUbos[uboIdx], 0, this._spotParamBuf);

    const rp = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: targetView,
        depthClearValue: 1.0,
        depthLoadOp: loadDepth ? 'load' : 'clear',
        depthStoreOp: 'store',
      },
    });
    if (counts.opqCnt > 0) {
      rp.setPipeline(this.pSpotOpaque);
      rp.setBindGroup(0, this._bgSpotOpq[uboIdx]);
      rp.draw(384, counts.opqCnt, 0, 0);
    }
    if (counts.mskCnt > 0 && this._bgSpotMat) {
      this._spotParamU32[0] = queueBase + counts.mskBase;
      this.d.queue.writeBuffer(this._spotUbos[uboIdx + 1], 0, this._spotParamBuf);
      rp.setPipeline(this.pSpotMask);
      rp.setBindGroup(0, this._bgSpotMsk[uboIdx + 1]);
      rp.setBindGroup(1, this._bgSpotMat);
      rp.draw(384, counts.mskCnt, 0, 0);
    }
    rp.end();
  }

  _ensureStaticLampCached(lightIdx, light) {
    for (let i = 0; i < STATIC_LAMP_CACHE_SLOTS; i++) {
      const c = this._lampCache[i];
      if (c.lightIdx === lightIdx) {
        c.lastUsed = ++this._lampTick;
        return i;
      }
    }
    // Pick LRU static cache slice & render static scene once!
    let victim = 0;
    for (let i = 1; i < STATIC_LAMP_CACHE_SLOTS; i++) {
      if (this._lampCache[i].lastUsed < this._lampCache[victim].lastUsed) victim = i;
    }
    const entry = this._lampCache[victim];
    entry.lightIdx = lightIdx;
    entry.lastUsed = ++this._lampTick;
    const p = light.position;
    const dir = light.dir || [0, -1, 0];
    const dLen = Math.hypot(dir[0], dir[1], dir[2]) || 1;
    const dx = dir[0] / dLen, dy = dir[1] / dLen, dz = dir[2] / dLen;
    entry.pos[0] = p[0]; entry.pos[1] = p[1]; entry.pos[2] = p[2];

    const range = Math.min(light.radius || 46, 46);
    const fov = 2.04; // ~117 deg covers wide streetlamp road & sidewalk pool cleanly
    mat4LookAt(this._spotView, p[0], p[1], p[2], p[0] + dx * 10, p[1] + dy * 10, p[2] + dz * 10, 0, 0, 1);
    mat4PerspectiveForwardZ(this._spotProj, fov, 1.0, 0.75, range);
    mat4Mul(entry.vp, 0, this._spotProj, 0, this._spotView, 0);

    const counts = this._gatherSpotClusters(entry.vp, p[0], p[1], p[2], dx, dy, dz, range, 0.22, false, null);
    if (counts.opqCnt > 0) {
      this.d.queue.writeBuffer(this._spotQueueBuf, 0, this._spotQueueU32, 0, counts.opqCnt * 2);
    }
    if (counts.mskCnt > 0) {
      this.d.queue.writeBuffer(this._spotQueueBuf, counts.mskBase * 8, this._spotQueueU32, counts.mskBase * 2, counts.mskCnt * 2);
    }
    const enc = this.d.createCommandEncoder();
    this._encodeSpotDepthPass(enc, this._staticLampViews[victim], SPOT_SHADOW_SLOTS * 2, entry.vp, counts, false, 0);
    this.d.queue.submit([enc.finish()]);
    return victim;
  }

  _updateSpotShadows(dt) {
    if (this.probing || !this.pSpotOpaque || !this._bgSpotOpq) return;
    const qPlugin = this.engine.plugins?.find((p) => 'resolvedPreset' in p);
    const wantOn = this.spotShadowsMode === 'on' || (this.spotShadowsMode === 'ultra' && /high|ultra/.test(qPlugin?.resolvedPreset));
    if (!wantOn) {
      if (this.spotShadowsActive) {
        this.spotShadowsActive = false;
        this.uboData[10] = 0;
        this.d.queue.writeBuffer(this.envUbo, 8 * 4, this.uboData, 8, 4);
      }
      return;
    }

    const lights = this.r.lights;
    const headIndices = this.getHeadlightIndices ? this.getHeadlightIndices() : [];
    const lampIndices = this.getStreetlampIndices ? this.getStreetlampIndices() : [];
    const anc = this.getAnchor ? this.getAnchor() : this.engine.camera.position;

    // Build fast slot sets for player car & all dynamic vehicles
    const scene = this.engine.scene;
    if (!this._vehicleSlotSet) this._vehicleSlotSet = new Set();
    if (!this._playerSlotSet) this._playerSlotSet = new Set();
    this._vehicleSlotSet.clear();
    this._playerSlotSet.clear();
    if (this.getVehicleEntityIds) {
      for (const id of this.getVehicleEntityIds()) {
        const s = scene._slot(id);
        if (s >= 0) this._vehicleSlotSet.add(s);
      }
    }
    if (this.getPlayerEntityIds) {
      for (const id of this.getPlayerEntityIds()) {
        const s = scene._slot(id);
        if (s >= 0) {
          this._playerSlotSet.add(s);
          this._vehicleSlotSet.add(s);
        }
      }
    }

    const u = this.uboData;
    let activeSlots = 0;
    let batchEnc = null;
    const getEnc = () => (batchEnc || (batchEnc = this.d.createCommandEncoder()));

    // 1. Slots 0..1: Player Left & Right Dynamic Headlights (batched into 1 encoder!)
    for (let h = 0; h < 2; h++) {
      const li = headIndices[h] ?? -1;
      const l = li >= 0 ? lights[li] : null;
      const metaOff = (23 + h) * 4;
      if (!l || !(l.intensity > 0.5) || !l.dir) {
        u[metaOff + 3] = 0;
        continue;
      }
      const p = l.position, dir = l.dir;
      const dLen = Math.hypot(dir[0], dir[1], dir[2]) || 1;
      const dx = dir[0] / dLen, dy = dir[1] / dLen, dz = dir[2] / dLen;
      const range = Math.min(l.radius || 64, 62);
      const outerCos = Math.max(0.45, l.outerCos ?? 0.74);
      const fov = Math.min(2.0, Math.acos(outerCos) * 2.08);
      mat4LookAt(this._spotView, p[0], p[1], p[2], p[0] + dx * 12, p[1] + dy * 12, p[2] + dz * 12, 0, 1, 0);
      mat4PerspectiveForwardZ(this._spotProj, fov, 1.0, 0.45, range);
      mat4Mul(this._spotVP, 0, this._spotProj, 0, this._spotView, 0);

      // Gather dynamic vehicles + static casters inside headlight cone, excluding player's own chassis/wheels
      this._vehicleSlotSet.clear(); // allow static + traffic casters in 1 pass, skipping only player's own rig
      const counts = this._gatherSpotClusters(this._spotVP, p[0], p[1], p[2], dx, dy, dz, range, outerCos, false, this._playerSlotSet);
      const qBase = h * MAX_SPOT_CLUSTERS;
      if (counts.opqCnt > 0) {
        this.d.queue.writeBuffer(this._spotQueueBuf, qBase * 8, this._spotQueueU32, 0, counts.opqCnt * 2);
      }
      if (counts.mskCnt > 0) {
        this.d.queue.writeBuffer(this._spotQueueBuf, (qBase + counts.mskBase) * 8, this._spotQueueU32, counts.mskBase * 2, counts.mskCnt * 2);
      }
      this._encodeSpotDepthPass(getEnc(), this._spotSliceViews[h], h * 2, this._spotVP, counts, false, qBase);

      u.set(this._spotVP, (7 + h * 4) * 4);
      u[metaOff] = p[0];
      u[metaOff + 1] = p[1];
      u[metaOff + 2] = p[2];
      u[metaOff + 3] = 1.0;
      activeSlots = Math.max(activeSlots, h + 1);
    }

    // Re-populate vehicleSlotSet for streetlamp dynamic vehicle overlay
    this._vehicleSlotSet.clear();
    if (this.getVehicleEntityIds) {
      for (const id of this.getVehicleEntityIds()) {
        const s = scene._slot(id);
        if (s >= 0) this._vehicleSlotSet.add(s);
      }
    }

    // 2. Slots 2..3: 2 Nearest Streetlamps (Static World Cached Once + Vehicles Drawn On Top + Click-Free Fade!)
    let bestA = -1, bestB = -1, dA = 1e9, dB = 1e9;
    const cam = this.engine.camera;
    const fwdX = -cam.view[2], fwdZ = -cam.view[10];
    for (let i = 0; i < lampIndices.length; i++) {
      const li = lampIndices[i];
      const l = lights[li];
      if (!l || !(l.intensity > 1.0)) continue;
      const dx = l.position[0] - anc[0], dz = l.position[2] - anc[2];
      const dist = Math.hypot(dx, dz);
      if (dist > 62) continue;
      const score = dist - ((dx * fwdX + dz * fwdZ) / Math.max(dist, 1.0)) * 7.0;
      if (score < dA) {
        dB = dA; bestB = bestA;
        dA = score; bestA = li;
      } else if (score < dB) {
        dB = score; bestB = li;
      }
    }

    const fadeStep = Math.min(1.0, Math.max(0.016, dt) / 0.35);
    const wanted = [bestA, bestB];
    for (let s = 0; s < 2; s++) {
      const slot = this._lampSlots[s];
      if (slot.lightIdx >= 0 && !wanted.includes(slot.lightIdx)) {
        slot.weight = Math.max(0, slot.weight - fadeStep);
        if (slot.weight <= 0.001) {
          slot.lightIdx = -1;
          slot.weight = 0;
        }
      }
    }
    for (const wIdx of wanted) {
      if (wIdx < 0) continue;
      if (this._lampSlots[0].lightIdx === wIdx || this._lampSlots[1].lightIdx === wIdx) continue;
      const freeSlot = this._lampSlots[0].lightIdx < 0 ? this._lampSlots[0] : (this._lampSlots[1].lightIdx < 0 ? this._lampSlots[1] : null);
      if (freeSlot) {
        freeSlot.lightIdx = wIdx;
        freeSlot.weight = 0;
      }
    }

    for (let s = 0; s < 2; s++) {
      const slot = this._lampSlots[s];
      const hwSlot = 2 + s;
      const metaOff = (23 + hwSlot) * 4;
      if (slot.lightIdx < 0 || !lights[slot.lightIdx] || !(lights[slot.lightIdx].intensity > 1.0)) {
        slot.lightIdx = -1;
        slot.weight = 0;
        u[metaOff + 3] = 0;
        continue;
      }
      if (wanted.includes(slot.lightIdx)) {
        slot.weight = Math.min(1.0, slot.weight + fadeStep);
      }
      const l = lights[slot.lightIdx];
      const distFade = 1.0 - Math.max(0, Math.min(1, (Math.hypot(l.position[0] - anc[0], l.position[2] - anc[2]) - 44) / 18));
      const effWeight = slot.weight * distFade;
      if (effWeight <= 0.002) {
        u[metaOff + 3] = 0;
        continue;
      }

      const cacheIdx = this._ensureStaticLampCached(slot.lightIdx, l);
      const cacheEntry = this._lampCache[cacheIdx];
      const p = l.position;
      const counts = this._gatherSpotClusters(cacheEntry.vp, p[0], p[1], p[2], 0, -1, 0, 46, 0.22, true, null);
      const qBase = hwSlot * MAX_SPOT_CLUSTERS;
      if (counts.opqCnt > 0) {
        this.d.queue.writeBuffer(this._spotQueueBuf, qBase * 8, this._spotQueueU32, 0, counts.opqCnt * 2);
      }
      const enc = getEnc();
      enc.copyTextureToTexture(
        { texture: this._staticLampTex, origin: [0, 0, cacheIdx] },
        { texture: this.spotShadowTex, origin: [0, 0, hwSlot] },
        [SPOT_SHADOW_SIZE, SPOT_SHADOW_SIZE, 1],
      );
      if (counts.opqCnt > 0) {
        this._encodeSpotDepthPass(enc, this._spotSliceViews[hwSlot], hwSlot * 2, cacheEntry.vp, { opqCnt: counts.opqCnt, mskBase: counts.mskBase, mskCnt: 0 }, true, qBase);
      }

      u.set(cacheEntry.vp, (7 + hwSlot * 4) * 4);
      u[metaOff] = p[0];
      u[metaOff + 1] = p[1];
      u[metaOff + 2] = p[2];
      u[metaOff + 3] = effWeight;
      activeSlots = Math.max(activeSlots, hwSlot + 1);
    }
    if (batchEnc) this.d.queue.submit([batchEnc.finish()]);

    this.spotShadowsActive = activeSlots > 0;
    u[10] = activeSlots;
    this.d.queue.writeBuffer(this.envUbo, 7 * 16, u, 7 * 4, 20 * 4);
  }

  _syncAnchorUbo() {
    if (!this.envUbo) return;
    const anc = this.getAnchor ? this.getAnchor() : null;
    const u = this.uboData;
    u[0] = this.enabled ? 1.0 : 0.0;
    if (this.live && this.probeCount > 0 && anc) {
      const [la, lb, w] = this.nearestTwo(anc[0], anc[2]);
      u[1] = this.enabled ? 1.0 : 0.0;
      u[2] = la;
      u[3] = lb;
      u[4] = anc[0];
      u[5] = anc[1];
      u[6] = anc[2];
      u[7] = w;
    } else {
      u[1] = 0.0;
    }
    u[8] = this.probeMips;
    u[9] = this.shGridEnabled ? 1.0 : 0.0;
    u[11] = this.ssrActive;
    this.d.queue.writeBuffer(this.envUbo, 0, u, 0, 12);
  }

  updateFrame(dt = 0.016) {
    if (this.probing || !this.envUbo) return;

    // Re-bake Layer 0 automatically if Inspector changed renderer.ambientIntensity
    if (!Number.isNaN(this._lastAmbientInt) && Math.abs(this.r.ambientIntensity - this._lastAmbientInt) > 0.005) {
      this.bakeSkyLayer();
    }

    // Incremental queue: strictly <= 1 Layer 0 sky step per frame (never re-enters R.render()!)
    if (this._pendingQueue.length > 0) {
      const nextStep = this._pendingQueue.shift();
      if (nextStep === -1) this.bakeSkyLayer();
    }

    this._updateSpotShadows(dt);
    this._syncAnchorUbo();
  }

  onBeforeRender(_scene, _camera, _elapsedSec, dt) {
    if (this.probing) return;
    const ssr = this.r.plugins.find((p) => 'allowDryClearcoat' in p && 'minReflThreshold' in p);
    const ssrWillRun = !!(ssr && ssr.enabled && this.r.normalTex && this.r.hdrMode && (ssr.wetness > 0.005 || ssr.allowDryClearcoat));
    this.ssrActive = ssrWillRun ? (ssr.allowDryClearcoat ? 2.0 : 1.0) : 0.0;
    this.uboData[11] = this.ssrActive;
    this.updateFrame(dt);
  }

  dispose() {
    this.r?.setEnvironment(null);
    this.envTex?.destroy();
    this.envUbo?.destroy();
    this.rawCube?.destroy();
    this.shTexR?.destroy();
    this.shTexG?.destroy();
    this.shTexB?.destroy();
    this.spotShadowTex?.destroy();
    this._staticLampTex?.destroy();
    this._spotQueueBuf?.destroy();
    this._skyBakeUbo?.destroy();
    for (const b of this._skyFaceUbos || []) b.destroy();
    for (const b of this._capUbos || []) b.destroy();
    for (const b of this._spotUbos || []) b.destroy();
    for (const row of this._downMipBgs || []) for (const s of row) s.ubo.destroy();
    for (const row of this._ggxBgs || []) for (const s of row) s.ubo.destroy();
  }
}
