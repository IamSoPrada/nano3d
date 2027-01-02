/**
 * Nano3D Module: HDR Post-Processing Stack (GTAO + Screen-Space Contact Shadows + Dual-Kawase HDR Bloom + AgX/ACES + FXAA).
 *
 * - Runs half-res Horizon-Based GTAO + 5-step Screen-Space Contact Shadows directly from Reverse-Z depth32float
 *   with edge-preserving bilateral blur (zero extra G-Buffer bandwidth!).
 * - 4-level Dual-Kawase HDR Bloom extracts emissive & specular highlights (> threshold) with zero aliasing.
 * - Final Composite tonemaps HDR * GTAO * ContactShadow + Bloom -> AgX / ACES once at internal resolution,
 *   followed by Luma-Adaptive FXAA to the swapchain (or a single pass when FXAA is disabled).
 */

const SHADER_GTAO = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct PostParams {
  aoParams: vec4f,    // x=aoRadius, y=aoPower, z=contactStrength, w=enableAO
  bloomParams: vec4f, // x=threshold, y=knee, z=intensity, w=exposure
  misc: vec4f,        // x=tonemap(0=AgX,1=ACES), y=fxaa(0/1), z=bloomEnabled, w=fastMode
  dims: vec4f,        // x=renderW, y=renderH, z=aoW, w=aoH
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> post: PostParams;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var outAO: texture_storage_2d<rgba8unorm, write>;

fn worldFromDepth(uv: vec2f, z: f32) -> vec3f {
  let ndcX = uv.x * 2.0 - 1.0;
  let ndcY = 1.0 - uv.y * 2.0;
  let xyz = frame.invViewProj[0].xyz * ndcX + frame.invViewProj[1].xyz * ndcY + frame.invViewProj[2].xyz * z + frame.invViewProj[3].xyz;
  let w = frame.invViewProj[2].w * z + frame.invViewProj[3].w;
  return xyz / max(abs(w), 1e-6);
}

fn loadZ(p: vec2i, dim: vec2i) -> f32 {
  return textureLoad(depthTex, vec2u(clamp(p, vec2i(0), dim - vec2i(1))), 0);
}

@compute @workgroup_size(8, 8)
fn gtao_cs(@builtin(global_invocation_id) gid: vec3u) {
  let outDim = vec2u(post.dims.zw);
  if (gid.x >= outDim.x || gid.y >= outDim.y) { return; }
  let dDim = vec2i(frame.screenParams.xy);
  let fullP = vec2i(gid.xy) * 2 + vec2i(1);
  let zC = loadZ(fullP, dDim);
  if (zC <= 1e-5) {
    textureStore(outAO, vec2u(gid.xy), vec4f(1.0, 1.0, 0.0, 1.0));
    return;
  }

  let invFull = 1.0 / vec2f(dDim);
  let uvC = (vec2f(fullP) + 0.5) * invFull;
  let posC = worldFromDepth(uvC, zC);
  let camDist = length(frame.camPosTime.xyz - posC);

  // Edge-preserving world normal reconstruction (min-diff XeGTAO derivative — 2 unprojections instead of 4!)
  let zL = loadZ(fullP - vec2i(1, 0), dDim);
  let zR = loadZ(fullP + vec2i(1, 0), dDim);
  let zU = loadZ(fullP - vec2i(0, 1), dDim);
  let zD = loadZ(fullP + vec2i(0, 1), dDim);
  let useL = abs(zL - zC) < abs(zR - zC);
  let useU = abs(zU - zC) < abs(zD - zC);
  let pX0 = worldFromDepth(uvC + vec2f(select(invFull.x, -invFull.x, useL), 0.0), select(zR, zL, useL));
  let pY0 = worldFromDepth(uvC + vec2f(0.0, select(invFull.y, -invFull.y, useU)), select(zD, zU, useU));
  let pX = select(pX0 - posC, posC - pX0, useL);
  let pY = select(pY0 - posC, posC - pY0, useU);
  let dScale = f32(dDim.y);
  let cr = cross(pY * dScale, pX * dScale);
  let cLen = length(cr);
  let N = select(vec3f(0.0, 1.0, 0.0), cr / cLen, cLen > 1e-6);

  var ao = 1.0;
  let fastPost = post.misc.w > 0.5;
  if (post.aoParams.w > 0.5 && camDist < select(120.0, 82.0, fastPost)) {
    let radiusWorld = post.aoParams.x;
    let pxRad = clamp((radiusWorld / max(camDist, 0.8)) * f32(dDim.y) * 0.45, 3.0, select(28.0, 20.0, fastPost));
    let rot = fract(52.9829189 * fract(dot(vec2f(gid.xy), vec2f(0.06711056, 0.00583715)))) * 6.2831853;
    let aoSteps = select(3, 2, fastPost);
    let invSteps = 1.0 / f32(aoSteps);
    var occ = 0.0;
    for (var s = 0; s < 4; s++) {
      let ang = rot + f32(s) * 1.5707963;
      let dir = vec2f(cos(ang), sin(ang));
      for (var step = 1; step <= aoSteps; step++) {
        let offPx = dir * (pxRad * (f32(step) * invSteps));
        let sp = fullP + vec2i(round(offPx));
        let sz = loadZ(sp, dDim);
        if (sz <= 1e-5) { continue; }
        let spW = worldFromDepth((vec2f(sp) + 0.5) * invFull, sz);
        let v = spW - posC;
        let d2 = dot(v, v);
        let dist = sqrt(max(d2, 1e-6));
        let nd = dot(N, v / dist);
        let falloff = clamp(1.0 - dist / (radiusWorld * 1.35), 0.0, 1.0);
        occ += max(0.0, nd - 0.12) * falloff * falloff;
      }
    }
    ao = clamp(1.0 - (occ / (4.0 * f32(aoSteps))) * post.aoParams.y, 0.25, 1.0);
  }

  // Screen-Space Contact Shadow toward sun (5 steps Ultra / 3 steps High Optimization)
  var contact = 1.0;
  if (post.aoParams.z > 0.01 && camDist < select(50.0, 34.0, fastPost)) {
    let L = normalize(frame.sunDirInt.xyz);
    let cSteps = select(5, 3, fastPost);
    let stepLen = clamp(camDist * select(0.012, 0.018, fastPost), 0.05, 0.26);
    for (var i = 1; i <= cSteps; i++) {
      let sp = posC + L * (stepLen * f32(i));
      let cl = frame.viewProj * vec4f(sp, 1.0);
      if (cl.w <= 0.1) { break; }
      let ndc = cl.xyz / cl.w;
      let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
      if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { break; }
      let scZ = loadZ(vec2i(uv * vec2f(dDim)), dDim);
      let diff = scZ - ndc.z;
      if (diff > 0.00018 && diff < 0.0055) {
        contact = mix(1.0, 0.35, post.aoParams.z);
        break;
      }
    }
  }
  textureStore(outAO, vec2u(gid.xy), vec4f(ao, contact, zC, 1.0));
}
`;

const SHADER_AO_BLUR = /* wgsl */ `
struct PostParams { aoParams: vec4f, bloomParams: vec4f, misc: vec4f, dims: vec4f }
@group(0) @binding(0) var srcAO: texture_2d<f32>;
@group(0) @binding(1) var dstAO: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> post: PostParams;
@group(0) @binding(3) var hdrTex: texture_2d<f32>;
@group(0) @binding(4) var oitAccum: texture_2d<f32>;
@group(0) @binding(5) var oitReveal: texture_2d<f32>;

// AO belongs to the opaque surface. Light added by glass in front of it must not be darkened,
// so this returns the share of the pixel's light that comes from behind the glass.
fn behindGlass(p: vec2i) -> f32 {
  let rev = textureLoad(oitReveal, p, 0).r;
  if (rev > 0.999) { return 1.0; }
  let acc = textureLoad(oitAccum, p, 0);
  let glass = acc.rgb / max(acc.a, 1e-4) * (1.0 - rev);
  let all = textureLoad(hdrTex, p, 0).rgb;
  return clamp(1.0 - (glass.r + glass.g + glass.b) / max(all.r + all.g + all.b, 1e-4), 0.0, 1.0);
}

@compute @workgroup_size(8, 8)
fn ao_blur_cs(@builtin(global_invocation_id) gid: vec3u) {
  let dim = vec2i(post.dims.zw);
  if (i32(gid.x) >= dim.x || i32(gid.y) >= dim.y) { return; }
  let c = textureLoad(srcAO, vec2i(gid.xy), 0);
  var sum = c.rg * 2.0;
  var wSum = 2.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let s = textureLoad(srcAO, clamp(vec2i(gid.xy) + vec2i(dx, dy), vec2i(0), dim - vec2i(1)), 0);
      let w = exp(-abs(s.b - c.b) * 900.0);
      sum += s.rg * w;
      wSum += w;
    }
  }
  let full = min(vec2i(gid.xy) * 2, vec2i(post.dims.xy) - vec2i(1));
  textureStore(dstAO, vec2u(gid.xy), vec4f(mix(vec2f(1.0), sum / wSum, behindGlass(full)), c.b, 1.0));
}
`;

const SHADER_BLOOM_DOWN = /* wgsl */ `
struct BloomCfg {
  params: vec4f, // x=threshold, y=knee, z=isFirstPass, w=0
  dims: vec4f,   // x=srcActiveW, y=srcActiveH, z=dstActiveW, w=dstActiveH
}
@group(0) @binding(0) var<uniform> cfg: BloomCfg;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

fn prefilter(c: H3) -> H3 {
  let br = max(c.r, max(c.g, c.b));
  let thresh = H(cfg.params.x);
  let knee = H(cfg.params.y);
  let soft = clamp(br - thresh + knee, H(0.0), H(2.0) * knee);
  let rq = (soft * soft) / max(H(4.0) * knee, H(1e-4));
  let contrib = max(rq, br - thresh) / max(br, H(1e-4));
  return min(c * contrib, H3(12.0));
}

fn sampSrc(uv: vec2f, actDim: vec2f, texDim: vec2f) -> H3 {
  let tc = clamp(uv * (actDim / texDim), vec2f(0.5) / texDim, (actDim - 0.5) / texDim);
  return H3(textureSampleLevel(srcTex, linSamp, tc, 0.0).rgb);
}

@compute @workgroup_size(8, 8)
fn bloom_down_cs(@builtin(global_invocation_id) gid: vec3u) {
  let dstDim = cfg.dims.zw;
  if (f32(gid.x) >= dstDim.x || f32(gid.y) >= dstDim.y) { return; }
  let srcActive = cfg.dims.xy;
  let srcAlloc = vec2f(textureDimensions(srcTex));
  let uv = (vec2f(gid.xy) + 0.5) / dstDim;
  let tx = 1.0 / srcActive;
  // 5-tap Dual-Kawase downsample clamped strictly inside the active viewport
  var c = sampSrc(uv, srcActive, srcAlloc) * H(4.0);
  c += sampSrc(uv + vec2f(-tx.x, -tx.y), srcActive, srcAlloc);
  c += sampSrc(uv + vec2f( tx.x, -tx.y), srcActive, srcAlloc);
  c += sampSrc(uv + vec2f(-tx.x,  tx.y), srcActive, srcAlloc);
  c += sampSrc(uv + vec2f( tx.x,  tx.y), srcActive, srcAlloc);
  c *= H(0.125);
  if (cfg.params.z > 0.5) { c = prefilter(c); }
  textureStore(dstTex, vec2u(gid.xy), vec4f(vec3f(c), 1.0));
}
`;

const SHADER_BLOOM_UP = /* wgsl */ `
struct BloomUpCfg { dims: vec4f } // x=lowActiveW, y=lowActiveH, z=dstActiveW, w=dstActiveH
@group(0) @binding(0) var srcLow: texture_2d<f32>;
@group(0) @binding(1) var srcHigh: texture_2d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> cfg: BloomUpCfg;

fn sampLow(uv: vec2f, actDim: vec2f, texDim: vec2f) -> H3 {
  let tc = clamp(uv * (actDim / texDim), vec2f(0.5) / texDim, (actDim - 0.5) / texDim);
  return H3(textureSampleLevel(srcLow, linSamp, tc, 0.0).rgb);
}

@compute @workgroup_size(8, 8)
fn bloom_up_cs(@builtin(global_invocation_id) gid: vec3u) {
  let dstDim = cfg.dims.zw;
  if (f32(gid.x) >= dstDim.x || f32(gid.y) >= dstDim.y) { return; }
  let lowActive = cfg.dims.xy;
  let lowAlloc = vec2f(textureDimensions(srcLow));
  let uv = (vec2f(gid.xy) + 0.5) / dstDim;
  let tx = 1.5 / lowActive;
  // 9-tap tent filter upsample clamped inside the active mip viewport
  var b = sampLow(uv, lowActive, lowAlloc) * H(4.0);
  b += (sampLow(uv + vec2f( tx.x, 0.0), lowActive, lowAlloc) +
        sampLow(uv + vec2f(-tx.x, 0.0), lowActive, lowAlloc) +
        sampLow(uv + vec2f(0.0,  tx.y), lowActive, lowAlloc) +
        sampLow(uv + vec2f(0.0, -tx.y), lowActive, lowAlloc)) * H(2.0);
  b += sampLow(uv + vec2f( tx.x,  tx.y), lowActive, lowAlloc) +
       sampLow(uv + vec2f(-tx.x,  tx.y), lowActive, lowAlloc) +
       sampLow(uv + vec2f( tx.x, -tx.y), lowActive, lowAlloc) +
       sampLow(uv + vec2f(-tx.x, -tx.y), lowActive, lowAlloc);
  let base = H3(textureLoad(srcHigh, vec2u(gid.xy), 0).rgb);
  textureStore(dstTex, vec2u(gid.xy), vec4f(vec3f(base + b * H(1.0 / 16.0)), 1.0));
}
`;

const SHADER_COMPOSITE = /* wgsl */ `
struct PostParams { aoParams: vec4f, bloomParams: vec4f, misc: vec4f, dims: vec4f }

@group(0) @binding(0) var<uniform> post: PostParams;
@group(0) @binding(1) var hdrTex: texture_2d<f32>;
@group(0) @binding(2) var aoTex: texture_2d<f32>;
@group(0) @binding(3) var bloomTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;

struct CompOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn comp_vs(@builtin(vertex_index) vi: u32) -> CompOut {
  let xy = vec2f(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1));
  return CompOut(vec4f(xy, 0.0, 1.0), vec2f(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5));
}

fn agxTonemap(colIn: vec3f) -> vec3f {
  // Troy Sobotka AgX Punchy (crisp cinematic contrast, rich saturation, zero highlight hue skew)
  let m = mat3x3f(
    vec3f(0.842479, 0.042328, 0.042376),
    vec3f(0.078434, 0.878469, 0.078434),
    vec3f(0.079224, 0.079166, 0.879143),
  );
  var v = max(m * colIn, vec3f(1e-6));
  v = clamp((log2(v) + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0));
  let x2 = v * v; let x4 = x2 * x2;
  v = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232;
  let invM = mat3x3f(
    vec3f(1.196879, -0.052897, -0.052972),
    vec3f(-0.098021, 1.151903, -0.098043),
    vec3f(-0.099030, -0.098961, 1.151074),
  );
  var out = clamp(invM * v, vec3f(0.0), vec3f(1.0));
  // Punchy grading look (deep shadows, vibrant mids, glowing highlights)
  let lm = dot(out, vec3f(0.2126, 0.7152, 0.0722));
  out = pow(out, vec3f(1.32));
  out = mix(vec3f(pow(lm, 1.32)), out, 1.28);
  return clamp(out, vec3f(0.0), vec3f(1.0));
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(a, vec3f(1.0 / 2.4)) - 0.055, a * 12.92, a <= vec3f(0.0031308));
}

fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.299, 0.587, 0.114)); }

fn toVpUv(uv: vec2f, actDim: vec2f, texDim: vec2f) -> vec2f {
  return clamp(uv * (actDim / texDim), vec2f(0.5) / texDim, (actDim - 0.5) / texDim);
}

fn sampleTone(uv: vec2f) -> vec3f {
  let hdrAlloc = vec2f(textureDimensions(hdrTex));
  var hdr = textureSampleLevel(hdrTex, linSamp, toVpUv(uv, post.dims.xy, hdrAlloc), 0.0).rgb;
  if (post.aoParams.w > 0.5 || post.aoParams.z > 0.01) {
    let aoAlloc = vec2f(textureDimensions(aoTex));
    let aoVal = textureSampleLevel(aoTex, linSamp, toVpUv(uv, post.dims.zw, aoAlloc), 0.0);
    // Apply GTAO + Contact Shadow smoothly (works even when gtao: false & contactShadows: true!)
    let lum = max(hdr.r, max(hdr.g, hdr.b));
    let emissiveProtect = clamp(1.0 - max(0.0, lum - 1.2) * 0.5, 0.0, 1.0);
    let aoTerm = select(1.0, aoVal.r, post.aoParams.w > 0.5);
    let csTerm = select(1.0, mix(1.0, aoVal.g, 0.55), post.aoParams.z > 0.01);
    let factor = mix(1.0, aoTerm * csTerm, emissiveProtect);
    hdr *= factor;
  }
  if (post.misc.z > 0.5) {
    let blAlloc = vec2f(textureDimensions(bloomTex));
    hdr += textureSampleLevel(bloomTex, linSamp, toVpUv(uv, post.dims.zw, blAlloc), 0.0).rgb * post.bloomParams.z;
  }
  hdr *= post.bloomParams.w;
  if (post.misc.x > 0.5) { return acesTonemap(hdr); }
  return agxTonemap(hdr);
}

@fragment
fn comp_fs(inp: CompOut) -> @location(0) vec4f {
  return vec4f(sampleTone(inp.uv), 1.0);
}

@fragment
fn tone_fs(inp: CompOut) -> @location(0) vec4f {
  let c = sampleTone(inp.uv);
  return vec4f(c, luma(c));
}
`;

const SHADER_AA = /* wgsl */ `
struct PostParams { aoParams: vec4f, bloomParams: vec4f, misc: vec4f, dims: vec4f }
@group(0) @binding(0) var toneTex: texture_2d<f32>;
@group(0) @binding(1) var linSamp: sampler;
@group(0) @binding(2) var<uniform> post: PostParams;

struct AAOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn aa_vs(@builtin(vertex_index) vi: u32) -> AAOut {
  let xy = vec2f(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1));
  return AAOut(vec4f(xy, 0.0, 1.0), vec2f(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5));
}

fn sampleAA(uv: vec2f) -> vec4f {
  let actDim = post.dims.xy;
  let texDim = vec2f(textureDimensions(toneTex));
  let tc = clamp(uv * (actDim / texDim), vec2f(0.5) / texDim, (actDim - 0.5) / texDim);
  return textureSampleLevel(toneTex, linSamp, tc, 0.0);
}

@fragment
fn aa_fs(inp: AAOut) -> @location(0) vec4f {
  let inv = 1.0 / post.dims.xy;
  let uv = inp.uv;
  let cM = sampleAA(uv);
  let lNW = sampleAA(uv - inv).a;
  let lNE = sampleAA(uv + vec2f(inv.x, -inv.y)).a;
  let lSW = sampleAA(uv + vec2f(-inv.x, inv.y)).a;
  let lSE = sampleAA(uv + inv).a;
  let lMin = min(cM.a, min(min(lNW, lNE), min(lSW, lSE)));
  let lMax = max(cM.a, max(max(lNW, lNE), max(lSW, lSE)));
  if (lMax - lMin < max(0.04, lMax * 0.12)) { return vec4f(cM.rgb, 1.0); }

  let dir = vec2f(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
  let dirRed = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
  let st = clamp(dir / (min(abs(dir.x), abs(dir.y)) + dirRed), vec2f(-4.0), vec2f(4.0)) * inv;
  let cA = 0.5 * (sampleAA(uv + st * (1.0 / 6.0)) + sampleAA(uv - st * (1.0 / 6.0)));
  let cB = cA * 0.5 + 0.25 * (sampleAA(uv + st * 0.5) + sampleAA(uv - st * 0.5));
  return vec4f(select(cB.rgb, cA.rgb, cB.a < lMin || cB.a > lMax), 1.0);
}
`;

export class PostFXPlugin {
  constructor(opts = {}) {
    this.requiresHDR = true;
    this.gtao = opts.gtao !== false;
    this.contactShadows = opts.contactShadows !== false;
    this.bloom = opts.bloom !== false;
    this.fxaa = opts.fxaa !== false;
    this.aoRadius = opts.aoRadius ?? 1.4;
    this.aoPower = opts.aoPower ?? 1.35;
    this.contactStrength = opts.contactStrength ?? 0.75;
    this.bloomThreshold = opts.bloomThreshold ?? 1.05;
    this.bloomKnee = opts.bloomKnee ?? 0.45;
    this.bloomIntensity = opts.bloomIntensity ?? 0.32;
    this.exposure = opts.exposure ?? 0.96;
    this.tonemap = opts.tonemap === 'aces' ? 1 : 0; // 0 = AgX, 1 = ACES
    this.fastMode = !!opts.fastMode;
    this._paramsF32 = new Float32Array(16);
    this._bloomDownTex = [];
    this._bloomUpTex = [];
    this._bloomDims = [];
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage;
    this.postUbo = d.createBuffer({ size: 64, usage: U.UNIFORM | U.COPY_DST });
    this._downUbos = [0, 1, 2, 3].map(() => d.createBuffer({ size: 32, usage: U.UNIFORM | U.COPY_DST }));
    this._upUbos = [0, 1, 2].map(() => d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }));
    this._noGlassTex = d.createTexture({ size: [1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    this.linSamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };
    const f16 = this.r.f16Header();
    const [mAO, mBlur, mDown, mUp, mComp, mAA] = await Promise.all([
      mkMod('gtao', SHADER_GTAO),
      mkMod('aoBlur', SHADER_AO_BLUR),
      mkMod('bloomDown', f16 + SHADER_BLOOM_DOWN),
      mkMod('bloomUp', f16 + SHADER_BLOOM_UP),
      mkMod('postComp', SHADER_COMPOSITE),
      mkMod('postAA', SHADER_AA),
    ]);

    [this.pAO, this.pBlur, this.pDown, this.pUp, this.pComp, this.pTone, this.pAA] = await Promise.all([
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mAO, entryPoint: 'gtao_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mBlur, entryPoint: 'ao_blur_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mDown, entryPoint: 'bloom_down_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mUp, entryPoint: 'bloom_up_cs' } }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mComp, entryPoint: 'comp_vs' },
        fragment: { module: mComp, entryPoint: 'comp_fs', targets: [{ format: this.r.format }] },
        primitive: { topology: 'triangle-list' },
      }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mComp, entryPoint: 'comp_vs' },
        fragment: { module: mComp, entryPoint: 'tone_fs', targets: [{ format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list' },
      }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mAA, entryPoint: 'aa_vs' },
        fragment: { module: mAA, entryPoint: 'aa_fs', targets: [{ format: this.r.format }] },
        primitive: { topology: 'triangle-list' },
      }),
    ]);

    this._writeParams();
    if (this.r.allocW || this.r.renderW) this.onResize(this.r.allocW || this.r.renderW, this.r.allocH || this.r.renderH);
  }

  setFastMode(enabled) {
    const next = !!enabled;
    if (this.fastMode === next) return;
    this.fastMode = next;
    this._writeParams();
  }

  _writeParams() {
    if (!this.r?.device) return;
    const rw = this.r.renderW || 2, rh = this.r.renderH || 2;
    const aoW = Math.max(2, rw >> 1), aoH = Math.max(2, rh >> 1);
    this.aoW = aoW; this.aoH = aoH;
    const f = this._paramsF32;
    f[0] = this.aoRadius; f[1] = this.aoPower;
    f[2] = this.contactShadows ? this.contactStrength : 0; f[3] = this.gtao ? 1 : 0;
    f[4] = this.bloomThreshold; f[5] = this.bloomKnee; f[6] = this.bloomIntensity; f[7] = this.exposure;
    f[8] = this.tonemap; f[9] = this.fxaa ? 1 : 0; f[10] = this.bloom ? 1 : 0; f[11] = this.fastMode ? 1 : 0;
    f[12] = rw; f[13] = rh; f[14] = aoW; f[15] = aoH;
    const q = this.r.device.queue;
    q.writeBuffer(this.postUbo, 0, f);

    const bKey = `${rw}x${rh}:${this.bloomThreshold}:${this.bloomKnee}`;
    if (this._bloomKey !== bKey) {
      this._bloomKey = bKey;
      let bw = aoW, bh = aoH;
      this._bloomDims = [];
      for (let i = 0; i < 4; i++) {
        this._bloomDims.push([bw, bh]);
        const sw = i === 0 ? rw : this._bloomDims[i - 1][0];
        const sh = i === 0 ? rh : this._bloomDims[i - 1][1];
        q.writeBuffer(this._downUbos[i], 0, new Float32Array([
          this.bloomThreshold, this.bloomKnee, i === 0 ? 1 : 0, 0,
          sw, sh, bw, bh,
        ]));
        bw = Math.max(2, bw >> 1); bh = Math.max(2, bh >> 1);
      }
      for (let idx = 0; idx < 3; idx++) {
        const i = 2 - idx;
        const low = this._bloomDims[i + 1], hi = this._bloomDims[i];
        q.writeBuffer(this._upUbos[idx], 0, new Float32Array([low[0], low[1], hi[0], hi[1]]));
      }
    }
  }

  onResize(allocW, allocH) {
    this.aoTex?.destroy(); this.aoBlurTex?.destroy(); this.toneTex?.destroy();
    for (const t of this._bloomDownTex) t.destroy();
    for (const t of this._bloomUpTex) t.destroy();
    this._bloomDownTex = []; this._bloomUpTex = [];

    const d = this.r.device;
    const u = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    const maxAoW = Math.max(2, allocW >> 1);
    const maxAoH = Math.max(2, allocH >> 1);
    this.aoTex = d.createTexture({ size: [maxAoW, maxAoH], format: 'rgba8unorm', usage: u });
    this.aoBlurTex = d.createTexture({ size: [maxAoW, maxAoH], format: 'rgba8unorm', usage: u | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
    this.toneTex = d.createTexture({
      size: [allocW, allocH],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.toneView = this.toneTex.createView();

    // 4-level Dual-Kawase bloom pyramid allocated at max canvas scale
    let bw = maxAoW, bh = maxAoH;
    for (let i = 0; i < 4; i++) {
      this._bloomDownTex.push(d.createTexture({ size: [bw, bh], format: 'rgba16float', usage: u }));
      this._bloomUpTex.push(d.createTexture({ size: [bw, bh], format: 'rgba16float', usage: u }));
      bw = Math.max(2, bw >> 1); bh = Math.max(2, bh >> 1);
    }

    this.bgAO = this.r._bg(this.pAO, 0, [
      [0, this.r.frameUbo], [1, this.postUbo], [2, this.r.depthView || this.r.depthTex.createView()], [3, this.aoTex.createView()],
    ]);
    this.bgBlur = null;

    this.bgDown = [];
    for (let i = 0; i < 4; i++) {
      const src = i === 0 ? this.r.hdrTex : this._bloomDownTex[i - 1];
      this.bgDown.push(this.r._bg(this.pDown, 0, [
        [0, this._downUbos[i]],
        [1, src.createView()], [2, this.linSamp], [3, this._bloomDownTex[i].createView()],
      ]));
    }
    this.bgUp = [];
    for (let idx = 0; idx < 3; idx++) {
      const i = 2 - idx;
      const lowSrc = i === 2 ? this._bloomDownTex[3] : this._bloomUpTex[i + 1];
      this.bgUp.push({
        level: i,
        bg: this.r._bg(this.pUp, 0, [
          [0, lowSrc.createView()], [1, this._bloomDownTex[i].createView()],
          [2, this.linSamp], [3, this._bloomUpTex[i].createView()], [4, this._upUbos[idx]],
        ]),
      });
    }
    const compEntries = [
      [0, this.postUbo], [1, this.r.hdrTex.createView()],
      [2, this.aoBlurTex.createView()], [3, this._bloomUpTex[0].createView()], [4, this.linSamp],
    ];
    this.bgComp = this.r._bg(this.pComp, 0, compEntries);
    this.bgTone = this.r._bg(this.pTone, 0, compEntries);
    this.bgAA = this.r._bg(this.pAA, 0, [[0, this.toneView], [1, this.linSamp], [2, this.postUbo]]);
    this._bloomKey = '';
    this._writeParams();
  }

  onBeforeRender() { this._writeParams(); }

  /** Built on first use, because TransparentPlugin may be added or resized after this plugin. */
  _blurBg() {
    const glass = this.r.plugins.find((p) => p.accumTex && p.revealTex);
    const accum = glass?.accumTex || this._noGlassTex;
    if (!this.bgBlur || this._blurAccum !== accum) {
      this._blurAccum = accum;
      this.bgBlur = this.r._bg(this.pBlur, 0, [
        [0, this.aoTex.createView()], [1, this.aoBlurTex.createView()], [2, this.postUbo], [3, this.r.hdrTex.createView()],
        [4, accum.createView()], [5, (glass?.revealTex || this._noGlassTex).createView()],
      ]);
    }
    return this.bgBlur;
  }

  /** Runs internal-resolution GTAO + Contact Shadows + Dual-Kawase Bloom prior to fused TAA + Tonemap display resolve. */
  onPostPrepare(enc) {
    if (!this.bgComp) return null;
    this._writeParams();
    const doAO = this.gtao || this.contactShadows;
    if (doAO) {
      const cp = enc.beginComputePass();
      cp.setPipeline(this.pAO);
      cp.setBindGroup(0, this.bgAO);
      cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8), 1);
      cp.setPipeline(this.pBlur);
      cp.setBindGroup(0, this._blurBg());
      cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8), 1);
      cp.end();
      // Lets a plugin change the finished half-resolution AO (r = AO, g = contact shadow)
      for (const p of this.r.plugins) {
        p.onAfterAO?.(enc, this.aoBlurTex);
      }
    }
    if (this.bloom) {
      const cp = enc.beginComputePass();
      cp.setPipeline(this.pDown);
      for (let i = 0; i < 4; i++) {
        cp.setBindGroup(0, this.bgDown[i]);
        cp.dispatchWorkgroups(Math.ceil(this._bloomDims[i][0] / 8), Math.ceil(this._bloomDims[i][1] / 8), 1);
      }
      cp.setPipeline(this.pUp);
      for (const u of this.bgUp) {
        cp.setBindGroup(0, u.bg);
        cp.dispatchWorkgroups(Math.ceil(this._bloomDims[u.level][0] / 8), Math.ceil(this._bloomDims[u.level][1] / 8), 1);
      }
      cp.end();
    }
    return {
      aoTex: doAO ? this.aoBlurTex : null,
      aoW: this.aoW,
      aoH: this.aoH,
      gtao: this.gtao ? 1 : 0,
      contactStrength: this.contactShadows ? this.contactStrength : 0,
      bloomTex: this.bloom ? this._bloomUpTex[0] : null,
      bloomW: this._bloomDims[0]?.[0] || this.aoW,
      bloomH: this._bloomDims[0]?.[1] || this.aoH,
      bloomIntensity: this.bloom ? this.bloomIntensity : 0,
      exposure: this.exposure,
      tonemap: this.tonemap,
    };
  }

  onPostProcess(enc, _hdrTex, _depthTex, swapView, _camera, timestampQuerySet) {
    if (!this.bgComp) return;
    this._writeParams();
    const rw = this.r.renderW || 2, rh = this.r.renderH || 2;
    // 1. Compute GTAO + Contact Shadows + Bilateral Blur + Dual-Kawase Bloom
    const cp = enc.beginComputePass();
    if (this.gtao || this.contactShadows) {
      cp.setPipeline(this.pAO);
      cp.setBindGroup(0, this.bgAO);
      cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8), 1);

      cp.setPipeline(this.pBlur);
      cp.setBindGroup(0, this._blurBg());
      cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8), 1);
    }
    if (this.bloom) {
      cp.setPipeline(this.pDown);
      for (let i = 0; i < 4; i++) {
        cp.setBindGroup(0, this.bgDown[i]);
        cp.dispatchWorkgroups(Math.ceil(this._bloomDims[i][0] / 8), Math.ceil(this._bloomDims[i][1] / 8), 1);
      }
      cp.setPipeline(this.pUp);
      for (const u of this.bgUp) {
        cp.setBindGroup(0, u.bg);
        cp.dispatchWorkgroups(Math.ceil(this._bloomDims[u.level][0] / 8), Math.ceil(this._bloomDims[u.level][1] / 8), 1);
      }
    }
    cp.end();

    // 2. Final HDR -> AgX/ACES Tonemap (once at internal viewport) + FXAA to Swapchain
    const ts = timestampQuerySet ? { timestampWrites: { querySet: timestampQuerySet, endOfPassWriteIndex: 1 } } : {};
    if (this.fxaa) {
      const tp = enc.beginRenderPass({
        colorAttachments: [{ view: this.toneView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      tp.setViewport(0, 0, rw, rh, 0, 1);
      tp.setScissorRect(0, 0, rw, rh);
      tp.setPipeline(this.pTone);
      tp.setBindGroup(0, this.bgTone);
      tp.draw(3);
      tp.end();

      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: swapView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        ...ts,
      });
      rp.setPipeline(this.pAA);
      rp.setBindGroup(0, this.bgAA);
      rp.draw(3);
      rp.end();
    } else {
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: swapView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        ...ts,
      });
      rp.setPipeline(this.pComp);
      rp.setBindGroup(0, this.bgComp);
      rp.draw(3);
      rp.end();
    }
  }

  dispose() {
    this._noGlassTex?.destroy();
    this.aoTex?.destroy(); this.aoBlurTex?.destroy(); this.toneTex?.destroy();
    for (const t of this._bloomDownTex) t.destroy();
    for (const t of this._bloomUpTex) t.destroy();
    this.postUbo?.destroy();
    if (this._downUbos) for (const b of this._downUbos) b.destroy();
    if (this._upUbos) for (const b of this._upUbos) b.destroy();
  }
}
