/**
 * Nano3D Module: Temporal Anti-Aliasing & Temporal Super-Resolution Upscaler (`@iamsopradayou/nano3d/taa`).
 *
 * - 16-phase centered Halton(2, 3) subpixel projection jitter (separates jittered Hi-Z `frame.prevViewProj`
 *   from unjittered camera & entity reprojection matrices).
 * - Viewport-scoped mesh-depth capture (`onBeforeOpaque`) + hybrid per-pixel motion vectors with 5-tap
 *   closest-depth velocity dilation at internal resolution (`[renderW, renderH]`): exact rigid/affine entity
 *   motion from `visTex` + `prevInstanceBuf` guarded by `meshDepthTex == depthTex` (so terrain, grass, and
 *   impostors drawn over background meshes never inherit stale mesh velocity), camera reprojection elsewhere,
 *   and reduced history weight on skinned meshes and OIT transparency (`TransparentPlugin.revealTex`).
 * - Single-pass MRT full-canvas TSR history & display resolve: 5-tap bicubic Catmull-Rom history fetch,
 *   single-AO + discrete `textureLoad` 3x3 Karis-weighted YCoCg variance/cross-box clamping, subpixel kernel
 *   weighting, and fused linear HDR history + Bloom + AgX/ACES swapchain output (eliminating a 46 MB full-canvas
 *   DRAM round-trip).
 * - Automatic history reset on camera teleports, camera cuts, time-of-day / sun jumps, and canvas resizes.
 */

function halton(index, base) {
  let result = 0;
  let f = 1 / base;
  let i = index;
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

const HALTON_16 = Array.from({ length: 16 }, (_, i) => [
  halton(i + 1, 2) - 0.5,
  halton(i + 1, 3) - 0.5,
]);
// Center the 16-sample sequence to zero mean so average projection center never drifts by ~0.03 px
{
  let sx = 0, sy = 0;
  for (const [x, y] of HALTON_16) { sx += x; sy += y; }
  sx /= 16; sy /= 16;
  for (const p of HALTON_16) {
    p[0] = Math.max(-0.5, Math.min(0.5, p[0] - sx));
    p[1] = Math.max(-0.5, Math.min(0.5, p[1] - sy));
  }
}

const SHADER_MESH_DEPTH = /* wgsl */ `
@group(0) @binding(0) var depthTex: texture_depth_2d;
@group(0) @binding(1) var outMeshDepth: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> mdDims: vec4u;

@compute @workgroup_size(8, 8)
fn md_cs(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= mdDims.x || gid.y >= mdDims.y) { return; }
  textureStore(outMeshDepth, gid.xy, vec4f(textureLoad(depthTex, gid.xy, 0), 0.0, 0.0, 0.0));
}
`;

const SHADER_TAA_VEL = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct InstanceData { model: mat4x4f, info: vec4u }
struct TAAParams {
  unjitVP: mat4x4f,
  prevUnjitVP: mat4x4f,
  dims: vec4f,     // x=rw, y=rh, z=outW, w=outH
  jitter: vec4f,   // x=jitUvX, y=jitUvY, z=resetFlag, w=tonemapMode (0=AgX, 1=ACES)
  weights: vec4f,  // x=historyWeight, y=skinnedWeight, z=hasOitReveal, w=exposure
  aoCfg: vec4f,    // x=enableGTAO, y=enableContact, z=aoW, w=aoH
  bloomCfg: vec4f, // x=bloomIntensity, y=bloomW, z=bloomH, w=0
  cnts: vec4u,     // x=prevEntityCount, y=frameIdx, z=0, w=0
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> taa: TAAParams;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var meshDepthTex: texture_2d<f32>;
@group(0) @binding(4) var visTex: texture_2d<u32>;
@group(0) @binding(5) var revealTex: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> drawQueue: array<vec2u>;
@group(0) @binding(7) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(8) var<storage, read> prevInstances: array<InstanceData>;
@group(0) @binding(9) var outVel: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn vel_cs(@builtin(global_invocation_id) gid: vec3u) {
  let rDim = vec2u(taa.dims.xy);
  if (gid.x >= rDim.x || gid.y >= rDim.y) { return; }

  // 5-tap X-footprint closest-depth dilation at internal resolution (Reverse-Z: larger z is closer)
  let ip = vec2i(gid.xy);
  let rMax = vec2i(rDim) - vec2i(1);
  var bestIp = ip;
  var bestZ = textureLoad(depthTex, ip, 0);
  let q0 = clamp(ip + vec2i(-1, -1), vec2i(0), rMax);
  let z0 = textureLoad(depthTex, q0, 0);
  if (z0 > bestZ) { bestZ = z0; bestIp = q0; }
  let q1 = clamp(ip + vec2i(1, -1), vec2i(0), rMax);
  let z1 = textureLoad(depthTex, q1, 0);
  if (z1 > bestZ) { bestZ = z1; bestIp = q1; }
  let q2 = clamp(ip + vec2i(-1, 1), vec2i(0), rMax);
  let z2 = textureLoad(depthTex, q2, 0);
  if (z2 > bestZ) { bestZ = z2; bestIp = q2; }
  let q3 = clamp(ip + vec2i(1, 1), vec2i(0), rMax);
  let z3 = textureLoad(depthTex, q3, 0);
  if (z3 > bestZ) { bestZ = z3; bestIp = q3; }

  let uvJit = (vec2f(bestIp) + 0.5) / taa.dims.xy;
  let zSample = select(1e-4, bestZ, bestZ > 0.0);
  let ndcX = uvJit.x * 2.0 - 1.0;
  let ndcY = 1.0 - uvJit.y * 2.0;
  let wXyz = frame.invViewProj[0].xyz * ndcX + frame.invViewProj[1].xyz * ndcY + frame.invViewProj[2].xyz * zSample + frame.invViewProj[3].xyz;
  let wDiv = frame.invViewProj[2].w * zSample + frame.invViewProj[3].w;
  let worldPos = wXyz / max(abs(wDiv), 1e-6);

  var prevWorldPos = worldPos;
  var maxAlpha = taa.weights.x;
  var isNoBlur = false;

  if (bestZ > 0.0) {
    let zm = textureLoad(meshDepthTex, bestIp, 0).r;
    let visId = textureLoad(visTex, bestIp, 0).r;
    if (visId != 0xffffffffu && bestZ == zm) {
      let instId = drawQueue[visId >> 7u].x;
      let curInst = instances[instId];
      if ((curInst.info.w & 4u) != 0u) {
        isNoBlur = true;
      }
      if (curInst.info.y != 0xffffffffu) {
        maxAlpha = min(maxAlpha, taa.weights.y);
      }
      if (instId < taa.cnts.x) {
        let prevInst = prevInstances[instId];
        if (prevInst.info.x == curInst.info.x) {
          let moved = any(curInst.model[0] != prevInst.model[0]) ||
                      any(curInst.model[1] != prevInst.model[1]) ||
                      any(curInst.model[2] != prevInst.model[2]) ||
                      any(curInst.model[3] != prevInst.model[3]);
          if (moved) {
            let c0 = curInst.model[0].xyz;
            let c1 = curInst.model[1].xyz;
            let c2 = curInst.model[2].xyz;
            let r0 = cross(c1, c2);
            let det = dot(c0, r0);
            if (abs(det) > 1e-8) {
              let invDet = 1.0 / det;
              let d = worldPos - curInst.model[3].xyz;
              let localPos = vec3f(dot(r0, d), dot(cross(c2, c0), d), dot(cross(c0, c1), d)) * invDet;
              prevWorldPos = (prevInst.model * vec4f(localPos, 1.0)).xyz;
            }
          }
        }
      }
    }
  }

  if (taa.weights.z > 0.5) {
    let rev = textureLoad(revealTex, ip, 0).r;
    let oitOpacity = clamp(1.0 - rev, 0.0, 1.0);
    maxAlpha *= 1.0 - oitOpacity * 0.75;
  }

  let curClip = taa.unjitVP * vec4f(worldPos, 1.0);
  let prvClip = taa.prevUnjitVP * vec4f(prevWorldPos, 1.0);
  var vel = vec2f(0.0);
  if (curClip.w > 1e-4 && prvClip.w > 1e-4) {
    let curUv = vec2f(curClip.x / curClip.w * 0.5 + 0.5, 0.5 - curClip.y / curClip.w * 0.5);
    let prvUv = vec2f(prvClip.x / prvClip.w * 0.5 + 0.5, 0.5 - prvClip.y / prvClip.w * 0.5);
    vel = curUv - prvUv;
  } else {
    maxAlpha = 0.0;
  }

  let zPacked = select(bestZ, -max(bestZ, 1e-4), isNoBlur);
  textureStore(outVel, ip, vec4f(vel, zPacked, maxAlpha));
}
`;

const SHADER_TAA_RESOLVE = /* wgsl */ `
struct TAAParams {
  unjitVP: mat4x4f,
  prevUnjitVP: mat4x4f,
  dims: vec4f,
  jitter: vec4f,
  weights: vec4f,
  aoCfg: vec4f,
  bloomCfg: vec4f,
  cnts: vec4u,
}

@group(0) @binding(0) var<uniform> taa: TAAParams;
@group(0) @binding(1) var hdrTex: texture_2d<f32>;
@group(0) @binding(2) var velTex: texture_2d<f32>;
@group(0) @binding(3) var prevHist: texture_2d<f32>;
@group(0) @binding(4) var aoTex: texture_2d<f32>;
@group(0) @binding(5) var bloomTex: texture_2d<f32>;
@group(0) @binding(6) var linSamp: sampler;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}

struct MRTOut {
  @location(0) hist: vec4f,
  @location(1) disp: vec4f,
}

@vertex
fn taa_vs(@builtin(vertex_index) vi: u32) -> VOut {
  let xy = vec2f(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1));
  return VOut(vec4f(xy, 0.0, 1.0), vec2f(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5));
}

fn toVpUv(uv: vec2f, actDim: vec2f, texDim: vec2f) -> vec2f {
  return clamp(uv * (actDim / texDim), vec2f(0.5) / texDim, (actDim - 0.5) / texDim);
}

fn evalAoFactor(uv: vec2f, lum: H) -> H {
  if (taa.aoCfg.x <= 0.5 && taa.aoCfg.y <= 0.01) { return H(1.0); }
  let aoAlloc = vec2f(textureDimensions(aoTex));
  let aoVal = H2(textureSampleLevel(aoTex, linSamp, toVpUv(uv, taa.aoCfg.zw, aoAlloc), 0.0).rg);
  let emProtect = clamp(H(1.0) - max(H(0.0), lum - H(1.2)) * H(0.5), H(0.0), H(1.0));
  let aoTerm = select(H(1.0), aoVal.r, taa.aoCfg.x > 0.5);
  let csTerm = select(H(1.0), mix(H(1.0), aoVal.g, H(0.55)), taa.aoCfg.y > 0.01);
  return mix(H(1.0), aoTerm * csTerm, emProtect);
}

fn toKarisYCoCg(rgb: H3) -> H3 {
  let w = H(1.0) / (H(1.0) + max(rgb.r, max(rgb.g, rgb.b)));
  let c = rgb * w;
  let co = c.r - c.b;
  let t = c.b + co * H(0.5);
  let cg = c.g - t;
  let y = t + cg * H(0.5);
  return H3(y, co, cg);
}

fn fromKarisYCoCg(ycg: H3) -> H3 {
  let t = ycg.x - ycg.z * H(0.5);
  let g = ycg.z + t;
  let b = t - ycg.y * H(0.5);
  let r = ycg.y + b;
  let c = max(H3(r, g, b), H3(0.0));
  let peak = min(max(c.r, max(c.g, c.b)), H(0.998));
  return c / (H(1.0) - peak);
}

fn agxTonemap(colIn: H3) -> H3 {
  let v0 = max(H3(
    colIn.r * H(0.842479) + colIn.g * H(0.078434) + colIn.b * H(0.079224),
    colIn.r * H(0.042328) + colIn.g * H(0.878469) + colIn.b * H(0.079166),
    colIn.r * H(0.042376) + colIn.g * H(0.078434) + colIn.b * H(0.879143),
  ), H3(1e-4));
  var v = clamp((log2(v0) + H3(12.47393)) * H(1.0 / 16.5), H3(0.0), H3(1.0));
  let x2 = v * v;
  let x4 = x2 * x2;
  v = H(15.5) * x4 * x2 - H(40.14) * x4 * v + H(31.96) * x4 - H(6.868) * x2 * v + H(0.4298) * x2 + H(0.1191) * v - H(0.00232);
  var out = clamp(H3(
    v.r * H(1.196879) - v.g * H(0.098021) - v.b * H(0.099030),
    -v.r * H(0.052897) + v.g * H(1.151903) - v.b * H(0.098961),
    -v.r * H(0.052972) - v.g * H(0.098043) + v.b * H(1.151074),
  ), H3(0.0), H3(1.0));
  let lm = dot(out, H3(0.2126, 0.7152, 0.0722));
  out = pow(max(out, H3(1e-4)), H3(1.32));
  out = mix(H3(pow(max(lm, H(1e-4)), H(1.32))), out, H(1.28));
  return clamp(out, H3(0.0), H3(1.0));
}

fn acesTonemap(x: H3) -> H3 {
  let a = clamp((x * (H(2.51) * x + H(0.03))) / (x * (H(2.43) * x + H(0.59)) + H(0.14)), H3(0.0), H3(1.0));
  return select(H(1.055) * pow(max(a, H3(1e-4)), H3(1.0 / 2.4)) - H(0.055), a * H(12.92), a <= H3(0.0031308));
}

// 5-tap bicubic Catmull-Rom history fetch on full-canvas history target
fn sampleCatmullRom(uv: vec2f, texDim: vec2f) -> H3 {
  let samplePos = uv * texDim;
  let tc1 = floor(samplePos - 0.5) + 0.5;
  let f = samplePos - tc1;
  if (max(abs(f.x), abs(f.y)) < 0.004) {
    return max(H3(textureSampleLevel(prevHist, linSamp, uv, 0.0).rgb), H3(0.0));
  }
  let f2 = f * f;
  let f3 = f2 * f;
  let w0 = f2 - 0.5 * (f3 + f);
  let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  let w3 = 0.5 * (f3 - f2);
  let w2 = 1.0 - w0 - w1 - w3;
  let w12 = w1 + w2;
  let invDim = 1.0 / texDim;
  let tc0 = clamp((tc1 - 1.0) * invDim, invDim * 0.5, 1.0 - invDim * 0.5);
  let tc3 = clamp((tc1 + 2.0) * invDim, invDim * 0.5, 1.0 - invDim * 0.5);
  let tc12 = clamp((tc1 + w2 / max(w12, vec2f(1e-5))) * invDim, invDim * 0.5, 1.0 - invDim * 0.5);
  let c0 = H(w12.x * w0.y);
  let c1 = H(w0.x * w12.y);
  let c2 = H(w12.x * w12.y);
  let c3 = H(w3.x * w12.y);
  let c4 = H(w12.x * w3.y);
  var s = H3(textureSampleLevel(prevHist, linSamp, vec2f(tc12.x, tc0.y), 0.0).rgb) * c0;
  s += H3(textureSampleLevel(prevHist, linSamp, vec2f(tc0.x, tc12.y), 0.0).rgb) * c1;
  s += H3(textureSampleLevel(prevHist, linSamp, vec2f(tc12.x, tc12.y), 0.0).rgb) * c2;
  s += H3(textureSampleLevel(prevHist, linSamp, vec2f(tc3.x, tc12.y), 0.0).rgb) * c3;
  s += H3(textureSampleLevel(prevHist, linSamp, vec2f(tc12.x, tc3.y), 0.0).rgb) * c4;
  return max(s / max(c0 + c1 + c2 + c3 + c4, H(1e-4)), H3(0.0));
}

fn loadHdrNeighbor(ic: vec2i, rMax: vec2i, aoMul: H) -> H3 {
  return toKarisYCoCg(max(H3(textureLoad(hdrTex, clamp(ic, vec2i(0), rMax), 0).rgb), H3(0.0)) * aoMul);
}

struct ResolveSample {
  rgb: H3,
  vel: vec2f,
  aoMul: H,
  noBlur: bool,
}

fn resolvePixelInfo(outUV: vec2f) -> ResolveSample {
  let curUV = outUV + taa.jitter.xy;
  let rMax = vec2i(taa.dims.xy) - vec2i(1);
  let vc = clamp(vec2i(curUV * taa.dims.xy), vec2i(0), rMax);
  let vC = textureLoad(velTex, vc, 0);
  let bestVel = vC.xy;
  let taaVel = select(bestVel, vec2f(0.0), taa.cnts.z != 0u);
  let noBlur = vC.z < 0.0;
  let maxHistAlpha = vC.w;

  let hdrAlloc = vec2f(textureDimensions(hdrTex));
  let rawCenter = max(H3(textureSampleLevel(hdrTex, linSamp, toVpUv(curUV, taa.dims.xy, hdrAlloc), 0.0).rgb), H3(0.0));
  let aoMul = evalAoFactor(curUV, max(rawCenter.r, max(rawCenter.g, rawCenter.b)));
  let c11 = rawCenter * aoMul;

  if (taa.jitter.z > 0.5 || maxHistAlpha <= 0.01) {
    return ResolveSample(c11, bestVel, aoMul, noBlur);
  }
  let histUV = outUV - taaVel;
  if (histUV.x < 0.0 || histUV.x > 1.0 || histUV.y < 0.0 || histUV.y > 1.0) {
    return ResolveSample(c11, bestVel, aoMul, noBlur);
  }

  // 5-tap Cross input-texel neighborhood in Karis-weighted YCoCg (single AO evaluation + L1-cached loads)
  let y11 = toKarisYCoCg(c11);
  let y01 = loadHdrNeighbor(vc + vec2i(-1,  0), rMax, aoMul);
  let y21 = loadHdrNeighbor(vc + vec2i( 1,  0), rMax, aoMul);
  let y10 = loadHdrNeighbor(vc + vec2i( 0, -1), rMax, aoMul);
  let y12 = loadHdrNeighbor(vc + vec2i( 0,  1), rMax, aoMul);

  let boxMin = min(y11, min(min(y01, y21), min(y10, y12)));
  let boxMax = max(y11, max(max(y01, y21), max(y10, y12)));

  let m1 = y11 + y01 + y21 + y10 + y12;
  let m2 = y11 * y11 + y01 * y01 + y21 * y21 + y10 * y10 + y12 * y12;
  let mu = m1 * H(0.2);
  let sigma = sqrt(max(m2 * H(0.2) - mu * mu, H3(0.0)));

  let velPx = length(taaVel * taa.dims.zw);
  let gamma = H(mix(1.25, 0.85, clamp(velPx * 0.06, 0.0, 1.0)));
  let clipMin = max(boxMin, mu - gamma * sigma);
  let clipMax = min(boxMax, mu + gamma * sigma);

  let histRgb = sampleCatmullRom(histUV, taa.dims.zw);
  let histY = clamp(toKarisYCoCg(histRgb), clipMin, clipMax);

  // TSR subpixel kernel confidence preserves sharp full-canvas detail between low-res jitter phases
  let srcCoord = curUV * taa.dims.xy - 0.5;
  let subDelta = srcCoord - round(srcCoord);
  let upscaleW = exp(-2.29 * dot(subDelta, subDelta));
  let baseCurrW = 1.0 - min(maxHistAlpha, 0.93);
  let motionBoost = clamp(velPx * 0.004, 0.0, 0.10);
  let currW = H(clamp(mix((baseCurrW + motionBoost) * 0.50, (baseCurrW + motionBoost) * 1.35, upscaleW), 0.03, 1.0));

  return ResolveSample(fromKarisYCoCg(mix(histY, y11, currW)), bestVel, aoMul, noBlur);
}

@fragment
fn taa_fs(inp: VOut) -> @location(0) vec4f {
  return vec4f(vec3f(resolvePixelInfo(inp.uv).rgb), 1.0);
}

@fragment
fn taa_display_fs(inp: VOut) -> MRTOut {
  let res = resolvePixelInfo(inp.uv);
  var dispHdr = res.rgb;
  if (taa.bloomCfg.w > 0.001 && !res.noBlur && taa.jitter.z < 0.5) {
    var blurVec = res.vel * taa.bloomCfg.w;
    let bLen = length(blurVec);
    let bPx = length(blurVec * taa.dims.zw);
    if (bPx > 2.2) {
      blurVec *= min(1.0, 0.042 / max(bLen, 1e-6));
      let j = fract(52.9829189 * fract(dot(inp.pos.xy + 5.588238 * f32(taa.cnts.y & 63u), vec2f(0.06711056, 0.00583715)))) - 0.5;
      var acc = dispHdr;
      var wSum = H(1.0);
      let rMax = vec2i(taa.dims.xy) - vec2i(1);
      let basePrevUv = inp.uv - select(res.vel, vec2f(0.0), taa.cnts.z != 0u);
      let nowK = smoothstep(5.0, 16.0, bPx / max(taa.bloomCfg.w, 1e-4));
      let hAll = vec2f(textureDimensions(hdrTex));
      let aoB = res.aoMul;
      let taps = select(5, 8, bPx > 14.0);
      let invTaps = 1.0 / f32(taps);
      for (var i = 0; i < 8; i++) {
        if (i >= taps) { break; }
        let t = (f32(i) + 0.5 + j) * invTaps - 0.5;
        let pUv = basePrevUv + blurVec * t;
        let qUv = inp.uv + blurVec * t;
        let useNow = (nowK > fract(f32(i) * 0.618034 + j + 0.5)) || pUv.x <= 0.001 || pUv.x >= 0.999 || pUv.y <= 0.001 || pUv.y >= 0.999;
        let sUv = select(pUv, qUv, useNow);
        if (sUv.x <= 0.001 || sUv.x >= 0.999 || sUv.y <= 0.001 || sUv.y >= 0.999) { continue; }
        let sv = textureLoad(velTex, clamp(vec2i(sUv * taa.dims.xy), vec2i(0), rMax), 0);
        if (sv.z < 0.0) { continue; }
        if (useNow) {
          acc += max(H3(textureSampleLevel(hdrTex, linSamp, toVpUv(sUv + taa.jitter.xy, taa.dims.xy, hAll), 0.0).rgb), H3(0.0)) * aoB;
        } else {
          acc += max(H3(textureSampleLevel(prevHist, linSamp, pUv, 0.0).rgb), H3(0.0));
        }
        wSum += H(1.0);
      }
      dispHdr = acc / wSum;
    }
  }
  if (taa.bloomCfg.x > 0.0001) {
    let blAlloc = vec2f(textureDimensions(bloomTex));
    dispHdr += H3(textureSampleLevel(bloomTex, linSamp, toVpUv(inp.uv, taa.bloomCfg.yz, blAlloc), 0.0).rgb) * H(taa.bloomCfg.x);
  }
  dispHdr *= H(taa.weights.w);
  var sdr: H3;
  if (taa.jitter.w > 0.5) {
    sdr = acesTonemap(dispHdr);
  } else {
    sdr = agxTonemap(dispHdr);
  }
  return MRTOut(vec4f(vec3f(res.rgb), 1.0), vec4f(vec3f(sdr), 1.0));
}
`;

export class TAAPlugin {
  constructor(opts = {}) {
    this.enabled = opts.enabled !== false;
    this.requiresHDR = true;
    this.requiresMotion = true;
    this.historyWeight = opts.historyWeight ?? 0.92;
    this.skinnedHistoryWeight = opts.skinnedHistoryWeight ?? 0.58;
    this.teleportDist = opts.teleportDist ?? 18;
    this.jitterScale = opts.jitterScale ?? 1.0;
    this.motionBlur = opts.motionBlur ?? 0.0;

    this.meshDepthTex = null;
    this.velTex = null;
    this.outputTex = null;
    this.needsReset = true;

    this._phase = 0;
    this._ping = 0;
    this._hasPrevState = false;
    this._prevCam = new Float32Array(3);
    this._prevFwd = new Float32Array([0, 0, -1]);
    this._prevFov = 60;
    this._prevSun = new Float32Array(3);
    this._prevSunInt = -1;
    this._curJitUvX = 0;
    this._curJitUvY = 0;
    this.curJitNdcX = 0;
    this.curJitNdcY = 0;

    this._uboBuf = new ArrayBuffer(224);
    this._uboF32 = new Float32Array(this._uboBuf);
    this._uboU32 = new Uint32Array(this._uboBuf);
    this._blurPrevVP = new Float32Array(16);
    this._hasBlurPrev = false;
    this._mdDims = new Uint32Array(4);
    this._lastMdKey = '';
    this._mdBgCache = null;
    this._velBgCache = null;
    this._resBgCache = [null, null];
    this._dispBgCache = [null, null];
  }

  resetHistory() {
    this.needsReset = true;
    this._hasBlurPrev = false;
  }

  getJitter(rw, rh, camera, renderer) {
    if (!this.enabled || rw < 2 || rh < 2) {
      this._curJitUvX = 0;
      this._curJitUvY = 0;
      this.curJitNdcX = 0;
      this.curJitNdcY = 0;
      return [0, 0];
    }

    if (camera) {
      const cx = camera.position[0], cy = camera.position[1], cz = camera.position[2];
      const v = camera.view;
      const fx = -v[2], fy = -v[6], fz = -v[10];
      const fov = camera.fov ?? 60;
      const sx = renderer?.sunDir?.[0] ?? 0, sy = renderer?.sunDir?.[1] ?? 1, sz = renderer?.sunDir?.[2] ?? 0;
      const sInt = renderer?.sunIntensity ?? 1;

      if (!this._hasPrevState) {
        this.needsReset = true;
        this._hasPrevState = true;
      } else {
        const jump2 = (cx - this._prevCam[0]) ** 2 + (cy - this._prevCam[1]) ** 2 + (cz - this._prevCam[2]) ** 2;
        const fwdDot = fx * this._prevFwd[0] + fy * this._prevFwd[1] + fz * this._prevFwd[2];
        const sunDiff2 = (sx - this._prevSun[0]) ** 2 + (sy - this._prevSun[1]) ** 2 + (sz - this._prevSun[2]) ** 2;
        if (
          jump2 > this.teleportDist * this.teleportDist ||
          fwdDot < 0.5 ||
          Math.abs(fov - this._prevFov) > 8.0 ||
          sunDiff2 > 1e-4 ||
          Math.abs(sInt - this._prevSunInt) > 0.5
        ) {
          this.needsReset = true;
        }
      }
      this._prevCam[0] = cx; this._prevCam[1] = cy; this._prevCam[2] = cz;
      this._prevFwd[0] = fx; this._prevFwd[1] = fy; this._prevFwd[2] = fz;
      this._prevFov = fov;
      this._prevSun[0] = sx; this._prevSun[1] = sy; this._prevSun[2] = sz;
      this._prevSunInt = sInt;
    }

    const [hx, hy] = HALTON_16[this._phase & 15];
    this._phase = (this._phase + 1) >>> 0;
    const px = hx * this.jitterScale;
    const py = hy * this.jitterScale;
    const ndcX = (2.0 * px) / rw;
    const ndcY = (-2.0 * py) / rh;
    this.curJitNdcX = ndcX;
    this.curJitNdcY = ndcY;
    this._curJitUvX = ndcX * 0.5;
    this._curJitUvY = -ndcY * 0.5;
    return [ndcX, ndcY];
  }

  async init(engine) {
    this.engine = engine;
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage, T = GPUTextureUsage;
    this.taaUbo = d.createBuffer({ size: 224, usage: U.UNIFORM | U.COPY_DST });
    this.mdUbo = d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    this.linSamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    this._whiteTex = d.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: T.TEXTURE_BINDING | T.COPY_DST });
    d.queue.writeTexture({ texture: this._whiteTex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1]);
    this._whiteView = this._whiteTex.createView();

    this._blackTex = d.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: T.TEXTURE_BINDING | T.COPY_DST });
    d.queue.writeTexture({ texture: this._blackTex }, new Uint8Array([0, 0, 0, 0]), { bytesPerRow: 4 }, [1, 1]);
    this._blackView = this._blackTex.createView();

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };
    this._histFmt = this.r.supportsRG11B10Render ? 'rg11b10ufloat' : 'rgba16float';
    const [mMd, mVel, mRes] = await Promise.all([
      mkMod('taaMeshDepth', SHADER_MESH_DEPTH),
      mkMod('taaVel', SHADER_TAA_VEL),
      mkMod('taaRes', this.r.f16Header() + SHADER_TAA_RESOLVE),
    ]);

    [this.pMeshDepth, this.pVel, this.pResolve, this.pResolveDisplay] = await Promise.all([
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mMd, entryPoint: 'md_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mVel, entryPoint: 'vel_cs' } }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mRes, entryPoint: 'taa_vs' },
        fragment: { module: mRes, entryPoint: 'taa_fs', targets: [{ format: this._histFmt }] },
        primitive: { topology: 'triangle-list' },
      }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mRes, entryPoint: 'taa_vs' },
        fragment: {
          module: mRes,
          entryPoint: 'taa_display_fs',
          targets: [{ format: this._histFmt }, { format: this.r.format }],
        },
        primitive: { topology: 'triangle-list' },
      }),
    ]);

    if (this.r.allocW || this.r.width) {
      this.onResize(this.r.allocW || this.r.width, this.r.allocH || this.r.height, this.r.width, this.r.height);
    }
  }

  onMegaRebuilt() {
    this._velBgCache = null;
  }

  onResize(allocW, allocH, canvasW, canvasH) {
    const outW = canvasW || allocW;
    const outH = canvasH || allocH;
    this.meshDepthTex?.destroy();
    this.velTex?.destroy();
    this._hist?.[0]?.destroy();
    this._hist?.[1]?.destroy();

    const d = this.r.device, T = GPUTextureUsage;
    this.meshDepthTex = d.createTexture({
      size: [allocW, allocH],
      format: 'r32float',
      usage: T.STORAGE_BINDING | T.TEXTURE_BINDING,
    });
    this._meshDepthView = this.meshDepthTex.createView();

    this.velTex = d.createTexture({
      size: [allocW, allocH],
      format: 'rgba16float',
      usage: T.STORAGE_BINDING | T.TEXTURE_BINDING | T.COPY_SRC,
    });
    this._velView = this.velTex.createView();

    const hu = T.RENDER_ATTACHMENT | T.TEXTURE_BINDING | T.COPY_SRC;
    const hf = this._histFmt || 'rgba16float';
    this._hist = [
      d.createTexture({ size: [outW, outH], format: hf, usage: hu }),
      d.createTexture({ size: [outW, outH], format: hf, usage: hu }),
    ];
    this._histViews = [this._hist[0].createView(), this._hist[1].createView()];
    this.outputTex = this._hist[0];
    this._outW = outW;
    this._outH = outH;
    this._ping = 0;
    this.needsReset = true;
    this._lastMdKey = '';
    this._mdBgCache = null;
    this._velBgCache = null;
    this._resBgCache = [null, null];
    this._dispBgCache = [null, null];
  }

  // Mesh-only depth: copied before the opaque plugins add terrain and grass to it
  onBeforeOpaque(enc) {
    if (!this.enabled || !this.meshDepthTex || !this.pMeshDepth) return;
    const r = this.r;
    const rw = r.renderW || 2, rh = r.renderH || 2;
    const mdKey = `${rw}x${rh}`;
    if (this._lastMdKey !== mdKey) {
      this._lastMdKey = mdKey;
      this._mdDims[0] = rw;
      this._mdDims[1] = rh;
      r.device.queue.writeBuffer(this.mdUbo, 0, this._mdDims);
    }
    if (!this._mdBgCache || this._lastMdDepth !== r.depthTex) {
      this._lastMdDepth = r.depthTex;
      this._mdBgCache = r._bg(this.pMeshDepth, 0, [
        [0, r.depthView || r.depthTex.createView()],
        [1, this._meshDepthView],
        [2, this.mdUbo],
      ]);
    }
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pMeshDepth);
    cp.setBindGroup(0, this._mdBgCache);
    cp.dispatchWorkgroups(Math.ceil(rw / 8), Math.ceil(rh / 8), 1);
    cp.end();
  }

  _getVelBg(revealTex) {
    const r = this.r;
    const rev = revealTex || this._whiteTex;
    if (
      this._velBgCache &&
      this._lastRevTex === rev &&
      this._lastDepth === r.depthTex &&
      this._lastInst === r.instanceBuf &&
      this._lastPrevInst === r.prevInstanceBuf
    ) {
      return this._velBgCache;
    }
    this._lastRevTex = rev;
    this._lastDepth = r.depthTex;
    this._lastInst = r.instanceBuf;
    this._lastPrevInst = r.prevInstanceBuf;
    this._velBgCache = r._bg(this.pVel, 0, [
      [0, r.frameUbo],
      [1, this.taaUbo],
      [2, r.depthView || r.depthTex.createView()],
      [3, this._meshDepthView],
      [4, r.visTex.createView()],
      [5, rev === this._whiteTex ? this._whiteView : rev.createView()],
      [6, r.visAndOccBuf],
      [7, r.instanceBuf],
      [8, r.prevInstanceBuf || r.instanceBuf],
      [9, this._velView],
    ]);
    return this._velBgCache;
  }

  _getResolveBg(pipe, cacheArr, ping, aoTex, bloomTex) {
    const ao = aoTex || this._whiteTex;
    const bl = bloomTex || this._blackTex;
    let slot = cacheArr[ping];
    if (slot && slot.ao === ao && slot.bl === bl && slot.hdr === this.r.hdrTex) {
      return slot.bg;
    }
    const bg = this.r._bg(pipe, 0, [
      [0, this.taaUbo],
      [1, this.r.hdrTex.createView()],
      [2, this._velView],
      [3, this._histViews[1 - ping]],
      [4, ao === this._whiteTex ? this._whiteView : ao.createView()],
      [5, bl === this._blackTex ? this._blackView : bl.createView()],
      [6, this.linSamp],
    ]);
    cacheArr[ping] = { ao, bl, hdr: this.r.hdrTex, bg };
    return bg;
  }

  onResolveTAA(enc, _hdrTex, _depthTex, prep, _scene, _camera, swapView = null, timestampQuerySet = null, dt = 0.016) {
    if (!this.velTex || !this._hist) return this.r.hdrTex;
    const r = this.r;
    if (swapView && (this._outW !== r.width || this._outH !== r.height)) {
      this.onResize(r.allocW || r.width, r.allocH || r.height, r.width, r.height);
    }
    const rw = r.renderW || 2, rh = r.renderH || 2;
    const outW = this._outW || r.width, outH = this._outH || r.height;

    const transPlugin = r.plugins.find((p) => p.revealTex);
    const revealTex = transPlugin?.revealTex || null;

    const aoTex = prep?.aoTex || null;
    const bloomTex = prep?.bloomTex || null;
    const aoW = prep?.aoW || Math.max(2, rw >> 1);
    const aoH = prep?.aoH || Math.max(2, rh >> 1);

    const frozenStep = dt <= 1e-5 && this._hasBlurPrev && !this.needsReset;
    if (!frozenStep) {
      this._blurPrevVP.set(r.prevUnjitViewProj);
      this._hasBlurPrev = true;
    }

    const f = this._uboF32, u = this._uboU32;
    f.set(r.unjitViewProj, 0);
    f.set(frozenStep ? this._blurPrevVP : r.prevUnjitViewProj, 16);
    f[32] = rw; f[33] = rh; f[34] = outW; f[35] = outH;
    f[36] = this._curJitUvX; f[37] = this._curJitUvY; f[38] = this.needsReset ? 1 : 0; f[39] = prep ? (prep.tonemap ?? 0) : 1;
    f[40] = this.historyWeight; f[41] = this.skinnedHistoryWeight; f[42] = revealTex ? 1 : 0; f[43] = prep ? (prep.exposure ?? 1) : 1;
    f[44] = aoTex ? (prep.gtao ?? 0) : 0; f[45] = aoTex ? (prep.contactStrength ?? 0) : 0; f[46] = aoW; f[47] = aoH;
    f[48] = bloomTex ? (prep.bloomIntensity ?? 0) : 0; f[49] = prep?.bloomW || aoW; f[50] = prep?.bloomH || aoH; f[51] = this.motionBlur;
    u[52] = r.prevEntityCount || 0; u[53] = this._phase; u[54] = frozenStep ? 1 : 0; u[55] = 0;
    r.device.queue.writeBuffer(this.taaUbo, 0, this._uboBuf);

    // 1. Compute dilated per-pixel motion vectors at internal resolution [rw, rh]
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pVel);
    cp.setBindGroup(0, this._getVelBg(revealTex));
    cp.dispatchWorkgroups(Math.ceil(rw / 8), Math.ceil(rh / 8), 1);
    cp.end();

    // 2. Single-pass MRT resolve: full-canvas linear HDR history + tonemapped display output
    const curIdx = this._ping;
    if (swapView) {
      const rp = enc.beginRenderPass({
        colorAttachments: [
          { view: this._histViews[curIdx], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
          { view: swapView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
        ],
        ...(timestampQuerySet ? { timestampWrites: { querySet: timestampQuerySet, endOfPassWriteIndex: 1 } } : {}),
      });
      rp.setPipeline(this.pResolveDisplay);
      rp.setBindGroup(0, this._getResolveBg(this.pResolveDisplay, this._dispBgCache, curIdx, aoTex, bloomTex));
      rp.draw(3);
      rp.end();
    } else {
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: this._histViews[curIdx], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        ...(timestampQuerySet ? { timestampWrites: { querySet: timestampQuerySet, endOfPassWriteIndex: 1 } } : {}),
      });
      rp.setPipeline(this.pResolve);
      rp.setBindGroup(0, this._getResolveBg(this.pResolve, this._resBgCache, curIdx, aoTex, bloomTex));
      rp.draw(3);
      rp.end();
    }

    this.outputTex = this._hist[curIdx];
    this._ping = 1 - curIdx;
    this.needsReset = false;
    return this.outputTex;
  }

  dispose() {
    this.meshDepthTex?.destroy();
    this.velTex?.destroy();
    this._hist?.[0]?.destroy();
    this._hist?.[1]?.destroy();
    this._whiteTex?.destroy();
    this._blackTex?.destroy();
    this.taaUbo?.destroy();
    this.mdUbo?.destroy();
  }
}
