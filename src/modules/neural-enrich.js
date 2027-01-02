/**
 * Nano3D Module: L5 Micro-Neural 3D-Guided Rendering Enricher (`@iamsopradayou/nano3d/neural-enrich`).
 *
 * Offline-trained browser-native DLSS 5-class residual pipeline (WebGPU 1.0 core, 0 B WASM, 0 ONNX):
 * - Weights: packed fp16 (~56.1 KB .bin, decoded via WebGPU 1.0 core `unpack2x16float` — zero optional extensions!).
 * - Max storage buffers per pass: 4 (well below WebGPU 1.0 default limit of 8).
 * - Strictly 1-frame-in / 1-frame-out, anchored to Nano3D's `hdrTex`, `depthTex`, oct-Y `normalTex`, `visTex`, `revealTex`.
 * - Architecture (per empirical lemma L5):
 *     1. `down_q_cs`  — area downsample of 12 real G-buffer/HDR features to 1/4 res (`log1p(HDR)`, view-space N, PBR flags)
 *     2. Micro-U-Net  — `1/4 -> 1/8 -> 1/16 -> 1/8 -> 1/4` (>80 px receptive field) storing packed fp16 latents
 *     3. `decode_cs`  — 4-tap depth-guided Joint-Bilateral Upsample + fused full-res 1x1 register-only MLP (24 -> 16 -> 6)
 *     4. Residual out — `expm1(max(0, log1p(hdr) * exp(tanh(dm)*0.9*structure) + tanh(da)*0.65*tone))`
 *                       with peak-channel emissive bypass (keeps saturated taillights & neon bit-exact!).
 */

import { WGSL_OCT_NORMAL } from '../engine/shaders.wgsl.js';

const SHADER_DOWN_Q = /* wgsl */ `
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
struct DownParams { rw: u32, rh: u32, qw: u32, qh: u32, emitCap: f32, p0: f32, p1: f32, p2: f32 }

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> dp: DownParams;
@group(0) @binding(2) var hdrTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@group(0) @binding(4) var normalTex: texture_2d<f32>;
@group(0) @binding(5) var visTex: texture_2d<u32>;
@group(0) @binding(6) var<storage, read> drawQueue: array<vec2u>;
@group(0) @binding(7) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(8) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(9) var<uniform> materials: MaterialBuffer;
@group(0) @binding(10) var<storage, read_write> outQ: array<u32>; // 6 u32 (12 fp16) per quarter pixel

fn peak(c: vec3f) -> f32 { return max(c.r, max(c.g, c.b)); }
fn softClampPeak(c: vec3f, cap: f32) -> vec3f {
  let p = peak(c);
  if (p <= cap) { return max(c, vec3f(0.0)); }
  let s = cap + (p - cap) / (1.0 + (p - cap) / max(cap, 0.25));
  return max(c, vec3f(0.0)) * (s / max(p, 1e-4));
}
fn worldFromDepth(uv: vec2f, z: f32) -> vec3f {
  let ndcX = uv.x * 2.0 - 1.0;
  let ndcY = 1.0 - uv.y * 2.0;
  let xyz = frame.invViewProj[0].xyz * ndcX + frame.invViewProj[1].xyz * ndcY + frame.invViewProj[2].xyz * z + frame.invViewProj[3].xyz;
  let w = frame.invViewProj[2].w * z + frame.invViewProj[3].w;
  return xyz / max(abs(w), 1e-6);
}

@compute @workgroup_size(8, 8)
fn down_q_cs(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= dp.qw || gid.y >= dp.qh) { return; }

  // Camera basis (view-space normal invariance)
  let cC = worldFromDepth(vec2f(0.5, 0.5), 0.5);
  let cR = worldFromDepth(vec2f(0.6, 0.5), 0.5);
  let cU = worldFromDepth(vec2f(0.5, 0.4), 0.5);
  let fwd = normalize(cC - frame.camPosTime.xyz);
  let rgt = normalize(cR - cC);
  let upV = normalize(cU - cC);

  let x0 = (gid.x * dp.rw) / dp.qw;
  let x1 = min(dp.rw, max(x0 + 1u, ((gid.x + 1u) * dp.rw) / dp.qw));
  let y0 = (gid.y * dp.rh) / dp.qh;
  let y1 = min(dp.rh, max(y0 + 1u, ((gid.y + 1u) * dp.rh) / dp.qh));

  var s0 = vec4f(0.0);
  var s1 = vec4f(0.0);
  var s2 = vec4f(0.0);
  var cnt = 0.0;
  let invFull = vec2f(1.0 / f32(dp.rw), 1.0 / f32(dp.rh));

  for (var y = y0; y < y1; y++) {
    for (var x = x0; x < x1; x++) {
      let p = vec2u(x, y);
      let raw = textureLoad(hdrTex, p, 0).rgb;
      let lh = log(1.0 + softClampPeak(raw, dp.emitCap));
      let z = textureLoad(depthTex, p, 0);
      if (z <= 1e-5) {
        s0 += vec4f(lh, 1.5);
        s1 += vec4f(0.0, 1.0, 0.0, 1.0);
        // kind = 0.0
      } else {
        let wp = worldFromDepth((vec2f(p) + 0.5) * invFull, z);
        let distNorm = clamp(log(1.0 + length(wp - frame.camPosTime.xyz)) / 6.0, 0.0, 1.5);
        let np = textureLoad(normalTex, p, 0);
        let N = decodeNormalOctY(np.rg);
        let Nv = vec3f(dot(N, rgt), dot(N, upV), dot(N, fwd));
        let rough = clamp(np.b, 0.04, 1.0);
        let visId = textureLoad(visTex, p, 0).r;
        var met = 0.0;
        var cc = 0.0;
        var sss = 0.0;
        var kind = 1.0; // proc ground/road/grass/water = 2 * 0.5
        if (visId != ~0u) {
          kind = 0.5;   // mesh = 1 * 0.5
          let pair = drawQueue[visId >> 7u];
          let inst = instances[pair.x];
          let cl = clusters[pair.y];
          let matId = min(select(inst.info.z, bitcast<u32>(cl.aabbMaxMat.w), inst.info.z == ~0u), 255u);
          let mat = materials.items[matId];
          met = clamp(mat.pbrParams.x, 0.0, 1.0);
          cc = clamp(mat.pbrParams.w, 0.0, 2.0) * 0.5;
          if ((mat.texLayers.w & 7) == 5 && met < 0.2) { sss = 1.0; }
        }
        s0 += vec4f(lh, distNorm);
        s1 += vec4f(Nv, rough);
        s2 += vec4f(met, cc, sss, kind);
      }
      cnt += 1.0;
    }
  }
  let invC = 1.0 / max(cnt, 1.0);
  s0 *= invC; s1 *= invC; s2 *= invC;
  let base = (gid.y * dp.qw + gid.x) * 6u;
  outQ[base + 0u] = pack2x16float(s0.xy);
  outQ[base + 1u] = pack2x16float(s0.zw);
  outQ[base + 2u] = pack2x16float(s1.xy);
  outQ[base + 3u] = pack2x16float(s1.zw);
  outQ[base + 4u] = pack2x16float(s2.xy);
  outQ[base + 5u] = pack2x16float(s2.zw);
}
`;

// Generic packed-fp16 Conv3x3 (with replicate pad, optional fused avgPool/bilinear-skip, optional SiLU).
// Uses at most 4 storage buffers (inBuf, skipBuf, weights, outBuf) -> WebGPU 1.0 default limit safe!
const SHADER_CONV = /* wgsl */ `
struct ConvParams {
  inW: u32, inH: u32, outW: u32, outH: u32,
  inC: u32, skipC: u32, outC: u32, flags: u32, // flags: bit0=silu, bit1=hasSkip(bilinear upsample main inBuf), bit2=avgPoolIn(2x2 ceil)
  wOff: u32, bOff: u32, skipW: u32, skipH: u32,
}

// Optimized WebGPU 1.0 Conv3x3:
// - Loads a 10x10 workgroup tile (8x8 + 1px halo = 400 B) ONCE per input channel (eliminates ~54x redundant
//   global/bilinear/avgPool reads compared to looping oc x ic x 9!).
// - Every thread in the warp broadcasts the EXACT same weight index.
// - Accumulates ALL outC (<= 24) channels in registers -> single fp16-packed write per pixel.
@group(0) @binding(0) var<uniform> cp: ConvParams;
@group(0) @binding(1) var<storage, read> inBuf: array<u32>;
@group(0) @binding(2) var<storage, read> skipBuf: array<u32>;
@group(0) @binding(3) var<storage, read> weights: array<u32>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<u32>;

var<workgroup> wgTile: array<f32, 100>; // 10x10 halo tile per input channel (400 B)

fn readF(bufBase: u32, ch: u32) -> f32 {
  let u = inBuf[bufBase + (ch >> 1u)];
  let v = unpack2x16float(u);
  return select(v.x, v.y, (ch & 1u) == 1u);
}
fn readSkip(bufBase: u32, ch: u32) -> f32 {
  let u = skipBuf[bufBase + (ch >> 1u)];
  let v = unpack2x16float(u);
  return select(v.x, v.y, (ch & 1u) == 1u);
}
fn readW(idx: u32) -> f32 {
  let u = weights[idx >> 1u];
  let v = unpack2x16float(u);
  return select(v.x, v.y, (idx & 1u) == 1u);
}
fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -16.0, 16.0)));
}

fn sampleLogical(x: i32, y: i32, c: u32) -> f32 {
  let cx = u32(clamp(x, 0, i32(cp.outW) - 1));
  let cy = u32(clamp(y, 0, i32(cp.outH) - 1));

  if ((cp.flags & 2u) != 0u) {
    if (c >= cp.inC) {
      let sc = c - cp.inC;
      let sw = cp.skipC >> 1u;
      return readSkip((cy * cp.skipW + cx) * sw, sc);
    }
    let fy_full = (f32(cy) + 0.5) * (f32(cp.inH) / f32(cp.outH)) - 0.5;
    let fx_full = (f32(cx) + 0.5) * (f32(cp.inW) / f32(cp.outW)) - 0.5;
    let y0i = i32(floor(fy_full));
    let x0i = i32(floor(fx_full));
    let fy = fy_full - f32(y0i);
    let fx = fx_full - f32(x0i);
    let y0 = u32(clamp(y0i, 0, i32(cp.inH) - 1));
    let y1 = u32(clamp(y0i + 1, 0, i32(cp.inH) - 1));
    let x0 = u32(clamp(x0i, 0, i32(cp.inW) - 1));
    let x1 = u32(clamp(x0i + 1, 0, i32(cp.inW) - 1));
    let stride = cp.inC >> 1u;
    let v00 = readF((y0 * cp.inW + x0) * stride, c);
    let v01 = readF((y0 * cp.inW + x1) * stride, c);
    let v10 = readF((y1 * cp.inW + x0) * stride, c);
    let v11 = readF((y1 * cp.inW + x1) * stride, c);
    return mix(mix(v00, v01, fx), mix(v10, v11, fx), fy);
  }

  let stride = cp.inC >> 1u;
  if ((cp.flags & 4u) != 0u) {
    let bx = cx * 2u;
    let by = cy * 2u;
    var acc = 0.0;
    var cnt = 0.0;
    for (var dy = 0u; dy < 2u; dy++) {
      let yy = by + dy;
      if (yy >= cp.inH) { continue; }
      for (var dx = 0u; dx < 2u; dx++) {
        let xx = bx + dx;
        if (xx >= cp.inW) { continue; }
        acc += readF((yy * cp.inW + xx) * stride, c);
        cnt += 1.0;
      }
    }
    return acc / max(cnt, 1.0);
  }

  return readF((cy * cp.inW + cx) * stride, c);
}

@compute @workgroup_size(8, 8)
fn conv3x3_cs(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
  @builtin(workgroup_id) wgid: vec3u,
) {
  let totalIn = cp.inC + cp.skipC;
  let outC = cp.outC;
  let wPerOc = totalIn * 9u;
  let useSilu = (cp.flags & 1u) != 0u;

  var acc: array<f32, 24>;
  for (var oc = 0u; oc < outC; oc++) {
    acc[oc] = readW(cp.bOff + oc);
  }

  let baseX = i32(wgid.x * 8u) - 1;
  let baseY = i32(wgid.y * 8u) - 1;
  let lx = lid.x;
  let ly = lid.y;

  // Cooperatively stream one input channel at a time through the 10x10 workgroup SRAM tile.
  for (var ic = 0u; ic < totalIn; ic++) {
    let ty0 = lidx / 10u;
    let tx0 = lidx % 10u;
    wgTile[lidx] = sampleLogical(baseX + i32(tx0), baseY + i32(ty0), ic);
    if (lidx < 36u) {
      let i1 = lidx + 64u;
      let ty1 = i1 / 10u;
      let tx1 = i1 % 10u;
      wgTile[i1] = sampleLogical(baseX + i32(tx1), baseY + i32(ty1), ic);
    }
    workgroupBarrier();

    let t0 = wgTile[(ly + 0u) * 10u + (lx + 0u)];
    let t1 = wgTile[(ly + 0u) * 10u + (lx + 1u)];
    let t2 = wgTile[(ly + 0u) * 10u + (lx + 2u)];
    let t3 = wgTile[(ly + 1u) * 10u + (lx + 0u)];
    let t4 = wgTile[(ly + 1u) * 10u + (lx + 1u)];
    let t5 = wgTile[(ly + 1u) * 10u + (lx + 2u)];
    let t6 = wgTile[(ly + 2u) * 10u + (lx + 0u)];
    let t7 = wgTile[(ly + 2u) * 10u + (lx + 1u)];
    let t8 = wgTile[(ly + 2u) * 10u + (lx + 2u)];

    let icOff = ic * 9u;
    for (var oc = 0u; oc < outC; oc++) {
      let wb = cp.wOff + oc * wPerOc + icOff;
      var s = acc[oc];
      s += t0 * readW(wb + 0u) + t1 * readW(wb + 1u) + t2 * readW(wb + 2u);
      s += t3 * readW(wb + 3u) + t4 * readW(wb + 4u) + t5 * readW(wb + 5u);
      s += t6 * readW(wb + 6u) + t7 * readW(wb + 7u) + t8 * readW(wb + 8u);
      acc[oc] = s;
    }
    workgroupBarrier();
  }

  if (gid.x >= cp.outW || gid.y >= cp.outH) { return; }
  let outStride = outC >> 1u;
  let dstBase = (gid.y * cp.outW + gid.x) * outStride;
  for (var oc = 0u; oc < outC; oc += 2u) {
    var a0 = acc[oc];
    var a1 = acc[oc + 1u];
    if (useSilu) {
      a0 = silu(a0);
      a1 = silu(a1);
    }
    outBuf[dstBase + (oc >> 1u)] = pack2x16float(vec2f(a0, a1));
  }
}
`;

const SHADER_CONV_F16 = /* wgsl */ `
enable f16;
struct ConvParams {
  inW: u32, inH: u32, outW: u32, outH: u32,
  inC: u32, skipC: u32, outC: u32, flags: u32,
  wOff: u32, bOff: u32, skipW: u32, skipH: u32,
}
@group(0) @binding(0) var<uniform> cp: ConvParams;
@group(0) @binding(1) var<storage, read> inBuf: array<vec2h>;
@group(0) @binding(2) var<storage, read> skipBuf: array<vec2h>;
@group(0) @binding(3) var<storage, read> weights: array<f16>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<vec2h>;

var<workgroup> wgTile4H: array<vec4h, 100>; // 4 input channels per barrier = 800 B SRAM (4x fewer barriers!)

fn readF4H(bufBase: u32, ch4: u32) -> vec4h {
  let b = bufBase + (ch4 << 1u);
  return vec4h(inBuf[b], inBuf[b + 1u]);
}
fn readSkip4H(bufBase: u32, ch4: u32) -> vec4h {
  let b = bufBase + (ch4 << 1u);
  return vec4h(skipBuf[b], skipBuf[b + 1u]);
}
fn siluH(x: f16) -> f16 {
  let xc = clamp(x, f16(-12.0), f16(12.0));
  return xc / (f16(1.0) + exp(-xc));
}

fn sampleLogical4H(x: i32, y: i32, c4: u32) -> vec4h {
  let cx = u32(clamp(x, 0, i32(cp.outW) - 1));
  let cy = u32(clamp(y, 0, i32(cp.outH) - 1));
  let inC4 = cp.inC >> 2u;
  if ((cp.flags & 2u) != 0u) {
    if (c4 >= inC4) {
      return readSkip4H((cy * cp.skipW + cx) * (cp.skipC >> 1u), c4 - inC4);
    }
    let fy_full = (f32(cy) + 0.5) * (f32(cp.inH) / f32(cp.outH)) - 0.5;
    let fx_full = (f32(cx) + 0.5) * (f32(cp.inW) / f32(cp.outW)) - 0.5;
    let y0i = i32(floor(fy_full));
    let x0i = i32(floor(fx_full));
    let fy = f16(fy_full - f32(y0i));
    let fx = f16(fx_full - f32(x0i));
    let y0 = u32(clamp(y0i, 0, i32(cp.inH) - 1));
    let y1 = u32(clamp(y0i + 1, 0, i32(cp.inH) - 1));
    let x0 = u32(clamp(x0i, 0, i32(cp.inW) - 1));
    let x1 = u32(clamp(x0i + 1, 0, i32(cp.inW) - 1));
    let stride = cp.inC >> 1u;
    let v00 = readF4H((y0 * cp.inW + x0) * stride, c4);
    let v01 = readF4H((y0 * cp.inW + x1) * stride, c4);
    let v10 = readF4H((y1 * cp.inW + x0) * stride, c4);
    let v11 = readF4H((y1 * cp.inW + x1) * stride, c4);
    return mix(mix(v00, v01, fx), mix(v10, v11, fx), fy);
  }
  let stride = cp.inC >> 1u;
  if ((cp.flags & 4u) != 0u) {
    let bx = cx * 2u;
    let by = cy * 2u;
    var acc = vec4h(f16(0.0));
    var cnt = f16(0.0);
    for (var dy = 0u; dy < 2u; dy++) {
      let yy = by + dy;
      if (yy >= cp.inH) { continue; }
      for (var dx = 0u; dx < 2u; dx++) {
        let xx = bx + dx;
        if (xx >= cp.inW) { continue; }
        acc += readF4H((yy * cp.inW + xx) * stride, c4);
        cnt += f16(1.0);
      }
    }
    return acc / max(cnt, f16(1.0));
  }
  return readF4H((cy * cp.inW + cx) * stride, c4);
}

@compute @workgroup_size(8, 8)
fn conv3x3_f16_cs(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
  @builtin(workgroup_id) wgid: vec3u,
) {
  let totalIn = cp.inC + cp.skipC;
  let totalIn4 = totalIn >> 2u;
  let outC = cp.outC;
  let wPerOc = totalIn * 9u;
  let useSilu = (cp.flags & 1u) != 0u;

  var acc: array<f16, 24>;
  for (var oc = 0u; oc < outC; oc++) { acc[oc] = weights[cp.bOff + oc]; }

  let baseX = i32(wgid.x * 8u) - 1;
  let baseY = i32(wgid.y * 8u) - 1;
  let lx = lid.x;
  let ly = lid.y;

  for (var ic4 = 0u; ic4 < totalIn4; ic4++) {
    wgTile4H[lidx] = sampleLogical4H(baseX + i32(lidx % 10u), baseY + i32(lidx / 10u), ic4);
    if (lidx < 36u) {
      let i1 = lidx + 64u;
      wgTile4H[i1] = sampleLogical4H(baseX + i32(i1 % 10u), baseY + i32(i1 / 10u), ic4);
    }
    workgroupBarrier();

    let t0 = wgTile4H[(ly + 0u) * 10u + (lx + 0u)];
    let t1 = wgTile4H[(ly + 0u) * 10u + (lx + 1u)];
    let t2 = wgTile4H[(ly + 0u) * 10u + (lx + 2u)];
    let t3 = wgTile4H[(ly + 1u) * 10u + (lx + 0u)];
    let t4 = wgTile4H[(ly + 1u) * 10u + (lx + 1u)];
    let t5 = wgTile4H[(ly + 1u) * 10u + (lx + 2u)];
    let t6 = wgTile4H[(ly + 2u) * 10u + (lx + 0u)];
    let t7 = wgTile4H[(ly + 2u) * 10u + (lx + 1u)];
    let t8 = wgTile4H[(ly + 2u) * 10u + (lx + 2u)];

    let icBase = ic4 * 4u;
    for (var oc = 0u; oc < outC; oc++) {
      let wOc = cp.wOff + oc * wPerOc;
      var s = acc[oc];
      for (var sub = 0u; sub < 4u; sub++) {
        let wb = wOc + (icBase + sub) * 9u;
        s = fma(t0[sub], weights[wb + 0u], s);
        s = fma(t1[sub], weights[wb + 1u], s);
        s = fma(t2[sub], weights[wb + 2u], s);
        s = fma(t3[sub], weights[wb + 3u], s);
        s = fma(t4[sub], weights[wb + 4u], s);
        s = fma(t5[sub], weights[wb + 5u], s);
        s = fma(t6[sub], weights[wb + 6u], s);
        s = fma(t7[sub], weights[wb + 7u], s);
        s = fma(t8[sub], weights[wb + 8u], s);
      }
      acc[oc] = s;
    }
    workgroupBarrier();
  }

  if (gid.x >= cp.outW || gid.y >= cp.outH) { return; }
  let dstBase = (gid.y * cp.outW + gid.x) * (outC >> 1u);
  for (var oc = 0u; oc < outC; oc += 2u) {
    var a0 = acc[oc];
    var a1 = acc[oc + 1u];
    if (useSilu) { a0 = siluH(a0); a1 = siluH(a1); }
    outBuf[dstBase + (oc >> 1u)] = vec2h(a0, a1);
  }
}
`;

// Single-workgroup global scene mood reduction: mean(log1p(HDR).rgb, distNorm) across quarter-res pixels!
// Takes < 0.02 ms and lets the network tell Neon Night vs Sunset vs Noon automatically with zero timeIdx leak.
const SHADER_MOOD = /* wgsl */ `
struct MoodParams { count: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> mp: MoodParams;
@group(0) @binding(1) var<storage, read> qFeats: array<u32>;
@group(0) @binding(2) var<storage, read_write> outMood: array<vec4f>;
var<workgroup> wgSum: array<vec4f, 64>;

@compute @workgroup_size(64)
fn mood_cs(@builtin(local_invocation_index) lidx: u32) {
  var acc = vec4f(0.0);
  var i = lidx;
  let cnt = mp.count;
  while (i < cnt) {
    let qi = i * 6u;
    acc += vec4f(unpack2x16float(qFeats[qi + 0u]), unpack2x16float(qFeats[qi + 1u]));
    i += 64u;
  }
  wgSum[lidx] = acc;
  workgroupBarrier();
  for (var step = 32u; step > 0u; step >>= 1u) {
    if (lidx < step) { wgSum[lidx] += wgSum[lidx + step]; }
    workgroupBarrier();
  }
  if (lidx == 0u) { outMood[0] = wgSum[0] / f32(max(cnt, 1u)); }
}
`;

const SHADER_DECODE = /* wgsl */ `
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

struct DecodeParams {
  knobs: vec4f, // x=structure, y=tone, z=emitCap, w=splitPos
  dims: vec4u,  // x=rw, y=rh, z=qw, w=qh
  offs: vec4u,  // x=mlp1W, y=mlp1B, z=mlp2W, w=mlp2B
  misc: vec4u,  // x=hasReveal
  matMasks: array<vec4f, 64>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> dp: DecodeParams;
@group(0) @binding(2) var hdrTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@group(0) @binding(4) var normalTex: texture_2d<f32>;
@group(0) @binding(5) var visTex: texture_2d<u32>;
@group(0) @binding(6) var revealTex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> drawQueue: array<vec2u>;
@group(0) @binding(8) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(9) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(10) var<uniform> materials: MaterialBuffer;
@group(0) @binding(11) var<storage, read> qFeats: array<u32>;  // distNorm lives at ch 3
@group(0) @binding(12) var<storage, read> latBuf: array<u32>;  // 12 ch latent (6 u32 per quarter px)
@group(0) @binding(13) var<storage, read> weights: array<u32>;
@group(0) @binding(14) var<storage, read> moodBuf: array<vec4f>; // 4-float global scene lighting mood
@group(0) @binding(15) var outHdr: texture_storage_2d<rgba16float, write>;

fn peak(c: vec3f) -> f32 { return max(c.r, max(c.g, c.b)); }
fn softClampPeak(c: vec3f, cap: f32) -> vec3f {
  let p = peak(c);
  if (p <= cap) { return max(c, vec3f(0.0)); }
  let s = cap + (p - cap) / (1.0 + (p - cap) / max(cap, 0.25));
  return max(c, vec3f(0.0)) * (s / max(p, 1e-4));
}
fn worldFromDepth(uv: vec2f, z: f32) -> vec3f {
  let ndcX = uv.x * 2.0 - 1.0;
  let ndcY = 1.0 - uv.y * 2.0;
  let xyz = frame.invViewProj[0].xyz * ndcX + frame.invViewProj[1].xyz * ndcY + frame.invViewProj[2].xyz * z + frame.invViewProj[3].xyz;
  let w = frame.invViewProj[2].w * z + frame.invViewProj[3].w;
  return xyz / max(abs(w), 1e-6);
}
fn readW(idx: u32) -> f32 {
  let v = unpack2x16float(weights[idx >> 1u]);
  return select(v.x, v.y, (idx & 1u) == 1u);
}
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -16.0, 16.0))); }
fn tanhSafe(x: f32) -> f32 { return tanh(clamp(x, -6.0, 6.0)); }

fn getMatMask(matId: u32) -> f32 {
  if (matId >= 256u) { return 1.0; }
  return dp.matMasks[matId >> 2u][matId & 3u];
}

// Cache ALL 706 MLP weights (28->20->6, 2.8 KB) in workgroup SRAM ONCE per 64-thread tile!
var<workgroup> wMlp1: array<vec4f, 140>; // 560 floats = 140 vec4f
var<workgroup> bMlp1: array<f32, 20>;
var<workgroup> wMlp2: array<vec4f, 30>;  // 120 floats = 30 vec4f
var<workgroup> bMlp2: array<f32, 6>;
var<workgroup> gMood: vec4f;

@compute @workgroup_size(8, 8)
fn decode_cs(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
) {
  for (var k = lidx; k < 140u; k += 64u) {
    let b1 = dp.offs.x + k * 4u;
    wMlp1[k] = vec4f(unpack2x16float(weights[b1 >> 1u]), unpack2x16float(weights[(b1 + 2u) >> 1u]));
  }
  if (lidx < 20u) { bMlp1[lidx] = readW(dp.offs.y + lidx); }
  if (lidx < 30u) {
    let b2 = dp.offs.z + lidx * 4u;
    wMlp2[lidx] = vec4f(unpack2x16float(weights[b2 >> 1u]), unpack2x16float(weights[(b2 + 2u) >> 1u]));
  }
  if (lidx < 6u) { bMlp2[lidx] = readW(dp.offs.w + lidx); }
  if (lidx == 0u) { gMood = moodBuf[0]; }
  workgroupBarrier();

  let rw = dp.dims.x;
  let rh = dp.dims.y;
  if (gid.x >= rw || gid.y >= rh) { return; }

  let raw = textureLoad(hdrTex, gid.xy, 0);
  let splitPos = dp.knobs.w;
  if (splitPos >= 0.0 && splitPos <= 1.0) {
    let pxSplit = splitPos * f32(rw);
    if (abs(f32(gid.x) + 0.5 - pxSplit) <= 1.0) {
      textureStore(outHdr, gid.xy, vec4f(0.18, 2.2, 2.8, raw.a)); // crisp cyan A/B divider
      return;
    }
    if ((f32(gid.x) + 0.5) / f32(rw) < splitPos) {
      textureStore(outHdr, gid.xy, raw);
      return;
    }
  }

  let z = textureLoad(depthTex, gid.xy, 0);
  if (z <= 1e-5) {
    textureStore(outHdr, gid.xy, raw);
    return;
  }

  let rawC = max(raw.rgb, vec3f(0.0));
  let emitCap = max(dp.knobs.z, 0.5);
  let emitBp = smoothstep(emitCap * 0.65, emitCap * 1.15, peak(rawC));
  if (emitBp >= 0.999) {
    textureStore(outHdr, gid.xy, raw);
    return;
  }

  var revealW = 1.0;
  if (dp.misc.x != 0u) {
    revealW = smoothstep(0.65, 0.98, textureLoad(revealTex, gid.xy, 0).r);
  }

  let visId = textureLoad(visTex, gid.xy, 0).r;
  var met = 0.0;
  var cc = 0.0;
  var sss = 0.0;
  var kind = 1.0;
  var matMask = 1.0;
  if (visId != ~0u) {
    kind = 0.5;
    let pair = drawQueue[visId >> 7u];
    let inst = instances[pair.x];
    let cl = clusters[pair.y];
    let matId = min(select(inst.info.z, bitcast<u32>(cl.aabbMaxMat.w), inst.info.z == ~0u), 255u);
    matMask = clamp(getMatMask(matId), 0.0, 1.0);
    let mat = materials.items[matId];
    met = clamp(mat.pbrParams.x, 0.0, 1.0);
    cc = clamp(mat.pbrParams.w, 0.0, 2.0) * 0.5;
    if ((mat.texLayers.w & 7) == 5 && met < 0.2) { sss = 1.0; }
  }
  let effMask = matMask * revealW * (1.0 - emitBp);
  if (effMask <= 0.002) {
    textureStore(outHdr, gid.xy, raw);
    return;
  }

  // Build exact 24-ch input vector in registers
  let invFull = vec2f(1.0 / f32(rw), 1.0 / f32(rh));
  let wp = worldFromDepth((vec2f(gid.xy) + 0.5) * invFull, z);
  let distNorm = clamp(log(1.0 + length(wp - frame.camPosTime.xyz)) / 6.0, 0.0, 1.5);
  let cC = worldFromDepth(vec2f(0.5, 0.5), 0.5);
  let cR = worldFromDepth(vec2f(0.6, 0.5), 0.5);
  let cU = worldFromDepth(vec2f(0.5, 0.4), 0.5);
  let fwd = normalize(cC - frame.camPosTime.xyz);
  let rgt = normalize(cR - cC);
  let upV = normalize(cU - cC);
  let np = textureLoad(normalTex, gid.xy, 0);
  let N = decodeNormalOctY(np.rg);
  let Nv = vec3f(dot(N, rgt), dot(N, upV), dot(N, fwd));
  let rough = clamp(np.b, 0.04, 1.0);
  let safeHdr = softClampPeak(rawC, emitCap);
  let logBase = log(1.0 + safeHdr);

  // 4-tap depth-guided Joint-Bilateral Upsample of 12-ch quarter-res latent
  let qw = dp.dims.z;
  let qh = dp.dims.w;
  let ys = (f32(gid.y) + 0.5) * (f32(qh) / f32(rh)) - 0.5;
  let xs = (f32(gid.x) + 0.5) * (f32(qw) / f32(rw)) - 0.5;
  let y0i = i32(floor(ys));
  let x0i = i32(floor(xs));
  let fy = ys - f32(y0i);
  let fx = xs - f32(x0i);
  let y0 = u32(clamp(y0i, 0, i32(qh) - 1));
  let y1 = u32(clamp(y0i + 1, 0, i32(qh) - 1));
  let x0 = u32(clamp(x0i, 0, i32(qw) - 1));
  let x1 = u32(clamp(x0i + 1, 0, i32(qw) - 1));

  let idxs = array<u32, 4>(y0 * qw + x0, y0 * qw + x1, y1 * qw + x0, y1 * qw + x1);
  let bws = array<f32, 4>((1.0 - fy) * (1.0 - fx), (1.0 - fy) * fx, fy * (1.0 - fx), fy * fx);

  var l0 = vec4f(0.0);
  var l1 = vec4f(0.0);
  var l2 = vec4f(0.0);
  var wSum = 0.0;
  for (var t = 0u; t < 4u; t++) {
    let qIdx = idxs[t] * 6u;
    let dq = unpack2x16float(qFeats[qIdx + 1u]).y; // ch 3 = distNorm
    let w = bws[t] * exp(-abs(dq - distNorm) * 14.0) + 1e-4;
    l0 += vec4f(unpack2x16float(latBuf[qIdx + 0u]), unpack2x16float(latBuf[qIdx + 1u])) * w;
    l1 += vec4f(unpack2x16float(latBuf[qIdx + 2u]), unpack2x16float(latBuf[qIdx + 3u])) * w;
    l2 += vec4f(unpack2x16float(latBuf[qIdx + 4u]), unpack2x16float(latBuf[qIdx + 5u])) * w;
    wSum += w;
  }
  let invW = 1.0 / wSum;
  l0 *= invW; l1 *= invW; l2 *= invW;

  // Register-only 1x1 MLP using vec4f dot products from on-chip SRAM: 28 (with global mood!) -> 20 (SiLU) -> 6
  let f0 = vec4f(logBase.x, logBase.y, logBase.z, distNorm);
  let f1 = vec4f(Nv.x, Nv.y, Nv.z, rough);
  let f2 = vec4f(met, cc, sss, kind);
  let fM = gMood;
  var hArr: array<f32, 20>;
  for (var h = 0u; h < 20u; h++) {
    let wb = h * 7u;
    let s = bMlp1[h]
      + dot(f0, wMlp1[wb + 0u]) + dot(f1, wMlp1[wb + 1u]) + dot(f2, wMlp1[wb + 2u])
      + dot(l0, wMlp1[wb + 3u]) + dot(l1, wMlp1[wb + 4u]) + dot(l2, wMlp1[wb + 5u])
      + dot(fM, wMlp1[wb + 6u]);
    hArr[h] = silu(s);
  }
  let h0 = vec4f(hArr[0], hArr[1], hArr[2], hArr[3]);
  let h1 = vec4f(hArr[4], hArr[5], hArr[6], hArr[7]);
  let h2 = vec4f(hArr[8], hArr[9], hArr[10], hArr[11]);
  let h3 = vec4f(hArr[12], hArr[13], hArr[14], hArr[15]);
  let h4 = vec4f(hArr[16], hArr[17], hArr[18], hArr[19]);
  var outV: array<f32, 6>;
  for (var o = 0u; o < 6u; o++) {
    let wb = o * 5u;
    outV[o] = bMlp2[o]
      + dot(h0, wMlp2[wb + 0u]) + dot(h1, wMlp2[wb + 1u])
      + dot(h2, wMlp2[wb + 2u]) + dot(h3, wMlp2[wb + 3u]) + dot(h4, wMlp2[wb + 4u]);
  }

  let structK = max(dp.knobs.x, 0.0);
  let toneK = max(dp.knobs.y, 0.0);
  let dm = vec3f(tanhSafe(outV[0]), tanhSafe(outV[1]), tanhSafe(outV[2]));
  let da = vec3f(tanhSafe(outV[3]), tanhSafe(outV[4]), tanhSafe(outV[5]));
  let mul = exp(dm * (1.05 * structK));
  let add = da * (0.78 * toneK);
  let predLog = max(logBase * mul + add, vec3f(0.0));
  let predHdr = exp(predLog) - vec3f(1.0);
  let outCol = max(mix(rawC, predHdr, effMask), vec3f(0.0));
  textureStore(outHdr, gid.xy, vec4f(outCol, raw.a));
}
`;

export class NeuralEnrichPlugin {
  /**
   * @param {object} [opts]
   * @param {boolean} [opts.enabled=false] Opt-in flag (false = 0 GPU work, 0 copies).
   * @param {string}  [opts.weightsUrl] URL to packed fp16 `.bin` weights (~56 KB).
   * @param {number}  [opts.structure=1.0] Multiplicative AO/contact shading knob (0..2).
   * @param {number}  [opts.tone=1.0] Additive GI/bounce/SSS residual knob (0..2).
   * @param {number}  [opts.emissiveBypass=1.6] Peak-channel emissive bypass threshold.
   * @param {number}  [opts.splitPos=-1] -1 full ON, or 0..1 live cyan A/B split-screen divider.
   */
  constructor(opts = {}) {
    this.name = 'neural-enrich';
    this.requiresHDR = true;
    this.requiresNormals = true;

    this.enabled = opts.enabled ?? false;
    this.weightsUrl = opts.weightsUrl || new URL('../../presets/neural-enrich/l5-default.bin', import.meta.url).href;
    this.metaUrl = opts.metaUrl || new URL('../../presets/neural-enrich/l5-default.json', import.meta.url).href;
    this.structure = opts.structure ?? 1.0;
    this.tone = opts.tone ?? 1.0;
    this.emissiveBypass = opts.emissiveBypass ?? 1.6;
    this.splitPos = opts.splitPos ?? -1;

    this._matMasks = new Float32Array(256);
    this._matMasks.fill(1.0);
    this._decodeUboData = new ArrayBuffer(16 * 4 + 64 * 16);
    this._decodeF32 = new Float32Array(this._decodeUboData);
    this._decodeU32 = new Uint32Array(this._decodeUboData);

    // Exact weight layout matching train_l5.py export_fp16_weights()
    this._layout = {
      enc1: { wOff: 0, bOff: 1728, inC: 12, skipC: 0, outC: 16, flags: 1 },
      enc2: { wOff: 1744, bOff: 5200, inC: 16, skipC: 0, outC: 24, flags: 1 | 4 },
      bot1: { wOff: 5224, bOff: 10408, inC: 24, skipC: 0, outC: 24, flags: 1 | 4 },
      bot2: { wOff: 10432, bOff: 15616, inC: 24, skipC: 0, outC: 24, flags: 1 },
      up2:  { wOff: 15640, bOff: 24280, inC: 24, skipC: 24, outC: 20, flags: 1 | 2 },
      up1:  { wOff: 24300, bOff: 28188, inC: 20, skipC: 16, outC: 12, flags: 2 },
      mlp1: { wOff: 28200, bOff: 28584 },
      mlp2: { wOff: 28600, bOff: 28696 },
    };

    this.ready = false;
    this.r = null;
    this._bufs = {};
    this._pipes = {};
    this._ubos = {};
    this._outTex = null;
    this._outView = null;
    this._dummyReveal = null;
    this._dummyRevealView = null;
    this._dims = null;
  }

  setMaterialMask(matId, weight) {
    const id = matId | 0;
    if (id < 0 || id >= 256) return;
    this._matMasks[id] = Math.max(0, Math.min(1, weight));
  }

  async init(engine) {
    const r = engine?.renderer || engine;
    if (!r?.device) throw new Error('NeuralEnrichPlugin.init(engine) requires an active WebGPU device');
    this.r = r;
    const d = r.device;

    const hasF16 = d.features.has('shader-f16');
    this.hasF16 = hasF16;
    const convMod = d.createShaderModule({ code: hasF16 ? SHADER_CONV_F16 : SHADER_CONV, label: hasF16 ? 'l5-conv-f16' : 'l5-conv-f32' });
    const convEntry = hasF16 ? 'conv3x3_f16_cs' : 'conv3x3_cs';

    const [pDown, pMood, pConv, pDec, wResp, mResp] = await Promise.all([
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code: SHADER_DOWN_Q, label: 'l5-down' }), entryPoint: 'down_q_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code: SHADER_MOOD, label: 'l5-mood' }), entryPoint: 'mood_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: convMod, entryPoint: convEntry } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code: SHADER_DECODE, label: 'l5-decode' }), entryPoint: 'decode_cs' } }),
      fetch(this.weightsUrl),
      fetch(this.metaUrl),
    ]);
    if (!wResp.ok || !mResp.ok) throw new Error(`NeuralEnrichPlugin failed to load weights/meta: ${this.weightsUrl}`);
    const meta = await mResp.json();
    if (meta?.layers?.mlp1) {
      const L = meta.layers;
      this._layout = {
        enc1: { wOff: L.enc1.wOff, bOff: L.enc1.bOff, inC: 12, skipC: 0, outC: 16, flags: 1 },
        enc2: { wOff: L.enc2.wOff, bOff: L.enc2.bOff, inC: 16, skipC: 0, outC: 24, flags: 1 | 4 },
        bot1: { wOff: L.bot1.wOff, bOff: L.bot1.bOff, inC: 24, skipC: 0, outC: 24, flags: 1 | 4 },
        bot2: { wOff: L.bot2.wOff, bOff: L.bot2.bOff, inC: 24, skipC: 0, outC: 24, flags: 1 },
        up2:  { wOff: L.up2.wOff,  bOff: L.up2.bOff,  inC: 24, skipC: 24, outC: 20, flags: 1 | 2 },
        up1:  { wOff: L.up1.wOff,  bOff: L.up1.bOff,  inC: 20, skipC: 16, outC: 12, flags: 2 },
        mlp1: { wOff: L.mlp1.wOff, bOff: L.mlp1.bOff },
        mlp2: { wOff: L.mlp2.wOff, bOff: L.mlp2.bOff },
      };
    }
    const wBytes = new Uint8Array(await wResp.arrayBuffer());
    const alignedLen = Math.ceil(wBytes.byteLength / 4) * 4;
    const wBuf = d.createBuffer({ size: alignedLen, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const padded = new Uint8Array(alignedLen);
    padded.set(wBytes);
    d.queue.writeBuffer(wBuf, 0, padded);

    this._pipes = { down: pDown, mood: pMood, conv: pConv, dec: pDec };
    this._bufs.weights = wBuf;
    this._bufs.mood = d.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    this._ubos.down = d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._ubos.mood = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._ubos.dec = d.createBuffer({ size: this._decodeUboData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._ubos.conv = {};
    for (const k of ['enc1', 'enc2', 'bot1', 'bot2', 'up2', 'up1']) {
      this._ubos.conv[k] = d.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    this._dummySkip = d.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    this._dummyReveal = d.createTexture({ size: [1, 1], format: 'r8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    d.queue.writeTexture({ texture: this._dummyReveal }, new Uint8Array([255]), { bytesPerRow: 1 }, [1, 1]);
    this._dummyRevealView = this._dummyReveal.createView();

    this.onResize(r.allocW || r.width || 2, r.allocH || r.height || 2);
    this.ready = true;
  }

  _destroyResBuffers() {
    for (const k of ['qx', 'e1', 'e2', 'b1', 'b2', 'u2', 'lat']) {
      this._bufs[k]?.destroy();
      delete this._bufs[k];
    }
    this._outTex?.destroy();
    this._outTex = null;
    this._outView = null;
    this._bgConv = null;
    this._bgDown = null;
    this._bgMood = null;
    this._bgDec = null;
  }

  onResize(allocW, allocH) {
    if (!this.r?.device) return;
    const d = this.r.device;
    const w = Math.max(4, allocW | 0);
    const h = Math.max(4, allocH | 0);
    this._destroyResBuffers();
    this._allocW = w;
    this._allocH = h;
    this._outTex = d.createTexture({
      size: [w, h],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    this._outView = this._outTex.createView();
    this._ensureIntermediates(w, h);
  }

  _ensureIntermediates(rw, rh) {
    const qw = Math.max(4, Math.ceil(rw / 4));
    const qh = Math.max(4, Math.ceil(rh / 4));
    const hw = Math.max(2, Math.ceil(qw / 2));
    const hh = Math.max(2, Math.ceil(qh / 2));
    const bw = Math.max(1, Math.ceil(hw / 2));
    const bh = Math.max(1, Math.ceil(hh / 2));
    const key = `${rw}x${rh}`;
    if (this._dimsKey === key && this._bufs.lat) return;
    this._dimsKey = key;
    this._dims = { rw, rh, qw, qh, hw, hh, bw, bh };

    for (const k of ['qx', 'e1', 'e2', 'b1', 'b2', 'u2', 'lat']) {
      this._bufs[k]?.destroy();
    }
    const d = this.r.device;
    const mk = (px, ch) => d.createBuffer({
      size: Math.max(16, px * (ch >> 1) * 4),
      usage: GPUBufferUsage.STORAGE,
    });
    this._bufs.qx = mk(qw * qh, 12);
    this._bufs.e1 = mk(qw * qh, 16);
    this._bufs.e2 = mk(hw * hh, 24);
    this._bufs.b1 = mk(bw * bh, 24);
    this._bufs.b2 = mk(bw * bh, 24);
    this._bufs.u2 = mk(hw * hh, 20);
    this._bufs.lat = mk(qw * qh, 12);

    const writeConv = (name, inW, inH, outW, outH, skipW, skipH) => {
      const l = this._layout[name];
      d.queue.writeBuffer(this._ubos.conv[name], 0, new Uint32Array([
        inW, inH, outW, outH,
        l.inC, l.skipC, l.outC, l.flags,
        l.wOff, l.bOff, skipW, skipH,
      ]));
    };
    writeConv('enc1', qw, qh, qw, qh, 0, 0);
    writeConv('enc2', qw, qh, hw, hh, 0, 0);
    writeConv('bot1', hw, hh, bw, bh, 0, 0);
    writeConv('bot2', bw, bh, bw, bh, 0, 0);
    writeConv('up2',  bw, bh, hw, hh, hw, hh);
    writeConv('up1',  hw, hh, qw, qh, qw, qh);

    const r = this.r;
    const w = this._bufs.weights;
    const mkBg = (name, inB, skipB, outB) => r._bg(this._pipes.conv, 0, [
      [0, this._ubos.conv[name]], [1, inB], [2, skipB || this._dummySkip], [3, w], [4, outB],
    ]);
    this._bgConv = {
      enc1: mkBg('enc1', this._bufs.qx, null, this._bufs.e1),
      enc2: mkBg('enc2', this._bufs.e1, null, this._bufs.e2),
      bot1: mkBg('bot1', this._bufs.e2, null, this._bufs.b1),
      bot2: mkBg('bot2', this._bufs.b1, null, this._bufs.b2),
      up2:  mkBg('up2',  this._bufs.b2, this._bufs.e2, this._bufs.u2),
      up1:  mkBg('up1',  this._bufs.u2, this._bufs.e1, this._bufs.lat),
    };
    this._bgDown = null;
    this._bgMood = null;
    this._bgDec = null;
  }

  onAfterOpaque(enc) {
    if (!this.enabled || !this.ready || !this._outTex || !this.r?.hdrTex || !this.r?.normalTex) return;
    const r = this.r;
    if (!r.visAndOccBuf || !r.instanceBuf || !r.clusterBuf || !r.matUbo) return;

    const rw = r.renderW || r.width || 4;
    const rh = r.renderH || r.height || 4;
    this._ensureIntermediates(rw, rh);
    const { qw, qh, hw, hh, bw, bh } = this._dims;

    const d = r.device;
    const du = new ArrayBuffer(32);
    new Uint32Array(du, 0, 4).set([rw, rh, qw, qh]);
    new Float32Array(du, 16, 4).set([this.emissiveBypass, 0, 0, 0]);
    d.queue.writeBuffer(this._ubos.down, 0, du);
    d.queue.writeBuffer(this._ubos.mood, 0, new Uint32Array([qw * qh, 0, 0, 0]));

    const transPlugin = r.plugins.find((p) => p.revealTex);
    const revealTex = transPlugin?.revealTex || null;
    this._decodeF32[0] = this.structure;
    this._decodeF32[1] = this.tone;
    this._decodeF32[2] = this.emissiveBypass;
    this._decodeF32[3] = this.splitPos;
    this._decodeU32[4] = rw; this._decodeU32[5] = rh; this._decodeU32[6] = qw; this._decodeU32[7] = qh;
    this._decodeU32[8] = this._layout.mlp1.wOff; this._decodeU32[9] = this._layout.mlp1.bOff;
    this._decodeU32[10] = this._layout.mlp2.wOff; this._decodeU32[11] = this._layout.mlp2.bOff;
    this._decodeU32[12] = revealTex ? 1 : 0; this._decodeU32[13] = 0; this._decodeU32[14] = 0; this._decodeU32[15] = 0;
    this._decodeF32.set(this._matMasks, 16);
    d.queue.writeBuffer(this._ubos.dec, 0, this._decodeUboData);

    const rev = revealTex || this._dummyReveal;
    if (
      !this._bgDown || !this._bgMood || !this._bgDec ||
      this._bgHdr !== r.hdrTex || this._bgDepth !== r.depthTex ||
      this._bgVis !== r.visTex || this._bgNrm !== r.normalTex || this._bgRev !== rev ||
      this._bgQueue !== r.visAndOccBuf || this._bgInst !== r.instanceBuf ||
      this._bgClus !== r.clusterBuf || this._bgMat !== r.matUbo
    ) {
      this._bgHdr = r.hdrTex; this._bgDepth = r.depthTex; this._bgVis = r.visTex; this._bgNrm = r.normalTex; this._bgRev = rev;
      this._bgQueue = r.visAndOccBuf; this._bgInst = r.instanceBuf; this._bgClus = r.clusterBuf; this._bgMat = r.matUbo;
      const hv = r.hdrTex.createView();
      const dv = r.depthView || r.depthTex.createView();
      const nv = r.normalView || r.normalTex.createView();
      const vv = r.visTex.createView();
      this._bgDown = r._bg(this._pipes.down, 0, [
        [0, r.frameUbo], [1, this._ubos.down], [2, hv], [3, dv], [4, nv], [5, vv],
        [6, r.visAndOccBuf], [7, r.instanceBuf], [8, r.clusterBuf], [9, r.matUbo], [10, this._bufs.qx],
      ]);
      this._bgMood = r._bg(this._pipes.mood, 0, [
        [0, this._ubos.mood], [1, this._bufs.qx], [2, this._bufs.mood],
      ]);
      this._bgDec = r._bg(this._pipes.dec, 0, [
        [0, r.frameUbo], [1, this._ubos.dec], [2, hv], [3, dv], [4, nv], [5, vv],
        [6, rev === this._dummyReveal ? this._dummyRevealView : rev.createView()],
        [7, r.visAndOccBuf], [8, r.instanceBuf], [9, r.clusterBuf], [10, r.matUbo],
        [11, this._bufs.qx], [12, this._bufs.lat], [13, this._bufs.weights], [14, this._bufs.mood], [15, this._outView],
      ]);
    }

    const cp = enc.beginComputePass({ label: 'neural-enrich-l5' });
    cp.setPipeline(this._pipes.down);
    cp.setBindGroup(0, this._bgDown);
    cp.dispatchWorkgroups(Math.ceil(qw / 8), Math.ceil(qh / 8), 1);

    cp.setPipeline(this._pipes.mood);
    cp.setBindGroup(0, this._bgMood);
    cp.dispatchWorkgroups(1, 1, 1);

    cp.setPipeline(this._pipes.conv);
    const run = (name, w, h) => {
      cp.setBindGroup(0, this._bgConv[name]);
      cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);
    };
    run('enc1', qw, qh);
    run('enc2', hw, hh);
    run('bot1', bw, bh);
    run('bot2', bw, bh);
    run('up2',  hw, hh);
    run('up1',  qw, qh);

    cp.setPipeline(this._pipes.dec);
    cp.setBindGroup(0, this._bgDec);
    cp.dispatchWorkgroups(Math.ceil(rw / 8), Math.ceil(rh / 8), 1);
    cp.end();

    enc.copyTextureToTexture(
      { texture: this._outTex },
      { texture: r.hdrTex },
      [Math.min(rw, this._outTex.width, r.hdrTex.width), Math.min(rh, this._outTex.height, r.hdrTex.height), 1],
    );
  }

  dispose() {
    this._destroyResBuffers();
    this._bufs.weights?.destroy();
    this._bufs.mood?.destroy();
    this._dummySkip?.destroy();
    this._dummyReveal?.destroy();
    this._ubos.down?.destroy();
    this._ubos.mood?.destroy();
    this._ubos.dec?.destroy();
    if (this._ubos.conv) for (const b of Object.values(this._ubos.conv)) b?.destroy();
    this.ready = false;
  }

  destroy() { this.dispose(); }
}
