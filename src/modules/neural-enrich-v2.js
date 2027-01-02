/**
 * Nano3D Module: L5 Cinematic v2 — Depthwise-Separable 3D-Guided Neural Enricher (`@iamsopradayou/nano3d/neural-enrich-v2`).
 *
 * - Ultra-compact offline-trained weights: ~5,342 params = **10.4 KB fp16** (0 B WASM, 0 ONNX).
 * - Trained directly on real Nano Horizon HDR scenes against an offline 48-tap multi-scale GI color-bleed,
 *   wide-horizon contact occlusion, dual-lobe foliage SSS, clearcoat lacquer & Kodak-2383 cinematic target.
 * - Fused `DW3x3 + SiLU + PW1x1 + SiLU` in a single compute pass per U-Net block (registers + vec4h SRAM tile),
 *   cutting FLOPs ~5x vs dense Conv3x3!
 * - Strict WebGPU 1.0 compatibility: optional `shader-f16` fast path with automatic `f32` `unpack2x16float` fallback,
 *   <= 6 storage buffers per pass, peak-channel emissive bypass, `revealTex` glass/water guard.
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
@group(0) @binding(10) var<storage, read_write> outQ: array<u32>;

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

  var s0 = vec4f(0.0); var s1 = vec4f(0.0); var s2 = vec4f(0.0); var cnt = 0.0;
  let invFull = vec2f(1.0 / f32(dp.rw), 1.0 / f32(dp.rh));
  for (var y = y0; y < y1; y++) {
    for (var x = x0; x < x1; x++) {
      let p = vec2u(x, y);
      let lh = log(1.0 + softClampPeak(textureLoad(hdrTex, p, 0).rgb, dp.emitCap));
      let z = textureLoad(depthTex, p, 0);
      if (z <= 1e-5) {
        s0 += vec4f(lh, 1.5); s1 += vec4f(0.0, 1.0, 0.0, 1.0);
      } else {
        let wp = worldFromDepth((vec2f(p) + 0.5) * invFull, z);
        let distNorm = clamp(log(1.0 + length(wp - frame.camPosTime.xyz)) / 6.0, 0.0, 1.5);
        let np = textureLoad(normalTex, p, 0);
        let N = decodeNormalOctY(np.rg);
        let Nv = vec3f(dot(N, rgt), dot(N, upV), dot(N, fwd));
        let rough = clamp(np.b, 0.04, 1.0);
        let visId = textureLoad(visTex, p, 0).r;
        var met = 0.0; var cc = 0.0; var sss = 0.0; var kind = 1.0;
        if (visId != ~0u) {
          kind = 0.5;
          let pair = drawQueue[visId >> 7u];
          let inst = instances[pair.x];
          let cl = clusters[pair.y];
          let matId = min(select(inst.info.z, bitcast<u32>(cl.aabbMaxMat.w), inst.info.z == ~0u), 255u);
          let mat = materials.items[matId];
          met = clamp(mat.pbrParams.x, 0.0, 1.0);
          cc = clamp(mat.pbrParams.w, 0.0, 2.0) * 0.5;
          if ((mat.texLayers.w & 7) == 5 && met < 0.2) { sss = 1.0; }
        }
        s0 += vec4f(lh, distNorm); s1 += vec4f(Nv, rough); s2 += vec4f(met, cc, sss, kind);
      }
      cnt += 1.0;
    }
  }
  let invC = 1.0 / max(cnt, 1.0);
  s0 *= invC; s1 *= invC; s2 *= invC;
  let b = (gid.y * dp.qw + gid.x) * 6u;
  outQ[b + 0u] = pack2x16float(s0.xy); outQ[b + 1u] = pack2x16float(s0.zw);
  outQ[b + 2u] = pack2x16float(s1.xy); outQ[b + 3u] = pack2x16float(s1.zw);
  outQ[b + 4u] = pack2x16float(s2.xy); outQ[b + 5u] = pack2x16float(s2.zw);
}
`;

// Fused DW3x3 + SiLU + PW1x1 + optional SiLU (fp16 fast path — 4 channels per barrier, ~5x fewer MACs!)
const SHADER_DWSEP_F16 = /* wgsl */ `
enable f16;
struct BlockParams {
  inW: u32, inH: u32, outW: u32, outH: u32,
  inC: u32, skipC: u32, outC: u32, flags: u32, // bit0=outSilu, bit1=hasSkip(bilinear inBuf), bit2=avgPoolIn
  dwWOff: u32, dwBOff: u32, pwWOff: u32, pwBOff: u32,
  skipW: u32, skipH: u32, p0: u32, p1: u32,
}
@group(0) @binding(0) var<uniform> bp: BlockParams;
@group(0) @binding(1) var<storage, read> inBuf: array<vec2h>;
@group(0) @binding(2) var<storage, read> skipBuf: array<vec2h>;
@group(0) @binding(3) var<storage, read> weights: array<f16>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<vec2h>;

var<workgroup> tile4: array<vec4h, 100>;

fn rf4(b: u32, c4: u32) -> vec4h { let i = b + (c4 << 1u); return vec4h(inBuf[i], inBuf[i + 1u]); }
fn rs4(b: u32, c4: u32) -> vec4h { let i = b + (c4 << 1u); return vec4h(skipBuf[i], skipBuf[i + 1u]); }
fn silu4(x: vec4h) -> vec4h { let c = clamp(x, vec4h(f16(-12.0)), vec4h(f16(12.0))); return c / (vec4h(f16(1.0)) + exp(-c)); }
fn siluH(x: f16) -> f16 { let c = clamp(x, f16(-12.0), f16(12.0)); return c / (f16(1.0) + exp(-c)); }

fn sample4(x: i32, y: i32, c4: u32) -> vec4h {
  let cx = u32(clamp(x, 0, i32(bp.outW) - 1));
  let cy = u32(clamp(y, 0, i32(bp.outH) - 1));
  let inC4 = bp.inC >> 2u;
  if ((bp.flags & 2u) != 0u) {
    if (c4 >= inC4) { return rs4((cy * bp.skipW + cx) * (bp.skipC >> 1u), c4 - inC4); }
    let fyf = (f32(cy) + 0.5) * (f32(bp.inH) / f32(bp.outH)) - 0.5;
    let fxf = (f32(cx) + 0.5) * (f32(bp.inW) / f32(bp.outW)) - 0.5;
    let y0i = i32(floor(fyf)); let x0i = i32(floor(fxf));
    let fy = f16(fyf - f32(y0i)); let fx = f16(fxf - f32(x0i));
    let y0 = u32(clamp(y0i, 0, i32(bp.inH) - 1)); let y1 = u32(clamp(y0i + 1, 0, i32(bp.inH) - 1));
    let x0 = u32(clamp(x0i, 0, i32(bp.inW) - 1)); let x1 = u32(clamp(x0i + 1, 0, i32(bp.inW) - 1));
    let st = bp.inC >> 1u;
    let v00 = rf4((y0 * bp.inW + x0) * st, c4); let v01 = rf4((y0 * bp.inW + x1) * st, c4);
    let v10 = rf4((y1 * bp.inW + x0) * st, c4); let v11 = rf4((y1 * bp.inW + x1) * st, c4);
    return mix(mix(v00, v01, fx), mix(v10, v11, fx), fy);
  }
  let st = bp.inC >> 1u;
  if ((bp.flags & 4u) != 0u) {
    let bx = cx * 2u; let by = cy * 2u;
    var acc = vec4h(f16(0.0)); var cnt = f16(0.0);
    for (var dy = 0u; dy < 2u; dy++) {
      let yy = by + dy; if (yy >= bp.inH) { continue; }
      for (var dx = 0u; dx < 2u; dx++) {
        let xx = bx + dx; if (xx >= bp.inW) { continue; }
        acc += rf4((yy * bp.inW + xx) * st, c4); cnt += f16(1.0);
      }
    }
    return acc / max(cnt, f16(1.0));
  }
  return rf4((cy * bp.inW + cx) * st, c4);
}

@compute @workgroup_size(8, 8)
fn dwsep_f16_cs(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
  @builtin(workgroup_id) wgid: vec3u,
) {
  let totIn = bp.inC + bp.skipC;
  let totIn4 = totIn >> 2u;
  let outC = bp.outC;
  let outSilu = (bp.flags & 1u) != 0u;

  let baseX = i32(wgid.x * 8u) - 1;
  let baseY = i32(wgid.y * 8u) - 1;
  let lx = lid.x; let ly = lid.y;

  // Stage 1: Depthwise 3x3 + SiLU -> kept entirely in registers (dwOut up to 48 ch = 12 vec4h)
  var dwOut: array<vec4h, 12>;
  for (var ic4 = 0u; ic4 < totIn4; ic4++) {
    tile4[lidx] = sample4(baseX + i32(lidx % 10u), baseY + i32(lidx / 10u), ic4);
    if (lidx < 36u) {
      let i1 = lidx + 64u;
      tile4[i1] = sample4(baseX + i32(i1 % 10u), baseY + i32(i1 / 10u), ic4);
    }
    workgroupBarrier();

    let t0 = tile4[(ly + 0u) * 10u + (lx + 0u)];
    let t1 = tile4[(ly + 0u) * 10u + (lx + 1u)];
    let t2 = tile4[(ly + 0u) * 10u + (lx + 2u)];
    let t3 = tile4[(ly + 1u) * 10u + (lx + 0u)];
    let t4 = tile4[(ly + 1u) * 10u + (lx + 1u)];
    let t5 = tile4[(ly + 1u) * 10u + (lx + 2u)];
    let t6 = tile4[(ly + 2u) * 10u + (lx + 0u)];
    let t7 = tile4[(ly + 2u) * 10u + (lx + 1u)];
    let t8 = tile4[(ly + 2u) * 10u + (lx + 2u)];

    let icBase = ic4 * 4u;
    var res = vec4h(f16(0.0));
    for (var s = 0u; s < 4u; s++) {
      let ch = icBase + s;
      let wb = bp.dwWOff + ch * 9u;
      var v = weights[bp.dwBOff + ch];
      v = fma(t0[s], weights[wb + 0u], v);
      v = fma(t1[s], weights[wb + 1u], v);
      v = fma(t2[s], weights[wb + 2u], v);
      v = fma(t3[s], weights[wb + 3u], v);
      v = fma(t4[s], weights[wb + 4u], v);
      v = fma(t5[s], weights[wb + 5u], v);
      v = fma(t6[s], weights[wb + 6u], v);
      v = fma(t7[s], weights[wb + 7u], v);
      v = fma(t8[s], weights[wb + 8u], v);
      res[s] = v;
    }
    dwOut[ic4] = silu4(res);
    workgroupBarrier();
  }

  if (gid.x >= bp.outW || gid.y >= bp.outH) { return; }

  // Stage 2: Pointwise 1x1 directly from dwOut registers (0 intermediate DRAM round-trip!)
  let dstBase = (gid.y * bp.outW + gid.x) * (outC >> 1u);
  for (var oc = 0u; oc < outC; oc += 2u) {
    var a0 = weights[bp.pwBOff + oc];
    var a1 = weights[bp.pwBOff + oc + 1u];
    let wb0 = bp.pwWOff + oc * totIn;
    let wb1 = bp.pwWOff + (oc + 1u) * totIn;
    for (var ic4 = 0u; ic4 < totIn4; ic4++) {
      let d = dwOut[ic4];
      let ib = ic4 * 4u;
      let w0 = vec4h(weights[wb0 + ib], weights[wb0 + ib + 1u], weights[wb0 + ib + 2u], weights[wb0 + ib + 3u]);
      let w1 = vec4h(weights[wb1 + ib], weights[wb1 + ib + 1u], weights[wb1 + ib + 2u], weights[wb1 + ib + 3u]);
      a0 += dot(d, w0);
      a1 += dot(d, w1);
    }
    if (outSilu) { a0 = siluH(a0); a1 = siluH(a1); }
    outBuf[dstBase + (oc >> 1u)] = vec2h(a0, a1);
  }
}
`;

// Portable WebGPU 1.0 f32 fallback (zero optional extensions required!)
const SHADER_DWSEP_F32 = /* wgsl */ `
struct BlockParams {
  inW: u32, inH: u32, outW: u32, outH: u32,
  inC: u32, skipC: u32, outC: u32, flags: u32,
  dwWOff: u32, dwBOff: u32, pwWOff: u32, pwBOff: u32,
  skipW: u32, skipH: u32, p0: u32, p1: u32,
}
@group(0) @binding(0) var<uniform> bp: BlockParams;
@group(0) @binding(1) var<storage, read> inBuf: array<u32>;
@group(0) @binding(2) var<storage, read> skipBuf: array<u32>;
@group(0) @binding(3) var<storage, read> weights: array<u32>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<u32>;

var<workgroup> tile4: array<vec4f, 100>;

fn rw(i: u32) -> f32 { let v = unpack2x16float(weights[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }
fn rf4(b: u32, c4: u32) -> vec4f { let i = b + (c4 << 1u); return vec4f(unpack2x16float(inBuf[i]), unpack2x16float(inBuf[i + 1u])); }
fn rs4(b: u32, c4: u32) -> vec4f { let i = b + (c4 << 1u); return vec4f(unpack2x16float(skipBuf[i]), unpack2x16float(skipBuf[i + 1u])); }
fn silu4(x: vec4f) -> vec4f { let c = clamp(x, vec4f(-16.0), vec4f(16.0)); return c / (vec4f(1.0) + exp(-c)); }
fn siluF(x: f32) -> f32 { let c = clamp(x, -16.0, 16.0); return c / (1.0 + exp(-c)); }

fn sample4(x: i32, y: i32, c4: u32) -> vec4f {
  let cx = u32(clamp(x, 0, i32(bp.outW) - 1));
  let cy = u32(clamp(y, 0, i32(bp.outH) - 1));
  let inC4 = bp.inC >> 2u;
  if ((bp.flags & 2u) != 0u) {
    if (c4 >= inC4) { return rs4((cy * bp.skipW + cx) * (bp.skipC >> 1u), c4 - inC4); }
    let fyf = (f32(cy) + 0.5) * (f32(bp.inH) / f32(bp.outH)) - 0.5;
    let fxf = (f32(cx) + 0.5) * (f32(bp.inW) / f32(bp.outW)) - 0.5;
    let y0i = i32(floor(fyf)); let x0i = i32(floor(fxf));
    let fy = fyf - f32(y0i); let fx = fxf - f32(x0i);
    let y0 = u32(clamp(y0i, 0, i32(bp.inH) - 1)); let y1 = u32(clamp(y0i + 1, 0, i32(bp.inH) - 1));
    let x0 = u32(clamp(x0i, 0, i32(bp.inW) - 1)); let x1 = u32(clamp(x0i + 1, 0, i32(bp.inW) - 1));
    let st = bp.inC >> 1u;
    return mix(mix(rf4((y0 * bp.inW + x0) * st, c4), rf4((y0 * bp.inW + x1) * st, c4), fx),
               mix(rf4((y1 * bp.inW + x0) * st, c4), rf4((y1 * bp.inW + x1) * st, c4), fx), fy);
  }
  let st = bp.inC >> 1u;
  if ((bp.flags & 4u) != 0u) {
    let bx = cx * 2u; let by = cy * 2u;
    var acc = vec4f(0.0); var cnt = 0.0;
    for (var dy = 0u; dy < 2u; dy++) {
      let yy = by + dy; if (yy >= bp.inH) { continue; }
      for (var dx = 0u; dx < 2u; dx++) {
        let xx = bx + dx; if (xx >= bp.inW) { continue; }
        acc += rf4((yy * bp.inW + xx) * st, c4); cnt += 1.0;
      }
    }
    return acc / max(cnt, 1.0);
  }
  return rf4((cy * bp.inW + cx) * st, c4);
}

@compute @workgroup_size(8, 8)
fn dwsep_f32_cs(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
  @builtin(workgroup_id) wgid: vec3u,
) {
  let totIn = bp.inC + bp.skipC;
  let totIn4 = totIn >> 2u;
  let outC = bp.outC;
  let outSilu = (bp.flags & 1u) != 0u;
  let baseX = i32(wgid.x * 8u) - 1;
  let baseY = i32(wgid.y * 8u) - 1;
  let lx = lid.x; let ly = lid.y;
  var dwOut: array<vec4f, 12>;
  for (var ic4 = 0u; ic4 < totIn4; ic4++) {
    tile4[lidx] = sample4(baseX + i32(lidx % 10u), baseY + i32(lidx / 10u), ic4);
    if (lidx < 36u) { let i1 = lidx + 64u; tile4[i1] = sample4(baseX + i32(i1 % 10u), baseY + i32(i1 / 10u), ic4); }
    workgroupBarrier();
    let t0 = tile4[(ly + 0u) * 10u + (lx + 0u)]; let t1 = tile4[(ly + 0u) * 10u + (lx + 1u)]; let t2 = tile4[(ly + 0u) * 10u + (lx + 2u)];
    let t3 = tile4[(ly + 1u) * 10u + (lx + 0u)]; let t4 = tile4[(ly + 1u) * 10u + (lx + 1u)]; let t5 = tile4[(ly + 1u) * 10u + (lx + 2u)];
    let t6 = tile4[(ly + 2u) * 10u + (lx + 0u)]; let t7 = tile4[(ly + 2u) * 10u + (lx + 1u)]; let t8 = tile4[(ly + 2u) * 10u + (lx + 2u)];
    let icBase = ic4 * 4u;
    var res = vec4f(0.0);
    for (var s = 0u; s < 4u; s++) {
      let ch = icBase + s; let wb = bp.dwWOff + ch * 9u;
      res[s] = rw(bp.dwBOff + ch)
        + t0[s]*rw(wb+0u) + t1[s]*rw(wb+1u) + t2[s]*rw(wb+2u)
        + t3[s]*rw(wb+3u) + t4[s]*rw(wb+4u) + t5[s]*rw(wb+5u)
        + t6[s]*rw(wb+6u) + t7[s]*rw(wb+7u) + t8[s]*rw(wb+8u);
    }
    dwOut[ic4] = silu4(res);
    workgroupBarrier();
  }
  if (gid.x >= bp.outW || gid.y >= bp.outH) { return; }
  let dstBase = (gid.y * bp.outW + gid.x) * (outC >> 1u);
  for (var oc = 0u; oc < outC; oc += 2u) {
    var a0 = rw(bp.pwBOff + oc); var a1 = rw(bp.pwBOff + oc + 1u);
    let wb0 = bp.pwWOff + oc * totIn; let wb1 = bp.pwWOff + (oc + 1u) * totIn;
    for (var ic4 = 0u; ic4 < totIn4; ic4++) {
      let d = dwOut[ic4]; let ib = ic4 * 4u;
      a0 += dot(d, vec4f(rw(wb0+ib), rw(wb0+ib+1u), rw(wb0+ib+2u), rw(wb0+ib+3u)));
      a1 += dot(d, vec4f(rw(wb1+ib), rw(wb1+ib+1u), rw(wb1+ib+2u), rw(wb1+ib+3u)));
    }
    if (outSilu) { a0 = siluF(a0); a1 = siluF(a1); }
    outBuf[dstBase + (oc >> 1u)] = pack2x16float(vec2f(a0, a1));
  }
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
@group(0) @binding(11) var<storage, read> qFeats: array<u32>;
@group(0) @binding(12) var<storage, read> latBuf: array<u32>;
@group(0) @binding(13) var<storage, read> weights: array<u32>;
@group(0) @binding(14) var outHdr: texture_storage_2d<rgba16float, write>;

var<workgroup> wMlp1: array<vec4f, 96>;
var<workgroup> bMlp1: array<f32, 16>;
var<workgroup> wMlp2: array<vec4f, 24>;
var<workgroup> bMlp2: array<f32, 6>;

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
fn readW(idx: u32) -> f32 { let v = unpack2x16float(weights[idx >> 1u]); return select(v.x, v.y, (idx & 1u) == 1u); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -16.0, 16.0))); }
fn tanhSafe(x: f32) -> f32 { return tanh(clamp(x, -6.0, 6.0)); }
fn getMatMask(matId: u32) -> f32 { if (matId >= 256u) { return 1.0; } return dp.matMasks[matId >> 2u][matId & 3u]; }

@compute @workgroup_size(8, 8)
fn decode_cs(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lidx: u32) {
  let b1a = dp.offs.x + lidx * 4u;
  wMlp1[lidx] = vec4f(unpack2x16float(weights[b1a >> 1u]), unpack2x16float(weights[(b1a + 2u) >> 1u]));
  if (lidx < 32u) {
    let i1 = lidx + 64u; let b1b = dp.offs.x + i1 * 4u;
    wMlp1[i1] = vec4f(unpack2x16float(weights[b1b >> 1u]), unpack2x16float(weights[(b1b + 2u) >> 1u]));
  }
  if (lidx < 16u) { bMlp1[lidx] = readW(dp.offs.y + lidx); }
  if (lidx < 24u) {
    let b2 = dp.offs.z + lidx * 4u;
    wMlp2[lidx] = vec4f(unpack2x16float(weights[b2 >> 1u]), unpack2x16float(weights[(b2 + 2u) >> 1u]));
  }
  if (lidx < 6u) { bMlp2[lidx] = readW(dp.offs.w + lidx); }
  workgroupBarrier();

  let rw = dp.dims.x; let rh = dp.dims.y;
  if (gid.x >= rw || gid.y >= rh) { return; }

  let raw = textureLoad(hdrTex, gid.xy, 0);
  let splitPos = dp.knobs.w;
  if (splitPos >= 0.0 && splitPos <= 1.0) {
    if (abs(f32(gid.x) + 0.5 - splitPos * f32(rw)) <= 1.0) {
      textureStore(outHdr, gid.xy, vec4f(1.0, 0.78, 0.12, raw.a)); // crisp gold divider for Cinematic v2
      return;
    }
    if ((f32(gid.x) + 0.5) / f32(rw) < splitPos) {
      textureStore(outHdr, gid.xy, raw);
      return;
    }
  }

  let z = textureLoad(depthTex, gid.xy, 0);
  if (z <= 1e-5) { textureStore(outHdr, gid.xy, raw); return; }
  let rawC = max(raw.rgb, vec3f(0.0));
  let emitCap = max(dp.knobs.z, 0.5);
  let emitBp = smoothstep(emitCap * 0.65, emitCap * 1.15, peak(rawC));
  if (emitBp >= 0.999) { textureStore(outHdr, gid.xy, raw); return; }

  var revealW = 1.0;
  if (dp.misc.x != 0u) { revealW = smoothstep(0.65, 0.98, textureLoad(revealTex, gid.xy, 0).r); }

  let visId = textureLoad(visTex, gid.xy, 0).r;
  var met = 0.0; var cc = 0.0; var sss = 0.0; var kind = 1.0; var matMask = 1.0;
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
  if (effMask <= 0.002) { textureStore(outHdr, gid.xy, raw); return; }

  let wp = worldFromDepth((vec2f(gid.xy) + 0.5) / vec2f(f32(rw), f32(rh)), z);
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
  let logBase = log(1.0 + softClampPeak(rawC, emitCap));

  let qw = dp.dims.z; let qh = dp.dims.w;
  let ys = (f32(gid.y) + 0.5) * (f32(qh) / f32(rh)) - 0.5;
  let xs = (f32(gid.x) + 0.5) * (f32(qw) / f32(rw)) - 0.5;
  let y0i = i32(floor(ys)); let x0i = i32(floor(xs));
  let fy = ys - f32(y0i); let fx = xs - f32(x0i);
  let y0 = u32(clamp(y0i, 0, i32(qh) - 1)); let y1 = u32(clamp(y0i + 1, 0, i32(qh) - 1));
  let x0 = u32(clamp(x0i, 0, i32(qw) - 1)); let x1 = u32(clamp(x0i + 1, 0, i32(qw) - 1));
  let idxs = array<u32, 4>(y0 * qw + x0, y0 * qw + x1, y1 * qw + x0, y1 * qw + x1);
  let bws = array<f32, 4>((1.0 - fy) * (1.0 - fx), (1.0 - fy) * fx, fy * (1.0 - fx), fy * fx);

  var l0 = vec4f(0.0); var l1 = vec4f(0.0); var l2 = vec4f(0.0); var wSum = 0.0;
  for (var t = 0u; t < 4u; t++) {
    let qi = idxs[t] * 6u;
    let dq = unpack2x16float(qFeats[qi + 1u]).y;
    let w = bws[t] * exp(-abs(dq - distNorm) * 14.0) + 1e-4;
    l0 += vec4f(unpack2x16float(latBuf[qi + 0u]), unpack2x16float(latBuf[qi + 1u])) * w;
    l1 += vec4f(unpack2x16float(latBuf[qi + 2u]), unpack2x16float(latBuf[qi + 3u])) * w;
    l2 += vec4f(unpack2x16float(latBuf[qi + 4u]), unpack2x16float(latBuf[qi + 5u])) * w;
    wSum += w;
  }
  let invW = 1.0 / wSum;
  l0 *= invW; l1 *= invW; l2 *= invW;

  let f0 = vec4f(logBase.x, logBase.y, logBase.z, distNorm);
  let f1 = vec4f(Nv.x, Nv.y, Nv.z, rough);
  let f2 = vec4f(met, cc, sss, kind);
  var hArr: array<f32, 16>;
  for (var h = 0u; h < 16u; h++) {
    let wb = h * 6u;
    hArr[h] = silu(bMlp1[h] + dot(f0, wMlp1[wb]) + dot(f1, wMlp1[wb+1u]) + dot(f2, wMlp1[wb+2u]) + dot(l0, wMlp1[wb+3u]) + dot(l1, wMlp1[wb+4u]) + dot(l2, wMlp1[wb+5u]));
  }
  let h0 = vec4f(hArr[0], hArr[1], hArr[2], hArr[3]);
  let h1 = vec4f(hArr[4], hArr[5], hArr[6], hArr[7]);
  let h2 = vec4f(hArr[8], hArr[9], hArr[10], hArr[11]);
  let h3 = vec4f(hArr[12], hArr[13], hArr[14], hArr[15]);
  var outV: array<f32, 6>;
  for (var o = 0u; o < 6u; o++) {
    let wb = o * 4u;
    outV[o] = bMlp2[o] + dot(h0, wMlp2[wb]) + dot(h1, wMlp2[wb+1u]) + dot(h2, wMlp2[wb+2u]) + dot(h3, wMlp2[wb+3u]);
  }

  let structK = max(dp.knobs.x, 0.0);
  let toneK = max(dp.knobs.y, 0.0);
  let mul = exp(vec3f(tanhSafe(outV[0]), tanhSafe(outV[1]), tanhSafe(outV[2])) * (1.05 * structK));
  let add = vec3f(tanhSafe(outV[3]), tanhSafe(outV[4]), tanhSafe(outV[5])) * (0.78 * toneK);
  let predHdr = exp(max(logBase * mul + add, vec3f(0.0))) - vec3f(1.0);
  textureStore(outHdr, gid.xy, vec4f(max(mix(rawC, predHdr, effMask), vec3f(0.0)), raw.a));
}
`;

export class NeuralEnrichV2Plugin {
  constructor(opts = {}) {
    this.name = 'neural-enrich-v2';
    this.requiresHDR = true;
    this.requiresNormals = true;
    this.enabled = opts.enabled ?? false;
    this.weightsUrl = opts.weightsUrl || './assets/neural-enrich-v2.bin';
    this.metaUrl = opts.metaUrl || './assets/neural-enrich-v2.json';
    this.structure = opts.structure ?? 1.0;
    this.tone = opts.tone ?? 1.0;
    this.emissiveBypass = opts.emissiveBypass ?? 1.6;
    this.splitPos = opts.splitPos ?? -1;

    this._matMasks = new Float32Array(256);
    this._matMasks.fill(1.0);
    this._decData = new ArrayBuffer(16 * 4 + 64 * 16);
    this._decF32 = new Float32Array(this._decData);
    this._decU32 = new Uint32Array(this._decData);

    this.ready = false;
    this._bufs = {};
    this._pipes = {};
    this._ubos = {};
    this._outTex = null;
    this._dims = null;
  }

  setMaterialMask(matId, weight) {
    const id = matId | 0;
    if (id >= 0 && id < 256) this._matMasks[id] = Math.max(0, Math.min(1, weight));
  }

  async init(engine) {
    const r = engine?.renderer || engine;
    if (!r?.device) throw new Error('NeuralEnrichV2Plugin.init(engine) requires an active WebGPU device');
    this.r = r;
    const d = r.device;
    const hasF16 = d.features.has('shader-f16');
    this.hasF16 = hasF16;

    const [pDown, pBlk, pDec, wResp, mResp] = await Promise.all([
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code: SHADER_DOWN_Q, label: 'l5v2-down' }), entryPoint: 'down_q_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code: hasF16 ? SHADER_DWSEP_F16 : SHADER_DWSEP_F32, label: hasF16 ? 'l5v2-dwsep-f16' : 'l5v2-dwsep-f32' }), entryPoint: hasF16 ? 'dwsep_f16_cs' : 'dwsep_f32_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code: SHADER_DECODE, label: 'l5v2-decode' }), entryPoint: 'decode_cs' } }),
      fetch(this.weightsUrl),
      fetch(this.metaUrl),
    ]);
    if (!wResp.ok || !mResp.ok) throw new Error('NeuralEnrichV2Plugin failed to load weights/meta');
    const meta = await mResp.json();
    this._meta = meta;
    this._layout = meta.layers;

    const wBytes = new Uint8Array(await wResp.arrayBuffer());
    const aligned = Math.ceil(wBytes.byteLength / 4) * 4;
    const wBuf = d.createBuffer({ size: aligned, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const padded = new Uint8Array(aligned);
    padded.set(wBytes);
    d.queue.writeBuffer(wBuf, 0, padded);

    this._pipes = { down: pDown, blk: pBlk, dec: pDec };
    this._bufs.weights = wBuf;
    this._ubos.down = d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._ubos.dec = d.createBuffer({ size: this._decData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._ubos.blk = {};
    for (const k of ['enc1', 'enc2', 'bot1', 'bot2', 'up2', 'up1']) {
      this._ubos.blk[k] = d.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    this._dummySkip = d.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    this._dummyReveal = d.createTexture({ size: [1, 1], format: 'r8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    d.queue.writeTexture({ texture: this._dummyReveal }, new Uint8Array([255]), { bytesPerRow: 1 }, [1, 1]);
    this._dummyRevealView = this._dummyReveal.createView();

    this.onResize(r.allocW || r.width || 4, r.allocH || r.height || 4);
    this.ready = true;
  }

  _destroyRes() {
    for (const k of ['qx', 'e1', 'e2', 'b1', 'b2', 'u2', 'lat']) { this._bufs[k]?.destroy(); delete this._bufs[k]; }
    this._outTex?.destroy(); this._outTex = null; this._outView = null;
    this._bgBlk = null; this._bgDown = null; this._bgDec = null;
  }

  onResize(allocW, allocH) {
    if (!this.r?.device) return;
    const w = Math.max(4, allocW | 0), h = Math.max(4, allocH | 0);
    this._destroyRes();
    this._outTex = this.r.device.createTexture({
      size: [w, h], format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    this._outView = this._outTex.createView();
    this._ensureDims(w, h);
  }

  _ensureDims(rw, rh) {
    const qw = Math.max(4, Math.ceil(rw / 4)), qh = Math.max(4, Math.ceil(rh / 4));
    const hw = Math.max(2, Math.ceil(qw / 2)), hh = Math.max(2, Math.ceil(qh / 2));
    const bw = Math.max(1, Math.ceil(hw / 2)), bh = Math.max(1, Math.ceil(hh / 2));
    const key = `${rw}x${rh}`;
    if (this._dimsKey === key && this._bufs.lat) return;
    this._dimsKey = key;
    this._dims = { rw, rh, qw, qh, hw, hh, bw, bh };
    for (const k of ['qx', 'e1', 'e2', 'b1', 'b2', 'u2', 'lat']) this._bufs[k]?.destroy();
    const d = this.r.device;
    const mk = (px, ch) => d.createBuffer({ size: Math.max(16, px * (ch >> 1) * 4), usage: GPUBufferUsage.STORAGE });
    this._bufs.qx = mk(qw * qh, 12);
    this._bufs.e1 = mk(qw * qh, 16);
    this._bufs.e2 = mk(hw * hh, 24);
    this._bufs.b1 = mk(bw * bh, 24);
    this._bufs.b2 = mk(bw * bh, 24);
    this._bufs.u2 = mk(hw * hh, 20);
    this._bufs.lat = mk(qw * qh, 12);

    const wb = (name, inW, inH, outW, outH, inC, skipC, outC, flags, skipW = 0, skipH = 0) => {
      const dw = this._layout[`${name}.dw`];
      const pw = this._layout[`${name}.pw`];
      d.queue.writeBuffer(this._ubos.blk[name], 0, new Uint32Array([
        inW, inH, outW, outH, inC, skipC, outC, flags,
        dw.wOff, dw.bOff, pw.wOff, pw.bOff, skipW, skipH, 0, 0,
      ]));
    };
    wb('enc1', qw, qh, qw, qh, 12, 0, 16, 1);
    wb('enc2', qw, qh, hw, hh, 16, 0, 24, 1 | 4);
    wb('bot1', hw, hh, bw, bh, 24, 0, 24, 1 | 4);
    wb('bot2', bw, bh, bw, bh, 24, 0, 24, 1);
    wb('up2',  bw, bh, hw, hh, 24, 24, 20, 1 | 2, hw, hh);
    wb('up1',  hw, hh, qw, qh, 20, 16, 12, 2, qw, qh);

    const r = this.r, w = this._bufs.weights;
    const mkBg = (n, i, s, o) => r._bg(this._pipes.blk, 0, [[0, this._ubos.blk[n]], [1, i], [2, s || this._dummySkip], [3, w], [4, o]]);
    this._bgBlk = {
      enc1: mkBg('enc1', this._bufs.qx, null, this._bufs.e1),
      enc2: mkBg('enc2', this._bufs.e1, null, this._bufs.e2),
      bot1: mkBg('bot1', this._bufs.e2, null, this._bufs.b1),
      bot2: mkBg('bot2', this._bufs.b1, null, this._bufs.b2),
      up2:  mkBg('up2',  this._bufs.b2, this._bufs.e2, this._bufs.u2),
      up1:  mkBg('up1',  this._bufs.u2, this._bufs.e1, this._bufs.lat),
    };
    this._bgDown = null; this._bgDec = null;
  }

  onAfterOpaque(enc) {
    if (!this.enabled || !this.ready || !this._outTex || !this.r?.hdrTex || !this.r?.normalTex) return;
    const r = this.r;
    if (!r.visAndOccBuf || !r.instanceBuf || !r.clusterBuf || !r.matUbo) return;
    const rw = r.renderW || r.width || 4, rh = r.renderH || r.height || 4;
    this._ensureDims(rw, rh);
    const { qw, qh, hw, hh, bw, bh } = this._dims;
    const d = r.device;
    const du = new ArrayBuffer(32);
    new Uint32Array(du, 0, 4).set([rw, rh, qw, qh]);
    new Float32Array(du, 16, 4).set([this.emissiveBypass, 0, 0, 0]);
    d.queue.writeBuffer(this._ubos.down, 0, du);

    const transPlugin = r.plugins.find((p) => p.revealTex);
    const revealTex = transPlugin?.revealTex || null;
    const m1 = this._layout.mlp1, m2 = this._layout.mlp2;
    this._decF32[0] = this.structure; this._decF32[1] = this.tone; this._decF32[2] = this.emissiveBypass; this._decF32[3] = this.splitPos;
    this._decU32[4] = rw; this._decU32[5] = rh; this._decU32[6] = qw; this._decU32[7] = qh;
    this._decU32[8] = m1.wOff; this._decU32[9] = m1.bOff; this._decU32[10] = m2.wOff; this._decU32[11] = m2.bOff;
    this._decU32[12] = revealTex ? 1 : 0; this._decU32[13] = 0; this._decU32[14] = 0; this._decU32[15] = 0;
    this._decF32.set(this._matMasks, 16);
    d.queue.writeBuffer(this._ubos.dec, 0, this._decData);

    const rev = revealTex || this._dummyReveal;
    if (
      !this._bgDown || !this._bgDec ||
      this._bgHdr !== r.hdrTex || this._bgDepth !== r.depthTex ||
      this._bgVis !== r.visTex || this._bgNrm !== r.normalTex || this._bgRev !== rev ||
      this._bgQueue !== r.visAndOccBuf || this._bgInst !== r.instanceBuf ||
      this._bgClus !== r.clusterBuf || this._bgMat !== r.matUbo
    ) {
      this._bgHdr = r.hdrTex; this._bgDepth = r.depthTex; this._bgVis = r.visTex; this._bgNrm = r.normalTex; this._bgRev = rev;
      this._bgQueue = r.visAndOccBuf; this._bgInst = r.instanceBuf; this._bgClus = r.clusterBuf; this._bgMat = r.matUbo;
      const hv = r.hdrTex.createView(), dv = r.depthView || r.depthTex.createView(), nv = r.normalView || r.normalTex.createView(), vv = r.visTex.createView();
      this._bgDown = r._bg(this._pipes.down, 0, [
        [0, r.frameUbo], [1, this._ubos.down], [2, hv], [3, dv], [4, nv], [5, vv],
        [6, r.visAndOccBuf], [7, r.instanceBuf], [8, r.clusterBuf], [9, r.matUbo], [10, this._bufs.qx],
      ]);
      this._bgDec = r._bg(this._pipes.dec, 0, [
        [0, r.frameUbo], [1, this._ubos.dec], [2, hv], [3, dv], [4, nv], [5, vv],
        [6, rev === this._dummyReveal ? this._dummyRevealView : rev.createView()],
        [7, r.visAndOccBuf], [8, r.instanceBuf], [9, r.clusterBuf], [10, r.matUbo],
        [11, this._bufs.qx], [12, this._bufs.lat], [13, this._bufs.weights], [14, this._outView],
      ]);
    }

    const cp = enc.beginComputePass({ label: 'neural-enrich-v2' });
    cp.setPipeline(this._pipes.down); cp.setBindGroup(0, this._bgDown); cp.dispatchWorkgroups(Math.ceil(qw / 8), Math.ceil(qh / 8), 1);
    cp.setPipeline(this._pipes.blk);
    const run = (n, w, h) => { cp.setBindGroup(0, this._bgBlk[n]); cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1); };
    run('enc1', qw, qh); run('enc2', hw, hh); run('bot1', bw, bh); run('bot2', bw, bh); run('up2', hw, hh); run('up1', qw, qh);
    cp.setPipeline(this._pipes.dec); cp.setBindGroup(0, this._bgDec); cp.dispatchWorkgroups(Math.ceil(rw / 8), Math.ceil(rh / 8), 1);
    cp.end();
    enc.copyTextureToTexture({ texture: this._outTex }, { texture: r.hdrTex }, [Math.min(rw, this._outTex.width, r.hdrTex.width), Math.min(rh, this._outTex.height, r.hdrTex.height), 1]);
  }

  dispose() {
    this._destroyRes();
    this._bufs.weights?.destroy(); this._dummySkip?.destroy(); this._dummyReveal?.destroy();
    this._ubos.down?.destroy(); this._ubos.dec?.destroy();
    if (this._ubos.blk) for (const b of Object.values(this._ubos.blk)) b?.destroy();
    this.ready = false;
  }
  destroy() { this.dispose(); }
}
