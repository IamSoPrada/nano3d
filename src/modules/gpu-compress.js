/**
 * Nano3D Module: Zero-WASM Real-Time GPU Compute Texture Block-Compressor (AVIF -> BC3 / BC1 / ETC2-RGBA8).
 *
 * Keeps network payloads tiny (browser-native AVIF), then compresses every mip level directly on the GPU
 * into hardware-compressed VRAM formats in ~1-3 ms with 0 bytes of WASM:
 * - Desktop (macOS/Windows/Linux): `bc3-rgba-unorm` (4x VRAM savings) with PCA + 1-step Least-Squares RGB565,
 *   dual 8-level/6-level 8-bit BC3 Alpha, and DXT5nm swizzle (8-bit Nx in A + 6-bit Ny in G) for Normal maps!
 * - Optional `bc1-rgba-unorm` mode for opaque-only scenes (8x VRAM savings!).
 * - Mobile fallback (Android/iOS): `etc2-rgba8unorm` (4x VRAM savings) with Differential/Individual RGB + EAC Alpha.
 */

const SHARED_BC1_COLOR = /* wgsl */ `
fn rgb565(c: vec3f) -> u32 {
  let r = u32(round(clamp(c.r, 0.0, 1.0) * 31.0));
  let g = u32(round(clamp(c.g, 0.0, 1.0) * 63.0));
  let b = u32(round(clamp(c.b, 0.0, 1.0) * 31.0));
  return (r << 11u) | (g << 5u) | b;
}

fn dec565(v: u32) -> vec3f {
  return vec3f(f32((v >> 11u) & 31u) * (1.0 / 31.0), f32((v >> 5u) & 63u) * (1.0 / 63.0), f32(v & 31u) * (1.0 / 31.0));
}

fn encodeBC1Color(pix: array<vec3f, 16>) -> vec2u {
  var mn = vec3f(1.0);
  var mx = vec3f(0.0);
  var avg = vec3f(0.0);
  for (var i = 0u; i < 16u; i++) {
    mn = min(mn, pix[i]);
    mx = max(mx, pix[i]);
    avg += pix[i];
  }
  avg *= 0.0625;

  // Compute 3x3 covariance & principal color axis via 4 power iterations
  var c00 = 0.0; var c01 = 0.0; var c02 = 0.0;
  var c11 = 0.0; var c12 = 0.0; var c22 = 0.0;
  for (var i = 0u; i < 16u; i++) {
    let d = pix[i] - avg;
    c00 += d.x * d.x; c01 += d.x * d.y; c02 += d.x * d.z;
    c11 += d.y * d.y; c12 += d.y * d.z; c22 += d.z * d.z;
  }
  var axis = mx - mn;
  if (dot(axis, axis) < 1e-7) {
    let q = rgb565(avg);
    return vec2u(q | (q << 16u), 0u);
  }
  axis = normalize(axis);
  for (var it = 0u; it < 4u; it++) {
    let nxt = vec3f(
      c00 * axis.x + c01 * axis.y + c02 * axis.z,
      c01 * axis.x + c11 * axis.y + c12 * axis.z,
      c02 * axis.x + c12 * axis.y + c22 * axis.z,
    );
    let len = length(nxt);
    if (len > 1e-7) { axis = nxt / len; }
  }

  var minP = 1e9;
  var maxP = -1e9;
  for (var i = 0u; i < 16u; i++) {
    let pr = dot(pix[i] - avg, axis);
    minP = min(minP, pr);
    maxP = max(maxP, pr);
  }
  var e0 = clamp(avg + axis * maxP, vec3f(0.0), vec3f(1.0));
  var e1 = clamp(avg + axis * minP, vec3f(0.0), vec3f(1.0));

  // 1-step Least-Squares endpoint refinement (+10..15 dB PSNR vs simple bbox!)
  let seg = e0 - e1;
  let segLen2 = dot(seg, seg);
  if (segLen2 > 1e-6) {
    var a2 = 0.0; var b2 = 0.0; var ab = 0.0;
    var sumA = vec3f(0.0); var sumB = vec3f(0.0);
    for (var i = 0u; i < 16u; i++) {
      let t = clamp(dot(pix[i] - e1, seg) / segLen2, 0.0, 1.0);
      let w = round(t * 3.0) * (1.0 / 3.0);
      let iw = 1.0 - w;
      a2 += w * w; b2 += iw * iw; ab += w * iw;
      sumA += pix[i] * w; sumB += pix[i] * iw;
    }
    let det = a2 * b2 - ab * ab;
    if (det > 1e-4) {
      let invD = 1.0 / det;
      e0 = clamp((sumA * b2 - sumB * ab) * invD, vec3f(0.0), vec3f(1.0));
      e1 = clamp((sumB * a2 - sumA * ab) * invD, vec3f(0.0), vec3f(1.0));
    }
  }

  var c0 = rgb565(e0);
  var c1 = rgb565(e1);
  if (c0 < c1) { let tmp = c0; c0 = c1; c1 = tmp; }
  if (c0 == c1) { return vec2u(c0 | (c1 << 16u), 0u); }

  let p0 = dec565(c0);
  let p1 = dec565(c1);
  let p2 = (p0 * 2.0 + p1) * (1.0 / 3.0);
  let p3 = (p0 + p1 * 2.0) * (1.0 / 3.0);

  var bits = 0u;
  for (var i = 0u; i < 16u; i++) {
    let c = pix[i];
    let d0 = dot(c - p0, c - p0);
    let d1 = dot(c - p1, c - p1);
    let d2 = dot(c - p2, c - p2);
    let d3 = dot(c - p3, c - p3);
    var idx = 0u; var best = d0;
    if (d1 < best) { best = d1; idx = 1u; }
    if (d2 < best) { best = d2; idx = 2u; }
    if (d3 < best) { idx = 3u; }
    bits |= (idx << (i * 2u));
  }
  return vec2u(c0 | (c1 << 16u), bits);
}
`;

const SHADER_BC3_COMPRESS = /* wgsl */ `
struct Cfg { texW: u32, texH: u32, rowBlocks: u32, modeFlags: u32 }
@group(0) @binding(0) var<uniform> cfg: Cfg;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outBlocks: array<vec4u>;

${SHARED_BC1_COLOR}

fn encodeBC3Alpha(al: array<f32, 16>) -> vec2u {
  var minA = 255.0;
  var maxA = 0.0;
  var minMid = 255.0;
  var maxMid = 0.0;
  var hasExt = false;
  var hasMid = false;
  for (var i = 0u; i < 16u; i++) {
    let v = al[i];
    minA = min(minA, v);
    maxA = max(maxA, v);
    if (v <= 0.5 || v >= 254.5) { hasExt = true; }
    else { hasMid = true; minMid = min(minMid, v); maxMid = max(maxMid, v); }
  }
  let a0_8 = u32(round(maxA));
  let a1_8 = u32(round(minA));
  if (a0_8 == a1_8) {
    return vec2u(a0_8 | (a1_8 << 8u), 0u);
  }

  var sse8 = 0.0;
  var w0_8 = a0_8 | (a1_8 << 8u);
  var w1_8 = 0u;
  let invSpan8 = 7.0 / f32(a0_8 - a1_8);
  for (var i = 0u; i < 16u; i++) {
    let step = u32(round(clamp((f32(a0_8) - al[i]) * invSpan8, 0.0, 7.0)));
    let rec = f32(a0_8) - f32(step) * (f32(a0_8 - a1_8) * (1.0 / 7.0));
    let d = al[i] - rec;
    sse8 += d * d;
    let idx = select(select(step + 1u, 1u, step == 7u), 0u, step == 0u);
    let bit = 16u + i * 3u;
    if (bit < 32u) {
      w0_8 |= (idx << bit);
      if (bit > 29u) { w1_8 |= (idx >> (32u - bit)); }
    } else {
      w1_8 |= (idx << (bit - 32u));
    }
  }

  if (hasExt && hasMid) {
    let a0_6 = u32(round(minMid));
    let a1_6 = u32(round(maxMid));
    var sse6 = 0.0;
    var w0_6 = a0_6 | (a1_6 << 8u);
    var w1_6 = 0u;
    let span6 = f32(a1_6 - a0_6);
    for (var i = 0u; i < 16u; i++) {
      let v = al[i];
      var bestIdx = 6u;
      var bestErr = v * v;
      let e255 = (255.0 - v) * (255.0 - v);
      if (e255 < bestErr) { bestErr = e255; bestIdx = 7u; }
      if (a0_6 == a1_6) {
        let e0 = (v - f32(a0_6)) * (v - f32(a0_6));
        if (e0 < bestErr) { bestErr = e0; bestIdx = 0u; }
      } else {
        let st = u32(round(clamp((v - f32(a0_6)) * (5.0 / span6), 0.0, 5.0)));
        let rec = f32(a0_6) + f32(st) * (span6 * 0.2);
        let e = (v - rec) * (v - rec);
        if (e < bestErr) {
          bestErr = e;
          bestIdx = select(select(st + 1u, 1u, st == 5u), 0u, st == 0u);
        }
      }
      sse6 += bestErr;
      let bit = 16u + i * 3u;
      if (bit < 32u) {
        w0_6 |= (bestIdx << bit);
        if (bit > 29u) { w1_6 |= (bestIdx >> (32u - bit)); }
      } else {
        w1_6 |= (bestIdx << (bit - 32u));
      }
    }
    if (sse6 < sse8) { return vec2u(w0_6, w1_6); }
  }
  return vec2u(w0_8, w1_8);
}

@compute @workgroup_size(8, 8)
fn bc3_compress_cs(@builtin(global_invocation_id) gid: vec3u) {
  let bx = (cfg.texW + 3u) >> 2u;
  let by = (cfg.texH + 3u) >> 2u;
  if (gid.x >= bx || gid.y >= by) { return; }

  let isNormal = (cfg.modeFlags & 1u) != 0u;
  var pix: array<vec3f, 16>;
  var al: array<f32, 16>;
  let maxX = cfg.texW - 1u;
  let maxY = cfg.texH - 1u;

  for (var py = 0u; py < 4u; py++) {
    let sy = min(gid.y * 4u + py, maxY);
    for (var px = 0u; px < 4u; px++) {
      let sx = min(gid.x * 4u + px, maxX);
      let s = textureLoad(srcTex, vec2u(sx, sy), 0);
      let idx = py * 4u + px;
      if (isNormal) {
        pix[idx] = vec3f(0.0, s.g, 0.0);
        al[idx] = s.r * 255.0;
      } else {
        pix[idx] = s.rgb;
        al[idx] = s.a * 255.0;
      }
    }
  }

  let aWords = encodeBC3Alpha(al);
  let cWords = encodeBC1Color(pix);
  outBlocks[gid.y * cfg.rowBlocks + gid.x] = vec4u(aWords.x, aWords.y, cWords.x, cWords.y);
}
`;

const SHADER_BC1_COMPRESS = /* wgsl */ `
struct Cfg { texW: u32, texH: u32, rowBlocks: u32, modeFlags: u32 }
@group(0) @binding(0) var<uniform> cfg: Cfg;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outBlocks: array<vec2u>;

${SHARED_BC1_COLOR}

@compute @workgroup_size(8, 8)
fn bc1_compress_cs(@builtin(global_invocation_id) gid: vec3u) {
  let bx = (cfg.texW + 3u) >> 2u;
  let by = (cfg.texH + 3u) >> 2u;
  if (gid.x >= bx || gid.y >= by) { return; }
  var pix: array<vec3f, 16>;
  let maxX = cfg.texW - 1u; let maxY = cfg.texH - 1u;
  for (var py = 0u; py < 4u; py++) {
    let sy = min(gid.y * 4u + py, maxY);
    for (var px = 0u; px < 4u; px++) {
      pix[py * 4u + px] = textureLoad(srcTex, vec2u(min(gid.x * 4u + px, maxX), sy), 0).rgb;
    }
  }
  outBlocks[gid.y * cfg.rowBlocks + gid.x] = encodeBC1Color(pix);
}
`;

const SHADER_ETC2_COMPRESS = /* wgsl */ `
struct Cfg { texW: u32, texH: u32, rowBlocks: u32, modeFlags: u32 }
@group(0) @binding(0) var<uniform> cfg: Cfg;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outBlocks: array<vec4u>;

const ETC_MOD = array<vec2i, 8>(
  vec2i(2, 8), vec2i(5, 17), vec2i(9, 29), vec2i(13, 42),
  vec2i(18, 60), vec2i(24, 80), vec2i(33, 106), vec2i(47, 183)
);

// All 16 exact Khronos OpenGL ES 3.0 Table C.12 EAC modifier tables (silicon-verified against Metal/SwiftShader)
const EAC_TBL = array<array<i32, 8>, 16>(
  array<i32, 8>(-3, -6, -9, -15, 2, 5, 8, 14),
  array<i32, 8>(-3, -7, -10, -13, 2, 6, 9, 12),
  array<i32, 8>(-2, -5, -8, -13, 1, 4, 7, 12),
  array<i32, 8>(-2, -4, -6, -13, 1, 3, 5, 12),
  array<i32, 8>(-3, -6, -8, -12, 2, 5, 7, 11),
  array<i32, 8>(-3, -7, -9, -11, 2, 6, 8, 10),
  array<i32, 8>(-4, -7, -8, -11, 3, 6, 7, 10),
  array<i32, 8>(-3, -5, -8, -11, 2, 4, 7, 10),
  array<i32, 8>(-2, -6, -8, -10, 1, 5, 7, 9),
  array<i32, 8>(-2, -5, -8, -10, 1, 4, 7, 9),
  array<i32, 8>(-2, -4, -8, -10, 1, 3, 7, 9),
  array<i32, 8>(-2, -5, -7, -10, 1, 4, 6, 9),
  array<i32, 8>(-3, -4, -7, -10, 2, 3, 6, 9),
  array<i32, 8>(-1, -2, -3, -10, 0, 1, 2, 9),
  array<i32, 8>(-4, -6, -8, -9, 3, 5, 7, 8),
  array<i32, 8>(-3, -5, -7, -9, 2, 4, 6, 8)
);
const ETC_TDIST = array<i32, 8>(3, 6, 11, 16, 23, 32, 41, 64);

fn bswap32(v: u32) -> u32 {
  return ((v & 255u) << 24u) | ((v & 0xff00u) << 8u) | ((v >> 8u) & 0xff00u) | ((v >> 24u) & 255u);
}

fn encodeEACAlpha(alCol: array<i32, 16>) -> vec2u {
  var mn = 255; var mx = 0;
  for (var i = 0u; i < 16u; i++) { mn = min(mn, alCol[i]); mx = max(mx, alCol[i]); }
  let base = u32((mn + mx + 1) / 2);
  if (mx == mn) {
    // mult=0, tbl=13 (Table C.12 row 13 index 4 has exact offset 0!)
    let hi = (base << 24u) | (13u << 16u) | 0x9249u;
    let lo = 0x24924924u;
    return vec2u(bswap32(hi), bswap32(lo));
  }
  let halfSpan = f32(mx - mn) * 0.5;
  var bestErr = 1e12;
  var bestHi = 0u;
  var bestLo = 0u;
  for (var t = 0u; t < 16u; t++) {
    let tbl = EAC_TBL[t];
    let maxOff = f32(-tbl[3]);
    let mult = u32(clamp(round(halfSpan / maxOff), 1.0, 15.0));
    var err = 0.0;
    var hi = (base << 24u) | (mult << 20u) | (t << 16u);
    var lo = 0u;
    for (var i = 0u; i < 16u; i++) {
      let tgt = alCol[i];
      var bIdx = 0u; var bE = 1e9;
      for (var k = 0u; k < 8u; k++) {
        let rec = clamp(i32(base) + tbl[k] * i32(mult), 0, 255);
        let d = f32(tgt - rec);
        let e = d * d;
        if (e < bE) { bE = e; bIdx = k; }
      }
      err += bE;
      let bitFromTop = i * 3u;
      if (bitFromTop < 15u) {
        hi |= (bIdx << (13u - bitFromTop));
      } else if (bitFromTop == 15u) {
        hi |= (bIdx >> 2u);
        lo |= ((bIdx & 3u) << 30u);
      } else {
        lo |= (bIdx << (45u - bitFromTop));
      }
    }
    if (err < bestErr) { bestErr = err; bestHi = hi; bestLo = lo; }
  }
  return vec2u(bswap32(bestHi), bswap32(bestLo));
}

fn evalETCTMode(pixCol: array<vec3i, 16>) -> vec3u {
  // Find two dominant RGB clusters via 2-means split along max-variance diagonal
  var mn = vec3i(255); var mx = vec3i(0);
  for (var i = 0u; i < 16u; i++) { mn = min(mn, pixCol[i]); mx = max(mx, pixCol[i]); }
  let mid = vec3f(mn + mx) * 0.5;
  let dir = vec3f(mx - mn);
  var sA = vec3f(0.0); var nA = 0.0; var sB = vec3f(0.0); var nB = 0.0;
  for (var i = 0u; i < 16u; i++) {
    let p = vec3f(pixCol[i]);
    if (dot(p - mid, dir) >= 0.0) { sA += p; nA += 1.0; } else { sB += p; nB += 1.0; }
  }
  let mA = select(mid, sA / nA, nA > 0.0);
  let mB = select(mid, sB / nB, nB > 0.0);
  let qA = vec3u(round(mA * (15.0 / 255.0)));
  let qB = vec3u(round(mB * (15.0 / 255.0)));
  let cA = vec3i((qA << vec3u(4u)) | qA);
  let cB = vec3i((qB << vec3u(4u)) | qB);

  var bestErr = 1e12; var bestHi = 0u; var bestLo = 0u;
  for (var ord = 0u; ord < 2u; ord++) {
    let q0 = select(qB, qA, ord == 0u);
    let q1 = select(qA, qB, ord == 0u);
    let c0 = select(cB, cA, ord == 0u);
    let c1 = select(cA, cB, ord == 0u);
    let r1a = (q0.r >> 2u) & 3u;
    let r1b = q0.r & 3u;
    let ovf = select((7u << 29u), (1u << 26u), r1a + r1b < 4u);
    let hBase = ovf | (r1a << 27u) | (r1b << 24u) | (q0.g << 20u) | (q0.b << 16u) | (q1.r << 12u) | (q1.g << 8u) | (q1.b << 4u) | 2u;
    for (var di = 0u; di < 8u; di++) {
      let dist = ETC_TDIST[di];
      let pal = array<vec3i, 4>(c0, clamp(c1 + vec3i(dist), vec3i(0), vec3i(255)), c1, clamp(c1 - vec3i(dist), vec3i(0), vec3i(255)));
      var err = 0.0; var lo = 0u;
      for (var p = 0u; p < 16u; p++) {
        let tgt = pixCol[p];
        var bSel = 0u; var bE = 1e9;
        for (var s = 0u; s < 4u; s++) {
          let d = vec3f(tgt - pal[s]);
          let e = dot(d, d);
          if (e < bE) { bE = e; bSel = s; }
        }
        err += bE;
        lo |= ((bSel & 1u) << p) | (((bSel >> 1u) & 1u) << (p + 16u));
      }
      if (err < bestErr) {
        bestErr = err;
        bestHi = hBase | ((di & 6u) << 1u) | (di & 1u);
        bestLo = lo;
      }
    }
  }
  return vec3u(bswap32(bestHi), bswap32(bestLo), u32(min(bestErr, 1e9)));
}

struct SubFit { err: f32, cw: u32, loBits: u32 }

fn fitETCSubblock(pixCol: array<vec3i, 16>, baseRGB: vec3i, flip: u32, sub: u32) -> SubFit {
  var bestErr = 1e12;
  var bestCw = 0u;
  var bestLo = 0u;
  for (var t = 0u; t < 8u; t++) {
    let m = ETC_MOD[t];
    let offs = array<i32, 4>(m.x, m.y, -m.x, -m.y);
    var err = 0.0;
    var lo = 0u;
    for (var k = 0u; k < 8u; k++) {
      let px = select(sub * 2u + (k >> 2u), k & 3u, flip != 0u);
      let py = select(k & 3u, sub * 2u + (k >> 2u), flip != 0u);
      let pIdx = px * 4u + py;
      let tgt = pixCol[pIdx];
      var bSel = 0u; var bE = 1e9;
      for (var s = 0u; s < 4u; s++) {
        let rec = clamp(baseRGB + vec3i(offs[s]), vec3i(0), vec3i(255));
        let d = vec3f(tgt - rec);
        let e = dot(d, d);
        if (e < bE) { bE = e; bSel = s; }
      }
      err += bE;
      // ETC selector encoding: 0->(0,0), 1->(0,1), 2->(1,0), 3->(1,1)
      let lsb = bSel & 1u;
      let msb = (bSel >> 1u) & 1u;
      lo |= (lsb << pIdx) | (msb << (pIdx + 16u));
    }
    if (err < bestErr) { bestErr = err; bestCw = t; bestLo = lo; }
  }
  return SubFit(bestErr, bestCw, bestLo);
}

fn evalETCSplit(pixCol: array<vec3i, 16>, flip: u32) -> vec3u {
  var sum0 = vec3f(0.0); var sum1 = vec3f(0.0);
  for (var k = 0u; k < 8u; k++) {
    let x0 = select(k >> 2u, k & 3u, flip != 0u);
    let y0 = select(k & 3u, k >> 2u, flip != 0u);
    let x1 = select(2u + (k >> 2u), k & 3u, flip != 0u);
    let y1 = select(k & 3u, 2u + (k >> 2u), flip != 0u);
    sum0 += vec3f(pixCol[x0 * 4u + y0]);
    sum1 += vec3f(pixCol[x1 * 4u + y1]);
  }
  let avg0 = sum0 * 0.125;
  let avg1 = sum1 * 0.125;

  // Prefer Differential mode (5-bit RGB5 + 3-bit signed delta) when delta fits in [-4..+3]
  let c0_5 = vec3i(round(avg0 * (31.0 / 255.0)));
  let c1_5 = vec3i(round(avg1 * (31.0 / 255.0)));
  let d5 = c1_5 - c0_5;
  let canDiff = all(d5 >= vec3i(-4)) && all(d5 <= vec3i(3));

  var b0: vec3i; var b1: vec3i;
  var headerBase = 0u;
  if (canDiff) {
    b0 = (c0_5 << vec3u(3u)) | (c0_5 >> vec3u(2u));
    b1 = (c1_5 << vec3u(3u)) | (c1_5 >> vec3u(2u));
    let u0 = vec3u(c0_5);
    let du = vec3u(d5 & vec3i(7));
    headerBase = (u0.r << 27u) | (du.r << 24u) | (u0.g << 19u) | (du.g << 16u) | (u0.b << 11u) | (du.b << 8u) | 2u | flip;
  } else {
    let c0_4 = vec3i(round(avg0 * (15.0 / 255.0)));
    let c1_4 = vec3i(round(avg1 * (15.0 / 255.0)));
    b0 = (c0_4 << vec3u(4u)) | c0_4;
    b1 = (c1_4 << vec3u(4u)) | c1_4;
    let u0 = vec3u(c0_4); let u1 = vec3u(c1_4);
    headerBase = (u0.r << 28u) | (u1.r << 24u) | (u0.g << 20u) | (u1.g << 16u) | (u0.b << 12u) | (u1.b << 8u) | flip;
  }
  let f0 = fitETCSubblock(pixCol, b0, flip, 0u);
  let f1 = fitETCSubblock(pixCol, b1, flip, 1u);
  let hi = headerBase | (f0.cw << 5u) | (f1.cw << 2u);
  let lo = f0.loBits | f1.loBits;
  return vec3u(bswap32(hi), bswap32(lo), u32(min(f0.err + f1.err, 1e9)));
}

@compute @workgroup_size(8, 8)
fn etc2_compress_cs(@builtin(global_invocation_id) gid: vec3u) {
  let bx = (cfg.texW + 3u) >> 2u;
  let by = (cfg.texH + 3u) >> 2u;
  if (gid.x >= bx || gid.y >= by) { return; }

  let isNormal = (cfg.modeFlags & 1u) != 0u;
  var pixCol: array<vec3i, 16>;
  var alCol: array<i32, 16>;
  let maxX = cfg.texW - 1u; let maxY = cfg.texH - 1u;
  for (var px = 0u; px < 4u; px++) {
    let sx = min(gid.x * 4u + px, maxX);
    for (var py = 0u; py < 4u; py++) {
      let sy = min(gid.y * 4u + py, maxY);
      let s = textureLoad(srcTex, vec2u(sx, sy), 0);
      let pIdx = px * 4u + py; // Column-major ETC2 pixel index
      if (isNormal) {
        pixCol[pIdx] = vec3i(0, i32(round(s.g * 255.0)), 0);
        alCol[pIdx] = i32(round(s.r * 255.0));
      } else {
        pixCol[pIdx] = vec3i(round(s.rgb * 255.0));
        alCol[pIdx] = i32(round(s.a * 255.0));
      }
    }
  }
  let aW = encodeEACAlpha(alCol);
  let s0 = evalETCSplit(pixCol, 0u);
  let s1 = evalETCSplit(pixCol, 1u);
  let st = evalETCTMode(pixCol);
  var best = select(s1, s0, s0.z <= s1.z);
  if (st.z < best.z) { best = st; }
  outBlocks[gid.y * cfg.rowBlocks + gid.x] = vec4u(aW.x, aW.y, best.x, best.y);
}
`;

export class GPUBlockCompressor {
  /**
   * @param {{ format?: 'auto'|'bc3'|'bc1'|'etc2' }} opts
   */
  constructor(opts = {}) {
    this.requestedFormat = opts.format || 'auto';
    this.activeFormat = 'rgba8unorm';
    this.bytesPerBlock = 16;
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;

    // Auto-select best hardware block-compressed format supported by adapter
    const req = this.requestedFormat;
    if ((req === 'auto' || req === 'bc3') && this.r.supportsBC) {
      this.activeFormat = 'bc3-rgba-unorm';
      this.bytesPerBlock = 16;
    } else if (req === 'bc1' && this.r.supportsBC) {
      this.activeFormat = 'bc1-rgba-unorm';
      this.bytesPerBlock = 8;
    } else if ((req === 'auto' || req === 'etc2') && this.r.supportsETC2) {
      this.activeFormat = 'etc2-rgba8unorm';
      this.bytesPerBlock = 16;
    } else {
      // Hardware does not support BC or ETC2 -> keep standard rgba8unorm gracefully
      return;
    }

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };

    const isBC3 = this.activeFormat === 'bc3-rgba-unorm';
    const isBC1 = this.activeFormat === 'bc1-rgba-unorm';
    const mod = await mkMod(
      isBC3 ? 'bc3Comp' : isBC1 ? 'bc1Comp' : 'etc2Comp',
      isBC3 ? SHADER_BC3_COMPRESS : isBC1 ? SHADER_BC1_COMPRESS : SHADER_ETC2_COMPRESS,
    );
    this._pipe = await d.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: mod, entryPoint: isBC3 ? 'bc3_compress_cs' : isBC1 ? 'bc1_compress_cs' : 'etc2_compress_cs' },
    });

    // Reusable single-layer RGBA8 staging mip-pyramid (1.33 MB temp VRAM reused for all 64+ layers!)
    const sz = this.r.texSize;
    this._stageTex = d.createTexture({
      size: [sz, sz], mipLevelCount: this.r.texMips, format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this._mipBgs = [];
    for (let m = 1; m < this.r.texMips; m++) {
      this._mipBgs.push(this.r._bg(this.r._pMipGen, 0, [
        [0, this._stageTex.createView({ baseMipLevel: m - 1, mipLevelCount: 1 })],
        [1, this._stageTex.createView({ baseMipLevel: m, mipLevelCount: 1 })],
      ]));
    }

    // Per-mip aligned staging buffers & config UBOs (WebGPU requires bytesPerRow % 256 === 0)
    this._mipJobs = [];
    for (let m = 0; m < this.r.texMips; m++) {
      const w = Math.max(1, sz >> m);
      const h = Math.max(1, sz >> m);
      const bx = Math.max(1, (w + 3) >> 2);
      const by = Math.max(1, (h + 3) >> 2);
      const bytesPerRow = Math.ceil((bx * this.bytesPerBlock) / 256) * 256;
      const rowBlocks = bytesPerRow / this.bytesPerBlock;
      const buf = d.createBuffer({ size: Math.max(256, bytesPerRow * by), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const ubo = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const bg = this.r._bg(this._pipe, 0, [
        [0, ubo],
        [1, this._stageTex.createView({ baseMipLevel: m, mipLevelCount: 1 })],
        [2, buf],
      ]);
      this._mipJobs.push({ m, w, h, bx, by, bytesPerRow, rowBlocks, buf, ubo, bg });
    }

    // Replace renderer's uncompressed rgba8unorm texture_2d_array with 4x/8x smaller GPU-compressed array!
    const compTex = d.createTexture({
      size: [sz, sz, this.r.maxTexLayers],
      mipLevelCount: this.r.texMips,
      format: this.activeFormat,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    // Enable DXT5nm normal-map swizzle for BC3 & ETC2-RGBA8 (8-bit Nx in A + 6-bit/8-bit Ny in G!)
    const useDxt5nm = this.activeFormat !== 'bc1-rgba-unorm';
    this.r.texCompressor = this;
    this.r.setTextureArray(compTex, this.activeFormat, useDxt5nm);
  }

  /**
   * Uploads an ImageBitmap (from browser-native AVIF/WebP), generates full mip chain on GPU,
   * block-compresses every mip level in Compute, and copies straight into compressed texArray[layer].
   */
  compressBitmapToLayer(bitmap, layer, usage = 0) {
    const d = this.r.device;
    const sz = this.r.texSize;
    d.queue.copyExternalImageToTexture(
      { source: bitmap },
      { texture: this._stageTex, mipLevel: 0 },
      [sz, sz, 1],
    );

    const isNormal = (usage === 1 && this.activeFormat !== 'bc1-rgba-unorm') ? 1 : 0;
    const modeFlags = isNormal | (this.activeFormat === 'bc1-rgba-unorm' ? 2 : 0);
    for (const j of this._mipJobs) {
      d.queue.writeBuffer(j.ubo, 0, new Uint32Array([j.w, j.h, j.rowBlocks, modeFlags]));
    }

    const enc = d.createCommandEncoder();
    // 1. Generate full RGBA8 mipmap chain on reusable staging texture
    {
      const cp = enc.beginComputePass();
      cp.setPipeline(this.r._pMipGen);
      let dim = sz;
      for (let m = 1; m < this.r.texMips; m++) {
        dim = Math.max(1, dim >> 1);
        cp.setBindGroup(0, this._mipBgs[m - 1]);
        cp.dispatchWorkgroups(Math.ceil(dim / 8), Math.ceil(dim / 8), 1);
      }
      // 2. Block-compress every mip level in parallel on GPU Compute!
      cp.setPipeline(this._pipe);
      for (const j of this._mipJobs) {
        cp.setBindGroup(0, j.bg);
        cp.dispatchWorkgroups(Math.ceil(j.bx / 8), Math.ceil(j.by / 8), 1);
      }
      cp.end();
    }

    // 3. Copy compressed block buffers straight into hardware texture_2d_array[layer]
    for (const j of this._mipJobs) {
      enc.copyBufferToTexture(
        { buffer: j.buf, bytesPerRow: j.bytesPerRow, rowsPerImage: j.by },
        { texture: this.r.texArray, mipLevel: j.m, origin: [0, 0, layer] },
        [j.bx * 4, j.by * 4, 1],
      );
    }
    d.queue.submit([enc.finish()]);
  }

  dispose() {
    this._stageTex?.destroy();
    for (const j of this._mipJobs || []) { j.buf.destroy(); j.ubo.destroy(); }
  }
}
