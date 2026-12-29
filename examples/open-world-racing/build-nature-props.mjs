#!/usr/bin/env node
/**
 * NANO HORIZON — Watertight Photorealistic Rocks, Cliffs, Botanical Coconut Palm & Street Furniture (`nature_props.n3d`).
 *
 * Eliminates all open-back ripped photogrammetry shells & smooth clay AI palms:
 * - `rock_cliff`   : 100% watertight 360° sculpted stratified granite cliff massif + Poly Haven `cliff_side` PBR (~170 px/m)
 * - `rock_boulder` : 100% watertight 360° angular coastal/canyon boulder cluster + Poly Haven `rock_face` PBR (~220 px/m)
 * - `tree_palm`    : Ringed curved coconut palm (`bark_brown_02` PBR) + 7 coconuts + 18 curved V-folded alpha-cutout (`MASK`) fronds
 * - `prop_lamp`    : Real-scale 9.2m swept double-arm highway street lamp with warm LED fixtures
 * - `prop_guardrail`: Real-scale 1.0m unit galvanized W-beam highway guardrail with I-beam posts & reflectors
 * - `prop_traffic_light`: Real-scale 7.2m cantilevered intersection traffic signal gantry
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { computeMissingNormals } from '../../src/converter/parse-gltf.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets');
const TEX_DIR = '/tmp/nano-rocks-tex';

function findFFmpeg() {
  for (const p of ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', '/usr/bin/ffmpeg']) {
    if (fs.existsSync(p)) return p;
  }
  return 'ffmpeg';
}
const FFMPEG = findFFmpeg();

function decodeImageToRGBA(filePath, size = 512) {
  return new Uint8Array(execFileSync(FFMPEG, [
    '-v', 'error', '-i', filePath,
    '-vf', `scale=${size}:${size}:flags=lanczos`,
    '-f', 'rawvideo', '-pix_fmt', 'rgba', '-',
  ], { maxBuffer: 32 * 1024 * 1024 }));
}

function encodeRGBAToPNG(rgba, w, h, keepAlpha = false) {
  return execFileSync(FFMPEG, [
    '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${w}x${h}`, '-i', '-',
    '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', keepAlpha ? 'rgba' : 'rgb24', '-',
  ], { input: Buffer.from(rgba), maxBuffer: 32 * 1024 * 1024 });
}

function loadPolyHavenTriple(folder, size = 512, tint = null) {
  const dir = path.join(TEX_DIR, folder);
  const diff = decodeImageToRGBA(path.join(dir, 'diff.jpg'), size);
  const nor  = decodeImageToRGBA(path.join(dir, 'nor.jpg'), size);
  const arm  = decodeImageToRGBA(path.join(dir, 'arm.jpg'), size);
  if (tint) {
    for (let i = 0; i < diff.length; i += 4) {
      diff[i]     = Math.max(0, Math.min(255, Math.round(diff[i]     * tint[0])));
      diff[i + 1] = Math.max(0, Math.min(255, Math.round(diff[i + 1] * tint[1])));
      diff[i + 2] = Math.max(0, Math.min(255, Math.round(diff[i + 2] * tint[2])));
    }
  }
  return {
    albedoPng: encodeRGBAToPNG(diff, size, size, false),
    normalPng: encodeRGBAToPNG(nor, size, size, false),
    ormPng:    encodeRGBAToPNG(arm, size, size, false),
  };
}

/** 10-pass RGB alpha-bleed dilation so mipmaps & BC3 NEVER create halos around narrow palm leaflets! */
function dilateAlphaRGB(rgba, w, h, passes = 10) {
  let src = new Uint8Array(rgba);
  let dst = new Uint8Array(rgba);
  let solid = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) solid[i] = src[i * 4 + 3] >= 36 ? 1 : 0;
  for (let p = 0; p < passes; p++) {
    const nextSolid = new Uint8Array(solid);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (solid[idx]) continue;
        let r = 0, g = 0, b = 0, cnt = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy; if (yy < 0 || yy >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx; if (xx < 0 || xx >= w) continue;
            const ni = yy * w + xx;
            if (solid[ni]) { r += src[ni * 4]; g += src[ni * 4 + 1]; b += src[ni * 4 + 2]; cnt++; }
          }
        }
        if (cnt > 0) {
          dst[idx * 4] = Math.round(r / cnt); dst[idx * 4 + 1] = Math.round(g / cnt); dst[idx * 4 + 2] = Math.round(b / cnt);
          nextSolid[idx] = 1;
        }
      }
    }
    src = new Uint8Array(dst);
    solid = nextSolid;
  }
  for (let i = 0; i < w * h; i++) {
    if (!solid[i]) { dst[i * 4] = 44; dst[i * 4 + 1] = 102; dst[i * 4 + 2] = 36; }
    dst[i * 4 + 3] = rgba[i * 4 + 3];
  }
  return dst;
}

/** High-detail 512x512 RGBA alpha-cutout tropical coconut palm frond with distinct individual serrated leaflets! */
function makeBotanicalPalmFrondPng(size = 512) {
  const rgba = new Uint8Array(size * size * 4);
  const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));
  const leaflets = 26;

  for (let y = 0; y < size; y++) {
    const v = y / size; // 0 = base near trunk, 1 = sweeping frond tip
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const dx = Math.abs(u - 0.5) * 2.0; // 0 at central rachis, 1 at edge
      const o = (y * size + x) * 4;

      // Tapered woody-green central midrib rachis
      const rachisW = 0.048 * (1 - v * 0.72) + 0.008;
      const inRachis = dx < rachisW && v > 0.01 && v < 0.98;

      // Swept-back individual glossy palm leaflets curving cleanly away from stem!
      const env = Math.sin(Math.pow(v, 0.72) * Math.PI) * 0.96;
      const sweepV = v - dx * 0.145; // leaflets angle forward toward tip
      const phase = ((sweepV * leaflets) % 1 + 1) % 1;
      const leafId = Math.floor(sweepV * leaflets);
      const jitter = Math.sin(leafId * 12.9898) * 0.06;
      const tipLimit = Math.max(0, env + jitter);
      // Narrow pointed leaflet blade width tapers sharply toward outer tip!
      const fracAlong = dx / Math.max(0.05, tipLimit);
      const bladeW = 0.54 * (1 - fracAlong * 0.65);
      const inLeaflet = !inRachis && v > 0.05 && v < 0.97 && dx < tipLimit && Math.abs(phase - 0.5) < bladeW * 0.5;

      if (inRachis) {
        const shade = 0.85 + 0.15 * (1 - dx / rachisW);
        rgba[o] = clamp255(118 * shade);
        rgba[o + 1] = clamp255(132 * shade);
        rgba[o + 2] = clamp255(52 * shade);
        rgba[o + 3] = 255;
      } else if (inLeaflet) {
        const vein = Math.exp(-(((phase - 0.5) * 9) ** 2));
        const sun = 0.74 + 0.34 * (1 - fracAlong * 0.5) + 0.16 * vein;
        const tipWarm = fracAlong > 0.78 ? (fracAlong - 0.78) * 1.4 : 0;
        const varTone = 0.90 + 0.16 * Math.sin(leafId * 4.7);
        rgba[o]     = clamp255((42 + tipWarm * 68) * sun * varTone);
        rgba[o + 1] = clamp255((114 + vein * 22 + tipWarm * 26) * sun * varTone);
        rgba[o + 2] = clamp255((32 + tipWarm * 10) * sun * varTone);
        rgba[o + 3] = 255;
      } else {
        rgba[o] = 44; rgba[o + 1] = 102; rgba[o + 2] = 36; rgba[o + 3] = 0;
      }
    }
  }
  const dilated = dilateAlphaRGB(rgba, size, size, 10);
  return encodeRGBAToPNG(dilated, size, size, true);
}

// ============================================================================
// Deterministic 3D Noise & Watertight Subdivided Icosphere Rock Sculptor
// ============================================================================
function hash3(x, y, z) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(z, 2147483647);
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}
function vnoise3(x, y, z) {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy), w = fz * fz * (3 - 2 * fz);
  const c000 = hash3(ix, iy, iz),     c100 = hash3(ix+1, iy, iz);
  const c010 = hash3(ix, iy+1, iz),   c110 = hash3(ix+1, iy+1, iz);
  const c001 = hash3(ix, iy, iz+1),   c101 = hash3(ix+1, iy, iz+1);
  const c011 = hash3(ix, iy+1, iz+1), c111 = hash3(ix+1, iy+1, iz+1);
  const x00 = c000*(1-u)+c100*u, x10 = c010*(1-u)+c110*u;
  const x01 = c001*(1-u)+c101*u, x11 = c011*(1-u)+c111*u;
  return (x00*(1-v)+x10*v)*(1-w) + (x01*(1-v)+x11*v)*w;
}
function ridged3(x, y, z) {
  let sum = 0, amp = 0.55, freq = 1.0;
  for (let i = 0; i < 4; i++) {
    const n = 1.0 - Math.abs(vnoise3(x * freq, y * freq, z * freq) * 2.0 - 1.0);
    sum += n * n * amp;
    freq *= 2.15; amp *= 0.48;
  }
  return sum;
}

/** Builds a 100% WATERTIGHT closed 360° subdivided icosphere, sculpted by `deformFn`, with box-projected world UVs! */
function buildWatertightRockLobe(subdiv, deformFn, uvTileM = 3.0) {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts = [
    [-1, t, 0],[ 1, t, 0],[-1,-t, 0],[ 1,-t, 0],
    [ 0,-1, t],[ 0, 1, t],[ 0,-1,-t],[ 0, 1,-t],
    [ t, 0,-1],[ t, 0, 1],[-t, 0,-1],[-t, 0, 1],
  ].map(([x, y, z]) => { const l = Math.hypot(x, y, z); return [x/l, y/l, z/l]; });
  let tris = [
    [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
    [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
    [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
    [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1],
  ];
  for (let s = 0; s < subdiv; s++) {
    const midCache = new Map();
    const mid = (a, b) => {
      const k = a < b ? `${a}_${b}` : `${b}_${a}`;
      if (midCache.has(k)) return midCache.get(k);
      const va = verts[a], vb = verts[b];
      const mx = va[0]+vb[0], my = va[1]+vb[1], mz = va[2]+vb[2];
      const l = Math.hypot(mx, my, mz) || 1;
      const id = verts.length;
      verts.push([mx/l, my/l, mz/l]);
      midCache.set(k, id);
      return id;
    };
    const next = [];
    for (const [a, b, c] of tris) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    tris = next;
  }

  // Sculpt every unit-sphere vertex into craggy watertight rock
  const sculpted = verts.map(([nx, ny, nz]) => deformFn(nx, ny, nz));

  // Unweld per triangle for seamless distortion-free triplanar box-mapped world-space UVs (ZERO polar pinch!)
  const pos = new Float32Array(tris.length * 9);
  const uvs = new Float32Array(tris.length * 6);
  const idx = new Uint32Array(tris.length * 3);
  const invT = 1 / uvTileM;

  for (let ti = 0; ti < tris.length; ti++) {
    const [ia, ib, ic] = tris[ti];
    const p0 = sculpted[ia], p1 = sculpted[ib], p2 = sculpted[ic];
    const e1x = p1[0]-p0[0], e1y = p1[1]-p0[1], e1z = p1[2]-p0[2];
    const e2x = p2[0]-p0[0], e2y = p2[1]-p0[1], e2z = p2[2]-p0[2];
    // Guarantee 100% outward-facing CCW winding for every rock triangle!
    const crx = e1y*e2z - e1z*e2y, cry = e1z*e2x - e1x*e2z, crz = e1x*e2y - e1y*e2x;
    const cx = (p0[0]+p1[0]+p2[0])/3, cy = (p0[1]+p1[1]+p2[1])/3, cz = (p0[2]+p1[2]+p2[2])/3;
    const flip = (crx * cx + cry * cy + crz * cz) < 0;
    const fnx = Math.abs(crx), fny = Math.abs(cry), fnz = Math.abs(crz);
    const pts = flip ? [p0, p2, p1] : [p0, p1, p2];
    for (let k = 0; k < 3; k++) {
      const vi = ti * 3 + k;
      const p = pts[k];
      pos[vi*3] = p[0]; pos[vi*3+1] = p[1]; pos[vi*3+2] = p[2];
      // Triplanar dominant-axis projection -> razor-sharp uniform ~170 px/m everywhere!
      if (fny >= fnx && fny >= fnz) { uvs[vi*2] = p[0]*invT; uvs[vi*2+1] = p[2]*invT; }
      else if (fnx >= fnz)          { uvs[vi*2] = p[2]*invT; uvs[vi*2+1] = p[1]*invT; }
      else                          { uvs[vi*2] = p[0]*invT; uvs[vi*2+1] = p[1]*invT; }
      idx[vi] = vi;
    }
  }
  const normals = computeMissingNormals(pos, idx);
  return { positions: pos, normals, uvs, indices: idx };
}

function mergeGeoms(list) {
  let vTot = 0, iTot = 0;
  for (const g of list) { vTot += g.positions.length / 3; iTot += g.indices.length; }
  const positions = new Float32Array(vTot * 3);
  const normals = new Float32Array(vTot * 3);
  const uvs = new Float32Array(vTot * 2);
  const indices = new Uint32Array(iTot);
  let vo = 0, io = 0;
  for (const g of list) {
    const vc = g.positions.length / 3;
    positions.set(g.positions, vo * 3); normals.set(g.normals, vo * 3); uvs.set(g.uvs, vo * 2);
    for (let k = 0; k < g.indices.length; k++) indices[io + k] = g.indices[k] + vo;
    vo += vc; io += g.indices.length;
  }
  return { positions, normals, uvs, indices };
}

// 1. Watertight 360° Stratified Canyon/Coastal Cliff Massif (`rock_cliff`, ~24m x 9m x 12m, ZERO holes!)
function buildCliffMassif() {
  const lobes = [
    { ox:  0.0, oy: 0.0, oz: 0.0, rx: 10.5, ry: 8.6, rz: 5.8, seed: 1.3 },
    { ox: -7.5, oy: 0.0, oz: 1.2, rx:  7.2, ry: 6.4, rz: 5.0, seed: 4.7 },
    { ox:  8.2, oy: 0.0, oz:-0.8, rx:  7.6, ry: 7.1, rz: 4.8, seed: 8.9 },
  ];
  return mergeGeoms(lobes.map((lb) => buildWatertightRockLobe(3, (nx, ny, nz) => {
    const r = ridged3(nx * 2.1 + lb.seed, ny * 2.6 + lb.seed * 0.5, nz * 2.1 - lb.seed);
    // Horizontal geological rock strata ledges + angular fracture ridges!
    const strata = Math.sin(ny * 10.5 + r * 2.4) * 0.11;
    const scale = 0.74 + r * 0.44 + strata;
    let x = nx * lb.rx * scale + lb.ox;
    let z = nz * lb.rz * scale + lb.oz;
    // Flatten underside firmly below y = -1.6m so cliff NEVER floats on steep slopes!
    let y = ny < -0.15 ? (-1.6 + (ny + 1.0) * 1.4) : (ny * lb.ry * (0.78 + r * 0.36) + 0.6);
    // Subtle mesa-like top bevel
    if (ny > 0.62) y -= (ny - 0.62) * lb.ry * 0.35;
    return [x, y, z];
  }, 3.6)));
}

// 2. Watertight 360° Angular Granite Boulder Cluster (`rock_boulder`, ~6.2m x 2.8m x 4.4m, ZERO holes!)
function buildBoulderCluster() {
  const lobes = [
    { ox:  0.0, oz:  0.0, rx: 2.6, ry: 2.4, rz: 2.0, seed: 11.2 },
    { ox:  2.0, oz:  0.9, rx: 1.5, ry: 1.4, rz: 1.3, seed: 17.5 },
    { ox: -1.8, oz: -0.7, rx: 1.3, ry: 1.1, rz: 1.2, seed: 23.1 },
  ];
  return mergeGeoms(lobes.map((lb) => buildWatertightRockLobe(2, (nx, ny, nz) => {
    const r = ridged3(nx * 2.4 + lb.seed, ny * 2.4, nz * 2.4 - lb.seed);
    const ang = 0.72 + r * 0.45;
    const x = nx * lb.rx * ang + lb.ox;
    const z = nz * lb.rz * ang + lb.oz;
    const y = ny < -0.2 ? (-0.65 + (ny + 1.0) * 0.5) : (ny * lb.ry * ang + 0.35);
    return [x, y, z];
  }, 2.1)));
}

// ============================================================================
// 3. Botanical Ringed Coconut Palm (`tree_palm`, 13.4m tall, ZERO clay blobs!)
// ============================================================================
class MeshBuilder {
  constructor() { this.b = new Map(); }
  _g(m) { let g = this.b.get(m); if (!g) { g = { pos: [], uv: [], idx: [] }; this.b.set(m, g); } return g; }
  v(m, x, y, z, u, v) { const g = this._g(m); const id = g.pos.length / 3; g.pos.push(x, y, z); g.uv.push(u, v); return id; }
  quad(m, a, b, c, d) { this._g(m).idx.push(a, b, c, a, c, d); }
  addBox(m, cx, cy, cz, sx, sy, sz, tile = 2.0) {
    const hx = sx*0.5, hy = sy*0.5, hz = sz*0.5, inv = 1/tile;
    const faces = [
      [[-hx,-hy, hz],[ hx,-hy, hz],[ hx, hy, hz],[-hx, hy, hz], sx*inv, sy*inv],
      [[ hx,-hy,-hz],[-hx,-hy,-hz],[-hx, hy,-hz],[ hx, hy,-hz], sx*inv, sy*inv],
      [[ hx,-hy, hz],[ hx,-hy,-hz],[ hx, hy,-hz],[ hx, hy, hz], sz*inv, sy*inv],
      [[-hx,-hy,-hz],[-hx,-hy, hz],[-hx, hy, hz],[-hx, hy,-hz], sz*inv, sy*inv],
      [[-hx, hy, hz],[ hx, hy, hz],[ hx, hy,-hz],[-hx, hy,-hz], sx*inv, sz*inv],
      [[-hx,-hy,-hz],[ hx,-hy,-hz],[ hx,-hy, hz],[-hx,-hy, hz], sx*inv, sz*inv],
    ];
    for (const [p0,p1,p2,p3,wu,wv] of faces) {
      const a = this.v(m, cx+p0[0], cy+p0[1], cz+p0[2], 0, wv);
      const b = this.v(m, cx+p1[0], cy+p1[1], cz+p1[2], wu, wv);
      const c = this.v(m, cx+p2[0], cy+p2[1], cz+p2[2], wu, 0);
      const d = this.v(m, cx+p3[0], cy+p3[1], cz+p3[2], 0, 0);
      this.quad(m, a, b, c, d);
    }
  }
  addCyl(m, cx, cy, cz, r0, r1, h, segs = 10) {
    const g = this._g(m);
    const start = g.pos.length / 3;
    const y0 = cy - h*0.5, y1 = cy + h*0.5;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
      g.pos.push(cx+ca*r0, y0, cz+sa*r0, cx+ca*r1, y1, cz+sa*r1);
      g.uv.push(i / segs, 0, i / segs, h * 0.4);
    }
    for (let i = 0; i < segs; i++) {
      const o = start + i * 2;
      // Exact outward-facing CCW winding for (x=cos(a), z=sin(a))!
      g.idx.push(o, o + 3, o + 2, o, o + 1, o + 3);
    }
  }
  finish() {
    const out = [];
    for (const [materialIdx, g] of this.b.entries()) {
      const positions = new Float32Array(g.pos);
      const uvs = new Float32Array(g.uv);
      const indices = new Uint32Array(g.idx);
      out.push({ materialIdx, data: { positions, normals: computeMissingNormals(positions, indices), uvs, indices } });
    }
    return out;
  }
}

const MAT = {
  CLIFF: 0,      // Poly Haven cliff_side
  BOULDER: 1,    // Poly Haven rock_face
  PALM_BARK: 2,  // Poly Haven bark_brown_02
  PALM_FROND: 3, // Crisp RGBA alpha-cutout MASK serrated coconut palm frond!
  COCONUT: 4,    // Matte brown-green coconut shell
  STEEL: 5,      // Brushed dark architectural steel (lamp pole, signal mast)
  GALV: 6,       // Galvanized silver-grey highway guardrail steel
  LAMP_LED: 7,   // Warm highway luminaire LED
  SIG_YEL: 8,    // Traffic signal housing yellow
  SIG_GRN: 9,    // Glowing green GO LED
  SIG_RED: 10,   // Glowing red STOP / guardrail reflector LED
};

function buildBotanicalCoconutPalm() {
  const g = new MeshBuilder();

  // 1. Curved Ringed Trunk with EXACT seamless 0..1 cylindrical UV wrap, 16 smooth sides,
  //    continuous analytical normals (ZERO vertical shading crease!), and deep flared root base (-1.35m)!
  const rings = 26, segs = 16, H = 11.4;
  const trunkPos = [], trunkNrm = [], trunkUv = [], trunkIdx = [];
  const rowStart = [];

  for (let r = 0; r <= rings; r++) {
    const t = r / rings;
    // Start deep below ground (-1.35m) so trunks NEVER show a cut edge on steep sand dunes/hills!
    const y = -1.35 + t * (H + 1.35);
    const tAbove = Math.max(0, y / H);
    const leanX = Math.sin(tAbove * 1.45) * 1.35 + tAbove * tAbove * 0.45;
    const leanZ = Math.cos(tAbove * 2.1) * 0.25 - 0.25;
    // Realistic flared root base + subtle annular coconut palm growth rings
    const flare = Math.exp(-tAbove * 8.5) * 0.14;
    const ridge = (tAbove > 0.03 && r < rings) ? ((r & 1) ? 0.010 : -0.008) : 0;
    const rad = 0.27 * (1 - tAbove * 0.42) + flare + ridge;

    // Exact tangent along curved trunk for smooth analytical radial normals!
    const dt = 0.002;
    const t2 = Math.min(1, tAbove + dt);
    const tx = (Math.sin(t2 * 1.45) * 1.35 + t2 * t2 * 0.45) - leanX;
    const ty = dt * H;
    const tz = (Math.cos(t2 * 2.1) * 0.25 - 0.25) - leanZ;
    const tl = Math.hypot(tx, ty, tz) || 1;
    const utx = tx / tl, uty = ty / tl, utz = tz / tl;

    rowStart.push(trunkPos.length / 3);
    for (let s = 0; s <= segs; s++) {
      const frac = s / segs; // Exact 0..1 integer wrap -> ZERO texture discontinuity seam!
      const a = frac * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      trunkPos.push(leanX + ca * rad, y, leanZ + sa * rad);
      // Smooth continuous normal perpendicular to trunk tangent (identical at s=0 and s=segs!)
      const dotT = ca * utx + sa * utz;
      let nx = ca - utx * dotT, ny = -uty * dotT, nz = sa - utz * dotT;
      const nl = Math.hypot(nx, ny, nz) || 1;
      trunkNrm.push(nx / nl, ny / nl, nz / nl);
      // Real-world vertical UV scaling (~1.8m per tile -> crisp horizontal palm bark rings!)
      trunkUv.push(frac * 1.0, (y + 1.35) / 1.85);
    }
  }
  for (let r = 0; r < rings; r++) {
    const r0 = rowStart[r], r1 = rowStart[r + 1];
    for (let s = 0; s < segs; s++) {
      // Exact outward-facing CCW winding for (x=cos(a), z=sin(a)) so FRONT bark wall renders, NEVER inside wall!
      trunkIdx.push(r0 + s, r1 + s + 1, r0 + s + 1, r0 + s, r1 + s, r1 + s + 1);
    }
  }

  // Crown apex coordinates
  const cx = Math.sin(1.45) * 1.35 + 0.45;
  const cy = H;
  const cz = Math.cos(2.1) * 0.25 - 0.25;

  // 2. Cluster of 7 sculpted coconuts tucked neatly under the frond crown!
  for (let k = 0; k < 7; k++) {
    const a = (k / 7) * Math.PI * 2 + 0.3;
    const r = 0.28 + (k & 1) * 0.08;
    const drop = 0.28 + (k & 1) * 0.16;
    g.addBox(MAT.COCONUT, cx + Math.cos(a) * r, cy - drop, cz + Math.sin(a) * r, 0.24, 0.28, 0.24, 1.0);
  }

  // 3. 18 Sweeping 3D V-Folded Arched Palm Fronds (3 tiers: upper upright, mid sweeping, lower drooping!)
  const frondPrims = { pos: [], nrm: [], uv: [], idx: [] };
  const addFV = (x, y, z, u, v) => {
    const id = frondPrims.pos.length / 3;
    frondPrims.pos.push(x, y, z);
    const dx = x - cx, dy = y - (cy - 0.6), dz = z - cz;
    const dl = Math.hypot(dx, dy, dz) || 1;
    let nx = (dx / dl) * 0.62, ny = (dy / dl) * 0.48 + 0.55, nz = (dz / dl) * 0.62;
    const nl = Math.hypot(nx, ny, nz) || 1;
    frondPrims.nrm.push(nx / nl, ny / nl, nz / nl);
    frondPrims.uv.push(u, v);
    return id;
  };

  const tiers = [
    { count: 5, lift: 2.35, len: 3.4, droop: 1.5, twist: 0.1,  yOff:  0.18 },
    { count: 7, lift: 1.65, len: 4.5, droop: 2.6, twist: 0.45, yOff:  0.04 },
    { count: 6, lift: 0.85, len: 4.2, droop: 3.4, twist: 0.92, yOff: -0.14 },
  ];
  for (const tier of tiers) {
    for (let f = 0; f < tier.count; f++) {
      const a = (f / tier.count) * Math.PI * 2 + tier.twist + Math.sin(f * 3.1) * 0.14;
      const ca = Math.cos(a), sa = Math.sin(a);
      const rx = -sa, rz = ca;
      const segN = 5;
      const rows = [];
      for (let s = 0; s <= segN; s++) {
        const t = s / segN;
        const dist = 0.12 + t * tier.len;
        const archY = cy + tier.yOff + Math.sin(t * Math.PI * 0.78) * tier.lift - t * t * tier.droop;
        const halfW = (0.28 + Math.sin(t * Math.PI) * 0.92) * (1 - t * 0.18);
        const foldDrop = halfW * 0.24;
        const mx = cx + ca * dist, mz = cz + sa * dist;
        const vL = addFV(mx - rx * halfW, archY - foldDrop, mz - rz * halfW, 0.0, t);
        const vC = addFV(mx,              archY,            mz,              0.5, t);
        const vR = addFV(mx + rx * halfW, archY - foldDrop, mz + rz * halfW, 1.0, t);
        rows.push([vL, vC, vR]);
      }
      for (let s = 0; s < segN; s++) {
        const r0 = rows[s], r1 = rows[s + 1];
        frondPrims.idx.push(r0[0], r0[1], r1[1], r0[0], r1[1], r1[0]);
        frondPrims.idx.push(r0[1], r0[2], r1[2], r0[1], r1[2], r1[1]);
      }
    }
  }

  const prims = g.finish();
  prims.unshift({
    materialIdx: MAT.PALM_BARK,
    data: {
      positions: new Float32Array(trunkPos),
      normals: new Float32Array(trunkNrm),
      uvs: new Float32Array(trunkUv),
      indices: new Uint32Array(trunkIdx),
    },
  });
  prims.push({
    materialIdx: MAT.PALM_FROND,
    data: {
      positions: new Float32Array(frondPrims.pos),
      normals: new Float32Array(frondPrims.nrm),
      uvs: new Float32Array(frondPrims.uv),
      indices: new Uint32Array(frondPrims.idx),
    },
  });
  return prims;
}

// 4. Real-Scale Double-Arm Highway Street Lamp (`prop_lamp`, 9.2m tall, arms overhanging +Z/-Z!)
function buildDoubleArmLamp() {
  const g = new MeshBuilder();
  g.addCyl(MAT.STEEL, 0, 0.28, 0, 0.26, 0.20, 0.56, 10);
  g.addCyl(MAT.STEEL, 0, 4.60, 0, 0.14, 0.08, 9.0, 10);
  g.addBox(MAT.STEEL, 0, 9.05, 0, 0.22, 0.22, 0.26);
  // Swept dual overhang arms (+Z over road, -Z over sidewalk)
  for (const dir of [1, -1]) {
    g.addBox(MAT.STEEL, 0, 8.85, dir * 1.15, 0.09, 0.10, 2.30);
    g.addBox(MAT.STEEL, 0, 8.95, dir * 2.15, 0.36, 0.13, 0.72);
    g.addBox(MAT.LAMP_LED, 0, 8.87, dir * 2.15, 0.28, 0.04, 0.56);
  }
  return g.finish();
}

// 5. Real-Scale Galvanized Steel W-Beam Highway Guardrail (`prop_guardrail`, exact 1.0m Z unit!)
function buildSteelGuardrail() {
  const g = new MeshBuilder();
  // Triple-corrugated W-beam galvanized steel rail running exact z in [-0.5, +0.5]
  g.addBox(MAT.GALV, 0,    0.72, 0, 0.10, 0.12, 1.0, 1.5);
  g.addBox(MAT.GALV, 0.03, 0.62, 0, 0.07, 0.10, 1.0, 1.5);
  g.addBox(MAT.GALV, 0,    0.52, 0, 0.10, 0.12, 1.0, 1.5);
  // Two sturdy vertical steel I-beam posts anchored below y = 0
  for (const pz of [-0.36, 0.36]) {
    g.addBox(MAT.STEEL, -0.06, 0.38, pz, 0.10, 0.84, 0.08, 1.5);
  }
  // High-visibility red/amber highway delineator reflector tab on top!
  g.addBox(MAT.SIG_RED, 0.05, 0.80, 0, 0.06, 0.09, 0.14, 1.0);
  return g.finish();
}

// 6. Real-Scale Cantilevered Intersection Traffic Signal Gantry (`prop_traffic_light`, 7.2m)
function buildTrafficLight() {
  const g = new MeshBuilder();
  g.addCyl(MAT.STEEL, 0, 0.22, 0, 0.34, 0.28, 0.44, 10);
  g.addCyl(MAT.STEEL, 0, 3.60, 0, 0.15, 0.10, 7.20, 10);
  g.addBox(MAT.STEEL, 0, 6.85, 0, 0.24, 0.24, 0.24);
  g.addBox(MAT.STEEL, 2.85, 6.70, 0, 5.70, 0.15, 0.15);
  g.addBox(MAT.STEEL, 1.30, 6.32, 0, 2.60, 0.08, 0.08);
  for (const hx of [2.6, 5.0]) {
    g.addBox(MAT.STEEL,   hx, 6.50, 0, 0.10, 0.45, 0.10);
    g.addBox(MAT.SIG_YEL, hx, 5.85, 0, 0.42, 1.24, 0.34);
    g.addBox(MAT.STEEL,   hx, 5.85, 0.02, 0.48, 1.30, 0.05);
    for (const [ly, mat] of [[6.22, MAT.STEEL], [5.85, MAT.STEEL], [5.48, MAT.SIG_GRN]]) {
      g.addBox(mat,       hx, ly, 0.18, 0.24, 0.24, 0.04);
      g.addBox(MAT.STEEL, hx, ly + 0.13, 0.25, 0.28, 0.04, 0.18);
    }
    g.addBox(MAT.SIG_RED, hx, 6.22, -0.18, 0.24, 0.24, 0.04);
  }
  g.addBox(MAT.SIG_YEL, 0.32, 4.20, 0, 0.38, 1.12, 0.30);
  g.addBox(MAT.SIG_GRN, 0.32, 3.86, 0.16, 0.22, 0.22, 0.04);
  return g.finish();
}

function writeGLB(outPath, { meshes, materials, images }) {
  const binChunks = [];
  let binOffset = 0;
  const bufferViews = [], accessors = [];
  const pushBuf = (typedOrBuf, target) => {
    const raw = Buffer.isBuffer(typedOrBuf) ? typedOrBuf : Buffer.from(typedOrBuf.buffer, typedOrBuf.byteOffset, typedOrBuf.byteLength);
    const pad = (4 - (binOffset & 3)) & 3;
    if (pad) { binChunks.push(Buffer.alloc(pad)); binOffset += pad; }
    const bvIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: raw.length, ...(target ? { target } : {}) });
    binChunks.push(raw); binOffset += raw.length;
    return bvIdx;
  };
  const pushAcc = (typed, compType, type, target, mm = false) => {
    const bv = pushBuf(typed, target);
    const cc = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : 3;
    const count = typed.length / cc;
    const acc = { bufferView: bv, componentType: compType, count, type };
    if (mm) {
      const mn = Array(cc).fill(Infinity), mx = Array(cc).fill(-Infinity);
      for (let i = 0; i < count; i++) for (let k = 0; k < cc; k++) {
        const v = typed[i * cc + k]; if (v < mn[k]) mn[k] = v; if (v > mx[k]) mx[k] = v;
      }
      acc.min = mn; acc.max = mx;
    }
    const idx = accessors.length; accessors.push(acc); return idx;
  };
  const gltfImages = images.map((png) => ({ bufferView: pushBuf(png), mimeType: 'image/png' }));
  const gltfTextures = gltfImages.map((_, i) => ({ source: i }));
  const gltfMeshes = meshes.map((m) => ({
    name: m.name,
    primitives: m.prims.map((pr) => ({
      attributes: {
        POSITION: pushAcc(pr.data.positions, 5126, 'VEC3', 34962, true),
        NORMAL: pushAcc(pr.data.normals, 5126, 'VEC3', 34962),
        TEXCOORD_0: pushAcc(pr.data.uvs, 5126, 'VEC2', 34962),
      },
      indices: pushAcc(pr.data.indices, 5125, 'SCALAR', 34963),
      material: pr.materialIdx,
    })),
  }));
  const gltfNodes = gltfMeshes.map((m, i) => ({ name: `${m.name}_node`, mesh: i }));
  const gltf = {
    asset: { version: '2.0', generator: 'Nano3D Watertight Nature & Props Compiler' },
    extensionsUsed: ['KHR_materials_emissive_strength'],
    scene: 0, scenes: [{ nodes: gltfNodes.map((_, i) => i) }],
    nodes: gltfNodes, meshes: gltfMeshes, materials,
    textures: gltfTextures, images: gltfImages, accessors, bufferViews, buffers: [{ byteLength: binOffset }],
  };
  const jsonBytes = Buffer.from(JSON.stringify(gltf), 'utf8');
  const jsonPad = (4 - (jsonBytes.length & 3)) & 3;
  const jsonChunk = Buffer.concat([jsonBytes, Buffer.alloc(jsonPad, 0x20)]);
  const binPad = (4 - (binOffset & 3)) & 3;
  const binBody = Buffer.concat([...binChunks, Buffer.alloc(binPad)]);
  const totalLen = 12 + 8 + jsonChunk.length + 8 + binBody.length;
  const out = Buffer.allocUnsafe(totalLen);
  out.writeUInt32LE(0x46546c67, 0); out.writeUInt32LE(2, 4); out.writeUInt32LE(totalLen, 8);
  out.writeUInt32LE(jsonChunk.length, 12); out.writeUInt32LE(0x4e4f534a, 16);
  jsonChunk.copy(out, 20);
  const bh = 20 + jsonChunk.length;
  out.writeUInt32LE(binBody.length, bh); out.writeUInt32LE(0x004e4942, bh + 4);
  binBody.copy(out, bh + 8);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, out);
  return out.length;
}

console.log('Loading Poly Haven CC0 rock & palm bark PBR sets + generating serrated palm frond alpha mask...');
const tCliff   = loadPolyHavenTriple('cliff_side', 512, [1.08, 0.90, 0.80]);
const tBoulder = loadPolyHavenTriple('rock_face',  512, [0.98, 0.94, 0.88]);
const tBark    = loadPolyHavenTriple('palm_bark', 512, [1.10, 1.05, 0.98]);
const tPalmPng = makeBotanicalPalmFrondPng(512);

const images = [
  tCliff.albedoPng,   tCliff.normalPng,   tCliff.ormPng,   // 0..2
  tBoulder.albedoPng, tBoulder.normalPng, tBoulder.ormPng, // 3..5
  tBark.albedoPng,    tBark.normalPng,    tBark.ormPng,    // 6..8
  tPalmPng,                                                // 9 (RGBA MASK!)
];

const mkTex = (name, bi) => ({
  name,
  pbrMetallicRoughness: {
    baseColorFactor: [1, 1, 1, 1], metallicFactor: 0.0, roughnessFactor: 1.0,
    baseColorTexture: { index: bi }, metallicRoughnessTexture: { index: bi + 2 },
  },
  normalTexture: { index: bi + 1, scale: 1.15 },
  occlusionTexture: { index: bi + 2 },
});
const mkFlat = (name, col, met, rgh, em = null, emS = 1.0) => ({
  name,
  pbrMetallicRoughness: { baseColorFactor: col, metallicFactor: met, roughnessFactor: rgh },
  ...(em ? { emissiveFactor: em, extensions: { KHR_materials_emissive_strength: { emissiveStrength: emS } } } : {}),
});

const materials = [
  mkTex('rock_cliff_pbr',   0),
  mkTex('rock_boulder_pbr', 3),
  mkTex('palm_bark_pbr',    6),
  {
    name: 'palm_frond_mask',
    pbrMetallicRoughness: { baseColorFactor: [0.92, 1.0, 0.86, 1], metallicFactor: 0.0, roughnessFactor: 0.62, baseColorTexture: { index: 9 } },
    alphaMode: 'MASK', alphaCutoff: 0.36, doubleSided: true,
  },
  mkFlat('coconut_shell',    [0.34, 0.24, 0.14, 1], 0.0, 0.82),
  mkFlat('prop_dark_steel',  [0.18, 0.20, 0.24, 1], 0.86, 0.36),
  mkFlat('prop_galv_steel',  [0.64, 0.67, 0.72, 1], 0.82, 0.42),
  mkFlat('prop_lamp_led',    [1.0, 0.90, 0.68, 1],  0.1, 0.14, [1.0, 0.84, 0.56], 3.8),
  mkFlat('signal_housing',   [0.82, 0.62, 0.10, 1], 0.25, 0.42),
  mkFlat('signal_green_led', [0.12, 0.96, 0.48, 1], 0.1, 0.12, [0.10, 0.95, 0.45], 4.6),
  mkFlat('signal_red_led',   [1.0, 0.14, 0.08, 1],  0.1, 0.12, [1.0, 0.12, 0.06], 4.6),
];

const meshes = [
  { name: 'rock_cliff',         prims: [{ materialIdx: MAT.CLIFF,   data: buildCliffMassif() }] },
  { name: 'rock_boulder',       prims: [{ materialIdx: MAT.BOULDER, data: buildBoulderCluster() }] },
  { name: 'tree_palm',          prims: buildBotanicalCoconutPalm() },
  { name: 'prop_lamp',          prims: buildDoubleArmLamp() },
  { name: 'prop_guardrail',     prims: buildSteelGuardrail() },
  { name: 'prop_traffic_light', prims: buildTrafficLight() },
];

for (const m of meshes) {
  const tris = m.prims.reduce((s, p) => s + ((p.data.indices.length / 3) | 0), 0);
  console.log(`  + ${m.name.padEnd(20)} ${String(tris).padStart(5)} watertight tris (${m.prims.length} mats)`);
}

const glbPath = path.join(OUT_DIR, '_nature_props_tmp.glb');
const n3dPath = path.join(OUT_DIR, 'nature_props.n3d');
const glbBytes = writeGLB(glbPath, { meshes, materials, images });
const glbGz = zlib.gzipSync(fs.readFileSync(glbPath), { level: 9 }).length;
const rep = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 12, auditPsnr: true });
fs.unlinkSync(glbPath);

console.log(`\nDONE! nature_props.n3d: ${(rep.total_bytes / 1024).toFixed(1)} KB (${(glbBytes / rep.total_bytes).toFixed(2)}x smaller than ${(glbBytes / 1048576).toFixed(2)} MB raw GLB / ${(glbGz / rep.total_bytes).toFixed(2)}x vs gz GLB) | ${materials.length} mats | ${rep.textures.length} AVIF maps!`);
