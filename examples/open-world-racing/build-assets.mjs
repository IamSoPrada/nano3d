#!/usr/bin/env node
/**
 * NANO HORIZON — Photorealistic Open-World Terrain, Highway & Landmarks Builder (`horizon_world.n3d`).
 *
 * Uses REAL photographed Poly Haven CC0 1K PBR Texture Sets (`diff + nor_gl + arm`):
 * - `asphalt_track`        -> Real photographed asphalt with weathered highway markings & FIA apex curbs
 * - `concrete_pavement_02` -> Real photographed urban downtown concrete blocks & sidewalks
 * - `coast_sand_03`        -> Real photographed golden coastal beach sand
 * - `aerial_grass_rock`    -> Real photographed alpine meadow grass & valley terrain
 * - `cliff_side`           -> Real photographed rocky canyon & mountain cliff faces
 *
 * Paired with `city_nature_pack.n3d` (13 real 20k-tri CC0 skyscrapers, hotels, trees, LiDAR cliffs & street props)
 * and `traffic_fleet.n3d` (5 real 20k-tri CC0 city traffic vehicles).
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { computeMissingNormals } from '../../src/converter/parse-gltf.mjs';
import {
  WORLD_HALF, WATER_LEVEL, ROAD_SEGMENTS,
  getTerrainHeight, getTerrainBiome, smoothstep,
} from './world-data.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets');
const TEX_DIR = '/tmp/nano-photoreal/textures';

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

function loadPolyHavenTriple(folderName, size = 512, tint = null) {
  const dir = path.join(TEX_DIR, folderName);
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

/**
 * Composites crisp weathered highway road markings (double yellow centerlines, dashed white lane
 * markers, outer shoulder lines, subtle tire wear tracks & serrated red-white FIA apex curbs)
 * directly over REAL photographed Poly Haven `asphalt_track` albedo, normal, and ARM textures!
 */
function buildRealPhotographedHighwayAsphalt(size = 512) {
  const dir = path.join(TEX_DIR, 'asphalt_track');
  const alb = decodeImageToRGBA(path.join(dir, 'diff.jpg'), size);
  const nor = decodeImageToRGBA(path.join(dir, 'nor.jpg'), size);
  const arm = decodeImageToRGBA(path.join(dir, 'arm.jpg'), size);

  const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));
  const mixC = (a, b, t) => a * (1 - t) + b * t;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const o = (y * size + x) * 4;

      // Darken raw sun-bleached asphalt subtly toward rich damp grand-tour tarmac + polished tire lanes
      const wear = Math.exp(-((u - 0.28) ** 2) * 145) + Math.exp(-((u - 0.72) ** 2) * 145);
      const tarmacMul = 0.66 - wear * 0.14;
      let r = alb[o] * tarmacMul;
      let g = alb[o + 1] * (tarmacMul * 1.02);
      let b = alb[o + 2] * (tarmacMul * 1.06);
      let ao = arm[o];
      let rough = Math.max(68, arm[o + 1] * (0.82 - wear * 0.24));
      let metal = Math.min(48, arm[o + 2] + wear * 18);

      // Subtle asphalt aggregate micro-roughness lets real gravel peek through road paint!
      const grain = (alb[o] / 255);
      const paintAlpha = 0.74 + grain * 0.22;

      if (u < 0.060 || u > 0.940) {
        // Raised red-white FIA serrated apex rumble curb
        const block = ((v * 6) | 0) & 1;
        r = mixC(r, block ? 216 : 234, 0.86);
        g = mixC(g, block ? 38 : 236, 0.86);
        b = mixC(b, block ? 34 : 240, 0.86);
        rough = 158;
        metal = 6;
        // Ribbed rumble normal perturbation along V
        const rib = Math.sin(v * Math.PI * 36) * 32;
        nor[o + 1] = clamp255(nor[o + 1] + rib);
      } else if (Math.abs(u - 0.082) < 0.011 || Math.abs(u - 0.918) < 0.011) {
        r = mixC(r, 232, paintAlpha); g = mixC(g, 236, paintAlpha); b = mixC(b, 242, paintAlpha);
        rough = 132;
      } else if (Math.abs(u - 0.486) < 0.009 || Math.abs(u - 0.514) < 0.009) {
        r = mixC(r, 246, paintAlpha); g = mixC(g, 190, paintAlpha); b = mixC(b, 36, paintAlpha);
        rough = 122;
      } else if ((Math.abs(u - 0.28) < 0.008 || Math.abs(u - 0.72) < 0.008) && ((v * 3) % 1) < 0.46) {
        r = mixC(r, 228, paintAlpha); g = mixC(g, 232, paintAlpha); b = mixC(b, 240, paintAlpha);
        rough = 136;
      }

      alb[o] = clamp255(r); alb[o + 1] = clamp255(g); alb[o + 2] = clamp255(b);
      arm[o] = clamp255(ao); arm[o + 1] = clamp255(rough); arm[o + 2] = clamp255(metal);
    }
  }
  return {
    albedoPng: encodeRGBAToPNG(alb, size, size, false),
    normalPng: encodeRGBAToPNG(nor, size, size, false),
    ormPng:    encodeRGBAToPNG(arm, size, size, false),
  };
}

// ============================================================================
// Procedural PBR for Special Graphic/Metal/Water Surfaces (Billboards, Chevrons, Ramps, Ocean)
// ============================================================================
function hash2(x, y, seed) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}
function smoothNoise(x, y, freq, seed) {
  const fx = x * freq, fy = y * freq;
  const ix = Math.floor(fx), iy = Math.floor(fy);
  const tx = fx - ix, ty = fy - iy;
  const u = tx * tx * (3 - 2 * tx), v = ty * ty * (3 - 2 * ty);
  const w = Math.max(1, Math.round(freq));
  const a = hash2(((ix % w) + w) % w, ((iy % w) + w) % w, seed);
  const b = hash2((((ix + 1) % w) + w) % w, ((iy % w) + w) % w, seed);
  const c = hash2(((ix % w) + w) % w, (((iy + 1) % w) + w) % w, seed);
  const d = hash2((((ix + 1) % w) + w) % w, (((iy + 1) % w) + w) % w, seed);
  return a * (1 - u) * (1 - v) + b * u * (1 - v) + c * (1 - u) * v + d * u * v;
}
function fbm(u, v, seed) {
  return smoothNoise(u, v, 8, seed) * 0.52 + smoothNoise(u, v, 16, seed + 17) * 0.30 + smoothNoise(u, v, 32, seed + 53) * 0.18;
}
const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));

function buildNormalFromHeight(hField, size, strength = 2.6) {
  const nrm = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size, yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size, xp = (x + 1) % size;
      const dx = (hField[y * size + xp] - hField[y * size + xm]) * strength;
      const dy = (hField[yp * size + x] - hField[ym * size + x]) * strength;
      const len = Math.hypot(-dx, -dy, 1.0) || 1;
      const o = (y * size + x) * 4;
      nrm[o] = clamp255((-dx / len) * 127.5 + 127.5);
      nrm[o + 1] = clamp255((-dy / len) * 127.5 + 127.5);
      nrm[o + 2] = clamp255((1.0 / len) * 127.5 + 127.5);
      nrm[o + 3] = 255;
    }
  }
  return nrm;
}

function makeGraphicPBRTriple(style, size = 512) {
  const alb = new Uint8Array(size * size * 4);
  const orm = new Uint8Array(size * size * 4);
  const hField = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x, o = idx * 4;
      let r = 180, g = 180, b = 180, ao = 240, rough = 140, metal = 20, h = 0.5;
      if (style === 'billboard') {
        const border = u < 0.04 || u > 0.96 || v < 0.08 || v > 0.92;
        const stripe = Math.abs((u * 1.4 - v * 0.8) % 0.5) < 0.045;
        const sunDisc = Math.hypot((u - 0.5) * 1.6, v - 0.44) < 0.26;
        const scan = ((y >> 2) & 1) ? 0.92 : 1.0;
        if (border) { r = 38; g = 228; b = 255; rough = 40; metal = 40; h = 0.8; }
        else if (sunDisc) {
          const grad = Math.max(0, Math.min(1, (v - 0.18) / 0.52));
          r = 255 * scan; g = (195 - grad * 135) * scan; b = (48 + grad * 115) * scan; rough = 40; metal = 20; h = 0.55;
        } else if (stripe) { r = 255; g = 46; b = 165; rough = 45; metal = 30; h = 0.6; }
        else { r = 18 + v * 28; g = 22 + (1 - v) * 32; b = 46 + (1 - v) * 44; rough = 65; metal = 50; h = 0.48; }
      } else if (style === 'chevron') {
        const chev = (((u * 2.5) + Math.abs(v - 0.5) * 1.8) % 1);
        const isY = chev < 0.52;
        r = isY ? 248 : 24; g = isY ? 198 : 26; b = isY ? 18 : 30;
        rough = isY ? 65 : 140; metal = isY ? 35 : 40; h = isY ? 0.62 : 0.45;
      } else if (style === 'carbon_steel') {
        const n = smoothNoise(u * 4, v * 16, 48, 88);
        const rib = Math.sin(v * Math.PI * 6) * 0.15;
        r = 56 + n * 24; g = 62 + n * 24; b = 70 + n * 26;
        metal = 205; rough = 78 + n * 35; ao = 230; h = 0.5 + rib + n * 0.1;
      } else if (style === 'stunt_ramp') {
        const chevron = (((v * 6) + Math.abs(u - 0.5) * 3.0) % 1);
        const isArrow = chevron < 0.32 && u > 0.12 && u < 0.88;
        const edge = u < 0.08 || u > 0.92;
        if (edge) { r = 244; g = 172; b = 34; metal = 60; rough = 95; h = 0.72; }
        else if (isArrow) { r = 56; g = 224; b = 248; metal = 30; rough = 70; h = 0.62; }
        else { const n = fbm(u * 2, v * 2, 77); r = 42 + n * 18; g = 48 + n * 20; b = 58 + n * 22; metal = 185; rough = 96; h = 0.46 + n * 0.1; }
      } else if (style === 'ocean') {
        const w1 = fbm(u * 2, v * 2, 311);
        const w2 = smoothNoise(u * 4, v * 4, 32, 419);
        r = 10 + w1 * 18; g = 74 + w1 * 44; b = 112 + w1 * 56;
        rough = 18 + w2 * 20; metal = 36; ao = 255; h = 0.32 + w1 * 0.42 + w2 * 0.25;
      }
      alb[o] = clamp255(r); alb[o + 1] = clamp255(g); alb[o + 2] = clamp255(b); alb[o + 3] = 255;
      orm[o] = clamp255(ao); orm[o + 1] = clamp255(rough); orm[o + 2] = clamp255(metal); orm[o + 3] = 255;
      hField[idx] = h;
    }
  }
  const nrm = buildNormalFromHeight(hField, size, style === 'ocean' ? 2.0 : 2.8);
  return {
    albedoPng: encodeRGBAToPNG(alb, size, size, false),
    normalPng: encodeRGBAToPNG(nrm, size, size, false),
    ormPng:    encodeRGBAToPNG(orm, size, size, false),
  };
}

function makePortalAlphaPng(size = 256) {
  const rgba = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const o = (y * size + x) * 4;
      const chev = (((u * 8) - Math.abs(v - 0.5) * 4) % 1 + 1) % 1;
      const stripe = chev < 0.42 ? 1.0 : 0.28;
      const edgeFade = Math.sin(v * Math.PI);
      rgba[o] = clamp255(40 + stripe * 90);
      rgba[o + 1] = clamp255(215 + stripe * 40);
      rgba[o + 2] = 255;
      rgba[o + 3] = clamp255((0.25 + stripe * 0.72) * edgeFade * 235);
    }
  }
  return encodeRGBAToPNG(rgba, size, size, true);
}

class GeoBuilder {
  constructor() { this.pos = []; this.uv = []; this.idx = []; }
  v(x, y, z, u = 0, v = 0) { const id = this.pos.length / 3; this.pos.push(x, y, z); this.uv.push(u, v); return id; }
  tri(a, b, c) { this.idx.push(a, b, c); }
  quad(a, b, c, d) { this.idx.push(a, b, c, a, c, d); }

  addBox(cx, cy, cz, sx, sy, sz, uvScale = 1) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const faces = [
      [[-hx,-hy, hz],[ hx,-hy, hz],[ hx, hy, hz],[-hx, hy, hz], sx, sy],
      [[ hx,-hy,-hz],[-hx,-hy,-hz],[-hx, hy,-hz],[ hx, hy,-hz], sx, sy],
      [[ hx,-hy, hz],[ hx,-hy,-hz],[ hx, hy,-hz],[ hx, hy, hz], sz, sy],
      [[-hx,-hy,-hz],[-hx,-hy, hz],[-hx, hy, hz],[-hx, hy,-hz], sz, sy],
      [[-hx, hy, hz],[ hx, hy, hz],[ hx, hy,-hz],[-hx, hy,-hz], sx, sz],
      [[-hx,-hy,-hz],[ hx,-hy,-hz],[ hx,-hy, hz],[-hx,-hy, hz], sx, sz],
    ];
    for (const [p0, p1, p2, p3, wu, wv] of faces) {
      const a = this.v(cx + p0[0], cy + p0[1], cz + p0[2], 0, 0);
      const b = this.v(cx + p1[0], cy + p1[1], cz + p1[2], wu * uvScale, 0);
      const c = this.v(cx + p2[0], cy + p2[1], cz + p2[2], wu * uvScale, wv * uvScale);
      const d = this.v(cx + p3[0], cy + p3[1], cz + p3[2], 0, wv * uvScale);
      this.quad(a, b, c, d);
    }
  }

  addLoftHull(sections, uScale = 1) {
    const rings = sections.map((s, i) => {
      const vc = i / Math.max(1, sections.length - 1);
      return [
        this.v(-s.wBot, s.yBot, s.z, 0.0, vc),
        this.v( s.wBot, s.yBot, s.z, 1.0 * uScale, vc),
        this.v( s.wTop, s.yTop, s.z, 0.85 * uScale, vc),
        this.v(-s.wTop, s.yTop, s.z, 0.15 * uScale, vc),
      ];
    });
    for (let i = 0; i < rings.length - 1; i++) {
      const r0 = rings[i], r1 = rings[i + 1];
      const t0 = this.v(-sections[i].wTop, sections[i].yTop, sections[i].z, 0.12, i / (rings.length - 1));
      const t1 = this.v( sections[i].wTop, sections[i].yTop, sections[i].z, 0.88, i / (rings.length - 1));
      const t2 = this.v( sections[i+1].wTop, sections[i+1].yTop, sections[i+1].z, 0.88, (i + 1) / (rings.length - 1));
      const t3 = this.v(-sections[i+1].wTop, sections[i+1].yTop, sections[i+1].z, 0.12, (i + 1) / (rings.length - 1));
      this.quad(t0, t3, t2, t1);
      this.quad(r0[1], r1[1], r1[2], r0[2]);
      this.quad(r0[3], r1[3], r1[0], r0[0]);
      this.quad(r0[0], r0[1], r1[1], r1[0]);
    }
    const f = rings[0]; this.quad(f[0], f[3], f[2], f[1]);
    const b = rings[rings.length - 1]; this.quad(b[0], b[1], b[2], b[3]);
  }

  addCylinder(cx, cy, cz, rBot, rTop, h, segs = 12, axis = 'y') {
    const start = this.pos.length / 3;
    const h0 = -h * 0.5, h1 = h * 0.5;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a), u = i / segs;
      if (axis === 'y') {
        this.v(cx + ca * rBot, cy + h0, cz + sa * rBot, u, 0);
        this.v(cx + ca * rTop, cy + h1, cz + sa * rTop, u, 1);
      } else {
        this.v(cx + h0, cy + ca * rBot, cz + sa * rBot, u, 0);
        this.v(cx + h1, cy + ca * rTop, cz + sa * rTop, u, 1);
      }
    }
    for (let i = 0; i < segs; i++) {
      const i0 = start + i * 2;
      if (axis === 'y') this.quad(i0, i0 + 1, i0 + 3, i0 + 2);
      else this.quad(i0, i0 + 2, i0 + 3, i0 + 1);
    }
    if (rBot > 1e-4) {
      const cBot = axis === 'y' ? this.v(cx, cy + h0, cz, 0.5, 0) : this.v(cx + h0, cy, cz, 0.5, 0);
      for (let i = 0; i < segs; i++) this.tri(cBot, start + i * 2, start + (i + 1) * 2);
    }
    if (rTop > 1e-4) {
      const cTop = axis === 'y' ? this.v(cx, cy + h1, cz, 0.5, 1) : this.v(cx + h1, cy, cz, 0.5, 1);
      for (let i = 0; i < segs; i++) this.tri(cTop, start + (i + 1) * 2 + 1, start + i * 2 + 1);
    }
  }

  finish() {
    const positions = new Float32Array(this.pos);
    const uvs = new Float32Array(this.uv);
    const indices = new Uint32Array(this.idx);
    const normals = computeMissingNormals(positions, indices);
    return { positions, normals, uvs, indices };
  }
}

// ============================================================================
// 1. High-Res 144x144 Multi-Biome Photographed Terrain (Smooth Shared Heightfield Normals!)
// ============================================================================
function buildMultiBiomeTerrain() {
  const N = 144;
  const span = WORLD_HALF * 2;
  const step = span / N;
  const st = N + 1;
  const gridX = new Float32Array(st * st);
  const gridY = new Float32Array(st * st);
  const gridZ = new Float32Array(st * st);
  const gridNx = new Float32Array(st * st);
  const gridNy = new Float32Array(st * st);
  const gridNz = new Float32Array(st * st);

  for (let iz = 0; iz <= N; iz++) {
    const z = -WORLD_HALF + (iz / N) * span;
    for (let ix = 0; ix <= N; ix++) {
      const x = -WORLD_HALF + (ix / N) * span;
      const k = iz * st + ix;
      gridX[k] = x; gridZ[k] = z; gridY[k] = getTerrainHeight(x, z);
    }
  }
  // Smooth continuous central-difference normals across ALL biome boundaries (zero harsh lighting seams!)
  for (let iz = 0; iz <= N; iz++) {
    for (let ix = 0; ix <= N; ix++) {
      const k = iz * st + ix;
      const hL = gridY[iz * st + Math.max(0, ix - 1)];
      const hR = gridY[iz * st + Math.min(N, ix + 1)];
      const hD = gridY[Math.max(0, iz - 1) * st + ix];
      const hU = gridY[Math.min(N, iz + 1) * st + ix];
      const nx = hL - hR, ny = 2 * step, nz = hD - hU;
      const nl = Math.hypot(nx, ny, nz) || 1;
      gridNx[k] = nx / nl; gridNy[k] = ny / nl; gridNz[k] = nz / nl;
    }
  }

  const mkBiome = () => ({ pos: [], nrm: [], uv: [], idx: [] });
  const biomes = { urban: mkBiome(), sand: mkBiome(), grass: mkBiome(), canyon: mkBiome() };
  const uvScales = { urban: 0.055, sand: 0.042, grass: 0.040, canyon: 0.032 };
  const addV = (b, k, uvs) => {
    const id = b.pos.length / 3;
    b.pos.push(gridX[k], gridY[k], gridZ[k]);
    b.nrm.push(gridNx[k], gridNy[k], gridNz[k]);
    b.uv.push(gridX[k] * uvs, gridZ[k] * uvs);
    return id;
  };

  for (let iz = 0; iz < N; iz++) {
    for (let ix = 0; ix < N; ix++) {
      const k0 = iz * st + ix, k1 = k0 + 1, k2 = k0 + st, k3 = k2 + 1;
      const cx = (gridX[k0] + gridX[k3]) * 0.5;
      const cz = (gridZ[k0] + gridZ[k3]) * 0.5;
      const cy = (gridY[k0] + gridY[k1] + gridY[k2] + gridY[k3]) * 0.25;
      const slope = Math.max(Math.abs(gridY[k1] - gridY[k0]), Math.abs(gridY[k2] - gridY[k0])) / step;
      let biome = getTerrainBiome(cx, cz, cy);
      if (slope > 0.30 && biome === 'grass') biome = 'canyon';

      const b = biomes[biome];
      const uvs = uvScales[biome];
      const v0 = addV(b, k0, uvs), v1 = addV(b, k1, uvs), v2 = addV(b, k2, uvs), v3 = addV(b, k3, uvs);
      b.idx.push(v0, v2, v3, v0, v3, v1);
    }
  }

  const fin = (b) => ({
    positions: new Float32Array(b.pos),
    normals: new Float32Array(b.nrm),
    uvs: new Float32Array(b.uv),
    indices: new Uint32Array(b.idx),
  });
  return [
    { data: fin(biomes.urban),  materialIdx: 1 }, // concrete_pavement_02 (Poly Haven CC0)
    { data: fin(biomes.sand),   materialIdx: 2 }, // coast_sand_03 (Poly Haven CC0)
    { data: fin(biomes.grass),  materialIdx: 3 }, // aerial_grass_rock (Poly Haven CC0)
    { data: fin(biomes.canyon), materialIdx: 4 }, // cliff_side (Poly Haven CC0)
  ];
}

// ============================================================================
// 2. Real Photographed Highway Road Network + Concrete Sidewalks + Glowing Cat's-Eye Studs
// ============================================================================
function buildRoadNetwork() {
  const asphalt = new GeoBuilder();
  const sidewalk = new GeoBuilder();
  const studs = new GeoBuilder();

  for (const seg of ROAD_SEGMENTS) {
    const pts = seg.pts, hw = seg.halfWidth, n = pts.length;
    const base = asphalt.pos.length / 3;
    const count = seg.closed ? n + 1 : n;
    for (let i = 0; i < count; i++) {
      const p = pts[i % n];
      const s = i === n ? (pts[n - 1].s + Math.hypot(pts[0].x - pts[n - 1].x, pts[0].z - pts[n - 1].z)) : p.s;
      const v = s * 0.055;
      const y = p.y + 0.06;
      asphalt.v(p.x - p.nx * hw, y, p.z - p.nz * hw, 0, v);
      asphalt.v(p.x + p.nx * hw, y, p.z + p.nz * hw, 1, v);

      if (i < n && (i & 1) === 0 && seg.id === 'main_loop') {
        studs.addBox(p.x, y + 0.04, p.z, 0.22, 0.05, 0.32, 1);
        studs.addBox(p.x - p.nx * (hw - 0.75), y + 0.04, p.z - p.nz * (hw - 0.75), 0.18, 0.05, 0.28, 1);
        studs.addBox(p.x + p.nx * (hw - 0.75), y + 0.04, p.z + p.nz * (hw - 0.75), 0.18, 0.05, 0.28, 1);
      }
    }
    for (let i = 0; i < count - 1; i++) {
      const i0 = base + i * 2;
      asphalt.quad(i0, i0 + 1, i0 + 3, i0 + 2);
    }

    if (seg.id === 'main_loop') {
      for (const side of [-1, 1]) {
        for (let i = 0; i < n; i++) {
          const a = pts[i], b = pts[(i + 1) % n];
          if (a.z < 145 || Math.abs(a.x) > 275) continue;
          const r0 = hw + 0.05, r1 = hw + 2.8;
          const yA = a.y + 0.16, yB = b.y + 0.16;
          const p0 = sidewalk.v(a.x + a.nx * r0 * side, yA, a.z + a.nz * r0 * side, 0, a.s * 0.12);
          const p1 = sidewalk.v(a.x + a.nx * r1 * side, yA, a.z + a.nz * r1 * side, 0.5, a.s * 0.12);
          const p2 = sidewalk.v(b.x + b.nx * r1 * side, yB, b.z + b.nz * r1 * side, 0.5, b.s * 0.12);
          const p3 = sidewalk.v(b.x + b.nx * r0 * side, yB, b.z + b.nz * r0 * side, 0, b.s * 0.12);
          if (side > 0) sidewalk.quad(p0, p1, p2, p3);
          else sidewalk.quad(p0, p3, p2, p1);
        }
      }
    }
  }

  const cIdx = asphalt.v(0, 3.22, 0, 0.5, 0.5);
  const rStart = asphalt.pos.length / 3;
  for (let i = 0; i <= 36; i++) {
    const a = (i / 36) * Math.PI * 2;
    asphalt.v(Math.cos(a) * 49.5, 3.22, Math.sin(a) * 49.5, 0.5 + Math.cos(a) * 0.4, 0.5 + Math.sin(a) * 0.4);
  }
  for (let i = 0; i < 36; i++) asphalt.tri(cIdx, rStart + i + 1, rStart + i);

  return [
    { data: asphalt.finish(),  materialIdx: 0 },  // real Poly Haven asphalt_track + markings
    { data: sidewalk.finish(), materialIdx: 1 },  // real Poly Haven concrete_pavement_02
    { data: studs.finish(),    materialIdx: 13 }, // hdr_warm_amber
  ];
}

function buildOceanMesh() {
  const g = new GeoBuilder();
  const R = 1250, N = 28;
  for (let iz = 0; iz <= N; iz++) for (let ix = 0; ix <= N; ix++) {
    g.v(-R + (ix / N) * R * 2, WATER_LEVEL, -R + (iz / N) * R * 2, (ix / N) * 38, (iz / N) * 38);
  }
  for (let iz = 0; iz < N; iz++) for (let ix = 0; ix < N; ix++) {
    const a = iz * (N + 1) + ix;
    g.quad(a, a + N + 1, a + N + 2, a + 1);
  }
  return g.finish();
}

function buildStuntRamp() {
  const deck = new GeoBuilder(), glow = new GeoBuilder();
  const steps = 8, hw = 0.5;
  for (let i = 0; i <= steps; i++) {
    const u = i / steps, z = u - 0.5, y = u * u * 0.35 + u * 0.65;
    deck.v(-hw, y, z, 0, u * 2); deck.v(hw, y, z, 1, u * 2);
    deck.v(-hw, 0, z, 0, u * 2); deck.v(hw, 0, z, 1, u * 2);
  }
  for (let i = 0; i < steps; i++) {
    const a = i * 4, b = (i + 1) * 4;
    deck.quad(a, b, b + 1, a + 1);
    deck.quad(a + 2, b + 2, b, a);
    deck.quad(a + 1, b + 1, b + 3, a + 3);
  }
  const last = steps * 4;
  deck.quad(last, last + 2, last + 3, last + 1);
  glow.addBox(0, 0.98, 0.49, 0.96, 0.08, 0.04, 1);
  return [{ data: deck.finish(), materialIdx: 8 }, { data: glow.finish(), materialIdx: 11 }];
}

function buildNeonArch() {
  const frame = new GeoBuilder(), cyan = new GeoBuilder(), mag = new GeoBuilder();
  const span = 22.4, h = 9.8;
  frame.addBox(-span * 0.5, h * 0.5, 0, 1.25, h, 1.5, 0.4);
  frame.addBox( span * 0.5, h * 0.5, 0, 1.25, h, 1.5, 0.4);
  frame.addBox(0, h + 0.5, 0, span + 1.6, 1.25, 1.7, 0.4);
  cyan.addBox(0, h - 0.16, 0, span - 0.8, 0.34, 0.95, 1);
  mag.addBox(-span * 0.5 + 0.68, h * 0.5, 0, 0.24, h - 1.2, 0.68, 1);
  mag.addBox( span * 0.5 - 0.68, h * 0.5, 0, 0.24, h - 1.2, 0.68, 1);
  return [{ data: frame.finish(), materialIdx: 7 }, { data: cyan.finish(), materialIdx: 11 }, { data: mag.finish(), materialIdx: 12 }];
}

function buildChevronSign() {
  const pole = new GeoBuilder(), face = new GeoBuilder();
  pole.addCylinder(0, 1.1, 0, 0.07, 0.07, 2.2, 6, 'y');
  face.addBox(0, 1.95, 0, 1.45, 0.95, 0.09, 0.72);
  return [{ data: pole.finish(), materialIdx: 7 }, { data: face.finish(), materialIdx: 6 }];
}

function buildNeonBillboard() {
  const frame = new GeoBuilder(), screen = new GeoBuilder(), cyanEdge = new GeoBuilder();
  frame.addCylinder(0, 4.4, 0, 0.42, 0.36, 8.8, 8, 'y');
  frame.addBox(0, 9.6, 0, 11.4, 5.2, 0.55, 0.3);
  const a = screen.v(-5.4, 7.2, 0.30, 0, 1), b = screen.v(5.4, 7.2, 0.30, 1, 1);
  const c = screen.v( 5.4,12.0, 0.30, 1, 0), d = screen.v(-5.4,12.0, 0.30, 0, 0);
  screen.quad(a, b, c, d);
  const e = screen.v( 5.4, 7.2,-0.30, 0, 1), f = screen.v(-5.4, 7.2,-0.30, 1, 1);
  const g = screen.v(-5.4,12.0,-0.30, 1, 0), h = screen.v( 5.4,12.0,-0.30, 0, 0);
  screen.quad(e, f, g, h);
  cyanEdge.addBox(0, 12.25, 0, 11.6, 0.24, 0.65, 1);
  cyanEdge.addBox(0,  6.95, 0, 11.6, 0.24, 0.65, 1);
  return [{ data: frame.finish(), materialIdx: 7 }, { data: screen.finish(), materialIdx: 5 }, { data: cyanEdge.finish(), materialIdx: 11 }];
}

function buildCoastalBridgePylon() {
  const steel = new GeoBuilder(), cyan = new GeoBuilder(), red = new GeoBuilder();
  const span = 22.8, h = 44.0;
  steel.addBox(-span * 0.5, h * 0.5, 0, 2.2, h, 2.8, 0.2);
  steel.addBox( span * 0.5, h * 0.5, 0, 2.2, h, 2.8, 0.2);
  steel.addBox(0, 12.5, 0, span + 1.5, 1.8, 2.2, 0.2);
  steel.addBox(0, 34.0, 0, span + 1.5, 2.0, 2.2, 0.2);
  steel.addBox(0, h - 1.2, 0, span + 2.2, 2.4, 2.4, 0.2);
  for (const side of [-1, 1]) {
    for (const dz of [-18, -11, 11, 18]) {
      steel.addBox(side * (span * 0.5), 22, dz * 0.5, 0.16, 0.16, Math.abs(dz) * 1.15, 1);
    }
  }
  cyan.addBox(-span * 0.5, h * 0.5, 1.48, 0.35, h - 4, 0.18, 1);
  cyan.addBox( span * 0.5, h * 0.5, 1.48, 0.35, h - 4, 0.18, 1);
  red.addBox(-span * 0.5, h + 1.1, 0, 0.9, 0.9, 0.9, 1);
  red.addBox( span * 0.5, h + 1.1, 0, 0.9, 0.9, 0.9, 1);
  return [{ data: steel.finish(), materialIdx: 7 }, { data: cyan.finish(), materialIdx: 11 }, { data: red.finish(), materialIdx: 10 }];
}

function buildCheckpointRing() {
  const g = new GeoBuilder();
  const segs = 28, rx = 10.8, ry = 7.4, depth = 1.6;
  const base = g.pos.length / 3;
  for (let i = 0; i <= segs; i++) {
    const t = i / segs, a = t * Math.PI;
    g.v(Math.cos(a) * rx, Math.sin(a) * ry + 0.1, -depth * 0.5, t, 0);
    g.v(Math.cos(a) * rx, Math.sin(a) * ry + 0.1,  depth * 0.5, t, 1);
  }
  for (let i = 0; i < segs; i++) {
    const o = base + i * 2;
    g.quad(o, o + 2, o + 3, o + 1);
    g.quad(o, o + 1, o + 3, o + 2);
  }
  return g.finish();
}

function buildPrototypeGT() {
  const paint = new GeoBuilder(), carbon = new GeoBuilder(), head = new GeoBuilder(), tail = new GeoBuilder(), glass = new GeoBuilder();
  paint.addLoftHull([
    { z: -2.26, yBot: 0.34, yTop: 0.90, wBot: 0.94, wTop: 0.86 },
    { z: -1.60, yBot: 0.25, yTop: 0.98, wBot: 1.04, wTop: 0.96 },
    { z: -0.75, yBot: 0.23, yTop: 0.92, wBot: 1.00, wTop: 0.92 },
    { z:  0.40, yBot: 0.23, yTop: 0.86, wBot: 0.99, wTop: 0.92 },
    { z:  1.45, yBot: 0.24, yTop: 0.78, wBot: 1.01, wTop: 0.90 },
    { z:  2.26, yBot: 0.22, yTop: 0.52, wBot: 0.88, wTop: 0.76 },
  ]);
  paint.addLoftHull([
    { z: -1.75, yBot: 0.88, yTop: 0.98, wBot: 0.62, wTop: 0.44 },
    { z: -0.82, yBot: 0.90, yTop: 1.24, wBot: 0.76, wTop: 0.58 },
    { z:  0.18, yBot: 0.84, yTop: 1.23, wBot: 0.76, wTop: 0.56 },
    { z:  0.88, yBot: 0.78, yTop: 0.84, wBot: 0.74, wTop: 0.66 },
  ]);
  carbon.addBox(0, 0.19, 2.15, 2.02, 0.06, 0.58, 1.5);
  carbon.addBox(0, 1.24, -2.06, 1.98, 0.055, 0.34, 1.5);
  carbon.addBox(-0.48, 1.06, -1.96, 0.055, 0.32, 0.18, 1.5);
  carbon.addBox( 0.48, 1.06, -1.96, 0.055, 0.32, 0.18, 1.5);
  head.addBox(-0.66, 0.54, 2.24, 0.42, 0.09, 0.12, 1);
  head.addBox( 0.66, 0.54, 2.24, 0.42, 0.09, 0.12, 1);
  tail.addBox(0, 0.78, -2.27, 1.76, 0.08, 0.08, 1);
  glass.addLoftHull([
    { z: -0.92, yBot: 0.90, yTop: 1.21, wBot: 0.78, wTop: 0.59 },
    { z:  0.22, yBot: 0.85, yTop: 1.21, wBot: 0.78, wTop: 0.58 },
    { z:  0.96, yBot: 0.79, yTop: 0.86, wBot: 0.76, wTop: 0.68 },
  ]);
  const tire = new GeoBuilder(), rim = new GeoBuilder();
  tire.addCylinder(0, 0, 0, 0.36, 0.36, 0.30, 16, 'x');
  rim.addCylinder(0, 0, 0, 0.23, 0.23, 0.32, 12, 'x');
  return {
    bodyPrims: [
      { data: paint.finish(), materialIdx: 16 },
      { data: carbon.finish(), materialIdx: 7 },
      { data: head.finish(), materialIdx: 17 },
      { data: tail.finish(), materialIdx: 10 },
    ],
    glassData: glass.finish(),
    wheelPrims: [{ data: tire.finish(), materialIdx: 7 }, { data: rim.finish(), materialIdx: 17 }],
  };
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
  const pushAcc = (typed, compType, type, target, computeMinMax = false) => {
    const bv = pushBuf(typed, target);
    const compCnt = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : type === 'VEC3' ? 3 : 4;
    const count = typed.length / compCnt;
    const acc = { bufferView: bv, componentType: compType, count, type };
    if (computeMinMax) {
      const mn = Array(compCnt).fill(Infinity), mx = Array(compCnt).fill(-Infinity);
      for (let i = 0; i < count; i++) for (let k = 0; k < compCnt; k++) {
        const v = typed[i * compCnt + k];
        if (v < mn[k]) mn[k] = v; if (v > mx[k]) mx[k] = v;
      }
      acc.min = mn; acc.max = mx;
    }
    const idx = accessors.length;
    accessors.push(acc);
    return idx;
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
    asset: { version: '2.0', generator: 'Nano3D Horizon Photoreal Terrain Builder' },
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
  const binHdrOff = 20 + jsonChunk.length;
  out.writeUInt32LE(binBody.length, binHdrOff); out.writeUInt32LE(0x004e4942, binHdrOff + 4);
  binBody.copy(out, binHdrOff + 8);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, out);
  return out.length;
}

export async function buildRacingAssets() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  console.log('Loading 5 REAL photographed Poly Haven CC0 1K PBR sets (Asphalt + Concrete + Sand + Grass + Cliff)...');

  const tAsphalt = buildRealPhotographedHighwayAsphalt(512);
  const tUrban   = loadPolyHavenTriple('concrete_pavement_02', 512, [0.85, 0.87, 0.90]);
  const tSand    = loadPolyHavenTriple('coast_sand_03', 512, [1.04, 1.00, 0.94]);
  const tGrass   = loadPolyHavenTriple('aerial_grass_rock', 512, [0.92, 1.02, 0.86]);
  const tCanyon  = loadPolyHavenTriple('cliff_side', 512, [1.14, 0.86, 0.74]);

  const tBill    = makeGraphicPBRTriple('billboard', 512);
  const tChevron = makeGraphicPBRTriple('chevron', 512);
  const tSteel   = makeGraphicPBRTriple('carbon_steel', 512);
  const tRamp    = makeGraphicPBRTriple('stunt_ramp', 512);
  const tOcean   = makeGraphicPBRTriple('ocean', 512);
  const tPortal  = makePortalAlphaPng(256);

  // Lean 31 texture layers (only terrain, road, ocean, landmarks - real buildings/trees/props live in city_nature_pack.n3d!)
  const images = [
    tAsphalt.albedoPng, tAsphalt.normalPng, tAsphalt.ormPng, // 0..2
    tUrban.albedoPng,   tUrban.normalPng,   tUrban.ormPng,   // 3..5
    tSand.albedoPng,    tSand.normalPng,    tSand.ormPng,    // 6..8
    tGrass.albedoPng,   tGrass.normalPng,   tGrass.ormPng,   // 9..11
    tCanyon.albedoPng,  tCanyon.normalPng,  tCanyon.ormPng,  // 12..14
    tBill.albedoPng,    tBill.normalPng,    tBill.ormPng,    // 15..17
    tChevron.albedoPng, tChevron.normalPng, tChevron.ormPng, // 18..20
    tSteel.albedoPng,   tSteel.normalPng,   tSteel.ormPng,   // 21..23
    tRamp.albedoPng,    tRamp.normalPng,    tRamp.ormPng,    // 24..26
    tOcean.albedoPng,   tOcean.normalPng,   tOcean.ormPng,   // 27..29
    tPortal,                                                  // 30
  ];

  const mkTex = (name, baseIdx, extra = {}) => ({
    name,
    pbrMetallicRoughness: {
      baseColorFactor: extra.baseColor || [1, 1, 1, 1],
      metallicFactor: extra.metallic ?? 1.0,
      roughnessFactor: extra.roughness ?? 1.0,
      baseColorTexture: { index: baseIdx },
      metallicRoughnessTexture: { index: baseIdx + 2 },
    },
    normalTexture: { index: baseIdx + 1, scale: extra.normalScale ?? 1.0 },
    occlusionTexture: { index: baseIdx + 2 },
    ...(extra.emissive ? {
      emissiveFactor: extra.emissive,
      extensions: { KHR_materials_emissive_strength: { emissiveStrength: extra.emStrength ?? 1.0 } },
    } : {}),
    ...(extra.alphaMode ? { alphaMode: extra.alphaMode } : {}),
    ...(extra.doubleSided ? { doubleSided: true } : {}),
  });
  const mkFlat = (name, col, met, rgh, em = null, emS = 1.0, extra = {}) => ({
    name,
    pbrMetallicRoughness: { baseColorFactor: col, metallicFactor: met, roughnessFactor: rgh },
    ...(em ? { emissiveFactor: em, extensions: { KHR_materials_emissive_strength: { emissiveStrength: emS } } } : {}),
    ...extra,
  });

  // 18 compact materials (keeps total game materials <= 98 / 128!)
  const materials = [
    mkTex('wet_asphalt', 0, { metallic: 0.25 }),                                       // 0
    mkTex('urban_concrete', 3, { metallic: 0.0 }),                                     // 1
    mkTex('beach_sand', 6, { metallic: 0.0 }),                                         // 2
    mkTex('alpine_grass', 9, { metallic: 0.0 }),                                       // 3
    mkTex('canyon_cliff', 12, { metallic: 0.0 }),                                      // 4
    mkTex('billboard_hdr', 15, { emissive: [0.18, 0.16, 0.24], emStrength: 1.05 }),    // 5
    mkTex('chevron_sign', 18, { emissive: [0.32, 0.24, 0.04], emStrength: 1.15 }),     // 6
    mkTex('carbon_steel', 21),                                                         // 7
    mkTex('stunt_ramp', 24, { emissive: [0.06, 0.18, 0.22], emStrength: 1.0 }),        // 8
    mkTex('ocean_water', 27, { baseColor: [0.08, 0.44, 0.64, 0.80], alphaMode: 'BLEND', doubleSided: true }), // 9
    mkFlat('hdr_red', [1, 0.10, 0.06, 1], 0.1, 0.15, [1.0, 0.08, 0.04], 4.8),          // 10
    mkFlat('neon_cyan', [0.16, 0.92, 1.0, 1], 0.1, 0.14, [0.12, 0.88, 1.0], 4.4),      // 11
    mkFlat('neon_magenta', [1.0, 0.20, 0.68, 1], 0.1, 0.14, [1.0, 0.14, 0.62], 4.0),   // 12
    mkFlat('hdr_warm_amber', [0.95, 0.78, 0.48, 1], 0.12, 0.18, [0.95, 0.68, 0.32], 1.55), // 13
    mkFlat('cockpit_glass', [0.06, 0.12, 0.20, 0.65], 0.2, 0.06, null, 1.0, { alphaMode: 'BLEND', doubleSided: true }), // 14
    {
      name: 'checkpoint_portal',
      pbrMetallicRoughness: { baseColorFactor: [0.22, 0.95, 1.0, 0.75], metallicFactor: 0.05, roughnessFactor: 0.12, baseColorTexture: { index: 30 } },
      emissiveFactor: [0.15, 0.92, 1.0], extensions: { KHR_materials_emissive_strength: { emissiveStrength: 3.4 } },
      alphaMode: 'BLEND', doubleSided: true,
    },                                                                                 // 15
    mkFlat('proto_paint', [0.92, 0.22, 0.10, 1], 0.82, 0.18),                          // 16
    mkFlat('proto_white_led', [0.96, 0.98, 1.0, 1], 0.2, 0.12, [0.95, 0.98, 1.0], 4.2),// 17
  ];

  console.log('Building 144x144 photographed terrain, wet highway network & landmarks...');
  const proto = buildPrototypeGT();
  const meshes = [
    { name: 'world_terrain',   prims: buildMultiBiomeTerrain() },
    { name: 'road_network',    prims: buildRoadNetwork() },
    { name: 'ocean_water',     prims: [{ data: buildOceanMesh(), materialIdx: 9 }] },
    { name: 'stunt_ramp',      prims: buildStuntRamp() },
    { name: 'neon_arch',       prims: buildNeonArch() },
    { name: 'chevron_sign',    prims: buildChevronSign() },
    { name: 'neon_billboard',  prims: buildNeonBillboard() },
    { name: 'bridge_pylon',    prims: buildCoastalBridgePylon() },
    { name: 'checkpoint_ring', prims: [{ data: buildCheckpointRing(), materialIdx: 15 }] },
    { name: 'supercar_body',   prims: proto.bodyPrims },
    { name: 'supercar_glass',  prims: [{ data: proto.glassData, materialIdx: 14 }] },
    { name: 'supercar_wheel',  prims: proto.wheelPrims },
  ];

  const glbPath = path.join(OUT_DIR, 'horizon_world.glb');
  const n3dPath = path.join(OUT_DIR, 'horizon_world.n3d');
  const glbBytes = writeGLB(glbPath, { meshes, materials, images });
  const glbGzBytes = zlib.gzipSync(fs.readFileSync(glbPath), { level: 9 }).length;

  console.log(`Compiling photoreal horizon_world.glb (${(glbBytes / 1024).toFixed(1)} KB) -> horizon_world.n3d...`);
  const report = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 14, auditPsnr: true });
  fs.unlinkSync(glbPath);

  const stats = {
    source_glb_kb: +(glbBytes / 1024).toFixed(2),
    source_glb_gz_kb: +(glbGzBytes / 1024).toFixed(2),
    compiled_n3d_kb: report.total_kb,
    ratio_vs_glb_raw: +(glbBytes / report.total_bytes).toFixed(2),
    ratio_vs_glb_gz: +(glbGzBytes / report.total_bytes).toFixed(2),
    meshes: meshes.length,
    materials: materials.length,
    textures: report.textures.length,
    geom_bytes_per_tri: report.geom_bytes_per_tri,
  };
  fs.writeFileSync(path.join(OUT_DIR, 'world-stats.json'), JSON.stringify(stats, null, 2));
  console.log(`\nDONE! Photoreal horizon_world.n3d: ${stats.compiled_n3d_kb} KB | ${stats.materials} mats | ${stats.textures} AVIF maps!`);
  return stats;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  await buildRacingAssets();
}
