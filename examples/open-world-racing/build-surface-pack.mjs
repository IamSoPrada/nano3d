#!/usr/bin/env node
/**
 * NANO HORIZON — AAA Surface PBR Texture Pack Compiler (`assets/surfaces/`).
 *
 * Compiles 7 REAL photographed Poly Haven CC0 1K PBR sets into compact high-PSNR WebP
 * assets loaded by `TerrainRoadPlugin` with 16x Anisotropic Filtering & GPU Mipmaps:
 *   0: `asphalt`  (1024x1024 real `asphalt_track` + bitumen tar cracks, oil-lane polish,
 *                  weathered thermoplastic highway markings & FIA red-white serrated apex curbs!)
 *   1: `concrete` (512x512 real `concrete_pavement_02` — Downtown urban blocks & sidewalks)
 *   2: `sand`     (512x512 real `coast_sand_03` — Fine golden coastal beach sand)
 *   3: `grass`    (512x512 real `aerial_grass_rock` — Lush alpine valley turf)
 *   4: `mud`      (512x512 real `brown_mud_leaves_01` — Forest floor earth, moss & fallen needles)
 *   5: `cliff`    (512x512 real `cliff_side` — Stratified canyon & mountain slope rock)
 *   6: `gravel`   (512x512 real `gravel_road` — Crushed roadside gravel shoulder collar)
 *   7: `soil`     (512x512 real `red_mud_stones` — Red earth of cut slopes)
 *   8: `needles`  (512x512 real `forrest_ground_03` — Fallen pine needles)
 *
 * Sets with `height` keep the scanned height in the blue channel of `_arm` (bare ground has no metal),
 * so the terrain shader can lay needles into the hollows and let rock stick out of the soil.
 *
 * Missing sources are downloaded from Poly Haven (CC0). Rebuild only some sets: `--only=cliff,soil,needles`.
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets', 'surfaces');
const SRC_DIR = '/tmp/nano-aaa-surfaces';

function findBin(name) {
  for (const dir of ['/opt/homebrew/bin', '/usr/local/bin', '/usr/bin']) {
    const p = path.join(dir, name);
    if (fs.existsSync(p)) return p;
  }
  return name;
}
const FFMPEG = findBin('ffmpeg');
const AVIFENC = findBin('avifenc');

async function fetchSource(name) {
  const dir = path.join(SRC_DIR, name);
  const files = await (await fetch(`https://api.polyhaven.com/files/${name}`)).json();
  fs.mkdirSync(dir, { recursive: true });
  for (const [out, map] of [['diff', files.Diffuse], ['nor', files.nor_gl], ['arm', files.arm], ['disp', files.Displacement]]) {
    const dst = path.join(dir, `${out}.jpg`);
    if (!fs.existsSync(dst)) fs.writeFileSync(dst, Buffer.from(await (await fetch(map['1k'].jpg.url)).arrayBuffer()));
  }
}

function decodeRGBA(filePath, size) {
  return new Uint8Array(execFileSync(FFMPEG, [
    '-v', 'error', '-i', filePath,
    '-vf', `scale=${size}:${size}:flags=lanczos`,
    '-f', 'rawvideo', '-pix_fmt', 'rgba', '-',
  ], { maxBuffer: 64 * 1024 * 1024 }));
}

function encodeAVIF(rgba, size, outPath, isLinear = false) {
  const tmpPng = `${outPath}.tmp.png`;
  execFileSync(FFMPEG, [
    '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${size}x${size}`, '-i', '-',
    '-pix_fmt', 'rgb24', tmpPng,
  ], { input: Buffer.from(rgba), maxBuffer: 64 * 1024 * 1024 });
  execFileSync(AVIFENC, [
    '-s', '8', '-y', isLinear ? '444' : '420',
    '-q', isLinear ? '62' : '58',
    tmpPng, outPath,
  ], { stdio: 'ignore' });
  fs.unlinkSync(tmpPng);
}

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
  return smoothNoise(u, v, 6, seed) * 0.52 + smoothNoise(u, v, 12, seed + 17) * 0.30 + smoothNoise(u, v, 24, seed + 53) * 0.18;
}
const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));
const mixC = (a, b, t) => a * (1 - t) + b * t;

fs.mkdirSync(OUT_DIR, { recursive: true });
const ONLY = process.argv.find((a) => a.startsWith('--only='))?.slice(7).split(',');

// 1. Build ULTRA-CRISP 1024x1024 AAA Photographed Highway Asphalt (`asphalt_alb/nor/arm.webp`)
if (!ONLY || ONLY.includes('asphalt')) {
  console.log('Building 1024x1024 AAA Photographed Highway Asphalt (tar cracks, aggregate micro-grain, weathered markings, FIA curbs)...');
  await fetchSource('asphalt_track');
  const S = 1024;
  const dir = path.join(SRC_DIR, 'asphalt_track');
  // Tile raw 512x512 asphalt twice horizontally and twice vertically across the 1024x1024 road ribbon
  // so individual gravel stones are razor-sharp ~0.8 cm scale!
  const rawAlb = decodeRGBA(path.join(dir, 'diff.jpg'), 512);
  const rawNor = decodeRGBA(path.join(dir, 'nor.jpg'),  512);
  const rawArm = decodeRGBA(path.join(dir, 'arm.jpg'),  512);

  const alb = new Uint8Array(S * S * 4);
  const nor = new Uint8Array(S * S * 4);
  const arm = new Uint8Array(S * S * 4);

  for (let y = 0; y < S; y++) {
    const v = y / S;
    const sy = y & 511;
    for (let x = 0; x < S; x++) {
      const u = x / S;
      const sx = x & 511;
      const so = (sy * 512 + sx) * 4;
      const o = (y * S + x) * 4;

      // Boost stone-aggregate micro-contrast slightly so asphalt NEVER looks like smooth plastic!
      const lum = (rawAlb[so] + rawAlb[so + 1] + rawAlb[so + 2]) / (3 * 255);
      const grit = (lum - 0.5) * 1.45;
      // Realistic worn twin-wheel-track rubber patina in each lane (u=0.22/0.34 and u=0.66/0.78) + center oil drip!
      const wheelWear =
        Math.exp(-(((u - 0.22) * 16) ** 2)) + Math.exp(-(((u - 0.36) * 16) ** 2)) +
        Math.exp(-(((u - 0.64) * 16) ** 2)) + Math.exp(-(((u - 0.78) * 16) ** 2));
      const oilStrip = Math.exp(-(((u - 0.29) * 18) ** 2)) + Math.exp(-(((u - 0.71) * 18) ** 2));

      // Subtle longitudinal paving seam at lane center (clean motorsport highway, zero fake spaghetti cracks!)
      const seam = Math.exp(-(((u - 0.50) * 95) ** 2)) * 0.14;

      // Subtle lateral aggregate tonal modulation
      const baseMul = 0.78 + grit * 0.24 - wheelWear * 0.08 - oilStrip * 0.06 - seam;
      let r = rawAlb[so]     * baseMul;
      let g = rawAlb[so + 1] * baseMul * 1.01;
      let b = rawAlb[so + 2] * baseMul * 1.04;
      let ao = rawArm[so];
      let rough = Math.max(108, Math.min(244, rawArm[so + 1] * (0.96 - wheelWear * 0.15 - oilStrip * 0.10)));
      let metal = Math.min(22, rawArm[so + 2]);
      let nx = rawNor[so], ny = rawNor[so + 1], nz = rawNor[so + 2];

      // Subtle aggregate stone relief so grazing sunlight catches fine asphalt pebbles cleanly
      nx = clamp255(128 + (nx - 128) * 1.15);
      ny = clamp255(128 + (ny - 128) * 1.15);

      // Weathered thermoplastic road paint (aggregate stone tips poke subtly through the paint!)
      const chip = smoothNoise(u * 8, v * 16, 48, 701);
      const paintMask = Math.max(0.55, Math.min(0.94, 0.78 + grit * 0.32 - (chip < 0.18 ? 0.28 : 0)));

      if (u < 0.058 || u > 0.942) {
        // Raised FIA serrated red-white apex rumble curb with weathered tire scuffs!
        const block = ((v * 8) | 0) & 1;
        const scuff = smoothNoise(u * 12, v * 24, 32, 911) * 0.14;
        const curbR = block ? 214 : 232, curbG = block ? 40 : 234, curbB = block ? 36 : 238;
        r = mixC(r, curbR * (1 - scuff), 0.88);
        g = mixC(g, curbG * (1 - scuff), 0.88);
        b = mixC(b, curbB * (1 - scuff), 0.88);
        rough = 155;
        // Ribbed 3D normal serrations on apex curbs
        const rib = Math.sin(v * Math.PI * 48) * 44;
        ny = clamp255(128 + (ny - 128) * 0.5 + rib);
      } else if (Math.abs(u - 0.078) < 0.009 || Math.abs(u - 0.922) < 0.009) {
        // Outer white highway shoulder stripe
        r = mixC(r, 232, paintMask); g = mixC(g, 235, paintMask); b = mixC(b, 240, paintMask);
        rough = 126;
      } else if (Math.abs(u - 0.486) < 0.0075 || Math.abs(u - 0.514) < 0.0075) {
        // Double yellow center divider lines
        r = mixC(r, 244, paintMask); g = mixC(g, 186, paintMask); b = mixC(b, 34, paintMask);
        rough = 120;
      } else if ((Math.abs(u - 0.285) < 0.0065 || Math.abs(u - 0.715) < 0.0065) && ((v * 4) % 1) < 0.44) {
        // Dashed lane markers
        r = mixC(r, 226, paintMask); g = mixC(g, 230, paintMask); b = mixC(b, 238, paintMask);
        rough = 130;
      }

      alb[o] = clamp255(r); alb[o + 1] = clamp255(g); alb[o + 2] = clamp255(b); alb[o + 3] = 255;
      nor[o] = nx;          nor[o + 1] = ny;          nor[o + 2] = nz;          nor[o + 3] = 255;
      arm[o] = clamp255(ao); arm[o + 1] = clamp255(rough); arm[o + 2] = clamp255(metal); arm[o + 3] = 255;
    }
  }
  encodeAVIF(alb, S, path.join(OUT_DIR, 'asphalt_alb.avif'), false);
  encodeAVIF(nor, S, path.join(OUT_DIR, 'asphalt_nor.avif'), true);
  encodeAVIF(arm, S, path.join(OUT_DIR, 'asphalt_arm.avif'), true);
}

// 2. Encode the 6 REAL Photographed Poly Haven Terrain Strata (512x512 crisp tiling PBR!)
const TERRAIN_SETS = [
  { key: 'concrete', folder: 'concrete_pavement_02', tint: [0.88, 0.90, 0.93] },
  { key: 'sand',     folder: 'coast_sand_03',        tint: [1.08, 1.02, 0.92] },
  { key: 'grass',    folder: 'aerial_grass_rock',    tint: [0.90, 1.06, 0.80] },
  { key: 'mud',      folder: 'brown_mud_leaves_01',  tint: [0.94, 0.90, 0.84] },
  { key: 'cliff',    folder: 'cliff_side',           tint: [1.08, 0.86, 0.88], height: true },
  { key: 'gravel',   folder: 'gravel_road',          tint: [0.96, 0.95, 0.93] },
  { key: 'soil',     folder: 'red_mud_stones',       tint: [1.16, 1.02, 0.98], height: true },
  { key: 'needles',  folder: 'forrest_ground_03',    tint: [0.86, 0.70, 0.60], height: true },
];

for (const st of TERRAIN_SETS) {
  if (ONLY && !ONLY.includes(st.key)) continue;
  const S = 512;
  const dir = path.join(SRC_DIR, st.folder);
  await fetchSource(st.folder);
  const alb = decodeRGBA(path.join(dir, 'diff.jpg'), S);
  const nor = decodeRGBA(path.join(dir, 'nor.jpg'),  S);
  const arm = decodeRGBA(path.join(dir, 'arm.jpg'),  S);
  if (st.tint) {
    for (let i = 0; i < alb.length; i += 4) {
      alb[i]     = clamp255(alb[i]     * st.tint[0]);
      alb[i + 1] = clamp255(alb[i + 1] * st.tint[1]);
      alb[i + 2] = clamp255(alb[i + 2] * st.tint[2]);
    }
  }
  if (st.height) {
    // Stretch the height to the full range: scans use only a part of it
    const h = decodeRGBA(path.join(dir, 'disp.jpg'), S);
    const sorted = Uint8Array.from({ length: S * S }, (_, i) => h[i * 4]).sort();
    const lo = sorted[(S * S * 0.01) | 0], hi = sorted[(S * S * 0.99) | 0];
    for (let i = 0; i < h.length; i += 4) arm[i + 2] = clamp255(((h[i] - lo) / (hi - lo)) * 255);
  }
  encodeAVIF(alb, S, path.join(OUT_DIR, `${st.key}_alb.avif`), false);
  encodeAVIF(nor, S, path.join(OUT_DIR, `${st.key}_nor.avif`), true);
  encodeAVIF(arm, S, path.join(OUT_DIR, `${st.key}_arm.avif`), true);
  console.log(`  + Encoded ${st.key} (${st.folder}) 512x512 AVIF PBR triple`);
}

const files = fs.readdirSync(OUT_DIR).filter((f) => f.endsWith('.avif'));
const totalBytes = files.reduce((s, f) => s + fs.statSync(path.join(OUT_DIR, f)).size, 0);
console.log(`\nDONE! ${files.length} real Poly Haven PBR AVIF maps in assets/surfaces/: ${(totalBytes / 1024).toFixed(1)} KB total!`);
