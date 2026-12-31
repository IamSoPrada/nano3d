#!/usr/bin/env node
/**
 * NANO HORIZON — Photorealistic Highway Landmarks, Gantries, Billboards & Checkpoints (`horizon_world.n3d`).
 *
 * Lean, realistic replacement for the legacy landmark pack:
 * - Removes dead unused terrain/road/ocean/stunt_ramp/prototype meshes (saving ~850 KB & 11 material slots!)
 * - Replaces cartoon neon pink/cyan portals (`neon_arch`) with realistic brushed-steel overhead highway
 *   directional guide-sign truss gantries (`Interstate / Coastal Hwy / Downtown` reflective green boards
 *   + warm overhead luminaire downlights!)
 * - Replaces synthwave circle billboards (`neon_billboard`) with realistic structural steel highway
 *   advertising billboards featuring crisp architectural/automotive graphic art & upper floodlight bar!
 * - Replaces cyan-laser bridge pylons (`bridge_pylon`) with realistic weathered concrete & dark-steel
 *   cable-stayed suspension bridge towers + stay-cable anchors & aviation obstruction beacons!
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { computeMissingNormals } from '../../src/converter/parse-gltf.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets');
const ARCH_TEX = '/tmp/nano-arch-tex';

function findFFmpeg() {
  for (const p of ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', '/usr/bin/ffmpeg']) {
    if (fs.existsSync(p)) return p;
  }
  return 'ffmpeg';
}
const FFMPEG = findFFmpeg();
const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));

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
  const dir = path.join(ARCH_TEX, folderName);
  const diff = decodeImageToRGBA(path.join(dir, 'diff.jpg'), size);
  const nor  = decodeImageToRGBA(path.join(dir, 'nor.jpg'), size);
  const arm  = decodeImageToRGBA(path.join(dir, 'arm.jpg'), size);
  if (tint) {
    for (let i = 0; i < diff.length; i += 4) {
      diff[i]     = clamp255(diff[i]     * tint[0]);
      diff[i + 1] = clamp255(diff[i + 1] * tint[1]);
      diff[i + 2] = clamp255(diff[i + 2] * tint[2]);
    }
  }
  return {
    albedoPng: encodeRGBAToPNG(diff, size, size, false),
    normalPng: encodeRGBAToPNG(nor, size, size, false),
    ormPng:    encodeRGBAToPNG(arm, size, size, false),
  };
}

function buildNormalFromHeight(hField, size, strength = 2.4) {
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

/**
 * Realistic Reflective Green Interstate / Expressway Overhead Highway Guide Sign Board!
 */
function makeHighwayGuideSignTriple(size = 512) {
  const alb = new Uint8Array(size * size * 4);
  const orm = new Uint8Array(size * size * 4);
  const hField = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x, o = idx * 4;

      // Retroreflective dark emerald DOT highway sign green + crisp white border & lane arrows
      const outerMargin = u < 0.018 || u > 0.982 || v < 0.045 || v > 0.955;
      const whiteBorder = !outerMargin && (
        (u >= 0.024 && u <= 0.036) || (u >= 0.964 && u <= 0.976) ||
        (v >= 0.065 && v <= 0.092) || (v >= 0.908 && v <= 0.935)
      );
      const panelSplit = Math.abs(u - 0.64) < 0.008;

      // Clean geometric highway route shield, text bars & downward lane arrows
      const inExitBadge = u > 0.68 && u < 0.93 && v > 0.14 && v < 0.30;
      const inShield = Math.hypot((u - 0.13) * 1.4, (v - 0.34)) < 0.085;
      const shieldTop = inShield && v < 0.30;

      // crisp segmented highway typography blocks (reads authentically at highway speed!)
      const charCell = Math.sin(u * Math.PI * 52) > -0.45;
      const row1 = charCell && v > 0.24 && v < 0.36 && u > 0.22 && u < 0.57;
      const row2 = charCell && v > 0.44 && v < 0.54 && u > 0.22 && u < 0.52;
      const row3 = charCell && v > 0.44 && v < 0.55 && u > 0.70 && u < 0.91;

      // Downward lane guide arrows at bottom of overhead sign
      let arrow = false;
      for (const ax of [0.28, 0.46, 0.80]) {
        const du = Math.abs(u - ax);
        const shaft = du < 0.011 && v > 0.65 && v < 0.81;
        const head = v >= 0.76 && v <= 0.86 && du < (0.86 - v) * 0.42;
        if (shaft || head) arrow = true;
      }

      // Subtle micro-prismatic retroreflective honeycomb shimmer & panel seam
      const seam = ((y & 63) === 0) ? 0.86 : 1.0;
      let r = 11 * seam, g = 74 * seam, b = 52 * seam;
      let rough = 92, metal = 28, ao = 242, h = 0.50;

      if (outerMargin || panelSplit) {
        r = 28; g = 32; b = 36; rough = 135; metal = 160; h = 0.42;
      } else if (inExitBadge) {
        // Classic highway amber/yellow EXIT ONLY tab
        const badgeText = charCell && v > 0.19 && v < 0.25 && u > 0.72 && u < 0.89;
        r = badgeText ? 24 : 232;
        g = badgeText ? 26 : 178;
        b = badgeText ? 28 : 24;
        rough = 84; h = 0.58;
      } else if (shieldTop) {
        r = 178; g = 34; b = 38; rough = 80; h = 0.58;
      } else if (inShield) {
        r = 26; g = 74; b = 158; rough = 80; h = 0.58;
      } else if (whiteBorder || row1 || row2 || row3 || arrow) {
        r = 236; g = 240; b = 242; rough = 76; metal = 18; h = 0.60;
      }

      alb[o] = clamp255(r); alb[o + 1] = clamp255(g); alb[o + 2] = clamp255(b); alb[o + 3] = 255;
      orm[o] = clamp255(ao); orm[o + 1] = clamp255(rough); orm[o + 2] = clamp255(metal); orm[o + 3] = 255;
      hField[idx] = h;
    }
  }
  return {
    albedoPng: encodeRGBAToPNG(alb, size, size, false),
    normalPng: encodeRGBAToPNG(buildNormalFromHeight(hField, size, 2.0), size, size, false),
    ormPng:    encodeRGBAToPNG(orm, size, size, false),
  };
}

/**
 * Realistic High-Contrast Architectural / Grand-Tour Roadside Billboard Canvas
 * (Warm golden-hour coastal photography gradient + crisp dark editorial layout, zero neon synthwave borders!).
 */
function makeEditorialBillboardTriple(size = 512) {
  const alb = new Uint8Array(size * size * 4);
  const orm = new Uint8Array(size * size * 4);
  const hField = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x, o = idx * 4;

      // Dark anodized aluminum outer frame molding
      const frame = u < 0.025 || u > 0.975 || v < 0.045 || v > 0.955;
      const matBorder = !frame && (u < 0.045 || u > 0.955 || v < 0.08 || v > 0.92);

      // Left 58%: rich warm architectural dusk sky -> mountain ridge silhouette -> glossy road reflection
      const skyT = Math.max(0, Math.min(1, v / 0.62));
      let r = 34 + skyT * 182;
      let g = 46 + skyT * 108;
      let b = 68 + skyT * 42;

      const ridgeY = 0.56 + Math.sin(u * 7.5) * 0.055 + Math.cos(u * 17.0) * 0.022;
      if (v > ridgeY) {
        // Dark coastal mountain & wet highway foreground
        const roadLine = Math.abs(u - (0.34 - (v - ridgeY) * 0.45)) < 0.012;
        r = roadLine ? 228 : 22 + (v - ridgeY) * 28;
        g = roadLine ? 182 : 25 + (v - ridgeY) * 26;
        b = roadLine ? 88  : 32 + (v - ridgeY) * 30;
      }

      // Right 40%: sleek charcoal-black luxury watch / grand-tourismo editorial typography block
      if (u > 0.60) {
        r = 20; g = 22; b = 26;
        const charSeg = Math.sin(u * Math.PI * 58) > -0.38;
        const headline = charSeg && u > 0.65 && u < 0.91 && v > 0.28 && v < 0.39;
        const subline  = charSeg && u > 0.65 && u < 0.85 && v > 0.46 && v < 0.52;
        const accentRule = u > 0.65 && u < 0.78 && v > 0.60 && v < 0.625;
        if (headline) { r = 240; g = 238; b = 232; }
        else if (subline) { r = 168; g = 174; b = 182; }
        else if (accentRule) { r = 212; g = 62; b = 38; }
      }

      // Subtle top floodlight illumination falloff across vinyl canvas
      const lampWash = 0.82 + 0.26 * (1 - v) * (0.75 + 0.25 * Math.cos(u * Math.PI * 6));
      r *= lampWash; g *= lampWash; b *= lampWash;

      let rough = 128, metal = 14, ao = 244, h = 0.5 + Math.sin(u * Math.PI * 16) * 0.02;
      if (frame) {
        r = 34; g = 37; b = 42; rough = 110; metal = 190; ao = 200; h = 0.75;
      } else if (matBorder) {
        r = 236; g = 236; b = 232; rough = 140; metal = 10; h = 0.54;
      }

      alb[o] = clamp255(r); alb[o + 1] = clamp255(g); alb[o + 2] = clamp255(b); alb[o + 3] = 255;
      orm[o] = clamp255(ao); orm[o + 1] = clamp255(rough); orm[o + 2] = clamp255(metal); orm[o + 3] = 255;
      hField[idx] = h;
    }
  }
  return {
    albedoPng: encodeRGBAToPNG(alb, size, size, false),
    normalPng: encodeRGBAToPNG(buildNormalFromHeight(hField, size, 1.8), size, size, false),
    ormPng:    encodeRGBAToPNG(orm, size, size, false),
  };
}

function makeChevronTriple(size = 512) {
  const alb = new Uint8Array(size * size * 4);
  const orm = new Uint8Array(size * size * 4);
  const hField = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x, o = idx * 4;
      const chev = (((u * 2.5) + Math.abs(v - 0.5) * 1.8) % 1);
      const isY = chev < 0.52;
      alb[o]     = isY ? 238 : 22;
      alb[o + 1] = isY ? 186 : 24;
      alb[o + 2] = isY ? 20  : 28;
      alb[o + 3] = 255;
      orm[o] = 240; orm[o + 1] = isY ? 78 : 145; orm[o + 2] = 32; orm[o + 3] = 255;
      hField[idx] = isY ? 0.60 : 0.46;
    }
  }
  return {
    albedoPng: encodeRGBAToPNG(alb, size, size, false),
    normalPng: encodeRGBAToPNG(buildNormalFromHeight(hField, size, 2.2), size, size, false),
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
      rgba[o]     = clamp255(40 + stripe * 90);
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

  addBox(cx, cy, cz, sx, sy, sz, uvScale = 0.35) {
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

  addQuadPlaneZ(cx, cy, z, w, h, front = true) {
    const hw = w * 0.5, hh = h * 0.5;
    if (front) {
      const a = this.v(cx - hw, cy - hh, z, 0, 1);
      const b = this.v(cx + hw, cy - hh, z, 1, 1);
      const c = this.v(cx + hw, cy + hh, z, 1, 0);
      const d = this.v(cx - hw, cy + hh, z, 0, 0);
      this.quad(a, b, c, d);
    } else {
      const a = this.v(cx + hw, cy - hh, z, 0, 1);
      const b = this.v(cx - hw, cy - hh, z, 1, 1);
      const c = this.v(cx - hw, cy + hh, z, 1, 0);
      const d = this.v(cx + hw, cy + hh, z, 0, 0);
      this.quad(a, b, c, d);
    }
  }

  addCylinder(cx, cy, cz, rBot, rTop, h, segs = 10) {
    const start = this.pos.length / 3;
    const h0 = -h * 0.5, h1 = h * 0.5;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a), u = i / segs;
      this.v(cx + ca * rBot, cy + h0, cz + sa * rBot, u, 0);
      this.v(cx + ca * rTop, cy + h1, cz + sa * rTop, u, 1);
    }
    for (let i = 0; i < segs; i++) {
      const i0 = start + i * 2;
      this.quad(i0, i0 + 3, i0 + 2, i0); // wait - let's use exact outward CCW winding!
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

// Fix cylinder helper cleanly with exact outward CCW winding:
GeoBuilder.prototype.addCylinder = function addCylinder(cx, cy, cz, rBot, rTop, h, segs = 10) {
  const start = this.pos.length / 3;
  const h0 = -h * 0.5, h1 = h * 0.5;
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a), u = i / segs;
    this.v(cx + ca * rBot, cy + h0, cz + sa * rBot, u, 0);
    this.v(cx + ca * rTop, cy + h1, cz + sa * rTop, u, h * 0.25);
  }
  for (let i = 0; i < segs; i++) {
    const o = start + i * 2;
    this.idx.push(o, o + 3, o + 2, o, o + 1, o + 3);
  }
};

/** Round bar between two points in any direction (stay cables, braces), open at both ends. */
GeoBuilder.prototype.addRod = function addRod(a, b, radius, segs = 6) {
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const len = Math.hypot(d[0], d[1], d[2]);
  for (let k = 0; k < 3; k++) d[k] /= len;
  const ref = Math.abs(d[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
  const u = [d[1] * ref[2] - d[2] * ref[1], d[2] * ref[0] - d[0] * ref[2], d[0] * ref[1] - d[1] * ref[0]];
  const uLen = Math.hypot(u[0], u[1], u[2]);
  for (let k = 0; k < 3; k++) u[k] /= uLen;
  const w = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]];
  const start = this.pos.length / 3;
  for (let i = 0; i <= segs; i++) {
    const ang = (i / segs) * Math.PI * 2, c = Math.cos(ang) * radius, s = Math.sin(ang) * radius;
    const o = [u[0] * c + w[0] * s, u[1] * c + w[1] * s, u[2] * c + w[2] * s];
    this.v(a[0] + o[0], a[1] + o[1], a[2] + o[2], i / segs, 0);
    this.v(b[0] + o[0], b[1] + o[1], b[2] + o[2], i / segs, len * 0.25);
  }
  for (let i = 0; i < segs; i++) {
    const o = start + i * 2;
    this.idx.push(o, o + 2, o + 3, o, o + 3, o + 1);
  }
};

/**
 * 1. Realistic Galvanized Steel Space-Frame Highway Overhead Guide-Sign Gantry (`neon_arch`).
 */
function buildHighwaySignGantry() {
  const steel = new GeoBuilder(), concrete = new GeoBuilder(), sign = new GeoBuilder(), lamp = new GeoBuilder();
  const span = 22.8, hBot = 7.4, hTop = 9.2;

  // Concrete crash pedestals + twin vertical galvanized steel columns on each shoulder
  for (const s of [-1, 1]) {
    const x = s * (span * 0.5);
    concrete.addBox(x, 0.75, 0, 1.05, 1.5, 1.65, 0.45);
    steel.addCylinder(x, 5.2, -0.45, 0.20, 0.18, 8.6, 10);
    steel.addCylinder(x, 5.2,  0.45, 0.20, 0.18, 8.6, 10);
    for (let y = 2.2; y <= 8.6; y += 1.6) {
      steel.addBox(x, y, 0, 0.14, 0.12, 0.90, 0.5);
    }
  }

  // Overhead 4-chord box-truss space frame spanning across the highway
  for (const y of [hBot, hTop]) {
    for (const z of [-0.48, 0.48]) {
      steel.addBox(0, y, z, span + 0.6, 0.16, 0.16, 0.4);
    }
  }
  for (let x = -10.5; x <= 10.5; x += 2.1) {
    steel.addBox(x, (hBot + hTop) * 0.5, -0.48, 0.11, hTop - hBot, 0.11, 0.5);
    steel.addBox(x, (hBot + hTop) * 0.5,  0.48, 0.11, hTop - hBot, 0.11, 0.5);
    steel.addBox(x, hBot, 0, 0.11, 0.11, 0.96, 0.5);
    steel.addBox(x, hTop, 0, 0.11, 0.11, 0.96, 0.5);
  }

  // Reflective green Interstate / Expressway directional sign boards (both directions!) + catwalk & downlights
  const signW = 14.2, signH = 3.15, signY = 8.35;
  steel.addBox(0, signY,  0.56, signW + 0.25, signH + 0.20, 0.10, 0.4);
  steel.addBox(0, signY, -0.56, signW + 0.25, signH + 0.20, 0.10, 0.4);
  sign.addQuadPlaneZ(0, signY,  0.63, signW, signH, true);
  sign.addQuadPlaneZ(0, signY, -0.63, signW, signH, false);

  // Maintenance catwalk grate + 4 warm LED sign-wash floodlight fixtures
  steel.addBox(0, 6.62,  1.05, signW + 0.6, 0.08, 0.65, 0.5);
  steel.addBox(0, 6.62, -1.05, signW + 0.6, 0.08, 0.65, 0.5);
  for (const lx of [-5.2, -1.8, 1.8, 5.2]) {
    for (const sz of [-1, 1]) {
      steel.addBox(lx, 6.72, sz * 1.28, 0.55, 0.10, 0.26, 0.5);
      lamp.addBox(lx,  6.76, sz * 1.22, 0.46, 0.05, 0.18, 1.0);
    }
  }

  return [
    { data: steel.finish(),    materialIdx: 0 },
    { data: concrete.finish(), materialIdx: 1 },
    { data: sign.finish(),     materialIdx: 2 },
    { data: lamp.finish(),     materialIdx: 5 },
  ];
}

/**
 * 2. Realistic Steel Truss Roadside Advertising Billboard (`neon_billboard`).
 */
function buildEditorialBillboard() {
  const steel = new GeoBuilder(), concrete = new GeoBuilder(), board = new GeoBuilder(), lamp = new GeoBuilder();
  concrete.addBox(0, 0.45, 0, 1.5, 0.9, 1.5, 0.45);
  steel.addCylinder(0, 4.6, 0, 0.36, 0.30, 8.6, 12);
  steel.addBox(0, 9.5, 0, 11.2, 4.8, 0.42, 0.35);
  // Service catwalk + 3 gooseneck upper floodlights on front & back
  for (const sz of [-1, 1]) {
    steel.addBox(0, 6.95, sz * 0.52, 11.0, 0.09, 0.55, 0.4);
    for (const lx of [-3.6, 0, 3.6]) {
      steel.addBox(lx, 12.12, sz * 0.58, 0.10, 0.10, 0.95, 0.5);
      steel.addBox(lx, 12.06, sz * 1.02, 0.62, 0.12, 0.28, 0.5);
      lamp.addBox(lx,  12.00, sz * 0.98, 0.52, 0.04, 0.20, 1.0);
    }
  }
  board.addQuadPlaneZ(0, 9.5,  0.23, 10.7, 4.4, true);
  board.addQuadPlaneZ(0, 9.5, -0.23, 10.7, 4.4, false);
  return [
    { data: steel.finish(),    materialIdx: 0 },
    { data: concrete.finish(), materialIdx: 1 },
    { data: board.finish(),    materialIdx: 3 },
    { data: lamp.finish(),     materialIdx: 5 },
  ];
}

/**
 * 3. Realistic Concrete & Structural Steel Cable-Stayed Bridge Tower (`bridge_pylon`).
 */
function buildCoastalBridgePylon() {
  const concrete = new GeoBuilder(), steel = new GeoBuilder(), lamp = new GeoBuilder(), red = new GeoBuilder();
  const span = 23.2, h = 44.0;
  // Sculpted tapered architectural concrete A-frame/H-frame bridge towers + crossbeams
  concrete.addBox(-span * 0.5, h * 0.5, 0, 2.35, h, 3.0, 0.28);
  concrete.addBox( span * 0.5, h * 0.5, 0, 2.35, h, 3.0, 0.28);
  concrete.addBox(0, 12.8, 0, span + 1.4, 1.9, 2.4, 0.28);
  concrete.addBox(0, 33.5, 0, span + 1.2, 2.1, 2.3, 0.28);
  concrete.addBox(0, h - 1.1, 0, span + 1.8, 2.2, 2.5, 0.28);

  // Diagonal tensioned steel stay-cables fanning cleanly from upper tower anchorages!
  for (const side of [-1, 1]) {
    const px = side * (span * 0.5);
    for (const [yTop, zBot] of [[39.5, 22], [35.0, 15], [30.5, 9], [39.5, -22], [35.0, -15], [30.5, -9]]) {
      // The ground beside the road is up to 1.1 m above or below the tower base, so the cable and its
      // concrete anchor block both reach below the lowest of these heights
      const yFoot = -1.4;
      steel.addRod([px, yTop, 0], [px, yFoot, zBot], 0.075, 6);
      concrete.addBox(px, 0.05, zBot * (yTop - 0.6) / (yTop - yFoot), 0.9, 2.9, 1.3, 0.28);
    }
    // Subtle warm architectural uplight grazing wash + FAA aviation red dual beacons at tower summit
    lamp.addBox(px, 12.0, 1.56, 0.95, 0.14, 0.14, 1.0);
    red.addBox(px, h + 0.85, 0, 0.55, 0.65, 0.55, 1.0);
  }
  return [
    { data: concrete.finish(), materialIdx: 1 },
    { data: steel.finish(),    materialIdx: 0 },
    { data: lamp.finish(),     materialIdx: 5 },
    { data: red.finish(),      materialIdx: 6 },
  ];
}

function buildChevronSign() {
  const pole = new GeoBuilder(), face = new GeoBuilder();
  pole.addCylinder(0, 1.1, 0, 0.065, 0.065, 2.2, 8);
  pole.addBox(0, 1.95, -0.04, 1.48, 0.98, 0.05, 0.5);
  face.addQuadPlaneZ(0, 1.95, 0.02, 1.42, 0.92, true);
  face.addQuadPlaneZ(0, 1.95, -0.08, 1.42, 0.92, false);
  return [{ data: pole.finish(), materialIdx: 0 }, { data: face.finish(), materialIdx: 4 }];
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
    asset: { version: '2.0', generator: 'Nano3D Horizon Realistic Highway Landmarks Builder' },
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
  console.log('Building lean photorealistic highway landmarks (`horizon_world.n3d`)...');

  const tSteel    = loadPolyHavenTriple('metal_plate_02', 512, [0.72, 0.75, 0.80]);
  const tConcrete = loadPolyHavenTriple('concrete_tile_facade', 512, [0.96, 0.96, 0.95]);
  const tSign     = makeHighwayGuideSignTriple(512);
  const tBill     = makeEditorialBillboardTriple(512);
  const tChevron  = makeChevronTriple(512);
  const tPortal   = makePortalAlphaPng(256);

  // Only 16 texture layers & 8 materials (saves 10 material slots & 15 texture layers for urban streetscape!)
  const images = [
    tSteel.albedoPng,    tSteel.normalPng,    tSteel.ormPng,    // 0..2
    tConcrete.albedoPng, tConcrete.normalPng, tConcrete.ormPng, // 3..5
    tSign.albedoPng,     tSign.normalPng,     tSign.ormPng,     // 6..8
    tBill.albedoPng,     tBill.normalPng,     tBill.ormPng,     // 9..11
    tChevron.albedoPng,  tChevron.normalPng,  tChevron.ormPng,  // 12..14
    tPortal,                                                    // 15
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
  });
  const mkFlat = (name, col, met, rgh, em = null, emS = 1.0) => ({
    name,
    pbrMetallicRoughness: { baseColorFactor: col, metallicFactor: met, roughnessFactor: rgh },
    ...(em ? { emissiveFactor: em, extensions: { KHR_materials_emissive_strength: { emissiveStrength: emS } } } : {}),
  });

  const materials = [
    mkTex('gantry_galv_steel', 0,  { metallic: 0.85, roughness: 0.52 }),                                   // 0
    mkTex('pylon_concrete',    3,  { metallic: 0.02, roughness: 0.88 }),                                   // 1
    mkTex('highway_guide_sign',6,  { metallic: 0.15, roughness: 0.42, emissive: [0.03, 0.14, 0.09], emStrength: 0.85 }), // 2
    mkTex('billboard_canvas',  9,  { metallic: 0.08, roughness: 0.48, emissive: [0.16, 0.14, 0.12], emStrength: 0.90 }), // 3
    mkTex('chevron_reflective',12, { metallic: 0.18, roughness: 0.40, emissive: [0.26, 0.20, 0.03], emStrength: 1.05 }), // 4
    mkFlat('floodlight_warm',  [1.0, 0.92, 0.78, 1], 0.1, 0.15, [1.0, 0.86, 0.64], 3.4),                   // 5
    mkFlat('faa_aviation_red', [1.0, 0.12, 0.08, 1], 0.1, 0.15, [1.0, 0.08, 0.05], 4.6),                   // 6
    {
      name: 'checkpoint_portal',
      pbrMetallicRoughness: { baseColorFactor: [0.22, 0.95, 1.0, 0.75], metallicFactor: 0.05, roughnessFactor: 0.12, baseColorTexture: { index: 15 } },
      emissiveFactor: [0.15, 0.92, 1.0], extensions: { KHR_materials_emissive_strength: { emissiveStrength: 3.4 } },
      alphaMode: 'BLEND', doubleSided: true,
    },                                                                                                      // 7
  ];

  const meshes = [
    { name: 'neon_arch',       prims: buildHighwaySignGantry() },
    { name: 'chevron_sign',    prims: buildChevronSign() },
    { name: 'neon_billboard',  prims: buildEditorialBillboard() },
    { name: 'bridge_pylon',    prims: buildCoastalBridgePylon() },
    { name: 'checkpoint_ring', prims: [{ data: buildCheckpointRing(), materialIdx: 7 }] },
  ];

  const glbPath = path.join(OUT_DIR, '_horizon_world_tmp.glb');
  const n3dPath = path.join(OUT_DIR, 'horizon_world.n3d');
  const glbBytes = writeGLB(glbPath, { meshes, materials, images });
  const report = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 13, auditPsnr: true });
  fs.unlinkSync(glbPath);

  const stats = {
    source_glb_kb: +(glbBytes / 1024).toFixed(1),
    compiled_n3d_kb: +(report.total_bytes / 1024).toFixed(1),
    meshes: report.meshes.length,
    materials: materials.length,
    textures: report.textures.length,
  };
  fs.writeFileSync(path.join(OUT_DIR, 'world-stats.json'), JSON.stringify(stats, null, 2));
  console.log(`\nDONE! horizon_world.n3d: ${stats.compiled_n3d_kb} KB | ${stats.materials} mats | ${stats.textures} AVIF maps!`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  buildRacingAssets().catch((err) => { console.error(err); process.exit(1); });
}
