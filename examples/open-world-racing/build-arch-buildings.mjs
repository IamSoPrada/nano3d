#!/usr/bin/env node
/**
 * NANO HORIZON — AAA Modular CAD-Precision Architectural Building Pack (`arch_buildings.n3d`).
 *
 * Solves single-atlas blurriness completely (13 cm/texel -> ~0.5 cm/texel = 25x SHARPER up close!):
 * - Uses 6 REAL photographed Poly Haven CC0 1K TILING architectural PBR sets (`diff + nor_gl + arm`):
 *   `concrete_tile_facade`, `large_sandstone_blocks_01`, `brick_wall_001`, `beige_wall_001`,
 *   `metal_plate_02`, `oak_wood_planks` — mapped in exact real-world meters (`~170-220 px/m`)!
 * - Builds 5 distinct CAD-precision architectural buildings with REAL 3D recessed window alcoves,
 *   extruded aluminum/bronze mullions, carved sills & lintels, colonnade lobbies, crisp sloped
 *   storefront awnings, protruding 3D balconies with railings, cedar soffits, rooftop HVAC & spires!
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
const TEX_DIR = '/tmp/nano-arch-tex';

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

function encodeRGBAToPNG(rgba, w, h) {
  return execFileSync(FFMPEG, [
    '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${w}x${h}`, '-i', '-',
    '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', 'rgb24', '-',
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
    albedoPng: encodeRGBAToPNG(diff, size, size),
    normalPng: encodeRGBAToPNG(nor, size, size),
    ormPng:    encodeRGBAToPNG(arm, size, size),
  };
}

/**
 * Generates razor-sharp 512x512 single-pane architectural glass & illuminated interior maps
 * (mapped 1:1 per individual window bay -> ~220 pixels/meter!).
 */
function makeWindowPaneTriple(warmLit, size = 512) {
  const alb = new Uint8Array(size * size * 4);
  const nor = new Uint8Array(size * size * 4);
  const orm = new Uint8Array(size * size * 4);
  const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));

  for (let y = 0; y < size; y++) {
    const v = y / size; // 0 = top, 1 = bottom
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const o = (y * size + x) * 4;

      // Subtle beveled perimeter gasket & interior room depth shading
      const edgeU = Math.min(u, 1 - u);
      const edgeV = Math.min(v, 1 - v);
      const gasket = edgeU < 0.025 || edgeV < 0.025;
      const blind = v < 0.34 ? (0.86 + 0.14 * Math.sin(v * Math.PI * 34)) : 1.0;
      const depthGrad = 0.55 + 0.45 * (1 - v);
      const ceilLight = Math.exp(-((v - 0.12) ** 2) * 38) * (0.6 + 0.4 * Math.cos((u - 0.5) * Math.PI * 2.2));
      const roomCol = (Math.abs(u - 0.5) < 0.015) ? 0.65 : 1.0;
      const floorSlab = v > 0.88 ? 0.52 : 1.0;
      const curtain = (u < 0.16 || u > 0.84) ? (0.78 + 0.08 * Math.sin(u * Math.PI * 26)) : 1.0;

      let r, g, b, ao = 240, rough = 22, metal = 180;
      if (gasket) {
        r = 22; g = 25; b = 30; rough = 185; metal = 40; ao = 140;
      } else if (warmLit) {
        // Warm evening interior room (lobby / hotel suite / lit office) behind glossy glass
        const shade = (0.48 + depthGrad * 0.32 + ceilLight * 0.42) * blind * roomCol * floorSlab * curtain;
        r = 248 * shade;
        g = 198 * shade;
        b = 128 * shade;
        rough = 26;
        metal = 48;
      } else {
        // Deep architectural tinted sky-reflecting curtain-wall glass with subtle interior floor depth
        const diagSheen = 0.85 + 0.25 * Math.sin((u * 0.8 + v * 0.5) * Math.PI);
        const shade = (0.38 + depthGrad * 0.45) * blind * roomCol * floorSlab * diagSheen;
        r = 26 * shade;
        g = 42 * shade;
        b = 62 * shade;
        rough = 18;
        metal = 198;
      }

      alb[o] = clamp255(r); alb[o + 1] = clamp255(g); alb[o + 2] = clamp255(b); alb[o + 3] = 255;
      orm[o] = clamp255(ao); orm[o + 1] = clamp255(rough); orm[o + 2] = clamp255(metal); orm[o + 3] = 255;
      // Subtle real architectural glass wave distortion (large float-glass panes!)
      const nx = Math.sin(u * Math.PI * 2) * 4 + (gasket ? 0 : 0);
      const ny = Math.cos(v * Math.PI * 2) * 4;
      nor[o] = clamp255(128 + nx); nor[o + 1] = clamp255(128 + ny); nor[o + 2] = 255; nor[o + 3] = 255;
    }
  }
  return {
    albedoPng: encodeRGBAToPNG(alb, size, size),
    normalPng: encodeRGBAToPNG(nor, size, size),
    ormPng:    encodeRGBAToPNG(orm, size, size),
  };
}

// Material indices in arch_buildings.n3d (12 shared materials!)
const MAT = {
  CONCRETE: 0, // Poly Haven concrete_tile_facade
  STONE:    1, // Poly Haven large_sandstone_blocks_01
  BRICK:    2, // Poly Haven brick_wall_001
  STUCCO:   3, // Poly Haven beige_wall_001
  METAL:    4, // Poly Haven metal_plate_02 (dark anodized architectural steel/bronze)
  WOOD:     5, // Poly Haven oak_wood_planks (cedar/oak soffits & resort decking)
  GLASS:    6, // Crisp single-pane dark reflective architectural glass
  LIT:      7, // Crisp single-pane warm illuminated interior window
  AWNING:   8, // Matte architectural burgundy storefront awning canvas
  POOL:     9, // Turquoise resort pool water
  LED_WARM: 10,// Warm lobby canopy architectural cove LED
  BEACON:   11,// Aviation red rooftop beacon
};

class MultiMatArchBuilder {
  constructor() {
    this.buckets = new Map();
  }
  _b(matIdx) {
    let b = this.buckets.get(matIdx);
    if (!b) { b = { pos: [], uv: [], idx: [] }; this.buckets.set(matIdx, b); }
    return b;
  }
  v(matIdx, x, y, z, u, v) {
    const b = this._b(matIdx);
    const id = b.pos.length / 3;
    b.pos.push(x, y, z);
    b.uv.push(u, v);
    return id;
  }
  quad(matIdx, a, b, c, d) {
    this._b(matIdx).idx.push(a, b, c, a, c, d);
  }

  /** World-space UV-tiled box (`tileM` meters per 0..1 texture repeat -> razor-sharp ~170 px/m!). */
  addBox(matIdx, cx, cy, cz, sx, sy, sz, tileM = 3.2) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const inv = 1 / tileM;
    const faces = [
      // +Z front
      [[-hx,-hy, hz],[ hx,-hy, hz],[ hx, hy, hz],[-hx, hy, hz], sx * inv, sy * inv],
      // -Z back
      [[ hx,-hy,-hz],[-hx,-hy,-hz],[-hx, hy,-hz],[ hx, hy,-hz], sx * inv, sy * inv],
      // +X right
      [[ hx,-hy, hz],[ hx,-hy,-hz],[ hx, hy,-hz],[ hx, hy, hz], sz * inv, sy * inv],
      // -X left
      [[-hx,-hy,-hz],[-hx,-hy, hz],[-hx, hy, hz],[-hx, hy,-hz], sz * inv, sy * inv],
      // +Y top
      [[-hx, hy, hz],[ hx, hy, hz],[ hx, hy,-hz],[-hx, hy,-hz], sx * inv, sz * inv],
      // -Y bottom
      [[-hx,-hy,-hz],[ hx,-hy,-hz],[ hx,-hy, hz],[-hx,-hy, hz], sx * inv, sz * inv],
    ];
    for (const [p0, p1, p2, p3, wu, wv] of faces) {
      const a = this.v(matIdx, cx + p0[0], cy + p0[1], cz + p0[2], 0, wv);
      const b = this.v(matIdx, cx + p1[0], cy + p1[1], cz + p1[2], wu, wv);
      const c = this.v(matIdx, cx + p2[0], cy + p2[1], cz + p2[2], wu, 0);
      const d = this.v(matIdx, cx + p3[0], cy + p3[1], cz + p3[2], 0, 0);
      this.quad(matIdx, a, b, c, d);
    }
  }

  /** Adds a crisp geometric sloped architectural storefront awning wedge along a cardinal face. */
  addAwning(matIdx, face, uPos, yTop, halfFaceDist, width, dropY, projZ) {
    const hw = width * 0.5;
    // Local coords: lx in [-hw, +hw], ly in [yTop - dropY, yTop], lz out from wall [0, projZ]
    const toW = (lx, ly, lz) => {
      const out = halfFaceDist + lz;
      if (face === 0) return [uPos + lx, ly,  out];
      if (face === 1) return [uPos - lx, ly, -out];
      if (face === 2) return [ out, ly, uPos - lx];
      return [-out, ly, uPos + lx];
    };
    const p = (lx, ly, lz, u, v) => {
      const [wx, wy, wz] = toW(lx, ly, lz);
      return this.v(matIdx, wx, wy, wz, u, v);
    };
    // Sloped top canopy face
    const t0 = p(-hw, yTop, 0, 0, 0), t1 = p(hw, yTop, 0, width / 2, 0);
    const t2 = p(hw, yTop - dropY, projZ, width / 2, 1), t3 = p(-hw, yTop - dropY, projZ, 0, 1);
    this.quad(matIdx, t0, t3, t2, t1);
    // Front valance lip
    const vH = 0.24;
    const f0 = p(-hw, yTop - dropY - vH, projZ, 0, 1), f1 = p(hw, yTop - dropY - vH, projZ, width / 2, 1);
    const f2 = p(hw, yTop - dropY, projZ, width / 2, 0), f3 = p(-hw, yTop - dropY, projZ, 0, 0);
    this.quad(matIdx, f0, f1, f2, f3);
    // Left & right triangular side gussets
    const l0 = p(-hw, yTop, 0, 0, 0), l1 = p(-hw, yTop - dropY, 0, 0, 1), l2 = p(-hw, yTop - dropY, projZ, 1, 1);
    this._b(matIdx).idx.push(l0, l1, l2);
    const r0 = p(hw, yTop, 0, 0, 0), r1 = p(hw, yTop - dropY, projZ, 1, 1), r2 = p(hw, yTop - dropY, 0, 0, 1);
    this._b(matIdx).idx.push(r0, r1, r2);
  }

  /**
   * Builds a crisp 1:1 UV single-pane window + extruded 3D mullions, sill & optional Juliet balcony
   * on face `0:+Z, 1:-Z, 2:+X, 3:-X` at wall surface `wallDist`!
   */
  addWindow(face, uPos, yBot, w, h, wallDist, opts = {}) {
    const {
      lit = false, frameMat = MAT.METAL, sillMat = MAT.STONE,
      mullionCols = 2, hasTransom = true, hasSill = true, hasBalcony = false,
    } = opts;
    const hw = w * 0.5;
    const glassMat = lit ? MAT.LIT : MAT.GLASS;
    const toW = (lx, ly, lz) => {
      const out = wallDist + lz;
      if (face === 0) return [uPos + lx, ly,  out];
      if (face === 1) return [uPos - lx, ly, -out];
      if (face === 2) return [ out, ly, uPos - lx];
      return [-out, ly, uPos + lx];
    };
    const boxLocal = (mat, lx, ly, lz, sx, sy, sz, tile = 2.6) => {
      const [wx, wy, wz] = toW(lx, ly, lz);
      if (face === 0 || face === 1) this.addBox(mat, wx, wy, wz, sx, sy, sz, tile);
      else this.addBox(mat, wx, wy, wz, sz, sy, sx, tile);
    };

    // 1. Razor-sharp single-pane glass quad (UV 0..1 on THIS window -> 220 px/m!) slightly proud of inner wall
    const [a0, a1, a2] = toW(-hw, yBot, 0.03);
    const [b0, b1, b2] = toW( hw, yBot, 0.03);
    const [c0, c1, c2] = toW( hw, yBot + h, 0.03);
    const [d0, d1, d2] = toW(-hw, yBot + h, 0.03);
    const va = this.v(glassMat, a0, a1, a2, 0, 1);
    const vb = this.v(glassMat, b0, b1, b2, 1, 1);
    const vc = this.v(glassMat, c0, c1, c2, 1, 0);
    const vd = this.v(glassMat, d0, d1, d2, 0, 0);
    this.quad(glassMat, va, vb, vc, vd);

    // 2. Real 3D protruding outer window frame jambs + head + inner mullions (creates true depth & shadows!)
    const fT = 0.13, fD = 0.24;
    boxLocal(frameMat, -hw, yBot + h * 0.5, fD * 0.5, fT, h + fT, fD);
    boxLocal(frameMat,  hw, yBot + h * 0.5, fD * 0.5, fT, h + fT, fD);
    boxLocal(frameMat,   0, yBot + h,       fD * 0.5, w + fT, fT, fD);
    boxLocal(frameMat,   0, yBot,           fD * 0.5, w + fT, fT, fD);

    if (mullionCols >= 2) {
      for (let m = 1; m < mullionCols; m++) {
        const lx = -hw + (w * m) / mullionCols;
        boxLocal(frameMat, lx, yBot + h * 0.5, 0.09, 0.075, h, 0.14);
      }
    }
    if (hasTransom) {
      boxLocal(frameMat, 0, yBot + h * 0.68, 0.09, w, 0.08, 0.14);
    }

    // 3. Carved projecting architectural windowsill & top lintel
    if (hasSill) {
      boxLocal(sillMat, 0, yBot - 0.10, 0.22, w + 0.36, 0.16, 0.42, 2.5);
      boxLocal(sillMat, 0, yBot + h + 0.12, 0.18, w + 0.32, 0.20, 0.34, 2.5);
    }

    // 4. Optional protruding 3D architectural Juliet balcony + wrought-iron handrail!
    if (hasBalcony) {
      const bDepth = 0.95, bW = w + 0.55;
      boxLocal(sillMat, 0, yBot - 0.14, bDepth * 0.5, bW, 0.22, bDepth, 2.8);
      boxLocal(frameMat, 0, yBot + 0.92, bDepth - 0.06, bW, 0.07, 0.07);
      boxLocal(frameMat, 0, yBot + 0.48, bDepth - 0.06, bW, 0.05, 0.05);
      boxLocal(frameMat, -bW * 0.48, yBot + 0.46, bDepth - 0.06, 0.07, 0.95, 0.07);
      boxLocal(frameMat,  bW * 0.48, yBot + 0.46, bDepth - 0.06, 0.07, 0.95, 0.07);
      boxLocal(frameMat, -bW * 0.48, yBot + 0.92, bDepth * 0.5, 0.07, 0.07, bDepth);
      boxLocal(frameMat,  bW * 0.48, yBot + 0.92, bDepth * 0.5, 0.07, 0.07, bDepth);
    }
  }

  finish() {
    const prims = [];
    for (const [materialIdx, b] of this.buckets.entries()) {
      if (b.idx.length === 0) continue;
      const positions = new Float32Array(b.pos);
      const uvs = new Float32Array(b.uv);
      const indices = new Uint32Array(b.idx);
      const normals = computeMissingNormals(positions, indices);
      prims.push({ materialIdx, data: { positions, normals, uvs, indices } });
    }
    return prims;
  }
}

function detHash(a, b, c) {
  let n = Math.imul(a, 374761393) + Math.imul(b, 668265263) + Math.imul(c, 1442695041);
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

// ============================================================================
// 1. Art Deco Limestone Skyscraper (`bldg_artdeco`, 74m tall, 16x16m base)
// ============================================================================
function buildArtDecoSkyscraper() {
  const g = new MultiMatArchBuilder();
  const baseW = 16.0;

  // Ground Lobby Podium (0..7.5m) with sandstone colonnade, recessed warm lobby windows & cedar-soffit marquee!
  g.addBox(MAT.STONE, 0, 3.75, 0, baseW, 7.5, baseW, 3.0);
  g.addBox(MAT.STONE, 0, 7.75, 0, baseW + 0.9, 0.65, baseW + 0.9, 3.0);
  for (let face = 0; face < 4; face++) {
    for (const u of [-4.6, 0, 4.6]) {
      g.addWindow(face, u, 0.7, 3.3, 4.8, baseW * 0.5, {
        lit: true, frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 3, hasTransom: true, hasSill: true,
      });
    }
    // Corner heavy rusticated sandstone piers
    const s = baseW * 0.5 + 0.16;
    if (face < 2) {
      g.addBox(MAT.STONE, -baseW * 0.5, 3.75, face === 0 ? s : -s, 1.3, 7.5, 0.45, 2.8);
      g.addBox(MAT.STONE,  baseW * 0.5, 3.75, face === 0 ? s : -s, 1.3, 7.5, 0.45, 2.8);
    }
  }
  // Flagship entrance cantilevered marquee canopy on +Z & -Z fronts with warm cedar soffit + LED trim!
  for (const sz of [1, -1]) {
    g.addBox(MAT.METAL, 0, 6.05, sz * (baseW * 0.5 + 1.35), 9.2, 0.45, 2.7, 2.5);
    g.addBox(MAT.WOOD,  0, 5.80, sz * (baseW * 0.5 + 1.35), 8.6, 0.08, 2.4, 2.2);
    g.addBox(MAT.LED_WARM, 0, 5.75, sz * (baseW * 0.5 + 2.45), 8.4, 0.07, 0.10, 1.0);
  }

  // Main Fluted Art Deco Shaft (7.5..48.5m, 11 floors, 13.6m wide)
  const midW = 13.6;
  g.addBox(MAT.STONE, 0, 28.0, 0, midW, 41.0, midW, 3.2);
  for (let face = 0; face < 4; face++) {
    // Continuous vertical Art Deco sandstone pilasters framing recessed window bays!
    for (const px of [-6.4, -3.2, 0, 3.2, 6.4]) {
      const out = midW * 0.5 + 0.22;
      if (face === 0) g.addBox(MAT.STONE, px, 28.0,  out, 0.72, 41.4, 0.44, 3.0);
      if (face === 1) g.addBox(MAT.STONE, px, 28.0, -out, 0.72, 41.4, 0.44, 3.0);
      if (face === 2) g.addBox(MAT.STONE,  out, 28.0, px, 0.44, 41.4, 0.72, 3.0);
      if (face === 3) g.addBox(MAT.STONE, -out, 28.0, px, 0.44, 41.4, 0.72, 3.0);
    }
    for (let fl = 0; fl < 10; fl++) {
      const y = 9.2 + fl * 3.85;
      for (const bx of [-4.8, -1.6, 1.6, 4.8]) {
        const lit = detHash(face + 1, fl + 3, Math.round(bx * 10)) > 0.62;
        g.addWindow(face, bx, y, 2.25, 2.65, midW * 0.5, {
          lit, frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: false, hasSill: false,
        });
      }
    }
  }
  g.addBox(MAT.STONE, 0, 48.9, 0, midW + 0.9, 0.9, midW + 0.9, 3.0);

  // Upper Chrysler-style Stepped Setbacks + Crown & Spire (49..74m)
  const upW = 9.8;
  g.addBox(MAT.STONE, 0, 55.2, 0, upW, 12.6, upW, 3.0);
  for (let face = 0; face < 4; face++) {
    for (let fl = 0; fl < 3; fl++) {
      const y = 50.4 + fl * 3.7;
      for (const bx of [-2.8, 0, 2.8]) {
        g.addWindow(face, bx, y, 2.1, 2.5, upW * 0.5, {
          lit: fl === 2 || detHash(face, fl, bx) > 0.55,
          frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: false, hasSill: false,
        });
      }
    }
  }
  g.addBox(MAT.METAL, 0, 62.6, 0, 7.2, 2.4, 7.2, 2.8);
  g.addBox(MAT.LED_WARM, 0, 61.6, 0, upW + 0.15, 0.28, upW + 0.15, 1.0);
  g.addBox(MAT.METAL, 0, 68.5, 0, 0.55, 11.0, 0.55, 2.5);
  g.addBox(MAT.BEACON, 0, 74.2, 0, 0.65, 0.65, 0.65, 1.0);

  return g.finish();
}

// ============================================================================
// 2. Glass & Steel Curtain-Wall Skyscraper (`bldg_office`, 58m tall, 22x22m base)
// ============================================================================
function buildOfficeSkyscraper() {
  const g = new MultiMatArchBuilder();
  const W = 21.6;

  // Street-Level Double-Height Structural Concrete & Glass Atrium (0..7.6m)
  g.addBox(MAT.CONCRETE, 0, 3.8, 0, W - 1.2, 7.6, W - 1.2, 3.4);
  g.addBox(MAT.CONCRETE, 0, 7.8, 0, W + 0.6, 0.85, W + 0.6, 3.4);
  for (let face = 0; face < 4; face++) {
    // Full-height perimeter structural concrete columns (`0.85m` crisp piers)
    for (const u of [-9.4, -4.7, 0, 4.7, 9.4]) {
      const out = W * 0.5;
      if (face === 0) g.addBox(MAT.CONCRETE, u, 3.8,  out, 0.9, 7.6, 0.9, 3.2);
      if (face === 1) g.addBox(MAT.CONCRETE, u, 3.8, -out, 0.9, 7.6, 0.9, 3.2);
      if (face === 2) g.addBox(MAT.CONCRETE,  out, 3.8, u, 0.9, 7.6, 0.9, 3.2);
      if (face === 3) g.addBox(MAT.CONCRETE, -out, 3.8, u, 0.9, 7.6, 0.9, 3.2);
    }
    for (const u of [-7.05, -2.35, 2.35, 7.05]) {
      g.addWindow(face, u, 0.35, 3.9, 6.4, (W - 1.2) * 0.5, {
        lit: true, frameMat: MAT.METAL, sillMat: MAT.METAL, mullionCols: 2, hasTransom: true, hasSill: false,
      });
    }
  }

  // Flagship Curtain-Wall Office Shaft (8..52m, 11 floors): crisp concrete corner shear walls + true 3D aluminum mullions!
  const tW = 20.6;
  g.addBox(MAT.CONCRETE, 0, 30.0, 0, tW, 44.0, tW, 3.4);
  // Corner architectural concrete cladding wings projecting 0.45m proud of glass curtain wall
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    g.addBox(MAT.CONCRETE, sx * (tW * 0.5 - 0.8), 30.0, sz * (tW * 0.5 - 0.8), 2.4, 44.4, 2.4, 3.4);
  }
  for (let face = 0; face < 4; face++) {
    for (let fl = 0; fl < 11; fl++) {
      const y = 9.0 + fl * 3.85;
      // Continuous extruded horizontal dark aluminum spandrel band on every floor!
      const out = tW * 0.5 + 0.14;
      if (face === 0) g.addBox(MAT.METAL, 0, y - 0.25,  out, tW - 3.6, 0.55, 0.28, 2.8);
      if (face === 1) g.addBox(MAT.METAL, 0, y - 0.25, -out, tW - 3.6, 0.55, 0.28, 2.8);
      if (face === 2) g.addBox(MAT.METAL,  out, y - 0.25, 0, 0.28, 0.55, tW - 3.6, 2.8);
      if (face === 3) g.addBox(MAT.METAL, -out, y - 0.25, 0, 0.28, 0.55, tW - 3.6, 2.8);

      for (const u of [-6.4, -3.2, 0, 3.2, 6.4]) {
        const lit = detHash(face + 11, fl + 7, Math.round(u)) > 0.66;
        g.addWindow(face, u, y, 2.95, 3.10, tW * 0.5, {
          lit, frameMat: MAT.METAL, sillMat: MAT.METAL, mullionCols: 2, hasTransom: false, hasSill: false,
        });
      }
    }
  }

  // Rooftop Mechanical Penthouse, Parapet & Glowing Sky-Crown (52..58m)
  g.addBox(MAT.CONCRETE, 0, 52.6, 0, tW + 0.6, 1.3, tW + 0.6, 3.4);
  g.addBox(MAT.METAL,    0, 55.2, 0, 14.5, 4.4, 14.5, 3.0);
  g.addBox(MAT.CONCRETE, 0, 57.6, 0, 15.0, 0.55, 15.0, 3.4);
  g.addBox(MAT.LED_WARM, 0, 52.2, 0, tW + 0.72, 0.24, tW + 0.72, 1.0);

  return g.finish();
}

// ============================================================================
// 3. Metropolitan Brick & Limestone Grand Hotel (`bldg_hotel`, 36m tall, 24x20m)
// ============================================================================
function buildGrandHotel() {
  const g = new MultiMatArchBuilder();
  const W = 23.2, D = 19.6;

  // Street-Level Carved Limestone Boutique Base (0..6.4m) with sloped burgundy awnings & warm storefronts!
  g.addBox(MAT.STONE, 0, 3.2, 0, W, 6.4, D, 3.0);
  g.addBox(MAT.STONE, 0, 6.65, 0, W + 0.8, 0.65, D + 0.8, 3.0);
  for (let face = 0; face < 4; face++) {
    const isZ = face < 2;
    const span = isZ ? W : D;
    const dist = (isZ ? D : W) * 0.5;
    const bays = isZ ? [-7.6, -2.55, 2.55, 7.6] : [-6.0, 0, 6.0];
    for (const u of bays) {
      g.addWindow(face, u, 0.55, 3.6, 4.1, dist, {
        lit: true, frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 3, hasTransom: true, hasSill: true,
      });
      // Crisp geometric sloped burgundy fabric cafe/hotel awning (ZERO melted blobs!)
      g.addAwning(MAT.AWNING, face, u, 5.25, dist, 4.1, 0.95, 1.45);
    }
  }

  // Real Photographed Red-Ochre Brick Guestroom Tower (6.5..31.5m, 6 floors) + 3D Juliet Balconies!
  const bW = W - 0.6, bD = D - 0.6;
  g.addBox(MAT.BRICK, 0, 19.0, 0, bW, 25.0, bD, 2.4);
  // Corner carved limestone quoins framing brick walls
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    g.addBox(MAT.STONE, sx * (bW * 0.5), 19.0, sz * (bD * 0.5), 1.15, 25.2, 1.15, 2.8);
  }
  for (let face = 0; face < 4; face++) {
    const isZ = face < 2;
    const dist = (isZ ? bD : bW) * 0.5;
    const bays = isZ ? [-7.8, -3.9, 0, 3.9, 7.8] : [-6.0, -2.0, 2.0, 6.0];
    for (let fl = 0; fl < 6; fl++) {
      const y = 8.2 + fl * 3.85;
      for (let bi = 0; bi < bays.length; bi++) {
        const u = bays[bi];
        const lit = detHash(face + 23, fl + 5, bi + 1) > 0.54;
        g.addWindow(face, u, y, 2.35, 2.55, dist, {
          lit, frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: true, hasSill: true,
          hasBalcony: (fl % 2 === 1) && (bi % 2 === 0),
        });
      }
    }
  }

  // Projecting Limestone Roof Cornice + Recessed Penthouse & Cedar Pergola (31.5..36m)
  g.addBox(MAT.STONE, 0, 31.8, 0, bW + 1.3, 0.85, bD + 1.3, 2.8);
  g.addBox(MAT.STONE, 0, 32.8, 0, bW + 0.5, 1.15, bD + 0.5, 2.8);
  g.addBox(MAT.CONCRETE, 0, 34.4, 0, bW - 6.5, 3.2, bD - 6.5, 3.2);
  g.addBox(MAT.WOOD, 0, 36.15, 0, bW - 5.5, 0.35, bD - 5.5, 2.4);

  return g.finish();
}

// ============================================================================
// 4. Modern Terraced Concrete & Cedar Mixed-Use Tower (`bldg_futuristic`, 48m tall, 24x22m)
//    (Replaces clunky white saucer blob with crisp contemporary Miami/Milan flagship tower!)
// ============================================================================
function buildModernTerracedTower() {
  const g = new MultiMatArchBuilder();
  const W = 23.0, D = 21.0;

  // Ground Double-Height Retail Podium (0..7.2m)
  g.addBox(MAT.CONCRETE, 0, 3.6, 0, W, 7.2, D, 3.4);
  for (let face = 0; face < 4; face++) {
    const isZ = face < 2;
    const dist = (isZ ? D : W) * 0.5;
    const bays = isZ ? [-7.2, 0, 7.2] : [-6.0, 0, 6.0];
    for (const u of bays) {
      g.addWindow(face, u, 0.5, 5.2, 5.4, dist, {
        lit: true, frameMat: MAT.METAL, sillMat: MAT.CONCRETE, mullionCols: 3, hasTransom: true, hasSill: false,
      });
    }
  }

  // Sculptural Alternating Cantilevered Concrete + Cedar-Soffit Terraces (7.2..46m, 9 floors)
  const coreW = 18.8, coreD = 17.2;
  g.addBox(MAT.CONCRETE, 0, 26.5, 0, coreW, 38.8, coreD, 3.4);
  for (let fl = 0; fl < 9; fl++) {
    const ySlab = 7.4 + fl * 4.2;
    const shiftX = (fl % 2 === 0) ? 1.4 : -1.4;
    const shiftZ = (fl % 3 === 0) ? 1.0 : -0.8;
    const slabW = coreW + 4.0, slabD = coreD + 3.6;
    // Deep architectural concrete balcony slab + warm photographed cedar wood underside!
    g.addBox(MAT.CONCRETE, shiftX, ySlab + 0.25, shiftZ, slabW, 0.52, slabD, 3.4);
    g.addBox(MAT.WOOD,     shiftX, ySlab - 0.04, shiftZ, slabW - 0.4, 0.08, slabD - 0.4, 2.2);
    // Crisp dark steel terrace guardrail framing the cantilevered slab
    g.addBox(MAT.METAL, shiftX, ySlab + 1.25, shiftZ + slabD * 0.5 - 0.06, slabW, 0.09, 0.09, 2.5);
    g.addBox(MAT.METAL, shiftX, ySlab + 1.25, shiftZ - slabD * 0.5 + 0.06, slabW, 0.09, 0.09, 2.5);
    g.addBox(MAT.METAL, shiftX + slabW * 0.5 - 0.06, ySlab + 1.25, shiftZ, 0.09, 0.09, slabD, 2.5);
    g.addBox(MAT.METAL, shiftX - slabW * 0.5 + 0.06, ySlab + 1.25, shiftZ, 0.09, 0.09, slabD, 2.5);

    // Floor-to-ceiling recessed glass windows across all 4 walls
    for (let face = 0; face < 4; face++) {
      const isZ = face < 2;
      const dist = (isZ ? coreD : coreW) * 0.5;
      const bays = isZ ? [-6.0, -2.0, 2.0, 6.0] : [-5.2, 0, 5.2];
      for (let bi = 0; bi < bays.length; bi++) {
        const lit = detHash(face + 41, fl + 9, bi) > 0.60;
        g.addWindow(face, bays[bi], ySlab + 0.52, 3.4, 3.35, dist, {
          lit, frameMat: MAT.METAL, sillMat: MAT.CONCRETE, mullionCols: 2, hasTransom: false, hasSill: false,
        });
      }
    }
  }
  // Roof crown & architectural warm cove light
  g.addBox(MAT.CONCRETE, 0, 46.2, 0, coreW + 2.4, 0.9, coreD + 2.4, 3.4);
  g.addBox(MAT.METAL,    0, 47.4, 0, 11.0, 1.8, 10.0, 3.0);
  g.addBox(MAT.LED_WARM, 0, 45.6, 0, coreW + 2.5, 0.22, coreD + 2.5, 1.0);

  return g.finish();
}

// ============================================================================
// 5. Luxury Oceanfront Beach Resort Hotel (`bldg_resort`, 16.5m tall, 34x32m)
// ============================================================================
function buildBeachResort() {
  const g = new MultiMatArchBuilder();
  const W = 34.0, D = 30.0;

  // Raised coastal travertine terrace deck + turquoise infinity swimming pool!
  g.addBox(MAT.STONE, 0, 0.45, 0, W, 0.9, D, 3.2);
  g.addBox(MAT.POOL,  0, 0.94, 6.2, 16.5, 0.12, 9.8, 3.0);
  // Cedar poolside wooden deck strips flanking the infinity pool
  g.addBox(MAT.WOOD, -11.5, 0.94, 6.2, 5.5, 0.10, 10.2, 2.0);
  g.addBox(MAT.WOOD,  11.5, 0.94, 6.2, 5.5, 0.10, 10.2, 2.0);

  // Main 4-story Mediterranean Stucco Wing (back half) + Twin Side Ocean-View Wings (U-shape!)
  const mainH = 14.8;
  g.addBox(MAT.STUCCO, 0, 0.9 + mainH * 0.5, -7.2, 32.0, mainH, 12.6, 3.2);
  g.addBox(MAT.STUCCO, -12.6, 0.9 + 11.2 * 0.5, 5.8, 6.8, 11.2, 14.0, 3.2);
  g.addBox(MAT.STUCCO,  12.6, 0.9 + 11.2 * 0.5, 5.8, 6.8, 11.2, 14.0, 3.2);

  // Continuous deep resort balconies + cedar ceilings + glass suites on front & back of main wing!
  for (let fl = 0; fl < 4; fl++) {
    const y = 1.2 + fl * 3.55;
    if (fl > 0) {
      g.addBox(MAT.STUCCO, 0, y, -0.2, 32.6, 0.34, 2.2, 3.2);
      g.addBox(MAT.WOOD,   0, y - 0.19, -0.2, 32.0, 0.08, 2.0, 2.2);
      g.addBox(MAT.METAL,  0, y + 1.05, 0.85, 32.4, 0.08, 0.08, 2.5);
    }
    for (const u of [-12.0, -7.2, -2.4, 2.4, 7.2, 12.0]) {
      g.addWindow(0, u, y + 0.18, 3.8, 2.95, -0.9, {
        lit: fl === 0 || detHash(71, fl, Math.round(u)) > 0.48,
        frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: false, hasSill: false,
      });
      g.addWindow(1, u, y + 0.18, 3.8, 2.95, 13.5, {
        lit: fl === 0 || detHash(83, fl, Math.round(u)) > 0.55,
        frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: false, hasSill: false,
      });
    }
  }
  // Flat Mediterranean overhanging cedar roof eaves & poolside cabana pergolas
  g.addBox(MAT.WOOD,   0, 15.9, -7.2, 34.0, 0.45, 14.8, 2.4);
  g.addBox(MAT.STUCCO, 0, 16.3, -7.2, 33.6, 0.42, 14.4, 3.2);
  g.addBox(MAT.WOOD, -12.6, 12.3, 5.8, 7.8, 0.35, 15.2, 2.4);
  g.addBox(MAT.WOOD,  12.6, 12.3, 5.8, 7.8, 0.35, 15.2, 2.4);
  g.addBox(MAT.LED_WARM, 0, 15.5, 0.2, 32.0, 0.16, 0.16, 1.0);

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
    asset: { version: '2.0', generator: 'Nano3D AAA CAD Architecture Builder' },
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

console.log('Loading 6 REAL photographed Poly Haven CC0 architectural PBR sets...');
const tConcrete = loadPolyHavenTriple('concrete_tile_facade', 512, [0.92, 0.94, 0.97]);
const tStone    = loadPolyHavenTriple('large_sandstone_blocks_01', 512, [1.02, 0.98, 0.92]);
const tBrick    = loadPolyHavenTriple('brick_wall_001', 512, [1.02, 0.94, 0.88]);
const tStucco   = loadPolyHavenTriple('beige_wall_001', 512, [1.04, 1.01, 0.96]);
const tMetal    = loadPolyHavenTriple('metal_plate_02', 512, [0.38, 0.42, 0.48]);
const tWood     = loadPolyHavenTriple('oak_wood_planks', 512, [0.96, 0.84, 0.72]);
const tGlass    = makeWindowPaneTriple(false, 512);
const tLit      = makeWindowPaneTriple(true, 512);

const images = [
  tConcrete.albedoPng, tConcrete.normalPng, tConcrete.ormPng, // 0..2
  tStone.albedoPng,    tStone.normalPng,    tStone.ormPng,    // 3..5
  tBrick.albedoPng,    tBrick.normalPng,    tBrick.ormPng,    // 6..8
  tStucco.albedoPng,   tStucco.normalPng,   tStucco.ormPng,   // 9..11
  tMetal.albedoPng,    tMetal.normalPng,    tMetal.ormPng,    // 12..14
  tWood.albedoPng,     tWood.normalPng,     tWood.ormPng,     // 15..17
  tGlass.albedoPng,    tGlass.normalPng,    tGlass.ormPng,    // 18..20
  tLit.albedoPng,      tLit.normalPng,      tLit.ormPng,      // 21..23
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
  mkTex('arch_concrete_tile', 0,  { metallic: 0.05 }),                                              // 0
  mkTex('arch_sandstone',     3,  { metallic: 0.0 }),                                               // 1
  mkTex('arch_brick',         6,  { metallic: 0.0 }),                                               // 2
  mkTex('arch_stucco',        9,  { metallic: 0.0 }),                                               // 3
  mkTex('arch_dark_metal',    12, { metallic: 0.85, roughness: 0.65 }),                             // 4
  mkTex('arch_oak_wood',      15, { metallic: 0.0 }),                                               // 5
  mkTex('arch_curtain_glass', 18, { metallic: 0.88, roughness: 0.25 }),                             // 6
  mkTex('arch_interior_lit',  21, { metallic: 0.22, roughness: 0.32, emissive: [0.46, 0.34, 0.18], emStrength: 1.05 }), // 7
  mkFlat('arch_awning_canvas',[0.54, 0.11, 0.12, 1], 0.0, 0.86),                                    // 8
  mkFlat('arch_resort_pool',  [0.08, 0.62, 0.78, 1], 0.12, 0.08, [0.06, 0.45, 0.60], 0.85),         // 9
  mkFlat('arch_warm_led',     [1.0, 0.86, 0.62, 1],  0.1, 0.18, [1.0, 0.78, 0.45], 2.4),            // 10
  mkFlat('arch_red_beacon',   [1.0, 0.12, 0.08, 1],  0.1, 0.15, [1.0, 0.08, 0.05], 4.6),            // 11
];

const meshes = [
  { name: 'bldg_artdeco',    prims: buildArtDecoSkyscraper() },
  { name: 'bldg_office',     prims: buildOfficeSkyscraper() },
  { name: 'bldg_hotel',      prims: buildGrandHotel() },
  { name: 'bldg_futuristic', prims: buildModernTerracedTower() },
  { name: 'bldg_resort',     prims: buildBeachResort() },
];

for (const m of meshes) {
  const tris = m.prims.reduce((s, p) => s + ((p.data.indices.length / 3) | 0), 0);
  console.log(`  + ${m.name.padEnd(18)} ${String(tris).padStart(6)} crisp CAD tris (${m.prims.length} PBR materials)`);
}

const glbPath = path.join(OUT_DIR, '_arch_buildings_tmp.glb');
const n3dPath = path.join(OUT_DIR, 'arch_buildings.n3d');
const glbBytes = writeGLB(glbPath, { meshes, materials, images });
const glbGz = zlib.gzipSync(fs.readFileSync(glbPath), { level: 9 }).length;
const rep = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 13, auditPsnr: true });
fs.unlinkSync(glbPath);

console.log(`\nDONE! arch_buildings.n3d: ${(rep.total_bytes / 1024).toFixed(1)} KB (${(glbBytes / rep.total_bytes).toFixed(2)}x smaller than ${(glbBytes / 1048576).toFixed(2)} MB raw GLB / ${(glbGz / rep.total_bytes).toFixed(2)}x vs gz GLB) | ${materials.length} mats | ${rep.textures.length} AVIF maps!`);
