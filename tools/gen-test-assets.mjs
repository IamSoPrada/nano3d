#!/usr/bin/env node
/**
 * Generates REAL standard glTF 2.0 (.glb) and Wavefront (.obj + .mtl) 3D models with
 * 512x512 PBR textures (Albedo, Independent Normal Map, ORM), crisp painted decals,
 * and a rigged 12-bone animated character — then compiles them to .n3d via nano3d-convert!
 *
 * Both Three.js (GLTFLoader) and Nano3D (.n3d) render these EXACT SAME source models.
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../src/converter/cli.mjs';
import { isMain } from '../src/converter/cli-entry.mjs';
import { computeMissingNormals } from '../src/converter/parse-gltf.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ASSET_DIR = path.join(ROOT, 'demo', 'assets');
const FIXTURE_DIR = path.join(ROOT, 'test', 'fixtures');

function findFFmpeg() {
  for (const p of ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', '/usr/bin/ffmpeg']) {
    if (fs.existsSync(p)) return p;
  }
  return 'ffmpeg';
}
const FFMPEG = findFFmpeg();

function encodeRGBAToPNG(rgba, w, h, keepAlpha = false) {
  return execFileSync(FFMPEG, [
    '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${w}x${h}`, '-i', '-',
    '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', keepAlpha ? 'rgba' : 'rgb24', '-',
  ], { input: Buffer.from(rgba), maxBuffer: 32 * 1024 * 1024 });
}

// Fast deterministic value noise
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
  return smoothNoise(u, v, 8, seed) * 0.5 + smoothNoise(u, v, 16, seed + 17) * 0.3 + smoothNoise(u, v, 32, seed + 53) * 0.2;
}

/**
 * Generates rich 512x512 PBR maps where Normal Map contains INDEPENDENT physical relief
 * (beveled seams, rivets, panels, micro-scratches) NOT derived from Albedo luminance!
 */
function makePBRMaps(style, size = 512) {
  const alb = new Uint8Array(size * size * 4);
  const nrm = new Uint8Array(size * size * 4);
  const orm = new Uint8Array(size * size * 4);
  const hField = new Float32Array(size * size);

  const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x;
      const o = idx * 4;

      let r = 180, g = 180, b = 180, ao = 240, rough = 140, metal = 30, h = 0.5;

      if (style === 'mech_armor') {
        // Painted titanium plates + crisp cobalt/amber tactical decals + independent rivets
        const n = fbm(u, v, 11);
        const gx = (x % 128), gy = (y % 128);
        const seam = gx < 4 || gy < 4;
        const nearEdge = (gx === 14 || gx === 114) && (gy === 14 || gy === 114);
        const rivetD = Math.min(
          Math.hypot(gx - 14, gy - 14), Math.hypot(gx - 114, gy - 14),
          Math.hypot(gx - 14, gy - 114), Math.hypot(gx - 114, gy - 114),
        );
        // Base brushed titanium color
        r = 165 + n * 28; g = 176 + n * 26; b = 192 + n * 24;
        metal = 205; rough = 78 + n * 35; ao = seam ? 110 : 245;

        // Crisp high-contrast racing stripe & chevron decal (OOD sharp chroma!)
        if (v > 0.42 && v < 0.54) {
          const stripe = ((x + y) >> 4) & 1;
          if (v > 0.44 && v < 0.52) {
            r = stripe ? 235 : 36; g = stripe ? 142 : 98; b = stripe ? 28 : 225;
            metal = 40; rough = 95;
          } else {
            r = 242; g = 245; b = 250; metal = 30; rough = 80;
          }
        }
        // Independent physical heightfield: deep panel bevels + domed rivets + diagonal scratches
        h = 0.55 - (seam ? 0.35 : 0) + (rivetD < 5.5 ? Math.sqrt(Math.max(0, 1 - (rivetD / 5.5) ** 2)) * 0.25 : 0);
        h += (smoothNoise(u * 2, v * 0.5, 48, 99) - 0.5) * 0.05;
        if (nearEdge) ao = 180;
      } else if (style === 'citadel_stone') {
        // Architectural basalt & brushed brass trim
        const n = fbm(u, v, 37);
        const row = Math.floor(v * 8);
        const brickU = (u * 4 + (row & 1) * 0.5) % 1;
        const brickV = (v * 8) % 1;
        const mortar = brickU < 0.04 || brickV < 0.06;
        const brassTrim = v > 0.84 && v < 0.94;
        if (brassTrim) {
          r = 198 + n * 24; g = 158 + n * 20; b = 94 + n * 16;
          metal = 225; rough = 68 + n * 30; ao = 235;
          h = 0.72 + Math.sin(u * Math.PI * 32) * 0.08;
        } else if (mortar) {
          r = 58 + n * 18; g = 62 + n * 18; b = 70 + n * 20;
          metal = 0; rough = 235; ao = 120;
          h = 0.18;
        } else {
          const tint = hash2(Math.floor(u * 4 + (row & 1) * 0.5), row, 71) * 24 - 12;
          r = 122 + tint + n * 34; g = 128 + tint + n * 34; b = 138 + tint + n * 36;
          metal = 15; rough = 175 + n * 45; ao = 235;
          h = 0.58 + (smoothNoise(u, v, 24, 141) - 0.5) * 0.14;
        }
      } else if (style === 'crystal_beacon') {
        // Teal anodized casing + vibrant copper bands + faceted crystal sheen
        const n = fbm(u, v, 83);
        const band = Math.abs((v * 4) % 1 - 0.5) < 0.09;
        if (band) {
          r = 222 + n * 20; g = 128 + n * 18; b = 68 + n * 14;
          metal = 230; rough = 60 + n * 25; ao = 240; h = 0.75;
        } else {
          r = 46 + n * 32; g = 166 + n * 42; b = 188 + n * 42;
          metal = 110; rough = 42 + n * 35; ao = 245;
          const cell = Math.abs(Math.sin(u * Math.PI * 10 + v * Math.PI * 6));
          h = 0.4 + cell * 0.25;
        }
      } else {
        // Arena floor: dark slate hexagonal/grid tactical courtyard tiles
        const n = fbm(u, v, 127);
        const gx = (u * 8) % 1, gy = (v * 8) % 1;
        const grout = gx < 0.035 || gy < 0.035;
        const accent = (Math.floor(u * 8) + Math.floor(v * 8)) % 4 === 0 && gx > 0.12 && gx < 0.88 && gy > 0.12 && gy < 0.88;
        r = grout ? 44 : (accent ? 86 : 74) + n * 22;
        g = grout ? 48 : (accent ? 96 : 80) + n * 22;
        b = grout ? 56 : (accent ? 112 : 90) + n * 24;
        metal = accent ? 65 : 20;
        rough = grout ? 240 : (accent ? 115 : 155) + n * 30;
        ao = grout ? 125 : 240;
        h = grout ? 0.2 : 0.6 + (smoothNoise(u, v, 32, 211) - 0.5) * 0.1;
      }

      alb[o] = clamp255(r); alb[o + 1] = clamp255(g); alb[o + 2] = clamp255(b); alb[o + 3] = 255;
      orm[o] = clamp255(ao); orm[o + 1] = clamp255(rough); orm[o + 2] = clamp255(metal); orm[o + 3] = 255;
      hField[idx] = h;
    }
  }

  // Derive crisp tangent-space Normal Map from the independent heightfield
  const strength = 3.2;
  for (let y = 0; y < size; y++) {
    const ym = (y + size - 1) % size, yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x + size - 1) % size, xp = (x + 1) % size;
      const dx = (hField[y * size + xp] - hField[y * size + xm]) * strength;
      const dy = (hField[yp * size + x] - hField[ym * size + x]) * strength;
      const len = Math.hypot(-dx, -dy, 1) || 1;
      const o = (y * size + x) * 4;
      nrm[o] = clamp255(((-dx / len) * 0.5 + 0.5) * 255);
      nrm[o + 1] = clamp255(((-dy / len) * 0.5 + 0.5) * 255);
      nrm[o + 2] = clamp255(((1 / len) * 0.5 + 0.5) * 255);
      nrm[o + 3] = 255;
    }
  }

  return {
    albedoPng: encodeRGBAToPNG(alb, size, size),
    normalPng: encodeRGBAToPNG(nrm, size, size),
    ormPng: encodeRGBAToPNG(orm, size, size),
  };
}

// Geometry builders returning { positions, normals, uvs, indices, joints?, weights? }
class MeshBuilder {
  constructor(skinned = false) {
    this.pos = []; this.nrm = []; this.uv = []; this.idx = [];
    this.skinned = skinned;
    this.jnt = skinned ? [] : null;
    this.wgt = skinned ? [] : null;
  }

  addBox(cx, cy, cz, sx, sy, sz, boneA = 0, boneB = 0, blendY = false) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const faces = [
      { n: [0, 0, 1], v: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]] },
      { n: [0, 0, -1], v: [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]] },
      { n: [1, 0, 0], v: [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]] },
      { n: [-1, 0, 0], v: [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]] },
      { n: [0, 1, 0], v: [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]] },
      { n: [0, -1, 0], v: [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]] },
    ];
    const uvs = [[0, 1], [1, 1], [1, 0], [0, 0]];
    for (const f of faces) {
      const base = this.pos.length / 3;
      for (let i = 0; i < 4; i++) {
        const vx = cx + f.v[i][0], vy = cy + f.v[i][1], vz = cz + f.v[i][2];
        this.pos.push(vx, vy, vz);
        this.nrm.push(...f.n);
        this.uv.push(uvs[i][0], uvs[i][1]);
        if (this.skinned) {
          const t = blendY ? Math.max(0, Math.min(1, (f.v[i][1] + hy) / sy)) : 0;
          this.jnt.push(boneA, boneB, 0, 0);
          this.wgt.push(1 - t, t, 0, 0);
        }
      }
      this.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
  }

  addCylinder(cx, cy, cz, rBot, rTop, height, segs, rings, boneA = 0, boneB = 0, uvScale = 1) {
    const base = this.pos.length / 3;
    for (let r = 0; r <= rings; r++) {
      const t = r / rings;
      const y = cy + (t - 0.5) * height;
      const rad = rBot + (rTop - rBot) * t;
      for (let s = 0; s <= segs; s++) {
        const a = (s / segs) * Math.PI * 2;
        const ca = Math.cos(a), sa = Math.sin(a);
        this.pos.push(cx + ca * rad, y, cz + sa * rad);
        const slope = (rBot - rTop) / Math.max(1e-4, height);
        const nl = Math.hypot(ca, slope, sa) || 1;
        this.nrm.push(ca / nl, slope / nl, sa / nl);
        this.uv.push((s / segs) * uvScale, t * uvScale);
        if (this.skinned) {
          this.jnt.push(boneA, boneB, 0, 0);
          this.wgt.push(1 - t, t, 0, 0);
        }
      }
    }
    const stride = segs + 1;
    for (let r = 0; r < rings; r++) {
      for (let s = 0; s < segs; s++) {
        const i0 = base + r * stride + s;
        const i1 = i0 + 1, i2 = i0 + stride, i3 = i2 + 1;
        this.idx.push(i0, i2, i1, i1, i2, i3);
      }
    }
    // Top & bottom caps
    for (const isTop of [true, false]) {
      const y = cy + (isTop ? 0.5 : -0.5) * height;
      const rad = isTop ? rTop : rBot;
      if (rad < 1e-4) continue;
      const ny = isTop ? 1 : -1;
      const cIdx = this.pos.length / 3;
      this.pos.push(cx, y, cz); this.nrm.push(0, ny, 0); this.uv.push(0.5, 0.5);
      if (this.skinned) { this.jnt.push(isTop ? boneB : boneA, 0, 0, 0); this.wgt.push(1, 0, 0, 0); }
      for (let s = 0; s <= segs; s++) {
        const a = (s / segs) * Math.PI * 2;
        this.pos.push(cx + Math.cos(a) * rad, y, cz + Math.sin(a) * rad);
        this.nrm.push(0, ny, 0);
        this.uv.push(0.5 + Math.cos(a) * 0.5, 0.5 + Math.sin(a) * 0.5);
        if (this.skinned) { this.jnt.push(isTop ? boneB : boneA, 0, 0, 0); this.wgt.push(1, 0, 0, 0); }
      }
      for (let s = 0; s < segs; s++) {
        if (isTop) this.idx.push(cIdx, cIdx + 1 + s + 1, cIdx + 1 + s);
        else this.idx.push(cIdx, cIdx + 1 + s, cIdx + 1 + s + 1);
      }
    }
  }

  addSphere(cx, cy, cz, rx, ry, rz, uSegs, vSegs, boneIdx = 0) {
    const base = this.pos.length / 3;
    for (let iv = 0; iv <= vSegs; iv++) {
      const v = iv / vSegs;
      const phi = v * Math.PI;
      const sp = Math.sin(phi), cp = Math.cos(phi);
      for (let iu = 0; iu <= uSegs; iu++) {
        const u = iu / uSegs;
        const th = u * Math.PI * 2;
        const nx = sp * Math.cos(th), ny = cp, nz = sp * Math.sin(th);
        this.pos.push(cx + nx * rx, cy + ny * ry, cz + nz * rz);
        const nl = Math.hypot(nx / rx, ny / ry, nz / rz) || 1;
        this.nrm.push((nx / rx) / nl, (ny / ry) / nl, (nz / rz) / nl);
        this.uv.push(u, v);
        if (this.skinned) { this.jnt.push(boneIdx, 0, 0, 0); this.wgt.push(1, 0, 0, 0); }
      }
    }
    const stride = uSegs + 1;
    for (let iv = 0; iv < vSegs; iv++) {
      for (let iu = 0; iu < uSegs; iu++) {
        const a = base + iv * stride + iu;
        const b = a + 1, c = a + stride, d = c + 1;
        if (iv > 0) this.idx.push(a, c, b);
        if (iv < vSegs - 1) this.idx.push(b, c, d);
      }
    }
  }

  build() {
    return {
      positions: new Float32Array(this.pos),
      normals: new Float32Array(this.nrm),
      uvs: new Float32Array(this.uv),
      indices: new Uint32Array(this.idx),
      joints: this.skinned ? new Uint8Array(this.jnt) : null,
      weights: this.skinned ? new Float32Array(this.wgt) : null,
    };
  }
}

function buildHeroMechAndRig() {
  // 12-bone hierarchical rig:
  // 0:pelvis, 1:spine, 2:chest, 3:head, 4:L_upperArm, 5:L_forearm, 6:R_upperArm, 7:R_forearm, 8:L_thigh, 9:L_shin, 10:R_thigh, 11:R_shin
  const joints = [
    { name: 'pelvis',    parent: -1, pos: [0, 1.0, 0] },
    { name: 'spine',     parent: 0,  pos: [0, 0.25, 0] },
    { name: 'chest',     parent: 1,  pos: [0, 0.30, 0] },
    { name: 'head',      parent: 2,  pos: [0, 0.36, 0] },
    { name: 'l_arm_u',   parent: 2,  pos: [-0.42, 0.18, 0] },
    { name: 'l_arm_l',   parent: 4,  pos: [0, -0.36, 0] },
    { name: 'r_arm_u',   parent: 2,  pos: [0.42, 0.18, 0] },
    { name: 'r_arm_l',   parent: 6,  pos: [0, -0.36, 0] },
    { name: 'l_leg_u',   parent: 0,  pos: [-0.20, -0.08, 0] },
    { name: 'l_leg_l',   parent: 8,  pos: [0, -0.46, 0] },
    { name: 'r_leg_u',   parent: 0,  pos: [0.20, -0.08, 0] },
    { name: 'r_leg_l',   parent: 10, pos: [0, -0.46, 0] },
  ];

  // World rest positions for inverseBindMatrices
  const worldPos = joints.map(() => [0, 0, 0]);
  for (let i = 0; i < joints.length; i++) {
    const p = joints[i].parent;
    const base = p >= 0 ? worldPos[p] : [0, 0, 0];
    worldPos[i] = [base[0] + joints[i].pos[0], base[1] + joints[i].pos[1], base[2] + joints[i].pos[2]];
  }
  const invBind = new Float32Array(joints.length * 16);
  for (let i = 0; i < joints.length; i++) {
    const o = i * 16;
    invBind[o] = 1; invBind[o + 5] = 1; invBind[o + 10] = 1; invBind[o + 15] = 1;
    invBind[o + 12] = -worldPos[i][0];
    invBind[o + 13] = -worldPos[i][1];
    invBind[o + 14] = -worldPos[i][2];
  }

  const mb = new MeshBuilder(true);
  // Pelvis + Waist + Armored Torso + Backpack
  mb.addCylinder(0, 1.00, 0, 0.24, 0.26, 0.26, 16, 4, 0, 1);
  mb.addCylinder(0, 1.32, 0, 0.23, 0.34, 0.42, 18, 6, 1, 2);
  mb.addBox(0, 1.54, 0.04, 0.64, 0.38, 0.36, 2, 2);
  mb.addBox(0, 1.54, -0.24, 0.40, 0.36, 0.18, 2, 2); // thruster pack
  // Helmeted Head + Visor
  mb.addSphere(0, 1.98, 0.02, 0.20, 0.22, 0.22, 18, 12, 3);
  mb.addBox(0, 1.98, 0.17, 0.28, 0.10, 0.12, 3, 3);
  // Pauldrons + Arms + Forearms + Hands
  for (const [side, uB, lB] of [[-1, 4, 5], [1, 6, 7]]) {
    mb.addSphere(side * 0.46, 1.68, 0, 0.16, 0.15, 0.16, 14, 10, uB);
    mb.addCylinder(side * 0.46, 1.48, 0, 0.095, 0.11, 0.36, 12, 4, lB, uB);
    mb.addCylinder(side * 0.46, 1.12, 0.03, 0.085, 0.105, 0.36, 12, 4, lB, lB);
    mb.addSphere(side * 0.46, 0.90, 0.05, 0.08, 0.08, 0.09, 10, 8, lB);
  }
  // Thighs + Knees + Shins + Armored Boots
  for (const [side, uB, lB] of [[-1, 8, 9], [1, 10, 11]]) {
    mb.addCylinder(side * 0.20, 0.72, 0, 0.115, 0.145, 0.46, 14, 5, lB, uB);
    mb.addSphere(side * 0.20, 0.48, 0.03, 0.11, 0.11, 0.12, 12, 8, lB);
    mb.addCylinder(side * 0.20, 0.26, 0, 0.105, 0.125, 0.44, 14, 5, lB, lB);
    mb.addBox(side * 0.20, 0.07, 0.07, 0.19, 0.14, 0.34, lB, lB);
  }

  // Build smooth 1.2s tactical march/run animation (16 keyframes)
  const keys = 16;
  const dur = 1.2;
  const times = new Float32Array(keys);
  for (let k = 0; k < keys; k++) times[k] = (k / (keys - 1)) * dur;

  const quatX = (a) => [Math.sin(a * 0.5), 0, 0, Math.cos(a * 0.5)];
  const quatY = (a) => [0, Math.sin(a * 0.5), 0, Math.cos(a * 0.5)];
  const makeRotTrack = (jointIdx, fn) => {
    const vals = new Float32Array(keys * 4);
    for (let k = 0; k < keys; k++) vals.set(fn((k / (keys - 1)) * Math.PI * 2), k * 4);
    return { jointIdx, path: 'rotation', times, values: vals };
  };
  const pelvisPos = new Float32Array(keys * 3);
  for (let k = 0; k < keys; k++) {
    const ph = (k / (keys - 1)) * Math.PI * 2;
    pelvisPos.set([0, 1.0 + Math.abs(Math.sin(ph)) * 0.09, 0], k * 3);
  }

  const animChannels = [
    { jointIdx: 0, path: 'translation', times, values: pelvisPos },
    makeRotTrack(1, (ph) => quatY(Math.sin(ph) * 0.16)),
    makeRotTrack(3, (ph) => quatY(-Math.sin(ph) * 0.12)),
    makeRotTrack(4, (ph) => quatX(Math.sin(ph) * 0.65)),
    makeRotTrack(5, (ph) => quatX(-0.45 - Math.max(0, Math.sin(ph)) * 0.45)),
    makeRotTrack(6, (ph) => quatX(-Math.sin(ph) * 0.65)),
    makeRotTrack(7, (ph) => quatX(-0.45 - Math.max(0, -Math.sin(ph)) * 0.45)),
    makeRotTrack(8, (ph) => quatX(-Math.sin(ph) * 0.62)),
    makeRotTrack(9, (ph) => quatX(Math.max(0, Math.sin(ph)) * 0.85)),
    makeRotTrack(10, (ph) => quatX(Math.sin(ph) * 0.62)),
    makeRotTrack(11, (ph) => quatX(Math.max(0, -Math.sin(ph)) * 0.85)),
  ];

  // Second animation clip: upper-body tactical aim/wave overlay for blending & bone-mask tests!
  const aimChannels = [
    makeRotTrack(4, (ph) => quatX(-1.15 + Math.sin(ph) * 0.18)),
    makeRotTrack(5, (ph) => quatX(-0.35 + Math.cos(ph) * 0.12)),
    makeRotTrack(6, (ph) => quatX(-1.35 + Math.cos(ph) * 0.22)),
    makeRotTrack(7, (ph) => quatX(-0.25 + Math.sin(ph) * 0.1)),
  ];

  return { mesh: mb.build(), joints, invBind, animations: [{ name: 'march', channels: animChannels }, { name: 'aim', channels: aimChannels }], duration: dur };
}

function buildCitadelTower() {
  const mb = new MeshBuilder(false);
  // Stepped pedestal + fluted main obelisk + floating ring + beacon crown
  mb.addBox(0, 0.35, 0, 2.6, 0.7, 2.6);
  mb.addBox(0, 0.90, 0, 2.1, 0.4, 2.1);
  mb.addCylinder(0, 3.2, 0, 0.95, 0.68, 4.2, 24, 10, 0, 0, 2.0);
  mb.addBox(0, 5.55, 0, 1.7, 0.5, 1.7);
  mb.addCylinder(0, 6.2, 0, 0.55, 0.08, 0.9, 16, 4);
  // 4 corner buttresses
  for (const [sx, sz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    mb.addBox(sx * 0.95, 1.8, sz * 0.95, 0.38, 2.2, 0.38);
  }
  return mb.build();
}

function buildCrystalBeacon() {
  const mb = new MeshBuilder(false);
  mb.addCylinder(0, 0.25, 0, 0.75, 0.6, 0.5, 16, 2);
  mb.addCylinder(0, 1.05, 0, 0.48, 0.02, 1.15, 8, 3);
  mb.addCylinder(0, 0.95, 0, 0.02, 0.48, 0.9, 8, 2);
  mb.addSphere(0, 1.95, 0, 0.24, 0.24, 0.24, 16, 10);
  return mb.build();
}

function makeAlphaMap(style, size = 512) {
  const rgba = new Uint8Array(size * size * 4);
  const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const o = (y * size + x) * 4;
      if (style === 'foliage_mask') {
        // Stylized desert-cypress / sci-fi frond silhouette with crisp alpha cutout
        const cx = (u - 0.5) * 2.0;
        const stem = Math.abs(cx) < 0.06 && v > 0.08;
        const leafWave = Math.sin(v * Math.PI * 10.0) * 0.14;
        const env = Math.sin(Math.max(0, Math.min(1, v)) * Math.PI) * 0.82;
        const inFrond = Math.abs(cx) < (env + leafWave * Math.sin(v * Math.PI)) && v > 0.06 && v < 0.96;
        const notch = Math.abs(((v * 10) % 1) - 0.5) > 0.34 && Math.abs(cx) > env * 0.45;
        const opaque = stem || (inFrond && !notch);
        const n = fbm(u, v, 303);
        rgba[o] = clamp255(stem ? 72 : 44 + n * 48 + v * 28);
        rgba[o + 1] = clamp255(stem ? 92 : 124 + n * 65 + (1 - v) * 35);
        rgba[o + 2] = clamp255(stem ? 54 : 68 + n * 35);
        rgba[o + 3] = opaque ? 255 : 0;
      } else {
        // Translucent hexagonal energy shield dome pattern (RGBA alpha blend!)
        const hx = (u * 12) % 1 - 0.5;
        const hy = (v * 12) % 1 - 0.5;
        const d = Math.max(Math.abs(hx), Math.abs(hx) * 0.5 + Math.abs(hy) * 0.866);
        const edge = d > 0.39 && d < 0.48;
        const scan = 0.5 + 0.5 * Math.sin(v * Math.PI * 24);
        rgba[o] = clamp255(edge ? 160 : 40);
        rgba[o + 1] = clamp255(edge ? 245 : 185);
        rgba[o + 2] = 255;
        rgba[o + 3] = clamp255(edge ? 195 : 52 + scan * 28);
      }
    }
  }
  return encodeRGBAToPNG(rgba, size, size, true);
}

function buildFoliageCluster() {
  // Crossed double-sided alpha-cutout fronds (3 intersecting quads at 60 deg)
  const mb = new MeshBuilder(false);
  for (let k = 0; k < 3; k++) {
    const a = (k / 3) * Math.PI;
    const ca = Math.cos(a) * 1.15, sa = Math.sin(a) * 1.15;
    const nx = -Math.sin(a), nz = Math.cos(a);
    const base = mb.pos.length / 3;
    mb.pos.push(-ca, 0, -sa, ca, 0, sa, ca, 2.4, sa, -ca, 2.4, -sa);
    mb.nrm.push(nx, 0.25, nz, nx, 0.25, nz, nx, 0.25, nz, nx, 0.25, nz);
    mb.uv.push(0, 1, 1, 1, 1, 0, 0, 0);
    mb.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return mb.build();
}

function buildEnergyShield() {
  // Translucent geodesic energy dome (upper hemisphere + waist ring)
  const mb = new MeshBuilder(false);
  const uSegs = 24, vSegs = 12, rad = 3.2;
  const base = 0;
  for (let iv = 0; iv <= vSegs; iv++) {
    const v = iv / vSegs;
    const phi = v * (Math.PI * 0.52);
    const sp = Math.sin(phi), cp = Math.cos(phi);
    for (let iu = 0; iu <= uSegs; iu++) {
      const u = iu / uSegs;
      const th = u * Math.PI * 2;
      const nx = sp * Math.cos(th), ny = cp, nz = sp * Math.sin(th);
      mb.pos.push(nx * rad, ny * rad + 0.1, nz * rad);
      mb.nrm.push(nx, ny, nz);
      mb.uv.push(u * 2.0, v * 1.5);
    }
  }
  const st = uSegs + 1;
  for (let iv = 0; iv < vSegs; iv++) {
    for (let iu = 0; iu < uSegs; iu++) {
      const a = base + iv * st + iu, b = a + 1, c = a + st, d = c + 1;
      if (iv > 0) mb.idx.push(a, c, b);
      mb.idx.push(b, c, d);
    }
  }
  return mb.build();
}

function buildArenaFloor() {
  const mb = new MeshBuilder(false);
  const seg = 16, half = 120;
  for (let iz = 0; iz <= seg; iz++) {
    for (let ix = 0; ix <= seg; ix++) {
      const u = ix / seg, v = iz / seg;
      mb.pos.push((u - 0.5) * half * 2, 0, (v - 0.5) * half * 2);
      mb.nrm.push(0, 1, 0);
      mb.uv.push(u * 24, v * 24);
    }
  }
  const st = seg + 1;
  for (let iz = 0; iz < seg; iz++) {
    for (let ix = 0; ix < seg; ix++) {
      const a = iz * st + ix, b = a + 1, c = a + st, d = c + 1;
      mb.idx.push(a, c, b, b, c, d);
    }
  }
  return mb.build();
}

/**
 * Writes a 100% spec-compliant glTF 2.0 binary (.glb) file loadable by Three.js GLTFLoader & Blender.
 */
function writeGLB(outPath, { meshes, materials, images, skin, animation, nodes }) {
  const binChunks = [];
  let binOffset = 0;
  const bufferViews = [];
  const accessors = [];

  const pushBytes = (buf, target) => {
    const pad = (4 - (binOffset & 3)) & 3;
    if (pad) { binChunks.push(Buffer.alloc(pad)); binOffset += pad; }
    const viewIdx = bufferViews.length;
    const b = Buffer.isBuffer(buf) ? buf : Buffer.from(buf.buffer, buf.byteOffset, buf.byteLength);
    bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: b.length, ...(target ? { target } : {}) });
    binChunks.push(b);
    binOffset += b.length;
    return viewIdx;
  };

  const addAccessor = (typedArr, type, compType, target, withMinMax = false) => {
    const bv = pushBytes(typedArr, target);
    const numComp = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : type === 'VEC3' ? 3 : type === 'VEC4' ? 4 : 16;
    const count = typedArr.length / numComp;
    const acc = { bufferView: bv, componentType: compType, count, type };
    if (withMinMax) {
      const mn = Array(numComp).fill(Infinity), mx = Array(numComp).fill(-Infinity);
      for (let i = 0; i < count; i++) {
        for (let c = 0; c < numComp; c++) {
          const val = typedArr[i * numComp + c];
          if (val < mn[c]) mn[c] = val;
          if (val > mx[c]) mx[c] = val;
        }
      }
      acc.min = mn; acc.max = mx;
    }
    const idx = accessors.length;
    accessors.push(acc);
    return idx;
  };

  const gltfImages = images.map((png, i) => ({
    name: `tex_${i}`,
    mimeType: 'image/png',
    bufferView: pushBytes(png, undefined),
  }));
  const gltfTextures = gltfImages.map((_, i) => ({ source: i }));

  const gltfMeshes = meshes.map((m) => {
    const attrs = {
      POSITION: addAccessor(m.data.positions, 'VEC3', 5126, 34962, true),
      NORMAL: addAccessor(m.data.normals, 'VEC3', 5126, 34962),
      TEXCOORD_0: addAccessor(m.data.uvs, 'VEC2', 5126, 34962),
    };
    if (m.data.joints && m.data.weights) {
      attrs.JOINTS_0 = addAccessor(m.data.joints, 'VEC4', 5121, 34962);
      attrs.WEIGHTS_0 = addAccessor(m.data.weights, 'VEC4', 5126, 34962);
    }
    const idxAcc = addAccessor(m.data.indices, 'SCALAR', 5125, 34963);
    return { name: m.name, primitives: [{ attributes: attrs, indices: idxAcc, material: m.materialIdx }] };
  });

  const gltfNodes = [...nodes];
  const gltfSkins = [];
  const gltfAnims = [];

  if (skin) {
    const jointStart = gltfNodes.length;
    const jointIndices = [];
    for (let j = 0; j < skin.joints.length; j++) {
      jointIndices.push(jointStart + j);
      gltfNodes.push({ name: skin.joints[j].name, translation: skin.joints[j].pos, children: [] });
    }
    for (let j = 0; j < skin.joints.length; j++) {
      const p = skin.joints[j].parent;
      if (p >= 0) gltfNodes[jointStart + p].children.push(jointStart + j);
    }
    for (const nd of gltfNodes) if (nd.children && nd.children.length === 0) delete nd.children;

    const ibmAcc = addAccessor(skin.invBind, 'MAT4', 5126, undefined);
    gltfSkins.push({ name: 'mech_rig', inverseBindMatrices: ibmAcc, joints: jointIndices });

    if (animation) {
      const animList = Array.isArray(animation) && animation[0]?.channels ? animation : [{ name: 'march', channels: animation }];
      for (const an of animList) {
        const samplers = [], channels = [];
        for (const ch of an.channels) {
          const inAcc = addAccessor(ch.times, 'SCALAR', 5126, undefined, true);
          const outAcc = addAccessor(ch.values, ch.path === 'rotation' ? 'VEC4' : 'VEC3', 5126, undefined);
          const sIdx = samplers.length;
          samplers.push({ input: inAcc, output: outAcc, interpolation: 'LINEAR' });
          channels.push({ sampler: sIdx, target: { node: jointStart + ch.jointIdx, path: ch.path } });
        }
        gltfAnims.push({ name: an.name, samplers, channels });
      }
    }
  }

  const rootNodes = nodes.map((_, i) => i);
  if (skin) rootNodes.push(nodes.length);
  const gltf = {
    asset: { version: '2.0', generator: 'Nano3D Asset Generator' },
    scene: 0,
    scenes: [{ nodes: rootNodes }],
    nodes: gltfNodes,
    meshes: gltfMeshes,
    materials,
    textures: gltfTextures,
    images: gltfImages,
    skins: gltfSkins.length ? gltfSkins : undefined,
    animations: gltfAnims.length ? gltfAnims : undefined,
    accessors,
    bufferViews,
    buffers: [{ byteLength: binOffset }],
  };

  const jsonBytes = Buffer.from(JSON.stringify(gltf), 'utf8');
  const jsonPad = (4 - (jsonBytes.length & 3)) & 3;
  const jsonChunk = Buffer.concat([jsonBytes, Buffer.alloc(jsonPad, 0x20)]);
  const binPad = (4 - (binOffset & 3)) & 3;
  const binBody = Buffer.concat([...binChunks, Buffer.alloc(binPad)]);
  const totalLen = 12 + 8 + jsonChunk.length + 8 + binBody.length;

  const out = Buffer.allocUnsafe(totalLen);
  out.writeUInt32LE(0x46546c67, 0); // glTF
  out.writeUInt32LE(2, 4);          // version 2
  out.writeUInt32LE(totalLen, 8);
  out.writeUInt32LE(jsonChunk.length, 12);
  out.writeUInt32LE(0x4e4f534a, 16); // JSON
  jsonChunk.copy(out, 20);
  const binHdrOff = 20 + jsonChunk.length;
  out.writeUInt32LE(binBody.length, binHdrOff);
  out.writeUInt32LE(0x004e4942, binHdrOff + 4); // BIN\0
  binBody.copy(out, binHdrOff + 8);

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, out);
  return out.length;
}

function writeSampleOBJ(objPath, mtlPath, texPath, mesh, pngBuf) {
  fs.mkdirSync(path.dirname(objPath), { recursive: true });
  fs.writeFileSync(texPath, pngBuf);
  fs.writeFileSync(mtlPath, `newmtl beacon_mat\nKd 1.0 1.0 1.0\nPr 0.35\nPm 0.65\nmap_Kd ${path.basename(texPath)}\n`);
  const lines = [`mtllib ${path.basename(mtlPath)}`, 'o crystal_beacon_obj', 'usemtl beacon_mat'];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    lines.push(`v ${mesh.positions[i].toFixed(5)} ${mesh.positions[i + 1].toFixed(5)} ${mesh.positions[i + 2].toFixed(5)}`);
  }
  for (let i = 0; i < mesh.uvs.length; i += 2) {
    lines.push(`vt ${mesh.uvs[i].toFixed(5)} ${(1 - mesh.uvs[i + 1]).toFixed(5)}`);
  }
  for (let i = 0; i < mesh.normals.length; i += 3) {
    lines.push(`vn ${mesh.normals[i].toFixed(5)} ${mesh.normals[i + 1].toFixed(5)} ${mesh.normals[i + 2].toFixed(5)}`);
  }
  for (let i = 0; i < mesh.indices.length; i += 3) {
    const a = mesh.indices[i] + 1, b = mesh.indices[i + 1] + 1, c = mesh.indices[i + 2] + 1;
    lines.push(`f ${a}/${a}/${a} ${b}/${b}/${b} ${c}/${c}/${c}`);
  }
  fs.writeFileSync(objPath, lines.join('\n') + '\n');
}

export async function generateAllAssets() {
  fs.mkdirSync(ASSET_DIR, { recursive: true });
  fs.mkdirSync(FIXTURE_DIR, { recursive: true });

  console.log('Generating 6 PBR materials (14x 512^2 maps incl. RGBA alpha cutout & OIT shield) + 6 3D meshes...');
  const pbrMech = makePBRMaps('mech_armor', 512);
  const pbrTower = makePBRMaps('citadel_stone', 512);
  const pbrCrystal = makePBRMaps('crystal_beacon', 512);
  const pbrFloor = makePBRMaps('arena_floor', 512);
  const foliagePng = makeAlphaMap('foliage_mask', 512);
  const shieldPng = makeAlphaMap('energy_shield', 512);

  const hero = buildHeroMechAndRig();
  const tower = buildCitadelTower();
  const crystal = buildCrystalBeacon();
  const floor = buildArenaFloor();
  const foliage = buildFoliageCluster();
  const shield = buildEnergyShield();

  const images = [
    pbrMech.albedoPng, pbrMech.normalPng, pbrMech.ormPng,
    pbrTower.albedoPng, pbrTower.normalPng, pbrTower.ormPng,
    pbrCrystal.albedoPng, pbrCrystal.normalPng, pbrCrystal.ormPng,
    pbrFloor.albedoPng, pbrFloor.normalPng, pbrFloor.ormPng,
    foliagePng,
    shieldPng,
  ];

  const makeMat = (name, baseIdx, emissive = [0, 0, 0], emStrength = 1.0) => ({
    name,
    pbrMetallicRoughness: {
      baseColorFactor: [1, 1, 1, 1],
      metallicFactor: 1.0,
      roughnessFactor: 1.0,
      baseColorTexture: { index: baseIdx },
      metallicRoughnessTexture: { index: baseIdx + 2 },
    },
    normalTexture: { index: baseIdx + 1, scale: 1.0 },
    occlusionTexture: { index: baseIdx + 2 },
    emissiveFactor: emissive,
    ...(emStrength > 1 ? { extensions: { KHR_materials_emissive_strength: { emissiveStrength: emStrength } } } : {}),
  });

  const materials = [
    makeMat('mech_armor', 0),
    makeMat('citadel_stone', 3),
    makeMat('crystal_beacon', 6, [0.12, 0.78, 0.92], 2.4), // HDR emissive blooms naturally!
    makeMat('arena_floor', 9),
    {
      name: 'foliage_cutout',
      pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0.0, roughnessFactor: 0.78, baseColorTexture: { index: 12 } },
      alphaMode: 'MASK', alphaCutoff: 0.5, doubleSided: true,
    },
    {
      name: 'energy_shield',
      pbrMetallicRoughness: { baseColorFactor: [0.25, 0.85, 1.0, 0.55], metallicFactor: 0.1, roughnessFactor: 0.15, baseColorTexture: { index: 13 } },
      emissiveFactor: [0.15, 0.75, 1.0],
      extensions: { KHR_materials_emissive_strength: { emissiveStrength: 2.0 } },
      alphaMode: 'BLEND', doubleSided: true,
    },
  ];

  const glbPath = path.join(ASSET_DIR, 'scene_pack.glb');
  const glbBytes = writeGLB(glbPath, {
    meshes: [
      { name: 'hero_mech', data: hero.mesh, materialIdx: 0 },
      { name: 'citadel_tower', data: tower, materialIdx: 1 },
      { name: 'crystal_beacon', data: crystal, materialIdx: 2 },
      { name: 'arena_floor', data: floor, materialIdx: 3 },
      { name: 'foliage_bush', data: foliage, materialIdx: 4 },
      { name: 'energy_shield', data: shield, materialIdx: 5 },
    ],
    materials,
    images,
    skin: { joints: hero.joints, invBind: hero.invBind },
    animation: hero.animations,
    nodes: [
      { name: 'hero_mech_node', mesh: 0, skin: 0, translation: [0, 0, 0] },
      { name: 'citadel_tower_node', mesh: 1, translation: [6, 0, 0] },
      { name: 'crystal_beacon_node', mesh: 2, translation: [-6, 0, 0] },
      { name: 'arena_floor_node', mesh: 3, translation: [0, 0, 0] },
      { name: 'foliage_bush_node', mesh: 4, translation: [0, 0, 6] },
      { name: 'energy_shield_node', mesh: 5, translation: [0, 0, 0] },
    ],
  });

  // Also create Wavefront OBJ+MTL fixture for OBJ converter tests
  const objPath = path.join(FIXTURE_DIR, 'crystal_beacon.obj');
  writeSampleOBJ(
    objPath,
    path.join(FIXTURE_DIR, 'crystal_beacon.mtl'),
    path.join(FIXTURE_DIR, 'crystal_albedo.png'),
    crystal,
    pbrCrystal.albedoPng,
  );

  // Convert GLB -> .n3d using our real production CLI converter with PSNR audit!
  const n3dPath = path.join(ASSET_DIR, 'scene_pack.n3d');
  const n3dReport = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 12, auditPsnr: true });
  const glbGzBytes = zlib.gzipSync(fs.readFileSync(glbPath), { level: 9 }).length;

  const summary = {
    glb_bytes: glbBytes,
    glb_kb: +(glbBytes / 1024).toFixed(2),
    glb_gzip_kb: +(glbGzBytes / 1024).toFixed(2),
    n3d_bytes: n3dReport.total_bytes,
    n3d_kb: n3dReport.total_kb,
    ratio_vs_glb_raw: +(glbBytes / n3dReport.total_bytes).toFixed(2),
    ratio_vs_glb_gzip: +(glbGzBytes / n3dReport.total_bytes).toFixed(2),
    report: n3dReport,
  };
  fs.writeFileSync(path.join(ASSET_DIR, 'asset-stats.json'), JSON.stringify(summary, null, 2));

  console.log(`Generated scene_pack.glb (${summary.glb_kb} KB raw / ${summary.glb_gzip_kb} KB gz) -> scene_pack.n3d (${summary.n3d_kb} KB)!`);
  console.log(`  Compression: ${summary.ratio_vs_glb_raw}x smaller than raw GLB | ${summary.ratio_vs_glb_gzip}x smaller than gzipped GLB`);
  console.log(`  Geometry: ${n3dReport.geom_bytes_per_tri} B/tri | Textures (${n3dReport.textures.length}x 512^2 AVIF): ${n3dReport.textures_kb} KB`);
  for (const t of n3dReport.textures) {
    console.log(`    tex[${t.id}] ${t.usage.padEnd(8)} ${t.codec} yuv${t.yuv}: ${String(t.kb).padStart(6)} KB | PSNR=${t.psnr_db} dB`);
  }
  return summary;
}

if (isMain(import.meta.url)) {
  await generateAllAssets();
}
