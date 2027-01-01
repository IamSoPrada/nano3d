#!/usr/bin/env node
/**
 * NANO HORIZON — Roadside furniture (`roadside.n3d`). Every mesh and texture is generated here, no downloads needed.
 *
 * - `rail_beam`      : 1 m of W-beam guardrail (312 x 83 mm profile). The only part that may be stretched along Z
 * - `rail_splice`    : lapped joint with 8 bolts between two beams
 * - `rail_post`      : I-beam post, spacer block and bolt, deep enough to reach the ground on slopes
 * - `rail_end`, `rail_start` : rounded terminals at the two ends of a rail run
 * - `rail_reflector` : amber prismatic strip on a steel backing plate
 * - `chevron_sign`   : two-sided curve warning sign on a square steel tube, the arrows point to -X
 * - `scree_a`, `scree_b` : patch of small flat stones, 1.5 m wide, +Y is the ground normal
 * - `stone_slab`     : one large tilted slab with a few splinters around it
 *
 * +X of the rail parts faces the road, Z runs along it.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { SIZE, clamp, smooth, mix, hash, wrap, noise, fbm, makeMaps } from './texture-tools.mjs';

const OUT_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), 'assets');

// ---------------------------------------------------------------- textures

/** Random value of the nearest cell point: the crystal pattern of hot-dip zinc */
function spangle(u, v, n, seed) {
  const x = u * n, y = v * n, x0 = Math.floor(x), y0 = Math.floor(y);
  let best = 9, id = 0;
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
    const cx = wrap(x0 + i, n), cy = wrap(y0 + j, n);
    const d = Math.hypot(x0 + i + hash(cx, cy, seed) - x, y0 + j + hash(cx, cy, seed + 1) - y);
    if (d < best) { best = d; id = hash(cx, cy, seed + 2); }
  }
  return id;
}

// u runs along the beam, v across it. Weathered zinc: crystals, rain streaks, scuffs from tyres, a little rust
const steelMaps = makeMaps((u, v) => {
  const grain = spangle(u, v, 46, 3), large = fbm(u, v, 4, 4, 11);
  const streak = smooth(0.46, 0.86, fbm(u, v, 42, 2, 21)) * smooth(0.30, 0.65, large);
  const scuff = smooth(0.66, 0.82, fbm(u, v, 3, 60, 31)) * smooth(0.45, 0.7, noise(u, v, 3, 3, 41));
  const rust = smooth(0.70, 0.84, fbm(u, v, 9, 9, 51));
  let l = 0.700 + (grain - 0.5) * 0.050 + (large - 0.5) * 0.12 - streak * 0.13 + scuff * 0.05;
  const c = [l, l * 1.004, l * 1.012];
  for (let k = 0; k < 3; k++) c[k] = mix(c[k], [0.42, 0.29, 0.19][k], rust * 0.55);
  return {
    c, metal: clamp(0.72 - streak * 0.35 - rust * 0.6), rough: clamp(0.47 + (grain - 0.5) * 0.10 + streak * 0.20 - scuff * 0.10 + rust * 0.3),
    h: large * 0.9 + grain * 0.05 + rust * 0.12 - scuff * 0.08,
  };
}, 2.2);

// The sign face: three black arrows to -U on yellow sheeting, yellow border, dirt from below, scratches
const signMaps = makeMaps((u, v) => {
  const wU = 1.48, wV = 0.98, x = (u - 0.5) * wU, y = (v - 0.5) * wV;
  const edge = Math.min(wU / 2 - Math.abs(x), wV / 2 - Math.abs(y));
  const t = (x - Math.abs(y) * 0.80 + 0.5 * wU) / (wU / 2.5);           // arrow bands, tip at v = 0.5
  const f = t - Math.floor(t), aa = 0.004;
  const band = smooth(0.24 - aa, 0.24 + aa, f) * (1 - smooth(0.74 - aa, 0.74 + aa, f));
  const black = band * smooth(0.020, 0.023, edge);
  const dirt = smooth(0.40, 0.95, fbm(u, v, 5, 5, 61) + (v - 0.5) * 0.42) * 0.55;
  const run = smooth(0.55, 0.85, fbm(u, v, 36, 2, 71)) * 0.30;
  const scratch = smooth(0.80, 0.86, fbm(u + v * 0.35, v, 5, 70, 81)) * 0.35;
  const cell = hash(Math.floor(u * 190 + (Math.floor(v * 126) & 1) * 0.5), Math.floor(v * 126), 5);   // prism cells
  const fade = (fbm(u, v, 3, 3, 91) - 0.5) * 0.09;
  const base = black > 0.5 ? [0.085, 0.088, 0.092] : [0.900 + fade, 0.610 + fade, 0.065];
  const c = base.map((b, k) => mix(mix(b * (0.985 + cell * 0.03), [0.36, 0.31, 0.25][k], dirt * 0.62 + run * 0.35), [0.62, 0.60, 0.55][k], scratch * 0.55));
  return { c, metal: 0, rough: clamp(0.36 + dirt * 0.4 + run * 0.2 + scratch * 0.2 + black * 0.06), h: fbm(u, v, 4, 3, 101) * 0.8 - scratch * 0.1 };
}, 1.4);

// Amber prismatic sheeting: rows of hexagonal cells between clear seams
const amberMaps = makeMaps((u, v) => {
  const n = 24, row = Math.floor(v * n * 1.1547), cx = u * n + (row & 1) * 0.5, fx = cx - Math.floor(cx) - 0.5, fy = v * n * 1.1547 - row - 0.5;
  const d = Math.max(Math.abs(fx), Math.abs(fx) * 0.5 + Math.abs(fy) * 0.866), seam = smooth(0.40, 0.48, d);
  const dirt = smooth(0.42, 0.9, fbm(u, v, 5, 5, 111)) * 0.5, cell = hash(Math.floor(cx), row, 9);
  const c = [0.96, 0.50 + cell * 0.07, 0.035].map((b, k) => mix(mix(b, b * 0.72, seam), [0.34, 0.28, 0.20][k], dirt * 0.55));
  return { c, metal: 0, rough: clamp(0.20 + dirt * 0.5 + seam * 0.15), h: (1 - seam) * (0.5 + cell * 0.25) };
}, 1.6);

// Red sandstone: fine layers, pale dust on top, a few thin cracks
const stoneMaps = makeMaps((u, v) => {
  const large = fbm(u, v, 3, 3, 121), fine = fbm(u, v, 24, 24, 131), layer = fbm(u, v, 2, 26, 141);
  const crack = smooth(0.012, 0.0, Math.abs(fbm(u, v, 3, 9, 151) - 0.5)) * smooth(0.55, 0.75, noise(u, v, 4, 4, 161));
  const dust = smooth(0.48, 0.74, fbm(u, v, 7, 7, 171));
  const l = 0.82 + (large - 0.5) * 0.55 + (fine - 0.5) * 0.38 + (layer - 0.5) * 0.30;
  const c = [0.540, 0.352, 0.270].map((b, k) => mix(b * l, [0.66, 0.50, 0.38][k], dust * 0.45) * (1 - crack * 0.55));
  return { c, metal: 0, ao: 1 - crack * 0.5, rough: clamp(0.84 + (fine - 0.5) * 0.2), h: large * 0.8 + fine * 0.55 + layer * 0.5 - crack * 0.5 };
}, 2.6);

// ---------------------------------------------------------------- meshes

const STEEL = 0, SIGN = 1, AMBER = 2, STONE = 3;

class Mesh {
  constructor() { this.parts = new Map(); }
  part(m) { if (!this.parts.has(m)) this.parts.set(m, { pos: [], nrm: [], uv: [], idx: [] }); return this.parts.get(m); }
  v(m, p, n, uv) { const g = this.part(m); g.pos.push(...p); g.nrm.push(...n); g.uv.push(...uv); return g.pos.length / 3 - 1; }
  quad(m, a, b, c, d) { this.part(m).idx.push(a, b, c, a, c, d); }
  /** Flat quad, corners counter-clockwise seen from outside */
  face(m, p, uv) {
    const e = (a, b) => b.map((x, i) => x - a[i]), a = e(p[0], p[1]), b = e(p[0], p[3]);
    const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], l = Math.hypot(...n) || 1;
    this.quad(m, ...p.map((q, i) => this.v(m, q, n.map((x) => x / l), uv[i])));
  }
  box(m, [x0, y0, z0], [x1, y1, z1], tile = 1, skip = '') {
    const q = (key, p, w, h) => skip.includes(key) || this.face(m, p, [[0, h / tile], [w / tile, h / tile], [w / tile, 0], [0, 0]]);
    const X = x1 - x0, Y = y1 - y0, Z = z1 - z0;
    q('f', [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], X, Y);
    q('b', [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], X, Y);
    q('r', [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]], Z, Y);
    q('l', [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], Z, Y);
    q('t', [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]], X, Z);
    q('d', [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], X, Z);
  }
  /** Hexagonal bolt head. axis 'x' or 'z', dir = side it looks to */
  bolt(m, [x, y, z], r, h, axis = 'x', dir = 1) {
    const at = (a, d) => { const s = Math.sin(a) * r, c = Math.cos(a) * r; return axis === 'x' ? [x + d * dir, y + s, z - c * dir] : [x + c * dir, y + s, z + d * dir]; };
    const ring = [0, 1, 2, 3, 4, 5].map((i) => i * Math.PI / 3);
    for (const a of ring) this.face(m, [at(a, 0), at(a + Math.PI / 3, 0), at(a + Math.PI / 3, h), at(a, h)], [[0, 0], [0.05, 0], [0.05, 0.05], [0, 0.05]]);
    this.face(m, [0, 1, 2, 3].map((i) => at(ring[i], h)), [[0, 0], [0.05, 0], [0.05, 0.05], [0, 0.05]]);
    this.face(m, [0, 3, 4, 5].map((i) => at(ring[i], h)), [[0, 0], [0.05, 0], [0.05, 0.05], [0, 0.05]]);
  }
  /** Sheet through rows of points, lit from both sides. rows[i][j] = { p, n, uv } */
  sheet(m, rows, thick = 0.004) {
    for (const s of [1, -1]) {
      const id = rows.map((r) => r.map(({ p, n, uv }) => this.v(m, s > 0 ? p : p.map((x, k) => x - n[k] * thick), n.map((x) => x * s), uv)));
      for (let i = 0; i + 1 < id.length; i++) for (let j = 0; j + 1 < id[0].length; j++) {
        const q = [id[i][j], id[i + 1][j], id[i + 1][j + 1], id[i][j + 1]];
        this.quad(m, ...(s > 0 ? q : q.reverse()));
      }
    }
  }
  prims() {
    return [...this.parts].map(([materialIdx, g]) => ({
      materialIdx, data: { positions: new Float32Array(g.pos), normals: new Float32Array(g.nrm), uvs: new Float32Array(g.uv), indices: new Uint32Array(g.idx) },
    }));
  }
}

// W-beam profile from bottom to top: x = depth towards the road, normal in the XY plane
const RAIL_Y = 0.62, RAIL_H = 0.312, RAIL_D = 0.083, ROWS = 18;
const depth = (t) => RAIL_D * smooth(0.08, 0.92, 0.5 - 0.5 * Math.cos(t * Math.PI * 4));
const PROFILE = Array.from({ length: ROWS + 1 }, (_, i) => {
  const t = i / ROWS, d = (depth(Math.min(1, t + 0.004)) - depth(Math.max(0, t - 0.004))) / ((Math.min(1, t + 0.004) - Math.max(0, t - 0.004)) * RAIL_H), l = Math.hypot(1, d);
  return { x: depth(t), y: RAIL_Y + (t - 0.5) * RAIL_H, nx: 1 / l, ny: -d / l, v: (1 - t) * 0.42 + 0.05 };
});
const beam = (g, z0, z1, off, u0, u1) => g.sheet(STEEL, [[z1, u1], [z0, u0]].map(([z, u]) => PROFILE.map((q) => ({ p: [q.x + off, q.y, z], n: [q.nx, q.ny, 0], uv: [u, q.v] }))));

function railBeam() {
  const g = new Mesh();
  beam(g, -0.5, 0.5, 0, 0, 5);      // about 2 m per texture tile on a 9.5 m beam
  return g;
}

function railSplice() {
  const g = new Mesh();
  beam(g, -0.17, 0.17, 0.005, 0.1, 0.27);
  for (const z of [-0.115, 0.115]) for (const t of [0.125, 0.375, 0.625, 0.875]) g.bolt(STEEL, [depth(t) + 0.004, RAIL_Y + (t - 0.5) * RAIL_H, z], 0.014, 0.014);
  return g;
}

function railPost() {
  const g = new Mesh(), y0 = -1.1, y1 = 0.74;
  g.box(STEEL, [-0.145, y0, -0.05], [-0.137, y1, 0.05], 0.9, 'd');
  g.box(STEEL, [-0.285, y0, -0.05], [-0.277, y1, 0.05], 0.9, 'd');
  g.box(STEEL, [-0.277, y0, -0.004], [-0.145, y1, 0.004], 0.9, 'dlr');
  g.box(STEEL, [-0.137, RAIL_Y - 0.17, -0.05], [0, RAIL_Y + 0.17, 0.05], 0.7, 'l');
  g.bolt(STEEL, [0.002, RAIL_Y, 0], 0.019, 0.018);
  return g;
}

function railEnd(dir) {
  const g = new Mesh(), R = 0.14, steps = 7, rows = [];
  for (let i = 0; i <= steps; i++) {
    const a = (i / steps) * Math.PI, c = Math.cos(a), s = Math.sin(a);   // turns from the road side to the back
    rows.push(PROFILE.map((q) => ({ p: [-R + (R + q.x) * c, q.y, (R + q.x) * s * dir], n: [q.nx * c, q.ny, q.nx * s * dir], uv: [0.1 + a * 0.08, q.v] })));
  }
  g.sheet(STEEL, dir > 0 ? rows.reverse() : rows);
  return g;
}

function railReflector() {
  const g = new Mesh(), y = RAIL_Y + RAIL_H / 2 - 0.01, L = 0.46;
  g.box(STEEL, [0.030, y, -L], [0.038, y + 0.115, L], 0.8);
  g.box(AMBER, [0.038, y + 0.018, -L + 0.02], [0.044, y + 0.106, L - 0.02], 0.35, 'l');
  for (const z of [-L + 0.05, L - 0.05]) g.bolt(STEEL, [0.044, y + 0.062, z], 0.010, 0.006);
  return g;
}

function chevronSign() {
  const g = new Mesh(), W = 0.74, H = 0.49, Y = 1.95, R = 0.055, T = 0.0255, E = 0.004, seg = 5;
  g.box(STEEL, [-0.025, -1.1, -0.025], [0.025, Y + H - 0.03, 0.025], 0.6, 'd');
  // outline with rounded corners, counter-clockwise seen from +Z
  const ring = [];
  for (const [cx, cy, a0] of [[W - R, H - R, 0], [R - W, H - R, 1], [R - W, R - H, 2], [W - R, R - H, 3]]) {
    for (let i = 0; i <= seg; i++) { const a = (a0 + i / seg) * Math.PI / 2; ring.push([cx + Math.cos(a) * R, cy + Math.sin(a) * R, Math.cos(a), Math.sin(a)]); }
  }
  for (const s of [1, -1]) {
    const z = s * (T + E), uv = (x, y) => [x / (2 * W) + 0.5, 0.5 - y / (2 * H)];
    const mid = g.v(SIGN, [0, Y, z], [0, 0, s], [0.5, 0.5]), id = ring.map(([x, y]) => g.v(SIGN, [x, Y + y, z], [0, 0, s], uv(x, y)));
    const back = g.v(STEEL, [0, Y, s * T], [0, 0, -s], [0.5, 0.5]), bid = ring.map(([x, y]) => g.v(STEEL, [x, Y + y, s * T], [0, 0, -s], [x, y]));
    for (let i = 0; i < ring.length; i++) {
      const j = (i + 1) % ring.length;
      g.part(SIGN).idx.push(mid, ...(s > 0 ? [id[i], id[j]] : [id[j], id[i]]));
      g.part(STEEL).idx.push(back, ...(s > 0 ? [bid[j], bid[i]] : [bid[i], bid[j]]));
      const e = (k, zz) => g.v(STEEL, [ring[k][0], Y + ring[k][1], zz], [ring[k][2], ring[k][3], 0], [k * 0.05, zz]);
      const lo = Math.min(z, s * T), hi = Math.max(z, s * T);
      g.quad(STEEL, e(i, lo), e(j, lo), e(j, hi), e(i, hi));
    }
    for (const y of [Y + H - 0.09, Y - H + 0.09]) g.bolt(STEEL, [0, y, z], 0.014, 0.008, 'z', s);
  }
  return g;
}

/** Flat broken stone: an uneven outline, steep sides that go `deep` into the ground and a bevelled, tilted top */
function stone(g, rnd, cx, cz, r, thick, deep, tilt) {
  const n = 6 + Math.floor(rnd() * 3), long = 1 + rnd() * 0.8, turn = rnd() * Math.PI, tx = (rnd() - 0.5) * tilt, tz = (rnd() - 0.5) * tilt;
  const ou = rnd() * 7, ov = rnd() * 7, T = 0.55, outline = [];
  for (let i = 0; i < n; i++) {
    const a = ((i + (rnd() - 0.5) * 0.75) / n) * Math.PI * 2, d = r * (0.72 + rnd() * 0.45), x = Math.cos(a) * d * long, z = Math.sin(a) * d / Math.sqrt(long);
    outline.push([x * Math.cos(turn) - z * Math.sin(turn), x * Math.sin(turn) + z * Math.cos(turn)]);
  }
  const ring = (k, y) => outline.map(([x, z]) => [cx + x * k, y + (x * tx + z * tz) * (y > 0 ? 1 : 0), cz + z * k]);
  const low = ring(1.22, -deep), mid = ring(1, thick * 0.45), top = ring(0.66 + rnd() * 0.16, thick);
  const side = (a, b, v0, v1) => {
    for (let i = 0, s = 0; i < n; i++) {
      const j = (i + 1) % n, w = Math.hypot(a[j][0] - a[i][0], a[j][2] - a[i][2]) / T;
      g.face(STONE, [a[j], a[i], b[i], b[j]], [[ou + s + w, ov + v0], [ou + s, ov + v0], [ou + s, ov + v1], [ou + s + w, ov + v1]]);
      s += w;
    }
  };
  side(low, mid, 0, (deep + thick * 0.45) / T);
  side(mid, top, 0.4, 0.4 + thick * 0.7 / T);
  const l = Math.hypot(tx, 1, tz), nrm = [-tx / l, 1 / l, -tz / l], id = top.map((p) => g.v(STONE, p, nrm, [ou + p[0] / T, ov + p[2] / T]));
  for (let i = 1; i + 1 < n; i++) g.part(STONE).idx.push(id[0], id[i + 1], id[i]);
}

const random = (seed) => { let i = 0; return () => hash(i++, seed, 77); };

function scree(seed, count) {
  const g = new Mesh(), rnd = random(seed);
  for (let i = 0; i < count; i++) {
    const a = i * 2.39996 + rnd(), d = 0.78 * Math.sqrt((i + 0.5) / count) * (0.8 + rnd() * 0.3), r = 0.022 + 0.12 * rnd() ** 3.2;
    stone(g, rnd, Math.cos(a) * d, Math.sin(a) * d, r, r * (0.14 + rnd() * 0.24), 0.03 + r * 0.3, 0.3);
  }
  return g;
}

function stoneSlab() {
  const g = new Mesh(), rnd = random(5);
  stone(g, rnd, 0, 0, 0.42, 0.15, 0.30, 0.28);
  stone(g, rnd, 0.30, 0.22, 0.24, 0.10, 0.25, 0.4);
  for (let i = 0; i < 7; i++) { const a = rnd() * 6.283, d = 0.5 + rnd() * 0.35, r = 0.03 + rnd() * 0.05; stone(g, rnd, Math.cos(a) * d, Math.sin(a) * d, r, r * 0.45, 0.08, 0.5); }
  return g;
}

// ---------------------------------------------------------------- GLB and N3D

function writeGLB(file, meshes, materials, images) {
  const chunks = [], bufferViews = [], accessors = [];
  let size = 0;
  const push = (data) => {
    const raw = Buffer.isBuffer(data) ? data : Buffer.from(data.buffer, data.byteOffset, data.byteLength), pad = (4 - (raw.length & 3)) & 3;
    bufferViews.push({ buffer: 0, byteOffset: size, byteLength: raw.length });
    chunks.push(raw, Buffer.alloc(pad));
    size += raw.length + pad;
    return bufferViews.length - 1;
  };
  const acc = (data, componentType, type, n, bounds) => {
    const a = { bufferView: push(data), componentType, count: data.length / n, type };
    if (bounds) for (const [k, f] of [['min', Math.min], ['max', Math.max]]) a[k] = [0, 1, 2].map((c) => data.reduce((m, x, i) => (i % 3 === c ? f(m, x) : m), k === 'min' ? Infinity : -Infinity));
    return accessors.push(a) - 1;
  };
  const gltf = {
    asset: { version: '2.0', generator: 'Nano Horizon roadside' }, scene: 0,
    scenes: [{ nodes: meshes.map((_, i) => i) }], nodes: meshes.map((m, mesh) => ({ name: m.name, mesh })),
    meshes: meshes.map((m) => ({ name: m.name, primitives: m.prims.map(({ data: d, materialIdx: material }) => ({
      attributes: { POSITION: acc(d.positions, 5126, 'VEC3', 3, true), NORMAL: acc(d.normals, 5126, 'VEC3', 3), TEXCOORD_0: acc(d.uvs, 5126, 'VEC2', 2) },
      indices: acc(d.indices, 5125, 'SCALAR', 1), material,
    })) })),
    materials, images: images.map((png) => ({ bufferView: push(png), mimeType: 'image/png' })), textures: images.map((_, source) => ({ source })),
    accessors, bufferViews, buffers: [{ byteLength: size }],
  };
  let json = Buffer.from(JSON.stringify(gltf));
  json = Buffer.concat([json, Buffer.alloc((4 - (json.length & 3)) & 3, 0x20)]);
  const head = Buffer.alloc(20), bin = Buffer.alloc(8);
  [0x46546c67, 2, 28 + json.length + size, json.length, 0x4e4f534a].forEach((v, i) => head.writeUInt32LE(v, i * 4));
  bin.writeUInt32LE(size, 0); bin.writeUInt32LE(0x004e4942, 4);
  fs.writeFileSync(file, Buffer.concat([head, json, bin, ...chunks]));
}

const textured = (name, i, extra = {}) => ({
  name, normalTexture: { index: i + 1 }, occlusionTexture: { index: i + 2 },
  pbrMetallicRoughness: { baseColorTexture: { index: i }, metallicRoughnessTexture: { index: i + 2 }, metallicFactor: 1, roughnessFactor: 1 }, ...extra,
});
const materials = [
  textured('galvanized_steel', 0),
  textured('sign_sheeting', 3, { emissiveFactor: [0.05, 0.05, 0.05], emissiveTexture: { index: 3 } }),   // sheeting returns a little light at night
  textured('amber_sheeting', 6, { emissiveFactor: [0.10, 0.10, 0.10], emissiveTexture: { index: 6 } }),
  textured('red_sandstone', 9),
];
const meshes = Object.entries({
  rail_beam: railBeam, rail_splice: railSplice, rail_post: railPost, rail_end: () => railEnd(1), rail_start: () => railEnd(-1), rail_reflector: railReflector, chevron_sign: chevronSign,
  scree_a: () => scree(1, 26), scree_b: () => scree(2, 20), stone_slab: stoneSlab,
}).map(([name, build]) => ({ name, prims: build().prims() }));

for (const m of meshes) console.log(`  + ${m.name.padEnd(16)} ${m.prims.reduce((s, p) => s + p.data.indices.length / 3, 0)} triangles`);
const glb = path.join(OUT_DIR, '_roadside_tmp.glb');
const images = [...steelMaps, ...signMaps, ...amberMaps, ...stoneMaps];
writeGLB(glb, meshes, materials, images);
if (process.env.KEEP_IMAGES) images.forEach((png, i) => fs.writeFileSync(path.join(process.env.KEEP_IMAGES, `roadside-${i}.png`), png));
const report = convertFile(glb, path.join(OUT_DIR, 'roadside.n3d'), { texSize: SIZE, quantBits: 12, auditPsnr: true });
fs.unlinkSync(glb);
console.log(`roadside.n3d: ${(report.total_bytes / 1024).toFixed(1)} KB`);
