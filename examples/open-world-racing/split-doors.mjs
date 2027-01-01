/**
 * Moves the driver's door and the steering wheel of each garage car into their own meshes (`<prefix>_door`,
 * `<prefix>_door_glass`, `<prefix>_steer`), so the game can move them. Vertices keep the quantisation grid, normals and
 * uvs of the packed file: nothing is re-encoded with loss. Parts that a car already has are skipped.
 *
 *   [IN_DIR=dir] [OUT_DIR=dir] node split-doors.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { decodeN3D } from '../../src/engine/format.js';
import { serializeN3D } from '../../src/converter/cli.mjs';
import { encodeOct8, decodeOct8 } from '../../src/converter/geom-pack.mjs';
import { CABINS } from './cabins.mjs';

const ASSETS = path.join(path.dirname(fileURLToPath(import.meta.url)), 'assets');
const IN = process.env.IN_DIR ?? ASSETS, OUT = process.env.OUT_DIR ?? ASSETS;

// Car space: +x = driver's side, +y = up, +z = forward. `piece` gets the bounds of one connected piece.
// `tri` (optional) takes single triangles by their centre and material. `seam` (optional, a convex outline in z, y) first
// cuts the triangles of a one-piece shell exactly along the gap around the door.
const inside = (b, x0, y0, y1, z0, z1) => b.mn[0] > x0 && b.mn[1] > y0 && b.mx[1] < y1 && b.mn[2] > z0 && b.mx[2] < z1;
const BMW_X = 0.62;
const BMW_SEAM = [[0.85, 0.29], [0.85, 0.93], [-0.49, 1.0], [-0.53, 0.97], [-0.52, 0.7], [-0.48, 0.42], [-0.4, 0.3], [-0.34, 0.29]];
const inPoly = (poly, z, y) => {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [az, ay] = poly[i], [bz, by] = poly[j];
    if ((ay > y) !== (by > y) && z < ((bz - az) * (y - ay)) / (by - ay) + az) c = !c;
  }
  return c;
};
// Pieces of the steering wheel, by their bounds around its axis: [distance from the axis, depth along it]. Paddles and
// stalks start deeper, they belong to the column and stay in the body
const steerPiece = (b) => b.mx[0] < 0.2 && b.mn[1] > -0.06 && b.mn[1] < 0.03;
const aroundAxis = ({ wheel, tilt }) => (x, y, z) => {
  const dx = x - wheel[0], dy = y - wheel[1], dz = z - wheel[2], c = Math.cos(tilt), s = Math.sin(tilt);
  return [Math.hypot(dx, dy * c + dz * s), dz * c - dy * s, 0];
};
const DOORS = [
  { file: 'ferrari_458', prefix: 'ferrari', steer: true, steerMaterials: { 1: 14 }, // Its red buttons shared the glowing tail light material
    piece: (b) => inside(b, 0.67, 0.23, 0.95, -0.57, 0.74) && !(b.mn[2] > 0.46 && b.mx[0] < 0.74),
    tri: (x, y, z, mat) => mat === 13 && x > 0.72 && y > 0.8 && y < 0.95 && z > -0.46 && z < 0.6 }, // Window seal
  { file: 'aventador', prefix: 'aventador', steer: true, piece: (b) => inside(b, 0.67, 0.27, 0.98, -0.45, 0.9) && b.mn[2] < 0.78, glass: (b) => inside(b, 0.6, 0.7, 1.1, -0.3, 0.7) },
  { file: 'porsche_911', prefix: 'porsche', piece: (b) => inside(b, 0.54, 0.28, 1.19, -0.6, 0.73) && b.mn[2] < 0.5, glass: (b) => inside(b, 0.54, 0.8, 1.2, -0.6, 0.45),
    drop: (b) => inside(b, 0.1, 0.76, 0.96, 0.29, 0.42) && b.mx[0] < 0.5 && b.mx[0] - b.mn[0] > 0.37 }, // Half a rim: build-dashboard.mjs makes a whole wheel
  {
    file: 'bmw_m4', prefix: 'bmwm4', seam: { x: BMW_X, outline: BMW_SEAM },
    piece: (b) => inside(b, 0.68, 0.36, 1.05, -0.5, 0.67),
    tri: (x, y, z, mat) => (x > BMW_X && inPoly(BMW_SEAM, z, y)) ||
      (mat === 2 && x > 0.76 && y > 0.92 && y < 1.03 && z > -0.5 && z < 0.55) || // Window seal
      (x > 0.85 && y > 0.9 && y < 1.12 && z > 0.3 && z < 0.66), // Mirror
    glass: (b) => inside(b, 0.55, 0.9, 1.35, -0.56, 0.54),
    drop: (b) => inside(b, -0.18, 0.97, 1.02, 0.64, 0.84), // Painted plate that hangs under the windscreen
  },
];

// Cuts triangles along the planes around the seam, so the edge of the door is a clean line. New vertices lie on the grid
function cutAlong(m, { x, outline }, quantBits) {
  const qMax = (1 << quantBits) - 1, P = Array.from(m.physPositions), C = [], made = new Map(), physAt = new Map();
  const src = new Float32Array(m.cornersU32.buffer);
  for (let i = 0; i < m.cornerCount; i++) C.push([m.cornersU32[i * 4], m.cornersU32[i * 4 + 1], src[i * 4 + 2], src[i * 4 + 3]]);
  const area = outline.reduce((s, [z, y], i) => { const [z2, y2] = outline[(i + 1) % outline.length]; return s + z * y2 - z2 * y; }, 0);
  const planes = [(p) => P[p * 4] - x, ...outline.map(([z, y], i) => {
    const [z2, y2] = outline[(i + 1) % outline.length], l = Math.hypot(z2 - z, y2 - y) * Math.sign(area);
    return (p) => ((z2 - z) * (P[p * 4 + 1] - y) - (y2 - y) * (P[p * 4 + 2] - z)) / l;
  })];
  const between = (a, b, plane) => {
    if (C[a][0] > C[b][0] || (C[a][0] === C[b][0] && a > b)) [a, b] = [b, a]; // Both neighbours get the same point
    const key = `${a},${b},${plane}`; if (made.has(key)) return made.get(key);
    const pa = C[a][0], pb = C[b][0], da = planes[plane](pa), db = planes[plane](pb), t = da / (da - db);
    const q = [0, 1, 2].map((k) => {
      const e = Math.max(1e-6, m.bboxMax[k] - m.bboxMin[k]), v = P[pa * 4 + k] + (P[pb * 4 + k] - P[pa * 4 + k]) * t;
      return m.bboxMin[k] + (Math.round(((v - m.bboxMin[k]) / e) * qMax) / qMax) * e;
    });
    const pk = `${q.join()}`; if (!physAt.has(pk)) { physAt.set(pk, P.length / 4); P.push(...q, 1); }
    const sb = (v) => (v << 24) >> 24, na = decodeOct8(sb(C[a][1]), sb(C[a][1] >> 8)), nb = decodeOct8(sb(C[b][1]), sb(C[b][1] >> 8));
    const n = na.map((v, k) => v + (nb[k] - v) * t), nl = Math.hypot(...n) || 1, [ox, oy] = encodeOct8(n[0] / nl, n[1] / nl, n[2] / nl);
    const near = C[t < 0.5 ? a : b][1];
    C.push([physAt.get(pk), ((near & 0xffff0000) | (ox & 255) | ((oy & 255) << 8)) >>> 0, C[a][2] + (C[b][2] - C[a][2]) * t, C[a][3] + (C[b][3] - C[a][3]) * t]);
    made.set(key, C.length - 1); return C.length - 1;
  };
  const clusters = [];
  for (const c of m.clusters) {
    const out = [];
    const fan = (poly) => { for (let i = 1; i + 1 < poly.length; i++) if (new Set([C[poly[0]][0], C[poly[i]][0], C[poly[i + 1]][0]]).size === 3) out.push(poly[0], poly[i], poly[i + 1]); };
    for (let i = 0; i < c.indices.length; i += 3) {
      const tri = [c.indices[i], c.indices[i + 1], c.indices[i + 2]];
      // Only triangles that reach into the door are cut: behind at least one plane entirely = untouched
      if (planes.some((f) => tri.every((v) => f(C[v][0]) <= 0))) { out.push(...tri); continue; }
      let poly = tri;
      for (let k = 0; k < planes.length && poly.length > 2; k++) {
        const d = poly.map((v) => planes[k](C[v][0])); if (d.every((v) => v >= -1e-4)) continue;
        const keep = [], rest = [];
        for (let j = 0; j < poly.length; j++) {
          const n = (j + 1) % poly.length;
          if (d[j] >= 0) keep.push(poly[j]); if (d[j] <= 0) rest.push(poly[j]);
          if ((d[j] > 0 && d[n] < 0) || (d[j] < 0 && d[n] > 0)) { const v = between(poly[j], poly[n], k); keep.push(v); rest.push(v); }
        }
        fan(rest); poly = keep;
      }
      fan(poly);
    }
    for (let i = 0; i < out.length; i += 384) clusters.push({ ...c, triCount: Math.min(128, (out.length - i) / 3), indices: out.slice(i, i + 384) }); // 128 triangles per cluster at most
  }
  const cornersU32 = new Uint32Array(C.length * 4), f = new Float32Array(cornersU32.buffer);
  C.forEach((v, i) => { cornersU32[i * 4] = v[0]; cornersU32[i * 4 + 1] = v[1]; f[i * 4 + 2] = v[2]; f[i * 4 + 3] = v[3]; });
  return { ...m, physPositions: Float32Array.from(P), physCount: P.length / 4, cornersU32, cornerCount: C.length, clusters };
}

function pickTriangles(m, piece, tri, space = (x, y, z) => [x, y, z]) {
  const P = m.physPositions, first = new Map(), id = new Int32Array(m.physCount), up = new Int32Array(m.physCount);
  for (let i = 0; i < m.physCount; i++) {
    const k = [0, 1, 2].map((q) => Math.round(P[i * 4 + q] * 2500)).join();
    if (!first.has(k)) first.set(k, i);
    id[i] = first.get(k); up[i] = i;
  }
  const root = (i) => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
  const each = (fn) => m.clusters.forEach((c, ci) => { for (let i = 0; i < c.indices.length; i += 3) fn([0, 1, 2].map((k) => m.cornersU32[c.indices[i + k] * 4]), ci, i); });
  each((v) => { const r = root(id[v[0]]); up[root(id[v[1]])] = r; up[root(id[v[2]])] = r; });
  const box = new Map();
  each((v) => {
    const r = root(id[v[0]]); let b = box.get(r);
    if (!b) box.set(r, (b = { mn: [9, 9, 9], mx: [-9, -9, -9] }));
    for (const p of v) space(P[p * 4], P[p * 4 + 1], P[p * 4 + 2]).forEach((e, q) => { b.mn[q] = Math.min(b.mn[q], e); b.mx[q] = Math.max(b.mx[q], e); });
  });
  const taken = new Set();
  each((v, ci, i) => {
    const mid = [0, 1, 2].map((q) => (P[v[0] * 4 + q] + P[v[1] * 4 + q] + P[v[2] * 4 + q]) / 3);
    if (piece(box.get(root(id[v[0]]))) || tri?.(...mid, m.clusters[ci].materialIdx)) taken.add(ci * 1000 + i);
  });
  return (ci, i) => taken.has(ci * 1000 + i);
}

// One mesh in the packed layout, from the triangles that `keep` accepts. `origin` becomes its zero point, `materials`
// replaces material numbers
function repack(m, name, quantBits, keep, origin = [0, 0, 0], materials = {}) {
  const qMax = (1 << quantBits) - 1, newP = new Map(), newC = new Map(), clusters = [], f32 = new Float32Array(m.cornersU32.buffer);
  let triCount = 0;
  m.clusters.forEach((c, ci) => {
    const idx = [], mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < c.indices.length; i += 3) {
      if (!keep(ci, i)) continue;
      for (let k = 0; k < 3; k++) {
        const corner = c.indices[i + k], p = m.cornersU32[corner * 4];
        if (!newP.has(p)) newP.set(p, newP.size);
        if (!newC.has(corner)) newC.set(corner, newC.size);
        idx.push(newC.get(corner));
        for (let q = 0; q < 3; q++) { mn[q] = Math.min(mn[q], m.physPositions[p * 4 + q]); mx[q] = Math.max(mx[q], m.physPositions[p * 4 + q]); }
      }
    }
    if (!idx.length) return;
    let hwm = 0;
    const hwmIndices = Int32Array.from(idx, (v) => { const e = hwm - v; if (v >= hwm) hwm = v + 1; return e; });
    triCount += idx.length / 3;
    clusters.push({ ...c, materialIdx: materials[c.materialIdx] ?? c.materialIdx, triCount: idx.length / 3, aabbMin: mn.map((v, q) => v - origin[q]), aabbMax: mx.map((v, q) => v - origin[q]), hwmIndices });
  });
  const phys = [...newP.keys()], corners = [...newC.keys()];
  const delta = (T, n, at) => { const out = new T(n); let prev = 0; for (let i = 0; i < n; i++) { const v = at(i); out[i] = v - prev; prev = v; } return out; };
  let worst = 0;
  const grid = (k) => delta(Int16Array, phys.length, (i) => {
    const q = ((m.physPositions[phys[i] * 4 + k] - m.bboxMin[k]) / Math.max(1e-6, m.bboxMax[k] - m.bboxMin[k])) * qMax;
    worst = Math.max(worst, Math.abs(q - Math.round(q)));
    return Math.round(q);
  });
  const posStreams = { dx: grid(0), dy: grid(1), dz: grid(2) };
  if (worst > 0.05) throw new Error(`${name}: vertices are not on a ${quantBits}-bit grid (${worst.toFixed(3)})`);
  const uvMin = [Infinity, Infinity], uvMax = [-Infinity, -Infinity];
  for (let i = 0; i < m.cornerCount; i++) for (let k = 0; k < 2; k++) { uvMin[k] = Math.min(uvMin[k], f32[i * 4 + 2 + k]); uvMax[k] = Math.max(uvMax[k], f32[i * 4 + 2 + k]); }
  const uv = (k) => delta(Int16Array, corners.length, (i) => Math.round(((f32[corners[i] * 4 + 2 + k] - uvMin[k]) / Math.max(1e-6, uvMax[k] - uvMin[k])) * 4095));
  const byte = (T, shift) => T.from(corners, (c) => (m.cornersU32[c * 4 + 1] >>> shift) & 255);
  return {
    name, quantBits, predictor: 0, isSkinned: false, skinIdx: -1, bboxMin: Array.from(m.bboxMin, (v, q) => v - origin[q]), bboxMax: Array.from(m.bboxMax, (v, q) => v - origin[q]), uvMin, uvMax,
    physCount: phys.length, cornerCount: corners.length, triCount, lodTriCounts: [triCount], clusters, posStreams,
    physIdxDelta: delta(Int32Array, corners.length, (i) => newP.get(m.cornersU32[corners[i] * 4])),
    octNx: byte(Int8Array, 0), octNy: byte(Int8Array, 8), tanByte: byte(Uint8Array, 16), uvDeltaU: uv(0), uvDeltaV: uv(1),
  };
}

for (const d of DOORS) {
  const raw = fs.readFileSync(path.join(IN, `${d.file}.n3d`));
  const a = await decodeN3D(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const has = (part) => a.meshes.some((m) => m.name === `${d.prefix}_${part}`);
  const needDoor = !has('door'), needSteer = d.steer && !has('steer');
  if (!needDoor && !needSteer) { console.log(`${d.file}: already split`); continue; }
  const meshes = [], doors = [];
  for (let m of a.meshes) {
    const part = m.name.slice(d.prefix.length + 1), rule = !needDoor ? null : part === 'body' ? d.piece : part === 'glass' ? d.glass : null;
    if (needDoor && d.seam && part === 'body') m = cutAlong(m, d.seam, 12);
    const picked = rule ? pickTriangles(m, rule, part === 'body' ? d.tri : null) : () => false;
    const dropped = d.drop && part === 'body' ? pickTriangles(m, d.drop) : () => false;
    const cabin = CABINS[d.prefix], steer = needSteer && part === 'body' ? pickTriangles(m, steerPiece, null, aroundAxis(cabin)) : () => false;
    meshes.push(repack(m, m.name, 12, (c, i) => !picked(c, i) && !dropped(c, i) && !steer(c, i)));
    if (needSteer && part === 'body') doors.push(repack(m, `${d.prefix}_steer`, 12, steer, cabin.wheel, d.steerMaterials)); // Turns around its own zero point
    if (rule) doors.push(repack(m, `${d.prefix}_door${part === 'glass' ? '_glass' : ''}`, 12, picked));
  }
  const n = meshes.length;
  const nodes = [...a.nodes, ...doors.map((_, i) => ({ meshIdx: n + i, skinIdx: -1, parentIdx: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] }))];
  const { buffer } = serializeN3D({ compiledMeshes: [...meshes, ...doors], materials: a.materials, textures: a.textures, nodes });
  fs.writeFileSync(path.join(OUT, `${d.file}.n3d`), buffer);
  const tris = (l) => l.reduce((s, m) => s + m.triCount, 0);
  console.log(`${d.file}: ${doors.map((m) => `${m.name} ${m.triCount}`).join(', ')} triangles, total ${tris(a.meshes)} -> ${tris(meshes) + tris(doors)}, ${(raw.length / 1024).toFixed(0)} -> ${(buffer.length / 1024).toFixed(0)} KB`);
}
