/**
 * Small mesh kit shared by the asset builders (build-roadside.mjs, build-dashboard.mjs): triangles by hand, written as a GLB
 * that the converter reads.
 */
import fs from 'node:fs';

export class Mesh {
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

export function writeGLB(file, meshes, materials, images) {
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

export const textured = (name, i, extra = {}) => ({
  name, normalTexture: { index: i + 1 }, occlusionTexture: { index: i + 2 },
  pbrMetallicRoughness: { baseColorTexture: { index: i }, metallicRoughnessTexture: { index: i + 2 }, metallicFactor: 1, roughnessFactor: 1 }, ...extra,
});
