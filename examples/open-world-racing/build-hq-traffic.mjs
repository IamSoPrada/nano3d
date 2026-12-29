#!/usr/bin/env node
/**
 * NANO HORIZON — Studio CC-BY-4.0 Playable Garage & Spinning-Wheel Traffic Compiler:
 *
 * Compiles 100% untouched studio topology (0 blurry textures, 0 MB texture VRAM!) with
 * exact millimeter-accurate 4-wheel axle separation (`wheel_fl/fr/rl/rr`) for:
 *
 * PLAYABLE GARAGE ADDITIONS (replacing blotchy Khronos Concept GT & low-poly Nano GT-R):
 *   - `porsche_911.n3d` — 1975 Porsche 911 (930) Turbo Guards Red (CC-BY-4.0, Karol Miklas) + 4 spinning Fuchs wheels + OIT glass
 *   - `bmw_m4.n3d`      — BMW M4 Competition Isle of Man Emerald (CC-BY-4.0, SRT Performance) + 4 spinning forged M8 wheels + OIT glass
 *
 * SPINNING-WHEEL 5-CAR CITY TRAFFIC FLEET (`traffic_fleet.n3d`, 3-level Half-Edge QEM Cluster-LODs):
 *   1. `traffic_taxi`   — Tesla Model 3 NYC Metallic Yellow Taxi + glowing TAXI sign + 4 spinning wheels (CC-BY-4.0, Ameer Studio)
 *   2. `traffic_suv`    — Mercedes-Benz Maybach S 580 Obsidian Executive + 4 spinning wheels (CC-BY-4.0, Mpgs Studios)
 *   3. `traffic_sports` — Toyota GR Supra Electric Cobalt Sports Coupe + 4 spinning wheels (CC-BY-4.0, thelightning)
 *   4. `traffic_ev_suv` — 1975 Porsche 911 (930) Turbo Pearl Silver + 4 spinning wheels (CC-BY-4.0, Karol Miklas)
 *   5. `traffic_police` — BMW M4 Competition Highway Patrol + Red/Blue LED bar + 4 spinning wheels (CC-BY-4.0, SRT Performance)
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { computeMissingNormals } from '../../src/converter/parse-gltf.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets');
const SRC_DIR = '/tmp/nano-traffic-hq';

// ============================================================================
// Shared Crisp Automotive PBR Palette (Zero Blurry Atlases!)
// ============================================================================
const MAT_SPEC = [
  { name: 'paint_taxi_yellow',   base: [0.96, 0.72, 0.03, 1], met: 0.58, rgh: 0.16 }, // 0
  { name: 'paint_maybach_dark',  base: [0.11, 0.13, 0.17, 1], met: 0.86, rgh: 0.13 }, // 1
  { name: 'paint_supra_blue',    base: [0.05, 0.34, 0.92, 1], met: 0.82, rgh: 0.14 }, // 2
  { name: 'paint_porsche_silv',  base: [0.80, 0.84, 0.90, 1], met: 0.82, rgh: 0.14 }, // 3
  { name: 'paint_police_black',  base: [0.04, 0.05, 0.08, 1], met: 0.78, rgh: 0.14 }, // 4
  { name: 'auto_glass_tinted',   base: [0.02, 0.04, 0.07, 1], met: 0.72, rgh: 0.04 }, // 5
  { name: 'auto_chrome',         base: [0.88, 0.90, 0.94, 1], met: 0.96, rgh: 0.10 }, // 6
  { name: 'auto_rim_alloy',      base: [0.70, 0.73, 0.78, 1], met: 0.92, rgh: 0.18 }, // 7
  { name: 'auto_tire_rubber',    base: [0.03, 0.03, 0.04, 1], met: 0.04, rgh: 0.84 }, // 8
  { name: 'auto_trim_gloss',     base: [0.06, 0.07, 0.09, 1], met: 0.32, rgh: 0.28 }, // 9
  { name: 'auto_caliper_red',    base: [0.92, 0.12, 0.05, 1], met: 0.55, rgh: 0.24 }, // 10
  { name: 'led_headlight',       base: [0.96, 0.98, 1.00, 1], met: 0.10, rgh: 0.10, em: [0.96, 0.98, 1.00], emStr: 4.8 }, // 11
  { name: 'led_taillight',       base: [1.00, 0.06, 0.03, 1], met: 0.10, rgh: 0.12, em: [1.00, 0.06, 0.03], emStr: 5.4 }, // 12
  { name: 'led_taxi_amber',      base: [1.00, 0.74, 0.08, 1], met: 0.10, rgh: 0.18, em: [1.00, 0.74, 0.08], emStr: 4.2 }, // 13
  { name: 'led_police_blue',     base: [0.08, 0.45, 1.00, 1], met: 0.10, rgh: 0.12, em: [0.08, 0.45, 1.00], emStr: 6.5 }, // 14
  { name: 'led_police_red',      base: [1.00, 0.08, 0.08, 1], met: 0.10, rgh: 0.12, em: [1.00, 0.08, 0.08], emStr: 6.5 }, // 15
  { name: 'paint_porsche_red',   base: [0.84, 0.05, 0.05, 1], met: 0.70, rgh: 0.15 }, // 16 (Iconic Guards Red!)
  { name: 'auto_plate_white',    base: [0.82, 0.84, 0.88, 1], met: 0.12, rgh: 0.36 }, // 17
  { name: 'auto_rim_dark',       base: [0.22, 0.24, 0.28, 1], met: 0.88, rgh: 0.22 }, // 18
  { name: 'paint_bmw_emerald',   base: [0.02, 0.42, 0.28, 1], met: 0.84, rgh: 0.14 }, // 19 (Isle of Man Green Metallic!)
  { name: 'auto_glass_oit',      base: [0.04, 0.07, 0.12, 0.62], met: 0.25, rgh: 0.05, blend: true }, // 20
];

const MAT = {
  TAXI_YELLOW: 0, MAYBACH_DARK: 1, SUPRA_BLUE: 2, PORSCHE_SILV: 3, POLICE_BLK: 4,
  GLASS: 5, CHROME: 6, RIM: 7, TIRE: 8, TRIM: 9, CALIPER: 10,
  HEADLIGHT: 11, TAILLIGHT: 12, TAXI_SIGN: 13, POL_BLUE: 14, POL_RED: 15, PORSCHE_RED: 16,
  PLATE: 17, RIM_DARK: 18, BMW_EMERALD: 19, GLASS_OIT: 20,
};

// ============================================================================
// GLB / glTF Loader & Geometry Utilities
// ============================================================================
function readRawAccessor(gltf, binBuf, accIdx) {
  const acc = gltf.accessors[accIdx];
  const bv = gltf.bufferViews[acc.bufferView];
  const compCnt = acc.type === 'SCALAR' ? 1 : acc.type === 'VEC2' ? 2 : acc.type === 'VEC3' ? 3 : 4;
  const Ctor = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }[acc.componentType];
  const bpe = Ctor.BYTES_PER_ELEMENT;
  const start = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const stride = bv.byteStride || compCnt * bpe;
  const out = acc.componentType === 5126 ? new Float32Array(acc.count * compCnt) : new Uint32Array(acc.count * compCnt);
  const dv = new DataView(binBuf.buffer, binBuf.byteOffset, binBuf.byteLength);
  for (let i = 0; i < acc.count; i++) {
    for (let k = 0; k < compCnt; k++) {
      const off = start + i * stride + k * bpe;
      let val;
      if (acc.componentType === 5126) val = dv.getFloat32(off, true);
      else if (acc.componentType === 5125) val = dv.getUint32(off, true);
      else if (acc.componentType === 5123) val = dv.getUint16(off, true);
      else if (acc.componentType === 5121) val = dv.getUint8(off);
      else if (acc.componentType === 5122) val = dv.getInt16(off, true);
      else val = dv.getInt8(off);
      out[i * compCnt + k] = val;
    }
  }
  return out;
}

function mat4Ident() { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); }
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c*4], b1 = b[c*4+1], b2 = b[c*4+2], b3 = b[c*4+3];
    o[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
    o[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
    o[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
    o[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
  }
  return o;
}
function nodeLocalMat(nd) {
  if (nd.matrix) return new Float32Array(nd.matrix);
  const t = nd.translation || [0, 0, 0], r = nd.rotation || [0, 0, 0, 1], s = nd.scale || [1, 1, 1];
  const [x, y, z, w] = r;
  const x2 = x+x, y2 = y+y, z2 = z+z;
  const xx = x*x2, xy = x*y2, xz = x*z2, yy = y*y2, yz = y*z2, zz = z*z2, wx = w*x2, wy = w*y2, wz = w*z2;
  return new Float32Array([
    (1-(yy+zz))*s[0], (xy+wz)*s[0], (xz-wy)*s[0], 0,
    (xy-wz)*s[1], (1-(xx+zz))*s[1], (yz+wx)*s[1], 0,
    (xz+wy)*s[2], (yz-wx)*s[2], (1-(xx+yy))*s[2], 0,
    t[0], t[1], t[2], 1,
  ]);
}
function mat4RotY(rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  return new Float32Array([c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1]);
}
function mat4ScaleTrans(sx, sy, sz, tx, ty, tz) {
  return new Float32Array([sx,0,0,0, 0,sy,0,0, 0,0,sz,0, tx,ty,tz,1]);
}
function transformPrim(prim, m) {
  const vc = prim.positions.length / 3;
  const positions = new Float32Array(prim.positions.length);
  const normals = new Float32Array(prim.normals.length);
  const det = m[0]*(m[5]*m[10]-m[6]*m[9]) - m[4]*(m[1]*m[10]-m[2]*m[9]) + m[8]*(m[1]*m[6]-m[2]*m[5]);
  for (let i = 0; i < vc; i++) {
    const o = i * 3;
    const x = prim.positions[o], y = prim.positions[o+1], z = prim.positions[o+2];
    positions[o]   = m[0]*x + m[4]*y + m[8]*z  + m[12];
    positions[o+1] = m[1]*x + m[5]*y + m[9]*z  + m[13];
    positions[o+2] = m[2]*x + m[6]*y + m[10]*z + m[14];
    const nx = prim.normals[o], ny = prim.normals[o+1], nz = prim.normals[o+2];
    let tnx = m[0]*nx + m[4]*ny + m[8]*nz, tny = m[1]*nx + m[5]*ny + m[9]*nz, tnz = m[2]*nx + m[6]*ny + m[10]*nz;
    const nl = Math.hypot(tnx, tny, tnz) || 1;
    normals[o] = tnx/nl; normals[o+1] = tny/nl; normals[o+2] = tnz/nl;
  }
  const indices = new Uint32Array(prim.indices);
  if (det < 0) {
    for (let i = 0; i < indices.length; i += 3) { const t = indices[i+1]; indices[i+1] = indices[i+2]; indices[i+2] = t; }
  }
  return { positions, normals, uvs: new Float32Array(vc * 2), indices };
}

function loadModelEntries(filePath) {
  let gltf, binBuf;
  if (filePath.endsWith('.glb')) {
    const raw = fs.readFileSync(filePath);
    const jLen = raw.readUInt32LE(12);
    gltf = JSON.parse(raw.subarray(20, 20 + jLen).toString('utf8'));
    const binOff = 20 + jLen;
    binBuf = raw.subarray(binOff + 8, binOff + 8 + raw.readUInt32LE(binOff));
  } else {
    gltf = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    binBuf = fs.readFileSync(path.join(path.dirname(filePath), gltf.buffers[0].uri));
  }
  const decodedMeshes = (gltf.meshes || []).map((m) =>
    (m.primitives || []).map((pr) => {
      const positions = readRawAccessor(gltf, binBuf, pr.attributes.POSITION);
      const indices = pr.indices !== undefined
        ? readRawAccessor(gltf, binBuf, pr.indices)
        : Uint32Array.from({ length: positions.length / 3 }, (_, i) => i);
      const normals = pr.attributes.NORMAL !== undefined
        ? readRawAccessor(gltf, binBuf, pr.attributes.NORMAL)
        : computeMissingNormals(positions, indices);
      return { data: { positions, normals, uvs: new Float32Array((positions.length / 3) * 2), indices }, matIdx: pr.material ?? 0 };
    }),
  );
  const nodes = gltf.nodes || [];
  const rootNodes = gltf.scenes?.[gltf.scene ?? 0]?.nodes || [0];
  const entries = [];
  const visit = (idx, parentMat) => {
    const nd = nodes[idx];
    const worldMat = mat4Mul(parentMat, nodeLocalMat(nd));
    if (nd.mesh !== undefined) {
      for (const pr of decodedMeshes[nd.mesh]) {
        entries.push({
          nodeName: nd.name || '',
          matName: gltf.materials?.[pr.matIdx]?.name || `mat_${pr.matIdx}`,
          worldMat,
          data: pr.data,
        });
      }
    }
    for (const ch of nd.children || []) visit(ch, worldMat);
  };
  for (const r of rootNodes) visit(r, mat4Ident());
  return entries;
}

function mergeList(list) {
  let vTot = 0, iTot = 0;
  for (const p of list) { vTot += p.positions.length / 3; iTot += p.indices.length; }
  const positions = new Float32Array(vTot * 3), normals = new Float32Array(vTot * 3), uvs = new Float32Array(vTot * 2), indices = new Uint32Array(iTot);
  let vo = 0, io = 0;
  for (const p of list) {
    const vc = p.positions.length / 3;
    positions.set(p.positions, vo * 3); normals.set(p.normals, vo * 3);
    for (let k = 0; k < p.indices.length; k++) indices[io + k] = p.indices[k] + vo;
    vo += vc; io += p.indices.length;
  }
  return { positions, normals, uvs, indices };
}

function makeBoxPrim(cx, cy, cz, sx, sy, sz) {
  const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
  const faces = [
    [[ -hx, -hy,  hz], [  hx, -hy,  hz], [  hx,  hy,  hz], [ -hx,  hy,  hz],  0,  0,  1],
    [[  hx, -hy, -hz], [ -hx, -hy, -hz], [ -hx,  hy, -hz], [  hx,  hy, -hz],  0,  0, -1],
    [[  hx, -hy,  hz], [  hx, -hy, -hz], [  hx,  hy, -hz], [  hx,  hy,  hz],  1,  0,  0],
    [[ -hx, -hy, -hz], [ -hx, -hy,  hz], [ -hx,  hy,  hz], [ -hx,  hy, -hz], -1,  0,  0],
    [[ -hx,  hy,  hz], [  hx,  hy,  hz], [  hx,  hy, -hz], [ -hx,  hy, -hz],  0,  1,  0],
    [[ -hx, -hy, -hz], [  hx, -hy, -hz], [  hx, -hy,  hz], [ -hx, -hy,  hz],  0, -1,  0],
  ];
  const pos = [], nrm = [], idx = [];
  let v = 0;
  for (const [p0, p1, p2, p3, nx, ny, nz] of faces) {
    for (const p of [p0, p1, p2, p3]) { pos.push(cx + p[0], cy + p[1], cz + p[2]); nrm.push(nx, ny, nz); }
    idx.push(v, v + 1, v + 2, v, v + 2, v + 3);
    v += 4;
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(nrm), uvs: new Float32Array(v * 2), indices: new Uint32Array(idx) };
}

function splitTrianglesByPredicate(data, predFn) {
  const { positions, normals, indices } = data;
  const groups = new Map();
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    const cx = (positions[a * 3] + positions[b * 3] + positions[c * 3]) / 3;
    const cy = (positions[a * 3 + 1] + positions[b * 3 + 1] + positions[c * 3 + 1]) / 3;
    const cz = (positions[a * 3 + 2] + positions[b * 3 + 2] + positions[c * 3 + 2]) / 3;
    const key = predFn(cx, cy, cz);
    if (!key) continue;
    let g = groups.get(key);
    if (!g) { g = { vMap: new Map(), pos: [], nrm: [], idx: [] }; groups.set(key, g); }
    for (const k of [a, b, c]) {
      let nv = g.vMap.get(k);
      if (nv === undefined) {
        nv = g.pos.length / 3;
        g.vMap.set(k, nv);
        g.pos.push(positions[k * 3], positions[k * 3 + 1], positions[k * 3 + 2]);
        g.nrm.push(normals[k * 3], normals[k * 3 + 1], normals[k * 3 + 2]);
      }
      g.idx.push(nv);
    }
  }
  const out = {};
  for (const [k, g] of groups.entries()) {
    out[k] = {
      positions: new Float32Array(g.pos),
      normals: new Float32Array(g.nrm),
      uvs: new Float32Array((g.pos.length / 3) * 2),
      indices: new Uint32Array(g.idx),
    };
  }
  return out;
}

function shiftPrim(prim, dx, dy, dz) {
  const positions = new Float32Array(prim.positions.length);
  for (let i = 0; i < prim.positions.length; i += 3) {
    positions[i]     = prim.positions[i]     + dx;
    positions[i + 1] = prim.positions[i + 1] + dy;
    positions[i + 2] = prim.positions[i + 2] + dz;
  }
  return { ...prim, positions };
}

function computePrimListBounds(list) {
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const p of list) {
    const pos = p.positions;
    for (let i = 0; i < pos.length; i += 3) {
      if (pos[i] < minX) minX = pos[i]; if (pos[i] > maxX) maxX = pos[i];
      if (pos[i + 1] < minY) minY = pos[i + 1]; if (pos[i + 1] > maxY) maxY = pos[i + 1];
      if (pos[i + 2] < minZ) minZ = pos[i + 2]; if (pos[i + 2] > maxZ) maxZ = pos[i + 2];
    }
  }
  return { minX, minY, minZ, maxX, maxY, maxZ, cx: (minX + maxX) * 0.5, cy: (minY + maxY) * 0.5, cz: (minZ + maxZ) * 0.5 };
}

/**
 * Builds a complete multi-part vehicle with 100% untouched artist topology:
 *   - `<prefix>_body`
 *   - `<prefix>_glass` (optional, for playable OIT transparent cockpit glass!)
 *   - `<prefix>_wheel_fl`, `<prefix>_wheel_fr`, `<prefix>_wheel_rl`, `<prefix>_wheel_rr`
 *     centered on each wheel's exact mathematical axle pivot (zero wobble!).
 */
function buildRiggedCar({ prefix, file, rotY, targetLen, skipMat, isWheel, separateGlass = false, mapMat, extraPrims }) {
  const rawEntries = loadModelEntries(file).filter((e) => !skipMat(e.matName, e.nodeName));
  const preRot = mat4RotY(rotY);
  const rotated = rawEntries.map((e) => ({
    nodeName: e.nodeName,
    matName: e.matName,
    data: transformPrim(e.data, mat4Mul(preRot, e.worldMat)),
  }));

  const rawB = computePrimListBounds(rotated.map((e) => e.data));
  const sc = targetLen / ((rawB.maxZ - rawB.minZ) || 1);
  const normMat = mat4ScaleTrans(sc, sc, sc, -rawB.cx * sc, -rawB.minY * sc, -rawB.cz * sc);
  const heightM = (rawB.maxY - rawB.minY) * sc;
  const widthM = (rawB.maxX - rawB.minX) * sc;

  const partBuckets = {
    body: new Map(),
    glass: new Map(),
    wheel_fl: new Map(),
    wheel_fr: new Map(),
    wheel_rl: new Map(),
    wheel_rr: new Map(),
  };
  const add = (part, mId, prim) => {
    if (!prim || prim.indices.length < 3) return;
    const mp = partBuckets[part];
    if (!mp.has(mId)) mp.set(mId, []);
    mp.get(mId).push(prim);
  };

  for (const e of rotated) {
    const normData = transformPrim(e.data, normMat);
    const mapped = mapMat(e.matName, e.nodeName);
    if (mapped === null || mapped === undefined) continue;

    if (isWheel(e.matName, e.nodeName)) {
      // Split wheel geometry cleanly into 4 quadrants around (X=0, Z=0): +X=Left, +Z=Front
      const quad = splitTrianglesByPredicate(normData, (x, _y, z) => (
        z >= 0 ? (x >= 0 ? 'wheel_fl' : 'wheel_fr') : (x >= 0 ? 'wheel_rl' : 'wheel_rr')
      ));
      for (const wk of ['wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr']) {
        if (quad[wk]) add(wk, mapped, quad[wk]);
      }
      continue;
    }

    if (separateGlass && mapped === MAT.GLASS_OIT) {
      add('glass', MAT.GLASS_OIT, normData);
      continue;
    }

    if (mapped === 'SPLIT_LIGHTS') {
      const sp = splitTrianglesByPredicate(normData, (_x, _y, z) => (z >= 0 ? 'front' : 'rear'));
      add('body', MAT.HEADLIGHT, sp.front);
      add('body', MAT.TAILLIGHT, sp.rear);
    } else {
      add('body', mapped, normData);
    }
  }

  if (extraPrims) {
    for (const ep of extraPrims({ widthM, heightM, lengthM: targetLen })) {
      add('body', ep.matId, ep.data);
    }
  }

  // Compute exact axle center & radius for each of the 4 wheels, remove any baked artist steering
  // yaw / camber (e.g. Karol Miklas Porsche 911 front wheels posed at +18.523 deg), and center at (0,0,0)!
  const wheelMeta = {};
  const wheelSteerYaw = {};
  for (const wk of ['wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr']) {
    const mp = partBuckets[wk];
    const allPrims = [...mp.values()].flat();
    if (!allPrims.length) throw new Error(`Missing wheel geometry for ${prefix}_${wk}!`);
    // Prefer tire bounds (outermost concentric ring) when present for 0.00 mm axle precision!
    const tirePrims = mp.get(MAT.TIRE) || allPrims;
    const wb0 = computePrimListBounds(tirePrims);

    // Measure & remove baked steering yaw / camber around (wb0.cx, wb0.cy, wb0.cz)
    const tirePts = [];
    for (const tp of tirePrims) {
      for (let i = 0; i < tp.positions.length; i += 3) {
        tirePts.push([tp.positions[i] - wb0.cx, tp.positions[i + 1] - wb0.cy, tp.positions[i + 2] - wb0.cz]);
      }
    }
    const evalAxis = (yawDeg, camberDeg) => {
      const yr = (yawDeg * Math.PI) / 180, cr = (camberDeg * Math.PI) / 180;
      const ax = Math.cos(cr) * Math.cos(yr), ay = Math.sin(cr), az = Math.cos(cr) * Math.sin(yr);
      const ux = -Math.sin(cr) * Math.cos(yr), uy = Math.cos(cr), uz = -Math.sin(cr) * Math.sin(yr);
      const vx = -Math.sin(yr), vy = 0, vz = Math.cos(yr);
      let aMin = Infinity, aMax = -Infinity, uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
      for (const p of tirePts) {
        const pa = p[0] * ax + p[1] * ay + p[2] * az;
        const pu = p[0] * ux + p[1] * uy + p[2] * uz;
        const pv = p[0] * vx + p[1] * vy + p[2] * vz;
        if (pa < aMin) aMin = pa; if (pa > aMax) aMax = pa;
        if (pu < uMin) uMin = pu; if (pu > uMax) uMax = pu;
        if (pv < vMin) vMin = pv; if (pv > vMax) vMax = pv;
      }
      const uc = 0.5 * (uMin + uMax), vc = 0.5 * (vMin + vMax), ac = 0.5 * (aMin + aMax);
      const NB = 36, secMaxR = new Float64Array(NB), secMinA = new Float64Array(NB).fill(Infinity), secMaxA = new Float64Array(NB).fill(-Infinity), secCnt = new Uint32Array(NB);
      for (const p of tirePts) {
        const pa = p[0] * ax + p[1] * ay + p[2] * az;
        const pu = p[0] * ux + p[1] * uy + p[2] * uz - uc;
        const pv = p[0] * vx + p[1] * vy + p[2] * vz - vc;
        const r = Math.hypot(pu, pv);
        let ang = Math.atan2(pv, pu); if (ang < 0) ang += Math.PI * 2;
        const b = Math.min(NB - 1, Math.floor((ang / (Math.PI * 2)) * NB));
        secCnt[b]++;
        if (r > secMaxR[b]) secMaxR[b] = r;
        if (pa < secMinA[b]) secMinA[b] = pa;
        if (pa > secMaxA[b]) secMaxA[b] = pa;
      }
      let rMean = 0, aMidMean = 0, valid = 0;
      for (let b = 0; b < NB; b++) if (secCnt[b]) { valid++; rMean += secMaxR[b]; aMidMean += 0.5 * (secMinA[b] + secMaxA[b]); }
      rMean /= valid || 1; aMidMean /= valid || 1;
      let rVar = 0, aVar = 0;
      for (let b = 0; b < NB; b++) if (secCnt[b]) { rVar += (secMaxR[b] - rMean) ** 2; aVar += (0.5 * (secMinA[b] + secMaxA[b]) - aMidMean) ** 2; }
      const wob = Math.sqrt(aVar / (valid || 1)) * 1000, run = Math.sqrt(rVar / (valid || 1)) * 1000, width = aMax - aMin;
      return { ax, ay, az, ux, uy, uz, vx, vy, vz, ac, uc, vc, wob, radius: 0.5 * (uMax - uMin), score: wob + run + width * 10 };
    };
    const atZero = evalAxis(0, 0);
    let best = { yaw: 0, camber: 0, res: atZero };
    for (let y = -35; y <= 35; y += 1) for (let c = -8; c <= 8; c += 0.5) {
      const res = evalAxis(y, c); if (res.score < best.res.score) best = { yaw: y, camber: c, res };
    }
    for (const step of [0.2, 0.04, 0.005, 0.001]) {
      const cy = best.yaw, cc = best.camber;
      for (let dy = -5; dy <= 5; dy++) for (let dc = -5; dc <= 5; dc++) {
        const res = evalAxis(cy + dy * step, cc + dc * step);
        if (res.score < best.res.score) best = { yaw: cy + dy * step, camber: cc + dc * step, res };
      }
    }
    wheelSteerYaw[wk] = best.yaw;

    if (Math.hypot(best.yaw, best.camber) > 1.0 && best.res.wob * 5 < atZero.wob) {
      const { ax, ay, az, ux, uy, uz, vx, vy, vz, ac, uc, vc, radius } = best.res;
      wheelMeta[wk] = { x: +wb0.cx.toFixed(4), y: +wb0.cy.toFixed(4), z: +wb0.cz.toFixed(4), radius: +radius.toFixed(4) };
      for (const [mId, list] of mp.entries()) {
        mp.set(mId, list.map((p) => {
          const positions = new Float32Array(p.positions.length);
          const normals = new Float32Array(p.normals.length);
          for (let i = 0; i < positions.length; i += 3) {
            const dx = p.positions[i] - wb0.cx, dy = p.positions[i + 1] - wb0.cy, dz = p.positions[i + 2] - wb0.cz;
            positions[i]     = dx * ax + dy * ay + dz * az - ac;
            positions[i + 1] = dx * ux + dy * uy + dz * uz - uc;
            positions[i + 2] = dx * vx + dy * vy + dz * vz - vc;
            const nx = p.normals[i], ny = p.normals[i + 1], nz = p.normals[i + 2];
            const rnx = nx * ax + ny * ay + nz * az, rny = nx * ux + ny * uy + nz * uz, rnz = nx * vx + ny * vy + nz * vz;
            const nl = Math.hypot(rnx, rny, rnz) || 1;
            normals[i] = rnx / nl; normals[i + 1] = rny / nl; normals[i + 2] = rnz / nl;
          }
          return { ...p, positions, normals };
        }));
      }
    } else {
      const radius = +((wb0.maxY - wb0.minY) * 0.5).toFixed(4);
      wheelMeta[wk] = { x: +wb0.cx.toFixed(4), y: +wb0.cy.toFixed(4), z: +wb0.cz.toFixed(4), radius };
      for (const [mId, list] of mp.entries()) {
        mp.set(mId, list.map((p) => shiftPrim(p, -wb0.cx, -wb0.cy, -wb0.cz)));
      }
    }
  }

  // Compensate kingpin scrub-radius shift when front wheels had baked steering yaw
  if (Math.abs(wheelSteerYaw.wheel_fl) > 1.0 && Math.abs(wheelSteerYaw.wheel_fr) > 1.0) {
    const yawRad = (0.5 * (Math.abs(wheelSteerYaw.wheel_fl) + Math.abs(wheelSteerYaw.wheel_fr)) * Math.PI) / 180;
    const zMid = +(0.5 * (wheelMeta.wheel_fl.z + wheelMeta.wheel_fr.z)).toFixed(4);
    const dScrub = Math.abs(wheelMeta.wheel_fl.z - wheelMeta.wheel_fr.z) / (2 * Math.max(Math.sin(yawRad), 1e-4));
    const xAbs = +(0.5 * (Math.abs(wheelMeta.wheel_fl.x) + Math.abs(wheelMeta.wheel_fr.x)) + dScrub * (1 - Math.cos(yawRad))).toFixed(4);
    wheelMeta.wheel_fl.x = xAbs;
    wheelMeta.wheel_fr.x = -xAbs;
    wheelMeta.wheel_fl.z = zMid;
    wheelMeta.wheel_fr.z = zMid;
  }

  const meshes = [];
  let totalTris = 0;
  for (const [partName, mp] of Object.entries(partBuckets)) {
    const prims = [];
    for (const [mId, list] of mp.entries()) {
      const merged = mergeList(list);
      if (merged.indices.length >= 3) {
        prims.push({ materialIdx: mId, data: merged });
        totalTris += merged.indices.length / 3;
      }
    }
    if (prims.length) meshes.push({ name: `${prefix}_${partName}`, prims });
  }

  console.log(`  + ${prefix.padEnd(16)}: ${Math.round(totalTris).toLocaleString().padStart(7)} tris | 4 wheels R=${wheelMeta.wheel_fl.radius}m | ${widthM.toFixed(2)}×${heightM.toFixed(2)}×${targetLen.toFixed(2)}m`);
  return {
    meshes,
    totalTris: Math.round(totalTris),
    bounds: { width: +widthM.toFixed(3), height: +heightM.toFixed(3), length: +targetLen.toFixed(3) },
    wheels: wheelMeta,
    hasGlass: partBuckets.glass.size > 0,
  };
}

function buildGLTFMaterials() {
  return MAT_SPEC.map((s) => ({
    name: s.name,
    pbrMetallicRoughness: {
      baseColorFactor: s.base,
      metallicFactor: s.met,
      roughnessFactor: s.rgh,
    },
    ...(s.blend ? { alphaMode: 'BLEND', doubleSided: true } : {}),
    ...(s.em ? {
      emissiveFactor: s.em,
      extensions: { KHR_materials_emissive_strength: { emissiveStrength: s.emStr } },
    } : {}),
  }));
}

function writeCleanGLB(outPath, { meshes, materials }) {
  // Compact & remap ONLY materials actually referenced by meshes (saves material slots in Nano3D's 128-mat UBO!)
  const usedSet = new Set();
  for (const m of meshes) for (const pr of m.prims) usedSet.add(pr.materialIdx);
  const oldToNew = new Map();
  const compactMats = [];
  for (const oldIdx of [...usedSet].sort((a, b) => a - b)) {
    oldToNew.set(oldIdx, compactMats.length);
    compactMats.push(materials[oldIdx]);
  }
  const remappedMeshes = meshes.map((m) => ({
    name: m.name,
    prims: m.prims.map((pr) => ({ ...pr, materialIdx: oldToNew.get(pr.materialIdx) })),
  }));

  const binChunks = [];
  let binOffset = 0;
  const bufferViews = [], accessors = [];
  const pushBuf = (typed, target) => {
    const raw = Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength);
    const pad = (4 - (binOffset & 3)) & 3;
    if (pad) { binChunks.push(Buffer.alloc(pad)); binOffset += pad; }
    const bvIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: raw.length, ...(target ? { target } : {}) });
    binChunks.push(raw);
    binOffset += raw.length;
    return bvIdx;
  };
  const pushAcc = (typed, compType, type, target, computeMinMax = false) => {
    const bv = pushBuf(typed, target);
    const compCnt = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : 3;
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

  const gltfMeshes = remappedMeshes.map((m) => ({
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
    asset: { version: '2.0', generator: 'Nano3D AAA Rigged Fleet Compiler' },
    extensionsUsed: ['KHR_materials_emissive_strength'],
    scene: 0, scenes: [{ nodes: gltfNodes.map((_, i) => i) }],
    nodes: gltfNodes, meshes: gltfMeshes, materials: compactMats,
    accessors, bufferViews, buffers: [{ byteLength: binOffset }],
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
  fs.writeFileSync(outPath, out);
  return out.length;
}

// ============================================================================
// Reusable Vehicle Recipes (Playable Garage + Spinning-Wheel NPC Traffic!)
// ============================================================================
const porscheRecipe = (prefix, paintMat, separateGlass) => ({
  prefix,
  file: path.join(SRC_DIR, 'porsche/scene.gltf'),
  rotY: 0,
  targetLen: 4.35,
  separateGlass,
  skipMat: (m) => /^material_0$|^coat$|wunderbaum|stickers/i.test(m),
  isWheel: (m) => /^930_(rim|tire)$/i.test(m),
  mapMat: (m) => {
    if (/^paint$/i.test(m)) return paintMat;
    if (/^glass$/i.test(m)) return separateGlass ? MAT.GLASS_OIT : MAT.GLASS;
    if (/^plate$/i.test(m)) return MAT.PLATE;
    if (/chromes|rim/i.test(m)) return MAT.CHROME;
    if (/tire/i.test(m)) return MAT.TIRE;
    if (/lights_refraction/i.test(m)) return MAT.HEADLIGHT;
    if (/930_lights$/i.test(m)) return 'SPLIT_LIGHTS';
    return MAT.TRIM;
  },
});

const bmwM4Recipe = (prefix, paintMat, separateGlass, withPoliceBar) => ({
  prefix,
  file: path.join(SRC_DIR, 'bmw_m4.glb'),
  rotY: 0,
  targetLen: 4.78,
  separateGlass,
  skipMat: (m) => /interior|dash|engine/i.test(m),
  isWheel: (m) => /m8rim/i.test(m),
  mapMat: (m) => {
    if (/zx1|body151|livery1/i.test(m)) return paintMat;
    if (/windows1/i.test(m)) return separateGlass ? MAT.GLASS_OIT : MAT.GLASS;
    if (/^Mesheslight51|led111/i.test(m)) return MAT.HEADLIGHT;
    if (/headlight51/i.test(m)) return 'SPLIT_LIGHTS';
    if (/redlight1|tail71/i.test(m)) return MAT.TAILLIGHT;
    if (/Caliper/i.test(m)) return MAT.CALIPER;
    if (/m8rim0011/i.test(m)) return MAT.TIRE;
    if (/m8rim1|chrome/i.test(m)) return MAT.RIM;
    return MAT.TRIM;
  },
  extraPrims: withPoliceBar ? ({ heightM }) => [
    { matId: MAT.TRIM,      data: makeBoxPrim( 0.00, heightM + 0.035, -0.08, 1.04, 0.045, 0.22) },
    { matId: MAT.POL_RED,   data: makeBoxPrim( 0.29, heightM + 0.090, -0.08, 0.43, 0.08,  0.18) },
    { matId: MAT.POL_BLUE,  data: makeBoxPrim(-0.29, heightM + 0.090, -0.08, 0.43, 0.08,  0.18) },
    { matId: MAT.HEADLIGHT, data: makeBoxPrim( 0.00, heightM + 0.090, -0.08, 0.14, 0.08,  0.18) },
  ] : null,
});

function main() {
  const materials = buildGLTFMaterials();

  // 1. Playable Garage Car #3: 1975 Porsche 911 (930) Turbo (Guards Red, 4 spinning/steering Fuchs wheels + OIT glass!)
  console.log('\n=== [1/3] Compiling Playable 1975 Porsche 911 (930) Turbo ===');
  const p911 = buildRiggedCar(porscheRecipe('porsche', MAT.PORSCHE_RED, true));
  const p911Glb = path.join(SRC_DIR, 'porsche_playable.glb');
  const p911N3d = path.join(OUT_DIR, 'porsche_911.n3d');
  const p911Src = writeCleanGLB(p911Glb, { meshes: p911.meshes, materials });
  const p911Rep = convertFile(p911Glb, p911N3d, { texSize: 512, quantBits: 12, lods: false, auditPsnr: false });
  console.log(`  -> porsche_911.n3d: ${p911Rep.total_kb} KB (0 tex layers!)`);

  // 2. Playable Garage Car #4: BMW M4 Competition (Isle of Man Emerald, 4 spinning/steering forged M8 wheels + OIT glass!)
  console.log('\n=== [2/3] Compiling Playable BMW M4 Competition ===');
  const bmwm4 = buildRiggedCar(bmwM4Recipe('bmwm4', MAT.BMW_EMERALD, true, false));
  const bmwGlb = path.join(SRC_DIR, 'bmwm4_playable.glb');
  const bmwN3d = path.join(OUT_DIR, 'bmw_m4.n3d');
  const bmwSrc = writeCleanGLB(bmwGlb, { meshes: bmwm4.meshes, materials });
  const bmwRep = convertFile(bmwGlb, bmwN3d, { texSize: 512, quantBits: 12, lods: false, auditPsnr: false });
  console.log(`  -> bmw_m4.n3d: ${bmwRep.total_kb} KB (0 tex layers!)`);

  if (process.argv.includes('--only-garage')) {
    console.log('\nDone (--only-garage compact materials)!');
    return;
  }

  // 3. 5-Car Spinning-Wheel NPC Traffic Fleet (`traffic_fleet.n3d` — ALL 5 with 4 spinning wheels & QEM Cluster-LODs!)
  console.log('\n=== [3/3] Compiling 5-Car Spinning-Wheel CC-BY-4.0 Traffic Fleet ===');
  const fleetBuilt = [
    // (a) Tesla Model 3 Taxi
    buildRiggedCar({
      prefix: 'traffic_taxi',
      file: path.join(SRC_DIR, 'tesla_m3.glb'),
      rotY: Math.PI,
      targetLen: 4.70,
      skipMat: (m) => /Carpet|Seat_Leather|LCDs|texture_Buttons|belt|suspensi|mirror_inside|light_night|movsteer|Putih|Plastic\.0|dvorright/i.test(m),
      isWheel: (m) => /^wheels\./i.test(m),
      mapMat: (m) => {
        if (/^primary|door_lf\.0/i.test(m)) return MAT.TAXI_YELLOW;
        if (/^glass/i.test(m)) return MAT.GLASS;
        if (/^platnomor/i.test(m)) return MAT.PLATE;
        if (/front_light|foglight|aluminium_light/i.test(m)) return MAT.HEADLIGHT;
        if (/rear_light|breaklight|tembus_red/i.test(m)) return MAT.TAILLIGHT;
        if (/wheels\.[23]/i.test(m)) return MAT.TIRE;
        if (/wheels\.[0146]|back_chrome|aluminium2|hub_/i.test(m)) return MAT.RIM;
        return MAT.TRIM;
      },
      extraPrims: ({ heightM }) => [
        { matId: MAT.TRIM,      data: makeBoxPrim(0, heightM + 0.025, 0.08, 0.54, 0.05, 0.20) },
        { matId: MAT.TAXI_SIGN, data: makeBoxPrim(0, heightM + 0.105, 0.08, 0.48, 0.11, 0.15) },
      ],
    }),

    // (b) Mercedes-Benz Maybach S 580
    buildRiggedCar({
      prefix: 'traffic_suv',
      file: path.join(SRC_DIR, 'maybach.glb'),
      rotY: Math.PI * 0.5,
      targetLen: 5.20,
      skipMat: (m) => /^Material\.00[45]$/.test(m),
      // Exact Maybach wheel nodes: Tires (Object_37/38), Chrome Rims (Object_29/34), Discs (Object_56/57), Hubs (Object_58/59)!
      isWheel: (_m, n) => /^Object_(29|34|37|38|56|57|58|59)$/.test(n),
      mapMat: (m) => {
        if (/Car_Paint/i.test(m)) return MAT.MAYBACH_DARK;
        if (/Glass/i.test(m)) return MAT.GLASS;
        if (/Car_chrome|Material_2125663093/i.test(m)) return MAT.CHROME;
        if (/Material_2125663076|Material_2125663081/i.test(m)) return MAT.HEADLIGHT;
        if (/Red_car_lights|Material\.001|Material_2125663089|Material_2125663074/i.test(m)) return MAT.TAILLIGHT;
        if (/Material_2125663092/i.test(m)) return MAT.RIM;
        if (/Car_plastic_dark/i.test(m)) return MAT.TIRE;
        return MAT.TRIM;
      },
    }),

    // (c) Toyota GR Supra
    buildRiggedCar({
      prefix: 'traffic_sports',
      file: path.join(SRC_DIR, 'supra.glb'),
      rotY: 0,
      targetLen: 4.45,
      skipMat: (m) => /plastic_int|fabric|seam|seatbelt|display_int|leather|interiorA|shade/i.test(m),
      // Exact Supra 4 wheel assemblies (Plane.074=FL, Plane.016=FR, Plane.018=RL, Plane.020=RR)!
      isWheel: (_m, n) => /^Plane\.0(74|16|18|20)_/.test(n),
      mapMat: (m) => {
        if (/carpaint|Color_A11/i.test(m)) return MAT.SUPRA_BLUE;
        if (/glass_clear\.002|reflectLed/i.test(m)) return MAT.HEADLIGHT;
        if (/glassRedIllum|glass_red|lightingRed/i.test(m)) return MAT.TAILLIGHT;
        if (/glass_dark|glass_clear/i.test(m)) return MAT.GLASS;
        if (/chrome|rimB/i.test(m)) return MAT.RIM;
        if (/rimDark/i.test(m)) return MAT.RIM_DARK;
        if (/tire/i.test(m)) return MAT.TIRE;
        if (/plasticBB/i.test(m)) return MAT.CALIPER;
        return MAT.TRIM;
      },
    }),

    // (d) 1975 Porsche 911 Turbo (Pearl Silver Traffic)
    buildRiggedCar(porscheRecipe('traffic_ev_suv', MAT.PORSCHE_SILV, false)),

    // (e) BMW M4 Competition Police Interceptor
    buildRiggedCar(bmwM4Recipe('traffic_police', MAT.POLICE_BLK, false, true)),
  ];

  const fleetMeshes = fleetBuilt.flatMap((c) => c.meshes);
  const fleetGlb = path.join(SRC_DIR, 'traffic_fleet_rigged.glb');
  const fleetN3d = path.join(OUT_DIR, 'traffic_fleet.n3d');
  const fleetSrc = writeCleanGLB(fleetGlb, { meshes: fleetMeshes, materials });
  console.log(`\nCompiling Rigged Traffic GLB (${(fleetSrc / 1024).toFixed(1)} KB) -> traffic_fleet.n3d (QEM Cluster-LODs)...`);
  const fleetRep = convertFile(fleetGlb, fleetN3d, { texSize: 512, quantBits: 12, lods: true, auditPsnr: false });
  console.log(`DONE! traffic_fleet.n3d: ${fleetRep.total_kb} KB | 25 meshes (5 bodies + 20 spinning wheels) | 0 tex layers!`);

  // 4. Update assets/cars-meta.json (4 Real Spinning-Wheel Garage Cars + 5 Spinning-Wheel NPC Traffic Specs!)
  const metaPath = path.join(OUT_DIR, 'cars-meta.json');
  const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
  const keepGarage = meta.cars.filter((c) => c.id === 'ferrari' || c.id === 'aventador');
  meta.cars = [
    ...keepGarage,
    {
      id: 'porsche',
      name: 'Porsche 911 (930) Turbo',
      n3d: './assets/porsche_911.n3d',
      sourceGlbKb: +(p911Src / 1024).toFixed(1),
      compiledN3dKb: p911Rep.total_kb,
      triangles: p911.totalTris,
      texLayers: 0,
      bounds: p911.bounds,
      wheels: p911.wheels,
      hasGlass: p911.hasGlass,
    },
    {
      id: 'bmwm4',
      name: 'BMW M4 Competition',
      n3d: './assets/bmw_m4.n3d',
      sourceGlbKb: +(bmwSrc / 1024).toFixed(1),
      compiledN3dKb: bmwRep.total_kb,
      triangles: bmwm4.totalTris,
      texLayers: 0,
      bounds: bmwm4.bounds,
      wheels: bmwm4.wheels,
      hasGlass: bmwm4.hasGlass,
    },
  ];
  const fleetPrefixes = ['traffic_taxi', 'traffic_suv', 'traffic_sports', 'traffic_ev_suv', 'traffic_police'];
  meta.trafficFleet = {
    n3d: './assets/traffic_fleet.n3d',
    compiledN3dKb: fleetRep.total_kb,
    names: fleetPrefixes,
    models: fleetPrefixes.map((prefix, idx) => ({
      prefix,
      wheels: fleetBuilt[idx].wheels,
    })),
  };
  fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2));
  console.log('\nUpdated assets/cars-meta.json with 4-car garage + 5 spinning-wheel NPC traffic specs!');
}

main();
