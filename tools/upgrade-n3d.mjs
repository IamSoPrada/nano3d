#!/usr/bin/env node
/**
 * AVIF-Lossless .n3d v1 Asset Upgrader (`npx nano3d-upgrade` / `tools/upgrade-n3d.mjs`).
 *
 * Rebuilds existing `.n3d` files directly from their un-simplified LOD0 geometry while keeping
 * embedded AVIF/WebP/PNG texture blobs byte-for-byte identical (0.00 dB texture generation loss):
 * - Preserves each mesh's exact `quantBits` (8..14) and `hasLods` (LOD0-only vs LOD0/1/2).
 * - Canonically separates front & back faces of `doubleSided: true` materials via manifold half-edge BFS
 *   so Half-Edge QEM LOD1 & LOD2 preserve 100% of open foliage/card silhouettes with 0 inverted normals.
 * - Recomputes glTF 2.0 / MikkTSpace-compliant tangents by default, or preserves stored tangents with `--keep-tangents`.
 * - Upgrades shared-skeleton legacy multi-skin animations and warns when source `.glb`/`.obj` re-conversion is required
 *   (e.g. pre-v1.1.1 ORM without occlusionTexture, discarded emissiveTexture, or disjoint multi-skin rigs).
 * - Writes a `<file>.bak` backup by default on in-place CLI runs (`--no-backup` to skip, or `-o <out.n3d>`).
 *   An earlier backup is never replaced: the next ones are `<file>.bak1`, `<file>.bak2`, ...
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { decodeN3D } from '../src/engine/format.js';
import { computeTangents } from '../src/converter/parse-gltf.mjs';
import { compileMesh } from '../src/converter/geom-pack.mjs';
import { serializeN3D } from '../src/converter/cli.mjs';
import { isMain } from '../src/converter/cli-entry.mjs';

function decodeOctNormal(pk) {
  const rx = pk & 255, ry = (pk >>> 8) & 255;
  let x = (rx >= 128 ? rx - 256 : rx) / 127;
  let y = (ry >= 128 ? ry - 256 : ry) / 127;
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0) {
    const ox = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1);
    y = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1);
    x = ox;
  }
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

function decodeCornerTangent(nx, ny, nz, pk) {
  const tb = (pk >>> 16) & 255;
  const angle = ((tb & 127) / 127) * Math.PI * 2;
  const handedness = (tb & 128) !== 0 ? -1 : 1;
  const sz = nz >= 0 ? 1 : -1;
  const a = -1 / (sz + nz);
  const b = nx * ny * a;
  const ca = Math.cos(angle), sa = Math.sin(angle);
  const tx = (1 + sz * nx * nx * a) * ca + b * sa;
  const ty = sz * b * ca + (sz + ny * ny * a) * sa;
  const tz = -sz * nx * ca - ny * sa;
  const tl = Math.hypot(tx, ty, tz) || 1;
  return [tx / tl, ty / tl, tz / tl, handedness];
}

/**
 * Extracts exact per-mesh `quantBits` directly from the raw decompressed `.n3d` stream
 * so re-quantizing LOD0 positions maps every physical vertex back to its exact integer grid slot.
 */
function readPerMeshQuantBits(n3dBuf) {
  const u = n3dBuf instanceof Uint8Array ? n3dBuf : new Uint8Array(n3dBuf);
  const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
  const flags = dv.getUint32(4, true);
  const bodyCompLen = dv.getUint32(8, true);
  const comp = u.subarray(16, 16 + bodyCompLen);
  const raw = (flags & 1) ? zlib.gunzipSync(comp) : comp;
  const rdv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);

  let o = 0;
  const u8 = () => raw[o++];
  const u16 = () => { const v = rdv.getUint16(o, true); o += 2; return v; };
  const u32 = () => { const v = rdv.getUint32(o, true); o += 4; return v; };
  const a4 = () => { o = (o + 3) & ~3; };

  const meshCount = u32();
  const matCount = u32();
  o = 32 + matCount * 52; // skip header (32B) + materials (52B each)

  const out = [];
  for (let m = 0; m < meshCount; m++) {
    o += 40; // bboxMin(12) + bboxMax(12) + uvMin(8) + uvMax(8)
    const physCount = u32(), cornerCount = u32(), _triCount = u32(), clusterCount = u32();
    const quantBits = u8(), predictor = u8(), mFlags = u8(); o += 1; // skinIdx
    const nameLen = u16(); o += nameLen; a4();
    out.push(quantBits);

    o += physCount * 2 * 3; // dx, dy, dz (Int16)
    if (predictor === 1) {
      o += physCount; a4();
      const refLen = u32();
      o += refLen * 4;
    }
    if (mFlags & 1) o += physCount * 8; // joints + weights
    a4();
    o += cornerCount * 4 + cornerCount * 3; a4(); // physIdxDelta + octNx + octNy + tanByte
    o += cornerCount * 4; a4(); // uvDeltaU + uvDeltaV

    for (let c = 0; c < clusterCount; c++) {
      const cTri = u16(); o += 2; // materialIdx
      o += 24 + 4; // aabb + cone
      const activeBones = u8();
      o += 3; // lodLevel + lodErrU16
      o += activeBones * 28;
      o += cTri * 3 * 4;
    }
  }
  return out;
}

/**
 * Extracts canonical single-sided LOD0 mesh from a decoded `.n3d` mesh:
 * - Keeps all non-doubleSided LOD0 triangles untouched.
 * - Pairs opposite-winding `doubleSided` twin triangles and runs manifold half-edge BFS orientation
 *   propagation so connected sheets stay 100% single-sided & manifold for QEM boundary protection.
 * - Recomputes MikkTSpace/glTF tangents.
 */
function reconstructCanonicalMesh(mesh, materials, keepTangents = false) {
  const lod0Clusters = mesh.clusters.filter((c) => c.lodLevel === 0);
  const hasLods = mesh.clusters.some((c) => c.lodLevel > 0);
  const cu = mesh.cornersU32;
  const cf = new Float32Array(cu.buffer, cu.byteOffset, cu.length);
  const pp = mesh.physPositions;
  const ps = mesh.physSkinPacked;
  const center = [
    (mesh.bboxMin[0] + mesh.bboxMax[0]) * 0.5,
    (mesh.bboxMin[1] + mesh.bboxMax[1]) * 0.5,
    (mesh.bboxMin[2] + mesh.bboxMax[2]) * 0.5,
  ];

  // Pre-decode corner normals once
  const cornerNormals = new Float32Array(mesh.cornerCount * 3);
  for (let c = 0; c < mesh.cornerCount; c++) {
    const [nx, ny, nz] = decodeOctNormal(cu[c * 4 + 1]);
    cornerNormals[c * 3] = nx; cornerNormals[c * 3 + 1] = ny; cornerNormals[c * 3 + 2] = nz;
  }

  const singleTris = [];
  const dsGroups = new Map();

  for (const cl of lod0Clusters) {
    const matIdx = cl.materialIdx;
    const isDS = !!materials[matIdx]?.doubleSided;
    for (let k = 0; k < cl.indices.length; k += 3) {
      const c0 = cl.indices[k], c1 = cl.indices[k + 1], c2 = cl.indices[k + 2];
      const p0 = cu[c0 * 4], p1 = cu[c1 * 4], p2 = cu[c2 * 4];
      if (!isDS) {
        singleTris.push({ matIdx, c0, c1, c2, p0, p1, p2 });
        continue;
      }
      let nx = cornerNormals[c0 * 3] + cornerNormals[c1 * 3] + cornerNormals[c2 * 3];
      let ny = cornerNormals[c0 * 3 + 1] + cornerNormals[c1 * 3 + 1] + cornerNormals[c2 * 3 + 1];
      let nz = cornerNormals[c0 * 3 + 2] + cornerNormals[c1 * 3 + 2] + cornerNormals[c2 * 3 + 2];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const cx = (pp[p0 * 4] + pp[p1 * 4] + pp[p2 * 4]) / 3;
      const cy = (pp[p0 * 4 + 1] + pp[p1 * 4 + 1] + pp[p2 * 4 + 1]) / 3;
      const cz = (pp[p0 * 4 + 2] + pp[p1 * 4 + 2] + pp[p2 * 4 + 2]) / 3;

      const sorted = [p0, p1, p2].sort((a, b) => a - b);
      const key = `${matIdx}:${sorted[0]},${sorted[1]},${sorted[2]}`;
      let g = dsGroups.get(key);
      if (!g) { g = []; dsGroups.set(key, g); }
      g.push({ matIdx, c0, c1, c2, p0, p1, p2, nx, ny, nz, cx, cy, cz });
    }
  }

  // Pair up opposite-winding twin triangles for doubleSided materials
  const pairs = [];
  const unpairedDs = [];
  const sameCyclicOrder = (a, b) =>
    (a.p0 === b.p0 && a.p1 === b.p1 && a.p2 === b.p2) ||
    (a.p0 === b.p1 && a.p1 === b.p2 && a.p2 === b.p0) ||
    (a.p0 === b.p2 && a.p1 === b.p0 && a.p2 === b.p1);

  for (const g of dsGroups.values()) {
    const used = new Uint8Array(g.length);
    for (let i = 0; i < g.length; i++) {
      if (used[i]) continue;
      let bestJ = -1, bestDot = 2;
      for (let j = i + 1; j < g.length; j++) {
        if (used[j] || sameCyclicOrder(g[i], g[j])) continue;
        const d = g[i].nx * g[j].nx + g[i].ny * g[j].ny + g[i].nz * g[j].nz;
        if (d < bestDot) { bestDot = d; bestJ = j; }
      }
      if (bestJ >= 0) {
        used[i] = 1; used[bestJ] = 1;
        pairs.push([g[i], g[bestJ]]);
      } else {
        used[i] = 1;
        unpairedDs.push(g[i]);
      }
    }
  }

  // Index directed half-edges (u -> v) across all paired doubleSided candidates (candId = pairIdx * 2 + side)
  const halfEdgeMap = new Map();
  const addHE = (u, v, candId) => {
    const k = `${u}:${v}`;
    let arr = halfEdgeMap.get(k);
    if (!arr) { arr = []; halfEdgeMap.set(k, arr); }
    arr.push(candId);
  };
  for (let pi = 0; pi < pairs.length; pi++) {
    for (let s = 0; s < 2; s++) {
      const t = pairs[pi][s], cid = pi * 2 + s;
      addHE(t.p0, t.p1, cid);
      addHE(t.p1, t.p2, cid);
      addHE(t.p2, t.p0, cid);
    }
  }

  // BFS manifold orientation propagation across shared anti-parallel half-edges
  const chosenSide = new Int8Array(pairs.length).fill(-1);
  const queue = [];
  for (let seed = 0; seed < pairs.length; seed++) {
    if (chosenSide[seed] >= 0) continue;
    const a = pairs[seed][0], b = pairs[seed][1];
    const scoreA = (a.cx - center[0]) * a.nx + (a.cy - center[1]) * a.ny + (a.cz - center[2]) * a.nz + a.ny * 0.25;
    const scoreB = (b.cx - center[0]) * b.nx + (b.cy - center[1]) * b.ny + (b.cz - center[2]) * b.nz + b.ny * 0.25;
    chosenSide[seed] = scoreA >= scoreB ? 0 : 1;
    queue.push(seed);

    while (queue.length > 0) {
      const cur = queue.shift();
      const side = chosenSide[cur];
      const t = pairs[cur][side];
      const edges = [[t.p0, t.p1], [t.p1, t.p2], [t.p2, t.p0]];
      for (let e = 0; e < 3; e++) {
        // Manifold neighbor on the SAME side traverses the shared edge in OPPOSITE direction (v -> u)!
        const oppList = halfEdgeMap.get(`${edges[e][1]}:${edges[e][0]}`);
        if (!oppList) continue;
        for (let k = 0; k < oppList.length; k++) {
          const cid = oppList[k];
          const nPair = cid >> 1, nSide = cid & 1;
          if (nPair === cur || chosenSide[nPair] >= 0) continue;
          const nt = pairs[nPair][nSide];
          if (t.matIdx !== nt.matIdx) continue;
          const nd = t.nx * nt.nx + t.ny * nt.ny + t.nz * nt.nz;
          if (nd > -0.35) {
            chosenSide[nPair] = nSide;
            queue.push(nPair);
          }
        }
      }
    }
  }

  const finalTris = [...singleTris, ...unpairedDs];
  for (let pi = 0; pi < pairs.length; pi++) finalTris.push(pairs[pi][chosenSide[pi]]);

  // Deduplicate corners into contiguous vertex buffers
  const cornerMap = new Map();
  const posArr = [], nrmArr = [], uvArr = [], tanArr = [], jntArr = [], wgtArr = [];
  const indices = new Uint32Array(finalTris.length * 3);
  const triMaterials = new Uint16Array(finalTris.length);

  const emitCorner = (ci) => {
    let idx = cornerMap.get(ci);
    if (idx !== undefined) return idx;
    idx = posArr.length / 3;
    cornerMap.set(ci, idx);
    const pi = cu[ci * 4];
    posArr.push(pp[pi * 4], pp[pi * 4 + 1], pp[pi * 4 + 2]);
    const nx = cornerNormals[ci * 3], ny = cornerNormals[ci * 3 + 1], nz = cornerNormals[ci * 3 + 2];
    nrmArr.push(nx, ny, nz);
    uvArr.push(cf[ci * 4 + 2], cf[ci * 4 + 3]);
    if (keepTangents) tanArr.push(...decodeCornerTangent(nx, ny, nz, cu[ci * 4 + 1]));
    if (mesh.isSkinned) {
      const jp = ps[pi * 2], wp = ps[pi * 2 + 1];
      jntArr.push(jp & 255, (jp >>> 8) & 255, (jp >>> 16) & 255, (jp >>> 24) & 255);
      wgtArr.push((wp & 255) / 255, ((wp >>> 8) & 255) / 255, ((wp >>> 16) & 255) / 255, ((wp >>> 24) & 255) / 255);
    }
    return idx;
  };

  for (let t = 0; t < finalTris.length; t++) {
    const tr = finalTris[t];
    indices[t * 3] = emitCorner(tr.c0);
    indices[t * 3 + 1] = emitCorner(tr.c1);
    indices[t * 3 + 2] = emitCorner(tr.c2);
    triMaterials[t] = tr.matIdx;
  }

  const positions = new Float32Array(posArr);
  const normals = new Float32Array(nrmArr);
  const uvs = new Float32Array(uvArr);
  const tangents = keepTangents ? new Float32Array(tanArr) : computeTangents(positions, normals, uvs, indices);

  return {
    hasLods,
    rawMesh: {
      name: mesh.name,
      positions,
      normals,
      uvs,
      tangents,
      joints: mesh.isSkinned ? new Uint8Array(jntArr) : null,
      weights: mesh.isSkinned ? new Float32Array(wgtArr) : null,
      indices,
      triMaterials,
      isSkinned: mesh.isSkinned,
      skinIdx: mesh.skinIdx,
    },
  };
}

/**
 * Detects and removes baked artist steering yaw / camber on `*_wheel_(fl|fr|rl|rr)` meshes
 * by minimizing 36-sector tire sidewall lateral wobble + outer tread radial runout + axial width.
 * Uses an exact right-handed SO(3) orthonormal basis (det = +1) so winding & outward rim faces stay intact.
 */
export function straightenWheelRawMesh(rawMesh) {
  if (rawMesh.isSkinned || !/wheel_(fl|fr|rl|rr)$/i.test(rawMesh.name)) return null;
  const { positions, normals, uvs, indices, triMaterials } = rawMesh;

  // Group vertex indices by material and select the outer tire material (largest Y diameter)
  const byMat = new Map();
  for (let t = 0; t < triMaterials.length; t++) {
    const mId = triMaterials[t];
    let s = byMat.get(mId);
    if (!s) { s = new Set(); byMat.set(mId, s); }
    s.add(indices[t * 3]);
    s.add(indices[t * 3 + 1]);
    s.add(indices[t * 3 + 2]);
  }
  let tirePts = null, bestSpanY = -1;
  for (const vSet of byMat.values()) {
    let mnY = Infinity, mxY = -Infinity;
    const pts = [];
    for (const vi of vSet) {
      const x = positions[vi * 3], y = positions[vi * 3 + 1], z = positions[vi * 3 + 2];
      if (y < mnY) mnY = y;
      if (y > mxY) mxY = y;
      pts.push([x, y, z]);
    }
    if (mxY - mnY > bestSpanY) { bestSpanY = mxY - mnY; tirePts = pts; }
  }
  if (!tirePts || tirePts.length < 24) return null;

  const evalAxis = (yawDeg, camberDeg) => {
    const yr = (yawDeg * Math.PI) / 180, cr = (camberDeg * Math.PI) / 180;
    const ax = Math.cos(cr) * Math.cos(yr), ay = Math.sin(cr), az = Math.cos(cr) * Math.sin(yr);
    const ux = -Math.sin(cr) * Math.cos(yr), uy = Math.cos(cr), uz = -Math.sin(cr) * Math.sin(yr);
    const vx = -Math.sin(yr), vy = 0, vz = Math.cos(yr);

    let aMin = Infinity, aMax = -Infinity, uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
    for (let i = 0; i < tirePts.length; i++) {
      const p = tirePts[i];
      const pa = p[0] * ax + p[1] * ay + p[2] * az;
      const pu = p[0] * ux + p[1] * uy + p[2] * uz;
      const pv = p[0] * vx + p[1] * vy + p[2] * vz;
      if (pa < aMin) aMin = pa; if (pa > aMax) aMax = pa;
      if (pu < uMin) uMin = pu; if (pu > uMax) uMax = pu;
      if (pv < vMin) vMin = pv; if (pv > vMax) vMax = pv;
    }
    const ac = 0.5 * (aMin + aMax), uc = 0.5 * (uMin + uMax), vc = 0.5 * (vMin + vMax);
    const NB = 36;
    const secMaxR = new Float64Array(NB);
    const secMinA = new Float64Array(NB).fill(Infinity);
    const secMaxA = new Float64Array(NB).fill(-Infinity);
    const secCnt = new Uint32Array(NB);
    for (let i = 0; i < tirePts.length; i++) {
      const p = tirePts[i];
      const pa = p[0] * ax + p[1] * ay + p[2] * az;
      const pu = p[0] * ux + p[1] * uy + p[2] * uz - uc;
      const pv = p[0] * vx + p[1] * vy + p[2] * vz - vc;
      const r = Math.hypot(pu, pv);
      let ang = Math.atan2(pv, pu);
      if (ang < 0) ang += Math.PI * 2;
      const b = Math.min(NB - 1, Math.floor((ang / (Math.PI * 2)) * NB));
      secCnt[b]++;
      if (r > secMaxR[b]) secMaxR[b] = r;
      if (pa < secMinA[b]) secMinA[b] = pa;
      if (pa > secMaxA[b]) secMaxA[b] = pa;
    }
    let rMean = 0, aMidMean = 0, valid = 0;
    for (let b = 0; b < NB; b++) {
      if (!secCnt[b]) continue;
      valid++;
      rMean += secMaxR[b];
      aMidMean += 0.5 * (secMinA[b] + secMaxA[b]);
    }
    rMean /= valid || 1;
    aMidMean /= valid || 1;
    let rVar = 0, aVar = 0;
    for (let b = 0; b < NB; b++) {
      if (!secCnt[b]) continue;
      rVar += (secMaxR[b] - rMean) ** 2;
      aVar += (0.5 * (secMinA[b] + secMaxA[b]) - aMidMean) ** 2;
    }
    const radialRunoutMm = Math.sqrt(rVar / (valid || 1)) * 1000;
    const lateralWobbleMm = Math.sqrt(aVar / (valid || 1)) * 1000;
    const width = aMax - aMin;
    return {
      ax, ay, az, ux, uy, uz, vx, vy, vz,
      ac, uc, vc, width,
      radius: 0.5 * (uMax - uMin),
      radialRunoutMm,
      lateralWobbleMm,
      score: lateralWobbleMm + radialRunoutMm + width * 10,
    };
  };

  const atZero = evalAxis(0, 0);
  let best = { yaw: 0, camber: 0, res: atZero };
  for (let y = -35; y <= 35; y += 1) {
    for (let c = -8; c <= 8; c += 0.5) {
      const res = evalAxis(y, c);
      if (res.score < best.res.score) best = { yaw: y, camber: c, res };
    }
  }
  for (const step of [0.2, 0.04, 0.005, 0.001]) {
    const cy = best.yaw, cc = best.camber;
    for (let dy = -5; dy <= 5; dy++) {
      for (let dc = -5; dc <= 5; dc++) {
        const y = cy + dy * step, c = cc + dc * step;
        const res = evalAxis(y, c);
        if (res.score < best.res.score) best = { yaw: y, camber: c, res };
      }
    }
  }

  // Only transform wheels with > 1.0 deg of baked steering/camber and >= 5x wobble reduction
  if (Math.hypot(best.yaw, best.camber) <= 1.0 || best.res.lateralWobbleMm * 5 >= atZero.lateralWobbleMm) {
    return null;
  }

  const { ax, ay, az, ux, uy, uz, vx, vy, vz, ac, uc, vc } = best.res;
  const vcTot = positions.length / 3;
  for (let i = 0; i < vcTot; i++) {
    const o = i * 3;
    const px = positions[o], py = positions[o + 1], pz = positions[o + 2];
    positions[o]     = px * ax + py * ay + pz * az - ac;
    positions[o + 1] = px * ux + py * uy + pz * uz - uc;
    positions[o + 2] = px * vx + py * vy + pz * vz - vc;

    const nx = normals[o], ny = normals[o + 1], nz = normals[o + 2];
    const rnx = nx * ax + ny * ay + nz * az;
    const rny = nx * ux + ny * uy + nz * uz;
    const rnz = nx * vx + ny * vy + nz * vz;
    const nl = Math.hypot(rnx, rny, rnz) || 1;
    normals[o] = rnx / nl; normals[o + 1] = rny / nl; normals[o + 2] = rnz / nl;
  }
  rawMesh.tangents = computeTangents(positions, normals, uvs, indices);

  return {
    name: rawMesh.name,
    yawDeg: +best.yaw.toFixed(3),
    camberDeg: +best.camber.toFixed(3),
    beforeWobbleMm: +atZero.lateralWobbleMm.toFixed(2),
    afterWobbleMm: +best.res.lateralWobbleMm.toFixed(3),
    afterRunoutMm: +best.res.radialRunoutMm.toFixed(3),
    widthM: +best.res.width.toFixed(4),
    radiusM: +best.res.radius.toFixed(4),
  };
}

/** Saves `buf` next to `filePath` without ever replacing an earlier backup: .bak, .bak1, .bak2, ... */
function writeBackup(filePath, buf) {
  for (let i = 0; ; i++) {
    const bak = `${filePath}.bak${i || ''}`;
    if (!fs.existsSync(bak)) {
      fs.writeFileSync(bak, buf, { flag: 'wx' });
      return bak;
    }
    if (fs.readFileSync(bak).equals(buf)) return bak;
  }
}

export async function upgradeN3DFile(filePath, outPath = filePath, { straightenWheels = false, keepTangents = false, backup = false } = {}) {
  const inBuf = fs.readFileSync(filePath);
  const perMeshQuant = readPerMeshQuantBits(inBuf);
  const dec = await decodeN3D(inBuf);
  const wheelFixes = [];
  const warnings = [];

  const isLegacyFile = !(dec.header.flags & 8);
  // Write out per skin what the engine plays for a file without explicit skin indices (see decodeN3D)
  const animations = dec.animations.map((an) => !an._legacySkin ? an : {
    name: an.name,
    duration: an.duration,
    channels: an.channels.flatMap((ch) => dec.skins.flatMap((sk, s) => (an._legacySkin[s] && ch.jointIdx < sk.jointCount ? [{ ...ch, skinIdx: s }] : []))),
  });
  const shared = dec.animations.find((an) => an._legacySkin)?._legacySkin;
  if (shared) {
    const s0 = dec.skins[0];
    const differ = dec.skins.some((sk, s) => shared[s]
      && (sk.jointCount !== s0.jointCount || sk.parents.some((p, i) => p !== s0.parents[i])));
    warnings.push(
      `Multi-skin asset (${dec.skins.length} skins${differ ? ' with different hierarchies' : ''}) does not say which skin a clip belongs to; ` +
      `every clip now drives skins ${shared.flatMap((v, i) => (v ? [i] : [])).join(', ')}. ` +
      'If only one of them should move, re-convert from the source .glb/.gltf with "npx nano3d-convert".',
    );
  }

  if (isLegacyFile && dec.materials.some((m) => m.ormTex >= 0)) {
    warnings.push(
      'Note: if the original source GLTF/GLB had metallicRoughnessTexture without occlusionTexture, or had an emissiveTexture discarded before v1.1.1, ' +
      're-convert from the source .glb/.gltf via "npx nano3d-convert" (original separate source maps are not stored inside .n3d).',
    );
  }

  const compiledMeshes = dec.meshes.map((m, idx) => {
    const quantBits = perMeshQuant[idx] || 12;
    const { hasLods, rawMesh } = reconstructCanonicalMesh(m, dec.materials, keepTangents);
    if (straightenWheels) {
      const fix = straightenWheelRawMesh(rawMesh);
      if (fix) wheelFixes.push(fix);
    }
    const skin = m.skinIdx >= 0 ? dec.skins[m.skinIdx] : null;
    return compileMesh(rawMesh, skin, {
      quantBits,
      lods: hasLods,
      materials: dec.materials,
    });
  });

  const { buffer, report } = serializeN3D({
    compiledMeshes,
    materials: dec.materials,
    textures: dec.textures,
    skins: dec.skins,
    animations,
    nodes: dec.nodes,
    warnings,
  });

  const backupPath = backup && path.resolve(outPath) === path.resolve(filePath) ? writeBackup(filePath, inBuf) : null;
  fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
  fs.writeFileSync(outPath, buffer);
  return {
    in_kb: +(inBuf.length / 1024).toFixed(2),
    out_kb: report.total_kb,
    meshes: report.meshes,
    textures: dec.textures.length,
    wheelFixes,
    warnings,
    backupPath,
  };
}

if (isMain(import.meta.url)) {
  const args = process.argv.slice(2);
  if (!args.length || args.includes('--help') || args.includes('-h')) {
    console.log('Usage: nano3d-upgrade [options] <file1.n3d> [file2.n3d ...]');
    console.log('Options:');
    console.log('  -o <output.n3d>       Write upgraded .n3d to a separate path (single input file)');
    console.log('  --keep-tangents       Preserve stored corner tangents instead of recomputing MikkTSpace tangents');
    console.log('  --no-backup           Overwrite in-place without a backup (default: <file>.n3d.bak, then .bak1, .bak2, ...)');
    console.log('  --straighten-wheels   Remove baked artist steering yaw/camber on *_wheel_(fl|fr|rl|rr) meshes');
    process.exit(args.length ? 0 : 1);
  }
  const straightenWheels = args.includes('--straighten-wheels');
  const keepTangents = args.includes('--keep-tangents');
  const noBackup = args.includes('--no-backup');
  let outOverride = null;
  const targets = [];
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '-o' && args[i + 1]) { outOverride = path.resolve(args[++i]); continue; }
    if (!args[i].startsWith('--')) targets.push(args[i]);
  }
  if (!targets.length) {
    console.error('Error: No input .n3d files specified.');
    process.exit(1);
  }
  if (outOverride && targets.length > 1) {
    console.error('Error: -o <output.n3d> can only be used with a single input .n3d file.');
    process.exit(1);
  }
  for (const fp of targets) {
    const abs = path.resolve(fp);
    const dst = outOverride || abs;
    const backup = !outOverride && !noBackup;
    const t0 = performance.now();
    const res = await upgradeN3DFile(abs, dst, { straightenWheels, keepTangents, backup });
    const ms = (performance.now() - t0).toFixed(0);
    console.log(`Upgraded ${path.basename(abs).padEnd(22)} | ${String(res.in_kb).padStart(8)} KB -> ${String(res.out_kb).padStart(8)} KB | ${res.meshes.length} meshes, ${res.textures} AVIF preserved (${ms} ms)${res.backupPath ? ` [backup: ${path.basename(res.backupPath)}]` : ''}`);
    for (const wf of res.wheelFixes) {
      console.log(`  [wheel-fix] ${wf.name}: un-steered yaw=${wf.yawDeg}°, camber=${wf.camberDeg}° | wobble ${wf.beforeWobbleMm}mm -> ${wf.afterWobbleMm}mm, runout ${wf.afterRunoutMm}mm (W=${wf.widthM}m, R=${wf.radiusM}m)`);
    }
    for (const w of res.warnings) {
      console.warn(`  [warn] ${w}`);
    }
  }
}
