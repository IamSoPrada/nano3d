/**
 * Production Geometry Compiler & Fidelity Auditor for Nano3D (.n3d v1).
 *
 * Implements:
 * - Global-Q12 / Q14 Deduplicated Physical Position Pool (0.000% seam cracks!)
 * - Spatial Vertex-Reuse Clusterizer (<= 128 tris/cluster)
 * - Auto-selected predictor: 1D Delta vs Edge-Parallelogram (picks smaller gzipped stream!)
 * - Signed 8-bit Octahedral Normals (P99 < 0.78 deg) + 1-byte ONB Tangent Frame
 * - High-Water-Mark (HWM) Index Encoding
 * - Exact Full-Active-Bone Convex AABB per skinned cluster (0.00% false-negative culling at any FK/IK angle!)
 * - Built-in Hausdorff, RMS, Normal P99, Crack, and Collapsed-Triangle Auditor
 */
import zlib from 'node:zlib';

const MAX_CLUSTER_TRIS = 128;

// Signed 8-bit octahedral normal encoding/decoding (matches WGSL decodeOctNormal bit-for-bit)
export function encodeOct8(nx, ny, nz) {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let ox = nx / l1, oy = ny / l1;
  if (nz < 0) {
    const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = tx; oy = ty;
  }
  return [
    Math.max(-127, Math.min(127, Math.round(ox * 127))),
    Math.max(-127, Math.min(127, Math.round(oy * 127))),
  ];
}

export function decodeOct8(qx, qy) {
  let x = qx / 127, y = qy / 127;
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0) {
    const ox = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1);
    const oy = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1);
    x = ox; y = oy;
  }
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

// Duff/Frisvad branchless ONB from unit normal (matches WGSL onbFromNormal bit-for-bit)
export function onbFromNormal(nx, ny, nz) {
  const s = nz >= 0 ? 1 : -1;
  const a = -1 / (s + nz);
  const b = nx * ny * a;
  const b1 = [1 + s * nx * nx * a, s * b, -s * nx];
  const b2 = [b, s + ny * ny * a, -ny];
  return [b1, b2];
}

export function encodeTangentByte(nx, ny, nz, tx, ty, tz, handed) {
  const [b1, b2] = onbFromNormal(nx, ny, nz);
  const c1 = tx * b1[0] + ty * b1[1] + tz * b1[2];
  const c2 = tx * b2[0] + ty * b2[1] + tz * b2[2];
  let ang = Math.atan2(c2, c1); // [-pi, pi]
  if (ang < 0) ang += Math.PI * 2;
  const q = Math.round((ang / (Math.PI * 2)) * 127) & 0x7f;
  const signBit = handed < 0 ? 0x80 : 0;
  return q | signBit;
}

/**
 * Compact Min-Heap for Half-Edge Garland-Heckbert QEM Simplification.
 */
class MinHeap {
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  push(item) {
    const a = this.a; a.push(item);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p].cost <= a[i].cost) break;
      const t = a[p]; a[p] = a[i]; a[i] = t; i = p;
    }
  }
  pop() {
    const a = this.a;
    const top = a[0];
    const last = a.pop();
    if (a.length > 0) {
      a[0] = last;
      let i = 0, n = a.length;
      while (true) {
        const l = i * 2 + 1, r = l + 1;
        let sm = i;
        if (l < n && a[l].cost < a[sm].cost) sm = l;
        if (r < n && a[r].cost < a[sm].cost) sm = r;
        if (sm === i) break;
        const t = a[i]; a[i] = a[sm]; a[sm] = t; i = sm;
      }
    }
    return top;
  }
}

/**
 * Half-Edge Garland-Heckbert QEM Mesh Simplifier (zero new vertices! Works on static & skinned meshes!).
 * Collapses edges onto existing vertices so LOD1/LOD2 share 100% of LOD0's physical & corner vertex pools.
 */
function simplifyHalfEdgeQEM(
  deqPhys, cornerPhysIdx, cornerUvQ, cornerOctNx, cornerOctNy, frontToBackCorner,
  inIndices, inTriMat, physCount, targetTris, diag,
) {
  const triCount = inIndices.length / 3;
  if (triCount <= targetTris) {
    return { indices: inIndices, triMaterials: inTriMat, geometricError: 0 };
  }

  // Per-physical-vertex symmetric 4x4 quadric (10 floats) + incident triangle area sum
  const Q = new Float64Array(physCount * 10);
  const areaSum = new Float64Array(physCount);
  const addPlane = (p, a, b, c, d, w) => {
    const o = p * 10;
    Q[o] += a * a * w; Q[o + 1] += a * b * w; Q[o + 2] += a * c * w; Q[o + 3] += a * d * w;
    Q[o + 4] += b * b * w; Q[o + 5] += b * c * w; Q[o + 6] += b * d * w;
    Q[o + 7] += c * c * w; Q[o + 8] += c * d * w; Q[o + 9] += d * d * w;
    areaSum[p] += w;
  };
  const evalQ = (u, v, px, py, pz) => {
    const ou = u * 10, ov = v * 10;
    const q0 = Q[ou] + Q[ov], q1 = Q[ou + 1] + Q[ov + 1], q2 = Q[ou + 2] + Q[ov + 2], q3 = Q[ou + 3] + Q[ov + 3];
    const q4 = Q[ou + 4] + Q[ov + 4], q5 = Q[ou + 5] + Q[ov + 5], q6 = Q[ou + 6] + Q[ov + 6];
    const q7 = Q[ou + 7] + Q[ov + 7], q8 = Q[ou + 8] + Q[ov + 8], q9 = Q[ou + 9] + Q[ov + 9];
    return Math.max(0,
      q0 * px * px + 2 * q1 * px * py + 2 * q2 * px * pz + 2 * q3 * px +
      q4 * py * py + 2 * q5 * py * pz + 2 * q6 * py +
      q7 * pz * pz + 2 * q8 * pz + q9,
    );
  };

  // Mutable working triangles (corner indices) & adjacency
  const tris = new Uint32Array(inIndices);
  const tAlive = new Uint8Array(triCount).fill(1);
  const p2t = Array.from({ length: physCount }, () => []);
  const physCorners = Array.from({ length: physCount }, () => []);
  const seenCorner = new Uint8Array(cornerPhysIdx.length);
  const edgeCounts = new Map();

  for (let t = 0; t < triCount; t++) {
    const c0 = tris[t * 3], c1 = tris[t * 3 + 1], c2 = tris[t * 3 + 2];
    const p0 = cornerPhysIdx[c0], p1 = cornerPhysIdx[c1], p2 = cornerPhysIdx[c2];
    if (p0 === p1 || p1 === p2 || p2 === p0) { tAlive[t] = 0; continue; }
    for (const c of [c0, c1, c2]) {
      if (!seenCorner[c]) { seenCorner[c] = 1; physCorners[cornerPhysIdx[c]].push(c); }
    }
    p2t[p0].push(t); p2t[p1].push(t); p2t[p2].push(t);

    const ax = deqPhys[p0 * 3], ay = deqPhys[p0 * 3 + 1], az = deqPhys[p0 * 3 + 2];
    const bx = deqPhys[p1 * 3], by = deqPhys[p1 * 3 + 1], bz = deqPhys[p1 * 3 + 2];
    const cx = deqPhys[p2 * 3], cy = deqPhys[p2 * 3 + 1], cz = deqPhys[p2 * 3 + 2];
    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      nx /= len; ny /= len; nz /= len;
      const d = -(nx * ax + ny * ay + nz * az);
      const area = len * 0.5;
      addPlane(p0, nx, ny, nz, d, area);
      addPlane(p1, nx, ny, nz, d, area);
      addPlane(p2, nx, ny, nz, d, area);
    }
    const mat = inTriMat[t];
    for (const [u, v] of [[p0, p1], [p1, p2], [p2, p0]]) {
      const a = Math.min(u, v), b = Math.max(u, v);
      const key = a * 4294967296 + b;
      const prev = edgeCounts.get(key);
      if (!prev) edgeCounts.set(key, { cnt: 1, mat, n: [nx, ny, nz], a, b });
      else { prev.cnt++; if (prev.mat !== mat) prev.seam = true; }
    }
  }

  // Strongly penalize open boundary & material-seam edges so silhouettes stay crisp!
  for (const e of edgeCounts.values()) {
    if (e.cnt === 1 || e.seam) {
      const ax = deqPhys[e.a * 3], ay = deqPhys[e.a * 3 + 1], az = deqPhys[e.a * 3 + 2];
      const bx = deqPhys[e.b * 3], by = deqPhys[e.b * 3 + 1], bz = deqPhys[e.b * 3 + 2];
      const ex = bx - ax, ey = by - ay, ez = bz - az;
      const elen = Math.hypot(ex, ey, ez);
      let bnx = ey * e.n[2] - ez * e.n[1], bny = ez * e.n[0] - ex * e.n[2], bnz = ex * e.n[1] - ey * e.n[0];
      const bl = Math.hypot(bnx, bny, bnz);
      if (bl > 1e-12) {
        bnx /= bl; bny /= bl; bnz /= bl;
        const bd = -(bnx * ax + bny * ay + bnz * az);
        const bw = elen * elen * 25.0;
        addPlane(e.a, bnx, bny, bnz, bd, bw);
        addPlane(e.b, bnx, bny, bnz, bd, bw);
      }
    }
  }

  const remap = new Uint32Array(physCount);
  for (let i = 0; i < physCount; i++) remap[i] = i;
  const ver = new Uint32Array(physCount);
  const find = (p) => { while (remap[p] !== p) { remap[p] = remap[remap[p]]; p = remap[p]; } return p; };

  const heap = new MinHeap();
  const pushEdge = (u, v) => {
    if (u === v) return;
    const cu = evalQ(u, v, deqPhys[u * 3], deqPhys[u * 3 + 1], deqPhys[u * 3 + 2]);
    const cv = evalQ(u, v, deqPhys[v * 3], deqPhys[v * 3 + 1], deqPhys[v * 3 + 2]);
    if (cv <= cu) heap.push({ src: u, dst: v, cost: cv, vs: ver[u], vd: ver[v] });
    else heap.push({ src: v, dst: u, cost: cu, vs: ver[v], vd: ver[u] });
  };
  for (const e of edgeCounts.values()) pushEdge(e.a, e.b);

  let liveTris = triCount;
  let maxErr = 0;
  const maxAllowedCost = (diag * 0.25) ** 2 * 100;

  while (liveTris > targetTris && heap.size > 0) {
    const item = heap.pop();
    const src = find(item.src), dst = find(item.dst);
    if (src === dst || ver[src] !== item.vs || ver[dst] !== item.vd) continue;
    if (item.cost > maxAllowedCost) break;

    const dx = deqPhys[dst * 3], dy = deqPhys[dst * 3 + 1], dz = deqPhys[dst * 3 + 2];

    // Check normal flip rejection on all live triangles incident to src
    let flipped = false;
    const srcTris = p2t[src];
    for (let k = 0; k < srcTris.length; k++) {
      const t = srcTris[k];
      if (!tAlive[t]) continue;
      const p0 = find(cornerPhysIdx[tris[t * 3]]);
      const p1 = find(cornerPhysIdx[tris[t * 3 + 1]]);
      const p2 = find(cornerPhysIdx[tris[t * 3 + 2]]);
      if (p0 === dst || p1 === dst || p2 === dst) continue; // will collapse cleanly
      const x0 = deqPhys[p0 * 3], y0 = deqPhys[p0 * 3 + 1], z0 = deqPhys[p0 * 3 + 2];
      const x1 = deqPhys[p1 * 3], y1 = deqPhys[p1 * 3 + 1], z1 = deqPhys[p1 * 3 + 2];
      const x2 = deqPhys[p2 * 3], y2 = deqPhys[p2 * 3 + 1], z2 = deqPhys[p2 * 3 + 2];
      const onx = (y1 - y0) * (z2 - z0) - (z1 - z0) * (y2 - y0);
      const ony = (z1 - z0) * (x2 - x0) - (x1 - x0) * (z2 - z0);
      const onz = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
      const nx0 = p0 === src ? dx : x0, ny0 = p0 === src ? dy : y0, nz0 = p0 === src ? dz : z0;
      const nx1 = p1 === src ? dx : x1, ny1 = p1 === src ? dy : y1, nz1 = p1 === src ? dz : z1;
      const nx2 = p2 === src ? dx : x2, ny2 = p2 === src ? dy : y2, nz2 = p2 === src ? dz : z2;
      const nnx = (ny1 - ny0) * (nz2 - nz0) - (nz1 - nz0) * (ny2 - ny0);
      const nny = (nz1 - nz0) * (nx2 - nx0) - (nx1 - nx0) * (nz2 - nz0);
      const nnz = (nx1 - nx0) * (ny2 - ny0) - (ny1 - ny0) * (nx2 - nx0);
      const ol = Math.hypot(onx, ony, onz), nl = Math.hypot(nnx, nny, nnz);
      if (nl < 1e-11 || (ol > 1e-11 && (onx * nnx + ony * nny + onz * nnz) / (ol * nl) < 0.25)) {
        flipped = true; break;
      }
    }
    if (flipped) continue;

    // Pick best matching destination corner for any src corner (normal alignment + UV proximity + doubleSided parity!)
    const dstCorners = physCorners[dst];
    if (dstCorners.length === 0) continue;
    const matchCorner = (cSrc) => {
      if (dstCorners.length === 1) return dstCorners[0];
      const u0 = cornerUvQ[cSrc * 2], v0 = cornerUvQ[cSrc * 2 + 1];
      const [snx, sny, snz] = decodeOct8(cornerOctNx[cSrc], cornerOctNy[cSrc]);
      const needBack = frontToBackCorner && frontToBackCorner[cSrc] >= 0;
      let bestC = dstCorners[0], bestD = Infinity;
      for (let i = 0; i < dstCorners.length; i++) {
        const cd = dstCorners[i];
        const [dnx, dny, dnz] = decodeOct8(cornerOctNx[cd], cornerOctNy[cd]);
        const ndot = snx * dnx + sny * dny + snz * dnz;
        const du = cornerUvQ[cd * 2] - u0, dv = cornerUvQ[cd * 2 + 1] - v0;
        const backMiss = (needBack && frontToBackCorner[cd] < 0) ? 67108864 : 0;
        const d2 = du * du + dv * dv + Math.max(0, 1 - ndot) * 16777216 + backMiss;
        if (d2 < bestD) { bestD = d2; bestC = cd; }
      }
      return bestC;
    };

    // Perform half-edge collapse src -> dst
    const errDist = Math.sqrt(item.cost / Math.max(areaSum[src] + areaSum[dst], 1e-8));
    if (errDist > maxErr) maxErr = errDist;

    remap[src] = dst;
    ver[dst]++;
    const os = src * 10, od = dst * 10;
    for (let j = 0; j < 10; j++) Q[od + j] += Q[os + j];
    areaSum[dst] += areaSum[src];

    const neighbors = new Set();
    for (let k = 0; k < srcTris.length; k++) {
      const t = srcTris[k];
      if (!tAlive[t]) continue;
      for (let slot = 0; slot < 3; slot++) {
        const c = tris[t * 3 + slot];
        if (find(cornerPhysIdx[c]) === dst && cornerPhysIdx[c] !== dst) {
          tris[t * 3 + slot] = matchCorner(c);
        }
      }
      const p0 = cornerPhysIdx[tris[t * 3]];
      const p1 = cornerPhysIdx[tris[t * 3 + 1]];
      const p2 = cornerPhysIdx[tris[t * 3 + 2]];
      if (p0 === p1 || p1 === p2 || p2 === p0) {
        tAlive[t] = 0;
        liveTris--;
      } else {
        p2t[dst].push(t);
        if (p0 !== dst) neighbors.add(p0);
        if (p1 !== dst) neighbors.add(p1);
        if (p2 !== dst) neighbors.add(p2);
      }
    }
    for (const nb of neighbors) pushEdge(dst, nb);
  }

  const outIdx = [];
  const outMat = [];
  for (let t = 0; t < triCount; t++) {
    if (!tAlive[t]) continue;
    const c0 = tris[t * 3], c1 = tris[t * 3 + 1], c2 = tris[t * 3 + 2];
    const p0 = cornerPhysIdx[c0], p1 = cornerPhysIdx[c1], p2 = cornerPhysIdx[c2];
    if (p0 === p1 || p1 === p2 || p2 === p0) continue;
    outIdx.push(c0, c1, c2);
    outMat.push(inTriMat[t]);
  }
  return {
    indices: new Uint32Array(outIdx),
    triMaterials: new Uint16Array(outMat),
    geometricError: Math.max(diag * 0.004, Math.min(diag * 0.35, maxErr)),
  };
}

function buildSpatialClusters(indices, triMaterials, cornerToPhys, physCount) {
  const triCount = indices.length / 3;
  // Group triangle indices by material
  const byMat = new Map();
  for (let t = 0; t < triCount; t++) {
    const m = triMaterials[t];
    if (!byMat.has(m)) byMat.set(m, []);
    byMat.get(m).push(t);
  }

  // Build physical-vertex -> triangles adjacency for fast vertex-reuse clustering
  const p2t = Array.from({ length: physCount }, () => []);
  for (let t = 0; t < triCount; t++) {
    const p0 = cornerToPhys[indices[t * 3]];
    const p1 = cornerToPhys[indices[t * 3 + 1]];
    const p2 = cornerToPhys[indices[t * 3 + 2]];
    p2t[p0].push(t); p2t[p1].push(t); p2t[p2].push(t);
  }

  const used = new Uint8Array(triCount);
  const clusters = [];

  for (const [matIdx, matTris] of byMat) {
    let cursor = 0;
    while (cursor < matTris.length) {
      while (cursor < matTris.length && used[matTris[cursor]]) cursor++;
      if (cursor >= matTris.length) break;

      const seed = matTris[cursor];
      used[seed] = 1;
      const clTris = [seed];
      const activePhys = new Set([
        cornerToPhys[indices[seed * 3]],
        cornerToPhys[indices[seed * 3 + 1]],
        cornerToPhys[indices[seed * 3 + 2]],
      ]);
      const frontier = new Set();
      const pushNeighbors = (p) => {
        for (const nt of p2t[p]) {
          if (!used[nt] && triMaterials[nt] === matIdx) frontier.add(nt);
        }
      };
      for (const p of activePhys) pushNeighbors(p);

      while (clTris.length < MAX_CLUSTER_TRIS) {
        if (frontier.size === 0) {
          // Pack nearby disconnected sub-parts of the same material so clusters stay densely filled (~128 tris)!
          while (cursor < matTris.length && used[matTris[cursor]]) cursor++;
          if (cursor >= matTris.length) break;
          const nextSeed = matTris[cursor];
          used[nextSeed] = 1;
          clTris.push(nextSeed);
          for (let k = 0; k < 3; k++) {
            const p = cornerToPhys[indices[nextSeed * 3 + k]];
            if (!activePhys.has(p)) { activePhys.add(p); pushNeighbors(p); }
          }
          continue;
        }
        // Pick triangle with highest shared physical vertices (maximizes vertex cache + spatial tightness)
        let bestT = -1, bestScore = -1;
        for (const ft of frontier) {
          const p0 = cornerToPhys[indices[ft * 3]];
          const p1 = cornerToPhys[indices[ft * 3 + 1]];
          const p2 = cornerToPhys[indices[ft * 3 + 2]];
          const sc = (activePhys.has(p0) ? 1 : 0) + (activePhys.has(p1) ? 1 : 0) + (activePhys.has(p2) ? 1 : 0);
          if (sc > bestScore) { bestScore = sc; bestT = ft; if (sc === 3) break; }
        }
        frontier.delete(bestT);
        if (used[bestT]) continue;
        used[bestT] = 1;
        clTris.push(bestT);
        for (let k = 0; k < 3; k++) {
          const p = cornerToPhys[indices[bestT * 3 + k]];
          if (!activePhys.has(p)) { activePhys.add(p); pushNeighbors(p); }
        }
      }

      clusters.push({ materialIdx: matIdx, tris: clTris });
    }
  }
  return clusters;
}

function encodeHWM(indices) {
  const out = new Int32Array(indices.length);
  let hwm = 0;
  for (let i = 0; i < indices.length; i++) {
    const idx = indices[i];
    out[i] = hwm - idx;
    if (idx >= hwm) hwm = idx + 1;
  }
  return out;
}

export function decodeHWM(encoded) {
  const out = new Uint32Array(encoded.length);
  let hwm = 0;
  for (let i = 0; i < encoded.length; i++) {
    const idx = hwm - encoded[i];
    out[i] = idx;
    if (idx >= hwm) hwm = idx + 1;
  }
  return out;
}

function encodePosDelta1D(qx, qy, qz) {
  const n = qx.length;
  const dx = new Int16Array(n), dy = new Int16Array(n), dz = new Int16Array(n);
  let px = 0, py = 0, pz = 0;
  for (let i = 0; i < n; i++) {
    dx[i] = qx[i] - px; dy[i] = qy[i] - py; dz[i] = qz[i] - pz;
    px = qx[i]; py = qy[i]; pz = qz[i];
  }
  return { dx, dy, dz };
}

function encodePosParallelogram(qx, qy, qz, triPhysIndices) {
  // Strictly causal topological parallelogram prediction: every vertex p is predicted
  // ONLY from already-decoded vertices (< p) forming an adjacent triangle (a, b, c) -> a + b - c!
  // Zero sequential decoder complexity: decoder executes the exact same 1-pass causal loop!
  const n = qx.length;
  const edgeToOpp = new Map();
  const predA = new Int32Array(n).fill(-1);
  const predB = new Int32Array(n).fill(-1);
  const predC = new Int32Array(n).fill(-1);

  const keyOf = (u, v) => (u < v ? `${u}_${v}` : `${v}_${u}`);
  for (let i = 0; i < triPhysIndices.length; i += 3) {
    const tri = [triPhysIndices[i], triPhysIndices[i + 1], triPhysIndices[i + 2]];
    for (let e = 0; e < 3; e++) {
      const a = tri[e], b = tri[(e + 1) % 3], c = tri[(e + 2) % 3];
      const k = keyOf(a, b);
      if (edgeToOpp.has(k)) {
        const opp = edgeToOpp.get(k);
        // If c is strictly greater than a, b, opp -> predict c = a + b - opp
        if (c > a && c > b && c > opp && predA[c] < 0) {
          predA[c] = a; predB[c] = b; predC[c] = opp;
        } else if (opp > a && opp > b && opp > c && predA[opp] < 0) {
          predA[opp] = a; predB[opp] = b; predC[opp] = c;
        }
      } else {
        edgeToOpp.set(k, c);
      }
    }
  }

  const dx = new Int16Array(n), dy = new Int16Array(n), dz = new Int16Array(n);
  const flags = new Uint8Array(n);
  const refOff = [];
  for (let i = 0; i < n; i++) {
    if (predA[i] >= 0) {
      flags[i] = 1;
      const a = predA[i], b = predB[i], c = predC[i];
      refOff.push(i - a, i - b, i - c);
      dx[i] = qx[i] - (qx[a] + qx[b] - qx[c]);
      dy[i] = qy[i] - (qy[a] + qy[b] - qy[c]);
      dz[i] = qz[i] - (qz[a] + qz[b] - qz[c]);
    } else {
      flags[i] = 0;
      const p = i > 0 ? i - 1 : -1;
      dx[i] = p >= 0 ? qx[i] - qx[p] : qx[i];
      dy[i] = p >= 0 ? qy[i] - qy[p] : qy[i];
      dz[i] = p >= 0 ? qz[i] - qz[p] : qz[i];
    }
  }
  return { dx, dy, dz, flags, refOff: new Uint32Array(refOff) };
}

export function compileMesh(mesh, skin, options = {}) {
  const quantBits = options.quantBits ?? 12;
  if (!Number.isInteger(quantBits) || quantBits < 8 || quantBits > 14) {
    throw new RangeError(
      `Invalid quantBits=${quantBits}: .n3d v1 Int16 delta/parallelogram streams require an integer in [8, 14].`
    );
  }
  const qMax = (1 << quantBits) - 1;
  const materials = options.materials || [];
  let { positions, normals, uvs, tangents, joints, weights, indices, triMaterials, isSkinned } = mesh;

  // Automatically emit flipped-winding backfaces for doubleSided materials (foliage cards, flags, glass)
  // so 100% of doubleSided geometry renders with backface culling enabled & ZERO extra pipeline switches!
  const frontTriCount = triMaterials.length;
  const flipMap = new Map();
  let hasDoubleSided = false;
  for (let t = 0; t < frontTriCount; t++) {
    if (materials[triMaterials[t]]?.doubleSided) { hasDoubleSided = true; break; }
  }
  if (hasDoubleSided) {
    const vCount = positions.length / 3;
    const extraVerts = [];
    const extraIdx = [];
    const extraMat = [];
    const getFlippedVert = (vi) => {
      let fv = flipMap.get(vi);
      if (fv !== undefined) return fv;
      fv = vCount + extraVerts.length;
      flipMap.set(vi, fv);
      extraVerts.push(vi);
      return fv;
    };
    for (let t = 0; t < frontTriCount; t++) {
      if (!materials[triMaterials[t]]?.doubleSided) continue;
      const a = getFlippedVert(indices[t * 3]);
      const b = getFlippedVert(indices[t * 3 + 1]);
      const c = getFlippedVert(indices[t * 3 + 2]);
      extraIdx.push(a, c, b);
      extraMat.push(triMaterials[t]);
    }
    const nv = vCount + extraVerts.length;
    const p2 = new Float32Array(nv * 3); p2.set(positions);
    const n2 = new Float32Array(nv * 3); n2.set(normals);
    const u2 = new Float32Array(nv * 2); u2.set(uvs);
    const t2 = new Float32Array(nv * 4); t2.set(tangents);
    const j2 = joints ? new Uint8Array(nv * 4) : null; if (j2) j2.set(joints);
    const w2 = weights ? new Float32Array(nv * 4) : null; if (w2) w2.set(weights);
    for (let i = 0; i < extraVerts.length; i++) {
      const s = extraVerts[i], d = vCount + i;
      p2[d * 3] = positions[s * 3]; p2[d * 3 + 1] = positions[s * 3 + 1]; p2[d * 3 + 2] = positions[s * 3 + 2];
      n2[d * 3] = -normals[s * 3]; n2[d * 3 + 1] = -normals[s * 3 + 1]; n2[d * 3 + 2] = -normals[s * 3 + 2];
      u2[d * 2] = uvs[s * 2]; u2[d * 2 + 1] = uvs[s * 2 + 1];
      t2[d * 4] = tangents[s * 4]; t2[d * 4 + 1] = tangents[s * 4 + 1]; t2[d * 4 + 2] = tangents[s * 4 + 2]; t2[d * 4 + 3] = -tangents[s * 4 + 3];
      if (j2 && w2) {
        for (let k = 0; k < 4; k++) { j2[d * 4 + k] = joints[s * 4 + k]; w2[d * 4 + k] = weights[s * 4 + k]; }
      }
    }
    const i2 = new Uint32Array(indices.length + extraIdx.length); i2.set(indices); i2.set(extraIdx, indices.length);
    const m2 = new Uint16Array(triMaterials.length + extraMat.length); m2.set(triMaterials); m2.set(extraMat, triMaterials.length);
    positions = p2; normals = n2; uvs = u2; tangents = t2; joints = j2; weights = w2; indices = i2; triMaterials = m2;
  }

  const origVertCount = positions.length / 3;
  const triCount = indices.length / 3;

  // 1. Compute global BBox & UV Box
  const bboxMin = [Infinity, Infinity, Infinity];
  const bboxMax = [-Infinity, -Infinity, -Infinity];
  const uvMin = [Infinity, Infinity];
  const uvMax = [-Infinity, -Infinity];

  for (let i = 0; i < origVertCount; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    if (x < bboxMin[0]) bboxMin[0] = x; if (x > bboxMax[0]) bboxMax[0] = x;
    if (y < bboxMin[1]) bboxMin[1] = y; if (y > bboxMax[1]) bboxMax[1] = y;
    if (z < bboxMin[2]) bboxMin[2] = z; if (z > bboxMax[2]) bboxMax[2] = z;
    const u = uvs[i * 2], v = uvs[i * 2 + 1];
    if (u < uvMin[0]) uvMin[0] = u; if (u > uvMax[0]) uvMax[0] = u;
    if (v < uvMin[1]) uvMin[1] = v; if (v > uvMax[1]) uvMax[1] = v;
  }
  const extent = [
    Math.max(1e-6, bboxMax[0] - bboxMin[0]),
    Math.max(1e-6, bboxMax[1] - bboxMin[1]),
    Math.max(1e-6, bboxMax[2] - bboxMin[2]),
  ];
  const uvExt = [Math.max(1e-6, uvMax[0] - uvMin[0]), Math.max(1e-6, uvMax[1] - uvMin[1])];

  // 2. Global-Q12/Q14 Deduplicated Physical Position Pool (guarantees 0.000% seam cracks!)
  const physKeyMap = new Map();
  const rawPhysQ = []; // [qx, qy, qz]
  const rawPhysSkin = []; // [j0..3, w0..3]
  const origToRawPhys = new Uint32Array(origVertCount);

  for (let i = 0; i < origVertCount; i++) {
    const qx = Math.max(0, Math.min(qMax, Math.round(((positions[i * 3] - bboxMin[0]) / extent[0]) * qMax)));
    const qy = Math.max(0, Math.min(qMax, Math.round(((positions[i * 3 + 1] - bboxMin[1]) / extent[1]) * qMax)));
    const qz = Math.max(0, Math.min(qMax, Math.round(((positions[i * 3 + 2] - bboxMin[2]) / extent[2]) * qMax)));

    let key = `${qx}_${qy}_${qz}`;
    let jb = [0, 0, 0, 0], wb = [255, 0, 0, 0];
    if (isSkinned && joints && weights) {
      const wsum = (weights[i * 4] + weights[i * 4 + 1] + weights[i * 4 + 2] + weights[i * 4 + 3]) || 1;
      jb = [joints[i * 4], joints[i * 4 + 1], joints[i * 4 + 2], joints[i * 4 + 3]];
      wb = [0, 1, 2, 3].map((k) => Math.round((weights[i * 4 + k] / wsum) * 255));
      // The bytes must add up to exactly 255: a sum of 256 scales the vertex by 0.4%, which opens cracks in the skin
      wb[wb.indexOf(Math.max(...wb))] += 255 - wb[0] - wb[1] - wb[2] - wb[3];
      key += `|${jb[0]},${jb[1]},${jb[2]},${jb[3]}:${wb[0]},${wb[1]},${wb[2]}`;
    }
    let pid = physKeyMap.get(key);
    if (pid === undefined) {
      pid = rawPhysQ.length / 3;
      physKeyMap.set(key, pid);
      rawPhysQ.push(qx, qy, qz);
      if (isSkinned) rawPhysSkin.push(...jb, ...wb);
    }
    origToRawPhys[i] = pid;
  }
  const rawPhysCount = rawPhysQ.length / 3;

  // 3. Spatial Vertex-Reuse Clustering (<= 128 tris/cluster)
  const rawClusters = buildSpatialClusters(indices, triMaterials, origToRawPhys, rawPhysCount);

  // 4. Reorder physical positions & corners in cluster traversal order (maximizes delta/HWM & cache locality!)
  const oldToNewPhys = new Int32Array(rawPhysCount).fill(-1);
  const oldToNewCorner = new Int32Array(origVertCount).fill(-1);
  const physOrder = [];
  const cornerOrder = [];

  for (const cl of rawClusters) {
    for (const t of cl.tris) {
      for (let k = 0; k < 3; k++) {
        const oldC = indices[t * 3 + k];
        const oldP = origToRawPhys[oldC];
        if (oldToNewPhys[oldP] < 0) { oldToNewPhys[oldP] = physOrder.length; physOrder.push(oldP); }
        if (oldToNewCorner[oldC] < 0) { oldToNewCorner[oldC] = cornerOrder.length; cornerOrder.push(oldC); }
      }
    }
  }

  const physCount = physOrder.length;
  const cornerCount = cornerOrder.length;
  const qx = new Uint16Array(physCount);
  const qy = new Uint16Array(physCount);
  const qz = new Uint16Array(physCount);
  const physJoints = isSkinned ? new Uint8Array(physCount * 4) : null;
  const physWeights = isSkinned ? new Uint8Array(physCount * 4) : null;

  for (let np = 0; np < physCount; np++) {
    const op = physOrder[np];
    qx[np] = rawPhysQ[op * 3];
    qy[np] = rawPhysQ[op * 3 + 1];
    qz[np] = rawPhysQ[op * 3 + 2];
    if (isSkinned) {
      for (let k = 0; k < 4; k++) {
        physJoints[np * 4 + k] = rawPhysSkin[op * 8 + k];
        physWeights[np * 4 + k] = rawPhysSkin[op * 8 + 4 + k];
      }
    }
  }

  // Dequantized world/local physical positions for cluster bounds & fidelity audit
  const deqPhys = new Float32Array(physCount * 3);
  for (let np = 0; np < physCount; np++) {
    deqPhys[np * 3] = bboxMin[0] + (qx[np] / qMax) * extent[0];
    deqPhys[np * 3 + 1] = bboxMin[1] + (qy[np] / qMax) * extent[1];
    deqPhys[np * 3 + 2] = bboxMin[2] + (qz[np] / qMax) * extent[2];
  }

  // Corner streams
  const cornerPhysIdx = new Uint32Array(cornerCount);
  const octNx = new Int8Array(cornerCount);
  const octNy = new Int8Array(cornerCount);
  const tanByte = new Uint8Array(cornerCount);
  const uvQ = new Uint16Array(cornerCount * 2);

  for (let nc = 0; nc < cornerCount; nc++) {
    const oc = cornerOrder[nc];
    cornerPhysIdx[nc] = oldToNewPhys[origToRawPhys[oc]];
    const nx = normals[oc * 3], ny = normals[oc * 3 + 1], nz = normals[oc * 3 + 2];
    const [ox, oy] = encodeOct8(nx, ny, nz);
    octNx[nc] = ox; octNy[nc] = oy;
    const [dnx, dny, dnz] = decodeOct8(ox, oy);
    tanByte[nc] = encodeTangentByte(dnx, dny, dnz, tangents[oc * 4], tangents[oc * 4 + 1], tangents[oc * 4 + 2], tangents[oc * 4 + 3]);
    uvQ[nc * 2] = Math.max(0, Math.min(4095, Math.round(((uvs[oc * 2] - uvMin[0]) / uvExt[0]) * 4095)));
    uvQ[nc * 2 + 1] = Math.max(0, Math.min(4095, Math.round(((uvs[oc * 2 + 1] - uvMin[1]) / uvExt[1]) * 4095)));
  }

  // Build compiled clusters (bounds, normal cones, exact active-bone local AABBs, HWM indices)
  const compiledClusters = [];
  const diag = Math.hypot(extent[0], extent[1], extent[2]) || 1;
  const allTriPhys = new Uint32Array(triCount * 3);
  let globalTriPos = 0;

  const compileClusterList = (clList, srcIndices, lodLevel, lodErrFrac, recordPhys = false) => {
    for (const cl of clList) {
      const clCornerIdx = new Uint32Array(cl.tris.length * 3);
      const aabbMin = [Infinity, Infinity, Infinity];
      const aabbMax = [-Infinity, -Infinity, -Infinity];
      let avgNx = 0, avgNy = 0, avgNz = 0;
      const faceNormals = [];
      const boneBounds = new Map();

      for (let ti = 0; ti < cl.tris.length; ti++) {
        const t = cl.tris[ti];
        const c0 = recordPhys ? oldToNewCorner[srcIndices[t * 3]] : srcIndices[t * 3];
        const c1 = recordPhys ? oldToNewCorner[srcIndices[t * 3 + 1]] : srcIndices[t * 3 + 1];
        const c2 = recordPhys ? oldToNewCorner[srcIndices[t * 3 + 2]] : srcIndices[t * 3 + 2];
        clCornerIdx[ti * 3] = c0;
        clCornerIdx[ti * 3 + 1] = c1;
        clCornerIdx[ti * 3 + 2] = c2;

        const p0 = cornerPhysIdx[c0], p1 = cornerPhysIdx[c1], p2 = cornerPhysIdx[c2];
        if (recordPhys) {
          allTriPhys[globalTriPos++] = p0;
          allTriPhys[globalTriPos++] = p1;
          allTriPhys[globalTriPos++] = p2;
        }

        const ax = deqPhys[p0 * 3], ay = deqPhys[p0 * 3 + 1], az = deqPhys[p0 * 3 + 2];
        const bx = deqPhys[p1 * 3], by = deqPhys[p1 * 3 + 1], bz = deqPhys[p1 * 3 + 2];
        const cx = deqPhys[p2 * 3], cy = deqPhys[p2 * 3 + 1], cz = deqPhys[p2 * 3 + 2];

        for (const p of [p0, p1, p2]) {
          const px = deqPhys[p * 3], py = deqPhys[p * 3 + 1], pz = deqPhys[p * 3 + 2];
          if (px < aabbMin[0]) aabbMin[0] = px; if (px > aabbMax[0]) aabbMax[0] = px;
          if (py < aabbMin[1]) aabbMin[1] = py; if (py > aabbMax[1]) aabbMax[1] = py;
          if (pz < aabbMin[2]) aabbMin[2] = pz; if (pz > aabbMax[2]) aabbMax[2] = pz;

          if (isSkinned && skin) {
            for (let k = 0; k < 4; k++) {
              const w = physWeights[p * 4 + k];
              if (w === 0) continue;
              const b = physJoints[p * 4 + k];
              let bb = boneBounds.get(b);
              if (!bb) {
                bb = { boneIdx: b, min: [px, py, pz], max: [px, py, pz], weightSum: 0 };
                boneBounds.set(b, bb);
              } else {
                if (px < bb.min[0]) bb.min[0] = px; if (px > bb.max[0]) bb.max[0] = px;
                if (py < bb.min[1]) bb.min[1] = py; if (py > bb.max[1]) bb.max[1] = py;
                if (pz < bb.min[2]) bb.min[2] = pz; if (pz > bb.max[2]) bb.max[2] = pz;
              }
              bb.weightSum += w;
            }
          }
        }

        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        let fnx = e1y * e2z - e1z * e2y, fny = e1z * e2x - e1x * e2z, fnz = e1x * e2y - e1y * e2x;
        const fl = Math.hypot(fnx, fny, fnz);
        if (fl > 1e-9) {
          fnx /= fl; fny /= fl; fnz /= fl;
          avgNx += fnx; avgNy += fny; avgNz += fnz;
          faceNormals.push([fnx, fny, fnz]);
        }
      }

      let coneAxis = [0, 0, 0], coneCutoff = 127;
      const al = Math.hypot(avgNx, avgNy, avgNz);
      if (!isSkinned && al > 1e-6 && faceNormals.length > 0) {
        const ax = avgNx / al, ay = avgNy / al, az = avgNz / al;
        let minDot = 1.0;
        for (const [fnx, fny, fnz] of faceNormals) {
          const d = fnx * ax + fny * ay + fnz * az;
          if (d < minDot) minDot = d;
        }
        if (minDot > 0.1) {
          const sinHalf = Math.sqrt(Math.max(0, 1 - minDot * minDot));
          const cutoff = sinHalf + 0.02;
          if (cutoff < 0.98) {
            coneAxis = [Math.round(ax * 127), Math.round(ay * 127), Math.round(az * 127)];
            coneCutoff = Math.min(126, Math.round(cutoff * 127));
          }
        }
      }

      // Keep ALL active bones influencing this cluster (up to u8 format ceiling 255) for exact convex AABB culling!
      const activeBones = [...boneBounds.values()].sort((a, b) => b.weightSum - a.weightSum).slice(0, 255);
      compiledClusters.push({
        triCount: cl.tris.length,
        materialIdx: cl.materialIdx,
        lodLevel,
        lodErrFrac,
        aabbMin,
        aabbMax,
        coneAxis,
        coneCutoff,
        activeBones,
        hwmIndices: encodeHWM(clCornerIdx),
        rawCornerIndices: clCornerIdx,
      });
    }
  };

  // LOD 0 (full detail)
  compileClusterList(rawClusters, indices, 0, 0.0, true);

  // Map each front corner to its dedicated flipped-normal backface corner (for double-sided LOD preservation)
  let frontToBackCorner = null;
  let physBackFallback = null;
  if (hasDoubleSided) {
    frontToBackCorner = new Int32Array(cornerCount).fill(-1);
    physBackFallback = new Int32Array(physCount).fill(-1);
    for (const [origF, origB] of flipMap) {
      const nf = oldToNewCorner[origF], nb = oldToNewCorner[origB];
      if (nf >= 0 && nb >= 0) {
        frontToBackCorner[nf] = nb;
        physBackFallback[cornerPhysIdx[nb]] = nb;
      }
    }
  }
  const expandDoubleSidedLod = (frontIdx, frontMat) => {
    if (!hasDoubleSided) return { indices: frontIdx, triMaterials: frontMat };
    const fCount = frontMat.length;
    let dsCount = 0;
    for (let t = 0; t < fCount; t++) if (materials[frontMat[t]]?.doubleSided) dsCount++;
    if (dsCount === 0) return { indices: frontIdx, triMaterials: frontMat };
    const outIdx = new Uint32Array((fCount + dsCount) * 3);
    const outMat = new Uint16Array(fCount + dsCount);
    outIdx.set(frontIdx);
    outMat.set(frontMat);
    let cursor = fCount;
    const toBack = (c) => {
      const b = frontToBackCorner[c];
      if (b >= 0) return b;
      const pb = physBackFallback[cornerPhysIdx[c]];
      return pb >= 0 ? pb : c;
    };
    for (let t = 0; t < fCount; t++) {
      if (!materials[frontMat[t]]?.doubleSided) continue;
      const a = toBack(frontIdx[t * 3]);
      const b = toBack(frontIdx[t * 3 + 1]);
      const c = toBack(frontIdx[t * 3 + 2]);
      outIdx[cursor * 3] = a;
      outIdx[cursor * 3 + 1] = c;
      outIdx[cursor * 3 + 2] = b;
      outMat[cursor] = frontMat[t];
      cursor++;
    }
    return { indices: outIdx, triMaterials: outMat };
  };

  // Automatic AOT Cluster-LOD (Nanite-lite Half-Edge QEM: runs on single-sided front topology so open boundaries
  // keep their 25x silhouette quadrics, then mirrors exact -N backfaces for doubleSided materials!)
  const lodTriCounts = [triCount];
  const lodErrorsPctDiag = [0];
  if (options.lods !== false && triCount >= 180) {
    const lod0FrontIdx = new Uint32Array(frontTriCount * 3);
    for (let i = 0; i < frontTriCount * 3; i++) lod0FrontIdx[i] = oldToNewCorner[indices[i]];
    const lod0FrontMat = triMaterials.subarray(0, frontTriCount);
    const minT1 = hasDoubleSided ? 32 : 64;
    const minT2 = hasDoubleSided ? 12 : 24;
    const lod1Front = simplifyHalfEdgeQEM(
      deqPhys, cornerPhysIdx, uvQ, octNx, octNy, frontToBackCorner,
      lod0FrontIdx, lod0FrontMat, physCount, Math.max(minT1, Math.round(frontTriCount * 0.45)), diag,
    );
    const lod1 = expandDoubleSidedLod(lod1Front.indices, lod1Front.triMaterials);
    if (lod1.indices.length / 3 < triCount * 0.85 && lod1.indices.length >= 36) {
      const err1Frac = Math.min(0.99, Math.max(0.012, lod1Front.geometricError / diag));
      const c1 = buildSpatialClusters(lod1.indices, lod1.triMaterials, cornerPhysIdx, physCount);
      compileClusterList(c1, lod1.indices, 1, err1Frac, false);
      lodTriCounts.push(lod1.indices.length / 3);
      lodErrorsPctDiag.push(+((lod1Front.geometricError / diag) * 100).toFixed(4));

      const lod2Front = simplifyHalfEdgeQEM(
        deqPhys, cornerPhysIdx, uvQ, octNx, octNy, frontToBackCorner,
        lod1Front.indices, lod1Front.triMaterials, physCount, Math.max(minT2, Math.round(frontTriCount * 0.18)), diag,
      );
      const lod2 = expandDoubleSidedLod(lod2Front.indices, lod2Front.triMaterials);
      if (lod2.indices.length / 3 < lod1.indices.length / 3 * 0.8 && lod2.indices.length >= 24) {
        const err2Frac = Math.min(0.99, Math.max(err1Frac * 2.2, lod2Front.geometricError / diag));
        const c2 = buildSpatialClusters(lod2.indices, lod2.triMaterials, cornerPhysIdx, physCount);
        compileClusterList(c2, lod2.indices, 2, err2Frac, false);
        lodTriCounts.push(lod2.indices.length / 3);
        lodErrorsPctDiag.push(+((lod2Front.geometricError / diag) * 100).toFixed(4));
      }
    }
  }

  // 5. Auto-select position predictor: compare gzip size of 1D-Delta vs Causal Parallelogram!
  const d1 = encodePosDelta1D(qx, qy, qz);
  const d1Size = zlib.gzipSync(Buffer.concat([Buffer.from(d1.dx.buffer), Buffer.from(d1.dy.buffer), Buffer.from(d1.dz.buffer)]), { level: 6 }).length;

  const para = encodePosParallelogram(qx, qy, qz, allTriPhys);
  const paraSize = zlib.gzipSync(Buffer.concat([
    Buffer.from(para.dx.buffer), Buffer.from(para.dy.buffer), Buffer.from(para.dz.buffer),
    Buffer.from(para.flags.buffer), Buffer.from(para.refOff.buffer),
  ]), { level: 6 }).length;

  const usePara = paraSize + 32 < d1Size;

  // Delta-encode corner physIdx & UVs
  const physIdxDelta = new Int32Array(cornerCount);
  const uvDeltaU = new Int16Array(cornerCount);
  const uvDeltaV = new Int16Array(cornerCount);
  let prevP = 0, prevU = 0, prevV = 0;
  for (let i = 0; i < cornerCount; i++) {
    physIdxDelta[i] = cornerPhysIdx[i] - prevP; prevP = cornerPhysIdx[i];
    const u = uvQ[i * 2], v = uvQ[i * 2 + 1];
    uvDeltaU[i] = u - prevU; prevU = u;
    uvDeltaV[i] = v - prevV; prevV = v;
  }

  // 6. Real fidelity audit (LOD0 quant Hausdorff/RMS, P99 normal, MEASURED seam cracks across shared positions, per-LOD error, collapsed tris)
  let sumSqPos = 0, maxPosErr = 0;
  const normalErrs = [];
  const seamGroups = new Map();
  for (let nc = 0; nc < cornerCount; nc++) {
    const oc = cornerOrder[nc];
    const np = cornerPhysIdx[nc];
    const ox = positions[oc * 3], oy = positions[oc * 3 + 1], oz = positions[oc * 3 + 2];
    const dxp = deqPhys[np * 3], dyp = deqPhys[np * 3 + 1], dzp = deqPhys[np * 3 + 2];
    const err = Math.hypot(dxp - ox, dyp - oy, dzp - oz);
    sumSqPos += err * err;
    if (err > maxPosErr) maxPosErr = err;

    // Group corners that originally coincided in 3D space (UV/normal/material seams) to measure real post-compile gap
    const skey = `${ox}_${oy}_${oz}`;
    const first = seamGroups.get(skey);
    if (!first) seamGroups.set(skey, [dxp, dyp, dzp, 0]);
    else {
      const gap = Math.hypot(dxp - first[0], dyp - first[1], dzp - first[2]);
      if (gap > first[3]) first[3] = gap;
    }

    const [dnx, dny, dnz] = decodeOct8(octNx[nc], octNy[nc]);
    const dot = Math.max(-1, Math.min(1, dnx * normals[oc * 3] + dny * normals[oc * 3 + 1] + dnz * normals[oc * 3 + 2]));
    normalErrs.push((Math.acos(dot) * 180) / Math.PI);
  }
  normalErrs.sort((a, b) => a - b);
  const p99NormalDeg = normalErrs[Math.min(normalErrs.length - 1, Math.floor(normalErrs.length * 0.99))] || 0;

  let maxSeamCrack = 0;
  for (const g of seamGroups.values()) {
    if (g[3] > maxSeamCrack) maxSeamCrack = g[3];
  }

  let collapsedTris = 0;
  for (const cl of compiledClusters) {
    const idx = cl.rawCornerIndices;
    for (let i = 0; i < idx.length; i += 3) {
      const p0 = cornerPhysIdx[idx[i]], p1 = cornerPhysIdx[idx[i + 1]], p2 = cornerPhysIdx[idx[i + 2]];
      if (p0 === p1 || p1 === p2 || p2 === p0) collapsedTris++;
    }
  }

  const lod0QuantPct = +((maxPosErr / diag) * 100).toFixed(5);
  lodErrorsPctDiag[0] = lod0QuantPct;

  const fidelity = {
    rms_pos_pct_diag: +((Math.sqrt(sumSqPos / Math.max(1, cornerCount)) / diag) * 100).toFixed(5),
    hausdorff_pct_diag: lod0QuantPct,
    lod0_quant_hausdorff_pct_diag: lod0QuantPct,
    lod_errors_pct_diag: lodErrorsPctDiag,
    p99_normal_deg: +p99NormalDeg.toFixed(3),
    max_seam_crack_pct_diag: +((maxSeamCrack / diag) * 100).toFixed(6),
    collapsed_tri_pct: +((collapsedTris / Math.max(1, triCount)) * 100).toFixed(4),
  };

  return {
    name: mesh.name,
    bboxMin, bboxMax, uvMin, uvMax,
    physCount, cornerCount, triCount,
    quantBits,
    predictor: usePara ? 1 : 0,
    isSkinned,
    skinIdx: mesh.skinIdx,
    posStreams: usePara ? para : d1,
    physJoints, physWeights,
    physIdxDelta, octNx, octNy, tanByte, uvDeltaU, uvDeltaV,
    clusters: compiledClusters,
    lodTriCounts,
    fidelity,
  };
}
