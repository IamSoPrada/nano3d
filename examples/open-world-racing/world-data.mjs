/**
 * NANO HORIZON — Shared Deterministic Open-World Geometry, Road Network,
 * Multi-Biome Terrain Heightfield, Guardrails, Chevrons, Billboards & Stunt Ramps.
 *
 * Shared by BOTH the AOT asset builder (`build-assets.mjs`) and the browser
 * runtime (`game.js` / `vehicle.js` / `audio-engine.js` / `minimap`) so 3D geometry,
 * 4-wheel suspension physics, curb rumble audio, urban canyon reverb, AI traffic,
 * and radar minimap align to the millimeter!
 */

export const WORLD_HALF = 680; // 1,360 m x 1,360 m open-world island
export const WATER_LEVEL = 0.0;

/**
 * Primary Grand Coastal-Canyon Highway Loop (counter-clockwise parametric spline, ~2.65 km):
 *   - South: Neon Downtown Boulevard (y = 2.2m)
 *   - East:  Coastal Oceanfront Promenade & Suspension Bridge (y = 2.6..5.5m)
 *   - North: Alpine Pine Switchbacks (y = 14..24m)
 *   - West:  Sunset Red Canyon Fast Sweepers (y = 20..3m)
 */
const LOOP_CTRL = [
  [-170, 2.2, 265],
  [   0, 2.2, 278],
  [ 180, 2.2, 265],
  [ 330, 2.8, 200],
  [ 395, 3.6,  75],
  [ 385, 3.4, -70],
  [ 335, 6.8,-215],
  [ 215,15.5,-325],
  [  65,22.5,-355],
  [ -75,23.5,-315],
  [-210,20.0,-345],
  [-345,16.5,-245],
  [-395,11.0,-105],
  [-355, 6.0,  35],
  [-380, 3.2, 165],
  [-295, 2.4, 245],
];

const CROSS_NS_CTRL = [
  [  0, 2.2, 276],
  [ 12, 2.8, 165],
  [  0, 3.2,  58],
  [  0, 3.2, -58],
  [-18, 9.5,-175],
  [ 10,18.0,-275],
  [ 42,22.5,-348],
];

const CROSS_EW_CTRL = [
  [-360, 5.5,  15],
  [-220, 4.2,  10],
  [ -58, 3.2,   0],
  [  58, 3.2,   0],
  [ 210, 3.2, -12],
  [ 384, 3.4, -45],
];

function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t, t3 = t2 * t;
  return 0.5 * (
    (2 * p1) +
    (-p0 + p2) * t +
    (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
    (-p0 + 3 * p1 - 3 * p2 + p3) * t3
  );
}

function sampleSpline(ctrl, samplesPerSeg, closed = true) {
  const n = ctrl.length;
  const pts = [];
  const segs = closed ? n : n - 1;
  for (let i = 0; i < segs; i++) {
    const p0 = ctrl[closed ? (i - 1 + n) % n : Math.max(0, i - 1)];
    const p1 = ctrl[i];
    const p2 = ctrl[closed ? (i + 1) % n : Math.min(n - 1, i + 1)];
    const p3 = ctrl[closed ? (i + 2) % n : Math.min(n - 1, i + 2)];
    for (let s = 0; s < samplesPerSeg; s++) {
      const t = s / samplesPerSeg;
      pts.push({
        x: catmullRom(p0[0], p1[0], p2[0], p3[0], t),
        y: catmullRom(p0[1], p1[1], p2[1], p3[1], t),
        z: catmullRom(p0[2], p1[2], p2[2], p3[2], t),
        tx: 0, ty: 0, tz: 0, nx: 0, nz: 0, s: 0, curv: 0,
      });
    }
  }
  if (!closed) {
    const last = ctrl[n - 1];
    pts.push({ x: last[0], y: last[1], z: last[2], tx: 0, ty: 0, tz: 0, nx: 0, nz: 0, s: 0, curv: 0 });
  }
  let accum = 0;
  for (let i = 0; i < pts.length; i++) {
    const prev = pts[closed ? (i - 1 + pts.length) % pts.length : Math.max(0, i - 1)];
    const next = pts[closed ? (i + 1) % pts.length : Math.min(pts.length - 1, i + 1)];
    if (i > 0) accum += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y, pts[i].z - pts[i - 1].z);
    const dx = next.x - prev.x, dy = next.y - prev.y, dz = next.z - prev.z;
    const len = Math.hypot(dx, dy, dz) || 1;
    const hLen = Math.hypot(dx, dz) || 1;
    pts[i].tx = dx / len;
    pts[i].ty = dy / len;
    pts[i].tz = dz / len;
    pts[i].nx = -dz / hLen;
    pts[i].nz = dx / hLen;
    pts[i].s = accum;
  }
  // Signed horizontal curvature for automatic guardrails & corner chevron signs!
  for (let i = 0; i < pts.length; i++) {
    const p0 = pts[closed ? (i - 2 + pts.length) % pts.length : Math.max(0, i - 2)];
    const p2 = pts[closed ? (i + 2) % pts.length : Math.min(pts.length - 1, i + 2)];
    // Cross product of tangents in XZ plane
    pts[i].curv = p0.tx * p2.tz - p0.tz * p2.tx;
  }
  return pts;
}

function makeRoundabout(cx, cz, y, radius, count = 48) {
  const pts = [];
  for (let i = 0; i < count; i++) {
    const a = (i / count) * Math.PI * 2;
    const ca = Math.cos(a), sa = Math.sin(a);
    pts.push({
      x: cx + ca * radius, y, z: cz + sa * radius,
      tx: -sa, ty: 0, tz: ca, nx: ca, nz: sa, s: a * radius, curv: 0.08,
    });
  }
  return pts;
}

export const MAIN_LOOP = sampleSpline(LOOP_CTRL, 16, true);
export const MAIN_LOOP_LENGTH = MAIN_LOOP[MAIN_LOOP.length - 1].s +
  Math.hypot(MAIN_LOOP[0].x - MAIN_LOOP[MAIN_LOOP.length - 1].x, MAIN_LOOP[0].z - MAIN_LOOP[MAIN_LOOP.length - 1].z);

export const ROAD_SEGMENTS = [
  { id: 'main_loop',  pts: MAIN_LOOP, halfWidth: 9.6, closed: true },
  { id: 'roundabout', pts: makeRoundabout(0, 0, 3.2, 56, 48), halfWidth: 8.8, closed: true },
  { id: 'cross_ns_s', pts: sampleSpline(CROSS_NS_CTRL.slice(0, 3), 10, false), halfWidth: 7.6, closed: false },
  { id: 'cross_ns_n', pts: sampleSpline(CROSS_NS_CTRL.slice(3), 10, false), halfWidth: 7.6, closed: false },
  { id: 'cross_ew_w', pts: sampleSpline(CROSS_EW_CTRL.slice(0, 3), 10, false), halfWidth: 7.6, closed: false },
  { id: 'cross_ew_e', pts: sampleSpline(CROSS_EW_CTRL.slice(3), 10, false), halfWidth: 7.6, closed: false },
];

// Side roads meet the main loop at its own height, so a junction has no step under the wheels
for (const seg of ROAD_SEGMENTS) {
  if (seg.closed) continue;
  for (const p of seg.pts) {
    let best = 1e12, y = p.y;
    for (let i = 0; i < MAIN_LOOP.length; i++) {
      const a = MAIN_LOOP[i], b = MAIN_LOOP[(i + 1) % MAIN_LOOP.length], abx = b.x - a.x, abz = b.z - a.z;
      const t = Math.max(0, Math.min(1, ((p.x - a.x) * abx + (p.z - a.z) * abz) / (abx * abx + abz * abz || 1)));
      const d = Math.hypot(p.x - a.x - abx * t, p.z - a.z - abz * t);
      if (d < best) { best = d; y = a.y + (b.y - a.y) * t; }
    }
    p.y += (y - p.y) * (1 - smoothstep(16, 60, best));
  }
}

export const STUNT_RAMPS = [];

export const RACE_CHECKPOINTS = (() => {
  const count = 14;
  const out = [];
  for (let i = 0; i < count; i++) {
    const idx = Math.floor(((i + 0.5) / count) * MAIN_LOOP.length) % MAIN_LOOP.length;
    const p = MAIN_LOOP[idx], q = MAIN_LOOP[(idx - 1 + MAIN_LOOP.length) % MAIN_LOOP.length];
    // 5.5 m before the loop point, between the lamps, arches and trees that stand on the points themselves
    const t = 5.5 / Math.hypot(p.x - q.x, p.z - q.z), at = (k) => p[k] + (q[k] - p[k]) * t;
    const len = Math.hypot(at('tx'), at('tz')), tx = at('tx') / len, tz = at('tz') / len;
    out.push({ index: i, x: at('x'), y: at('y'), z: at('z'), yaw: Math.atan2(tx, tz), tx, tz });
  }
  return out;
})();

export function smoothstep(e0, e1, x) {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * Fast spatial query over all road segments.
 */
export function queryRoad(x, z) {
  let bestD2 = 1e12, bestY = 2.2, bestHW = 9.6, bestTx = 1, bestTz = 0, bestSegId = '';

  for (let si = 0; si < ROAD_SEGMENTS.length; si++) {
    const seg = ROAD_SEGMENTS[si];
    const pts = seg.pts;
    const count = seg.closed ? pts.length : pts.length - 1;
    for (let i = 0; i < count; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      const abx = b.x - a.x, abz = b.z - a.z;
      const ab2 = abx * abx + abz * abz || 1;
      let t = ((x - a.x) * abx + (z - a.z) * abz) / ab2;
      if (t < 0) t = 0; else if (t > 1) t = 1;
      const dx = x - (a.x + abx * t), dz = z - (a.z + abz * t);
      const d2 = dx * dx + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestY = a.y + (b.y - a.y) * t;
        bestHW = seg.halfWidth;
        const hLen = Math.hypot(abx, abz) || 1;
        bestTx = abx / hLen; bestTz = abz / hLen;
        bestSegId = seg.id;
      }
    }
  }
  const dist = Math.sqrt(bestD2);
  return {
    dist,
    roadY: bestY,
    halfWidth: bestHW,
    onRoad: dist <= bestHW,
    onShoulder: dist <= bestHW + 3.4,
    tx: bestTx, tz: bestTz, segId: bestSegId,
  };
}

/** Raised kerb blocks take the outer part of the road, from KERB_INNER * halfWidth to the road edge. */
export const KERB_INNER = 0.885;
/** Top of a kerb block: [share of its width from the inner edge, metres above the edge of the asphalt]. */
export const KERB_PROFILE = [[0, 0.018], [0.82, 0.068], [0.97, 0.056]];

/** Height of the crowned asphalt above the road centre line, `off` metres to the side. The road mesh uses the same numbers. */
export function roadCrown(off, halfWidth, secondary = false) {
  const k = Math.min(1, Math.abs(off) / halfWidth);
  const y = k < 0.88 ? 0.115 - 0.035 * k / 0.88 : 0.08 - 0.02 * (k - 0.88) / 0.12;
  return secondary ? y - 0.025 : y;
}

function coveredByOtherRoad(x, z, segId) {
  for (const seg of ROAD_SEGMENTS) {
    if (seg.id === segId) continue;
    const pts = seg.pts, reach = (seg.halfWidth + 0.15) ** 2, count = seg.closed ? pts.length : pts.length - 1;
    for (let i = 0; i < count; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length], abx = b.x - a.x, abz = b.z - a.z;
      const t = Math.max(0, Math.min(1, ((x - a.x) * abx + (z - a.z) * abz) / (abx * abx + abz * abz || 1)));
      if ((x - a.x - abx * t) ** 2 + (z - a.z - abz * t) ** 2 < reach) return true;
    }
  }
  return false;
}

/** Red and white kerbs line the open roads. Downtown and the plaza have flat gutters, and junction mouths stay open. */
export function hasKerb(x, z, segId) {
  const urban = Math.max(
    smoothstep(134, 152, z) * (1 - smoothstep(262, 282, Math.abs(x))),
    1 - smoothstep(62, 80, Math.hypot(x, z)),
  );
  return urban < 0.35 && !coveredByOtherRoad(x, z, segId);
}

/** Height of the kerb top above the road centre line, or 0 where there is no kerb under this point. */
function kerbTop(x, z, r) {
  const u = (r.dist / r.halfWidth - KERB_INNER) / (1 - KERB_INNER);
  if (u < 0 || u > 1 || !hasKerb(x, z, r.segId)) return 0;
  const [p0, p1, p2] = KERB_PROFILE;
  const [a, b] = u < p1[0] ? [p0, p1] : [p1, p2];
  return roadCrown(r.halfWidth * 0.88, r.halfWidth, r.segId.startsWith('cross')) + a[1] + (b[1] - a[1]) * Math.min(1, (u - a[0]) / (b[0] - a[0]));
}

/** Downtown sidewalk: [metres from the road edge, metres above the road centre line] at the kerb foot (hidden under the asphalt), kerb top, back edge and the slope down to the lots behind. */
export const SIDEWALK_PROFILE = [[-0.04, 0.03], [0.18, 0.19], [3.1, 0.19], [3.5, -0.25]];

/** Pieces of downtown sidewalk: loop points `a` to `b`, `side` +1 along the normal or -1 against it. */
export const SIDEWALKS = MAIN_LOOP.flatMap((a, i) => {
  const b = MAIN_LOOP[(i + 1) % MAIN_LOOP.length];
  if (a.z < 142 || Math.abs(a.x) > 278) return [];
  // The inner side stays open where South Cross Avenue enters Downtown Boulevard
  const junction = Math.abs((a.x + b.x) * 0.5) < 13 && (a.z + b.z) * 0.5 > 250;
  return (junction ? [1] : [-1, 1]).map((side) => ({ a, b, side }));
});

/** Downtown sidewalk under this point: its height `y` and whether it is the sloped kerb face, or null. */
function sidewalkAt(x, z) {
  if (z < 125 || Math.abs(x) > 300) return null;
  const [foot, top, back, skirt] = SIDEWALK_PROFILE, hw = ROAD_SEGMENTS[0].halfWidth;
  for (const { a, b, side } of SIDEWALKS) {
    // Distances past the cross lines at `a` and before `b` give the share of the way between them
    const da = (x - a.x) * a.tx + (z - a.z) * a.tz, db = (b.x - x) * b.tx + (b.z - z) * b.tz;
    if (da < 0 || db < 0) continue;
    const t = da / (da + db || 1);
    const nx = a.nx + (b.nx - a.nx) * t, nz = a.nz + (b.nz - a.nz) * t;
    const off = ((x - a.x - (b.x - a.x) * t) * nx + (z - a.z - (b.z - a.z) * t) * nz) * side / (nx * nx + nz * nz) - hw;
    if (off < foot[0] || off > skirt[0]) continue;
    const k = Math.min(1, (off - foot[0]) / (top[0] - foot[0]));
    const down = Math.max(0, (off - back[0]) / (skirt[0] - back[0]));
    return { y: a.y + (b.y - a.y) * t + foot[1] + (top[1] - foot[1]) * k + (skirt[1] - back[1]) * down, face: k < 1 };
  }
  return null;
}

function rawIslandHeight(x, z) {
  const radial = Math.hypot(x * 0.96, z * 1.02);
  const coastFalloff = 1.0 - smoothstep(455, 595, radial);

  const northWeight = smoothstep(-40, -340, z);
  const alpinePeaks = northWeight * (
    22.0 +
    Math.sin(x * 0.011 + 0.7) * 9.5 +
    Math.cos(z * 0.014 - 0.3) * 8.0 +
    Math.sin((x + z) * 0.023) * 5.0
  );

  const westWeight = smoothstep(-140, -400, x) * (1.0 - smoothstep(140, 290, z));
  const canyonMesas = westWeight * (10.5 + Math.sin(z * 0.019) * 5.2 + Math.cos(x * 0.027) * 3.8);

  const rolling = (
    Math.sin(x * 0.0085 + 0.5) * Math.cos(z * 0.009 - 0.2) * 4.5 +
    Math.sin(x * 0.021 - z * 0.017) * 1.8
  );

  const plazaFlat = 1.0 - smoothstep(54, 94, Math.hypot(x, z));
  const downtownFlat = smoothstep(115, 210, z) * (1.0 - smoothstep(235, 355, Math.abs(x)));

  let h = 2.8 + rolling + alpinePeaks + canyonMesas;
  h = h * (1 - plazaFlat) + 3.15 * plazaFlat;
  h = h * (1 - downtownFlat) + 2.18 * downtownFlat;

  return -4.5 + (h + 4.5) * coastFalloff;
}

function smoothTerrainHeight(x, z, r) {
  const baseH = rawIslandHeight(x, z);
  const blend = 1.0 - smoothstep(r.halfWidth + 1.5, r.halfWidth + 24.0, r.dist);
  const underRoad = 1.0 - smoothstep(r.halfWidth - 0.5, r.halfWidth + 2.0, r.dist);
  return baseH * (1.0 - blend) + r.roadY * blend - underRoad * 0.08;
}

/** How strongly the roadside slope is broken up at this point, 0 on flat ground and more than 24 m from the road. */
export function slopeReliefAmount(r, h) {
  const t = (r.dist - r.halfWidth - 1.5) / 22.5;
  if (t <= 0 || t >= 1) return 0;
  // Slope of the road-to-hill blend: the smooth height and the blend give the height difference it covers
  const blend = 1.0 - t * t * (3.0 - 2.0 * t);
  const rise = Math.abs(h - r.roadY) / Math.max(1.0 - blend, 0.02);
  return smoothstep(0.16, 0.46, rise * 6.0 * t * (1.0 - t) / 22.5) * smoothstep(2.5, 5.0, h);
}

/** Bumps and tilted rock ledges of cut slopes, in metres. */
export function slopeRelief(x, z, r, h) {
  const k = slopeReliefAmount(r, h);
  if (k === 0) return 0;
  const wave = Math.sin(x * 0.21 + z * 0.13 + 1.3) * Math.sin(z * 0.23 - x * 0.11 + 0.4);
  const bumps = Math.sin(x * 0.83 + z * 0.41 + wave * 2.0) * Math.sin(z * 0.77 - x * 0.52 - wave) * 0.20
    + Math.sin(x * 1.37 - z * 0.91 + 2.1) * Math.sin(z * 1.49 + x * 0.63) * 0.09;
  const s = (h + x * 0.15 - z * 0.09 + wave * 1.2) / 2.6, f = s - Math.floor(s);
  const ledge = (smoothstep(0.30, 0.62, f) - f) * 2.1;
  const patch = smoothstep(-0.25, 0.40, Math.sin(x * 0.067 - z * 0.083 + 0.9) * Math.sin(z * 0.071 + x * 0.049) + wave * 0.35);
  return k * (bumps + ledge * patch);
}

export function getTerrainHeight(x, z, r = queryRoad(x, z)) {
  const h = smoothTerrainHeight(x, z, r);
  return h + slopeRelief(x, z, r, h);
}

/**
 * Classifies open-world terrain biome at (x, z) for multi-material terrain mesh & surface physics:
 *   'urban'  -> Downtown concrete/pavers & Central Stunt Plaza
 *   'sand'   -> Golden coastal beaches & ocean shelf
 *   'canyon' -> Sunset Red Canyon terracotta & steep alpine rock cliffs
 *   'grass'  -> Lush alpine valleys & hillside meadows
 */
export function getTerrainBiome(x, z, h = getTerrainHeight(x, z)) {
  if (Math.hypot(x, z) < 82) return 'urban';
  if (z > 128 && Math.abs(x) < 285 && h > 1.35) return 'urban';
  if (h < 2.25 || (x > 310 && z > -210 && h < 5.2)) return 'sand';
  if (x < -195 && z < 165) return 'canyon';
  // Check rocky cliff slope on high alpine peaks
  if (h > 19.5) return 'canyon';
  return 'grass';
}

/**
 * The terrain as it is drawn: GROUND_QUADS x GROUND_QUADS flat quads, 6.07 m each. A quad with slope relief is split
 * GROUND_SPLIT x GROUND_SPLIT (1.5 m). The terrain mesh, the car and the walking driver share these numbers,
 * so nothing sinks into the ground or floats above it. Points of the fine grid are computed once, on first use.
 */
export const GROUND_QUADS = 224;
export const GROUND_SPLIT = 4;
const GROUND_FINE = GROUND_QUADS * GROUND_SPLIT;
const GROUND_CELL = (WORLD_HALF * 2) / GROUND_FINE;
const groundY = new Float32Array((GROUND_FINE + 1) ** 2).fill(NaN);
const groundEdge = new Float32Array(groundY.length), groundRelief = new Float32Array(groundY.length);
const groundSplit = new Uint8Array(GROUND_QUADS * GROUND_QUADS); // 0 = not known yet, 1 = whole, 2 = split

/** Index of a fine grid point in the ground arrays, after its height is known. */
function groundPoint(gx, gz) {
  gx = Math.max(0, Math.min(GROUND_FINE, gx)); gz = Math.max(0, Math.min(GROUND_FINE, gz));
  const k = gz * (GROUND_FINE + 1) + gx;
  if (groundY[k] === groundY[k]) return k;
  const x = gx * GROUND_CELL - WORLD_HALF, z = gz * GROUND_CELL - WORLD_HALF, r = queryRoad(x, z);
  let y = getTerrainHeight(x, z, r);
  // The ground is lowered under every road and under the plaza, so hills never poke through the asphalt
  if (r.dist < r.halfWidth + 3.4) {
    const cut = 1.0 - smoothstep(r.halfWidth - 0.2, r.halfWidth + 3.2, r.dist);
    y = Math.min(y, r.roadY - 0.36) * cut + y * (1.0 - cut);
  }
  const rad = Math.hypot(x, z);
  if (rad < 52) {
    const cut = 1.0 - smoothstep(48, 52, rad);
    y = Math.min(y, 3.02) * cut + y * (1.0 - cut);
  }
  groundEdge[k] = r.dist - r.halfWidth;
  groundRelief[k] = slopeReliefAmount(r, y);
  groundY[k] = y;
  return k;
}

/** Height of the drawn ground at a fine grid point. */
export function groundHeightAt(gx, gz) { return groundY[groundPoint(gx, gz)]; }

/** Distance from a fine grid point to the edge of the nearest road, negative on the road. */
export function groundRoadEdgeAt(gx, gz) { return groundEdge[groundPoint(gx, gz)]; }

/** Whether the ground quad is split because one of its corners has slope relief. */
export function isGroundSplit(ix, iz) {
  if (ix < 0 || iz < 0 || ix >= GROUND_QUADS || iz >= GROUND_QUADS) return false;
  const q = iz * GROUND_QUADS + ix;
  if (groundSplit[q] === 0) {
    groundSplit[q] = 1;
    for (const [cx, cz] of [[ix, iz], [ix + 1, iz], [ix, iz + 1], [ix + 1, iz + 1]]) {
      if (groundRelief[groundPoint(cx * GROUND_SPLIT, cz * GROUND_SPLIT)] >= 0.02) groundSplit[q] = 2;
    }
  }
  return groundSplit[q] === 2;
}

/** Height of the drawn terrain triangles under (x, z). */
function visibleGround(x, z) {
  const S = GROUND_SPLIT, H = groundHeightAt, end = GROUND_FINE - 1e-6;
  const fx = Math.max(0, Math.min(end, (x + WORLD_HALF) / GROUND_CELL)), fz = Math.max(0, Math.min(end, (z + WORLD_HALF) / GROUND_CELL));
  const ix = Math.floor(fx / S), iz = Math.floor(fz / S), split = isGroundSplit(ix, iz), X = ix * S, Z = iz * S;
  const left = !split && isGroundSplit(ix - 1, iz), right = !split && isGroundSplit(ix + 1, iz);
  const up = !split && isGroundSplit(ix, iz - 1), down = !split && isGroundSplit(ix, iz + 1);
  if (left || right || up || down) {
    // A fan around the middle of the quad: go from the middle through the point to the rim
    const half = S / 2, dx = fx - X - half, dz = fz - Z - half, t = Math.max(Math.abs(dx), Math.abs(dz)) / half;
    const mid = H(X + half, Z + half);
    if (t < 1e-6) return mid;
    const alongZ = Math.abs(dx) >= Math.abs(dz), step = (alongZ ? (dx < 0 ? left : right) : (dz < 0 ? up : down)) ? 1 : S;
    const u = half + (alongZ ? dz : dx) / t, u0 = Math.min(S - step, Math.floor(u / step) * step);
    const rim = (v) => (alongZ ? H(dx < 0 ? X : X + S, Z + v) : H(X + v, dz < 0 ? Z : Z + S));
    const a = rim(u0), edge = a + (rim(u0 + step) - a) * (u - u0) / step;
    return mid + (edge - mid) * t;
  }
  const w = split ? 1 : S, gx = Math.floor(fx / w) * w, gz = Math.floor(fz / w) * w, u = (fx - gx) / w, v = (fz - gz) / w;
  const a = H(gx, gz), d = H(gx + w, gz + w);
  if (v > u) { const c = H(gx, gz + w); return a + (c - a) * v + (d - c) * u; }
  const b = H(gx + w, gz);
  return a + (b - a) * u + (d - b) * v;
}

/** Gravel strip beside the ring roads: [metres from the road edge, metres above the road centre line] at both edges. */
export const SHOULDER_PROFILE = [[0, 0.055], [0.95, -0.14]];

/** Downtown has sidewalks instead of gravel, and junction mouths stay open. */
export function hasShoulder(x, z, segId) {
  if (segId === 'main_loop') {
    if (z > 142 && Math.abs(x) < 278) return false;
  } else if (segId !== 'roundabout' || Math.abs(x) < 12 || Math.abs(z) < 12) return false;
  return !((Math.abs(x) < 16 && z > 245) || (Math.abs(x - 42) < 18 && z < -320)
    || (x < -335 && Math.abs(z - 15) < 18) || (x > 355 && Math.abs(z + 45) < 18));
}

/**
 * Exact drivable surface height (max of the drawn terrain, gravel shoulders, paved asphalt, curbs, sidewalks, stunt ramps) + tactile surface metadata.
 */
export function getWorldSurface(x, z) {
  const road = queryRoad(x, z);
  let y = visibleGround(x, z);
  const biome = getTerrainBiome(x, z, getTerrainHeight(x, z, road));
  let surface = biome === 'urban' ? 'concrete' : (biome === 'sand' ? 'sand' : 'offroad');

  if (road.onRoad) {
    const kerb = kerbTop(x, z, road);
    y = Math.max(y, road.roadY + (kerb || roadCrown(road.dist, road.halfWidth, road.segId.startsWith('cross'))));
    surface = kerb ? 'curb' : 'asphalt';
  } else if (Math.hypot(x, z) < 49) {
    y = Math.max(y, 3.24);
    surface = 'asphalt';
  } else if (road.dist < road.halfWidth + SHOULDER_PROFILE[1][0] && hasShoulder(x, z, road.segId)) {
    const [[, h0], [w, h1]] = SHOULDER_PROFILE;
    y = Math.max(y, road.roadY + h0 + (h1 - h0) * (road.dist - road.halfWidth) / w);
  }
  const walk = sidewalkAt(x, z);
  if (walk && walk.y > y) {
    y = walk.y;
    surface = walk.face ? 'curb' : 'concrete';
  }

  return { y, surface, road, biome };
}

export function getDistrictName(x, z) {
  if (Math.hypot(x, z) < 78) return 'Центральная площадь';
  if (z > 135 && Math.abs(x) < 285) return 'Неон-Даунтаун';
  if (x > 210 && z > -240) return 'Прибрежное шоссе';
  if (z < -165) return 'Альпийский серпантин';
  if (x < -190) return 'Закатный каньон';
  return 'Долина Горизонта';
}

/**
 * Returns acoustic enclosure factor (0 = open sky, 1 = deep downtown skyscraper canyon or neon tunnel)
 * used by `RacingAudio` for realistic dynamic urban-canyon & tunnel exhaust reverb!
 */
export function getAcousticReverbFactor(x, z) {
  // Downtown high-rise canyon resonance
  let rev = 0;
  if (z > 135 && Math.abs(x) < 265) {
    rev = Math.max(rev, 0.68);
  }
  // Neon arch tunnel resonance burst as car rockets underneath each gantry!
  for (let i = 0; i < MAIN_LOOP.length; i += 24) {
    const p = MAIN_LOOP[i];
    const d2 = (x - p.x) ** 2 + (z - p.z) ** 2;
    if (d2 < 260) {
      rev = Math.max(rev, 0.95 * (1 - Math.sqrt(d2) / 16.5));
    }
  }
  return rev;
}

/**
 * Deterministic placement for hyper-detailed city architecture, highway furniture,
 * guardrails, curve chevrons, neon billboards, coastal bridge pylons, and lush flora!
 */
export function generateWorldPlacement(density = 'high') {
  let seed = 0x51a9c317;
  const rand = () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const buildings = [];
  const urbanProps = [];
  const spruces = [];
  const oaks = [];
  const palms = [];
  const boulders = [];
  const cliffs = [];
  const lamps = [];
  const arches = [];
  const guardrails = [], railPosts = [], railJoints = [], railEnds = [];
  const chevrons = [];
  const billboards = [];
  const trafficLights = [];
  const bridgePylons = [];

  // 1. Multi-Architecture Photorealistic Downtown Street-Wall & Skyline + Oceanfront Luxury Beach Resorts!
  const bldgCatalog = [
    { kind: 'bldg_artdeco',       halfFoot: 9.2,  minSy: 0.90, maxSy: 1.24 },
    { kind: 'bldg_office',        halfFoot: 11.8, minSy: 0.88, maxSy: 1.26 },
    { kind: 'bldg_futuristic',    halfFoot: 12.2, minSy: 0.90, maxSy: 1.20 },
    { kind: 'bldg_hotel',         halfFoot: 12.4, minSy: 0.88, maxSy: 1.16 },
    { kind: 'bldg_corner_retail', halfFoot: 11.2, minSy: 0.92, maxSy: 1.14 },
    { kind: 'bldg_resort',        halfFoot: 18.2, minSy: 0.92, maxSy: 1.12 },
  ];

  const canPlaceBuilding = (x, z, footR, roadPad = 2.5) => {
    if (Math.hypot(x, z) < 92) return false;
    const h = getTerrainHeight(x, z);
    if (h < 1.38) return false;
    const r = queryRoad(x, z);
    if (r.dist < r.halfWidth + footR + roadPad) return false;
    for (let i = 0; i < buildings.length; i++) {
      const b = buildings[i];
      const minSep = footR + b.footprintR + 2.6;
      const dx = x - b.x, dz = z - b.z;
      if (dx * dx + dz * dz < minSep * minSep) return false;
    }
    return true;
  };

  // 1a. Continuous Street-Wall Frontage right along Downtown Boulevard & South Cross Avenue sidewalks!
  //     Eliminates the barren 20m grey desert between road curbs and building storefronts!
  const dtLoopPts = [];
  for (let i = 0; i < MAIN_LOOP.length; i++) {
    const p = MAIN_LOOP[i];
    if (p.z > 168 && Math.abs(p.x) < 248) dtLoopPts.push(p);
  }
  let lastFrontS = -999;
  for (let i = 0; i < dtLoopPts.length; i++) {
    const p = dtLoopPts[i];
    if (Math.abs(p.s - lastFrontS) < 27.5) continue;
    if (Math.abs(p.x) < 26) continue; // keep Central Cross Avenue intersection wide open
    const streetYaw = Math.atan2(p.tx, p.tz);
    let placedHere = false;
    for (const side of [-1, 1]) {
      const nearCorner = Math.abs(Math.abs(p.x) - 34) < 18 || Math.abs(Math.abs(p.x) - 96) < 18;
      const spec = nearCorner
        ? bldgCatalog[4] // bldg_corner_retail at intersection corners!
        : bldgCatalog[(Math.abs(Math.round(p.x + side * 17)) + i) % 5];
      const sx = 0.94 + rand() * 0.12;
      const sy = spec.minSy + rand() * (spec.maxSy - spec.minSy);
      const sz = 0.94 + rand() * 0.12;
      const footR = spec.halfFoot * Math.max(sx, sz);
      const off = 9.6 + 3.0 + footR;
      const bx = p.x + p.nx * off * side;
      const bz = p.z + p.nz * off * side;
      if (!canPlaceBuilding(bx, bz, footR, 2.35)) continue;
      const faceYaw = streetYaw + (side > 0 ? Math.PI : 0);
      const h = getTerrainHeight(bx, bz);
      buildings.push({
        kind: spec.kind,
        x: bx, y: h - 0.04, z: bz, yaw: faceYaw, sx, sy, sz,
        footprintR: footR,
        radius: footR * 0.90,
      });
      placedHere = true;
    }
    if (placedHere) lastFrontS = p.s;
  }

  // Frontage along South Cross Avenue (`z = 142..242`)
  for (let az = 148; az <= 236; az += 30) {
    for (const side of [-1, 1]) {
      const spec = (az === 148 || az === 236) ? bldgCatalog[4] : bldgCatalog[(az + (side > 0 ? 1 : 3)) % 4];
      const sx = 0.92 + rand() * 0.12, sy = spec.minSy + rand() * (spec.maxSy - spec.minSy), sz = 0.92 + rand() * 0.12;
      const footR = spec.halfFoot * Math.max(sx, sz);
      const bx = 8.0 + side * (7.6 + 3.2 + footR);
      const bz = az;
      if (!canPlaceBuilding(bx, bz, footR, 2.4)) continue;
      const h = getTerrainHeight(bx, bz);
      buildings.push({
        kind: spec.kind,
        x: bx, y: h - 0.04, z: bz, yaw: side > 0 ? -Math.PI * 0.5 : Math.PI * 0.5, sx, sy, sz,
        footprintR: footR,
        radius: footR * 0.90,
      });
    }
  }

  // 1b. Dense Mid-Block & Back-Row Downtown Skyline Grid
  for (let gx = -260; gx <= 260; gx += 34) {
    for (let gz = 144; gz <= 356; gz += 34) {
      const x = gx + (rand() - 0.5) * 3.2;
      const z = gz + (rand() - 0.5) * 3.2;
      const isCore = Math.abs(x) < 165 && z > 170 && z < 325;
      const roll = rand();
      const spec = isCore
        ? (roll < 0.28 ? bldgCatalog[0] : roll < 0.56 ? bldgCatalog[1] : roll < 0.76 ? bldgCatalog[2] : roll < 0.90 ? bldgCatalog[3] : bldgCatalog[4])
        : (roll < 0.18 ? bldgCatalog[0] : roll < 0.38 ? bldgCatalog[1] : roll < 0.58 ? bldgCatalog[2] : roll < 0.80 ? bldgCatalog[3] : bldgCatalog[4]);

      const sx = 0.90 + rand() * 0.20;
      const sy = spec.minSy + rand() * (spec.maxSy - spec.minSy);
      const sz = 0.90 + rand() * 0.20;
      const footR = spec.halfFoot * Math.max(sx, sz);
      if (!canPlaceBuilding(x, z, footR, 3.0)) continue;

      const h = getTerrainHeight(x, z);
      const yaw = Math.floor(rand() * 4) * (Math.PI * 0.5);
      buildings.push({
        kind: spec.kind,
        x, y: h - 0.06, z, yaw, sx, sy, sz,
        footprintR: footR,
        radius: footR * 0.90,
      });
    }
  }

  // Luxury Beachfront Resort Hotels along the Golden Eastern Oceanfront Promenade!
  for (const [rx, rz, yaw] of [
    [336,  125, -Math.PI * 0.5],
    [328,   30, -Math.PI * 0.5],
    [318,  -95, -Math.PI * 0.5],
    [285,  218, -Math.PI * 0.28],
    [-290, 200,  Math.PI * 0.25],
  ]) {
    const r = queryRoad(rx, rz);
    const h = getTerrainHeight(rx, rz);
    if (h > 1.2 && r.dist > r.halfWidth + 19.5) {
      buildings.push({
        kind: 'bldg_resort', x: rx, y: h - 0.2, z: rz, yaw,
        sx: 1.0, sy: 1.0, sz: 1.0, footprintR: 18.2, radius: 17.5,
      });
    }
  }

  // 1c. Real Photoscanned Poly Haven CC0 Downtown Sidewalk Furniture, Planters, Street Trees & HVAC!
  for (let i = 0; i < MAIN_LOOP.length; i += 2) {
    const p = MAIN_LOOP[i];
    if (p.z < 152 || Math.abs(p.x) > 258) continue;
    const tangYaw = Math.atan2(p.tx, p.tz);
    const sidewalkY = p.y + 0.185;
    for (const side of [-1, 1]) {
      // Keep Cross-Avenue junction & mid-boulevard crosswalk ramps completely unobstructed
      if (Math.abs(p.x) < 22 || Math.abs(Math.abs(p.x) - 96) < 4.5) continue;
      const px = (off, fwd = 0) => p.x + p.nx * off * side + p.tx * fwd;
      const pz = (off, fwd = 0) => p.z + p.nz * off * side + p.tz * fwd;
      const inwardYaw = tangYaw + (side > 0 ? -Math.PI * 0.5 : Math.PI * 0.5);

      if ((i % 6) === 0) {
        // Photoscanned street planter box overflowing with shrub greenery + deciduous urban street tree!
        const ux = px(11.45), uz = pz(11.45);
        urbanProps.push({ kind: 'urban_planter', x: ux, y: sidewalkY, z: uz, yaw: tangYaw, sc: 1.0 });
        if (((i + (side > 0 ? 0 : 6)) % 12) === 0) {
          oaks.push({ x: ux, y: sidewalkY + 0.24, z: uz, yaw: rand() * Math.PI * 2, sc: 0.56 + rand() * 0.16 });
        }
      } else if ((i % 6) === 2) {
        // Photoscanned heritage cast-iron pedestrian sidewalk lamp + wooden sidewalk bench + metal trash bin!
        urbanProps.push({ kind: 'urban_lamp',  x: px(10.42),       y: sidewalkY, z: pz(10.42),       yaw: inwardYaw, sc: 1.0 });
        urbanProps.push({ kind: 'urban_bench', x: px(12.25, 0.0),  y: sidewalkY, z: pz(12.25, 0.0),  yaw: inwardYaw, sc: 1.0 });
        urbanProps.push({ kind: 'urban_trash', x: px(12.18, 1.38), y: sidewalkY, z: pz(12.18, 1.38), yaw: tangYaw,   sc: 1.0 });
      } else if ((i % 12) === 4) {
        // Photoscanned red cast-iron fire hydrant near curb + sidewalk telecom/signal utility cabinet!
        urbanProps.push({ kind: 'urban_hydrant', x: px(10.22, -0.4), y: sidewalkY, z: pz(10.22, -0.4), yaw: inwardYaw, sc: 1.0 });
        urbanProps.push({ kind: 'urban_utility', x: px(12.42,  0.8), y: sidewalkY, z: pz(12.42,  0.8), yaw: tangYaw,   sc: 1.0 });
      }
    }
  }

  // Mount photoscanned HVAC condenser units & plaza shrubs on the first 32 Downtown buildings
  for (let bi = 0; bi < Math.min(32, buildings.length); bi++) {
    const b = buildings[bi];
    if (b.kind === 'bldg_resort') continue;
    const cy = Math.cos(b.yaw), sy = Math.sin(b.yaw);
    const sideDist = b.footprintR * 0.78;
    // Side-alley wall-mounted HVAC unit pair
    urbanProps.push({
      kind: 'urban_ac',
      x: b.x + cy * sideDist,
      y: b.y + 3.4,
      z: b.z - sy * sideDist,
      yaw: b.yaw + Math.PI * 0.5,
      sc: 1.15,
    });
    // Forecourt corner landscaping shrub
    if ((bi & 1) === 0) {
      const frontDist = b.footprintR + 1.45;
      urbanProps.push({
        kind: 'urban_shrub',
        x: b.x + sy * frontDist + cy * 4.4,
        y: b.y + 0.16,
        z: b.z + cy * frontDist - sy * 4.4,
        yaw: rand() * Math.PI * 2,
        sc: 0.78,
      });
    }
  }

  // Photoscanned concrete Jersey road barriers guarding coastal suspension bridge approaches (aligned lengthwise!)
  for (const idx of [64, 65, 67, 68, 80, 81, 83, 84, 96, 97, 99, 100]) {
    const p = MAIN_LOOP[idx % MAIN_LOOP.length];
    const yaw = Math.atan2(p.tx, p.tz) + Math.PI * 0.5;
    for (const side of [-1, 1]) {
      urbanProps.push({
        kind: 'urban_barrier',
        x: p.x + p.nx * 10.35 * side,
        y: p.y + 0.04,
        z: p.z + p.nz * 10.35 * side,
        yaw,
        sc: 1.0,
      });
    }
  }

  // 2. Iconic Neon Highway Gantry Arches + Downtown Traffic Lights + Glowing Billboards
  for (let i = 0; i < MAIN_LOOP.length; i += 24) {
    const p = MAIN_LOOP[i];
    arches.push({ x: p.x, y: p.y, z: p.z, yaw: Math.atan2(p.tx, p.tz) });
  }
  for (let i = 6; i < MAIN_LOOP.length; i += 20) {
    const p = MAIN_LOOP[i];
    const side = (i % 40 === 6) ? 1 : -1;
    const bx = p.x + p.nx * 14.8 * side;
    const bz = p.z + p.nz * 14.8 * side;
    if (getTerrainHeight(bx, bz) > 1.2) {
      billboards.push({
        x: bx, y: p.y, z: bz,
        yaw: Math.atan2(-p.tx, -p.tz) + side * 0.25,
      });
    }
  }
  // [road, x, z, travel direction along the road]: the pole stands beside the road on the left of the traffic it faces,
  // and its 5.7 m arm reaches over the lanes
  for (const [segId, lx, lz, dir] of [
    ['main_loop', 19, 278, 1], ['main_loop', -19, 278, -1],
    ['main_loop', 99, 276, 1], ['main_loop', 93, 276, -1],
    ['main_loop', -93, 273, 1], ['main_loop', -99, 273, -1],
    ['cross_ns_s', 0, 71, 1], ['cross_ns_n', 0, -71, -1],
    ['cross_ew_w', -71, 0, 1], ['cross_ew_e', 71, 0, -1],
  ]) {
    const seg = ROAD_SEGMENTS.find((s) => s.id === segId), pts = seg.pts;
    let best = null;
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1], dx = b.x - a.x, dz = b.z - a.z, len = Math.hypot(dx, dz) || 1;
      const t = Math.max(0, Math.min(1, ((lx - a.x) * dx + (lz - a.z) * dz) / (len * len)));
      const x = a.x + dx * t, z = a.z + dz * t, d = Math.hypot(lx - x, lz - z);
      if (!best || d < best.d) best = { d, x, y: a.y + (b.y - a.y) * t, z, tx: dx / len * dir, tz: dz / len * dir };
    }
    const off = seg.halfWidth + 1.3;
    trafficLights.push({
      x: best.x + best.tz * off, y: best.y - 0.1, z: best.z - best.tx * off,
      yaw: Math.atan2(-best.tx, -best.tz),
    });
  }

  // 3. Coastal Suspension Bridge Pylons framing the Eastern Oceanfront Promenade!
  for (const idx of [66, 82, 98]) {
    const p = MAIN_LOOP[idx % MAIN_LOOP.length];
    bridgePylons.push({ x: p.x, y: p.y, z: p.z, yaw: Math.atan2(p.tx, p.tz) });
  }

  // 4. Guardrails on the outer cliff/ocean edge of the loop, and curve warning signs.
  // Beams join exactly at the loop points, so only the beam is stretched; posts keep their real size
  const railAt = (i) => { const p = MAIN_LOOP[(i + MAIN_LOOP.length) % MAIN_LOOP.length]; return { x: p.x + p.nx * 10.5, y: p.y, z: p.z + p.nz * 10.5 }; };
  const hasRail = MAIN_LOOP.map((p, i) => {
    const next = MAIN_LOOP[(i + 1) % MAIN_LOOP.length], mx = (p.x + next.x) * 0.5, mz = (p.z + next.z) * 0.5;
    const nearJunction =
      (Math.abs(mx) < 28 && mz > 240) ||
      (Math.abs(mx - 42) < 32 && mz < -315) ||
      (mx < -325 && Math.abs(mz - 15) < 30) ||
      (mx > 345 && Math.abs(mz + 45) < 30);
    return !nearJunction && (p.y > 4.5 || p.x > 290 || p.x < -270 || p.z < -200);
  });
  for (let i = 0; i < MAIN_LOOP.length; i++) {
    const p = MAIN_LOOP[i];
    if (hasRail[i]) {
      const a = railAt(i), b = railAt(i + 1), yaw = Math.atan2(b.x - a.x, b.z - a.z), len = Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
      const pitch = -Math.asin((b.y - a.y) / len), at = (t) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: a.z + (b.z - a.z) * t, yaw, pitch });
      guardrails.push({ ...at(0.5), len });
      const steps = Math.max(2, Math.round(len / 3));
      for (let k = 0; k < steps; k++) railPosts.push(at((k + 0.5) / steps));
      if (hasRail[(i + 1) % MAIN_LOOP.length]) {
        const c = railAt(i + 2), yaw2 = Math.atan2(c.x - b.x, c.z - b.z);
        railJoints.push({ ...at(1), yaw: yaw + Math.atan2(Math.sin(yaw2 - yaw), Math.cos(yaw2 - yaw)) * 0.5 });
      } else railEnds.push({ ...at(1), end: true });
      if (!hasRail[(i + MAIN_LOOP.length - 1) % MAIN_LOOP.length]) railEnds.push({ ...at(0), end: false });
    }
    const outSide = p.curv > 0 ? -1 : 1;
    if (Math.abs(p.curv) > 0.14 && i % 2 === 0 && !queryRoad(p.x + p.nx * 11.4 * outSide, p.z + p.nz * 11.4 * outSide).onRoad) {
      chevrons.push({
        x: p.x + p.nx * 11.4 * outSide,
        y: p.y,
        z: p.z + p.nz * 11.4 * outSide,
        yaw: Math.atan2(-p.tx, -p.tz) + outSide * 0.35 + (outSide < 0 ? Math.PI : 0),   // arrows show where the road turns
      });
    }
  }

  // 5. Real 20k-Tri Double-Arm Highway Street Lamps along MAIN_LOOP
  for (let i = 0; i < MAIN_LOOP.length; i += 4) {
    const p = MAIN_LOOP[i];
    let side = (i & 4) ? 1 : -1;
    if (queryRoad(p.x + p.nx * 11.2 * side, p.z + p.nz * 11.2 * side).onRoad) side = -side;   // not in the mouth of a side road
    const off = 11.2 * side;
    lamps.push({
      x: p.x + p.nx * off, y: p.y - 0.1, z: p.z + p.nz * off,
      yaw: Math.atan2(-p.nx * side, -p.nz * side),
    });
  }

  // 6. Real 20k-Tri Organic Forests (Blue Spruces, Broadleaf Oaks, Coconut Palms)
  //    + Real Poly Haven LiDAR-Photoscanned Coastal Cliffs & Desert Boulders!
  const spruceTarget  = density === 'ultra' ? 4600 : (density === 'high' ? 2600 : 1000);
  const oakTarget     = density === 'ultra' ? 1900 : (density === 'high' ? 1100 : 480);
  const palmTarget    = density === 'ultra' ? 1200 : (density === 'high' ? 720  : 320);
  const boulderTarget = density === 'ultra' ? 820  : (density === 'high' ? 480  : 220);
  const cliffTarget   = density === 'ultra' ? 105  : (density === 'high' ? 68   : 36);

  // Placement is decided on the smooth height, so relief does not reshuffle the world

  // Alpine Blue Spruces (mountains & high hills)
  let attempts = 0;
  while (spruces.length < spruceTarget && attempts < spruceTarget * 6) {
    attempts++;
    const x = (rand() - 0.5) * 1020, z = (rand() - 0.5) * 1020;
    const radial = Math.hypot(x, z);
    if (radial > 485 || radial < 80) continue;
    if (z > 118 && Math.abs(x) < 285) continue;
    if (x > 290 && z > -180) continue;
    const r = queryRoad(x, z);
    if (r.dist < r.halfWidth + 7.2) continue;
    const h = smoothTerrainHeight(x, z, r);
    if (h < 3.6) continue;
    // Higher elevation favors conifers
    if (z > -20 && h < 8.5 && rand() < 0.55) continue;
    spruces.push({ x, y: getTerrainHeight(x, z, r) - 0.2, z, yaw: rand() * Math.PI * 2, sc: 0.78 + rand() * 0.85 });
  }

  // Lush Broadleaf Green Oaks (Horizon Valley, central parkways & foothills)
  attempts = 0;
  while (oaks.length < oakTarget && attempts < oakTarget * 7) {
    attempts++;
    const x = (rand() - 0.5) * 900, z = (rand() - 0.5) * 900;
    const radial = Math.hypot(x, z);
    if (radial > 455 || radial < 76) continue;
    if (z > 128 && Math.abs(x) < 275) continue;
    if (x > 305 && z > -170) continue;
    if (x < -215 && z < 140) continue; // Keep dry red canyon rocky!
    const r = queryRoad(x, z);
    if (r.dist < r.halfWidth + 7.5) continue;
    const h = smoothTerrainHeight(x, z, r);
    if (h < 2.3 || h > 16.5) continue;
    oaks.push({ x, y: getTerrainHeight(x, z, r) - 0.2, z, yaw: rand() * Math.PI * 2, sc: 0.80 + rand() * 0.72 });
  }

  // Tropical Coconut Palms along Golden Beaches & Eastern Coastal Promenade
  attempts = 0;
  while (palms.length < palmTarget && attempts < palmTarget * 8) {
    attempts++;
    const ang = -Math.PI * 0.48 + rand() * Math.PI * 1.25;
    const rad = 315 + rand() * 185;
    const x = Math.cos(ang) * rad, z = Math.sin(ang) * rad;
    const r = queryRoad(x, z), h = smoothTerrainHeight(x, z, r);
    if (h < 0.65 || h > 9.0) continue;
    // Keep Downtown concrete blocks clear of wild beach palms (Downtown sidewalks have structured planters!)
    if (z > 132 && Math.abs(x) < 276) continue;
    if (r.dist < r.halfWidth + 5.8) continue;
    palms.push({ x, y: getTerrainHeight(x, z, r) - 0.15, z, yaw: rand() * Math.PI * 2, sc: 0.85 + rand() * 0.62 });
  }

  // Poly Haven LiDAR Namaqualand Boulders across Canyon, Foothills & Rocky Shores
  attempts = 0;
  while (boulders.length < boulderTarget && attempts < boulderTarget * 6) {
    attempts++;
    const x = (rand() - 0.5) * 1020, z = (rand() - 0.5) * 1020;
    const radial = Math.hypot(x, z);
    if (radial > 515 || radial < 84) continue;
    if (z > 125 && Math.abs(x) < 285) continue;
    const r = queryRoad(x, z);
    if (r.dist < r.halfWidth + 7.8) continue;
    const h = smoothTerrainHeight(x, z, r);
    if (h < 0.8) continue;
    const sc = 0.75 + rand() * 1.65;
    boulders.push({ x, y: getTerrainHeight(x, z, r) - 0.25, z, yaw: rand() * Math.PI * 2, sc, radius: sc * 2.6 });
  }

  // Massive Poly Haven LiDAR Coastal & Canyon Cliff Outcrops (32m rock walls!)
  attempts = 0;
  while (cliffs.length < cliffTarget && attempts < cliffTarget * 25) {
    attempts++;
    const x = (rand() - 0.5) * 1060, z = (rand() - 0.5) * 1060;
    const radial = Math.hypot(x, z);
    if (radial > 520 || radial < 130) continue;
    if (z > 110 && Math.abs(x) < 300) continue;
    // Concentrate dramatic cliff outcrops in West Canyon, North Alpine ridges, and outer coastal edges!
    const inZone = (x < -190 && z < 165) || (z < -190) || (radial > 430);
    if (!inZone) continue;
    const r = queryRoad(x, z);
    if (r.dist < r.halfWidth + 18.5) continue;
    const h = smoothTerrainHeight(x, z, r);
    if (h < 1.2) continue;
    const sc = 0.85 + rand() * 0.95;
    cliffs.push({ x, y: getTerrainHeight(x, z, r) - 0.8, z, yaw: rand() * Math.PI * 2, sc, radius: sc * 8.5 });
  }

  // Loose stones on the canyon roadside, dense at the foot of the slope behind the guardrail.
  // Kept last: they use the same random sequence as everything above
  const stones = [], stoneTarget = density === 'ultra' ? 1500 : (density === 'high' ? 1100 : 400);
  const canyonLoop = MAIN_LOOP.filter((p) => getTerrainBiome(p.x, p.z, p.y) === 'canyon');
  attempts = 0;
  while (stones.length < stoneTarget && attempts < stoneTarget * 4) {
    attempts++;
    const p = canyonLoop[Math.floor(rand() * canyonLoop.length)], t = rand(), side = rand() < 0.5 ? -1 : 1, along = (rand() - 0.5) * 10;
    const off = side * (11.5 + t * t * 15), x = p.x + p.nx * off + p.tx * along, z = p.z + p.nz * off + p.tz * along;
    const r = queryRoad(x, z), kind = rand(), yaw = rand() * Math.PI * 2, sc = 0.75 + rand() * 0.7;
    if (r.dist < r.halfWidth + 1.7) continue;
    const y = getTerrainHeight(x, z, r);
    if (y < 2.3) continue;
    const e = 0.7, sx = (getTerrainHeight(x + e, z) - getTerrainHeight(x - e, z)) / (2 * e), sz = (getTerrainHeight(x, z + e) - getTerrainHeight(x, z - e)) / (2 * e);
    // Ground normal turned into the yaw of the patch, then written as pitch and roll
    const l = Math.hypot(sx, 1, sz), c = Math.cos(yaw), s = Math.sin(yaw), mx = (-sx * c + sz * s) / l, mz = (-sx * s - sz * c) / l;
    stones.push({ x, y, z, yaw, pitch: Math.atan2(mz, 1 / l), roll: -Math.asin(mx), sc, kind: kind < 0.45 ? 'scree_a' : kind < 0.86 ? 'scree_b' : 'stone_slab' });
  }

  return {
    buildings, urbanProps, stones, spruces, oaks, palms, boulders, cliffs, lamps, arches,
    guardrails, railPosts, railJoints, railEnds, chevrons, billboards, trafficLights, bridgePylons,
  };
}
