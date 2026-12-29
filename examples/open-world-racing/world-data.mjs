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

export const STUNT_RAMPS = [
  { name: 'Central Stunt Launch',   x:    0, z:   16, yaw: 0.0,         length: 18, width: 8.5, height: 4.4 },
  { name: 'Central Reverse Jump',   x:    0, z:  -16, yaw: Math.PI,     length: 18, width: 8.5, height: 4.4 },
  { name: 'Coastal Overlook Jump',  x:  390, z:  -32, yaw: Math.PI,     length: 16, width: 7.5, height: 3.6 },
  { name: 'Downtown Boulevard Fly', x:  -65, z:  276, yaw: Math.PI * 0.5, length: 16, width: 7.5, height: 3.4 },
  { name: 'Canyon Crest Launch',    x: -366, z:   92, yaw: 0.12,        length: 16, width: 7.5, height: 3.8 },
];

export const RACE_CHECKPOINTS = (() => {
  const count = 14;
  const out = [];
  for (let i = 0; i < count; i++) {
    const idx = Math.floor(((i + 0.5) / count) * MAIN_LOOP.length) % MAIN_LOOP.length;
    const p = MAIN_LOOP[idx];
    out.push({
      index: i, x: p.x, y: p.y, z: p.z,
      yaw: Math.atan2(p.tx, p.tz), tx: p.tx, tz: p.tz, radius: 15.5,
    });
  }
  return out;
})();

export function smoothstep(e0, e1, x) {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * Fast spatial query over all road segments (including exact red-white apex rumble curb band!).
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
    onCurb: dist >= bestHW * 0.87 && dist <= bestHW + 0.35,
    onShoulder: dist <= bestHW + 3.4,
    tx: bestTx, tz: bestTz, segId: bestSegId,
  };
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

export function getTerrainHeight(x, z) {
  const baseH = rawIslandHeight(x, z);
  const r = queryRoad(x, z);
  const blend = 1.0 - smoothstep(r.halfWidth + 1.5, r.halfWidth + 24.0, r.dist);
  const underRoad = 1.0 - smoothstep(r.halfWidth - 0.5, r.halfWidth + 2.0, r.dist);
  const blended = baseH * (1.0 - blend) + r.roadY * blend;
  return blended - underRoad * 0.08;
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
 * Exact drivable surface height (max of terrain, paved asphalt, curbs, stunt ramps) + tactile surface metadata.
 */
export function getWorldSurface(x, z) {
  const road = queryRoad(x, z);
  let y = getTerrainHeight(x, z);
  const biome = getTerrainBiome(x, z, y);
  let surface = biome === 'urban' ? 'concrete' : (biome === 'sand' ? 'sand' : 'offroad');

  if (road.onRoad) {
    y = Math.max(y, road.roadY + 0.06);
    // Subtle 2.5cm raised red-white FIA rumble curb vibration bump!
    if (road.onCurb) {
      y += 0.025 + Math.sin(x * 2.2 + z * 2.2) * 0.012;
      surface = 'curb';
    } else {
      surface = 'asphalt';
    }
  } else if (Math.hypot(x, z) < 49) {
    y = Math.max(y, 3.22);
    surface = 'asphalt';
  }

  for (let i = 0; i < STUNT_RAMPS.length; i++) {
    const rp = STUNT_RAMPS[i];
    const dx = x - rp.x, dz = z - rp.z;
    const c = Math.cos(rp.yaw), s = Math.sin(rp.yaw);
    const lx = dx * c - dz * s;
    const lz = dx * s + dz * c;
    const halfW = rp.width * 0.5, halfL = rp.length * 0.5;
    if (Math.abs(lx) <= halfW && Math.abs(lz) <= halfL) {
      const base = getTerrainHeight(rp.x, rp.z);
      const u = (lz + halfL) / rp.length;
      const rampY = base + (u * u * 0.35 + u * 0.65) * rp.height;
      if (rampY > y) {
        y = rampY;
        surface = 'ramp';
      }
    }
  }

  return { y, surface, road, biome };
}

export function getSurfaceNormal(x, z, out = [0, 1, 0]) {
  const e = 0.75;
  const hL = getWorldSurface(x - e, z).y;
  const hR = getWorldSurface(x + e, z).y;
  const hD = getWorldSurface(x, z - e).y;
  const hU = getWorldSurface(x, z + e).y;
  const nx = hL - hR, ny = 2 * e, nz = hD - hU;
  const len = Math.hypot(nx, ny, nz) || 1;
  out[0] = nx / len; out[1] = ny / len; out[2] = nz / len;
  return out;
}

export function getDistrictName(x, z) {
  if (Math.hypot(x, z) < 78) return 'Центральная арена';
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
  const spruces = [];
  const oaks = [];
  const palms = [];
  const boulders = [];
  const cliffs = [];
  const lamps = [];
  const arches = [];
  const guardrails = [];
  const chevrons = [];
  const billboards = [];
  const trafficLights = [];
  const bridgePylons = [];

  // 1. Real 20k-Tri CC0 Multi-Architecture Downtown Skyline + Oceanfront Luxury Beach Resorts!
  //    Uses 5 genuinely distinct artist-authored architectures (`bldg_artdeco`, `bldg_office`,
  //    `bldg_futuristic`, `bldg_hotel`, `bldg_resort`) spaced cleanly on a 38m city grid so
  //    ZERO buildings ever overlap or clip into roads!
  const bldgCatalog = [
    { kind: 'bldg_artdeco',    halfFoot: 7.5,  minSy: 0.85, maxSy: 1.25 },
    { kind: 'bldg_office',     halfFoot: 11.8, minSy: 0.85, maxSy: 1.28 },
    { kind: 'bldg_futuristic', halfFoot: 14.5, minSy: 0.88, maxSy: 1.22 },
    { kind: 'bldg_hotel',      halfFoot: 13.0, minSy: 0.85, maxSy: 1.18 },
    { kind: 'bldg_resort',     halfFoot: 18.2, minSy: 0.92, maxSy: 1.12 },
  ];

  for (let gx = -266; gx <= 266; gx += 38) {
    for (let gz = 148; gz <= 356; gz += 38) {
      const x = gx + (rand() - 0.5) * 5;
      const z = gz + (rand() - 0.5) * 5;
      if (Math.hypot(x, z) < 96) continue;
      const h = getTerrainHeight(x, z);
      if (h < 1.35) continue;

      const r = queryRoad(x, z);
      // Downtown core (near boulevard center) gets tall skyscrapers; outer ring gets hotels!
      const isCore = Math.abs(x) < 155 && z > 170 && z < 320;
      const roll = rand();
      let spec;
      if (isCore) {
        spec = roll < 0.28 ? bldgCatalog[0]
          : roll < 0.56 ? bldgCatalog[1]
          : roll < 0.78 ? bldgCatalog[2]
          : bldgCatalog[3];
      } else {
        spec = roll < 0.20 ? bldgCatalog[0]
          : roll < 0.44 ? bldgCatalog[1]
          : roll < 0.66 ? bldgCatalog[2]
          : bldgCatalog[3];
      }

      const sx = 0.88 + rand() * 0.24;
      const sy = spec.minSy + rand() * (spec.maxSy - spec.minSy);
      const sz = 0.88 + rand() * 0.24;
      const footprintR = spec.halfFoot * Math.max(sx, sz);
      if (r.dist < r.halfWidth + footprintR + 5.2) continue;

      const yaw = Math.floor(rand() * 4) * (Math.PI * 0.5);
      buildings.push({
        kind: spec.kind,
        x, y: h - 0.15, z, yaw, sx, sy, sz,
        radius: footprintR * 0.92,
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
        sx: 1.0, sy: 1.0, sz: 1.0, radius: 17.5,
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
  for (const [tx, tz, yaw] of [
    [11, 265, Math.PI], [-11, 289, 0],
    [10, 62, Math.PI], [-10, -62, 0],
    [62, -10, -Math.PI * 0.5], [-62, 10, Math.PI * 0.5],
  ]) {
    trafficLights.push({ x: tx, y: getTerrainHeight(tx, tz), z: tz, yaw });
  }

  // 3. Coastal Suspension Bridge Pylons framing the Eastern Oceanfront Promenade!
  for (const idx of [66, 82, 98]) {
    const p = MAIN_LOOP[idx % MAIN_LOOP.length];
    bridgePylons.push({ x: p.x, y: p.y, z: p.z, yaw: Math.atan2(p.tx, p.tz) });
  }

  // 4. Real 20k-Tri Steel Highway Guardrails & Apex Chevron Curve Warning Signs!
  for (let i = 0; i < MAIN_LOOP.length; i++) {
    const p = MAIN_LOOP[i];
    const next = MAIN_LOOP[(i + 1) % MAIN_LOOP.length];
    const segLen = Math.hypot(next.x - p.x, next.z - p.z);
    const yaw = Math.atan2(next.x - p.x, next.z - p.z);
    const mx = (p.x + next.x) * 0.5, my = (p.y + next.y) * 0.5, mz = (p.z + next.z) * 0.5;
    const pitch = -Math.asin(Math.max(-0.4, Math.min(0.4, (next.y - p.y) / Math.max(1, segLen))));

    const nearJunction =
      (Math.abs(mx) < 28 && mz > 240) ||
      (Math.abs(mx - 42) < 32 && mz < -315) ||
      (mx < -325 && Math.abs(mz - 15) < 30) ||
      (mx > 345 && Math.abs(mz + 45) < 30);
    const needsOuter = !nearJunction && (p.y > 4.5 || p.x > 290 || p.x < -270 || p.z < -200);
    if (needsOuter) {
      const side = 1; // TRUE outer cliff/ocean edge of CCW loop!
      guardrails.push({
        x: mx + p.nx * 10.5 * side, y: my, z: mz + p.nz * 10.5 * side,
        yaw, pitch, len: segLen + 0.35,
      });
    }
    if (Math.abs(p.curv) > 0.14 && i % 2 === 0) {
      const outSide = p.curv > 0 ? -1 : 1;
      chevrons.push({
        x: p.x + p.nx * 11.4 * outSide,
        y: p.y,
        z: p.z + p.nz * 11.4 * outSide,
        yaw: Math.atan2(-p.tx, -p.tz) + outSide * 0.35,
      });
    }
  }

  // 5. Real 20k-Tri Double-Arm Highway Street Lamps along MAIN_LOOP
  for (let i = 0; i < MAIN_LOOP.length; i += 4) {
    const p = MAIN_LOOP[i];
    const side = (i & 4) ? 1 : -1;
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
    const h = getTerrainHeight(x, z);
    if (h < 3.6) continue;
    // Higher elevation favors conifers
    if (z > -20 && h < 8.5 && rand() < 0.55) continue;
    spruces.push({ x, y: h - 0.2, z, yaw: rand() * Math.PI * 2, sc: 0.78 + rand() * 0.85 });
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
    const h = getTerrainHeight(x, z);
    if (h < 2.3 || h > 16.5) continue;
    oaks.push({ x, y: h - 0.2, z, yaw: rand() * Math.PI * 2, sc: 0.80 + rand() * 0.72 });
  }

  // Tropical Coconut Palms along Golden Beaches & Eastern Coastal Promenade
  attempts = 0;
  while (palms.length < palmTarget && attempts < palmTarget * 8) {
    attempts++;
    const ang = -Math.PI * 0.48 + rand() * Math.PI * 1.25;
    const rad = 315 + rand() * 185;
    const x = Math.cos(ang) * rad, z = Math.sin(ang) * rad;
    const h = getTerrainHeight(x, z);
    if (h < 0.65 || h > 9.0) continue;
    const r = queryRoad(x, z);
    if (r.dist < r.halfWidth + 5.8) continue;
    palms.push({ x, y: h - 0.15, z, yaw: rand() * Math.PI * 2, sc: 0.85 + rand() * 0.62 });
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
    const h = getTerrainHeight(x, z);
    if (h < 0.8) continue;
    const sc = 0.75 + rand() * 1.65;
    boulders.push({ x, y: h - 0.25, z, yaw: rand() * Math.PI * 2, sc, radius: sc * 2.6 });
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
    const h = getTerrainHeight(x, z);
    if (h < 1.2) continue;
    const sc = 0.85 + rand() * 0.95;
    cliffs.push({ x, y: h - 0.8, z, yaw: rand() * Math.PI * 2, sc, radius: sc * 8.5 });
  }

  return {
    buildings, spruces, oaks, palms, boulders, cliffs, lamps, arches,
    guardrails, chevrons, billboards, trafficLights, bridgePylons,
  };
}
