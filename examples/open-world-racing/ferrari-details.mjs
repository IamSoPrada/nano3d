/**
 * Details added to the downloaded Ferrari model by build-cars.mjs (the source has no textures and no calipers):
 * tyres with tread and sidewall relief, yellow brake calipers, clear headlight covers over silver housings.
 */
import { clamp, smooth, mix, fbm, makeMaps } from './texture-tools.mjs';

// Material indices of the source model
const PLASTIC = 2, SILVER = 3, TYRE = 8, GLASS = 9, YELLOW = 16;
/** Added by `prepareFerrari`, last, so the indices used in materials.js stay the same */
export const LAMP_GLASS = 17;

// ---------------------------------------------------------------- tyre

const TYRE_R = 0.36, TYRE_SEGMENTS = 96, TYRE_REPEATS = 4;
// Half of the cross-section, outer bead to the middle of the tread: [x / half width, radius, v]
const PROFILE = [
  [1.00, 0.283, 0.000], [1.03, 0.296, 0.036], [1.03, 0.312, 0.078], [0.985, 0.330, 0.128], [0.93, 0.343, 0.167],
  [0.86, 0.3515, 0.198], [0.76, 0.3575, 0.234], [0.60, TYRE_R, 0.290], [0.20, TYRE_R, 0.430],
];

// Stroke letters in a 1 x 1 box, y up
const GLYPHS = {
  N: [[0, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 1]],
  A: [[0, 0, 0.5, 1], [0.5, 1, 1, 0], [0.22, 0.38, 0.78, 0.38]],
  O: [[0.25, 0, 0.75, 0], [0.75, 0, 1, 0.25], [1, 0.25, 1, 0.75], [1, 0.75, 0.75, 1], [0.75, 1, 0.25, 1], [0.25, 1, 0, 0.75], [0, 0.75, 0, 0.25], [0, 0.25, 0.25, 0]],
  H: [[0, 0, 0, 1], [1, 0, 1, 1], [0, 0.5, 1, 0.5]],
  R: [[0, 0, 0, 1], [0, 1, 0.8, 1], [0.8, 1, 1, 0.82], [1, 0.82, 1, 0.64], [1, 0.64, 0.8, 0.46], [0.8, 0.46, 0, 0.46], [0.5, 0.46, 1, 0]],
  I: [[0.5, 0, 0.5, 1]],
  Z: [[0, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 0]],
};
const TEXT = 'NANO HORIZON';

/** Distance to the lettering, in letter heights. x and y are in letter heights from the lower left corner */
function textDistance(x, y) {
  const w = 0.72, step = 1.02, i0 = Math.floor(x / step);
  let d = 9;
  for (let i = Math.max(0, i0 - 1); i <= Math.min(TEXT.length - 1, i0 + 1); i++) {
    for (const [ax, ay, bx, by] of GLYPHS[TEXT[i]] ?? []) {
      const px = x - i * step - ax * w, py = y - ay, dx = (bx - ax) * w, dy = by - ay;
      const t = clamp((px * dx + py * dy) / (dx * dx + dy * dy));
      d = Math.min(d, Math.hypot(px - dx * t, py - dy * t));
    }
  }
  return d;
}

/** 0 on the rubber, 1 inside a groove of the given half width around `at` */
const groove = (x, at, half, soft) => 1 - smooth(half - soft, half + soft, Math.abs(x - at));
const saw = (x) => Math.abs(x - Math.floor(x) - 0.5);

// u: a quarter of the circumference (0.565 m), v: outer bead, sidewall, tread, sidewall, inner bead
const tyreMaps = () => makeMaps((u, v) => {
  const grain = fbm(u, v, 64, 48, 5), dust = fbm(u, v, 5, 4, 9), side = Math.min(v, 1 - v);
  let cut = 0, raised = 0;
  for (const at of [0.345, 0.452, 0.560, 0.662]) cut = Math.max(cut, groove(v, at, 0.0135, 0.004));
  // Slanted grooves through the outer blocks, they run out on the shoulders; thin sipes between them
  const pitch = 14, lean = (v - 0.5) * 2.6, edge = smooth(0.165, 0.185, side);
  const blocks = v < 0.33 || v > 0.68 ? 1 : 0;
  cut = Math.max(cut, groove(saw(u * pitch + lean), 0, 0.085, 0.03) * edge * blocks);
  if (v > 0.36 && v < 0.645) cut = Math.max(cut, 0.55 * groove(saw(u * pitch * 2 - lean * 1.6), 0, 0.07, 0.035) * (v < 0.44 || v > 0.57 ? 1 : 0));
  // Sidewall: rim protector, lettering (outer side only), fine ribs
  raised = Math.max(raised, 0.8 * groove(side, 0.022, 0.008, 0.004));
  if (v < 0.5) {
    const size = 0.052, x = (u - 0.10) * 0.565 / (size * 0.384), y = (v - 0.062) / size;
    raised = Math.max(raised, 1 - smooth(0.075, 0.125, textDistance(x, y)));
  }
  const ribs = groove(saw(side * 150), 0, 0.2, 0.15) * (smooth(0.126, 0.130, side) - smooth(0.150, 0.154, side)) * 0.35;
  const tread = smooth(0.17, 0.22, side);
  let l = mix(0.168, 0.196, tread) + (grain - 0.5) * 0.035 + (dust - 0.5) * 0.03 + raised * 0.030;
  l *= 1 - cut * 0.55;
  return {
    c: [l * 1.01, l, l * 0.985],
    rough: clamp(mix(0.72, 0.90, tread) + (grain - 0.5) * 0.12 - raised * 0.08),
    metal: 0, ao: 1 - cut * 0.7, h: raised * 0.5 + ribs + grain * 0.10 - cut * 1.6,
  };
}, 1.1);

/** New tyre around the hub origin. `side` is +1 when the outer side faces +X */
function buildTyre(src, side) {
  let out = -9, inn = 9;
  for (let i = 0; i < src.positions.length; i += 3) { out = Math.max(out, src.positions[i] * side); inn = Math.min(inn, src.positions[i] * side); }
  const mid = (out + inn) / 2, half = (out - inn) / 2;
  const rings = [...PROFILE.map(([x, r, v]) => [mid + x * half, r, v]), ...PROFILE.toReversed().map(([x, r, v]) => [mid - x * half, r, 1 - v])];
  const nr = rings.length, cols = TYRE_SEGMENTS + 1, n = nr * cols;
  const d = { positions: new Float32Array(n * 3), normals: new Float32Array(n * 3), uvs: new Float32Array(n * 2), indices: new Uint32Array((nr - 1) * TYRE_SEGMENTS * 6) };
  for (let j = 0; j < nr; j++) {
    const a = rings[Math.max(0, j - 1)], b = rings[Math.min(nr - 1, j + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const nx = (b[1] - a[1]) / l, nrad = (a[0] - b[0]) / l, [x, r, v] = rings[j];
    for (let i = 0; i < cols; i++) {
      const t = i / TYRE_SEGMENTS * Math.PI * 2, c = Math.cos(t), s = -side * Math.sin(t), k = j * cols + i;
      d.positions.set([x * side, r * c, r * s], k * 3);
      d.normals.set([nx * side, nrad * c, nrad * s], k * 3);
      d.uvs.set([i / TYRE_SEGMENTS * TYRE_REPEATS, v], k * 2);
    }
  }
  let o = 0;
  for (let j = 0; j < nr - 1; j++) for (let i = 0; i < TYRE_SEGMENTS; i++) {
    const a = j * cols + i, b = a + 1, c = a + cols, e = c + 1;
    d.indices.set([a, b, c, b, e, c], o); o += 6;
  }
  return d;
}

// ---------------------------------------------------------------- brake caliper

/** Six-piston caliper over the disc: an arc block with sloped edges, a stepped face and two pad pins */
function buildCaliper(side, x0, x1, centre) {
  const pos = [], nor = [], idx = [];
  const at = (x, r, t) => [x * side, r * Math.sin(t), r * Math.cos(t)];
  const quad = (a, b, c, e) => { // flat face, corners counter-clockwise from outside for side = +1
    const u = b.map((v, i) => v - a[i]), w = e.map((v, i) => v - a[i]);
    let m = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    const l = Math.hypot(...m) || 1; m = m.map((v) => v / l * side);
    const k = pos.length / 3;
    for (const p of [a, b, c, e]) { pos.push(...p); nor.push(...m); }
    idx.push(...(side > 0 ? [k, k + 1, k + 2, k, k + 2, k + 3] : [k, k + 2, k + 1, k, k + 3, k + 2]));
  };
  // Cross-section (x, r) as a loop, counter-clockwise when seen from +theta
  const arc = (section, t0, t1, steps) => {
    const n = section.length, c = section.reduce((s, p) => [s[0] + p[0] / n, s[1] + p[1] / n], [0, 0]);
    const ring = (t, k) => section.map(([x, r]) => at(mix(c[0], x, k), mix(c[1], r, k), t));
    const rows = [ring(t0, 0.82), ...Array.from({ length: steps + 1 }, (_, i) => ring(mix(t0 + 0.035, t1 - 0.035, i / steps), 1)), ring(t1, 0.82)];
    for (let i = 0; i < rows.length - 1; i++) for (let j = 0; j < n; j++) quad(rows[i][j], rows[i][(j + 1) % n], rows[i + 1][(j + 1) % n], rows[i + 1][j]);
    for (let j = 1; j < n - 1; j++) { quad(rows[0][0], rows[0][j + 1], rows[0][j], rows[0][0]); const e = rows.at(-1); quad(e[0], e[j], e[j + 1], e[0]); }
  };
  const box = (a0, a1, r0, r1, c) => [[a0, r0 + c], [a0 + c, r0], [a1 - c, r0], [a1, r0 + c], [a1, r1 - c], [a1 - c, r1], [a0 + c, r1], [a0, r1 - c]].toReversed();
  const half = 0.62;
  arc(box(x0, x1 - 0.010, 0.138, 0.219, 0.010), centre - half, centre + half, 12);
  arc(box(x1 - 0.016, x1, 0.150, 0.208, 0.006), centre - half + 0.07, centre - 0.05, 6); // two raised piston housings
  arc(box(x1 - 0.016, x1, 0.150, 0.208, 0.006), centre + 0.05, centre + half - 0.07, 6);
  return { positions: new Float32Array(pos), normals: new Float32Array(nor), uvs: new Float32Array(pos.length / 3 * 2), indices: new Uint32Array(idx) };
}

// ---------------------------------------------------------------- hooks for compileVehicle

/** Registers the new images and materials in the loaded glTF before anything is built */
export function prepareFerrari(gltf, images) {
  const first = images.length;
  images.push(...tyreMaps().map((bytes) => ({ bytes, mimeType: 'image/png' })));
  gltf.textures = [...(gltf.textures ?? []), 0, 1, 2].map((t, i) => (typeof t === 'number' ? { source: first + t } : t));
  const t = gltf.textures.length - 3;
  Object.assign(gltf.materials[TYRE], {
    pbrMetallicRoughness: { baseColorTexture: { index: t }, metallicRoughnessTexture: { index: t + 2 } },
    normalTexture: { index: t + 1 }, occlusionTexture: { index: t + 2 },
  });
  if (gltf.materials.length !== LAMP_GLASS) throw new Error(`ferrari.glb has ${gltf.materials.length} materials, expected ${LAMP_GLASS}`);
  gltf.materials.push({ name: 'Headlight_Glass', pbrMetallicRoughness: {} });
}

/** Moves the triangles that `inside(centre)` accepts to another material */
function splitMaterial(list, from, to, inside) {
  for (const it of list.filter((e) => e.matIdx === from)) {
    const { positions: p, indices } = it.data, keep = [], moved = [];
    for (let i = 0; i < indices.length; i += 3) {
      const t = [indices[i], indices[i + 1], indices[i + 2]];
      (inside([0, 1, 2].map((a) => (p[t[0] * 3 + a] + p[t[1] * 3 + a] + p[t[2] * 3 + a]) / 3)) ? moved : keep).push(...t);
    }
    if (!moved.length) continue;
    it.data = { ...it.data, indices: new Uint32Array(keep) };
    list.push({ matIdx: to, data: { ...it.data, indices: new Uint32Array(moved) } });
  }
}
const inHeadlight = ([x, y, z]) => Math.abs(x) > 0.59 && Math.abs(x) < 0.86 && y > 0.54 && y < 0.81 && z > 1.42 && z < 2.08;

/** Runs after the wheels are centred on their hubs. Body and glass are in car space: +Z front, metres */
export function refineFerrari(buckets) {
  for (const it of buckets.body) if (it.matIdx === TYRE) it.matIdx = PLASTIC; // grilles and wipers shared the tyre material
  splitMaterial(buckets.body, PLASTIC, SILVER, inHeadlight);
  splitMaterial(buckets.glass, GLASS, LAMP_GLASS, inHeadlight);
  for (const k of ['fl', 'fr', 'rl', 'rr']) {
    const side = k[1] === 'l' ? 1 : -1, front = k[0] === 'f', wheel = buckets[`wheel_${k}`];
    for (const it of wheel) {
      it.data = it.matIdx === TYRE ? buildTyre(it.data, side) : { ...it.data, uvs: new Float32Array(it.data.uvs.length) };
    }
    // Front calipers sit behind the axle, rear ones in front of it, both a little above the hub
    const centre = front ? Math.PI - 0.30 : 0.30;
    buckets[`caliper_${k}`] = [{ matIdx: YELLOW, data: front ? buildCaliper(side, -0.030, 0.082, centre) : buildCaliper(side, -0.015, 0.096, centre) }];
  }
}
