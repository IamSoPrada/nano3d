#!/usr/bin/env node
/**
 * NANO HORIZON — Dashboard and steering wheel of the BMW (`bmw_dashboard.n3d`). The downloaded model has neither: from the
 * driver's seat one looked through the car at the road. Everything is generated here.
 *
 * - `bmwm4_dash`  : padded top, stitched edge, steering column and the long curved display, in car space
 * - `bmwm4_steer` : steering wheel around its own centre, already tilted like the one in cabins.mjs
 * - `porsche_steer` : the same for the Porsche, whose model has only the upper half of a rim
 *
 * Car space: +x = driver's side, +y = up, +z = forward.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { SIZE, clamp, smooth, mix, hash, fbm, noise, wrap, makeMaps } from './texture-tools.mjs';
import { Mesh, writeGLB, textured } from './mesh-tools.mjs';
import { CABINS } from './cabins.mjs';

const OUT_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), 'assets');
const { wheel: WHEEL, wheelRadius: R, tilt: TILT } = CABINS.bmwm4;

// ---------------------------------------------------------------- textures

// Soft leather: pebbles with dark creases between them
const leatherMaps = makeMaps((u, v) => {
  const n = 64, x = u * n, y = v * n, x0 = Math.floor(x), y0 = Math.floor(y);
  let a = 9, b = 9;
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
    const cx = wrap(x0 + i, n), cy = wrap(y0 + j, n), d = Math.hypot(x0 + i + hash(cx, cy, 1) - x, y0 + j + hash(cx, cy, 2) - y);
    if (d < a) { b = a; a = d; } else if (d < b) b = d;
  }
  const pebble = smooth(0.02, 0.30, b - a), worn = fbm(u, v, 3, 3, 7), l = 0.060 + pebble * 0.022 + (worn - 0.5) * 0.02;
  return { c: [l, l * 0.99, l * 0.98], metal: 0, rough: clamp(0.70 - pebble * 0.10 + (worn - 0.5) * 0.16), ao: 0.75 + pebble * 0.25, h: pebble * 0.5 + worn * 0.1 };
}, 1.2);

// Upper half = instruments, lower half = map and tiles. No figures on them, because the picture does not change
const line = (d, w) => 1 - smooth(w, w + 0.006, Math.abs(d));
const screenMaps = makeMaps((u, v) => {
  const low = v >= 0.5, x = (u - 0.5) * 2.9, y = (low ? 0.75 - v : 0.25 - v) * 2, c = [0.010, 0.012, 0.016];   // y up, -0.5..0.5
  const add = (k, r, g, b) => { c[0] += r * k; c[1] += g * k; c[2] += b * k; };
  if (!low) {
    for (const s of [-1, 1]) {
      const dx = (x - s * 0.86) * s, r = Math.hypot(dx, y), a = Math.atan2(y, dx), on = smooth(-2.2, -2.15, -Math.abs(a));
      const t = clamp((a + 2.2) / 4.4), tick = line(((t * 10) % 1) - 0.5, 0.06) * smooth(0.30, 0.31, r) * (1 - smooth(0.355, 0.36, r));
      add(line(r - 0.40, 0.006) * on, 0.45, 0.5, 0.58); add(tick * on, 0.5, 0.55, 0.6);
      add(line(r - 0.375, 0.014) * on * (t < (s < 0 ? 0.34 : 0.22) ? 1 : 0), s < 0 ? 0.10 : 0.9, s < 0 ? 0.42 : 0.16, s < 0 ? 0.95 : 0.06);
      add(line(y + 0.02, 0.022) * (Math.abs(dx) < 0.07 ? 1 : 0), 0.55, 0.58, 0.62);
    }
    const p = clamp((0.16 - y) / 0.6), half = 0.05 + p * 0.30;                                                  // the road ahead
    if (y < 0.16 && y > -0.42) { add(line(Math.abs(x) - half, 0.008), 0.35, 0.55, 0.8); add(line(x, 0.006) * (((1 / (p + 0.12)) * 1.5) % 1 < 0.5 ? 1 : 0), 0.4, 0.42, 0.45); }
  } else {
    const map = x < 0.45, tile = [Math.floor((x - 0.45) / 0.46), Math.floor((y + 0.5) / 0.5)];
    if (map) {
      add(1, 0.016, 0.022, 0.030); add(smooth(0.60, 0.62, noise(u * 2, v * 2, 5, 5, 33)), 0.0, 0.03, 0.016);
      const a = x * 0.94 + y * 0.34, b = y * 0.94 - x * 0.34;
      for (const [d, w] of [[wrap(a, 0.31) - 0.15, 0.006], [wrap(b, 0.23) - 0.11, 0.006], [b - 0.05 - Math.sin(a * 2.4) * 0.09, 0.016]]) add(line(d, w), 0.09, 0.105, 0.125);
      add(line(b - 0.05 - Math.sin(a * 2.4) * 0.09, 0.011) * (a > -0.5 ? 1 : 0), 0.05, 0.34, 0.80);
      add(1 - smooth(0.035, 0.042, Math.hypot(a + 0.5, b - 0.05 - Math.sin(-1.2) * 0.09)), 0.8, 0.85, 0.9);
    } else {
      const fx = wrap(x - 0.45, 0.46) - 0.23, fy = wrap(y + 0.5, 0.5) - 0.25, box = Math.max(Math.abs(fx) - 0.20, Math.abs(fy) - 0.21), id = tile[0] + tile[1] * 2;
      add(box < 0 ? 1 : 0, 0.030, 0.036, 0.046);
      const hue = [[0.10, 0.40, 0.85], [0.80, 0.30, 0.08], [0.20, 0.60, 0.35], [0.45, 0.48, 0.55]][wrap(id, 4)];
      add(line(Math.hypot(fx, fy - 0.03) - 0.07, 0.010), ...hue); add(line(fy + 0.13, 0.010) * (Math.abs(fx) < 0.11 ? 1 : 0), 0.3, 0.32, 0.35);
    }
  }
  return { c: c.map((k) => clamp(k)), metal: 0, rough: 0.10, h: 0 };
}, 0.1);

// ---------------------------------------------------------------- meshes

const LEATHER = 0, SCREEN = 1, GLOSS = 2, ALU = 3, STITCH = 4;
const sub = (a, b) => a.map((x, i) => x - b[i]), cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); };

/** Smooth surface through at(i, j), i 0..ni, j 0..nj. It looks to (along i) x (along j). loopI / loopJ close it */
function loft(mesh, mat, ni, nj, at, uv, { loopI = false, loopJ = false, flip = false } = {}) {
  const P = (i, j) => at(loopI ? wrap(i, ni) : clamp(i, 0, ni), loopJ ? wrap(j, nj) : clamp(j, 0, nj)), id = [];
  for (let i = 0; i <= ni; i++) for (let j = 0; j <= nj; j++) {
    let di = sub(P(i + 1, j), P(i - 1, j)), dj = sub(P(i, j + 1), P(i, j - 1));
    if (Math.hypot(...dj) < 1e-7) { const e = i < ni ? i + 1 : i - 1; dj = sub(P(e, j + 1), P(e, j - 1)); }              // tip of a closed end
    id.push(mesh.v(mat, P(i, j), unit(cross(di, dj)).map((x) => (flip ? -x : x)), uv(i, j)));
  }
  const k = (i, j) => id[i * (nj + 1) + j];
  for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) { const q = [k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)]; mesh.quad(mat, ...(flip ? q.reverse() : q)); }
}

/** Closed bar with a rounded rectangular section. rings = [{ c, x, y, w, h }]: centre, two axes, half sizes. `flat`: texture lies on the end faces */
function bar(mesh, mat, rings, n = 20, power = 4, tile = 0.16, flat = false) {
  const at = (i, j) => {
    const { c, x, y, w, h } = rings[i], a = j / n * Math.PI * 2, s = (t) => Math.sign(t) * Math.abs(t) ** (2 / power);
    return c.map((q, k) => q + x[k] * w * s(Math.cos(a)) + y[k] * h * s(Math.sin(a)));
  };
  const mid = rings[rings.length >> 1], len = [0];
  for (let i = 1; i < rings.length; i++) len.push(len[i - 1] + Math.hypot(...sub(rings[i].c, rings[i - 1].c)));
  const along = unit(sub(rings.at(-1).c, rings[0].c)), flip = cross(along, mid.x).reduce((s, q, k) => s + q * mid.y[k], 0) < 0;
  // (along) x (around) looks inwards for a right-handed section
  const on = (p, a) => p.reduce((s, q, k) => s + q * a[k], 0) / tile;
  loft(mesh, mat, rings.length - 1, n, at, (i, j) => (flat ? [on(at(i, j % n), mid.x), on(at(i, j % n), mid.y)] : [len[i] / tile, j / n * 4 * (mid.w + mid.h) / tile]), { loopJ: true, flip: !flip });
}

// Section of the dashboard from the windscreen to the knees: [z, y]
const SECTION = [[1.03, 0.985], [0.97, 0.968], [0.86, 0.95], [0.76, 0.942], [0.67, 0.932], [0.61, 0.922], [0.58, 0.908], [0.566, 0.888], [0.564, 0.862], [0.57, 0.83], [0.58, 0.79], [0.61, 0.74], [0.66, 0.69]];

function dash() {
  const m = new Mesh(), NX = 40, HALF = 0.69;
  const len = [0]; for (let i = 1; i < SECTION.length; i++) len.push(len[i - 1] + Math.hypot(SECTION[i][0] - SECTION[i - 1][0], SECTION[i][1] - SECTION[i - 1][1]));
  const top = (x, i) => {
    const [z, y] = SECTION[i], side = smooth(0.45, 0.69, Math.abs(x)), front = smooth(0.95, 0.60, z);
    const hood = smooth(0.24, 0.10, Math.abs(x - WHEEL[0])) * smooth(0.90, 0.64, z) * smooth(0.86, 0.91, y);   // low cowl behind the instruments
    const glass = smooth(0.88, 1.0, z) * 0.034 * (x / 0.6) ** 2;                                              // the foot of the windscreen falls to the sides
    return [x, y + hood * 0.022 - side * 0.012 * front - glass, z + side * 0.05 * front];
  };
  loft(m, LEATHER, NX, SECTION.length - 1, (i, j) => top(HALF - i / NX * 2 * HALF, j), (i, j) => [i / NX * 2 * HALF / 0.16, len[j] / 0.16], { flip: true });
  // Two rows of stitches along the edge
  for (const j of [4, 5]) for (let i = 0; i < 96; i++) {
    const x = -0.66 + i * 1.32 / 95, [, y, z] = top(x, j);
    m.box(STITCH, [x - 0.0042, y - 0.001, z - 0.0009], [x + 0.0042, y + 0.0011, z + 0.0009], 1, 'd');
  }
  // Trim strip under the edge
  bar(m, ALU, Array.from({ length: 25 }, (_, i) => { const x = 0.66 - i * 1.32 / 24, [, y, z] = top(x, 8); return { c: [x, y, z], x: [0, 1, 0], y: [0, 0, 1], w: i % 24 ? 0.004 : 0, h: i % 24 ? 0.004 : 0 }; }), 8);

  // Curved display: one glass from the instruments to the middle, the middle part turned to the driver
  const X0 = 0.545, X1 = -0.15, LEAN = 0.20, H = 0.058, n = 28;
  const centre = (t) => { const x = mix(X0, X1, t); return [x, 0.948, 0.528 - 0.050 * smooth(0.45, 1, t) + 0.012 * Math.sin(Math.min(1, t * 2) * Math.PI)]; };
  const up = [0, Math.cos(LEAN), Math.sin(LEAN)];
  const out = (t) => unit(cross(sub(centre(Math.min(1, t + 0.02)), centre(Math.max(0, t - 0.02))), up));
  const sgn = Math.sign(out(0.5)[2]) * -1, face = (t) => out(t).map((q) => q * sgn);                               // towards the driver
  const ends = [0, 0.0005, 0.003, ...Array.from({ length: n - 1 }, (_, i) => (i + 1) / n), 0.997, 0.9995, 1];
  bar(m, GLOSS, ends.map((t) => { const e = Math.min(t, 1 - t), k = e === 0 ? 0 : e < 0.001 ? 0.9 : 1; return { c: centre(t), x: up, y: face(t), w: H * k, h: 0.007 * k }; }), 24, 7);
  for (const [a, b, v0] of [[0.012, 0.497, 0], [0.503, 0.988, 0.5]])
    loft(m, SCREEN, 14, 1, (i, j) => { const t = mix(a, b, i / 14), f = face(t), c = centre(t); return c.map((q, k) => q + up[k] * (H - 0.006) * (j ? -1 : 1) + f[k] * 0.0078); },
      (i, j) => [mix(0.004, 0.996, i / 14), v0 + (j ? 0.496 : 0.004)], { flip: true });
  // Foot of the display and the steering column
  bar(m, LEATHER, [[0.62, 0], [0.62, 1], [0.54, 1], [0.54, 0]].map(([z, k]) => ({ c: [0.2, 0.905, z], x: [1, 0, 0], y: [0, 1, 0], w: 0.20 * k, h: 0.022 * k })), 20);
  const ax = [0, -Math.sin(TILT), Math.cos(TILT)], v = [0, Math.cos(TILT), Math.sin(TILT)];
  bar(m, GLOSS, [[0.025, 0], [0.025, 0.9], [0.04, 1], [0.12, 1.15], [0.27, 1.3]].map(([d, k]) => ({ c: WHEEL.map((q, i) => q + ax[i] * d), x: [1, 0, 0], y: v, w: 0.040 * k, h: 0.036 * k })), 20, 3);
  return m;
}

function steer() {
  const m = new Mesh(), c = Math.cos(TILT), s = Math.sin(TILT);
  const X = [1, 0, 0], V = [0, c, s], N = [0, -s, c], at = (x, v, w) => [x, v * c - w * s, v * s + w * c];            // w < 0 = towards the driver
  const NR = 56, NT = 14;
  loft(m, LEATHER, NR, NT, (i, j) => {
    const a = i / NR * Math.PI * 2, b = j / NT * Math.PI * 2, flat = 1 - 0.07 * smooth(-0.80, -1, Math.sin(a));
    const thumb = 1 + 0.16 * (smooth(0.35, 0.05, Math.abs(a - 0.55)) + smooth(0.35, 0.05, Math.abs(a - Math.PI + 0.55)));
    const r = R + Math.cos(b) * 0.0155 * thumb; return at(Math.cos(a) * r, Math.sin(a) * r * flat, Math.sin(b) * 0.0175 * thumb);
  }, (i, j) => [i / NR * 7, j / NT * 0.6], { loopI: true, loopJ: true, flip: true });
  // Airbag cover
  bar(m, LEATHER, [[0.030, 0], [0.030, 0.9], [0.015, 1], [-0.004, 1], [-0.014, 0.95], [-0.020, 0.82], [-0.023, 0.5], [-0.024, 0]].map(([w, k]) => ({ c: at(0, -0.006, w), x: X, y: V, w: 0.066 * k, h: 0.056 * k })), 32, 3, 0.16, true);
  bar(m, ALU, [[-0.020, 0], [-0.020, 1], [-0.0255, 1], [-0.0265, 0.9], [-0.0265, 0]].map(([w, k]) => ({ c: at(0, 0, w), x: X, y: V, w: 0.017 * k, h: 0.017 * k })), 28, 2);
  // Spokes: two at the sides with buttons, a double one below
  for (const d of [-1, 1]) {
    bar(m, GLOSS, [[0.045, 0.030], [0.075, 0.026], [0.115, 0.021], [0.150, 0.019], [R - 0.006, 0.022]].map(([x, h]) => ({ c: at(x * d, 0.002, 0.004), x: V, y: N, w: h, h: 0.010 })), 16);
    bar(m, ALU, [[0.080, 0], [0.080, 0.0035], [0.148, 0.0035], [0.148, 0]].map(([x, h]) => ({ c: at(x * d, -0.016, -0.005), x: V, y: N, w: h, h })), 8);
    for (let k = 0; k < 3; k++) bar(m, LEATHER, [[-0.004, 1], [-0.0085, 1], [-0.0095, 0.8], [-0.0095, 0]].map(([w, q]) => ({ c: at((0.090 + k * 0.021) * d, 0.006, w), x: X, y: V, w: 0.0085 * q, h: 0.0095 * q })), 12, 4, 0.16, true);
    bar(m, ALU, [[-0.040, 0.010], [-0.090, 0.008], [-0.130, 0.008], [-R * 0.94, 0.010]].map(([y, h]) => ({ c: at((0.022 + (-0.04 - y) * 0.06) * d, y, 0.004), x: X, y: N, w: h, h: 0.008 })), 12);
  }
  // Coloured mark at twelve o'clock
  bar(m, STITCH, [-1, -0.99, 0.99, 1].map((t) => ({ c: at(t * 0.006, R, 0), x: V, y: N, w: Math.abs(t) === 1 ? 0 : 0.0161, h: Math.abs(t) === 1 ? 0 : 0.0181 })), 14, 2);
  return m;
}

function porscheSteer() {
  const { wheelRadius: r0, tilt } = CABINS.porsche, m = new Mesh(), c = Math.cos(tilt), s = Math.sin(tilt);
  const X = [1, 0, 0], V = [0, c, s], at = (x, v, w) => [x, v * c - w * s, v * s + w * c];
  const NR = 56, NT = 14;
  loft(m, LEATHER, NR, NT, (i, j) => {
    const a = i / NR * Math.PI * 2, b = j / NT * Math.PI * 2, r = r0 + Math.cos(b) * 0.014;
    return at(Math.cos(a) * r, Math.sin(a) * r, Math.sin(b) * 0.0135);
  }, (i, j) => [i / NR * 7, j / NT * 0.6], { loopI: true, loopJ: true, flip: true });
  // Wide cover with a round badge, four spokes from its corners
  bar(m, LEATHER, [[0.034, 0], [0.034, 0.9], [0.020, 1], [0.002, 1], [-0.006, 0.95], [-0.011, 0.84], [-0.013, 0.5], [-0.014, 0]].map(([w, k]) => ({ c: at(0, 0, w), x: X, y: V, w: 0.078 * k, h: 0.050 * k })), 32, 5, 0.16, true);
  bar(m, ALU, [[-0.010, 0], [-0.010, 1], [-0.0155, 1], [-0.0165, 0.9], [-0.0165, 0]].map(([w, k]) => ({ c: at(0, 0, w), x: X, y: V, w: 0.016 * k, h: 0.016 * k })), 28, 2);
  for (const a of [0.20, -0.62, Math.PI - 0.20, Math.PI + 0.62]) {
    const u = [Math.cos(a), Math.sin(a)], side = at(-u[1], u[0], 0);
    bar(m, LEATHER, [[0.050, 0.017, 0.012], [0.085, 0.015, 0.010], [0.130, 0.014, 0.008], [r0 - 0.004, 0.016, 0.006]].map(([d, h, w]) => ({ c: at(u[0] * d, u[1] * d, w), x: side, y: at(0, 0, 1), w: h, h: 0.007 })), 16);
  }
  return m;
}

// ---------------------------------------------------------------- output

const plain = (name, c, rough, metal) => ({ name, pbrMetallicRoughness: { baseColorFactor: [...c, 1], roughnessFactor: rough, metallicFactor: metal } });
const materials = [
  textured('dash_leather', 0),
  textured('dash_screen', 3, { emissiveFactor: [0.55, 0.55, 0.55], emissiveTexture: { index: 3 } }),
  plain('dash_gloss', [0.012, 0.012, 0.013], 0.24, 0), plain('dash_alu', [0.55, 0.56, 0.58], 0.34, 1), plain('dash_stitch', [0.30, 0.022, 0.014], 0.75, 0),
];
const meshes = Object.entries({ bmwm4_dash: dash, bmwm4_steer: steer, porsche_steer: porscheSteer }).map(([name, build]) => ({ name, prims: build().prims() }));
for (const m of meshes) console.log(`  + ${m.name.padEnd(12)} ${m.prims.reduce((s, p) => s + p.data.indices.length / 3, 0)} triangles`);
const glb = path.join(OUT_DIR, '_dashboard_tmp.glb'), images = [...leatherMaps, ...screenMaps];
writeGLB(glb, meshes, materials, images);
if (process.env.KEEP_IMAGES) images.forEach((png, i) => fs.writeFileSync(path.join(process.env.KEEP_IMAGES, `dash-${i}.png`), png));
const report = convertFile(glb, path.join(OUT_DIR, 'bmw_dashboard.n3d'), { texSize: SIZE, quantBits: 12, auditPsnr: true });
fs.unlinkSync(glb);
console.log(`bmw_dashboard.n3d: ${(report.total_bytes / 1024).toFixed(1)} KB`);
