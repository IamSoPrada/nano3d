/**
 * Race gate for build-roadside.mjs: a steel truss across the road with a yellow vinyl banner, in the lettering of the menu.
 *
 * - `gate_frame`  : two truss legs on ballast blocks and the truss beam, 25 m wide
 * - `gate_1`..`gate_13`, `gate_finish` : banner with the number of the checkpoint, "ГРАН-ТУР" on the back
 * - `gate_lights` : LED tubes, shown only on the next gate
 *
 * Cars drive through towards +Z, so the front of the banner looks to -Z. Chrome draws the letters from the fonts of the menu.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { findChrome } from '../../test/find-chrome.mjs';
import { SIZE, clamp, mix, smooth, fbm, makeMaps } from './texture-tools.mjs';
import { Mesh } from './mesh-tools.mjs';

// ---------------------------------------------------------------- lettering

const ROW = 96, DIGIT = SIZE / 5;
const ROWS = ['ЧЕКПОИНТ', 'ГРАН-ТУР', 'ФИНИШ'];

/** Ink coverage 0..1 of the lettering sheet: three words, then the digits 0-4 and 5-9 */
function drawLetters() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nano3d-gate-'));
  const font = (name) => `url(data:font/woff2;base64,${fs.readFileSync(new URL(`./assets/fonts/${name}.woff2`, import.meta.url)).toString('base64')})`;
  const at = (x, y, text) => `<b style="left:${x}px;top:${y}px">${text}</b>`;
  const html = `<!doctype html><meta charset="utf-8"><style>
    @font-face { font-family: G; src: ${font('sofia-extra-latin')}; font-weight: 800 900; }
    @font-face { font-family: G; src: ${font('sofia-extra-cyrillic')}; font-weight: 800 900; unicode-range: U+0400-045F; }
    body { margin: 0; background: #fff; } b { position: absolute; font: 900 108px/${ROW}px G; }</style>
    ${ROWS.map((t, i) => at(6, i * ROW, t)).join('')}${[...'0123456789'].map((d, i) => at((i % 5) * DIGIT + 20, (3 + Math.floor(i / 5)) * ROW, d)).join('')}`;
  const page = path.join(dir, 'letters.html'), png = path.join(dir, 'letters.png');
  fs.writeFileSync(page, html);
  try {
    execFileSync(findChrome(), ['--headless=new', '--no-first-run', `--user-data-dir=${path.join(dir, 'profile')}`, '--hide-scrollbars', '--force-device-scale-factor=2',
      `--window-size=${SIZE},${SIZE}`, '--virtual-time-budget=3000', `--screenshot=${png}`, `file://${page}`], { stdio: 'ignore', timeout: 30000 });
    const gray = execFileSync('ffmpeg', ['-v', 'error', '-i', png, '-vf', `scale=${SIZE}:${SIZE}:flags=area`, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], { maxBuffer: 1 << 24 });
    return Float32Array.from(gray, (g) => 1 - g / 255);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
}
const ink = drawLetters();

/** Pixel box of the ink inside a cell */
function inkBox(x0, x1, row) {
  let a = x1, b = x0;
  for (let y = row * ROW; y < (row + 1) * ROW; y++) for (let x = Math.ceil(x0); x < Math.floor(x1); x++) if (ink[y * SIZE + x] > 0.4) { a = Math.min(a, x); b = Math.max(b, x + 1); }
  if (b <= a) throw new Error(`Race gate: no ink in row ${row}`);
  return { x0: a, x1: b, row };
}
const WORDS = ROWS.map((_, i) => inkBox(0, SIZE, i));
const DIGITS = Array.from({ length: 10 }, (_, i) => inkBox((i % 5) * DIGIT, (i % 5 + 1) * DIGIT, 3 + Math.floor(i / 5)));

/** Printed vinyl: yellow of the menu, soft folds, a little road dust */
export const gateMaps = makeMaps((u, v) => {
  const k = ink[Math.min(SIZE - 1, Math.floor(v * SIZE)) * SIZE + Math.min(SIZE - 1, Math.floor(u * SIZE))];
  const dirt = smooth(0.45, 0.95, fbm(u, v, 5, 5, 211)) * 0.22, fold = fbm(u, v, 3, 5, 221);
  const c = [1.0, 0.70, 0.07].map((y, i) => mix(mix(y, [0.08, 0.067, 0.06][i], k), [0.42, 0.36, 0.28][i], dirt));
  return { c, metal: 0, rough: clamp(0.46 + dirt * 0.6), h: fold * 1.6 };
}, 1.2);

// ---------------------------------------------------------------- meshes

export const GATE_X = 12.6;
const BEAM_Y = 7.0, HALF = 0.25, BAY = 0.9, BANNER_Y0 = 6.15, BANNER_H = 1.7, BANNER_HALF = 7.2, SLANT = 0.35;

function tube(g, m, a, b, r, n = 6) {
  const d = b.map((q, i) => q - a[i]), len = Math.hypot(...d), w = d.map((q) => q / len);
  const cross = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  let e1 = cross(w, Math.abs(w[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]);
  const l = Math.hypot(...e1); e1 = e1.map((q) => q / l);
  const e2 = cross(w, e1);
  const ring = (c, v) => Array.from({ length: n + 1 }, (_, i) => {
    const t = i / n * Math.PI * 2, nr = e1.map((q, k) => q * Math.cos(t) + e2[k] * Math.sin(t));
    return g.v(m, c.map((q, k) => q + nr[k] * r), nr, [i / n * 0.25, v]);
  });
  const A = ring(a, 0), B = ring(b, len / 1.1);
  for (let i = 0; i < n; i++) g.quad(m, A[i], A[i + 1], B[i + 1], B[i]);
}

/** Square truss: at(t, a, b) places the point t metres along it, a and b are the section axes */
function truss(g, m, len, at) {
  const corners = [[-HALF, -HALF], [HALF, -HALF], [HALF, HALF], [-HALF, HALF]], bays = Math.round(len / BAY);
  for (const [a, b] of corners) tube(g, m, at(0, a, b), at(len, a, b), 0.03, 8);
  for (let s = 0; s < 4; s++) {
    const p = corners[s], q = corners[(s + 1) % 4];
    for (let i = 0; i < bays; i++) {
      const [f, t] = (i + s) & 1 ? [q, p] : [p, q];
      tube(g, m, at(i / bays * len, ...f), at((i + 1) / bays * len, ...t), 0.014, 5);
    }
  }
}

/** Upright quad facing -Z (side -1) or +Z (side 1). t runs to the right of the viewer, k is the slant */
function panel(g, m, side, z, t0, t1, y0, y1, [u0, u1, v0, v1], k0 = 0, k1 = 0) {
  const p = (t, y) => [side * t, y, side * z];
  g.face(m, [p(t0, y0), p(t1, y0), p(t1 + k1, y1), p(t0 + k0, y1)], [[u0, v1], [u1, v1], [u1, v0], [u0, v0]]);
}

// Free vinyl to the right of "ФИНИШ"
const PLAIN = [(WORDS[2].x1 + 12) / SIZE, 1 - 6 / SIZE, (2 * ROW + 4) / SIZE, (3 * ROW - 4) / SIZE];

function banner(mats, front) {
  const g = new Mesh(), scale = BANNER_H / ROW, y1 = BANNER_Y0 + BANNER_H;
  for (const [side, cells] of [[-1, front], [1, [WORDS[1]]]]) {
    const PAD = 3, GAP = 16, widths = cells.map((c) => (c.x1 - c.x0 + PAD * 2) * scale);
    const total = widths.reduce((a, b) => a + b, 0) + (cells.length > 1 ? GAP * scale : 0);
    const plain = (a, b, k0 = 0, k1 = 0) => panel(g, mats.vinyl, side, 0.30, a, b, BANNER_Y0, y1, PLAIN, k0, k1);
    let t = -total / 2;
    const left = t;
    cells.forEach((c, i) => {
      if (i === 1) { plain(t, t + GAP * scale); t += GAP * scale; }
      panel(g, mats.vinyl, side, 0.30, t, t + widths[i], BANNER_Y0, y1, [(c.x0 - PAD) / SIZE, (c.x1 + PAD) / SIZE, c.row * ROW / SIZE, (c.row + 1) * ROW / SIZE]);
      t += widths[i];
    });
    const n = Math.ceil((BANNER_HALF + left) / 2.4);
    for (let i = 0; i < n; i++) {
      const w = (BANNER_HALF + left) / n, a = -BANNER_HALF + i * w;
      plain(a, a + w, i ? 0 : SLANT, 0);
      plain(-a - w, -a, 0, i ? 0 : -SLANT);
    }
    // Slanted dashes of the menu on both ends
    for (let i = 0; i < 3; i++) for (const s of [-1, 1]) {
      const c = s * (BANNER_HALF - 0.95 - i * 0.5);
      panel(g, mats.dark, side, 0.306, c - 0.16, c + 0.16, BANNER_Y0 + 0.42, y1 - 0.42, [0, 1, 0, 1], 0.17, 0.17);
    }
  }
  return g;
}

function frame(mats) {
  const g = new Mesh(), top = BEAM_Y + HALF;
  truss(g, mats.steel, GATE_X * 2 - HALF * 2, (t, a, b) => [t - GATE_X + HALF, BEAM_Y + a, b]);
  for (const s of [-1, 1]) {
    const x = s * GATE_X;
    truss(g, mats.steel, top - 0.3, (t, a, b) => [x + a, 0.3 + t, -b]);
    g.box(mats.dark, [x - 0.7, -0.9, -0.7], [x + 0.7, 0.38, 0.7], 1, 'd');
    g.box(mats.steel, [x - 0.36, 0.38, -0.36], [x + 0.36, 0.40, 0.36], 0.9, 'd');
    // Vinyl sleeve with slanted dashes
    for (const side of [-1, 1]) {
      panel(g, mats.vinyl, side, 0.30, side * x - 0.30, side * x + 0.30, 0.9, 3.3, PLAIN);
      for (let i = 0; i < 3; i++) panel(g, mats.dark, side, 0.305, side * x - 0.30, side * x + 0.30, 1.05 + i * 0.75, 1.40 + i * 0.75, [0, 1, 0, 1]);
      const q = x + side * 0.30, z = side * 0.30;
      g.face(mats.vinyl, [[q, 0.9, z], [q, 0.9, -z], [q, 3.3, -z], [q, 3.3, z]], [[PLAIN[0], PLAIN[3]], [PLAIN[1], PLAIN[3]], [PLAIN[1], PLAIN[2]], [PLAIN[0], PLAIN[2]]]);
    }
  }
  return g;
}

function lights(mats) {
  const g = new Mesh(), r = 0.045, inner = GATE_X - HALF - 0.08;
  for (const s of [-1, 1]) g.box(mats.led, [s * inner - r, 0.6, -0.34], [s * inner + r, 6.55, -0.34 + 2 * r]);
  g.box(mats.led, [-inner, 6.02, -0.34], [inner, 6.02 + 2 * r, -0.34 + 2 * r]);
  return g;
}

/** @param {{ steel: number, vinyl: number, dark: number, led: number }} mats  Material indices */
export function gateMeshes(mats) {
  const out = { gate_frame: () => frame(mats), gate_lights: () => lights(mats), gate_finish: () => banner(mats, [WORDS[2]]) };
  for (let n = 1; n <= 13; n++) {
    // Both digits of a number share one cell height, so they only need their own boxes
    out[`gate_${n}`] = () => banner(mats, [WORDS[0], ...[...String(n)].map((d) => DIGITS[d])]);
  }
  return out;
}
