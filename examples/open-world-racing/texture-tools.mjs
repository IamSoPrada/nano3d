/**
 * Small procedural texture kit shared by the asset builders (build-roadside.mjs, build-cars.mjs).
 * Everything repeats at the borders, so the maps tile.
 */
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';

const FFMPEG = ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', '/usr/bin/ffmpeg'].find((p) => fs.existsSync(p)) ?? 'ffmpeg';
export const SIZE = 512;

export const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
export const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };
export const mix = (a, b, t) => a + (b - a) * t;
export const hash = (x, y, s = 0) => {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(s + 1, 1274126177);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
export const wrap = (i, n) => ((i % n) + n) % n;

/** Value noise that repeats after `px` x `py` cells, u and v in 0..1 */
export function noise(u, v, px, py, seed = 0) {
  const x = u * px, y = v * py, x0 = Math.floor(x), y0 = Math.floor(y);
  const fx = x - x0, fy = y - y0, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
  const h = (i, j) => hash(wrap(x0 + i, px), wrap(y0 + j, py), seed);
  return mix(mix(h(0, 0), h(1, 0), sx), mix(h(0, 1), h(1, 1), sx), sy);
}
export const fbm = (u, v, px, py, seed = 0) =>
  noise(u, v, px, py, seed) * 0.53 + noise(u, v, px * 2, py * 2, seed + 7) * 0.27 + noise(u, v, px * 4, py * 4, seed + 13) * 0.14 + noise(u, v, px * 8, py * 8, seed + 29) * 0.06;

const toPng = (rgba) => execFileSync(FFMPEG, [
  '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${SIZE}x${SIZE}`, '-i', '-',
  '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', 'rgb24', '-',
], { input: Buffer.from(rgba), maxBuffer: 32 * 1024 * 1024 });

/** paint(u, v) -> { c: sRGB 0..1, rough, metal, ao, h }; returns albedo, normal and ORM images */
export function makeMaps(paint, strength) {
  const n = SIZE * SIZE, alb = new Uint8Array(n * 4), orm = new Uint8Array(n * 4), nor = new Uint8Array(n * 4), h = new Float32Array(n);
  const b = (v) => Math.round(clamp(v) * 255);
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const i = y * SIZE + x, p = paint((x + 0.5) / SIZE, (y + 0.5) / SIZE);
    alb.set([b(p.c[0]), b(p.c[1]), b(p.c[2]), 255], i * 4);
    orm.set([b(p.ao ?? 1), b(p.rough), b(p.metal), 255], i * 4);
    h[i] = p.h;
  }
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const at = (i, j) => h[wrap(y + j, SIZE) * SIZE + wrap(x + i, SIZE)];
    const dx = (at(-1, 0) - at(1, 0)) * strength, dy = (at(0, 1) - at(0, -1)) * strength, l = Math.hypot(dx, dy, 1);
    nor.set([b(dx / l * 0.5 + 0.5), b(dy / l * 0.5 + 0.5), b(1 / l * 0.5 + 0.5), 255], (y * SIZE + x) * 4);
  }
  return [toPng(alb), toPng(nor), toPng(orm)];
}
