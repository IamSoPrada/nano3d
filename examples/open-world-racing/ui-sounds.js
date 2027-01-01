/**
 * NANO HORIZON — sounds of the menu and of the race, rendered once while the game loads (no files, no downloads).
 *
 * Three materials, the same in every sound: dry switch clicks, struck metal bars and passing air.
 * Pure math on Float32Arrays, so the tests can check levels and clicks without a browser.
 */
export const UI_SOUND_RATE = 48000;
const RATE = UI_SOUND_RATE, TAU = Math.PI * 2;

function noise(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2147483648 - 1; };
}

/** Struck metal bar: a pure tone with two short inharmonic overtones, `dur` is the time to fall by 60 dB */
function bar(b, at, freq, dur, vol) {
  for (const [ratio, amp, len] of [[1, 1, 1], [2.756, 0.22, 0.45], [5.404, 0.09, 0.2]]) {
    const f = freq * ratio, k = 6.9 / (dur * len), i0 = Math.round(at * RATE), n = Math.min(b.length - i0, Math.round(dur * len * RATE));
    for (let i = 0; i < n; i++) {
      const t = i / RATE;
      b[i0 + i] += Math.sin(TAU * f * t) * Math.exp(-k * t) * Math.min(1, t / 0.0015) * amp * vol;
    }
  }
}

/** Low hit, the pitch falls from f0 to f1 */
function thump(b, at, f0, f1, dur, vol) {
  const i0 = Math.round(at * RATE), n = Math.min(b.length - i0, Math.round(dur * RATE));
  let ph = 0;
  for (let i = 0; i < n; i++) {
    const t = i / RATE;
    ph += TAU * (f1 + (f0 - f1) * Math.exp(-t * 28)) / RATE;
    b[i0 + i] += Math.sin(ph) * Math.exp(-6.9 * t / dur) * Math.min(1, t / 0.002) * vol;
  }
}

/** Air or a click: noise in a band that moves from f0 to f1. `peak` is the loudest moment, 0..1 of the length */
function air(b, at, dur, f0, f1, q, vol, peak, seed) {
  const rnd = noise(seed), i0 = Math.round(at * RATE), n = Math.min(b.length - i0, Math.round(dur * RATE));
  let low = 0, band = 0;
  for (let i = 0; i < n; i++) {
    const u = i / n, g = Math.tan(Math.PI * Math.min(0.45, f0 * (f1 / f0) ** u / RATE)), k = 1 / q;
    const v1 = (band + g * (rnd() - low)) / (1 + g * (g + k));
    const v2 = low + g * v1;
    band = 2 * v1 - band; low = 2 * v2 - low;
    const env = u < peak ? (u / peak) ** 2 : ((1 - u) / (1 - peak)) ** 3;
    b[i0 + i] += v1 * k * env * vol;
  }
}
const click = (b, at, freq, vol, seed) => air(b, at, 0.014, freq, freq * 0.7, 1.4, vol, 0.04, seed);

/** Short room around a dry sound, slightly different in both ears */
function room(dry, wet, decay) {
  return [[1557, 1617, 1491, 1422], [1580, 1640, 1514, 1445]].map((delays, ear) => {
    const out = new Float32Array(dry.length);
    for (const d of delays) {
      const line = new Float32Array(d), fb = 10 ** (-3 * d / (decay * RATE));
      let lp = 0;
      for (let i = 0; i < dry.length; i++) {
        const y = line[i % d];
        lp += (y - lp) * 0.45;
        line[i % d] = dry[i] + lp * fb;
        out[i] += y * 0.25;
      }
    }
    for (const d of ear ? [248, 579] : [225, 556]) {
      const line = new Float32Array(d);
      for (let i = 0; i < out.length; i++) { const y = line[i % d], x = out[i] + y * 0.5; line[i % d] = x; out[i] = y - x * 0.5; }
    }
    for (let i = 0; i < out.length; i++) out[i] = dry[i] + out[i] * wet;
    return out;
  });
}

// [seconds, peak level, wet, room decay, draw]
const SOUNDS = {
  move: [0.06, 0.09, 0, 0, (b) => { click(b, 0, 3400, 1, 11); bar(b, 0, 1180, 0.035, 0.35); }],
  select: [0.24, 0.24, 0.25, 0.18, (b) => { click(b, 0, 2600, 0.9, 21); thump(b, 0, 260, 120, 0.09, 0.8); click(b, 0.042, 4200, 0.55, 22); bar(b, 0.042, 987.8, 0.12, 0.22); }],
  back: [0.2, 0.18, 0.25, 0.16, (b) => { click(b, 0, 1700, 0.9, 31); thump(b, 0, 190, 88, 0.1, 0.9); }],
  // Under the gate: air from the truss, then two bars a fifth apart
  checkpoint: [1.0, 0.42, 0.5, 0.7, (b) => {
    air(b, 0, 0.34, 2400, 480, 1.1, 0.9, 0.22, 41); thump(b, 0.03, 150, 62, 0.16, 0.5);
    bar(b, 0.03, 659.3, 0.55, 0.42); bar(b, 0.125, 987.8, 0.75, 0.5);
  }],
  start: [1.5, 0.5, 0.5, 0.9, (b) => {
    air(b, 0, 0.42, 300, 3200, 1.2, 0.7, 0.85, 51); thump(b, 0.36, 170, 46, 0.5, 1);
    for (const f of [329.6, 493.9, 659.3]) bar(b, 0.36, f, 0.95, 0.26);
  }],
  finish: [2.6, 0.5, 0.6, 1.3, (b) => {
    air(b, 0, 0.5, 2600, 360, 1.1, 0.7, 0.15, 61); thump(b, 0.02, 180, 44, 0.6, 1);
    [329.6, 493.9, 659.3, 830.6, 987.8].forEach((f, i) => bar(b, 0.02 + i * 0.075, f, 1.9 - i * 0.12, 0.3));
    bar(b, 0.47, 1318.5, 1.7, 0.34);
  }],
  // A car brushes past: only air
  nearMiss: [0.5, 0.34, 0.15, 0.3, (b) => { air(b, 0, 0.42, 1900, 420, 1.3, 1, 0.3, 71); air(b, 0.04, 0.3, 520, 170, 0.9, 0.7, 0.3, 72); }],
};

/** @returns {Record<keyof typeof SOUNDS, [Float32Array, Float32Array]>} left and right channel of every sound */
export function renderUiSounds() {
  const out = {};
  for (const [name, [seconds, level, wet, decay, draw]] of Object.entries(SOUNDS)) {
    const dry = new Float32Array(Math.round(seconds * RATE));
    draw(dry);
    const ears = wet ? room(dry, wet, decay) : [dry, dry.slice()];
    let top = 0;
    for (const ear of ears) for (const v of ear) top = Math.max(top, Math.abs(v));
    const fade = Math.min(dry.length / 3, 0.06 * RATE);
    for (const ear of ears) for (let i = 0; i < ear.length; i++) ear[i] *= level / top * Math.min(1, (ear.length - 1 - i) / fade);
    out[name] = ears;
  }
  return out;
}
