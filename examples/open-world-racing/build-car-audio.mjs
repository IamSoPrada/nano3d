#!/usr/bin/env node
/**
 * Builds 100% real recorded engine & exhaust audio banks for Nano Horizon's 4 garage cars
 * from permissive CC BY 3.0 Wikimedia Commons recordings cached in `/tmp/nano-real-engines/`.
 *
 * Pipeline for each steady-RPM loop (`idle`, `mid`, `high`):
 *  1. Decode the source window at 48,000 Hz float32 mono.
 *  2. Track smooth instantaneous fundamental combustion frequency f(t) via multi-harmonic
 *     FFT log-comb + Gaussian smoothing, and order-synchronously resample via 4-point
 *     Catmull-Rom cubic interpolation (dTau = f_ref / f(tau)) so rising dyno/onboard pulls
 *     become laser-flat constant-RPM loops with zero "waaah-waaah" sawtooth.
 *  3. Level slow macroscopic RMS drift across the pull while preserving cylinder pulse micro-dynamics.
 *  4. Phase-lock the loop cut N via waveform cross-correlation over a full multi-revolution period
 *     and bake a 160 ms raised-cosine wrap-around crossfade so y[0] = x[N] and y[N-1] = x[N-1]
 *     (mathematically continuous sample transition across N-1 -> 0).
 *  5. Apply subsonic DC/wind highpass, normalize integrated RMS & true peak, encode `.ogg`
 *     (`libopus` 96 kbit/s VBR), verify decoded wrap-around continuity + post-warp pitch flatness,
 *     and render looped previews in `/tmp/nano-real-engines/preview_<car>.ogg` to listen to.
 *
 * Usage: `node build-car-audio.mjs [car]` rebuilds all 16 clips, or only those of one car.
 *
 * Before adding a clip, count the exhaust pulses per engine cycle (two crank turns) in its source
 * window: 12 or a clean divisor (6, 3) for the V12, 8 / 4 for the V8, 6 / 3 for the six-cylinders.
 * Video titles are not proof: one "Aventador SVJ" recording turned out to hold a V10 Huracán too.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SRC_DIR = '/tmp/nano-real-engines';
const OUT_DIR = path.join(__dirname, 'assets', 'audio', 'cars');
const SR = 48000;

/**
 * Source specifications for all 16 clips (4 cars × {idle, mid, high, pop}).
 * Windows are chosen from spectra (no music lines, no speech) and from the pulse count above.
 */
const CLIPS = [
  // 1. Ferrari 458 Italia (4.5L F136 Flat-Plane V8, 4.0 ignitions/rev)
  {
    name: 'ferrari_idle', car: 'ferrari', kind: 'loop',
    src: 'ferrari_fi.opus', start: 26.20, dur: 2.35,
    order: 4.0, fMin: 56, fMax: 78, refRpm: 985, warp: false, hpHz: 32, targetDb: -15.0,
  },
  {
    name: 'ferrari_mid', car: 'ferrari', kind: 'loop',
    src: 'ferrari_speciale.opus', start: 7.56, dur: 0.80,
    order: 4.0, fMin: 210, fMax: 280, refRpm: 3650, warp: true, hpHz: 42, targetDb: -13.5,
  },
  {
    name: 'ferrari_high', car: 'ferrari', kind: 'loop',
    src: 'ferrari_speciale.opus', start: 12.24, dur: 1.62,
    order: 4.0, fMin: 445, fMax: 550, refRpm: 7500, warp: true, hpHz: 55, targetDb: -13.0,
  },
  {
    name: 'ferrari_pop', car: 'ferrari', kind: 'oneshot',
    src: 'ferrari_fi.opus', start: 58.68, dur: 0.48,
    hpHz: 48, fadeInSec: 0.010, fadeOutSec: 0.14, targetDb: -11.5,
  },

  // 2. Lamborghini Aventador (6.5L L539 60° V12, 6.0 collector / 3.0 bank ignitions/rev)
  {
    name: 'aventador_idle', car: 'aventador', kind: 'loop',
    src: 'aventador_sv.opus', start: 7.08, dur: 2.38,
    order: 6.0, fMin: 94, fMax: 120, refRpm: 1060, warp: false, hpHz: 30, targetDb: -15.0,
  },
  {
    name: 'aventador_mid', car: 'aventador', kind: 'loop',
    src: 'aventador_supercars.opus', start: 190.30, dur: 1.50,
    order: 3.0, fMin: 184, fMax: 256, refRpm: 4380, warp: true, hpHz: 42, targetDb: -13.5,
  },
  {
    name: 'aventador_high', car: 'aventador', kind: 'loop',
    src: 'aventador_supercars.opus', start: 195.45, dur: 1.40,
    order: 3.0, fMin: 288, fMax: 368, refRpm: 6500, warp: true, hpHz: 52, targetDb: -13.0,
  },
  {
    name: 'aventador_pop', car: 'aventador', kind: 'oneshot',
    src: 'aventador_sv.opus', start: 59.595, dur: 0.62,
    hpHz: 45, fadeInSec: 0.006, fadeOutSec: 0.16, targetDb: -11.5,
  },

  // 3. Porsche 911 Turbo (Boxer Flat-6 + Twin/Single Turbo, 3.0 ignitions/rev)
  {
    name: 'porsche_idle', car: 'porsche', kind: 'loop',
    src: 'porsche_turbos_armytrix.opus', start: 1.85, dur: 2.75,
    order: 3.0, fMin: 34, fMax: 46, refRpm: 780, warp: false, hpHz: 26, targetDb: -15.0,
  },
  {
    name: 'porsche_mid', car: 'porsche', kind: 'loop',
    src: 'porsche_gt3rs.opus', start: 144.16, dur: 1.28,
    order: 3.0, fMin: 184, fMax: 252, refRpm: 4420, warp: true, hpHz: 38, targetDb: -13.5,
  },
  {
    name: 'porsche_high', car: 'porsche', kind: 'loop',
    // Unshifted true high-RPM Porsche 911 Flat-6 dyno wail (~7,680 RPM = 384 Hz 3/rev) — 100% natural formants!
    src: 'porsche_gt3rs.opus', start: 131.38, dur: 0.80,
    order: 3.0, fMin: 365, fMax: 402, refRpm: 7680, warp: true, hpHz: 48, targetDb: -13.0,
  },
  {
    name: 'porsche_pop', car: 'porsche', kind: 'oneshot',
    src: 'porsche_turbos_armytrix.opus', start: 21.18, dur: 0.78,
    hpHz: 40, fadeInSec: 0.012, fadeOutSec: 0.15, targetDb: -11.5,
  },

  // 4. BMW M4 Competition (3.0L S58 Twin-Turbo Inline-6, 1.5 ignitions/rev per turbo bank = 3.0 total)
  {
    name: 'bmwm4_idle', car: 'bmwm4', kind: 'loop',
    src: 'bmwm4_comp.opus', start: 3.22, dur: 1.60,
    order: 3.0, fMin: 48, fMax: 66, refRpm: 1140, warp: false, hpHz: 26, targetDb: -14.8,
  },
  {
    name: 'bmwm4_mid', car: 'bmwm4', kind: 'loop',
    src: 'bmwm4_comp.opus', start: 9.88, dur: 1.24,
    order: 1.5, fMin: 116, fMax: 148, refRpm: 5300, warp: true, hpHz: 32, targetDb: -13.5,
  },
  {
    name: 'bmwm4_high', car: 'bmwm4', kind: 'loop',
    src: 'bmwm4_comp.opus', start: 15.22, dur: 3.60,
    order: 1.5, fMin: 147, fMax: 181, refRpm: 6550, warp: true, hpHz: 40, targetDb: -13.0,
  },
  {
    name: 'bmwm4_pop', car: 'bmwm4', kind: 'oneshot',
    src: 'bmwm4_gts.opus', start: 26.82, dur: 0.76,
    hpHz: 38, fadeInSec: 0.010, fadeOutSec: 0.16, targetDb: -11.5,
  },
];

function decodePCM(filePath, startSec, durSec) {
  const buf = execFileSync('ffmpeg', [
    '-v', 'error',
    '-ss', String(startSec),
    '-t', String(durSec),
    '-i', filePath,
    '-ac', '1',
    '-ar', String(SR),
    '-f', 'f32le',
    '-',
  ], { maxBuffer: 64 * 1024 * 1024 });
  const out = new Float32Array(buf.byteLength / 4);
  Buffer.from(buf.buffer, buf.byteOffset, buf.byteLength).copy(
    Buffer.from(out.buffer, out.byteOffset, out.byteLength),
  );
  return out;
}

function encodeOgg(samples, outPath) {
  const raw = Buffer.from(samples.buffer, samples.byteOffset, samples.byteLength);
  execFileSync('ffmpeg', [
    '-y', '-v', 'error',
    '-f', 'f32le', '-ar', String(SR), '-ac', '1', '-i', '-',
    '-c:a', 'libopus', '-b:a', '96k', '-vbr', 'on',
    outPath,
  ], { input: raw, maxBuffer: 64 * 1024 * 1024 });
}

function fftMag(frame) {
  const N = frame.length;
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    re[i] = frame[i] * 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1)));
  }
  let j = 0;
  for (let i = 1; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const t = re[i]; re[i] = re[j]; re[j] = t;
    }
  }
  for (let len = 2; len <= N; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let wRe = 1, wIm = 0;
      const half = len >> 1;
      for (let k = 0; k < half; k++) {
        const uRe = re[i + k], uIm = im[i + k];
        const vRe = re[i + k + half] * wRe - im[i + k + half] * wIm;
        const vIm = re[i + k + half] * wIm + im[i + k + half] * wRe;
        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + half] = uRe - vRe;
        im[i + k + half] = uIm - vIm;
        const nwRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nwRe;
      }
    }
  }
  const mag = new Float64Array(N >> 1);
  for (let i = 0; i < (N >> 1); i++) mag[i] = Math.hypot(re[i], im[i]);
  return mag;
}

/**
 * Tracks instantaneous fundamental Hz across `samples` using a 5-harmonic log-comb + DP smoothness penalty
 * so octave/subharmonic jumps cannot occur inside a monotonic gear/dyno pull.
 */
function trackSmoothFundamental(samples, fMin, fMax) {
  const N = 4096;
  const hop = Math.floor(0.025 * SR); // 25 ms hop
  const stepHz = 0.5;
  const nF = Math.floor((fMax - fMin) / stepHz) + 1;
  const frames = [];

  for (let pos = 0; pos + N <= samples.length; pos += hop) {
    const mag = fftMag(samples.subarray(pos, pos + N));
    const scores = new Float64Array(nF);
    for (let fi = 0; fi < nF; fi++) {
      const f = fMin + fi * stepHz;
      let sc = 0;
      for (let h = 1; h <= 5; h++) {
        const bin = (f * h * N) / SR;
        const b0 = bin | 0;
        if (b0 + 1 < mag.length) {
          const frac = bin - b0;
          const m = mag[b0] * (1 - frac) + mag[b0 + 1] * frac;
          sc += Math.log(m + 1e-6) / Math.sqrt(h);
        }
      }
      scores[fi] = sc;
    }
    frames.push({ centerSample: pos + (N >> 1), scores });
  }

  // Viterbi dynamic programming path (prevents harmonic glitches while tracking true RPM acceleration)
  const T = frames.length;
  const dp = Array.from({ length: T }, () => new Float64Array(nF));
  const back = Array.from({ length: T }, () => new Int32Array(nF));
  dp[0].set(frames[0].scores);

  const maxStepBins = Math.ceil(14.0 / stepHz); // at most +-14 Hz per 25 ms
  for (let t = 1; t < T; t++) {
    for (let fi = 0; fi < nF; fi++) {
      let bestPrev = -1e18;
      let bestIdx = fi;
      const lo = Math.max(0, fi - maxStepBins);
      const hi = Math.min(nF - 1, fi + maxStepBins);
      for (let pi = lo; pi <= hi; pi++) {
        const diff = (fi - pi) * stepHz;
        // Slight bias against sudden drops during rising pulls + quadratic jump penalty
        const penalty = 0.045 * diff * diff + (diff < -1.5 ? 0.35 * Math.abs(diff) : 0);
        const val = dp[t - 1][pi] - penalty;
        if (val > bestPrev) { bestPrev = val; bestIdx = pi; }
      }
      dp[t][fi] = bestPrev + frames[t].scores[fi];
      back[t][fi] = bestIdx;
    }
  }

  const rawHz = new Float64Array(T);
  let lastIdx = 0;
  for (let fi = 1; fi < nF; fi++) {
    if (dp[T - 1][fi] > dp[T - 1][lastIdx]) lastIdx = fi;
  }
  rawHz[T - 1] = fMin + lastIdx * stepHz;
  for (let t = T - 1; t >= 1; t--) {
    lastIdx = back[t][lastIdx];
    rawHz[t - 1] = fMin + lastIdx * stepHz;
  }

  // Gaussian smoothing (sigma = 3.5 hops = 87 ms) for silky phase-coherent resampling
  const smoothHz = new Float64Array(T);
  const sigma = 3.5;
  for (let t = 0; t < T; t++) {
    let num = 0, den = 0;
    for (let k = Math.max(0, t - 12); k <= Math.min(T - 1, t + 12); k++) {
      const w = Math.exp(-0.5 * ((t - k) / sigma) ** 2);
      num += rawHz[k] * w;
      den += w;
    }
    smoothHz[t] = num / den;
  }

  return {
    centers: frames.map((f) => f.centerSample),
    hz: smoothHz,
  };
}

function evalPitchAtSample(track, sampleIdx) {
  const { centers, hz } = track;
  if (sampleIdx <= centers[0]) return hz[0];
  const last = centers.length - 1;
  if (sampleIdx >= centers[last]) return hz[last];
  let lo = 0, hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (centers[mid] <= sampleIdx) lo = mid;
    else hi = mid;
  }
  const u = (sampleIdx - centers[lo]) / Math.max(1, centers[hi] - centers[lo]);
  return hz[lo] * (1 - u) + hz[hi] * u;
}

function catmullRomResample(samples, fRef, pitchFn) {
  const out = [];
  const n = samples.length;
  let tau = 1;
  while (tau < n - 3) {
    const i = tau | 0;
    const f = tau - i;
    const p0 = samples[Math.max(0, i - 1)];
    const p1 = samples[i];
    const p2 = samples[i + 1];
    const p3 = samples[Math.min(n - 1, i + 2)];
    // 4-point Catmull-Rom cubic spline
    const c0 = p1;
    const c1 = 0.5 * (p2 - p0);
    const c2 = p0 - 2.5 * p1 + 2 * p2 - 0.5 * p3;
    const c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2);
    out.push(((c3 * f + c2) * f + c1) * f + c0);

    const fInst = pitchFn(tau);
    tau += fRef / Math.max(0.01, fInst);
  }
  return Float32Array.from(out);
}

/**
 * Gently levels slow macroscopic loudness swell across a flattened pull (window = 220 ms)
 * while leaving fast combustion pulses untouched.
 */
function levelSlowEnvelope(samples) {
  const n = samples.length;
  const win = Math.floor(0.22 * SR);
  const prefixSq = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefixSq[i + 1] = prefixSq[i] + samples[i] * samples[i];
  const globalRms = Math.sqrt(prefixSq[n] / Math.max(1, n));
  if (globalRms < 1e-6) return samples;

  const out = new Float32Array(n);
  const half = win >> 1;
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - half);
    const b = Math.min(n, i + half);
    const localRms = Math.sqrt((prefixSq[b] - prefixSq[a]) / Math.max(1, b - a));
    const gain = Math.max(0.60, Math.min(1.65, Math.pow(globalRms / Math.max(1e-5, localRms), 0.78)));
    out[i] = samples[i] * gain;
  }
  return out;
}

/**
 * 2nd-order Butterworth highpass filter (zero-phase forward-backward filtfilt so transient phase is preserved).
 */
function highpassZeroPhase(samples, cutoffHz) {
  if (!cutoffHz || cutoffHz <= 5) return samples;
  const w0 = (2 * Math.PI * cutoffHz) / SR;
  const cosw = Math.cos(w0);
  const alpha = Math.sin(w0) / Math.SQRT2;
  const b0 = (1 + cosw) / 2;
  const b1 = -(1 + cosw);
  const b2 = (1 + cosw) / 2;
  const a0 = 1 + alpha;
  const a1 = -2 * cosw;
  const a2 = 1 - alpha;
  const nb0 = b0 / a0, nb1 = b1 / a0, nb2 = b2 / a0, na1 = a1 / a0, na2 = a2 / a0;

  const pass = (inp) => {
    const y = new Float32Array(inp.length);
    let x1 = inp[0], x2 = inp[0], y1 = 0, y2 = 0;
    for (let i = 0; i < inp.length; i++) {
      const x0 = inp[i];
      const y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2;
      y[i] = y0;
      x2 = x1; x1 = x0; y2 = y1; y1 = y0;
    }
    return y;
  };

  const fwd = pass(samples);
  fwd.reverse();
  const rev = pass(fwd);
  rev.reverse();
  return rev;
}

/**
 * Creates a mathematically continuous wrap-around loop buffer:
 *  - Searches candidate loop length N near L - M to maximize waveform correlation between
 *    x[0..W) and x[N..N+W) across multiple full crankshaft revolutions.
 *  - Blends y[0..M) = (1 - a_k)*x[N+k] + a_k*x[k], so y[0] = x[N] and y[N-1] = x[N-1]!
 *    Thus wrapping from index N-1 -> 0 steps from x[N-1] directly to x[N] (consecutive source samples!).
 */
function makeSeamlessLoop(samples, refRpm) {
  const L = samples.length;
  const M = Math.min(Math.floor(0.16 * SR), Math.floor(L * 0.22)); // 160 ms crossfade
  const twoRevsSamples = Math.max(400, Math.round((120 / refRpm) * SR));
  const searchSpan = Math.min(Math.floor(L * 0.35), twoRevsSamples * 4);
  const corrWin = Math.min(M, Math.floor(0.055 * SR));

  const maxN = L - M - 2;
  const minN = Math.max(M + 100, maxN - searchSpan);

  let eHead = 0;
  for (let k = 0; k < corrWin; k++) eHead += samples[k] * samples[k];

  let bestN = maxN;
  let bestCorr = -2;
  for (let candN = minN; candN <= maxN; candN++) {
    let num = 0, eTail = 0;
    for (let k = 0; k < corrWin; k++) {
      const a = samples[k];
      const b = samples[candN + k];
      num += a * b;
      eTail += b * b;
    }
    const c = num / (Math.sqrt(eHead * eTail) + 1e-12);
    if (c > bestCorr) {
      bestCorr = c;
      bestN = candN;
    }
  }

  const out = new Float32Array(bestN);
  // Copy body [M .. bestN)
  for (let i = M; i < bestN; i++) out[i] = samples[i];

  // Measure target body RMS near the seam so crossfade region has 0.0 dB loudness dip/bump
  let bodySq = 0;
  const bodyCheck = Math.min(bestN - M, M * 2);
  for (let i = M; i < M + bodyCheck; i++) bodySq += out[i] * out[i];
  const targetBlendRms = Math.sqrt(bodySq / Math.max(1, bodyCheck));

  // Initial phase-aligned raised-cosine blend
  let blendSq = 0;
  for (let k = 0; k < M; k++) {
    const a = 0.5 - 0.5 * Math.cos((Math.PI * k) / M);
    // Equal-power / coherent hybrid gain compensation based on measured correlation
    const coh = Math.max(0, bestCorr);
    const linW1 = 1 - a, linW2 = a;
    const eqW1 = Math.cos(0.5 * Math.PI * (k / M)), eqW2 = Math.sin(0.5 * Math.PI * (k / M));
    const w1 = coh * linW1 + (1 - coh) * eqW1;
    const w2 = coh * linW2 + (1 - coh) * eqW2;
    const v = w1 * samples[bestN + k] + w2 * samples[k];
    out[k] = v;
    blendSq += v * v;
  }

  // Gentle interior window RMS trim (vanishes smoothly to 1.0 at k=0 and k=M so endpoints stay exact!)
  const blendRms = Math.sqrt(blendSq / Math.max(1, M));
  if (blendRms > 1e-5 && targetBlendRms > 1e-5) {
    const trimRatio = Math.max(0.82, Math.min(1.22, targetBlendRms / blendRms));
    for (let k = 0; k < M; k++) {
      const bell = Math.sin((Math.PI * k) / M); // 0 at k=0, 1 at k=M/2, 0 at k=M
      out[k] *= 1 + (trimRatio - 1) * bell;
    }
  }

  const seamDelta = Math.abs(out[0] - out[bestN - 1]);
  const naturalStep = Math.abs(samples[bestN] - samples[bestN - 1]);
  return { loop: out, corr: bestCorr, seamDelta, naturalStep };
}

function normalizeLoudness(samples, targetDb = -13.5) {
  let sq = 0;
  for (let i = 0; i < samples.length; i++) sq += samples[i] * samples[i];
  const rms = Math.sqrt(sq / Math.max(1, samples.length));
  const targetRms = Math.pow(10, targetDb / 20);
  const gain = targetRms / Math.max(1e-5, rms);

  const out = new Float32Array(samples.length);
  const ceiling = 0.89; // -1.0 dBFS true peak
  for (let i = 0; i < samples.length; i++) {
    let v = samples[i] * gain;
    const av = Math.abs(v);
    if (av > 0.68) {
      // Transparent soft-knee limiter above 0.68 -> asymptote 0.89
      const excess = (av - 0.68) / (ceiling - 0.68);
      const shaped = 0.68 + (ceiling - 0.68) * Math.tanh(excess);
      v = Math.sign(v) * shaped;
    }
    out[i] = v;
  }
  return out;
}

fs.mkdirSync(OUT_DIR, { recursive: true });
const builtByCar = { ferrari: {}, aventador: {}, porsche: {}, bmwm4: {} };

const onlyCar = process.argv[2];
if (onlyCar && !builtByCar[onlyCar]) throw new Error(`Unknown car "${onlyCar}", use one of: ${Object.keys(builtByCar).join(', ')}`);
const clips = CLIPS.filter((c) => !onlyCar || c.car === onlyCar);
console.log(`Building ${clips.length} real recorded car audio assets ->`, OUT_DIR);
for (const clip of clips) {
  const srcPath = path.join(SRC_DIR, clip.src);
  if (!fs.existsSync(srcPath)) {
    throw new Error(`Missing cached recording: ${srcPath}`);
  }
  let pcm = decodePCM(srcPath, clip.start, clip.dur);
  pcm = highpassZeroPhase(pcm, clip.hpHz);

  const outPath = path.join(OUT_DIR, `${clip.name}.ogg`);

  if (clip.kind === 'oneshot') {
    const fadeIn = Math.floor((clip.fadeInSec || 0.01) * SR);
    const fadeOut = Math.floor((clip.fadeOutSec || 0.12) * SR);
    for (let i = 0; i < Math.min(fadeIn, pcm.length); i++) {
      pcm[i] *= 0.5 - 0.5 * Math.cos((Math.PI * i) / fadeIn);
    }
    for (let i = 0; i < Math.min(fadeOut, pcm.length); i++) {
      const idx = pcm.length - 1 - i;
      pcm[idx] *= 0.5 - 0.5 * Math.cos((Math.PI * i) / fadeOut);
    }
    pcm = normalizeLoudness(pcm, clip.targetDb);
    encodeOgg(pcm, outPath);
    const kb = (fs.statSync(outPath).size / 1024).toFixed(1);
    builtByCar[clip.car].pop = pcm;
    console.log(
      `  [ONESHOT] ${clip.name.padEnd(15)} dur=${(pcm.length / SR).toFixed(2)}s  size=${kb.padStart(5)}KB`,
    );
    continue;
  }

  // Steady-RPM loop processing
  const fRef = (clip.refRpm * clip.order) / 60;
  let preStartHz = fRef, preEndHz = fRef;

  if (clip.fixedPitchScale) {
    pcm = catmullRomResample(pcm, clip.fixedPitchScale, () => 1.0);
  } else if (clip.warp) {
    const track = trackSmoothFundamental(pcm, clip.fMin, clip.fMax);
    preStartHz = track.hz[0];
    preEndHz = track.hz[track.hz.length - 1];
    pcm = catmullRomResample(pcm, fRef, (tau) => evalPitchAtSample(track, tau));
  }

  pcm = levelSlowEnvelope(pcm);
  const { loop, corr, seamDelta } = makeSeamlessLoop(pcm, clip.refRpm);
  const norm = normalizeLoudness(loop, clip.targetDb);
  encodeOgg(norm, outPath);

  // Verify post-warp decoded Ogg pitch flatness & wrap-around sample continuity!
  const decoded = decodePCM(outPath, 0, 10);
  const postSearchMin = Math.max(25, fRef * 0.84);
  const postSearchMax = fRef * 1.16;
  const postTrack = trackSmoothFundamental(decoded, postSearchMin, postSearchMax);
  let minHz = Infinity, maxHz = -Infinity, sumHz = 0;
  for (const h of postTrack.hz) {
    if (h < minHz) minHz = h;
    if (h > maxHz) maxHz = h;
    sumHz += h;
  }
  const meanHz = sumHz / postTrack.hz.length;
  const spreadPct = (((maxHz - minHz) * 0.5) / meanHz) * 100;
  const meanRpm = Math.round((meanHz * 60) / clip.order);
  const oggWrapJump = Math.abs(decoded[0] - decoded[decoded.length - 1]);
  const kb = (fs.statSync(outPath).size / 1024).toFixed(1);

  const slot = clip.name.split('_')[1];
  builtByCar[clip.car][slot] = decoded;

  console.log(
    `  [LOOP]    ${clip.name.padEnd(15)} dur=${(decoded.length / SR).toFixed(2)}s  size=${kb.padStart(5)}KB  ` +
    `pre=${preStartHz.toFixed(0)}->${preEndHz.toFixed(0)}Hz  post=${meanHz.toFixed(1)}Hz(±${spreadPct.toFixed(1)}%, ~${meanRpm}rpm, target=${clip.refRpm}rpm)  ` +
    `corr=${corr.toFixed(2)}  seam=${seamDelta.toFixed(4)}  oggJump=${oggWrapJump.toFixed(4)}`,
  );
}

// Render looped previews (`idle x3 -> mid x4 -> high x4 -> pop`) to check the clips by ear
const gap = new Float32Array(Math.floor(0.28 * SR));
for (const [car, bank] of Object.entries(builtByCar)) {
  if (onlyCar && car !== onlyCar) continue;
  const chunks = [];
  const pushLoops = (arr, reps) => {
    for (let r = 0; r < reps; r++) chunks.push(arr);
    chunks.push(gap);
  };
  pushLoops(bank.idle, 3);
  pushLoops(bank.mid, 4);
  pushLoops(bank.high, 4);
  chunks.push(bank.pop);

  const totalLen = chunks.reduce((s, a) => s + a.length, 0);
  const full = new Float32Array(totalLen);
  let off = 0;
  for (const c of chunks) {
    full.set(c, off);
    off += c.length;
  }
  const previewPath = path.join(SRC_DIR, `preview_${car}.ogg`);
  encodeOgg(full, previewPath);
  console.log(`Rendered looped audition preview: ${previewPath} (${(totalLen / SR).toFixed(1)}s)`);
}
