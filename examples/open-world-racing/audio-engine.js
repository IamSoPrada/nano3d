/**
 * NANO HORIZON — Authentic Multi-Band Recorded Engine & Exhaust WebAudio Suite (`audio-engine.js`).
 *
 * Uses 100% real recorded engine & exhaust loops (`idle`, `mid`, `high`) and real recorded overrun/shift
 * crackles (`pop`) extracted from permissive CC BY 3.0 recordings of each actual vehicle architecture
 * (zero synthetic OscillatorNode engine buzzers, zero per-frame allocations):
 *
 *  1. `ferrari`   — Ferrari 458 Italia (4.5L F136 Flat-Plane V8 NA, 9,000 RPM)
 *  2. `aventador` — Lamborghini Aventador (6.5L L539 60° V12 NA, 8,700 RPM)
 *  3. `porsche`   — Porsche 911 Turbo (Boxer Flat-6 + Single/Twin-Turbo, 7,400 RPM)
 *  4. `bmwm4`     — BMW M4 Competition (3.0L S58 Twin-Turbo Inline-6, 7,600 RPM)
 */
import { getAcousticReverbFactor } from './world-data.mjs';
import { renderUiSounds, UI_SOUND_RATE } from './ui-sounds.js';

export const CAR_AUDIO_PROFILES = {
  ferrari: {
    id: 'ferrari',
    label: '4.5L Flat-Plane V8 NA',
    idleRpm: 1020,
    redlineRpm: 9000,
    firingOrder: 4.0,
    refRpmIdle: 990,
    refRpmMid: 3654,
    refRpmHigh: 7498,
    idleToMidStart: 0.04,
    idleToMidEnd: 0.30,
    midToHighStart: 0.34,
    midToHighEnd: 0.72,
    engineGain: 0.64,
    lowShelfDb: -1.0,
    coastCutoffHz: 3600,
    wotCutoffHz: 14500,
    turboMode: 'none',
    spoolThreshold: 1.0,
    spoolUpRate: 0.0,
    spoolDownRate: 6.0,
    shiftCutSec: 0.046,
    shiftStyle: 'dct_bark',
    overrunStyle: 'crisp_double',
    popGain: 0.56,
    hornFreqs: [440, 554.37],
  },

  aventador: {
    id: 'aventador',
    label: '6.5L 60° V12 NA',
    idleRpm: 1060,
    redlineRpm: 8700,
    firingOrder: 6.0,
    refRpmIdle: 1057,
    refRpmMid: 4379,
    refRpmHigh: 6496,
    idleToMidStart: 0.05,
    idleToMidEnd: 0.34,
    midToHighStart: 0.42,
    midToHighEnd: 0.76,
    engineGain: 0.66,
    lowShelfDb: 1.2,
    coastCutoffHz: 3400,
    wotCutoffHz: 14500,
    turboMode: 'none',
    spoolThreshold: 1.0,
    spoolUpRate: 0.0,
    spoolDownRate: 6.0,
    shiftCutSec: 0.070,
    shiftStyle: 'isr_shotgun',
    overrunStyle: 'v12_flame_crack',
    popGain: 0.68,
    hornFreqs: [466.16, 587.33],
  },

  porsche: {
    id: 'porsche',
    label: 'Boxer-6 Turbo',
    idleRpm: 840,
    redlineRpm: 7400,
    firingOrder: 3.0,
    refRpmIdle: 773,
    refRpmMid: 4429,
    refRpmHigh: 7708,
    idleToMidStart: 0.05,
    idleToMidEnd: 0.33,
    midToHighStart: 0.44,
    midToHighEnd: 0.80,
    engineGain: 0.64,
    lowShelfDb: 2.2,
    coastCutoffHz: 2900,
    wotCutoffHz: 13200,
    turboMode: 'single_kkk',
    spoolThreshold: 0.32,
    spoolUpRate: 2.1,
    spoolDownRate: 5.2,
    shiftCutSec: 0.078,
    shiftStyle: 'manual_bov',
    overrunStyle: 'boxer_pop',
    popGain: 0.58,
    hornFreqs: [335, 415.3],
  },

  bmwm4: {
    id: 'bmwm4',
    label: '3.0L S58 Twin-Turbo Inline-6',
    idleRpm: 920,
    redlineRpm: 7600,
    firingOrder: 3.0,
    refRpmIdle: 958,
    refRpmMid: 5293,
    refRpmHigh: 6562,
    idleToMidStart: 0.05,
    idleToMidEnd: 0.34,
    midToHighStart: 0.42,
    midToHighEnd: 0.76,
    engineGain: 0.68,
    lowShelfDb: 3.8,
    coastCutoffHz: 2700,
    wotCutoffHz: 12800,
    turboMode: 'twin_scroll',
    spoolThreshold: 0.14,
    spoolUpRate: 4.4,
    spoolDownRate: 4.2,
    shiftCutSec: 0.054,
    shiftStyle: 'zf_brap',
    overrunStyle: 'm_burble',
    popGain: 0.64,
    hornFreqs: [392.0, 493.88],
  },
};

const AUDIO_FILES = {
  ferrari_idle:   './assets/audio/cars/ferrari_idle.ogg',
  ferrari_mid:    './assets/audio/cars/ferrari_mid.ogg',
  ferrari_high:   './assets/audio/cars/ferrari_high.ogg',
  ferrari_pop:    './assets/audio/cars/ferrari_pop.ogg',

  aventador_idle: './assets/audio/cars/aventador_idle.ogg',
  aventador_mid:  './assets/audio/cars/aventador_mid.ogg',
  aventador_high: './assets/audio/cars/aventador_high.ogg',
  aventador_pop:  './assets/audio/cars/aventador_pop.ogg',

  porsche_idle:   './assets/audio/cars/porsche_idle.ogg',
  porsche_mid:    './assets/audio/cars/porsche_mid.ogg',
  porsche_high:   './assets/audio/cars/porsche_high.ogg',
  porsche_pop:    './assets/audio/cars/porsche_pop.ogg',

  bmwm4_idle:     './assets/audio/cars/bmwm4_idle.ogg',
  bmwm4_mid:      './assets/audio/cars/bmwm4_mid.ogg',
  bmwm4_high:     './assets/audio/cars/bmwm4_high.ogg',
  bmwm4_pop:      './assets/audio/cars/bmwm4_pop.ogg',

  boost:          './assets/audio/boost.ogg',
  skidA:          './assets/audio/tire-brake.mp3',
  skidB:          './assets/audio/kenney-skid.ogg',
  crash:          './assets/audio/crash.ogg',
  honk:           './assets/audio/honk.ogg',
};

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function smoothWindow(x, a, b) {
  const t = clamp((x - a) / Math.max(1e-4, b - a), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Pure deterministic diagnostic snapshot of a car's real multi-band playback rates & acoustic profile.
 */
export function computeEngineAcousticSnapshot(carId, rpm = 6000, throttle = 1.0, boostPsi = 0.8) {
  const p = CAR_AUDIO_PROFILES[carId] || CAR_AUDIO_PROFILES.ferrari;
  const rpmNorm = clamp((rpm - p.idleRpm) / Math.max(1000, p.redlineRpm - p.idleRpm), 0, 1);
  const fireHz = (rpm / 60) * p.firingOrder;
  const cutoffHz = p.coastCutoffHz + (p.wotCutoffHz - p.coastCutoffHz) * clamp(0.25 * rpmNorm + 0.75 * throttle, 0, 1);
  const turboHz = p.turboMode === 'single_kkk'
    ? 1950 + boostPsi * 2600
    : (p.turboMode === 'twin_scroll' ? 2450 + boostPsi * 2700 : 0);
  return {
    id: p.id,
    rpmNorm,
    fireHz,
    idleRate: clamp(rpm / p.refRpmIdle, 0.55, 1.85),
    midRate: clamp(rpm / p.refRpmMid, 0.48, 1.55),
    highRate: clamp(rpm / p.refRpmHigh, 0.52, 1.38),
    cutoffHz,
    lowShelfDb: p.lowShelfDb,
    turboHz,
    shiftStyle: p.shiftStyle,
    overrunStyle: p.overrunStyle,
  };
}

export class RacingAudio {
  constructor(audio3d) {
    this.audio = audio3d;
    this.started = false;
    this.loaded = false;
    this._decoding = false;
    this.muted = false;
    this.uiOn = true; // The sound setting, pause does not touch it
    this._uiSounds = renderUiSounds();
    this._uiBuffers = {};
    this._uiGain = null;
    this.carId = 'ferrari';
    this.profile = CAR_AUDIO_PROFILES.ferrari;
    this._buffers = {};
    this._rawArrayBufs = {};
    this._prefetchDone = false;

    // Active car's 3 real phase-locked steady-RPM loop nodes (`idle`, `mid`, `high`)
    this._idleSrc = null;  this._idleGain = null;
    this._midSrc = null;   this._midGain = null;
    this._highSrc = null;  this._highGain = null;
    this._activeBankCarId = null;

    // Transparent studio dynamics & throttle-load tone chain
    this._lowShelf = null;
    this._engFilter = null;
    this._engComp = null;
    this._reverbSend = null;

    // Auxiliary physical air/tire/surface nodes (no synthetic engine oscillators!)
    this._turboHissFilter = null;
    this._turboHissGain = null;
    this._rumbleOsc = null;
    this._rumbleGain = null;
    this._boostSrc = null;  this._boostGain = null;
    this._skidASrc = null;  this._skidAGain = null;
    this._skidBSrc = null;  this._skidBGain = null;
    this._windGain = null;  this._windFilter = null;
    this._noiseBuf = null;

    // Dynamic physical state (zero per-frame allocations)
    this._boostPsi = 0;
    this._shiftCutTimer = 0;
    this._prevGear = 1;
    this._prevThrottle = 0;
    this._prevNitro = false;
    this._popCooldown = 0;

    this._prefetchAll();
  }

  async _prefetchAll() {
    await Promise.all(Object.entries(AUDIO_FILES).map(async ([key, url]) => {
      try {
        const res = await fetch(url);
        if (res.ok) this._rawArrayBufs[key] = await res.arrayBuffer();
      } catch {}
    }));
    this._prefetchDone = true;
    if (this.audio.ctx && !this.loaded && !this._decoding) this._decodeAndStartLoops();
  }

  setCarProfile(carId) {
    const next = CAR_AUDIO_PROFILES[carId] || CAR_AUDIO_PROFILES.ferrari;
    this.carId = next.id;
    this.profile = next;
    this._boostPsi = 0;
    this._shiftCutTimer = 0;
    if (this.loaded) {
      this._mountActiveCarBank();
      this._applyStaticVoicing();
    }
  }

  _applyStaticVoicing() {
    const ctx = this.audio.ctx;
    if (!ctx || !this.loaded) return;
    const p = this.profile;
    const t = ctx.currentTime;
    if (this._lowShelf) {
      this._lowShelf.gain.setTargetAtTime(p.lowShelfDb, t, 0.03);
    }
  }

  _stopActiveCarBank() {
    for (const key of ['_idleSrc', '_midSrc', '_highSrc']) {
      const s = this[key];
      if (s) {
        try { s.stop(); } catch {}
        try { s.disconnect(); } catch {}
        this[key] = null;
      }
    }
    for (const key of ['_idleGain', '_midGain', '_highGain']) {
      const g = this[key];
      if (g) {
        try { g.disconnect(); } catch {}
        this[key] = null;
      }
    }
    this._activeBankCarId = null;
  }

  _mountActiveCarBank() {
    const ctx = this.audio.ctx;
    if (!ctx || !this._lowShelf) return;
    if (this._activeBankCarId === this.carId && this._idleSrc && this._midSrc && this._highSrc) return;

    this._stopActiveCarBank();
    const id = this.carId;
    const makeSeamlessLoop = (buf) => {
      if (!buf) return { src: null, gain: null };
      const src = ctx.createBufferSource();
      src.buffer = buf;
      // Full-buffer wrap-around loop: build-car-audio.mjs phase-locked y[N-1] -> y[0] with 0 seam!
      src.loop = true;
      const gain = ctx.createGain();
      gain.gain.value = 0.0;
      src.connect(gain);
      gain.connect(this._lowShelf);
      src.start(0);
      return { src, gain };
    };

    ({ src: this._idleSrc, gain: this._idleGain } = makeSeamlessLoop(this._buffers[`${id}_idle`]));
    ({ src: this._midSrc,  gain: this._midGain }  = makeSeamlessLoop(this._buffers[`${id}_mid`]));
    ({ src: this._highSrc, gain: this._highGain } = makeSeamlessLoop(this._buffers[`${id}_high`]));
    this._activeBankCarId = id;
  }

  unlock() {
    this.audio.unlock();
    const ctx = this.audio.ctx;
    if (!ctx) return;
    if (!this.started) {
      this.started = true;
      this.audio.master.gain.value = this.muted ? 0 : 0.78;
      if (this._prefetchDone) this._decodeAndStartLoops();
    }
  }

  async _decodeAndStartLoops() {
    const ctx = this.audio.ctx;
    if (!ctx || this.loaded || this._decoding) return;
    this._decoding = true;

    await Promise.all(Object.entries(this._rawArrayBufs).map(async ([key, ab]) => {
      try {
        this._buffers[key] = await ctx.decodeAudioData(ab.slice(0));
      } catch {}
    }));

    const master = this.audio.master;

    // Shared 2-second broadband noise buffer (aerodynamic wind, pressurized turbo air hiss, Doppler whoosh)
    const nLen = ctx.sampleRate * 2;
    this._noiseBuf = ctx.createBuffer(1, nLen, ctx.sampleRate);
    const nCh = this._noiseBuf.getChannelData(0);
    for (let i = 0; i < nLen; i++) nCh[i] = Math.random() * 2 - 1;

    // 1. Transparent Studio Engine Bus (preserves 100% real recorded exhaust timbre!):
    //    [Real Idle/Mid/High Loops] -> LowShelf (load weight) -> Lowpass (throttle valve opening) -> Glue Compressor -> Master + Canyon Reverb
    this._lowShelf = ctx.createBiquadFilter();
    this._lowShelf.type = 'lowshelf';
    this._lowShelf.frequency.value = 135;
    this._lowShelf.gain.value = this.profile.lowShelfDb;

    this._engFilter = ctx.createBiquadFilter();
    this._engFilter.type = 'lowpass';
    this._engFilter.frequency.value = 9500;
    this._engFilter.Q.value = 0.65;

    this._engComp = ctx.createDynamicsCompressor();
    this._engComp.threshold.value = -11;
    this._engComp.knee.value = 12;
    this._engComp.ratio.value = 3.2;
    this._engComp.attack.value = 0.006;
    this._engComp.release.value = 0.09;

    this._lowShelf.connect(this._engFilter);
    this._engFilter.connect(this._engComp);
    this._engComp.connect(master);

    // Stereo 0.85s Urban Skyscraper Canyon / Bridge Convolver Reverb
    const irLen = Math.floor(ctx.sampleRate * 0.85);
    const irBuf = ctx.createBuffer(2, irLen, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = irBuf.getChannelData(ch);
      for (let i = 0; i < irLen; i++) {
        const decay = Math.pow(1 - i / irLen, 2.8);
        const early = (i === 1800 || i === 4200 || i === 7100) ? 0.65 : 0;
        d[i] = ((Math.random() * 2 - 1) * 0.45 + early) * decay;
      }
    }
    const convolver = ctx.createConvolver();
    convolver.buffer = irBuf;
    this._reverbSend = ctx.createGain();
    this._reverbSend.gain.value = 0.0;
    this._engComp.connect(this._reverbSend);
    this._reverbSend.connect(convolver);
    convolver.connect(master);

    // Mount active car's 3 real phase-locked loops (`idle`, `mid`, `high`)
    this._mountActiveCarBank();

    // Shared auxiliary loops (`boost`, `skidA`, `skidB`)
    const makeAuxLoop = (buf) => {
      if (!buf) return { src: null, gain: null };
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      if (buf.duration > 0.6) { src.loopStart = 0.05; src.loopEnd = buf.duration - 0.05; }
      const gain = ctx.createGain();
      gain.gain.value = 0.0;
      src.connect(gain);
      gain.connect(master);
      src.start(0, Math.min(0.05, buf.duration * 0.1));
      return { src, gain };
    };
    ({ src: this._boostSrc, gain: this._boostGain } = makeAuxLoop(this._buffers.boost));
    ({ src: this._skidASrc, gain: this._skidAGain } = makeAuxLoop(this._buffers.skidA));
    ({ src: this._skidBSrc, gain: this._skidBGain } = makeAuxLoop(this._buffers.skidB));

    // Pressurized Turbo Induction Air Rush (filtered broadband air only — zero electronic sine siren!)
    const hissSrc = ctx.createBufferSource();
    hissSrc.buffer = this._noiseBuf;
    hissSrc.loop = true;
    this._turboHissFilter = ctx.createBiquadFilter();
    this._turboHissFilter.type = 'bandpass';
    this._turboHissFilter.frequency.value = 2800;
    this._turboHissFilter.Q.value = 2.2;
    this._turboHissGain = ctx.createGain();
    this._turboHissGain.gain.value = 0.0;
    hissSrc.connect(this._turboHissFilter);
    this._turboHissFilter.connect(this._turboHissGain);
    this._turboHissGain.connect(master);
    hissSrc.start();

    // Tactile Curb Rumble-Strip Tire Vibration
    this._rumbleOsc = ctx.createOscillator();
    this._rumbleOsc.type = 'sawtooth';
    this._rumbleOsc.frequency.value = 58;
    const rumbleLp = ctx.createBiquadFilter();
    rumbleLp.type = 'lowpass';
    rumbleLp.frequency.value = 155;
    this._rumbleGain = ctx.createGain();
    this._rumbleGain.gain.value = 0.0;
    this._rumbleOsc.connect(rumbleLp);
    rumbleLp.connect(this._rumbleGain);
    this._rumbleGain.connect(master);
    this._rumbleOsc.start();

    // Aerodynamic High-Speed Wind Rush
    const windSrc = ctx.createBufferSource();
    windSrc.buffer = this._noiseBuf;
    windSrc.loop = true;
    this._windFilter = ctx.createBiquadFilter();
    this._windFilter.type = 'bandpass';
    this._windFilter.frequency.value = 340;
    this._windFilter.Q.value = 0.7;
    this._windGain = ctx.createGain();
    this._windGain.gain.value = 0.0;
    windSrc.connect(this._windFilter);
    this._windFilter.connect(this._windGain);
    this._windGain.connect(master);
    windSrc.start();

    this.loaded = true;
    this._decoding = false;
    this._applyStaticVoicing();
  }

  setMuted(m) {
    this.muted = m;
    this.audio.muted = m;
    if (this.audio.master && this.audio.ctx) {
      this.audio.master.gain.setTargetAtTime(m ? 0 : 0.78, this.audio.ctx.currentTime, 0.04);
    }
  }

  update(car, dt = 0.016) {
    if (!this.started || !this.loaded || !this.audio.ctx || this.audio.ctx.state !== 'running') return;
    if (this._popCooldown > 0) this._popCooldown -= dt;
    if (this._shiftCutTimer > 0) this._shiftCutTimer = Math.max(0, this._shiftCutTimer - dt);

    if (this._activeBankCarId !== this.carId) {
      this._mountActiveCarBank();
    }

    const t = this.audio.ctx.currentTime;
    const p = this.profile;
    const rpmSpan = Math.max(1200, p.redlineRpm - p.idleRpm);
    const rpmNorm = clamp((car.rpm - p.idleRpm) / rpmSpan, 0, 1);
    const thr = clamp(car.throttle, 0, 1);
    this._enginePower = (this._enginePower ?? 1) + ((car.engineOff ? 0 : 1) - (this._enginePower ?? 1)) * Math.min(1, dt * 5);
    const muteScale = this.muted ? 0 : this._enginePower;

    // Momentary fuel/ignition cut during upshifts + subtle rev-limiter flutter above 98% redline
    const shiftCut = this._shiftCutTimer > 0 ? 0.20 : 1.0;
    const limiter = (rpmNorm > 0.98 && thr > 0.5) ? (0.76 + 0.24 * Math.sin(t * 155)) : 1.0;

    // 1. Equal-Power 3-Band Real Recorded Engine Loop Crossfade (`idle <-> mid <-> high`)
    // Full throttle shifts the mid->high transition slightly earlier so full-load pulls roar naturally!
    const loadBias = (thr - 0.35) * 0.09 + (car.nitroActive ? 0.07 : 0);
    const u1 = smoothWindow(rpmNorm + loadBias * 0.5, p.idleToMidStart, p.idleToMidEnd);
    const u2 = smoothWindow(rpmNorm + loadBias, p.midToHighStart, p.midToHighEnd);

    const wIdle = Math.cos(u1 * Math.PI * 0.5);
    const wMid  = Math.sin(u1 * Math.PI * 0.5) * Math.cos(u2 * Math.PI * 0.5);
    const wHigh = Math.sin(u1 * Math.PI * 0.5) * Math.sin(u2 * Math.PI * 0.5);

    // Overall acoustic load envelope (idle purrs quietly; full-throttle high-RPM opens full chest SPL)
    const splDrive = p.engineGain * (0.52 + thr * 0.36 + rpmNorm * 0.24 + (car.nitroActive ? 0.10 : 0)) * shiftCut * limiter * muteScale;

    if (this._idleSrc && this._idleGain) {
      const iRate = clamp(car.rpm / p.refRpmIdle, 0.68, 1.85);
      this._idleSrc.playbackRate.setTargetAtTime(iRate, t, 0.026);
      this._idleGain.gain.setTargetAtTime(wIdle * splDrive * 0.86, t, 0.032);
    }
    if (this._midSrc && this._midGain) {
      const mRate = clamp(car.rpm / p.refRpmMid, 0.48, 1.55);
      this._midSrc.playbackRate.setTargetAtTime(mRate, t, 0.024);
      this._midGain.gain.setTargetAtTime(wMid * splDrive * 1.02, t, 0.030);
    }
    if (this._highSrc && this._highGain) {
      const hRate = clamp(car.rpm / p.refRpmHigh, 0.54, 1.38);
      this._highSrc.playbackRate.setTargetAtTime(hRate, t, 0.022);
      this._highGain.gain.setTargetAtTime(wHigh * splDrive * 1.08, t, 0.028);
    }

    // 2. Dynamic Exhaust Valve / Throttle-Load Tone & Urban Canyon Convolver Reverb
    if (this._engFilter && this._lowShelf) {
      const openFactor = clamp(0.22 + thr * 0.62 + rpmNorm * 0.36 + (car.nitroActive ? 0.20 : 0), 0, 1);
      const cutoff = p.coastCutoffHz + (p.wotCutoffHz - p.coastCutoffHz) * openFactor;
      this._engFilter.frequency.setTargetAtTime(cutoff, t, 0.038);
      this._lowShelf.gain.setTargetAtTime(p.lowShelfDb + thr * 2.0, t, 0.045);
    }
    if (this._reverbSend) {
      const envRev = getAcousticReverbFactor(car.x, car.z);
      this._reverbSend.gain.setTargetAtTime(envRev * 0.42 * muteScale, t, 0.11);
    }

    // 3. Physical Turbo Boost Spool Air Induction Hiss (Porsche Turbo & BMW M4 Bi-Turbo; 0 on NA Ferrari/Aventador)
    if (this._turboHissGain && this._turboHissFilter) {
      if (p.turboMode !== 'none') {
        const spoolDrive = rpmNorm > p.spoolThreshold
          ? Math.min(1, ((rpmNorm - p.spoolThreshold) / Math.max(0.2, 1 - p.spoolThreshold)) * 1.25) * (thr * 0.92 + (car.nitroActive ? 0.45 : 0))
          : 0;
        const rate = spoolDrive > this._boostPsi ? p.spoolUpRate : p.spoolDownRate;
        this._boostPsi += (Math.min(1.15, spoolDrive) - this._boostPsi) * Math.min(1, dt * rate);

        const isSingle = p.turboMode === 'single_kkk';
        const hissVol = this._boostPsi * (isSingle ? 0.038 : 0.032) * muteScale;
        this._turboHissFilter.frequency.setTargetAtTime(isSingle ? (1900 + this._boostPsi * 2100) : (2400 + this._boostPsi * 2400), t, 0.05);
        this._turboHissGain.gain.setTargetAtTime(hissVol, t, 0.05);
      } else {
        this._boostPsi = 0;
        this._turboHissGain.gain.setTargetAtTime(0.0, t, 0.04);
      }
    }

    // 4. Curb Rumble, Nitro Afterburner, Tire Screech & High-Speed Wind Rush
    if (this._rumbleOsc && this._rumbleGain) {
      this._rumbleOsc.frequency.setTargetAtTime(42 + Math.min(car.speedKmh, 280) * 0.22, t, 0.03);
      this._rumbleGain.gain.setTargetAtTime(car.curbRumble * 0.22 * muteScale, t, 0.03);
    }
    if (this._boostSrc && this._boostGain) {
      this._boostSrc.playbackRate.setTargetAtTime(0.92 + rpmNorm * 0.40, t, 0.05);
      this._boostGain.gain.setTargetAtTime(car.nitroActive ? 0.36 * muteScale : 0, t, 0.06);
    }
    const slip = (car.drifting && car.grounded) ? car.driftIntensity : 0;
    const hardBrake = (car.braking && car.grounded && car.speedKmh > 65) ? 0.22 : 0;
    const skidLvl = Math.min(1, slip + hardBrake);
    if (this._skidASrc && this._skidAGain) {
      this._skidASrc.playbackRate.setTargetAtTime(0.88 + Math.min(car.speedKmh, 240) / 520, t, 0.05);
      this._skidAGain.gain.setTargetAtTime(skidLvl * 0.34 * muteScale, t, 0.045);
    }
    if (this._skidBSrc && this._skidBGain) {
      this._skidBSrc.playbackRate.setTargetAtTime(0.95 + slip * 0.28, t, 0.05);
      this._skidBGain.gain.setTargetAtTime(slip * 0.26 * muteScale, t, 0.05);
    }
    if (this._windGain && this._windFilter) {
      const windNorm = clamp((car.speedKmh - 120) / 220, 0, 1);
      this._windGain.gain.setTargetAtTime(windNorm * windNorm * 0.15 * muteScale, t, 0.08);
      this._windFilter.frequency.setTargetAtTime(240 + windNorm * 660, t, 0.08);
    }

    // 5. Real Recorded Upshift Cracks, Wastegate Blow-Off & Overrun Exhaust Burbles!
    const upshift = car.gear > this._prevGear && car.gear >= 2 && car.speedKmh > 44;
    const liftOff = this._prevThrottle > 0.50 && thr < 0.12 && rpmNorm > 0.46;
    const nitroRelease = this._prevNitro && !car.nitroActive;

    if (upshift) {
      this._shiftCutTimer = p.shiftCutSec;
    }

    if (!this.muted && this._popCooldown <= 0) {
      const hadBoost = this._boostPsi;
      if (upshift) {
        this._playRealExhaustPop(p, true, hadBoost);
        this._popCooldown = 0.24;
      } else if (liftOff) {
        this._playRealExhaustPop(p, false, hadBoost);
        this._popCooldown = 0.42;
      }
      if (nitroRelease && p.turboMode !== 'none') {
        this._playTurboBOV(0.22, p.turboMode === 'single_kkk');
      }
    }
    if (upshift && p.turboMode === 'single_kkk') {
      this._boostPsi *= 0.50;
    }

    this._prevGear = car.gear;
    this._prevThrottle = thr;
    this._prevNitro = car.nitroActive;
  }

  /**
   * Plays the car's REAL recorded overrun/upshift exhaust crackle buffer (`<car>_pop.ogg`)
   * routed through the engine bus (so it naturally echoes inside Downtown skyscraper canyons!).
   */
  _playRealExhaustPop(p, isUpshift, boostLevel) {
    const ctx = this.audio.ctx;
    if (!ctx || this.muted || ctx.state !== 'running') return;
    const popBuf = this._buffers[`${p.id}_pop`];
    const t = ctx.currentTime;

    if (popBuf) {
      const src = ctx.createBufferSource();
      src.buffer = popBuf;
      // Subtle ±5% natural pitch variation so consecutive pops never sound pre-canned
      src.playbackRate.setValueAtTime((isUpshift ? 1.04 : 0.96) + (Math.random() - 0.5) * 0.10, t);

      const g = ctx.createGain();
      const peak = p.popGain * (isUpshift ? 0.85 : 1.0);
      const maxDur = isUpshift ? Math.min(popBuf.duration, 0.36) : popBuf.duration;
      g.gain.setValueAtTime(peak, t);
      if (isUpshift && maxDur < popBuf.duration) {
        g.gain.setValueAtTime(peak, t + Math.max(0.05, maxDur - 0.10));
        g.gain.exponentialRampToValueAtTime(0.002, t + maxDur);
      }

      src.connect(g);
      g.connect(this._engComp || this.audio.master);
      src.start(t, 0, maxDur + 0.02);
    }

    if (p.turboMode !== 'none' && boostLevel > 0.24) {
      this._playTurboBOV((isUpshift ? 0.13 : 0.16) * Math.min(1.2, boostLevel), p.turboMode === 'single_kkk');
    }
  }

  _playTurboBOV(vol = 0.18, flutter = false) {
    const ctx = this.audio.ctx;
    if (!ctx || !this._noiseBuf || this.muted) return;
    const t = ctx.currentTime;

    if (flutter) {
      const chirps = [
        [0.00, 3800, 1.00, 0.062],
        [0.060, 3350, 0.76, 0.058],
        [0.116, 2950, 0.52, 0.056],
        [0.170, 2550, 0.34, 0.062],
      ];
      for (let i = 0; i < chirps.length; i++) {
        const [dtOff, freq, amp, dur] = chirps[i];
        const st = t + dtOff;
        const src = ctx.createBufferSource();
        src.buffer = this._noiseBuf;
        const filt = ctx.createBiquadFilter();
        filt.type = 'bandpass';
        filt.frequency.setValueAtTime(freq, st);
        filt.frequency.exponentialRampToValueAtTime(freq * 0.68, st + dur);
        filt.Q.value = 5.6;
        const g = ctx.createGain();
        g.gain.setValueAtTime(Math.max(0.002, vol * amp), st);
        g.gain.exponentialRampToValueAtTime(0.001, st + dur);
        src.connect(filt);
        filt.connect(g);
        g.connect(this.audio.master);
        src.start(st, Math.random() * 0.7, dur + 0.015);
      }
      return;
    }

    const src = ctx.createBufferSource();
    src.buffer = this._noiseBuf;
    const filt = ctx.createBiquadFilter();
    filt.type = 'bandpass';
    filt.frequency.setValueAtTime(3600, t);
    filt.frequency.exponentialRampToValueAtTime(1400, t + 0.18);
    filt.Q.value = 3.4;
    const g = ctx.createGain();
    g.gain.setValueAtTime(Math.max(0.002, vol), t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.20);
    src.connect(filt);
    filt.connect(g);
    g.connect(this.audio.master);
    src.start(t, Math.random() * 0.5, 0.22);
  }

  playDopplerWhoosh(position, speedKmh = 180) {
    const ctx = this.audio.ctx;
    if (this.muted || !ctx || !this._noiseBuf || ctx.state !== 'running') return;
    const t = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this._noiseBuf;
    const filt = ctx.createBiquadFilter();
    filt.type = 'bandpass';
    const fStart = 950 + Math.min(speedKmh, 340) * 3.0;
    filt.frequency.setValueAtTime(fStart, t);
    filt.frequency.exponentialRampToValueAtTime(180, t + 0.34);
    filt.Q.value = 2.4;
    const g = ctx.createGain();
    const peak = Math.min(0.45, 0.16 + (speedKmh / 320) * 0.28);
    g.gain.setValueAtTime(0.001, t);
    g.gain.linearRampToValueAtTime(peak, t + 0.08);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.36);
    const out = position ? this.audio._makePanner(position, 3, 45) : this.audio.master;
    src.connect(filt);
    filt.connect(g);
    g.connect(out);
    src.start(t, Math.random() * 0.5, 0.38);
  }

  /** One short burst of filtered noise, the base of footsteps and door sounds. */
  _noiseHit(delay, type, freq, q, vol, dur) {
    const ctx = this.audio.ctx;
    if (this.muted || !ctx || !this._noiseBuf || ctx.state !== 'running') return;
    const t = ctx.currentTime + delay, src = ctx.createBufferSource(), filt = ctx.createBiquadFilter(), g = ctx.createGain();
    src.buffer = this._noiseBuf;
    filt.type = type; filt.frequency.value = freq; filt.Q.value = q;
    g.gain.setValueAtTime(0.001, t);
    g.gain.exponentialRampToValueAtTime(vol, t + 0.006);
    g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    src.connect(filt); filt.connect(g); g.connect(this.audio.master);
    src.start(t, Math.random() * Math.max(0, this._noiseBuf.duration - dur - 0.1)); src.stop(t + dur + 0.02);
  }

  playFootstep(speed, surface) {
    const soft = surface === 'offroad' || surface === 'sand', vol = Math.min(0.3, 0.07 + speed * 0.035), vary = 0.88 + Math.random() * 0.24;
    this._noiseHit(0, 'lowpass', (soft ? 320 : 210) * vary, 0.8, vol * 1.5, 0.09);
    this._noiseHit(0.012, 'bandpass', (soft ? 900 : 2100) * vary, soft ? 0.6 : 1.1, vol * (soft ? 0.7 : 0.35), soft ? 0.13 : 0.05);
  }

  playDoor(shut) {
    this._noiseHit(0, 'bandpass', 2600, 4, 0.22, 0.035);
    this._noiseHit(shut ? 0.02 : 0.06, 'lowpass', shut ? 170 : 420, 0.9, shut ? 0.8 : 0.16, shut ? 0.2 : 0.1);
  }

  playLandingThump(impactVel = 6) {
    const ctx = this.audio.ctx;
    if (this.muted || !ctx || ctx.state !== 'running') return;
    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(105, t);
    osc.frequency.exponentialRampToValueAtTime(28, t + 0.16);
    const vol = Math.min(0.55, 0.18 + impactVel * 0.032);
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.18);
    osc.connect(g);
    g.connect(this.audio.master);
    osc.start(t);
    osc.stop(t + 0.20);
  }

  _playBuffer(buf, vol = 0.6, rate = 1.0) {
    const ctx = this.audio.ctx;
    if (this.muted || !ctx || !buf || ctx.state !== 'running') return;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = rate;
    const g = ctx.createGain();
    g.gain.value = vol;
    src.connect(g);
    g.connect(this.audio.master);
    src.start();
  }

  playHorn() {
    this.unlock();
    const ctx = this.audio.ctx;
    if (this.muted || !ctx || ctx.state !== 'running') return;
    const freqs = this.profile?.hornFreqs || [440, 554.37];
    const t = ctx.currentTime;
    const filt = ctx.createBiquadFilter();
    filt.type = 'lowpass';
    filt.frequency.value = 1850;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, t);
    g.gain.linearRampToValueAtTime(0.16, t + 0.018);
    g.gain.setValueAtTime(0.16, t + 0.26);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.34);
    filt.connect(g);
    g.connect(this.audio.master);
    for (let i = 0; i < freqs.length; i++) {
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freqs[i], t);
      osc.connect(filt);
      osc.start(t);
      osc.stop(t + 0.35);
    }
    if (this._buffers.honk) {
      this._playBuffer(this._buffers.honk, 0.22, freqs[0] / 415);
    }
  }

  playImpact(intensity = 0.6) {
    if (!this.started || this.muted || !this.audio.ctx || this.audio.ctx.state !== 'running') return;
    if (this._buffers.crash) {
      this._playBuffer(this._buffers.crash, Math.min(0.85, 0.30 + intensity * 0.55), 0.92 + Math.random() * 0.18);
    } else {
      this.audio.playSynth('impact', null, Math.min(0.65, 0.25 + intensity * 0.45));
    }
  }

  /**
   * Menu and race sounds. They bypass the master gain, which is silent while the game is paused.
   * @param {'move' | 'select' | 'back' | 'checkpoint' | 'start' | 'finish' | 'nearMiss'} name
   */
  playUi(name) {
    const ctx = this.audio.ctx;
    if (!ctx || !this.uiOn) return;
    if (!this._uiGain) {
      this._uiGain = ctx.createGain();
      this._uiGain.connect(ctx.destination);
      for (const [key, ears] of Object.entries(this._uiSounds)) {
        const buf = this._uiBuffers[key] = ctx.createBuffer(2, ears[0].length, UI_SOUND_RATE);
        ears.forEach((ear, c) => buf.copyToChannel(ear, c));
      }
    }
    const play = () => {
      const src = ctx.createBufferSource();
      src.buffer = this._uiBuffers[name];
      src.connect(this._uiGain);
      src.start();
    };
    if (ctx.state === 'running') play();
    else if (name !== 'move') ctx.resume().then(play); // The very first click also wakes the sound up
  }
}
