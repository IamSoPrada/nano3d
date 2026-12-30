/**
 * NANO HORIZON — Stage 5 Cinema-Grade WebAudio Racing Sound Suite.
 *
 * Combines REAL recorded MIT/CC0 audio loops + Physical Firing-Order Harmonics + Spatial FX:
 *  - 3-layer seamless RPM x Throttle crossfade (`engine.mp3` + `accelerate.mp3` + `kenney-engine.ogg`)
 *  - Physical Cylinder Firing-Order Harmonic Screamer Layer:
 *      * Ferrari 458 Italia: 4.5L Flat-Plane V8 (4.0× RPM/60 Hz, 9,000 RPM Italian wail!)
 *      * Lamborghini Aventador: 6.5L Naturally Aspirated V12 (6.0× RPM/60 Hz, F1-like howl!)
 *      * Khronos Concept GT: Twin-Turbo V10 (5.0× RPM/60 Hz + audible twin-turbo spool whine!)
 *  - Dynamic Urban Canyon & Neon Tunnel Convolver Reverb (real impulse response echo off skyscrapers!)
 *  - 3D HRTF Doppler Traffic Pass-By Whoosh when rocketing past Police/Taxis/SUVs!
 *  - Tactile FIA Red-White Apex Curb Rumble-Strip Vibration Buzz!
 *  - Gearshift Mechanical Clunk + Exhaust Backfire Crackle + Turbo BOV + Landing Suspension Thump!
 *  - Dual-layer Real Rubber Tire Screech + Real Turbine Nitro Roar + High-Speed Wind + Horn (`H`)!
 */
import { getAcousticReverbFactor } from './world-data.mjs';

const CAR_AUDIO_PROFILES = {
  ferrari:   { pitchMult: 1.18, firingOrder: 4.0, harmGain: 0.085, exhaustBright: 1.24, turboWhine: 0.18, popGain: 0.46 },
  aventador: { pitchMult: 1.26, firingOrder: 6.0, harmGain: 0.105, exhaustBright: 1.32, turboWhine: 0.12, popGain: 0.54 },
  porsche:   { pitchMult: 1.02, firingOrder: 3.0, harmGain: 0.092, exhaustBright: 1.14, turboWhine: 0.88, popGain: 0.52 },
  bmwm4:     { pitchMult: 1.08, firingOrder: 3.0, harmGain: 0.082, exhaustBright: 1.18, turboWhine: 0.72, popGain: 0.58 },
};

const AUDIO_FILES = {
  idle:   './assets/audio/engine.mp3',
  accel:  './assets/audio/accelerate.mp3',
  mech:   './assets/audio/kenney-engine.ogg',
  boost:  './assets/audio/boost.ogg',
  skidA:  './assets/audio/tire-brake.mp3',
  skidB:  './assets/audio/kenney-skid.ogg',
  crash:  './assets/audio/crash.ogg',
  honk:   './assets/audio/honk.ogg',
};

export class RacingAudio {
  constructor(audio3d) {
    this.audio = audio3d;
    this.started = false;
    this.loaded = false;
    this.muted = false;
    this.profile = CAR_AUDIO_PROFILES.ferrari;
    this._buffers = {};
    this._rawArrayBufs = {};
    this._prefetchDone = false;

    // Live audio nodes
    this._idleSrc = null;  this._idleGain = null;
    this._accelSrc = null; this._accelGain = null;
    this._mechSrc = null;  this._mechGain = null;
    this._engFilter = null;
    this._reverbSend = null;
    this._harmOsc1 = null; this._harmOsc2 = null; this._harmGain = null;
    this._turboOsc = null; this._turboGain = null;
    this._rumbleOsc = null; this._rumbleGain = null;
    this._boostSrc = null; this._boostGain = null;
    this._skidASrc = null; this._skidAGain = null;
    this._skidBSrc = null; this._skidBGain = null;
    this._windGain = null; this._windFilter = null;
    this._noiseBuf = null;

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
    if (this.audio.ctx && !this.loaded) this._decodeAndStartLoops();
  }

  setCarProfile(carId) {
    this.profile = CAR_AUDIO_PROFILES[carId] || CAR_AUDIO_PROFILES.ferrari;
  }

  unlock() {
    this.audio.unlock();
    const ctx = this.audio.ctx;
    if (!ctx) return;
    if (!this.started) {
      this.started = true;
      this.audio.master.gain.value = this.muted ? 0 : 0.74;
      if (this._prefetchDone) this._decodeAndStartLoops();
    }
  }

  async _decodeAndStartLoops() {
    const ctx = this.audio.ctx;
    if (!ctx || this.loaded) return;
    this.loaded = true;

    await Promise.all(Object.entries(this._rawArrayBufs).map(async ([key, ab]) => {
      try {
        this._buffers[key] = await ctx.decodeAudioData(ab.slice(0));
      } catch {}
    }));

    const master = this.audio.master;

    // 1. Master Exhaust Bus + Dynamic Urban Canyon / Tunnel Impulse-Response Convolver Reverb!
    this._engFilter = ctx.createBiquadFilter();
    this._engFilter.type = 'lowpass';
    this._engFilter.frequency.value = 1200;
    this._engFilter.Q.value = 1.6;
    this._engFilter.connect(master);

    // Synthesize crisp 0.85s stereo canyon/tunnel impulse response for zero-asset ConvolverNode!
    const irLen = Math.floor(ctx.sampleRate * 0.85);
    const irBuf = ctx.createBuffer(2, irLen, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = irBuf.getChannelData(ch);
      for (let i = 0; i < irLen; i++) {
        const decay = Math.pow(1 - i / irLen, 2.8);
        // Subtle early concrete reflections + smooth tail
        const early = (i === 1800 || i === 4200 || i === 7100) ? 0.65 : 0;
        d[i] = ((Math.random() * 2 - 1) * 0.45 + early) * decay;
      }
    }
    const convolver = ctx.createConvolver();
    convolver.buffer = irBuf;
    this._reverbSend = ctx.createGain();
    this._reverbSend.gain.value = 0.0;
    this._engFilter.connect(this._reverbSend);
    this._reverbSend.connect(convolver);
    convolver.connect(master);

    const makeLoop = (buf, dest) => {
      if (!buf) return { src: null, gain: null };
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      if (buf.duration > 0.6) { src.loopStart = 0.06; src.loopEnd = buf.duration - 0.06; }
      const gain = ctx.createGain();
      gain.gain.value = 0.0;
      src.connect(gain);
      gain.connect(dest);
      src.start(0, Math.min(0.06, buf.duration * 0.1));
      return { src, gain };
    };

    ({ src: this._idleSrc,  gain: this._idleGain }  = makeLoop(this._buffers.idle,  this._engFilter));
    ({ src: this._accelSrc, gain: this._accelGain } = makeLoop(this._buffers.accel, this._engFilter));
    ({ src: this._mechSrc,  gain: this._mechGain }  = makeLoop(this._buffers.mech,  this._engFilter));
    ({ src: this._boostSrc, gain: this._boostGain } = makeLoop(this._buffers.boost, master));
    ({ src: this._skidASrc, gain: this._skidAGain } = makeLoop(this._buffers.skidA, master));
    ({ src: this._skidBSrc, gain: this._skidBGain } = makeLoop(this._buffers.skidB, master));

    // 2. Physical Firing-Order Exhaust Screamer Layer (makes V8 Ferrari vs V12 Aventador unmistakable!)
    this._harmGain = ctx.createGain();
    this._harmGain.gain.value = 0.0;
    const harmFilter = ctx.createBiquadFilter();
    harmFilter.type = 'bandpass';
    harmFilter.frequency.value = 440;
    harmFilter.Q.value = 1.4;
    this._harmOsc1 = ctx.createOscillator();
    this._harmOsc1.type = 'sawtooth';
    this._harmOsc2 = ctx.createOscillator();
    this._harmOsc2.type = 'triangle';
    this._harmOsc1.connect(harmFilter);
    this._harmOsc2.connect(harmFilter);
    harmFilter.connect(this._harmGain);
    this._harmGain.connect(this._engFilter);
    this._harmOsc1.start();
    this._harmOsc2.start();

    // 3. Twin-Turbo Compressor Spool Whine (high-pitched subtle whistle under heavy load!)
    this._turboOsc = ctx.createOscillator();
    this._turboOsc.type = 'sine';
    this._turboOsc.frequency.value = 1800;
    this._turboGain = ctx.createGain();
    this._turboGain.gain.value = 0.0;
    this._turboOsc.connect(this._turboGain);
    this._turboGain.connect(master);
    this._turboOsc.start();

    // 4. Tactile FIA Red-White Apex Curb Rumble-Strip Buzz!
    this._rumbleOsc = ctx.createOscillator();
    this._rumbleOsc.type = 'sawtooth';
    this._rumbleOsc.frequency.value = 58;
    const rumbleLp = ctx.createBiquadFilter();
    rumbleLp.type = 'lowpass';
    rumbleLp.frequency.value = 165;
    this._rumbleGain = ctx.createGain();
    this._rumbleGain.gain.value = 0.0;
    this._rumbleOsc.connect(rumbleLp);
    rumbleLp.connect(this._rumbleGain);
    this._rumbleGain.connect(master);
    this._rumbleOsc.start();

    // 5. Shared Noise Buffer for Wind Rush, Exhaust Pops, Turbo BOV & Doppler Pass-By Whoosh!
    const len = ctx.sampleRate * 2;
    this._noiseBuf = ctx.createBuffer(1, len, ctx.sampleRate);
    const ch = this._noiseBuf.getChannelData(0);
    for (let i = 0; i < len; i++) ch[i] = Math.random() * 2 - 1;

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
  }

  setMuted(m) {
    this.muted = m;
    this.audio.muted = m;
    if (this.audio.master && this.audio.ctx) {
      this.audio.master.gain.setTargetAtTime(m ? 0 : 0.74, this.audio.ctx.currentTime, 0.04);
    }
  }

  update(car, dt = 0.016) {
    if (!this.started || !this.loaded || !this.audio.ctx || this.audio.ctx.state !== 'running') return;
    if (this._popCooldown > 0) this._popCooldown -= dt;

    const t = this.audio.ctx.currentTime;
    const p = this.profile;
    const rpmNorm = Math.max(0, Math.min(1, (car.rpm - 1150) / 7650));
    const thr = car.throttle;
    const muteScale = this.muted ? 0 : 1;

    // 1. Multi-layer real engine samples
    if (this._idleSrc) {
      this._idleSrc.playbackRate.setTargetAtTime((0.72 + rpmNorm * 1.48) * p.pitchMult, t, 0.035);
      this._idleGain.gain.setTargetAtTime((0.26 * (1.0 - rpmNorm * 0.55) + thr * 0.08) * muteScale, t, 0.04);
    }
    if (this._accelSrc) {
      this._accelSrc.playbackRate.setTargetAtTime((0.64 + rpmNorm * 1.36 + (car.nitroActive ? 0.14 : 0)) * p.pitchMult, t, 0.03);
      this._accelGain.gain.setTargetAtTime(Math.min(0.60, (0.12 + thr * 0.52 + rpmNorm * 0.36) * 0.50) * muteScale, t, 0.035);
    }
    if (this._mechSrc) {
      this._mechSrc.playbackRate.setTargetAtTime((0.78 + rpmNorm * 1.40) * p.pitchMult, t, 0.04);
      this._mechGain.gain.setTargetAtTime((0.09 + rpmNorm * 0.21) * muteScale, t, 0.05);
    }

    // 2. Physical Firing-Order V8 / V10 / V12 Screamer Harmonics
    if (this._harmOsc1) {
      const fireHz = (car.rpm / 60) * p.firingOrder;
      this._harmOsc1.frequency.setTargetAtTime(fireHz, t, 0.025);
      this._harmOsc2.frequency.setTargetAtTime(fireHz * 1.5, t, 0.025);
      const screamVol = p.harmGain * (0.25 + thr * 0.45 + rpmNorm * rpmNorm * 0.75) * muteScale;
      this._harmGain.gain.setTargetAtTime(screamVol, t, 0.035);
    }

    // 3. Dynamic Exhaust Cutoff + Urban Canyon / Tunnel Convolver Reverb!
    if (this._engFilter) {
      const cutoff = (520 + rpmNorm * 3800 + thr * 1500 + (car.nitroActive ? 1400 : 0)) * p.exhaustBright;
      this._engFilter.frequency.setTargetAtTime(Math.min(7600, cutoff), t, 0.04);
    }
    if (this._reverbSend) {
      const envRev = getAcousticReverbFactor(car.x, car.z);
      this._reverbSend.gain.setTargetAtTime(envRev * 0.42 * muteScale, t, 0.12);
    }

    // 4. Twin-Turbo Spool Whine under load / Nitro
    if (this._turboOsc) {
      const turboFreq = 1650 + rpmNorm * 3200 + (car.nitroActive ? 1100 : 0);
      this._turboOsc.frequency.setTargetAtTime(turboFreq, t, 0.05);
      const tVol = p.turboWhine * (thr * rpmNorm * 0.028 + (car.nitroActive ? 0.025 : 0)) * muteScale;
      this._turboGain.gain.setTargetAtTime(tVol, t, 0.06);
    }

    // 5. Apex Curb Rumble-Strip Tactile Buzz!
    if (this._rumbleOsc) {
      this._rumbleOsc.frequency.setTargetAtTime(42 + Math.min(car.speedKmh, 280) * 0.22, t, 0.03);
      this._rumbleGain.gain.setTargetAtTime(car.curbRumble * 0.24 * muteScale, t, 0.03);
    }

    // 6. Nitro Afterburner, Tire Screech & Wind Rush
    if (this._boostSrc) {
      this._boostSrc.playbackRate.setTargetAtTime(0.92 + rpmNorm * 0.40, t, 0.05);
      this._boostGain.gain.setTargetAtTime(car.nitroActive ? 0.42 * muteScale : 0, t, 0.06);
    }
    const slip = (car.drifting && car.grounded) ? car.driftIntensity : 0;
    const hardBrake = (car.braking && car.grounded && car.speedKmh > 65) ? 0.22 : 0;
    const skidLvl = Math.min(1, slip + hardBrake);
    if (this._skidASrc) {
      this._skidASrc.playbackRate.setTargetAtTime(0.88 + Math.min(car.speedKmh, 240) / 520, t, 0.05);
      this._skidAGain.gain.setTargetAtTime(skidLvl * 0.34 * muteScale, t, 0.045);
    }
    if (this._skidBSrc) {
      this._skidBSrc.playbackRate.setTargetAtTime(0.95 + slip * 0.28, t, 0.05);
      this._skidBGain.gain.setTargetAtTime(slip * 0.26 * muteScale, t, 0.05);
    }
    if (this._windGain) {
      const windNorm = Math.max(0, Math.min(1, (car.speedKmh - 120) / 220));
      this._windGain.gain.setTargetAtTime(windNorm * windNorm * 0.16 * muteScale, t, 0.08);
      this._windFilter.frequency.setTargetAtTime(240 + windNorm * 660, t, 0.08);
    }

    // 7. Gearshift Mechanical Clunk + Exhaust Crackle Backfire + Turbo BOV!
    if (!this.muted && this._popCooldown <= 0) {
      const upshift = car.gear > this._prevGear && car.gear >= 2 && car.speedKmh > 52;
      const liftOff = this._prevThrottle > 0.5 && thr < 0.1 && car.rpm > 5400;
      const nitroRelease = this._prevNitro && !car.nitroActive;
      if (upshift || liftOff) {
        this._playExhaustPop(upshift ? p.popGain : p.popGain * 0.82, upshift);
        this._popCooldown = 0.26;
      }
      if (nitroRelease || (upshift && p.turboWhine > 0.45)) {
        this._playTurboBOV(nitroRelease ? 0.28 : 0.14 * p.turboWhine);
      }
    }

    this._prevGear = car.gear;
    this._prevThrottle = thr;
    this._prevNitro = car.nitroActive;
  }

  _playExhaustPop(vol = 0.38, withClunk = false) {
    const ctx = this.audio.ctx;
    if (!ctx || !this._noiseBuf || this.muted) return;
    const t = ctx.currentTime;
    for (let k = 0; k < 2; k++) {
      const st = t + k * 0.052;
      const src = ctx.createBufferSource();
      src.buffer = this._noiseBuf;
      const filt = ctx.createBiquadFilter();
      filt.type = 'bandpass';
      filt.frequency.value = k === 0 ? 185 : 290;
      filt.Q.value = 2.0;
      const g = ctx.createGain();
      g.gain.setValueAtTime(vol * (k === 0 ? 1.0 : 0.55), st);
      g.gain.exponentialRampToValueAtTime(0.001, st + 0.095);
      src.connect(filt); filt.connect(g); g.connect(this._engFilter || this.audio.master);
      src.start(st, Math.random() * 0.5, 0.12);
    }
    if (withClunk) {
      // Crisp sequential gearbox mechanical thump
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(145, t);
      osc.frequency.exponentialRampToValueAtTime(48, t + 0.05);
      g.gain.setValueAtTime(0.24, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.06);
      osc.connect(g); g.connect(this.audio.master);
      osc.start(t); osc.stop(t + 0.07);
    }
  }

  _playTurboBOV(vol = 0.22) {
    const ctx = this.audio.ctx;
    if (!ctx || !this._noiseBuf || this.muted) return;
    const t = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this._noiseBuf;
    const filt = ctx.createBiquadFilter();
    filt.type = 'bandpass';
    filt.frequency.setValueAtTime(3600, t);
    filt.frequency.exponentialRampToValueAtTime(1350, t + 0.22);
    filt.Q.value = 4.5;
    const g = ctx.createGain();
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.25);
    src.connect(filt); filt.connect(g); g.connect(this.audio.master);
    src.start(t, Math.random() * 0.5, 0.27);
  }

  /**
   * 3D HRTF Spatial Doppler Air-Whoosh when flying past AI traffic cars at high speed!
   */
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
    src.connect(filt); filt.connect(g); g.connect(out);
    src.start(t, Math.random() * 0.5, 0.38);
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
    osc.connect(g); g.connect(this.audio.master);
    osc.start(t); osc.stop(t + 0.20);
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
    this._playBuffer(this._buffers.honk, 0.52, 1.0);
  }

  playImpact(intensity = 0.6) {
    if (!this.started || this.muted || !this.audio.ctx || this.audio.ctx.state !== 'running') return;
    if (this._buffers.crash) {
      this._playBuffer(this._buffers.crash, Math.min(0.85, 0.30 + intensity * 0.55), 0.92 + Math.random() * 0.18);
    } else {
      this.audio.playSynth('impact', null, Math.min(0.65, 0.25 + intensity * 0.45));
    }
  }

  playTone(freqStart, freqEnd, dur = 0.18, type = 'triangle', vol = 0.22) {
    if (this.muted || !this.audio.ctx || this.audio.ctx.state !== 'running') return;
    const ctx = this.audio.ctx, t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freqStart, t);
    osc.frequency.exponentialRampToValueAtTime(freqEnd, t + dur);
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    osc.connect(g);
    g.connect(this.audio.master);
    osc.start(t);
    osc.stop(t + dur + 0.02);
  }

  playCheckpoint() {
    this.playTone(587.3, 880, 0.14, 'triangle', 0.20);
    setTimeout(() => this.playTone(880, 1174.6, 0.20, 'sine', 0.18), 85);
  }

  playFinish() {
    [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => {
      setTimeout(() => this.playTone(f, f * 1.02, 0.24, 'triangle', 0.22), i * 85);
    });
  }

  playNearMiss() {
    this.playTone(740, 1120, 0.10, 'sine', 0.15);
  }
}
