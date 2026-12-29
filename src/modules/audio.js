/**
 * Nano3D Module: Zero-Dep 3D Spatial WebAudio (HRTF Panner + Clip Loader + Procedural SFX Synth).
 */
export class Audio3D {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.masterGain = null;
    this.buffers = new Map();
    this.muted = false;
  }

  unlock() {
    if (!this.ctx) {
      const AC = typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext);
      if (!AC) return null;
      this.ctx = new AC();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.7;
      this.master.connect(this.ctx.destination);
      this.masterGain = this.master;
    }
    if (this.ctx.state === 'suspended') this.ctx.resume();
    return this.ctx;
  }

  setListener(camera) {
    if (!this.ctx || this.ctx.state !== 'running') return;
    const l = this.ctx.listener;
    const p = camera.position, v = camera.view;
    if (l.positionX) {
      l.positionX.value = p[0]; l.positionY.value = p[1]; l.positionZ.value = p[2];
      l.forwardX.value = -v[2]; l.forwardY.value = -v[6]; l.forwardZ.value = -v[10];
      l.upX.value = v[1]; l.upY.value = v[5]; l.upZ.value = v[9];
    }
  }

  async loadClip(name, url) {
    this.unlock();
    if (!this.ctx) throw new Error('AudioContext unavailable');
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch audio ${url}: ${resp.status}`);
    const decoded = await this.ctx.decodeAudioData(await resp.arrayBuffer());
    this.buffers.set(name, decoded);
    return decoded;
  }

  async load(name, url) {
    return this.loadClip(name, url);
  }

  _makePanner(pos, refDist = 4, maxDist = 80) {
    const p = this.ctx.createPanner();
    p.panningModel = 'HRTF';
    p.distanceModel = 'inverse';
    p.refDistance = refDist;
    p.maxDistance = maxDist;
    p.positionX.value = pos[0]; p.positionY.value = pos[1]; p.positionZ.value = pos[2];
    p.connect(this.master);
    return p;
  }

  /**
   * Plays a loaded audio clip either with options object:
   *   play(name, position, { volume, loop, rate, refDistance, maxDistance })
   * or legacy positional arguments:
   *   play(name, position, volume, rate)
   */
  play(name, position = null, optsOrVol = {}, rateArg = 1.0) {
    if (this.muted || !this.ctx || !this.buffers.has(name)) return null;
    const opts = typeof optsOrVol === 'number'
      ? { volume: optsOrVol, rate: rateArg }
      : (optsOrVol || {});
    const src = this.ctx.createBufferSource();
    src.buffer = this.buffers.get(name);
    src.loop = !!opts.loop;
    src.playbackRate.value = opts.rate ?? 1.0;
    const gain = this.ctx.createGain();
    gain.gain.value = opts.volume ?? 1.0;
    src.connect(gain);
    const panner = position ? this._makePanner(position, opts.refDistance ?? 4, opts.maxDistance ?? 80) : null;
    gain.connect(panner || this.master);
    src.start();
    return { src, panner, gain };
  }

  /**
   * Built-in zero-asset procedural 3D SFX ('laser' | 'impact' | 'step' | 'explosion') for instant prototyping.
   */
  playSynth(kind = 'impact', position = null, volume = 0.5) {
    if (this.muted) return;
    this.unlock();
    if (!this.ctx || this.ctx.state !== 'running') return;
    const t = this.ctx.currentTime;
    const out = position ? this._makePanner(position) : this.master;
    const g = this.ctx.createGain();
    g.connect(out);

    const osc = this.ctx.createOscillator();
    if (kind === 'laser') {
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(920, t);
      osc.frequency.exponentialRampToValueAtTime(140, t + 0.16);
      g.gain.setValueAtTime(volume * 0.4, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.17);
      osc.connect(g); osc.start(t); osc.stop(t + 0.18);
    } else if (kind === 'step') {
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(110, t);
      osc.frequency.exponentialRampToValueAtTime(42, t + 0.06);
      g.gain.setValueAtTime(volume * 0.35, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.07);
      osc.connect(g); osc.start(t); osc.stop(t + 0.08);
    } else {
      osc.type = 'sine';
      osc.frequency.setValueAtTime(180, t);
      osc.frequency.exponentialRampToValueAtTime(28, t + 0.35);
      g.gain.setValueAtTime(volume * 0.8, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.38);
      osc.connect(g); osc.start(t); osc.stop(t + 0.4);
    }
  }

  dispose() {
    this.buffers.clear();
    if (this.ctx) {
      try { this.ctx.close(); } catch {}
    }
    this.ctx = null;
    this.master = null;
    this.masterGain = null;
  }
}
