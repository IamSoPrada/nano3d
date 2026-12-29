/**
 * Nano3D Module: Retina/HiDPI Smart Presets & Adaptive Dynamic Resolution Scaling (`@iamsopradayou/nano3d/quality`).
 *
 * Zero-dependency, zero-Core-bloat plugin (~0.8 KB gzip) that:
 * - Auto-detects HiDPI / Retina / 4K displays (`devicePixelRatio >= 1.75` or >= 1440p backing store)
 * - Broadcasts `setFastMode(bool)` / `fastMode` to all attached Nano3D & custom game plugins
 *   (`GIPlugin`, `PostFXPlugin`, terrain/sky/water/grass plugins, etc.) regardless of registration order
 * - Runs hysteresis-stabilized Adaptive DRS to sustain `targetFps` (default 60 FPS) without oscillation
 */

export class QualityPlugin {
  constructor(opts = {}) {
    this.preset = opts.preset ?? 'auto'; // 'auto' | 'performance' | 'balanced' | 'ultra'
    this.adaptiveDRS = opts.adaptiveDRS !== false;
    this.targetFps = opts.targetFps ?? 60;
    this.minScale = Math.max(0.5, Math.min(1.0, opts.minScale ?? 0.55));
    this.maxScale = Math.max(this.minScale, Math.min(1.0, opts.maxScale ?? 1.0));
    this.stepDown = opts.stepDown ?? 0.05;
    this.stepUp = opts.stepUp ?? 0.05;
    this.sampleInterval = opts.sampleInterval ?? 0.8;
    this.cooldownSec = opts.cooldownSec ?? 2.5;
    this.hiDpiThreshold = opts.hiDpiThreshold ?? 1.75;
    this.onChange = opts.onChange ?? null;

    this.fastMode = false;
    this.resolvedPreset = 'balanced';
    this.avgFps = 0;
    this.dpr = 1;
    this.isHiDPI = false;

    this._engine = null;
    this._r = null;
    this._syncedPlugins = new WeakSet();
    this._warmup = 1.2;
    this._accDt = 0;
    this._frames = 0;
    this._sinceDrop = 0;
    this._presetMaxScale = this.maxScale;
    this._probe = null;
    this._capFps = 0;
  }

  async init(engine) {
    this._engine = engine;
    this._r = engine.renderer;
    this._detectDisplay();
    this.setPreset(this.preset);
  }

  _detectDisplay() {
    const rawDpr = typeof window !== 'undefined' ? (window.devicePixelRatio || 1) : 1;
    this.dpr = Math.min(rawDpr, 2);
    const w = this._r?.width || 0;
    const h = this._r?.height || 0;
    this.isHiDPI = this.dpr >= this.hiDpiThreshold || (w * h >= 2560 * 1440);
  }

  _applyFastModeToPlugin(p, enabled) {
    if (!p || p === this) return;
    if (typeof p.setFastMode === 'function') {
      p.setFastMode(enabled);
    } else if ('fastMode' in p) {
      p.fastMode = enabled;
      if (typeof p._writeParams === 'function') p._writeParams();
    }
    this._syncedPlugins.add(p);
  }

  setFastMode(enabled) {
    this.fastMode = !!enabled;
    const plugins = this._engine?.plugins || [];
    for (let i = 0; i < plugins.length; i++) {
      this._applyFastModeToPlugin(plugins[i], this.fastMode);
    }
  }

  setAdaptiveDRS(enabled) {
    this.adaptiveDRS = !!enabled;
    this._accDt = 0;
    this._frames = 0;
    this._probe = null;
    this._capFps = 0;
  }

  setPreset(preset) {
    this.preset = preset || 'auto';
    this._detectDisplay();
    const eff = this.preset === 'auto' ? 'balanced' : this.preset;
    this.resolvedPreset = eff;

    let scale, fast, lodPx;
    if (eff === 'performance') {
      fast = true;
      scale = this.isHiDPI ? 0.60 : 0.75;
      lodPx = 3.2;
    } else if (eff === 'ultra') {
      fast = false;
      scale = 1.0;
      lodPx = 1.5;
    } else {
      // 'balanced' (default & 'auto')
      fast = true;
      scale = this.isHiDPI ? 0.70 : 0.90;
      lodPx = 2.2;
    }

    const clamped = Math.max(this.minScale, Math.min(this.maxScale, scale));
    this._presetMaxScale = eff === 'ultra' ? this.maxScale : Math.min(this.maxScale, Math.max(clamped, this.isHiDPI ? 0.85 : 1.0));
    this.setFastMode(fast);
    if (this._r) {
      this._r.lodErrorPx = lodPx;
      this._r.setRenderScale(clamped);
    }
    this._warmup = 1.0;
    this._accDt = 0;
    this._frames = 0;
    this._sinceDrop = 0;
    this._probe = null;
    this._capFps = 0;
    this.onChange?.(this.getState());
    return this.getState();
  }

  onResize() {
    this._detectDisplay();
    this._warmup = Math.max(this._warmup, 0.8);
    this._accDt = 0;
    this._frames = 0;
  }

  onBeforeRender(_scene, _camera, _elapsedSec, dt) {
    // Sync any plugins attached AFTER QualityPlugin
    const plugins = this._engine?.plugins;
    if (plugins) {
      for (let i = 0; i < plugins.length; i++) {
        const p = plugins[i];
        if (p !== this && !this._syncedPlugins.has(p)) {
          this._applyFastModeToPlugin(p, this.fastMode);
        }
      }
    }

    if (!this.adaptiveDRS || !this._r || dt <= 0) return;

    this._sinceDrop += dt;
    if (this._warmup > 0) {
      this._warmup -= dt;
      return;
    }

    this._accDt += dt;
    this._frames++;
    if (this._accDt < this.sampleInterval) return;

    const avgFps = this._frames / this._accDt;
    this.avgFps = +avgFps.toFixed(1);
    this._accDt = 0;
    this._frames = 0;

    const targetMs = 1000 / Math.max(15, this.targetFps);
    const gpuMs = this._r.stats?.gpuMs || 0;
    const cpuMs = this._engine?.lastFrameCpuMs || 0;
    const curScale = this._r.renderScale;

    if (this._capFps > 0 && avgFps > this._capFps * 1.12) this._capFps = 0;

    // Verify whether a previous probe drop (when gpuMs unavailable) actually improved FPS; if not (e.g. 30 Hz VSync cap), roll back!
    if (this._probe) {
      const pr = this._probe;
      this._probe = null;
      if (gpuMs === 0 && avgFps < pr.prevFps + 1.5 && avgFps < this.targetFps * 0.90) {
        this._capFps = Math.max(this._capFps, avgFps);
        if (pr.prevScale > curScale + 0.005) {
          this._r.setRenderScale(pr.prevScale);
          this.onChange?.(this.getState());
        }
        return;
      }
    }

    // Do not drop GPU resolution when CPU-bound, when hardware GPU time has >=20% headroom, or when locked at a 30 Hz VSync cap
    const gpuClearlyIdle = gpuMs > 0 && gpuMs < targetMs * 0.80;
    const cpuBottleneck = gpuMs === 0 && cpuMs > targetMs * 0.85;
    const vsyncCapped = gpuMs === 0 && this._capFps > 0 && avgFps >= this._capFps * 0.88;

    if ((avgFps < this.targetFps * 0.90 && !gpuClearlyIdle && !cpuBottleneck && !vsyncCapped) || (gpuMs > 0 && gpuMs > targetMs * 0.92)) {
      const next = Math.max(this.minScale, +(curScale - this.stepDown).toFixed(2));
      this._sinceDrop = 0;
      if (next < curScale - 0.005) {
        if (gpuMs === 0) this._probe = { prevScale: curScale, prevFps: avgFps };
        this._r.setRenderScale(next);
        this.onChange?.(this.getState());
      }
      return;
    }

    // Hysteresis step-up only after cooldownSec of smooth headroom
    if (
      this._sinceDrop >= this.cooldownSec &&
      avgFps >= this.targetFps * 0.97 &&
      (gpuMs === 0 || gpuMs < targetMs * 0.72) &&
      curScale < this._presetMaxScale - 0.005
    ) {
      const next = Math.min(this._presetMaxScale, +(curScale + this.stepUp).toFixed(2));
      if (next > curScale + 0.005) {
        this._r.setRenderScale(next);
        this.onChange?.(this.getState());
      }
    }
  }

  getState() {
    return {
      preset: this.preset,
      resolvedPreset: this.resolvedPreset,
      isHiDPI: this.isHiDPI,
      dpr: this.dpr,
      fastMode: this.fastMode,
      renderScale: this._r ? this._r.renderScale : 1.0,
      adaptiveDRS: this.adaptiveDRS,
      targetFps: this.targetFps,
      avgFps: this.avgFps,
    };
  }

  dispose() {
    this._engine = null;
    this._r = null;
  }
}
