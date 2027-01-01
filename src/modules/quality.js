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
    this.preset = opts.preset ?? 'auto'; // 'auto' | 'performance' | 'balanced' | 'high' | 'ultra'
    this.adaptiveDRS = opts.adaptiveDRS !== false;
    this.targetFps = opts.targetFps ?? 60;
    this.minPixels = opts.minPixels ?? (960 * 540);
    this.fps120Pixels = opts.fps120Pixels ?? (960 * 540);
    this.fps120CanvasPixels = opts.fps120CanvasPixels ?? (2240 * 1260);
    this.perfPixels = opts.perfPixels ?? (1280 * 720);
    this.balancedPixels = opts.balancedPixels ?? (1600 * 900);
    this.balancedMaxPixels = opts.balancedMaxPixels ?? (2240 * 1260);
    this._explicitMinScale = opts.minScale != null ? Math.max(0.25, Math.min(1.0, opts.minScale)) : null;
    this.minScale = this._explicitMinScale ?? 0.5;
    this.maxScale = Math.max(0.25, Math.min(1.0, opts.maxScale ?? 1.0));
    this.stepDown = opts.stepDown ?? 0.05;
    this.stepUp = opts.stepUp ?? 0.05;
    this.sampleInterval = opts.sampleInterval ?? 0.25;
    this.cooldownSec = opts.cooldownSec ?? 2.5;
    this.hiDpiThreshold = opts.hiDpiThreshold ?? 1.75;
    this.onChange = opts.onChange ?? null;

    this.fastMode = false;
    this.resolvedPreset = 'high';
    this.degradeLevel = 0;
    this.avgFps = 0;
    this.dpr = 1;
    this.isHiDPI = false;

    this._engine = null;
    this._r = null;
    this._syncedPlugins = new WeakSet();
    this._baseMotionBlur = null;
    this._presetTargetScale = 1.0;
    this._warmup = 1.0;
    this._accDt = 0;
    this._frames = 0;
    this._lateFrames = 0;
    this._gpuSum = 0;
    this._gpuCount = 0;
    this._sinceDrop = 0;
    this._presetMaxScale = this.maxScale;
    this._probe = null;
    this._capFps = 0;
    this._lastW = 0;
    this._lastH = 0;
  }

  async init(engine) {
    this._engine = engine;
    this._r = engine.renderer;
    this._lastW = this._r?.width || 0;
    this._lastH = this._r?.height || 0;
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

  _scaleForPixels(px) {
    const area = (this._r?.width || 1600) * (this._r?.height || 900);
    return area > 0 ? Math.min(1.0, Math.sqrt(px / area)) : 1.0;
  }

  _effectiveMinScale() {
    if (this._explicitMinScale != null) return this._explicitMinScale;
    const area = (this._r?.width || 0) * (this._r?.height || 0);
    return area >= this.minPixels ? Math.min(1.0, Math.sqrt(this.minPixels / area)) : 0.5;
  }

  _resetWindow() {
    this._accDt = 0;
    this._frames = 0;
    this._lateFrames = 0;
    this._gpuSum = 0;
    this._gpuCount = 0;
  }

  _applyFastModeToPlugin(p, enabled) {
    if (!p || p === this) return;
    // A plugin whose fast mode is measured as indistinguishable at native resolution keeps it on in 'high' and 'ultra' too
    if (p.fastAtNativeRes && (this.resolvedPreset === 'ultra' || this.resolvedPreset === 'high')) enabled = true;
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
    this._resetWindow();
    this._probe = null;
    this._capFps = 0;
    if (!this.adaptiveDRS && this.degradeLevel !== 0) {
      this.degradeLevel = 0;
      this._applyQualityTier();
    }
  }

  setTargetFps(fps) {
    const next = Math.max(30, Math.min(240, Number(fps) || 60));
    this.targetFps = next;
    const high = next >= 110;
    if (this._engine) {
      this._engine.maxFps = next;
      const wantCap = high ? this.fps120CanvasPixels : 0;
      if (this._engine.maxCanvasPixels !== wantCap) {
        this._engine.maxCanvasPixels = wantCap;
        if (typeof this._engine.resize === 'function') this._engine.resize();
      }
      const csm = this._engine.plugins?.find((p) => 'maxCascadesPerFrame' in p);
      if (csm) {
        csm.maxCascadesPerFrame = high ? 1 : 2;
        csm.invalidate?.();
      }
    }
    return this.setPreset(this.preset);
  }

  _hasRung(rung) {
    const plugins = this._engine?.plugins;
    if (!plugins || this.resolvedPreset === 'performance') return false;
    for (let i = 0; i < plugins.length; i++) {
      const p = plugins[i];
      if (!p || p === this || p.enabled === false) continue;
      if ((rung === 1 || rung === 2) && 'allowDryClearcoat' in p && 'minReflThreshold' in p) return true;
      if (rung === 3 && (('maxActiveLights' in p && 'priorityCount' in p) || ('replacesCoreFog' in p && 'cloudSteps' in p))) return true;
      if (rung === 4 && 'replacesCoreFog' in p && 'cloudSteps' in p) return true;
    }
    return false;
  }

  _nextRung() {
    for (let r = this.degradeLevel + 1; r <= 4; r++) {
      if (this._hasRung(r)) return r;
    }
    return -1;
  }

  _prevRung() {
    for (let r = this.degradeLevel - 1; r >= 1; r--) {
      if (this._hasRung(r)) return r;
    }
    return 0;
  }

  _applyQualityTier() {
    const plugins = this._engine?.plugins;
    if (!plugins) return;
    const eff = this.resolvedPreset;
    const full = eff === 'ultra' || eff === 'high';
    const lv = this.degradeLevel;
    for (let i = 0; i < plugins.length; i++) {
      const p = plugins[i];
      if (!p || p === this) continue;
      if ('allowDryClearcoat' in p && 'minReflThreshold' in p) {
        if (eff === 'performance') {
          p.enabled = false;
        } else {
          p.enabled = true;
          p.maxSteps = full ? (lv >= 1 ? 20 : 36) : (lv >= 1 ? 16 : 28);
          p.resolutionScale = lv >= 2 ? 0.5 : 1.0;
        }
      } else if ('replacesCoreFog' in p && 'cloudSteps' in p) {
        if (eff === 'performance') {
          p.enabled = false;
        } else {
          p.enabled = true;
          p.activeHaloLights = lv >= 3 ? (full ? 16 : 12) : p.maxHaloLights;
          p.fogSteps = full ? (lv >= 4 ? 14 : 24) : (lv >= 4 ? 10 : 16);
          p.cloudSteps = full ? (lv >= 4 ? 18 : 36) : (lv >= 4 ? 14 : 24);
          p.cloudShadowSteps = full ? (lv >= 4 ? 2 : 4) : (lv >= 4 ? 2 : 3);
        }
      } else if ('maxActiveLights' in p && 'priorityCount' in p) {
        p.setEnabled?.(true);
        p.maxActiveLights = (eff !== 'performance' && lv >= 3) ? (full ? 128 : 96) : p.maxLights;
      } else if ('onResolveTAA' in p && 'motionBlur' in p) {
        if (this._baseMotionBlur === null && p.motionBlur > 0) this._baseMotionBlur = p.motionBlur;
        p.enabled = true;
        if (this._baseMotionBlur !== null) {
          p.motionBlur = eff === 'performance' ? 0 : this._baseMotionBlur;
        }
      }
    }
  }

  setPreset(preset) {
    this.preset = preset || 'auto';
    this._detectDisplay();
    this.minScale = +this._effectiveMinScale().toFixed(2);
    const eff = this.preset === 'auto' ? 'high' : this.preset;
    this.resolvedPreset = eff;
    this.degradeLevel = 0;

    const high120 = this.targetFps >= 110;
    if (this._engine) {
      this._engine.maxFps = this.targetFps;
      const csm = this._engine.plugins?.find((p) => 'maxCascadesPerFrame' in p);
      if (csm) csm.maxCascadesPerFrame = high120 ? 1 : 2;
    }

    let scale, fast, lodPx, maxPreset;
    if (eff === 'performance') {
      fast = true;
      scale = this._scaleForPixels(high120 ? this.fps120Pixels : this.perfPixels);
      maxPreset = Math.min(this.maxScale, scale);
      lodPx = 4.5;
    } else if (eff === 'ultra') {
      fast = false;
      scale = high120 ? this._scaleForPixels(this.balancedPixels) : 1.0;
      maxPreset = this.maxScale;
      lodPx = 1.5;
    } else if (eff === 'high') {
      // 'high' (default & 'auto'): every effect at its 'ultra' step count, pixels of 'balanced', TAA rebuilds the full canvas
      fast = false;
      scale = this._scaleForPixels(high120 ? this.fps120Pixels : this.balancedPixels);
      maxPreset = Math.min(this.maxScale, Math.max(scale, this._scaleForPixels(high120 ? this.perfPixels : this.balancedMaxPixels)));
      lodPx = 1.5;
    } else {
      // 'balanced': ~1600x900 at 60 FPS, ~960x540 -> 2240x1260 TSR at 120 FPS
      fast = true;
      scale = this._scaleForPixels(high120 ? this.fps120Pixels : this.balancedPixels);
      maxPreset = Math.min(this.maxScale, Math.max(scale, this._scaleForPixels(high120 ? this.perfPixels : this.balancedMaxPixels)));
      lodPx = high120 ? 4.8 : 4.4;
    }

    const clamped = +Math.max(this.minScale, Math.min(this.maxScale, scale)).toFixed(2);
    this._presetTargetScale = clamped;
    this._presetMaxScale = +Math.max(clamped, maxPreset).toFixed(2);
    this.setFastMode(fast);
    this._applyQualityTier();
    if (this._r) {
      this._r.lodErrorPx = lodPx;
      this._r.setRenderScale(clamped);
    }
    this._warmup = 1.0;
    this._resetWindow();
    this._sinceDrop = 0;
    this._probe = null;
    this._capFps = 0;
    this.onChange?.(this.getState());
    return this.getState();
  }

  onResize(_rw, _rh, w, h) {
    this._detectDisplay();
    this.minScale = +this._effectiveMinScale().toFixed(2);
    if (w && h && (w !== this._lastW || h !== this._lastH)) {
      this._lastW = w;
      this._lastH = h;
      if (this.adaptiveDRS) {
        this.setPreset(this.preset);
        return;
      }
    }
    this._warmup = Math.max(this._warmup, 0.5);
    this._resetWindow();
  }

  onBeforeRender(_scene, _camera, _elapsedSec, dt) {
    // Sync any plugins attached AFTER QualityPlugin
    const plugins = this._engine?.plugins;
    if (plugins) {
      let added = false;
      for (let i = 0; i < plugins.length; i++) {
        const p = plugins[i];
        if (p !== this && !this._syncedPlugins.has(p)) {
          this._applyFastModeToPlugin(p, this.fastMode);
          added = true;
        }
      }
      if (added) this._applyQualityTier();
    }

    if (!this.adaptiveDRS || !this._r || dt <= 0) return;

    this._sinceDrop += dt;
    if (this._warmup > 0) {
      this._warmup -= dt;
      return;
    }

    const targetMs = 1000 / Math.max(15, this.targetFps);
    const gpuMs = this._r.stats?.gpuMs || 0;
    this._accDt += dt;
    this._frames++;
    if (dt * 1000 > targetMs * 1.12) this._lateFrames++;
    if (gpuMs > 0) {
      this._gpuSum += gpuMs;
      this._gpuCount++;
    }
    if (this._accDt < this.sampleInterval) return;

    const avgFps = this._frames / this._accDt;
    const avgGpu = this._gpuCount > 0 ? this._gpuSum / this._gpuCount : 0;
    const late = this._lateFrames;
    this.avgFps = +avgFps.toFixed(1);

    const cpuMs = this._engine?.lastFrameCpuMs || 0;
    const curScale = this._r.renderScale;
    const dropGpuMs = targetMs * (14.5 / 16.666667);
    const raiseGpuMs = targetMs * (12.0 / 16.666667);

    if (this._capFps > 0 && avgFps > this._capFps * 1.12) this._capFps = 0;

    // Verify whether a previous probe drop (when gpuMs unavailable) actually improved FPS; if not (e.g. 30 Hz VSync cap), roll back!
    if (this._probe) {
      const pr = this._probe;
      this._probe = null;
      if (avgGpu === 0 && avgFps < pr.prevFps + 1.5 && avgFps < this.targetFps * 0.90) {
        this._capFps = Math.max(this._capFps, avgFps);
        this._resetWindow();
        if (pr.prevScale > curScale + 0.005) {
          this._r.setRenderScale(pr.prevScale);
          this.onChange?.(this.getState());
        }
        return;
      }
    }

    // Do not drop GPU resolution when CPU-bound, when hardware GPU time has >=28% headroom, or when locked at a 30 Hz VSync cap
    const gpuClearlyIdle = avgGpu > 0 && avgGpu < raiseGpuMs;
    const cpuBottleneck = avgGpu === 0 && cpuMs > targetMs * 0.85;
    const vsyncCapped = avgGpu === 0 && this._capFps > 0 && avgFps >= this._capFps * 0.88;

    // Proactive step-down ladder above 14.5 ms GPU:
    // 1) SSR steps -> 2) SSR resolution -> 3) active lamp count -> 4) fog & cloud steps -> 5) internal resolution
    if (
      (avgGpu > dropGpuMs) ||
      ((avgFps < this.targetFps * 0.92 || late >= 2) && !gpuClearlyIdle && !cpuBottleneck && !vsyncCapped)
    ) {
      this._resetWindow();
      this._sinceDrop = 0;
      const nextRung = this._nextRung();
      if (nextRung > 0) {
        this.degradeLevel = nextRung;
        this._applyQualityTier();
        this.onChange?.(this.getState());
        return;
      }
      const next = Math.max(this.minScale, +(curScale - this.stepDown).toFixed(2));
      if (next < curScale - 0.004) {
        if (avgGpu === 0) this._probe = { prevScale: curScale, prevFps: avgFps };
        this._r.setRenderScale(next);
        this.onChange?.(this.getState());
      }
      return;
    }

    // Reverse step-up order after cooldownSec of smooth <12.0 ms headroom, staggered onto cascade-0-only frames:
    // 1) restore internal resolution to preset target -> 2) restore rungs 4..0 -> 3) raise scale up to preset max
    if (
      this._sinceDrop >= this.cooldownSec &&
      avgFps >= this.targetFps * 0.97 &&
      late === 0 &&
      (avgGpu === 0 || avgGpu < raiseGpuMs) &&
      (curScale < this._presetMaxScale - 0.004 || this.degradeLevel > 0)
    ) {
      const csm = plugins?.find((p) => p.updateCascades);
      if (csm && csm.cacheFarCascades && (csm.stepIndex & 3) !== 3) return;
      this._resetWindow();
      if (curScale < this._presetTargetScale - 0.004) {
        const next = Math.min(this._presetTargetScale, +(curScale + this.stepUp).toFixed(2));
        this._sinceDrop = this.cooldownSec * 0.5;
        this._r.setRenderScale(next);
        this.onChange?.(this.getState());
        return;
      }
      if (this.degradeLevel > 0) {
        this.degradeLevel = this._prevRung();
        this._applyQualityTier();
        this._sinceDrop = this.cooldownSec * 0.5;
        this.onChange?.(this.getState());
        return;
      }
      const next = Math.min(this._presetMaxScale, +(curScale + this.stepUp).toFixed(2));
      if (next > curScale + 0.004) {
        this._sinceDrop = this.cooldownSec * 0.5;
        this._r.setRenderScale(next);
        this.onChange?.(this.getState());
      }
      return;
    }

    this._resetWindow();
  }

  getState() {
    return {
      preset: this.preset,
      resolvedPreset: this.resolvedPreset,
      degradeLevel: this.degradeLevel,
      isHiDPI: this.isHiDPI,
      dpr: this.dpr,
      fastMode: this.fastMode,
      renderScale: this._r ? this._r.renderScale : 1.0,
      minScale: this.minScale,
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
