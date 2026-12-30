/**
 * Nano Horizon Dynamic Weather & Road Wetness Controller (`examples/open-world-racing/weather.js`).
 *
 * - Single authoritative weather state driving road film/puddle wetness, tile-culled SSR,
 *   volumetric fog density, and 3D cloud coverage (decoupled from time-of-day per owner decision).
 * - Realistic wetting (~20 s in rain) and two-stage drying (~2 min in clear weather, where asphalt
 *   film dries first in ~68 s while pooled puddles linger and evaporate last by ~115-120 s).
 * - Boots on Sunset right after a rain shower (`wetness = 1.0`) so the opening frame showcases wet
 *   reflections immediately, and exposes `setWeather(mode, { instant })` for scripts & benchmarks.
 */

const MODE_ALIASES = {
  auto: 'auto',
  авто: 'auto',
  clear: 'clear',
  ясно: 'clear',
  dry: 'clear',
  rain: 'rain',
  дождь: 'rain',
  wet: 'rain',
};

export const WEATHER_LABELS = {
  auto: 'Авто (цикл)',
  clear: 'Ясно (сухо)',
  rain: 'Дождь (мокро)',
};

export class WeatherSystem {
  constructor(initialMode = 'auto') {
    this.mode = MODE_ALIASES[String(initialMode).toLowerCase()] || 'auto';
    this.raining = this.mode === 'rain';
    // Start 'auto' right after rain so the opening sunset frame has wet asphalt & puddles
    this.filmWetness = this.mode === 'clear' ? 0.0 : (this.mode === 'rain' ? 1.0 : 0.90);
    this.puddleWetness = this.mode === 'clear' ? 0.0 : 1.0;
    this.wetness = Math.max(this.filmWetness, this.puddleWetness);
    this._autoPhase = 'after-rain'; // 'after-rain' -> 'drying' -> 'clear' -> 'rain'
    this._phaseTimer = 42.0;
  }

  setWeather(name, opts = {}) {
    const norm = MODE_ALIASES[String(name || 'auto').toLowerCase()] || 'auto';
    const instant = !!opts.instant;
    this.mode = norm;

    if (norm === 'rain') {
      this.raining = true;
      if (instant) {
        this.filmWetness = 1.0;
        this.puddleWetness = 1.0;
      }
    } else if (norm === 'clear') {
      this.raining = false;
      if (instant) {
        this.filmWetness = 0.0;
        this.puddleWetness = 0.0;
      }
    } else {
      // 'auto'
      if (instant) {
        this.raining = false;
        this.filmWetness = 0.90;
        this.puddleWetness = 1.0;
        this._autoPhase = 'after-rain';
        this._phaseTimer = 42.0;
      } else if (this.wetness > 0.5 && !this.raining) {
        this._autoPhase = 'drying';
        this._phaseTimer = 95.0;
      } else if (this.raining) {
        this._autoPhase = 'rain';
        this._phaseTimer = 48.0;
      } else {
        this._autoPhase = 'clear';
        this._phaseTimer = 65.0;
      }
    }

    this.wetness = Math.max(this.filmWetness, this.puddleWetness);
    return this.getState();
  }

  step(dt) {
    const stepDt = Math.max(0, Math.min(dt, 5.0));
    if (stepDt === 0) return this.getState();

    if (this.mode === 'auto') {
      this._phaseTimer -= stepDt;
      if (this._autoPhase === 'after-rain') {
        this.raining = false;
        // Very slow evaporation during the post-rain golden window (~42 s), then normal drying
        this.filmWetness = Math.max(0.76, this.filmWetness - stepDt / 280.0);
        if (this._phaseTimer <= 0) {
          this._autoPhase = 'drying';
          this._phaseTimer = 125.0;
        }
      } else if (this._autoPhase === 'drying') {
        this.raining = false;
        this._advanceWetness(stepDt);
        if (this.wetness <= 0.001 && this._phaseTimer <= 0) {
          this._autoPhase = 'clear';
          this._phaseTimer = 70.0;
        }
      } else if (this._autoPhase === 'clear') {
        this.raining = false;
        this._advanceWetness(stepDt);
        if (this._phaseTimer <= 0) {
          this._autoPhase = 'rain';
          this._phaseTimer = 52.0;
          this.raining = true;
        }
      } else {
        // 'rain'
        this.raining = true;
        this._advanceWetness(stepDt);
        if (this._phaseTimer <= 0) {
          this._autoPhase = 'after-rain';
          this._phaseTimer = 28.0;
          this.raining = false;
        }
      }
    } else {
      this._advanceWetness(stepDt);
    }

    this.wetness = Math.max(this.filmWetness, this.puddleWetness);
    return this.getState();
  }

  _advanceWetness(dt) {
    if (this.raining) {
      // Road wets in ~20 seconds; puddles fill slightly behind surface film
      this.filmWetness = Math.min(1.0, this.filmWetness + dt / 18.0);
      this.puddleWetness = Math.min(1.0, this.puddleWetness + dt / 21.0);
    } else {
      // Road dries over ~2 minutes: surface film clears in ~68 s while puddles evaporate last (~113-120 s)
      this.filmWetness = Math.max(0.0, this.filmWetness - dt / 68.0);
      const puddleDrain = this.filmWetness > 0.35 ? (dt / 160.0) : (dt / 95.0);
      this.puddleWetness = Math.max(0.0, this.puddleWetness - puddleDrain);
    }
  }

  getState() {
    const rainAmt = this.raining ? 1.0 : 0.0;
    return {
      mode: this.mode,
      label: WEATHER_LABELS[this.mode] || WEATHER_LABELS.auto,
      raining: this.raining,
      wetness: this.wetness,
      filmWetness: this.filmWetness,
      puddleWetness: this.puddleWetness,
      // Atmospheric multipliers consumed by Stage 7 volumetrics (fog & 3D cloud cover)
      fogMultiplier: 1.0 + this.wetness * 0.35 + rainAmt * 0.30,
      cloudBoost: this.wetness * 0.12 + rainAmt * 0.14,
    };
  }
}
