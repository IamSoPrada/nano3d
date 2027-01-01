/**
 * NANO HORIZON — AAA Open-World 3D Racing Game on Nano3D (WebGPU).
 *
 * Full-Detail Edition:
 * - 4-Car Dream Garage (`G`): Ferrari 458 Italia, Lamborghini Aventador,
 *   Porsche 911 (930) Turbo, BMW M4 Competition — ALL zero-WASM `.n3d`!
 * - Real 5-Vehicle CC-BY-4.0 City Traffic Fleet with 4 independently spinning & steering wheels!
 * - Hyper-Detailed Multi-Biome Open World: Concrete Urban Downtown + Golden Beach + Red Canyon + Alpine Forest,
 *   Multi-Tier Skyscrapers, Hotels, Billboards, Traffic Lights, Steel Guardrails, Curve Chevrons,
 *   Coastal Suspension Bridge Pylons, Cat's-Eye Highway Studs & Alpha-Cutout Organic Pines/Palms!
 * - Visceral Speed & Acceleration: Acceleration Surge Camera Lag, Cornering Roll Bank, Curb/Speed Micro-Shake,
 *   58->85 deg Speed FOV, Gearshift Backfire Flash, and Radial Peripheral Speed-Lines Canvas!
 * - Cinema-Grade WebAudio: V8/V10/V12 Firing-Order + Real Recorded Samples + Urban Canyon Convolver Reverb +
 *   3D HRTF Doppler Traffic Whoosh + FIA Apex Curb Rumble + Gearshift Clunk & Exhaust Pop!
 */
import { createEngine } from '../../src/engine/index.js';
import {
  GPUBlockCompressor,
  CSMPlugin,
  ImpostorPlugin,
  TransparentPlugin,
  ParticlePlugin,
  GIPlugin,
  TAAPlugin,
  ClusteredLightsPlugin,
  SSRPlugin,
  VolumetricsPlugin,
  EnvironmentPlugin,
  PostFXPlugin,
  QualityPlugin,
  Audio3D,
} from '../../src/modules/index.js';
import { InspectorPlugin } from '../../src/modules/inspector.js';
import {
  MAIN_LOOP, ROAD_SEGMENTS, RACE_CHECKPOINTS,
  getWorldSurface, generateWorldPlacement,
} from './world-data.mjs';
import { PlayerVehicle, TrafficSystem } from './vehicle.js';
import { CABINS } from './cabins.mjs';
import { Character } from './character.js';
import { RacingAudio } from './audio-engine.js';
import { SkyAtmospherePlugin, SKY_PRESETS, getSkyShaderWGSL } from './sky-atmosphere.js';
import { TerrainRoadPlugin } from './terrain-road.js';
import { GrassFieldPlugin } from './grass-field.js';
import { AwningClothPlugin } from './awning-cloth.js';
import { OceanWaterPlugin } from './ocean-water.js';
import { WeatherSystem } from './weather.js';
import { ChaseCamera } from './chase-camera.js';
import { applyNaturalFoliageTint, createMaterialDirector } from './materials.js';
import { CarOcclusionPlugin } from './car-occlusion.js';
import { WheelBlurPlugin } from './wheel-blur.js';
import { DepthOfFieldPlugin, createPhotoMode } from './photo-mode.js';
import { RoadFxPlugin } from './road-fx.js';
import { createTitleIntro, createCinematicDirector } from './cinematic-camera.js';

const TIME_PRESETS = [
  {
    id: 'sunset',
    label: 'Закат',
    sunDir: [-0.84, 0.24, -0.48],
    sunColor: [1.0, 0.72, 0.42],
    sunIntensity: 4.2,
    ambientIntensity: 0.72,
    headlightInt: 26,
    taillightInt: 11,
    lampInt: 320,
    lampCol: [1.0, 0.70, 0.40],
    trafficHeadInt: 22,
    trafficTailInt: 6,
    baseFog: 0.00175,
    sunShaft: 1.75,
    baseCloudCov: 0.42,
    headScatter: 55,
    haloStrength: 0.90,
    minFogT: 0.42,
    neonBoost: 1.05,
    giIntensity: 0.98,
  },
  {
    id: 'night',
    label: 'Неон-ночь',
    sunDir: [0.35, 0.58, 0.72],
    sunColor: [0.28, 0.42, 0.88],
    sunIntensity: 0.48,
    ambientIntensity: 0.16,
    headlightInt: 125,
    taillightInt: 20,
    lampInt: 1100,
    lampCol: [1.0, 0.66, 0.34],
    trafficHeadInt: 62,
    trafficTailInt: 13,
    baseFog: 0.0036,
    sunShaft: 1.30,
    baseCloudCov: 0.40,
    headScatter: 360,
    haloStrength: 1.15,
    minFogT: 0.24,
    neonBoost: 1.90,
    giIntensity: 1.48,
  },
  {
    id: 'noon',
    label: 'Полдень',
    sunDir: [0.46, 0.86, 0.36],
    sunColor: [1.0, 0.97, 0.92],
    sunIntensity: 3.7,
    ambientIntensity: 0.96,
    headlightInt: 0,
    taillightInt: 4,
    lampInt: 0,
    lampCol: [1.0, 0.70, 0.40],
    trafficHeadInt: 0,
    trafficTailInt: 0,
    baseFog: 0.00075,
    sunShaft: 0.70,
    baseCloudCov: 0.44,
    headScatter: 0,
    haloStrength: 0.0,
    minFogT: 0.52,
    neonBoost: 0.55,
    giIntensity: 0.78,
  },
];

const CAMERA_MODES = [
  { id: 'chase', label: 'Погоня' },
  { id: 'hood',  label: 'Капот' },
  { id: 'orbit', label: 'Орбита' },
  { id: 'cine',  label: 'Кино' },
  { id: 'cockpit', label: 'Из салона' },
];

const DENSITY_OPTIONS = { standard: 'standard', high: 'high', ultra: 'ultra' };
const QUALITY_PRESETS = {
  auto:        { label: 'Авто',   banner: 'Качество: Авто',               desc: '1600×900 TAA/TSR · SSR · Объёмный туман и облака · 60 FPS лестница' },
  performance: { label: 'Произв.', banner: 'Качество: Производительность', desc: 'До 1280×720 · TAA + кластерный свет · без SSR, объёма и смаза' },
  balanced:    { label: 'Баланс', banner: 'Качество: Баланс',             desc: '1600×900 TAA/TSR · все эффекты (бюджетные шаги) · 60 FPS' },
  ultra:       { label: 'Ультра', banner: 'Качество: Ультра',             desc: '100% нативное разрешение · полные шаги SSR (36) и облаков (36+4) · GI на сетке 1/4' },
};
const BEST_LAP_KEY = 'nano_horizon_best_lap_s';
const QUALITY_PRESET_KEY = 'nano_horizon_quality_preset';
const ADAPTIVE_DRS_KEY = 'nano_horizon_adaptive_drs';

function readStoredString(key, fallback) {
  try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; }
}
function writeStoredString(key, value) {
  try { localStorage.setItem(key, value); } catch {}
}

function formatTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const ms = Math.floor((sec % 1) * 100);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(ms).padStart(2, '0')}`;
}
function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

// ============================================================================
// Lightweight 2D Canvas Radial Speed-Lines & Nitro Hyperspeed Streak Overlay
// ============================================================================
class SpeedLinesFX {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches || false;
    this._dirty = false;
    this.streaks = Array.from({ length: 42 }, (_, i) => ({
      ang: (i / 42) * Math.PI * 2 + (Math.sin(i * 12.9898) * 0.12),
      phase: (i * 0.37) % 1,
      speed: 1.8 + (i % 7) * 0.38,
      width: 1.0 + (i % 3) * 0.55,
    }));
  }

  resize(w, h) {
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  prewarm() {
    this.draw(0.016, 260, true);
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this._dirty = false;
  }

  draw(dt, speedKmh, nitroActive) {
    if (this.reduced) return;
    const rawInt = clamp((speedKmh - 165) / 170, 0, 1);
    const intensity = nitroActive ? Math.max(0.45, rawInt * 1.15) : rawInt;
    const c = this.ctx;
    const w = this.canvas.width, h = this.canvas.height;
    if (intensity <= 0.01) {
      if (this._dirty) {
        c.clearRect(0, 0, w, h);
        this._dirty = false;
      }
      return;
    }
    c.clearRect(0, 0, w, h);
    this._dirty = true;

    const cx = w * 0.5, cy = h * 0.52;
    const maxR = Math.hypot(cx, cy) * 1.06;

    // Subtle peripheral speed tunnel edge vignette
    const grad = c.createRadialGradient(cx, cy, maxR * 0.42, cx, cy, maxR);
    grad.addColorStop(0, 'rgba(0,0,0,0)');
    grad.addColorStop(1, nitroActive
      ? `rgba(8, 28, 52, ${(intensity * 0.32).toFixed(3)})`
      : `rgba(6, 8, 14, ${(intensity * 0.24).toFixed(3)})`);
    c.fillStyle = grad;
    c.fillRect(0, 0, w, h);

    // Crisp peripheral radial aerodynamic streaks (strictly outside center 42% so road stays crystal clear!)
    c.lineCap = 'round';
    for (let i = 0; i < this.streaks.length; i++) {
      const s = this.streaks[i];
      s.phase = (s.phase + dt * s.speed * (0.9 + intensity * 1.9)) % 1;
      const r0 = maxR * (0.44 + s.phase * 0.48);
      const len = maxR * (0.06 + intensity * (nitroActive ? 0.18 : 0.11));
      const r1 = r0 + len;
      const ca = Math.cos(s.ang), sa = Math.sin(s.ang);
      const alpha = Math.sin(s.phase * Math.PI) * intensity * (nitroActive ? 0.48 : 0.26);
      if (alpha < 0.015) continue;
      c.strokeStyle = nitroActive
        ? ((i & 3) === 0 ? `rgba(255, 196, 92, ${alpha.toFixed(3)})` : `rgba(88, 224, 255, ${alpha.toFixed(3)})`)
        : `rgba(235, 242, 255, ${alpha.toFixed(3)})`;
      c.lineWidth = s.width * (nitroActive ? 1.25 : 1.0);
      c.beginPath();
      c.moveTo(cx + ca * r0, cy + sa * r0);
      c.lineTo(cx + ca * r1, cy + sa * r1);
      c.stroke();
    }
  }
}

// ============================================================================
// Live 2D Canvas Radar Minimap
// ============================================================================
class MinimapRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.scale = 0.255;
    this._mapHalf = 256;
    this._mapCanvas = document.createElement('canvas');
    this._mapCanvas.width = 512;
    this._mapCanvas.height = 512;
    this._bakeStaticMap();
  }

  _bakeStaticMap() {
    const mc = this._mapCanvas.getContext('2d');
    const h = this._mapHalf, s = this.scale;
    mc.clearRect(0, 0, 512, 512);
    for (let si = 0; si < ROAD_SEGMENTS.length; si++) {
      const seg = ROAD_SEGMENTS[si];
      mc.beginPath();
      for (let i = 0; i < seg.pts.length; i++) {
        const p = seg.pts[i];
        const rx = h + p.x * s, ry = h + p.z * s;
        if (i === 0) mc.moveTo(rx, ry); else mc.lineTo(rx, ry);
      }
      if (seg.closed) mc.closePath();
      mc.strokeStyle = si === 0 ? 'rgba(206, 218, 236, 0.65)' : 'rgba(155, 172, 198, 0.42)';
      mc.lineWidth = si === 0 ? 5.2 : 3.6;
      mc.lineJoin = 'round';
      mc.stroke();
    }
  }

  draw(car, trafficCars, raceState) {
    const c = this.ctx;
    const w = this.canvas.width, h = this.canvas.height;
    const cx = w * 0.5, cy = h * 0.5;
    const scale = this.scale;

    c.clearRect(0, 0, w, h);
    c.fillStyle = '#0e1218';
    c.fillRect(0, 0, w, h);

    c.save();
    c.translate(cx, cy);
    c.rotate(car.yaw - Math.PI);

    c.strokeStyle = 'rgba(255,255,255,0.06)';
    c.lineWidth = 1;
    for (const r of [42, 84]) {
      c.beginPath(); c.arc(0, 0, r, 0, Math.PI * 2); c.stroke();
    }

    c.drawImage(this._mapCanvas, -this._mapHalf - car.x * scale, -this._mapHalf - car.z * scale);

    const toX = (wx) => (wx - car.x) * scale;
    const toY = (wz) => (wz - car.z) * scale;

    c.fillStyle = 'rgba(244, 178, 72, 0.85)';
    for (let i = 0; i < trafficCars.length; i++) {
      const tc = trafficCars[i];
      const tx = toX(tc.x), ty = toY(tc.z);
      if (tx * tx + ty * ty > cx * cx * 1.4) continue;
      c.beginPath(); c.arc(tx, ty, 2.3, 0, Math.PI * 2); c.fill();
    }

    if (raceState.active) {
      const cp = RACE_CHECKPOINTS[raceState.cpIndex];
      const px = toX(cp.x), py = toY(cp.z);
      const d = Math.hypot(px, py), maxR = cx - 10;
      const drawX = d > maxR ? (px / d) * maxR : px;
      const drawY = d > maxR ? (py / d) * maxR : py;
      c.fillStyle = '#22d3ee';
      c.beginPath(); c.arc(drawX, drawY, 5.2, 0, Math.PI * 2); c.fill();
      c.strokeStyle = '#ffffff'; c.lineWidth = 1.5; c.stroke();
    }

    c.restore();

    c.save();
    c.translate(cx, cy);
    c.fillStyle = '#ff5733';
    c.beginPath();
    c.moveTo(0, -8); c.lineTo(5.8, 6.5); c.lineTo(0, 3.2); c.lineTo(-5.8, 6.5);
    c.closePath();
    c.fill();
    c.strokeStyle = '#ffffff'; c.lineWidth = 1.3; c.stroke();
    c.restore();
  }
}

// ============================================================================
// Main Application Bootstrap
// ============================================================================
async function main() {
  const $ = (id) => document.getElementById(id);
  const canvas = $('raceCanvas');
  const speedFxCanvas = $('speedFxCanvas');
  const loadingOverlay = $('loadingOverlay');
  const loadingSub = $('loadingSub');

  if (!navigator.gpu) {
    loadingSub.textContent = 'Браузер не поддерживает WebGPU. Открой в Chrome 113+, Edge или Safari 26+.';
    return;
  }

  // 1. Initialize Nano3D WebGPU Engine + ALL Modern Pack, Photoreal Sky & Breakthrough R&D Plugins!
  loadingSub.textContent = 'Инициализация WebGPU Nano3D + GPU BC3/ETC2 + CSM + Sky + GI + PostFX…';
  const engine = await createEngine(canvas, {
    maxEntities: 16384,
    maxBones: 256,
    maxClustersPerFrame: 262144,
    texSize: 512,
    maxTexLayers: 192, // Room for 31 Poly Haven terrain/road maps + 39 city/nature + 15 traffic + 19 supercars + driver and BMW dashboard
    enableInput: false,
    lodErrorPx: 2.3,
    camera: { fov: 60, near: 0.2, far: 1650, mode: 'fps' },
  });

  let manualDRSOverride = false;
  let syncWeatherFn = null;
  const syncQualityUI = (st) => {
    if (!st) return;
    syncWeatherFn?.();
    const presetMeta = QUALITY_PRESETS[st.preset] || QUALITY_PRESETS.auto;
    const resolvedMeta = QUALITY_PRESETS[st.resolvedPreset] || QUALITY_PRESETS.balanced;
    const scalePct = Math.round(st.renderScale * 100);

    document.querySelectorAll('[data-quality-preset]').forEach((btn) => {
      const active = btn.dataset.qualityPreset === st.preset;
      btn.setAttribute('aria-checked', String(active));
      btn.dataset.active = String(active);
    });

    const badge = $('optQualityBadge');
    if (badge) {
      badge.dataset.mode = st.resolvedPreset;
      const drsMode = manualDRSOverride ? 'Ручной' : (st.adaptiveDRS ? 'Авто DRS' : 'Фикс');
      const fpsTag = st.targetFps >= 110 ? ' · 120 FPS' : '';
      const presetLabel = st.preset === 'auto' ? `Авто (${resolvedMeta.label})` : presetMeta.label;
      badge.textContent = `${presetLabel} · ${scalePct}% · ${drsMode}${fpsTag}`;
    }

    const summary = $('optQualitySummary');
    if (summary) {
      const dprText = st.isHiDPI ? `HiDPI ${st.dpr.toFixed(1).replace(/\.0$/, '')}×` : `Стандарт ${st.dpr.toFixed(1).replace(/\.0$/, '')}×`;
      const shaderText = st.fastMode ? 'быстрый GI (1/4) + 3-tap PCF + 2-step GTAO' : '48-шаговый GI (1/2) + 5-окт. облака + полный GTAO';
      const lodPx = engine.renderer.lodErrorPx.toFixed(1);
      summary.textContent = `Экран ${dprText} · ${shaderText} · LOD ${lodPx} px`;
    }

    const drsInput = $('optDRS');
    if (drsInput) {
      if (st.minScale) drsInput.min = String(st.minScale);
      drsInput.value = String(st.renderScale);
    }
    const drsVal = $('optDRSVal');
    if (drsVal) drsVal.textContent = `${scalePct}%`;
    const adaptiveChk = $('optAdaptiveDRS');
    if (adaptiveChk) adaptiveChk.checked = st.adaptiveDRS;
    const fps120Chk = $('opt120Fps');
    if (fps120Chk) fps120Chk.checked = st.targetFps >= 110;
  };

  // Register QualityPlugin FIRST so renderScale & fastMode apply before screen-sized GPU targets are allocated!
  const storedPreset = readStoredString(QUALITY_PRESET_KEY, 'auto');
  const initialPreset = QUALITY_PRESETS[storedPreset] ? storedPreset : 'auto';
  const storedAdaptive = readStoredString(ADAPTIVE_DRS_KEY, '1');
  const initialAdaptiveDRS = storedAdaptive !== '0';
  const qualityPlugin = await engine.use(new QualityPlugin({
    preset: initialPreset,
    adaptiveDRS: initialAdaptiveDRS,
    onChange: syncQualityUI,
  }));

  const compressor = await engine.use(new GPUBlockCompressor({ format: 'auto' }));
  const csmPlugin = await engine.use(new CSMPlugin({ mapSize: 1536, splits: [22, 76, 210] }));
  const clusteredLights = await engine.use(new ClusteredLightsPlugin({ maxLights: 2048 }));
  const impostors = await engine.use(new ImpostorPlugin({ grid: 8, atlasSize: 1024, maxSlots: 21 }));
  const weather = new WeatherSystem('auto');
  const terrainRoad = await engine.use(new TerrainRoadPlugin('sunset'));
  const grassField = await engine.use(new GrassFieldPlugin());
  const awningCloth = await engine.use(new AwningClothPlugin());
  const skyPlugin = await engine.use(new SkyAtmospherePlugin('sunset'));
  const oceanWater = await engine.use(new OceanWaterPlugin('sunset'));
  const ssrPlugin = await engine.use(new SSRPlugin({
    maxSteps: 28,
    maxRadiance: 14.0,
    wetness: weather.wetness,
    allowDryClearcoat: true,
  }));
  const volumetrics = await engine.use(new VolumetricsPlugin({
    maxHaloLights: 32,
  }));
  volumetrics.setFastMode(qualityPlugin.fastMode);
  let timeIdx = 0;
  let environmentPlugin = null;
  const syncWeatherToPlugins = () => {
    const ws = weather.getState();
    const tp = TIME_PRESETS[timeIdx] || TIME_PRESETS[0];
    const ssrOn = ssrPlugin.enabled && ws.wetness > 0.005;
    const cloudCov = Math.min(0.74, tp.baseCloudCov + ws.cloudBoost);
    terrainRoad.setWetness(ws.filmWetness, ws.puddleWetness, ssrOn);
    ssrPlugin.wetness = ws.wetness;
    skyPlugin.setCloudCoverage(cloudCov);
    skyPlugin.setExternalVolumetrics(volumetrics.enabled);
    volumetrics.fogDensity = tp.baseFog * ws.fogMultiplier;
    volumetrics.sunShaftStrength = tp.sunShaft;
    volumetrics.cloudCoverage = cloudCov;
    volumetrics.haloStrength = tp.haloStrength;
    volumetrics.minFogTransmittance = tp.minFogT;
    environmentPlugin?.notifyWeather(ws.wetness * 0.7 + cloudCov * 0.3);
    return ws;
  };
  syncWeatherFn = syncWeatherToPlugins;
  syncWeatherToPlugins();
  await engine.use(new TransparentPlugin({ maxClusters: 32768 }));
  const particles = await engine.use(new ParticlePlugin({ maxParticles: 8192 }));
  const giPlugin = await engine.use(new GIPlugin({
    radius: 13.0, intensity: 0.98, multiBounce: 0.55, fastMode: qualityPlugin.fastMode, beforeBlend: true,
  }));
  const taaPlugin = await engine.use(new TAAPlugin({ historyWeight: 0.92, motionBlur: 0.65 }));
  const postfx = await engine.use(new PostFXPlugin({
    gtao: true, contactShadows: true, bloom: true, bloomThreshold: 1.08, bloomIntensity: 0.34,
    tonemap: new URLSearchParams(location.search).get('tonemap') === 'agx' ? 'agx' : 'aces', fxaa: true, fastMode: qualityPlugin.fastMode,
  }));
  const inspector = await engine.use(new InspectorPlugin({ open: false, hotkey: 'F1' }));
  // Sync all plugins to initial preset tier immediately before the first frame
  qualityPlugin.setPreset(qualityPlugin.preset);
  const audio3d = new Audio3D();
  const racingAudio = new RacingAudio(audio3d);
  const speedFx = new SpeedLinesFX(speedFxCanvas);

  // 2. Load Photoreal Poly Haven World + CAD Buildings + Botanical Trees + Watertight Cliffs/Palms/Props + 4 Studio Garage Cars + Spinning-Wheel Traffic!
  loadingSub.textContent = 'Загрузка мира (Poly Haven PBR) + 4 студийных суперкара (Ferrari / Aventador / Porsche 911 / BMW M4) + трафик…';
  const [asset, archAsset, urbanAsset, treesAsset, propsAsset, ferrariAsset, aventadorAsset, porscheAsset, bmwm4Asset, fleetAsset, roadsideAsset, driverAsset, dashAsset, carsMeta, driverMeta] = await Promise.all([
    engine.loadAsset('./assets/horizon_world.n3d'),
    engine.loadAsset('./assets/arch_buildings.n3d'),
    engine.loadAsset('./assets/urban_props.n3d'),
    engine.loadAsset('./assets/botanical_trees.n3d'),
    engine.loadAsset('./assets/nature_props.n3d'),
    engine.loadAsset('./assets/ferrari_458.n3d'),
    engine.loadAsset('./assets/aventador.n3d'),
    engine.loadAsset('./assets/porsche_911.n3d'),
    engine.loadAsset('./assets/bmw_m4.n3d'),
    engine.loadAsset('./assets/traffic_fleet.n3d'),
    engine.loadAsset('./assets/roadside.n3d'),
    engine.loadAsset('./assets/driver.n3d'),
    engine.loadAsset('./assets/bmw_dashboard.n3d'),
    fetch('./assets/cars-meta.json').then((r) => r.json()),
    fetch('./assets/driver-meta.json').then((r) => r.json()),
  ]);
  const M = asset.meshByName;
  const B = archAsset.meshByName;
  const U = urbanAsset.meshByName;
  const T = treesAsset.meshByName;
  const P = propsAsset.meshByName;
  const R = roadsideAsset.meshByName;
  const totalAssetsBytes = asset.byteLength + archAsset.byteLength + urbanAsset.byteLength + treesAsset.byteLength + propsAsset.byteLength
    + ferrariAsset.byteLength + aventadorAsset.byteLength + porscheAsset.byteLength + bmwm4Asset.byteLength + fleetAsset.byteLength + roadsideAsset.byteLength + driverAsset.byteLength + dashAsset.byteLength;

  // Normalize foliage palette before baking 8x8 Hemi-Octahedral GPU Impostors so 3D crowns and impostors match 1:1
  applyNaturalFoliageTint(engine.renderer);
  impostors.bakeMesh(B.bldg_artdeco,       { switchDist: 280 });
  impostors.bakeMesh(B.bldg_office,        { switchDist: 260 });
  impostors.bakeMesh(B.bldg_futuristic,    { switchDist: 250 });
  impostors.bakeMesh(B.bldg_hotel,         { switchDist: 230 });
  if (B.bldg_corner_retail !== undefined) {
    impostors.bakeMesh(B.bldg_corner_retail, { switchDist: 225 });
  }
  impostors.bakeMesh(B.bldg_resort,        { switchDist: 220 });
  impostors.bakeMesh(T.tree_pine,       { switchDist: 43, detail: 2 });
  impostors.bakeMesh(T.tree_oak,        { switchDist: 43, detail: 2 });
  impostors.bakeMesh(P.tree_palm,       { switchDist: 50, detail: 2 });
  impostors.bakeMesh(P.rock_cliff,      { switchDist: 185 });
  impostors.bakeMesh(P.rock_boulder,    { switchDist: 68 });
  impostors.bakeMesh(P.prop_lamp,       { switchDist: 90 });

  // 3. Static World Landmarks (224x224 Splat Terrain, 1024^2 Wet-Puddle Highway & Gerstner Ocean are rendered by dedicated AAA WebGPU Plugins!)

  // Calibrate all 62 vehicle materials across the 4 garage cars + 5-car traffic fleet and day/night building windows
  const materialDirector = createMaterialDirector(engine.renderer, {
    ferrari: ferrariAsset,
    aventador: aventadorAsset,
    porsche: porscheAsset,
    bmwm4: bmwm4Asset,
    fleet: fleetAsset,
  }, archAsset);

  // Spawn 4-Car Dream Garage (instant 0.01 ms live swap via `G` key; `noMotionBlur: true` keeps player car razor-sharp!)
  const spawnGarageRig = (meshMap, prefix, wheelSpec) => ({
    body: engine.spawn(meshMap[`${prefix}_body`], { position: [0, 3, 270], visible: false, noMotionBlur: true }),
    glass: meshMap[`${prefix}_glass`] !== undefined
      ? engine.spawn(meshMap[`${prefix}_glass`], { position: [0, 3, 270], visible: false, castShadow: false, noMotionBlur: true })
      : -1,
    wheels: ['wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr'].map((wk) => {
      const mId = meshMap[`${prefix}_${wk}`] ?? meshMap[`${prefix}_wheel`];
      return engine.spawn(mId, { position: [0, 3, 270], visible: false, noMotionBlur: true });
    }),
    // Brake calipers steer with the wheel but do not spin, so they are entities of their own (only some cars have them)
    calipers: ['fl', 'fr', 'rl', 'rr'].map((k) => meshMap[`${prefix}_caliper_${k}`]).filter((id) => id !== undefined)
      .map((id) => engine.spawn(id, { position: [0, 3, 270], visible: false, castShadow: false, noMotionBlur: true })),
    // The driver's door: the panel and, on closed cars, its window
    door: ['door', 'door_glass'].map((k) => meshMap[`${prefix}_${k}`]).filter((id) => id !== undefined)
      .map((id, i) => engine.spawn(id, { position: [0, 3, 270], visible: false, castShadow: i === 0, noMotionBlur: true })),
    // The steering wheel turns. Only the BMW has a dashboard of its own, the others have it in the body
    ...Object.fromEntries(['dash', 'steer'].map((k) => [k, meshMap[`${prefix}_${k}`] === undefined ? -1
      : engine.spawn(meshMap[`${prefix}_${k}`], { position: [0, 3, 270], visible: false, castShadow: false, noMotionBlur: true })])),
    cabin: CABINS[prefix],
    wheelSpec,
  });
  const rigEntityIds = (rig) => [rig.body, ...(rig.glass >= 0 ? [rig.glass] : []), ...rig.wheels, ...rig.calipers, ...rig.door, ...[rig.dash, rig.steer].filter((id) => id >= 0)];

  const ferrariMeta   = carsMeta.cars.find((c) => c.id === 'ferrari');
  const aventadorMeta = carsMeta.cars.find((c) => c.id === 'aventador');
  const porscheMeta   = carsMeta.cars.find((c) => c.id === 'porsche');
  const bmwm4Meta     = carsMeta.cars.find((c) => c.id === 'bmwm4');

  const garageCars = [
    {
      id: 'ferrari',
      name: 'Ferrari 458 Italia',
      short: 'Ferrari 458',
      info: `${(ferrariMeta.triangles / 1000).toFixed(0)}k полигонов · 4.5L Flat-Plane V8 · 9 000 об/мин`,
      rig: spawnGarageRig(ferrariAsset.meshByName, 'ferrari', ferrariMeta.wheels),
    },
    {
      id: 'aventador',
      name: 'Lamborghini Aventador',
      short: 'Aventador V12',
      info: `${(aventadorMeta.triangles / 1000).toFixed(0)}k полигонов · 6.5L Атмо V12 · отстрелы ISR`,
      rig: spawnGarageRig(aventadorAsset.meshByName, 'aventador', aventadorMeta.wheels),
    },
    {
      id: 'porsche',
      name: 'Porsche 911 (930) Turbo',
      short: 'Porsche 911',
      info: `${(porscheMeta.triangles / 1000).toFixed(0)}k полигонов · 3.0L Boxer-6 Air-Cooled · KKK Turbo`,
      rig: spawnGarageRig({ ...porscheAsset.meshByName, ...dashAsset.meshByName }, 'porsche', porscheMeta.wheels),
    },
    {
      id: 'bmwm4',
      name: 'BMW M4 Competition',
      short: 'BMW M4',
      info: `${(bmwm4Meta.triangles / 1000).toFixed(0)}k полигонов · 3.0L S58 Bi-Turbo I6 · M-Burble`,
      rig: spawnGarageRig({ ...bmwm4Asset.meshByName, ...dashAsset.meshByName }, 'bmwm4', bmwm4Meta.wheels),
    },
  ];
  let garageIdx = 0;
  let carIds = garageCars[0].rig;

  function setRigVisible(rig, vis) {
    for (const id of rigEntityIds(rig)) engine.scene.setVisible(id, vis);
  }

  const checkpointEntId = engine.spawn(M.checkpoint_ring, {
    position: [0, -100, 0], visible: false, castShadow: false,
  });

  // 5-Vehicle Studio CC-BY-4.0 City Traffic Fleet — EVERY NPC car has 4 independently spinning & corner-steering wheels!
  const FM = fleetAsset.meshByName;
  const trafficSpecs = carsMeta.trafficFleet.models.map((tm) => ({
    bodyMesh: FM[`${tm.prefix}_body`],
    wheelMeshes: ['wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr'].map((wk) => FM[`${tm.prefix}_${wk}`]),
    wheelOffsets: [
      { ...tm.wheels.wheel_fl, front: true },
      { ...tm.wheels.wheel_fr, front: true },
      { ...tm.wheels.wheel_rl, front: false },
      { ...tm.wheels.wheel_rr, front: false },
    ],
  }));
  const traffic = new TrafficSystem(engine, trafficSpecs, 28);

  // Dynamic Open-World Architecture, Highway Furniture & Organic Nature
  let dynamicPropIds = [];
  let worldColliders = [], worldRails = [], worldRailEnds = [];
  let buildingVolumes = [];
  let walkSolids = { circles: [], boxes: [], rails: [] }; // What stops a person on foot
  let neonArchLightIndices = [];
  let streetLampLightIndices = [];
  let currentDensity = 'high';

  // Preserve exact initial indices 0..4 (`LIGHT_HEAD`..`LIGHT_CP`) for backward compatibility
  const LIGHT_HEAD     = engine.addPointLight([0, 4, 270], [1.0, 0.95, 0.86], 26, 72, { dir: [0, -0.045, 1], innerCos: 0.94, outerCos: 0.74, softBias: 9.5 });
  const LIGHT_TAIL     = engine.addPointLight([0, 3, 270], [1.0, 0.10, 0.06], 11, 20);
  const LIGHT_NITRO    = engine.addPointLight([0, 3, 270], [0.18, 0.74, 1.0], 0, 16);
  const LIGHT_BACKFIRE = engine.addPointLight([0, 3, 270], [1.0, 0.45, 0.12], 0, 14);
  const LIGHT_CP       = engine.addPointLight([0, -100, 0], [0.15, 0.92, 1.0], 0, 34);
  const LIGHT_HEAD_R   = engine.addPointLight([0, 4, 270], [1.0, 0.95, 0.86], 26, 72, { dir: [0, -0.045, 1], innerCos: 0.94, outerCos: 0.74, softBias: 9.5 });

  const trafficLightPairs = traffic.cars.map(() => ({
    head: engine.addPointLight([0, -100, 0], [1.0, 0.95, 0.86], 0, 38, { dir: [0, -0.11, 1], innerCos: 0.88, outerCos: 0.50, softBias: 1.6 }),
    tail: engine.addPointLight([0, -100, 0], [1.0, 0.10, 0.06], 0, 12, { softBias: 0.35 }),
  }));

  function populateWorldProps(density) {
    for (const id of dynamicPropIds) engine.scene.despawn(id);
    dynamicPropIds = [];
    worldColliders = [];
    buildingVolumes = [];

    const pl = generateWorldPlacement(density);
    awningCloth.setBuildingInstances(pl.buildings);
    walkSolids = { circles: [], boxes: [], rails: pl.guardrails };
    for (const b of pl.buildings) {
      const mId = B[b.kind];
      dynamicPropIds.push(engine.spawn(mId, {
        position: [b.x, b.y, b.z], euler: [0, b.yaw, 0], scale: [b.sx, b.sy, b.sz],
      }));
      worldColliders.push({ x: b.x, z: b.z, radius: b.radius });
      const mInfo = engine.renderer._meshInfos[mId]?._mesh;
      if (mInfo) {
        buildingVolumes.push({
          x: b.x, y: b.y, z: b.z, yaw: b.yaw,
          sx: b.sx, sy: b.sy, sz: b.sz,
          min: mInfo.bboxMin, max: mInfo.bboxMax,
        });
        const lo = mInfo.bboxMin, hi = mInfo.bboxMax;
        walkSolids.boxes.push({ x: b.x, z: b.z, yaw: b.yaw, x0: lo[0] * b.sx, x1: hi[0] * b.sx, z0: lo[2] * b.sz, z1: hi[2] * b.sz, top: b.y + hi[1] * b.sy });
      }
    }
    for (const a of pl.arches) {
      dynamicPropIds.push(engine.spawn(M.neon_arch, { position: [a.x, a.y, a.z], euler: [0, a.yaw, 0] }));
    }
    for (const bp of pl.bridgePylons) {
      dynamicPropIds.push(engine.spawn(M.bridge_pylon, { position: [bp.x, bp.y, bp.z], euler: [0, bp.yaw, 0] }));
    }
    for (const bb of pl.billboards) {
      dynamicPropIds.push(engine.spawn(M.neon_billboard, { position: [bb.x, bb.y, bb.z], euler: [0, bb.yaw, 0] }));
    }
    for (const tl of pl.trafficLights) {
      dynamicPropIds.push(engine.spawn(P.prop_traffic_light, { position: [tl.x, tl.y, tl.z], euler: [0, tl.yaw, 0], castShadow: false }));
    }
    const addRail = (mesh, o, upright, extra) => dynamicPropIds.push(engine.spawn(mesh, { position: [o.x, o.y, o.z], euler: [upright ? 0 : o.pitch, o.yaw, 0], ...extra }));
    worldRails = pl.guardrails;
    worldRailEnds = pl.railEnds;
    for (const o of pl.guardrails) {
      addRail(R.rail_beam, o, false, { scale: [1, 1, o.len] });
      addRail(R.rail_reflector, o, false, { castShadow: false });
    }
    for (const o of pl.railPosts) addRail(R.rail_post, o, true);
    for (const o of pl.railJoints) addRail(R.rail_splice, o, false, { castShadow: false });
    for (const o of pl.railEnds) addRail(o.end ? R.rail_end : R.rail_start, o, false);
    for (const ch of pl.chevrons) {
      dynamicPropIds.push(engine.spawn(R.chevron_sign, { position: [ch.x, ch.y, ch.z], euler: [0, ch.yaw, 0] }));
    }
    for (const s of pl.stones) {
      dynamicPropIds.push(engine.spawn(R[s.kind], { position: [s.x, s.y, s.z], euler: [s.pitch, s.yaw, s.roll], scale: s.sc, castShadow: false }));
    }
    for (const l of pl.lamps) {
      dynamicPropIds.push(engine.spawn(P.prop_lamp, { position: [l.x, l.y, l.z], euler: [0, l.yaw, 0], castShadow: false }));
    }
    if (pl.urbanProps) {
      for (const up of pl.urbanProps) {
        const mId = U[up.kind];
        if (mId !== undefined) {
          dynamicPropIds.push(engine.spawn(mId, {
            position: [up.x, up.y, up.z],
            euler: [0, up.yaw, 0],
            scale: up.sc ?? 1.0,
            castShadow: false,
          }));
        }
      }
    }
    pl.spruces.forEach((p, idx) => {
      dynamicPropIds.push(engine.spawn(T.tree_pine, { position: [p.x, p.y, p.z], euler: [0, p.yaw, 0], scale: p.sc, castShadow: (idx % 3) === 0 }));
    });
    pl.oaks.forEach((p, idx) => {
      dynamicPropIds.push(engine.spawn(T.tree_oak, { position: [p.x, p.y, p.z], euler: [0, p.yaw, 0], scale: p.sc, castShadow: (idx % 2) === 0 }));
    });
    pl.palms.forEach((p, idx) => {
      dynamicPropIds.push(engine.spawn(P.tree_palm, { position: [p.x, p.y, p.z], euler: [0, p.yaw, 0], scale: p.sc, castShadow: (idx % 2) === 0 }));
    });
    pl.boulders.forEach((r, idx) => {
      dynamicPropIds.push(engine.spawn(P.rock_boulder, { position: [r.x, r.y, r.z], euler: [0, r.yaw, 0], scale: r.sc, castShadow: (idx % 3) === 0 }));
      worldColliders.push({ x: r.x, z: r.z, radius: r.radius });
    });
    for (const cl of pl.cliffs) {
      dynamicPropIds.push(engine.spawn(P.rock_cliff, { position: [cl.x, cl.y - 0.8, cl.z], euler: [0, cl.yaw, 0], scale: cl.sc }));
      worldColliders.push({ x: cl.x, z: cl.z, radius: cl.radius });
    }

    // Footprints of the props at walking height, measured on the models
    const solidBox = (o, x0, x1, z0, z1, h) => walkSolids.boxes.push({ x: o.x, z: o.z, yaw: o.yaw, x0, x1, z0, z1, top: o.y + h });
    const solidPole = (o, radius) => walkSolids.circles.push({ x: o.x, z: o.z, radius });
    for (const a of pl.arches) { solidBox(a, -11.93, -9, -0.83, 0.83, 10); solidBox(a, 9, 11.93, -0.83, 0.83, 10); }
    for (const b of pl.bridgePylons) { solidBox(b, -12.77, -9, -2, 2, 45); solidBox(b, 9, 12.77, -2, 2, 45); }
    for (const b of pl.billboards) solidBox(b, -0.75, 0.75, -0.75, 0.75, 12);
    for (const c of pl.chevrons) solidBox(c, -0.74, 0.74, -0.04, 0.04, 2.4);
    for (const t of pl.trafficLights) solidPole(t, 0.33);
    for (const l of pl.lamps) solidPole(l, 0.25);
    for (const t of pl.spruces) solidPole(t, 0.3 * t.sc);
    for (const t of pl.oaks) solidPole(t, 0.4 * t.sc);
    for (const t of pl.palms) solidPole(t, 0.35 * t.sc);
    for (const r of [...pl.boulders, ...pl.cliffs]) solidPole(r, r.radius);
    const PROP_HALF = { urban_planter: [0.8, 0.46], urban_bench: [0.81, 0.35], urban_trash: [0.34, 0.29], urban_utility: [0.32, 0.27], urban_barrier: [1.05, 0.43] };
    for (const u of pl.urbanProps ?? []) {
      const half = PROP_HALF[u.kind];
      if (half) solidBox(u, -half[0] * u.sc, half[0] * u.sc, -half[1] * u.sc, half[1] * u.sc, 1.3);
      else if (u.kind === 'urban_lamp' || u.kind === 'urban_hydrant') solidPole(u, 0.14);
    }
    if (character) character.solids = walkSolids;

    if (neonArchLightIndices.length === 0) {
      pl.arches.forEach((a) => {
        // Warm overhead highway sign-wash floodlight illumination (replaces arcade pink/cyan glow!)
        neonArchLightIndices.push(engine.addPointLight([a.x, a.y + 7.4, a.z], [1.0, 0.88, 0.68], 20, 34));
      });
      pl.billboards.slice(0, 8).forEach((bb) => {
        neonArchLightIndices.push(engine.addPointLight([bb.x, bb.y + 10.5, bb.z], [1.0, 0.90, 0.74], 18, 30));
      });
      neonArchLightIndices.push(engine.addPointLight([0, 9, 0], [1.0, 0.84, 0.60], 22, 46));
    }
    if (streetLampLightIndices.length === 0) {
      const tp = TIME_PRESETS[timeIdx] || TIME_PRESETS[0];
      for (const l of pl.lamps) {
        const ax = Math.sin(l.yaw), az = Math.cos(l.yaw);
        for (const s of [-1, 1]) {
          streetLampLightIndices.push(engine.addPointLight(
            [l.x + ax * s * 2.1, l.y + 8.85, l.z + az * s * 2.1],
            tp.lampCol,
            tp.lampInt,
            46,
            { dir: [0, -1, 0], innerCos: 0.86, outerCos: 0.30, softBias: 4.0 },
          ));
        }
      }
    }
    if (car) Object.assign(car, { colliders: worldColliders, rails: worldRails, railEnds: worldRailEnds });
  }

  let character = null;
  const car = new PlayerVehicle([]);
  populateWorldProps(currentDensity);
  Object.assign(car, { colliders: worldColliders, rails: worldRails, railEnds: worldRailEnds });

  function selectGarageCar(idx, announce = true) {
    setRigVisible(carIds, false);
    garageIdx = ((idx % garageCars.length) + garageCars.length) % garageCars.length;
    const entry = garageCars[garageIdx];
    carIds = entry.rig;
    car.setWheelSpec(entry.rig.wheelSpec, entry.id);
    racingAudio.setCarProfile(entry.id);
    setRigVisible(carIds, true);
    car.syncSceneEntities(engine.scene, carIds);
    $('btnGarageLabel').textContent = entry.short;
    const elRpmMax = $('hudRpmMax');
    if (elRpmMax) elRpmMax.textContent = `${(car.spec.redlineRpm / 1000).toFixed(1)}k`;
    if (announce) showBanner(entry.name, entry.info, 2.1);
  }
  selectGarageCar(0, false);

  character = new Character({
    engine, asset: driverAsset, meta: driverMeta, car,
    ground: getWorldSurface,
    cabin: () => carIds.cabin,
    onEvent: (type, p) => {
      if (type === 'step') racingAudio.playFootstep(p.speed, p.surface);
      else if (type === 'doorOpen' || type === 'doorShut') racingAudio.playDoor(type === 'doorShut');
      else if (type === 'blocked') showBanner('Дверь не открыть', 'С водительской стороны мало места', 1.6);
      else if (type === 'seated') { car.parked = false; chaseCam.reset(); taaPlugin.resetHistory(); }
      else if (type === 'left') { character.camYaw = character.yaw; taaPlugin.resetHistory(); }
    },
  });
  character.solids = walkSolids;
  character.traffic = traffic.cars;

  // Under-chassis soft contact shadow + zero-GC tyre marks, lit smoke, wet spray, twin exhaust flames & sparks
  const carOcclusion = await engine.use(new CarOcclusionPlugin(car, traffic));
  const roadFx = await engine.use(
    new RoadFxPlugin(
      { car, traffic, engine, ground: (x, z) => getWorldSurface(x, z).y, carOcclusion },
      () => weather.wetness,
    ),
  );
  // Spinning wheels blur along their arc (the car itself stays sharp, see `noMotionBlur` above)
  const wheelBlur = await engine.use(new WheelBlurPlugin({
    player: () => ({ wheels: carIds.wheels, offsets: car.wheelOffsets, radius: car.wheelRadius, spin: car.wheelSpin }),
    traffic,
    active: () => taaPlugin.motionBlur > 0, // 0 in the performance preset
  }));
  const dof = await engine.use(new DepthOfFieldPlugin());
  const chaseCam = new ChaseCamera();
  const titleIntro = createTitleIntro(engine, () => car, taaPlugin);
  const cineDirector = createCinematicDirector(engine, taaPlugin);

  const PROBE_COUNT = 40;
  const roadHeightAt = (x, z) => {
    const s = getWorldSurface(x, z);
    return s.road?.onRoad ? s.road.roadY : s.y;
  };
  const loopProbes = Array.from({ length: PROBE_COUNT }, (_, i) => {
    const q = MAIN_LOOP[Math.round((i * MAIN_LOOP.length) / PROBE_COUNT) % MAIN_LOOP.length];
    return { p: [q.x, roadHeightAt(q.x, q.z) + 1.25, q.z], t: [q.tx, q.tz] };
  });
  const allVehicleIds = [];
  const collectVehicleIds = () => {
    allVehicleIds.length = 0;
    for (const tc of traffic.cars) {
      allVehicleIds.push(tc.entityId, ...tc.wheelIds);
    }
    for (const g of garageCars) {
      allVehicleIds.push(...rigEntityIds(g.rig));
    }
    return allVehicleIds;
  };
  environmentPlugin = await engine.use(new EnvironmentPlugin({
    probeSize: 128, // The car lacquer and windscreen mirror these maps, 64 px turns trees into blobs
    probes: loopProbes,
    skyShaderWGSL: getSkyShaderWGSL(),
    skySource: skyPlugin,
    getAnchor: () => { const o = character.onFoot ? character : car; return [o.x, o.y + 0.8, o.z]; },
    getDynamicEntityIds: () => [...collectVehicleIds(), character.id],
    restoreAfterBake: () => {
      for (let i = 0; i < garageCars.length; i++) setRigVisible(garageCars[i].rig, i === garageIdx);
      character.setVisible(true);
    },
    skipDuringBake: [taaPlugin, postfx, ssrPlugin, giPlugin, carOcclusion, roadFx, wheelBlur, dof],
    spotShadowsMode: 'ultra',
    getHeadlightIndices: () => [LIGHT_HEAD, LIGHT_HEAD_R],
    getStreetlampIndices: () => streetLampLightIndices,
    getPlayerEntityIds: () => rigEntityIds(carIds),
    getVehicleEntityIds: collectVehicleIds,
  }));
  const roadProbes = environmentPlugin;
  const probeKey = () => `${timeIdx}:${Math.round(weather.wetness * 10)}`;
  window.TITLE = titleIntro;
  window.CINE = cineDirector;
  window.bakeProbes = () => environmentPlugin.bakeAll(probeKey());

  const isExteriorLightGridPoint = (x, y, z) => {
    const surf = getWorldSurface(x, z);
    const floorY = surf.road?.onRoad ? surf.road.roadY : surf.y;
    if (y < floorY + 0.38) return false;
    for (let i = 0; i < buildingVolumes.length; i++) {
      const b = buildingVolumes[i];
      const dx = x - b.x, dy = y - b.y, dz = z - b.z;
      if (dx * dx + dz * dz > 1600) continue;
      const c = Math.cos(-b.yaw), s = Math.sin(-b.yaw);
      const lx = (dx * c + dz * s) / b.sx;
      const ly = dy / b.sy;
      const lz = (-dx * s + dz * c) / b.sz;
      if (
        lx >= b.min[0] - 0.45 && lx <= b.max[0] + 0.45 &&
        ly >= b.min[1] - 0.25 && ly <= b.max[1] + 0.45 &&
        lz >= b.min[2] - 0.45 && lz <= b.max[2] + 0.45
      ) {
        return false;
      }
    }
    return true;
  };

  // 4. GPU Compute Particle Emitters: Crisp Twin Nitro Exhaust Jets (tyre smoke, dust & spray are lit by RoadFxPlugin)
  const emNitroL = particles.addEmitter({
    position: [0, -50, 0], radius: 0.04, velocity: [0, 0, -14], spread: 0.24,
    colorStart: [0.12, 0.52, 1.75, 0.34], colorEnd: [0.95, 0.30, 0.06, 0.0],
    lifeMin: 0.045, lifeMax: 0.11, sizeStart: 0.14, sizeEnd: 0.03, gravity: 0, drag: 0.8, spawnProb: 0.028, active: false,
  });
  const emNitroR = particles.addEmitter({
    position: [0, -50, 0], radius: 0.04, velocity: [0, 0, -14], spread: 0.24,
    colorStart: [0.12, 0.52, 1.75, 0.34], colorEnd: [0.95, 0.30, 0.06, 0.0],
    lifeMin: 0.045, lifeMax: 0.11, sizeStart: 0.14, sizeEnd: 0.03, gravity: 0, drag: 0.8, spawnProb: 0.028, active: false,
  });

  // 5. Time-of-Day, Camera & Race State
  let camIdx = 0;
  let backfireTimer = 0;
  let orbitYawOff = 0;
  let orbitPitch = 0.22;
  let orbitDist = 6.8;
  let dragging = false;
  let lastPtrX = 0, lastPtrY = 0;

  const raceState = {
    active: false, cpIndex: 0, elapsed: 0,
    bestLap: Number(localStorage.getItem(BEST_LAP_KEY) || 0) || null,
  };

  function applyTimePreset(idx) {
    timeIdx = ((idx % TIME_PRESETS.length) + TIME_PRESETS.length) % TIME_PRESETS.length;
    const tp = TIME_PRESETS[timeIdx];
    engine.renderer.sunDir.set(tp.sunDir);
    engine.renderer.sunColor.set(tp.sunColor);
    engine.renderer.sunIntensity = tp.sunIntensity;
    engine.renderer.ambientIntensity = tp.ambientIntensity;
    giPlugin.intensity = tp.giIntensity;
    skyPlugin.setPreset(tp.id, tp.ambientIntensity);
    terrainRoad.setPreset(tp.id);
    oceanWater.setPreset(tp.id);
    const sp = SKY_PRESETS[tp.id] || SKY_PRESETS.sunset;
    ssrPlugin.setSkyColors(sp.zenith, sp.horizon, sp.sunGlow);
    volumetrics.setSkyColors(sp.zenith, sp.horizon);
    syncWeatherToPlugins();
    for (const li of neonArchLightIndices) {
      if (engine.renderer.lights[li]) engine.renderer.lights[li].intensity = 24 * tp.neonBoost;
    }
    for (const li of streetLampLightIndices) {
      const sl = engine.renderer.lights[li];
      if (sl) {
        sl.color[0] = tp.lampCol[0]; sl.color[1] = tp.lampCol[1]; sl.color[2] = tp.lampCol[2];
        sl.intensity = tp.lampInt;
      }
    }
    materialDirector.applyWorld(timeIdx);
    engine.renderer._lightsDirty = true;
    if (environmentPlugin.live) {
      environmentPlugin.rebakeTimeOfDay(probeKey());
    } else {
      environmentPlugin.bakeSkyLayer();
    }
    taaPlugin.resetHistory();
    $('btnTimeLabel').textContent = tp.label;
  }
  applyTimePreset(0);

  const bannerEl = $('eventBanner');
  const bannerTitle = $('eventBannerTitle');
  const bannerSub = $('eventBannerSub');
  let bannerTimer = 0;
  function showBanner(title, sub = '', holdSec = 2.0) {
    bannerTitle.textContent = title;
    bannerSub.textContent = sub;
    bannerSub.hidden = !sub;
    bannerEl.dataset.visible = 'true';
    bannerTimer = holdSec;
  }

  function placeCheckpointEntity(idx) {
    const cp = RACE_CHECKPOINTS[idx];
    engine.scene.setVisible(checkpointEntId, true);
    engine.scene.setPosition(checkpointEntId, cp.x, cp.y, cp.z);
    engine.scene.setRotationEuler(checkpointEntId, 0, cp.yaw, 0);
    const l = engine.renderer.lights[LIGHT_CP];
    l.position[0] = cp.x; l.position[1] = cp.y + 4.5; l.position[2] = cp.z;
    l.intensity = 34;
    engine.renderer._lightsDirty = true;
  }

  let wantsOut = false; // F was pressed while driving: brake first, then get out
  const sitInCar = () => { wantsOut = false; if (!character.inCar) character.sitNow(); };
  function useCar() {
    titleIntro.cancel();
    if (character.inCar) { wantsOut = !wantsOut; car.parked = wantsOut; } else character.interact();
  }
  function nextCamera() {
    titleIntro.cancel();
    taaPlugin.resetHistory();
    if (!character.inCar) {
      character.firstPerson = !character.firstPerson;
      showBanner(character.firstPerson ? 'От первого лица' : 'От третьего лица', '', 1.1);
      return;
    }
    camIdx = (camIdx + 1) % CAMERA_MODES.length;
    orbitYawOff = 0;
    if (CAMERA_MODES[camIdx].id === 'cine') cineDirector.resetSequence();
    $('btnCamLabel').textContent = CAMERA_MODES[camIdx].label;
    showBanner(`Камера: ${CAMERA_MODES[camIdx].label}`, camIdx === 2 ? 'ЛКМ орбита · Колесо зум' : '', 1.3);
  }

  function toggleRace(forceStart = false) {
    if (raceState.active && !forceStart) {
      raceState.active = false;
      engine.scene.setVisible(checkpointEntId, false);
      engine.renderer.lights[LIGHT_CP].intensity = 0;
      engine.renderer._lightsDirty = true;
      $('racePill').hidden = true;
      $('btnRaceLabel').textContent = 'Гонка';
      showBanner('Свободная езда', 'Исследуй весь остров Горизонта', 1.8);
      return;
    }
    const sp = MAIN_LOOP[0];
    titleIntro.cancel();
    sitInCar();
    chaseCam.reset();
    roadFx.clear();
    car.x = sp.x; car.y = sp.y + 0.14; car.z = sp.z;
    car.vx = 0; car.vy = 0; car.vz = 0;
    car.yaw = Math.atan2(sp.tx, sp.tz);
    car.yawRate = 0; car.nitro = 100;
    raceState.active = true; raceState.cpIndex = 0; raceState.elapsed = 0;
    placeCheckpointEntity(0);
    $('racePill').hidden = false;
    $('btnRaceLabel').textContent = 'Стоп';
    showBanner('ГРАН-ТУР — СТАРТ!', '14 чекпоинтов вокруг острова · 2.65 км', 2.4);
    racingAudio.playCheckpoint();
  }

  car.onEvent = (type, p) => {
    if (type === 'landing') {
      racingAudio.playLandingThump(p.impactVel);
    } else if (type === 'gearshift') {
      // Twin-pipe blue-white -> orange exhaust backfire flame + brief warm rear light flash on upshifts
      backfireTimer = 0.12;
      roadFx.flame();
    } else if (type === 'trafficWhoosh') {
      racingAudio.playDopplerWhoosh(p.pos, p.speedKmh);
    } else if (type === 'nearMiss') {
      showBanner('БЛИЗКИЙ ОБГОН!', `+${p.points} · ${p.speedKmh} км/ч · +12% Нитро`, 1.4);
      racingAudio.playNearMiss();
    } else if (type === 'driftBank') {
      showBanner(`ДРИФТ +${p.points}`, `Комбо ×${p.combo}`, 1.5);
    } else if (type === 'impact') {
      roadFx.sparks(p.pos, p.intensity);
      racingAudio.playImpact(p.intensity);
    } else if (type === 'scrape') {
      roadFx.sparks(p.pos, 0, 6);
    } else if (type === 'waterReset') {
      showBanner('ВОЗВРАТ НА ТРАССУ', 'Осторожнее у океана!', 1.5);
    }
  };

  // 6. Controls
  let mutedBeforePhoto = false;
  const photo = createPhotoMode({
    engine, dof,
    getCar: () => (character.onFoot ? character : car),
    groundY: (x, z) => getWorldSurface(x, z).y,
    onToggle: (on) => {
      if (on) {
        titleIntro.cancel();
        mutedBeforePhoto = racingAudio.muted;
        racingAudio.setMuted(true);
      } else {
        racingAudio.setMuted(mutedBeforePhoto);
        taaPlugin.resetHistory();
      }
      document.body.dataset.photo = String(on);
      $('photoPanel').hidden = !on;
    },
  });
  $('photoFov').addEventListener('input', (e) => { photo.fov = Number(e.target.value); });
  $('photoBlur').addEventListener('input', (e) => { dof.strength = Number(e.target.value); });
  $('btnPhotoExit').addEventListener('click', () => photo.toggle(false));
  $('btnPhoto').addEventListener('click', () => photo.toggle(true));

  const keys = new Set();
  const touchCtrl = { gas: false, brake: false, left: false, right: false, handbrake: false, nitro: false };
  const onFirstInteraction = () => { racingAudio.unlock(); };

  window.addEventListener('keydown', (e) => {
    onFirstInteraction();
    if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code)) {
      if (document.activeElement?.tagName !== 'INPUT' && document.activeElement?.tagName !== 'SELECT') e.preventDefault();
    }
    keys.add(e.code);
    if (e.repeat) return;
    if (e.code === 'KeyP' || (photo.on && e.code === 'Escape')) {
      photo.toggle();
      return;
    }
    if (photo.on) return;
    if (e.code === 'KeyC') {
      nextCamera();
    } else if (e.code === 'KeyF') {
      useCar();
    } else if (e.code === 'KeyT') {
      applyTimePreset(timeIdx + 1);
      showBanner(`Время суток: ${TIME_PRESETS[timeIdx].label}`, '', 1.3);
    } else if (e.code === 'KeyE') {
      toggleRace(false);
    } else if (e.code === 'KeyR') {
      titleIntro.cancel();
      chaseCam.reset();
      roadFx.clear();
      sitInCar();
      car.parked = false;
      car.resetToRoad();
      showBanner('СБРОС НА ДОРОГУ', '', 1.1);
    } else if (e.code === 'KeyG') {
      if (character.inCar) selectGarageCar(garageIdx + 1, true);
    } else if (e.code === 'KeyH') {
      if (character.inCar) racingAudio.playHorn();
    } else if (e.code === 'KeyM') {
      racingAudio.setMuted(!racingAudio.muted);
      $('btnMute').setAttribute('aria-pressed', String(racingAudio.muted));
      $('btnMuteLabel').textContent = racingAudio.muted ? 'Без звука' : 'Звук';
    }
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));
  window.addEventListener('blur', () => keys.clear());

  canvas.addEventListener('pointerdown', (e) => {
    onFirstInteraction();
    dragging = true; lastPtrX = e.clientX; lastPtrY = e.clientY;
    canvas.setPointerCapture?.(e.pointerId);
    // On foot the mouse looks around without holding a button
    if (character.onFoot && !photo.on && e.pointerType === 'mouse') canvas.requestPointerLock?.()?.catch?.(() => {});
  });
  canvas.addEventListener('pointermove', (e) => {
    if (document.pointerLockElement === canvas) { if (!photo.on) character.look(e.movementX, e.movementY); return; }
    if (!dragging) return;
    if (photo.on) photo.drag(e.clientX - lastPtrX, e.clientY - lastPtrY);
    else if (!character.inCar) character.look(e.clientX - lastPtrX, e.clientY - lastPtrY);
    else {
      orbitYawOff -= (e.clientX - lastPtrX) * 0.007;
      orbitPitch = clamp(orbitPitch + (e.clientY - lastPtrY) * 0.005, 0.06, 1.15);
    }
    lastPtrX = e.clientX; lastPtrY = e.clientY;
  });
  canvas.addEventListener('pointerup', () => { dragging = false; });
  canvas.addEventListener('pointercancel', () => { dragging = false; });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    if (photo.on) { photo.zoom(e.deltaY * (e.ctrlKey ? 4.5 : 1.0)); return; }
    orbitDist = clamp(orbitDist * Math.exp(e.deltaY * 0.0012 * (e.ctrlKey ? 4.5 : 1.0)), 4.2, 28.0);
  }, { passive: false });

  document.querySelectorAll('[data-touch]').forEach((btn) => {
    const act = btn.dataset.touch;
    const set = (v) => (ev) => { ev.preventDefault(); onFirstInteraction(); touchCtrl[act] = v; btn.dataset.active = String(v); };
    btn.addEventListener('pointerdown', set(true));
    btn.addEventListener('pointerup', set(false));
    btn.addEventListener('pointercancel', set(false));
    btn.addEventListener('pointerleave', set(false));
  });

  $('btnRace').addEventListener('click', () => { onFirstInteraction(); toggleRace(false); });
  $('btnGarage').addEventListener('click', () => { onFirstInteraction(); if (character.inCar) selectGarageCar(garageIdx + 1, true); });
  $('btnTime').addEventListener('click', () => { onFirstInteraction(); applyTimePreset(timeIdx + 1); });
  $('btnCam').addEventListener('click', () => {
    nextCamera();
  });
  $('btnUse').addEventListener('click', () => { onFirstInteraction(); useCar(); });
  $('btnMute').addEventListener('click', () => {
    onFirstInteraction();
    racingAudio.setMuted(!racingAudio.muted);
    $('btnMute').setAttribute('aria-pressed', String(racingAudio.muted));
    $('btnMuteLabel').textContent = racingAudio.muted ? 'Без звука' : 'Звук';
  });
  $('btnInspector').addEventListener('click', () => inspector.toggle());

  $('optDensity').addEventListener('change', (e) => {
    currentDensity = DENSITY_OPTIONS[e.target.value] || 'high';
    populateWorldProps(currentDensity);
    showBanner(`Мир: ${engine.scene.count.toLocaleString('ru-RU')} объектов`, 'QEM Cluster-LOD + 8×8 Impostors', 1.8);
  });
  const setWeather = (name, opts = {}) => {
    const st = weather.setWeather(name, opts);
    const sel = $('optWeather');
    if (sel && sel.value !== st.mode) sel.value = st.mode;
    syncWeatherToPlugins();
    if (opts.instant && roadProbes.live) {
      roadProbes.bakeForKey(probeKey());
    }
    taaPlugin.resetHistory();
    if (opts.notify) {
      showBanner(`Погода: ${st.label}`, `Влажность дороги ${Math.round(st.wetness * 100)}%`, 1.7);
    }
    return st;
  };

  $('optGI').addEventListener('change', (e) => { giPlugin.enabled = e.target.checked; });
  $('optBloom').addEventListener('change', (e) => { postfx.bloom = e.target.checked; });
  if ($('optTonemap')) {
    $('optTonemap').value = postfx.tonemap === 1 ? 'aces' : 'agx';
    $('optTonemap').addEventListener('change', (e) => { postfx.tonemap = e.target.value === 'aces' ? 1 : 0; });
  }
  $('optGTAO').addEventListener('change', (e) => { postfx.gtao = e.target.checked; postfx.contactShadows = e.target.checked; });
  $('optGrass')?.addEventListener('change', (e) => { grassField.enabled = e.target.checked; });
  $('optWeather')?.addEventListener('change', (e) => { setWeather(e.target.value, { instant: false, notify: true }); });
  $('optOcean')?.addEventListener('change', (e) => { oceanWater.enabled = e.target.checked; });
  $('optDebug').addEventListener('change', (e) => { engine.renderer.debugMode = Number(e.target.value) || 0; });
  // Quality presets & Adaptive DRS controls powered by `@iamsopradayou/nano3d/quality`
  const setQualityPreset = (preset, notify = false) => {
    const valid = QUALITY_PRESETS[preset] ? preset : 'auto';
    manualDRSOverride = false;
    writeStoredString(QUALITY_PRESET_KEY, valid);
    const st = qualityPlugin.setPreset(valid);
    if (notify) {
      const meta = QUALITY_PRESETS[valid];
      showBanner(meta.banner, `DRS ${Math.round(st.renderScale * 100)}% · ${meta.desc}`, 2.1);
    }
    return st;
  };
  const setAdaptiveDRS = (enabled, notify = false) => {
    const next = !!enabled;
    if (next) manualDRSOverride = false;
    writeStoredString(ADAPTIVE_DRS_KEY, next ? '1' : '0');
    qualityPlugin.setAdaptiveDRS(next);
    const st = qualityPlugin.getState();
    syncQualityUI(st);
    if (notify) {
      showBanner(
        next ? 'Адаптивный DRS: ВКЛ' : 'Адаптивный DRS: ВЫКЛ',
        next ? `Автоподстройка масштаба под ${st.targetFps} FPS` : `Зафиксирован масштаб ${Math.round(st.renderScale * 100)}%`,
        1.8,
      );
    }
    return st;
  };
  const applyHighOptimization = (enabled, notify = false) => setQualityPreset(enabled ? 'balanced' : 'ultra', notify);

  const set120FpsMode = (enabled, notify = false) => {
    const next = !!enabled;
    manualDRSOverride = false;
    const st = qualityPlugin.setTargetFps(next ? 120 : 60);
    taaPlugin.resetHistory();
    syncQualityUI(st);
    if (notify) {
      showBanner(
        next ? 'Режим 120 FPS: ВКЛ' : 'Режим 120 FPS: ВЫКЛ (60 FPS)',
        next ? '960×540 → 2240×1260 TSR · 1 каскад теней/кадр' : `1600×900 → ${engine.renderer.width}×${engine.renderer.height} TSR · 60 FPS`,
        2.1,
      );
    }
    return st;
  };

  // Offer 120 FPS opt-in toggle ONLY when measured requestAnimationFrame refresh rate reaches >= 110 Hz
  engine.onDisplayHz((hz) => {
    const row = $('row120Fps');
    if (!row) return;
    if (hz >= 110) {
      row.hidden = false;
      const lbl = $('optDisplayHz');
      if (lbl) lbl.textContent = `${hz} Гц`;
    } else if (qualityPlugin.targetFps < 110) {
      row.hidden = true;
    }
  });

  document.querySelectorAll('[data-quality-preset]').forEach((btn) => {
    btn.addEventListener('click', () => setQualityPreset(btn.dataset.qualityPreset, true));
  });
  $('optAdaptiveDRS')?.addEventListener('change', (e) => setAdaptiveDRS(e.target.checked, true));
  $('opt120Fps')?.addEventListener('change', (e) => set120FpsMode(e.target.checked, true));
  $('optDRS').addEventListener('input', (e) => {
    const s = Number(e.target.value);
    manualDRSOverride = true;
    writeStoredString(ADAPTIVE_DRS_KEY, '0');
    qualityPlugin.setAdaptiveDRS(false);
    engine.renderer.setRenderScale(s);
    syncQualityUI(qualityPlugin.getState());
  });
  syncQualityUI(qualityPlugin.getState());

  const syncSizes = () => {
    engine.resize();
    speedFx.resize(window.innerWidth || 1280, window.innerHeight || 800);
  };
  new ResizeObserver(syncSizes).observe(canvas);
  syncSizes();

  const minimap = new MinimapRenderer($('minimapCanvas'));
  const elUseHint = $('useHint');
  const elSpeed = $('hudSpeed'), elGear = $('hudGear');
  const elRpmFill = $('hudRpmFill'), elNitroFill = $('hudNitroFill'), elNitroVal = $('hudNitroVal');
  const elDistrict = $('hudDistrict'), elScore = $('hudScore');
  const elDriftLive = $('hudDriftLive'), elDriftPts = $('hudDriftPts'), elDriftCombo = $('hudDriftCombo');
  const elRaceTime = $('hudRaceTime'), elRaceCp = $('hudRaceCp'), elBestLap = $('hudBestLap');
  const elPerfFps = $('hudPerfFps'), elPerfObj = $('hudPerfObj'), elPerfDraws = $('hudPerfDraws');

  if (raceState.bestLap) elBestLap.textContent = formatTime(raceState.bestLap);

  // 7. Main Frame Update Loop
  let hudAccum = 0;
  let lastBestHint = 0;

  engine.onUpdate((dt, elapsed) => {
    if (roadProbes.probing) return;
    if (photo.on) { photo.update(); return; }
    const ctrl = {
      gas: keys.has('KeyW') || keys.has('ArrowUp') || touchCtrl.gas,
      brake: keys.has('KeyS') || keys.has('ArrowDown') || touchCtrl.brake,
      left: keys.has('KeyA') || keys.has('ArrowLeft') || touchCtrl.left,
      right: keys.has('KeyD') || keys.has('ArrowRight') || touchCtrl.right,
      handbrake: keys.has('Space') || touchCtrl.handbrake,
      nitro: keys.has('ShiftLeft') || keys.has('ShiftRight') || touchCtrl.nitro,
    };
    if (titleIntro.on && titleIntro.u < 0 && (ctrl.gas || ctrl.brake || ctrl.left || ctrl.right || ctrl.handbrake || ctrl.nitro)) {
      titleIntro.go();
    }

    traffic.step(dt, character.onFoot ? [car, { x: character.x, z: character.z }] : [car]);
    weather.step(dt);
    syncWeatherToPlugins();
    car.step(dt, ctrl, traffic.cars);
    if (wantsOut && character.inCar && car.grounded && car.speedMs < 0.3) {
      wantsOut = false;
      if (!character.interact()) car.parked = false;
    }
    if (!character.inCar) car.parked = true;
    car.engineOff = !character.inCar;
    car.syncSceneEntities(engine.scene, carIds);
    character.cockpit = CAMERA_MODES[camIdx].id === 'cockpit';
    if (character.inCar && character.cockpit) {
      if (!dragging) orbitYawOff *= Math.exp(-dt * 3);
      character.camYaw = car.yaw + orbitYawOff; character.camPitch = 0.07 + car.pitch;
    }
    character.update(dt, { up: ctrl.gas, down: ctrl.brake, left: ctrl.left, right: ctrl.right, run: ctrl.nitro });
    if (!character.onFoot && document.pointerLockElement === canvas) document.exitPointerLock();
    roadFx.step(dt);
    grassField.setCarState(car.x, car.y, car.z, car.vx, car.vz);
    awningCloth.setCarAndEnvironment(car.x, car.y, car.z, Math.hypot(car.vx, car.vz), 1.0 + weather.wetness * 0.45, timeIdx);
    volumetrics.setHeadlightPose(car.x, car.y, car.z, car.yaw, TIME_PRESETS[timeIdx].headScatter);
    volumetrics.fogBaseY = Math.max(1.8, car.y * 0.45);
    racingAudio.update(car, dt);

    if (backfireTimer > 0) backfireTimer = Math.max(0, backfireTimer - dt);

    // Checkpoint Race Progression
    if (raceState.active) {
      raceState.elapsed += dt;
      const cp = RACE_CHECKPOINTS[raceState.cpIndex];
      engine.scene.setPosition(checkpointEntId, cp.x, cp.y + Math.sin(elapsed * 4.0) * 0.25, cp.z);
      if ((car.x - cp.x) ** 2 + (car.z - cp.z) ** 2 < cp.radius * cp.radius) {
        particles.burst([cp.x, cp.y + 3.5, cp.z], 95, [0.16, 0.78, 1.15], 11.0);
        car.nitro = Math.min(100, car.nitro + 22);
        raceState.cpIndex++;
        if (raceState.cpIndex >= RACE_CHECKPOINTS.length) {
          const lapTime = raceState.elapsed;
          const isBest = !raceState.bestLap || lapTime < raceState.bestLap;
          if (isBest) {
            raceState.bestLap = lapTime;
            localStorage.setItem(BEST_LAP_KEY, lapTime.toFixed(2));
            elBestLap.textContent = formatTime(lapTime);
          }
          raceState.active = false;
          engine.scene.setVisible(checkpointEntId, false);
          engine.renderer.lights[LIGHT_CP].intensity = 0;
          engine.renderer._lightsDirty = true;
          $('btnRaceLabel').textContent = 'Гонка';
          racingAudio.playFinish();
          showBanner(`ФИНИШ — ${formatTime(lapTime)}`, isBest ? 'НОВЫЙ РЕКОРД КРУГА!' : `Рекорд: ${formatTime(raceState.bestLap)}`, 4.0);
        } else {
          racingAudio.playCheckpoint();
          placeCheckpointEntity(raceState.cpIndex);
          showBanner(`ЧЕКПОИНТ ${raceState.cpIndex} / ${RACE_CHECKPOINTS.length}`, `${formatTime(raceState.elapsed)} · +22% Нитро`, 1.15);
        }
      }
    }

    // Twin Nitro N2O Exhaust Jets (tyre smoke, dust & rain spray are rendered with sun scattering by RoadFxPlugin)
    emNitroL.active = car.nitroActive; emNitroR.active = car.nitroActive;
    if (car.nitroActive) {
      const bx = -Math.sin(car.yaw) * 14 + car.vx * 0.65, bz = -Math.cos(car.yaw) * 14 + car.vz * 0.65;
      emNitroL.position[0] = car.exhaustLeftPos[0]; emNitroL.position[1] = car.exhaustLeftPos[1]; emNitroL.position[2] = car.exhaustLeftPos[2];
      emNitroR.position[0] = car.exhaustRightPos[0]; emNitroR.position[1] = car.exhaustRightPos[1]; emNitroR.position[2] = car.exhaustRightPos[2];
      emNitroL.velocity[0] = emNitroR.velocity[0] = bx;
      emNitroL.velocity[1] = emNitroR.velocity[1] = 0.08;
      emNitroL.velocity[2] = emNitroR.velocity[2] = bz;
    }
    particles._emittersDirty = true;

    // Dynamic Dual-Cone Headlights, Taillights, Traffic Fleet Lights, Nitro Glow & Backfire Flash
    const tp = TIME_PRESETS[timeIdx];
    const cFx = Math.sin(car.yaw), cFz = Math.cos(car.yaw);
    const cRx = Math.cos(car.yaw), cRz = -Math.sin(car.yaw);
    const aimY = -0.045 - Math.sin(car.pitch) * 0.65;

    const lHead = engine.renderer.lights[LIGHT_HEAD];
    lHead.position[0] = car.x - cRx * 0.68 + cFx * 1.92;
    lHead.position[1] = car.y + 0.70;
    lHead.position[2] = car.z - cRz * 0.68 + cFz * 1.92;
    lHead.dir[0] = cFx; lHead.dir[1] = aimY; lHead.dir[2] = cFz;
    lHead.intensity = tp.headlightInt;

    const lHeadR = engine.renderer.lights[LIGHT_HEAD_R];
    lHeadR.position[0] = car.x + cRx * 0.68 + cFx * 1.92;
    lHeadR.position[1] = car.y + 0.70;
    lHeadR.position[2] = car.z + cRz * 0.68 + cFz * 1.92;
    lHeadR.dir[0] = cFx; lHeadR.dir[1] = aimY; lHeadR.dir[2] = cFz;
    lHeadR.intensity = tp.headlightInt;

    const lTail = engine.renderer.lights[LIGHT_TAIL];
    lTail.position[0] = car.x - cFx * 2.45;
    lTail.position[1] = car.y + 0.78;
    lTail.position[2] = car.z - cFz * 2.45;
    lTail.dir = [-cFx, -0.30, -cFz];
    lTail.outerCos = -0.15;
    lTail.innerCos = 0.95;
    lTail.intensity = tp.taillightInt * (car.braking ? 2.5 : (car.drifting ? 1.6 : 1.0)) * 0.45;
    roadFx.setCarLights(
      lTail.position,
      lTail.color,
      lTail.intensity,
      lHead.position,
      lHead.color,
      lHead.intensity,
      environmentPlugin.enabled,
    );

    const exMidX = (car.exhaustLeftPos[0] + car.exhaustRightPos[0]) * 0.5;
    const exMidY = car.exhaustLeftPos[1] + 0.15;
    const exMidZ = (car.exhaustLeftPos[2] + car.exhaustRightPos[2]) * 0.5;
    const lNitro = engine.renderer.lights[LIGHT_NITRO];
    lNitro.position[0] = exMidX; lNitro.position[1] = exMidY; lNitro.position[2] = exMidZ;
    lNitro.intensity = car.nitroActive ? 24 : 0;

    const lBack = engine.renderer.lights[LIGHT_BACKFIRE];
    lBack.position[0] = exMidX; lBack.position[1] = exMidY; lBack.position[2] = exMidZ;
    lBack.intensity = backfireTimer > 0 ? 32 * (backfireTimer / 0.12) : 0;

    for (let ti = 0; ti < trafficLightPairs.length; ti++) {
      const tc = traffic.cars[ti];
      const pair = trafficLightPairs[ti];
      const th = engine.renderer.lights[pair.head];
      const tt = engine.renderer.lights[pair.tail];
      if (!tc) { th.intensity = 0; tt.intensity = 0; continue; }
      const tfx = Math.sin(tc.yaw), tfz = Math.cos(tc.yaw);
      th.position[0] = tc.x + tfx * 2.05; th.position[1] = tc.y + 0.72; th.position[2] = tc.z + tfz * 2.05;
      th.dir[0] = tfx; th.dir[1] = -0.11; th.dir[2] = tfz;
      th.intensity = tp.trafficHeadInt;
      tt.position[0] = tc.x - tfx * 2.15; tt.position[1] = tc.y + 0.68; tt.position[2] = tc.z - tfz * 2.15;
      tt.intensity = tp.trafficTailInt;
    }
    engine.renderer._lightsDirty = true;

    // Visceral Speed & Acceleration Dynamic Camera (Surge Lag + Banking + High-Speed Micro-Shake + Speed FOV!)
    const modeId = CAMERA_MODES[camIdx].id;
    const speedRatio = clamp(car.speedKmh / 335, 0, 1);

    if (!character.inCar) {
      if (!character.firstPerson) character.thirdPersonCamera(dt);
    } else if (modeId === 'cockpit') {
      // The character places this camera at the driver's eyes after the animation step
    } else if (modeId === 'chase') {
      if (!dragging && Math.abs(car.forwardSpeed) > 4) orbitYawOff *= Math.exp(-dt * 3.8);
      chaseCam.update(dt, car, engine, getWorldSurface, orbitYawOff);
    } else if (modeId === 'hood') {
      engine.camera.up.set([0, 1, 0]);
      engine.camera.fov += ((64 + speedRatio * 18 + (car.nitroActive ? 7 : 0)) - engine.camera.fov) * Math.min(1, dt * 7.5);
      const fx = Math.sin(car.yaw), fz = Math.cos(car.yaw);
      const vib = car.curbRumble * 0.025 + clamp((car.speedKmh - 200) / 180, 0, 1) * 0.014;
      engine.camera.position.set([car.x + fx * 0.65, car.y + 1.32 + car.suspSquat + Math.sin(elapsed * 65) * vib, car.z + fz * 0.65]);
      engine.camera.target.set([car.x + fx * 28, car.y + 1.12 - Math.sin(car.pitch) * 18, car.z + fz * 28]);
    } else if (modeId === 'cine') {
      cineDirector.updateAuto(dt, car);
    } else {
      engine.camera.up.set([0, 1, 0]);
      engine.camera.fov += (56 - engine.camera.fov) * Math.min(1, dt * 6);
      const yaw = car.yaw + Math.PI + orbitYawOff + (dragging ? 0 : elapsed * 0.14);
      const cp = Math.cos(orbitPitch), sp = Math.sin(orbitPitch);
      const ox = car.x + Math.sin(yaw) * cp * orbitDist;
      const oz = car.z + Math.cos(yaw) * cp * orbitDist;
      const oy = Math.max(car.y + 0.95 + sp * orbitDist, getWorldSurface(ox, oz).y + 1.0);
      engine.camera.position.set([ox, oy, oz]);
      engine.camera.target.set([car.x, car.y + 0.85, car.z]);
    }
    titleIntro.apply(dt);

    audio3d.setListener(engine.camera);
    speedFx.draw(dt, car.speedKmh, car.nitroActive);

    if (bannerTimer > 0) {
      bannerTimer -= dt;
      if (bannerTimer <= 0) bannerEl.dataset.visible = 'false';
    }

    // HUD Update
    elSpeed.textContent = String(Math.round(car.speedKmh));
    elGear.textContent = car.gear === 0 ? 'R' : String(car.gear);
    const rpmFrac = clamp((car.rpm - 1150) / (car.spec.redlineRpm - 1150), 0.04, 1.0);
    elRpmFill.style.transform = `scaleX(${rpmFrac.toFixed(3)})`;
    elRpmFill.dataset.redline = rpmFrac > 0.84 ? 'true' : 'false';
    elNitroFill.style.transform = `scaleX(${clamp(car.nitro / 100, 0, 1).toFixed(3)})`;
    elNitroVal.textContent = `${Math.round(car.nitro)}%`;

    if (car.driftPoints >= 60) {
      elDriftLive.hidden = false;
      elDriftPts.textContent = `+${Math.round(car.driftPoints)}`;
      elDriftCombo.textContent = `×${car.driftCombo}`;
    } else {
      elDriftLive.hidden = true;
    }

    if (raceState.active) {
      elRaceTime.textContent = formatTime(raceState.elapsed);
      elRaceCp.textContent = `${raceState.cpIndex + 1} / ${RACE_CHECKPOINTS.length}`;
    }

    if (character.onFoot) minimap.draw({ x: character.x, z: character.z, yaw: character.camYaw }, [...traffic.cars, car], raceState);
    else minimap.draw(car, traffic.cars, raceState);
    document.body.dataset.onfoot = String(!character.inCar);
    const hint = character.canEnter() ? 'Сесть в машину' : '';
    if (elUseHint.textContent !== hint) { elUseHint.textContent = hint; $('usePrompt').hidden = !hint; }

    hudAccum += dt;
    if (hudAccum >= 0.2) {
      hudAccum = 0;
      const st = engine.getStats();
      elDistrict.textContent = car.district;
      elScore.textContent = car.totalScore.toLocaleString('ru-RU');
      elPerfFps.textContent = `${Math.round(st.fps || 60)} FPS`;
      elPerfObj.textContent = `${st.entities.toLocaleString('ru-RU')} об.`;
      elPerfDraws.textContent = `${st.drawCalls}+${st.shadowDrawCalls}sh dc`;
      if (lastBestHint === 0) {
        lastBestHint = 1;
        $('optPackStats').textContent = `Мир (Poly Haven PBR + 13 20k моделей) + 4 суперкара + 5 трафик-авто (${(totalAssetsBytes / 1048576).toFixed(2)} МБ) · VRAM: ${st.vramTexturesMB} МБ (${st.texFormat}, −${st.vramSavedMB} МБ)`;
      }
    }
  });

  // 8. Loading-Screen Road Probe Bake, GPU Pipeline & Canvas2D Warmup
  loadingSub.textContent = 'Запекание 40 HDR кубокарт отражений трассы и прогрев WebGPU пайплайнов…';
  speedFx.prewarm();
  await roadProbes.bakeAll(probeKey());
  {
    const savedX = car.x, savedY = car.y, savedZ = car.z, savedYaw = car.yaw;
    particles.burst([savedX, savedY - 40, savedZ], 8, [0.1, 0.1, 0.1], 0.5);
    roadFx.flame();
    car.vx = Math.sin(savedYaw) * 28;
    car.vz = Math.cos(savedYaw) * 28;
    engine.step(1 / 60);
    engine.step(1 / 60);
    await engine.renderer.device.queue.onSubmittedWorkDone();
    roadFx.clear();
    car.x = savedX; car.y = savedY; car.z = savedZ; car.yaw = savedYaw;
    car.vx = 0; car.vy = 0; car.vz = 0;
    car.yawRate = 0; car.speedKmh = 0;
    car.pitch = 0; car.roll = 0; car.suspPitch = 0; car.suspRoll = 0; car.suspSquat = 0;
    car.syncSceneEntities(engine.scene, carIds);
    chaseCam.reset();
    chaseCam.update(0.016, car, engine, getWorldSurface, 0);
    titleIntro.start();
    csmPlugin.invalidate();
    taaPlugin.resetHistory();
    engine.step(0);
    await engine.renderer.device.queue.onSubmittedWorkDone();
  }

  engine.start();
  loadingOverlay.hidden = true;
  showBanner('FERRARI 458 ITALIA · NANO HORIZON', 'WASD езда · Space дрифт · Shift нитро · G гараж (4 авто) · H сигнал · E гонка', 3.8);

  let calibSphereMesh = -1;
  let calibMatWhite = -1;
  let calibMatChrome = -1;
  let calibSphereIds = [];
  const ensureCalibSphereAssets = () => {
    if (calibSphereMesh >= 0) return;
    const r = engine.renderer;
    const plain = {
      emissive: [0, 0, 0], normalScale: 1, alphaCutoff: 0.5,
      albedoTex: -1, normalTex: -1, ormTex: -1, emissiveTex: -1,
      alphaMode: 0, doubleSided: false, clearcoat: 0,
    };
    calibMatWhite = r.addMaterial({ ...plain, baseColor: [0.84, 0.84, 0.84, 1], roughness: 0.90, metallic: 0.0 }, []);
    calibMatChrome = r.addMaterial({ ...plain, baseColor: [0.96, 0.97, 0.98, 1], roughness: 0.04, metallic: 1.0 }, []);

    const rings = 28, segs = 42, rad = 0.68;
    const vCount = (rings + 1) * (segs + 1);
    const physPositions = new Float32Array(vCount * 4);
    const physSkinPacked = new Uint32Array(vCount * 2);
    const cornersU32 = new Uint32Array(vCount * 4);
    const f32Tmp = new Float32Array(2);
    const u32Tmp = new Uint32Array(f32Tmp.buffer);
    const packOct = (nx, ny, nz) => {
      const inv = 1 / (Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1);
      let ox = nx * inv, oy = ny * inv;
      if (nz < 0) {
        const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
        oy = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
        ox = tx;
      }
      const bx = Math.round(Math.max(-1, Math.min(1, ox)) * 127) & 0xff;
      const by = Math.round(Math.max(-1, Math.min(1, oy)) * 127) & 0xff;
      return bx | (by << 8);
    };
    let vi = 0;
    for (let iy = 0; iy <= rings; iy++) {
      const v = iy / rings;
      const phi = v * Math.PI;
      const sp = Math.sin(phi), cp = Math.cos(phi);
      for (let ix = 0; ix <= segs; ix++) {
        const u = ix / segs;
        const th = u * Math.PI * 2;
        const nx = -Math.cos(th) * sp, ny = cp, nz = Math.sin(th) * sp;
        physPositions[vi * 4] = nx * rad;
        physPositions[vi * 4 + 1] = ny * rad;
        physPositions[vi * 4 + 2] = nz * rad;
        physSkinPacked[vi * 2 + 1] = 255;
        f32Tmp[0] = u; f32Tmp[1] = v;
        cornersU32[vi * 4] = vi;
        cornersU32[vi * 4 + 1] = packOct(nx, ny, nz);
        cornersU32[vi * 4 + 2] = u32Tmp[0];
        cornersU32[vi * 4 + 3] = u32Tmp[1];
        vi++;
      }
    }
    const allTris = [];
    for (let iy = 0; iy < rings; iy++) {
      for (let ix = 0; ix < segs; ix++) {
        const a = iy * (segs + 1) + ix;
        const b = a + segs + 1;
        allTris.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    const clusters = [];
    for (let off = 0; off < allTris.length; off += 128 * 3) {
      const slice = allTris.slice(off, off + 128 * 3);
      clusters.push({
        triCount: slice.length / 3,
        materialIdx: 0,
        lodLevel: 0,
        lodErrFrac: 0,
        aabbMin: [-rad, -rad, -rad],
        aabbMax: [rad, rad, rad],
        coneAxis: [0, 127, 0],
        coneCutoff: 127,
        activeBones: [],
        indices: new Uint32Array(slice),
      });
    }
    calibSphereMesh = r.registerMesh({
      name: 'calib_sphere',
      bboxMin: [-rad, -rad, -rad],
      bboxMax: [rad, rad, rad],
      physCount: vCount,
      cornerCount: vCount,
      triCount: allTris.length / 3,
      isSkinned: false,
      skinIdx: -1,
      physPositions,
      physSkinPacked,
      cornersU32,
      clusters,
    }, [calibMatWhite]);
    r.flushMegaBuffers();
  };
  const clearCalibrationSpheres = () => {
    for (const id of calibSphereIds) engine.scene.despawn(id);
    calibSphereIds = [];
  };
  const spawnCalibrationSpheres = () => {
    clearCalibrationSpheres();
    ensureCalibSphereAssets();
    const fx = Math.sin(car.yaw), fz = Math.cos(car.yaw);
    const rx = Math.cos(car.yaw), rz = -Math.sin(car.yaw);
    const place = (rightOff, fwdOff, mat) => {
      const wx = car.x + rx * rightOff + fx * fwdOff;
      const wz = car.z + rz * rightOff + fz * fwdOff;
      const s = getWorldSurface(wx, wz);
      const gy = s.road?.onRoad ? s.road.roadY + 0.10 : s.y;
      calibSphereIds.push(engine.spawn(calibSphereMesh, {
        position: [wx, gy + 0.68, wz],
        material: mat,
        noMotionBlur: true,
      }));
    };
    place(-2.35, 1.45, calibMatWhite);
    place(-2.35, -0.45, calibMatChrome);
    csmPlugin.invalidate();
    taaPlugin.resetHistory();
    return calibSphereIds;
  };

  // Expose public telemetry & automation handle AFTER warmup and engine.start() so E.stop() in test harnesses stays stopped
  window.__NANO_HORIZON__ = {
    engine, car, character, traffic, raceState, weather, terrainRoad, grassField, awningCloth, skyPlugin, oceanWater, ssrPlugin, volumetrics, giPlugin, taaPlugin, postfx, qualityPlugin, impostors, particles, carOcclusion, roadFx, wheelBlur, dof, photo, roadProbes, environmentPlugin, materialDirector, chaseCam, titleIntro, cineDirector, inspector, compressor, garageCars, racingAudio,
    spawnCalibrationSpheres,
    clearCalibrationSpheres,
    bakeDowntownLightGrid: (opts = {}) => environmentPlugin.bakeLightGrid({
      minX: -48, maxX: 48, minZ: 196, maxZ: 292, stepXZ: 8, baseY: 2.2,
      yLevels: [3.4, 8.6, 15.8], borderFade: 12.0, passes: 2,
      isPointValid: isExteriorLightGridPoint,
      ...opts,
    }),
    applyTimePreset,
    setWeather,
    applyHighOptimization,
    setQualityPreset,
    setAdaptiveDRS,
    set120FpsMode,
    selectGarageCar,
    setCameraMode: (i) => {
      titleIntro.cancel();
      camIdx = i % CAMERA_MODES.length;
      if (CAMERA_MODES[camIdx].id === 'cine') cineDirector.resetSequence();
      taaPlugin.resetHistory();
      $('btnCamLabel').textContent = CAMERA_MODES[camIdx].label;
    },
    startRace: () => toggleRace(true),
    setDensity: (d) => { currentDensity = d; populateWorldProps(d); },
    teleportTo: (x, z, yaw = 0) => {
      titleIntro.cancel();
      car.x = x; car.z = z; car.y = getWorldSurface(x, z).y; car.yaw = yaw;
      car.vx = 0; car.vy = 0; car.vz = 0; car.yawRate = 0; car.speedKmh = 0;
      car.pitch = 0; car.roll = 0; car.suspPitch = 0; car.suspRoll = 0; car.suspSquat = 0;
      car.syncSceneEntities(engine.scene, carIds);
      orbitYawOff = 0;
      chaseCam.reset();
      chaseCam.update(0.016, car, engine, getWorldSurface, 0);
      roadFx.clear();
      roadProbes.updateFrame();
      csmPlugin.invalidate();
      taaPlugin.resetHistory();
    },
    driveDemo: (gas, steer, nitro, handbrake) => {
      touchCtrl.gas = !!gas; touchCtrl.left = steer > 0; touchCtrl.right = steer < 0;
      touchCtrl.nitro = !!nitro; touchCtrl.handbrake = !!handbrake;
    },
    getTelemetry: () => ({
      fps: engine.fps,
      cpuMs: engine.lastFrameCpuMs,
      stats: engine.getStats(),
      speedKmh: car.speedKmh,
      gear: car.gear,
      nitro: car.nitro,
      district: car.district,
      drifting: car.drifting,
      curbRumble: car.curbRumble,
      longG: car.longG,
      fov: engine.camera.fov,
      totalScore: car.totalScore,
      activeCar: garageCars[garageIdx].name,
      audioLoaded: Object.keys(racingAudio._buffers).length,
      assetKb: +(asset.byteLength / 1024).toFixed(1),
    }),
  };
}

main().catch((err) => {
  console.error(err);
  const sub = document.getElementById('loadingSub');
  if (sub) sub.textContent = `Ошибка запуска: ${err.message}`;
});
