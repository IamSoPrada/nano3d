/**
 * Nano3D Public Game Engine API — Zero-WASM WebGPU-first 3D Engine.
 */
import { decodeN3D } from './format.js';
import { SceneSoA } from './scene-soa.js';
import { Camera } from './camera.js';
import { Input } from './input.js';
import { WebGPURenderer } from './renderer.js';

export { decodeN3D, SceneSoA, Camera, Input, WebGPURenderer };

/**
 * Canvas property with the CSS size the canvas has without page styles and the buffer size an engine gave it last.
 * Kept on the canvas, so later engines see it, including those of another copy of this module.
 */
const SIZE = Symbol.for('nano3d.size');

export class Nano3D {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.scene = new SceneSoA(opts.maxEntities ?? 16384, opts.maxBones ?? 32768);
    this.camera = new Camera(opts.camera || {});
    this.input = opts.enableInput !== false ? new Input(canvas) : null;
    this.renderer = new WebGPURenderer(canvas, opts);
    this._updateCbs = [];
    this._postAnimCbs = [];
    this._lostCbs = [];
    this._hzCbs = [];
    this._raf = 0;
    this._running = false;
    this._lastTime = 0;
    this._elapsed = 0;
    this.maxFps = opts.maxFps ?? 60;
    this.maxCanvasPixels = opts.maxCanvasPixels ?? 0;
    this.displayHz = 0;
    this._rafSamples = [];
    this.assets = [];
    this.plugins = [];
    this.fps = 0;
    this._fpsFrames = 0;
    this._fpsTimer = 0;
    this.lastFrameCpuMs = 0;
  }

  async init() {
    this.renderer.onDeviceLost = (info) => {
      this.stop();
      for (const cb of this._lostCbs) cb(info);
    };
    this._naturalSize(); // before the renderer changes the buffer size
    await this.renderer.init();
    this.resize();
    return this;
  }

  _sub(arr, fn) {
    arr.push(fn);
    return () => { const i = arr.indexOf(fn); if (i >= 0) arr.splice(i, 1); };
  }
  onDeviceLost(fn) { return this._sub(this._lostCbs, fn); }
  onDisplayHz(fn) { return this._sub(this._hzCbs, fn); }

  /**
   * Attaches a tree-shakeable Modern Game Pack plugin (CSM, PostFX, Particles, Transparent, etc.).
   */
  async use(plugin) {
    if (plugin.init) await plugin.init(this);
    this.plugins.push(plugin);
    this.renderer.attachPlugin(plugin);
    return plugin;
  }

  /** A buffer size that no engine has set comes from the page and is the new natural size. */
  _naturalSize() {
    const c = this.canvas, n = c[SIZE], isBuffer = (o) => c.width === o.width && c.height === o.height;
    return n && (isBuffer(this.renderer) || isBuffer(n)) ? n : (c[SIZE] = { css: [c.width || 1280, c.height || 720], ratio: n?.ratio });
  }

  /**
   * Matches the drawing buffer to the canvas's CSS size × devicePixelRatio. Call it after any layout or style change.
   * A canvas without CSS size is laid out at its buffer size and would grow on every call, so its natural size is
   * declared with inline `contain-intrinsic-size`. That only replaces the buffer size in layout: page CSS still wins.
   */
  resize(cssWidth, cssHeight) {
    const c = this.canvas, st = c.style, r = this.renderer, n = this._naturalSize();
    const dpr = Math.min((typeof window !== 'undefined' && window.devicePixelRatio) || 1, 2);
    n.css = [cssWidth || n.css[0], cssHeight || n.css[1]];
    if (st) {
      if (st.aspectRatio === n.ratio) st.aspectRatio = '';
      st.contain = 'size';
      st.containIntrinsicSize = `${n.css[0]}px ${n.css[1]}px`;
      n.ratio = null;
      if (getComputedStyle(c).aspectRatio.startsWith('auto')) {
        st.aspectRatio = n.css.join(' / ');
        n.ratio = st.aspectRatio;
      }
    }
    const rect = c.getBoundingClientRect?.();
    const size = (css, shown, natural) => Math.max(1, Math.round((css || shown || natural) * dpr));
    let bw = size(cssWidth, rect?.width, n.css[0]);
    let bh = size(cssHeight, rect?.height, n.css[1]);
    if (this.maxCanvasPixels > 0 && bw * bh > this.maxCanvasPixels) {
      const k = Math.sqrt(this.maxCanvasPixels / (bw * bh));
      bw = Math.max(1, Math.round(bw * k));
      bh = Math.max(1, Math.round(bh * k));
    }
    r.resize(bw, bh);
    n.width = r.width;
    n.height = r.height;
    this.camera.aspect = r.width / r.height;
    this.camera.updateMatrices();
  }

  /**
   * Loads a compiled .n3d asset URL or ArrayBuffer directly into the GPU Mega-Buffer & texture_2d_array.
   */
  async loadAsset(urlOrBuffer) {
    const ab = typeof urlOrBuffer === 'string'
      ? await fetch(urlOrBuffer).then((r) => { if (!r.ok) throw Error(`HTTP ${r.status}`); return r.arrayBuffer(); })
      : urlOrBuffer;
    const { textures, materials, meshes, skins, animations, nodes } = await decodeN3D(ab);
    const settled = await Promise.allSettled(textures.map((t) => this.renderer.uploadTextureBlob(t)));
    const failed = settled.find((s) => s.status === 'rejected');
    if (failed) {
      for (const s of settled) if (s.status === 'fulfilled') this.renderer._freeTexLayer(s.value);
      throw failed.reason;
    }
    const texLayers = settled.map((s) => s.value);
    const materialIds = [];
    try {
      for (const m of materials) materialIds.push(this.renderer.addMaterial(m, texLayers));
    } catch (err) {
      for (const mId of materialIds) this.renderer._freeMats.push(mId);
      for (const l of texLayers) this.renderer._freeTexLayer(l);
      throw err;
    }
    const meshIds = meshes.map((m) => this.renderer.registerMesh(m, materialIds));
    const meshByName = Object.fromEntries(meshes.map((m, i) => [m.name, meshIds[i]]));
    const handle = { byteLength: ab.byteLength, meshIds, meshByName, materialIds, texLayers, skins, animations, nodes, meshes };
    this.assets.push(handle);
    return handle;
  }

  unloadAsset(asset) {
    const idx = this.assets.indexOf(asset);
    if (idx < 0) return false;
    this.assets.splice(idx, 1);
    const deadMeshes = new Set(asset.meshIds);
    for (let s = 0; s < this.scene.count; s++) {
      const h = this.scene.handleAt(s);
      if (h >= 0 && deadMeshes.has(this.scene.meshId[s])) this.scene.despawn(h);
    }
    this.renderer.unloadAsset(asset);
    return true;
  }

  spawn(meshId, opts = {}) {
    return this.scene.spawn(meshId, opts);
  }

  spawnAssetNodes(asset, rootOffset = [0, 0, 0]) {
    return this.scene._spawnNodes(asset, rootOffset);
  }

  addPointLight(position, color, intensity, radius, spot) {
    return this.renderer.addPointLight(position, color, intensity, radius, spot);
  }
  removePointLight(index) { return this.renderer.removePointLight(index); }
  clearPointLights() { this.renderer.clearPointLights(); }

  onUpdate(fn) { return this._sub(this._updateCbs, fn); }
  onPostAnimate(fn) { return this._sub(this._postAnimCbs, fn); }

  step(dt) {
    const t0 = performance.now();
    if (this.input) {
      const { dx, dy, panX, panY, wheel } = this.input.consumeDelta();
      if (dx || dy) this.camera.orbit(dx, dy);
      if (panX || panY) this.camera.pan(panX, panY);
      if (wheel) this.camera.zoom(wheel);
      this.camera.moveWASD(this.input, dt);
    }
    this._elapsed += dt;
    const run = (a) => { for (let i = 0; i < a.length; i++) a[i](dt, this._elapsed); };
    run(this._updateCbs);
    this.scene.stepAnimations(dt);
    if (this._postAnimCbs.length) {
      run(this._postAnimCbs);
      for (const r of this.scene.skinnedRigs) if (r.dirty) this.scene.evaluateRig(r);
    }
    this.camera.updateMatrices();
    this.renderer.render(this.scene, this.camera, this._elapsed, dt);
    this.lastFrameCpuMs = performance.now() - t0;
  }

  start() {
    if (this._running) return;
    this._running = true;
    this._lastTime = performance.now();
    let prevRaf = this._lastTime;
    const samples = this._rafSamples || (this._rafSamples = []);
    const tick = (now) => {
      if (!this._running) return;
      const rawMs = now - prevRaf;
      prevRaf = now;
      if (rawMs > 2.5 && rawMs < 40) {
        samples.push(rawMs);
        if (samples.length > 20) samples.shift();
        if (samples.length >= 16) {
          const med = samples.slice().sort((a, b) => a - b)[samples.length >> 1];
          const hz = Math.round(1000 / med);
          if (Math.abs(hz - this.displayHz) >= 4) {
            this.displayHz = hz;
            if (this._hzCbs) for (const cb of this._hzCbs) cb(hz);
          }
        }
      }
      const elapsedMs = now - this._lastTime;
      if (this.maxFps > 0 && elapsedMs < (1000 / this.maxFps) * 0.80) {
        this._raf = requestAnimationFrame(tick);
        return;
      }
      const dt = Math.min(0.05, Math.max(0.0001, elapsedMs * 0.001));
      this._lastTime = now;
      this.step(dt);
      this._fpsFrames++;
      this._fpsTimer += dt;
      if (this._fpsTimer >= 0.4) {
        this.fps = this._fpsFrames / this._fpsTimer;
        this._fpsFrames = 0;
        this._fpsTimer = 0;
      }
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }

  stop() {
    this._running = false;
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = 0;
  }

  getStats() {
    return {
      fps: this.fps,
      cpuFrameMs: this.lastFrameCpuMs,
      ...this.renderer.stats,
      entities: this.scene.count,
      bones: this.scene.boneCursor,
    };
  }

  dispose() {
    this.stop();
    for (const p of this.plugins) p.dispose?.();
    this.input?.dispose();
    this.renderer.dispose();
  }
}

export async function createEngine(canvas, opts = {}) {
  const engine = new Nano3D(canvas, opts);
  return engine.init();
}
