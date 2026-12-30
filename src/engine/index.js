/**
 * Nano3D Public Game Engine API — Zero-WASM WebGPU-first 3D Engine.
 */
import { decodeN3D } from './format.js';
import { SceneSoA } from './scene-soa.js';
import { Camera } from './camera.js';
import { Input } from './input.js';
import { WebGPURenderer } from './renderer.js';

export { decodeN3D, SceneSoA, Camera, Input, WebGPURenderer };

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
    this._raf = 0;
    this._running = false;
    this._lastTime = 0;
    this._elapsed = 0;
    this.assets = [];
    this.plugins = [];
    this.fps = 0;
    this._fpsFrames = 0;
    this._fpsTimer = 0;
    this.lastFrameCpuMs = 0;
    this._initW = canvas?.width || 1280;
    this._initH = canvas?.height || 720;
    this._lockCss = null;
    this._pinnedCss = false;
  }

  async init() {
    this.renderer.onDeviceLost = (info) => {
      this.stop();
      for (const cb of this._lostCbs) cb(info);
    };
    await this.renderer.init();
    this.resize();
    return this;
  }

  _sub(arr, fn) {
    arr.push(fn);
    return () => { const i = arr.indexOf(fn); if (i >= 0) arr.splice(i, 1); };
  }
  onDeviceLost(fn) { return this._sub(this._lostCbs, fn); }

  /**
   * Attaches a tree-shakeable Modern Game Pack plugin (CSM, PostFX, Particles, Transparent, etc.).
   */
  async use(plugin) {
    if (plugin.init) await plugin.init(this);
    this.plugins.push(plugin);
    this.renderer.attachPlugin(plugin);
    return plugin;
  }

  resize(cssWidth, cssHeight) {
    const dpr = Math.min((typeof window !== 'undefined' && window.devicePixelRatio) || 1, 2);
    const rect = this.canvas.getBoundingClientRect?.() || { width: 0, height: 0 };
    if (this._lockCss && !this._pinnedCss && rect.width > 0 && Math.round(rect.width) !== this.renderer.width) this._lockCss = null;
    const cw = cssWidth || (this._lockCss ? this._lockCss[0] : rect.width) || this._initW;
    const ch = cssHeight || (this._lockCss ? this._lockCss[1] : rect.height) || this._initH;
    const w = Math.max(1, Math.round(cw * dpr));
    const h = Math.max(1, Math.round(ch * dpr));
    this.renderer.resize(w, h);
    if (cssWidth && this._pinnedCss && this.canvas.style) {
      this._lockCss = [cw, ch];
      this.canvas.style.width = `${cw}px`;
      this.canvas.style.height = `${ch}px`;
    } else if (!cssWidth && !this._lockCss && rect.width > 0) {
      const after = this.canvas.getBoundingClientRect?.();
      if (after && Math.round(after.width) === w && w !== Math.round(rect.width)) {
        this._lockCss = [rect.width, rect.height];
        if (this.canvas.style) {
          this.canvas.style.width = `${rect.width}px`;
          this.canvas.style.height = `${rect.height}px`;
          this._pinnedCss = true;
        }
      }
    }
    this.camera.aspect = w / h;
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

  addPointLight(position, color, intensity, radius) {
    return this.renderer.addPointLight(position, color, intensity, radius);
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
    const tick = (now) => {
      if (!this._running) return;
      const dt = Math.min(0.05, Math.max(0.0001, (now - this._lastTime) * 0.001));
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
