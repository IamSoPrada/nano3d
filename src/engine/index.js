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
  }

  async init() {
    await this.renderer.init();
    this.resize();
    return this;
  }

  /**
   * Attaches a tree-shakeable Modern Game Pack plugin (CSM, PostFX, Particles, Transparent, etc.).
   */
  async use(plugin) {
    if (plugin.init) await plugin.init(this);
    this.plugins.push(plugin);
    this.renderer.attachPlugin(plugin);
    return plugin;
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round((rect.width || this.canvas.width || 1280) * dpr));
    const h = Math.max(1, Math.round((rect.height || this.canvas.height || 720) * dpr));
    this.renderer.resize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateMatrices();
  }

  /**
   * Loads a compiled .n3d asset URL or ArrayBuffer directly into the GPU Mega-Buffer & texture_2d_array.
   */
  async loadAsset(urlOrBuffer) {
    let ab;
    if (typeof urlOrBuffer === 'string') {
      const resp = await fetch(urlOrBuffer);
      if (!resp.ok) throw new Error(`Failed to fetch ${urlOrBuffer}: ${resp.status}`);
      ab = await resp.arrayBuffer();
    } else {
      ab = urlOrBuffer;
    }
    const decoded = await decodeN3D(ab);

    // Upload all AVIF/WebP textures in parallel via browser-native createImageBitmap
    const texLayerMap = await Promise.all(decoded.textures.map((t) => this.renderer.uploadTextureBlob(t)));
    const materialIds = decoded.materials.map((m) => this.renderer.addMaterial(m, texLayerMap));
    const meshIds = decoded.meshes.map((m) => this.renderer.registerMesh(m, materialIds));
    const meshByName = {};
    decoded.meshes.forEach((m, i) => { meshByName[m.name] = meshIds[i]; });

    const handle = {
      byteLength: ab.byteLength,
      meshIds,
      meshByName,
      materialIds,
      texLayers: texLayerMap,
      skins: decoded.skins,
      animations: decoded.animations,
      nodes: decoded.nodes,
      meshes: decoded.meshes,
    };
    this.assets.push(handle);
    return handle;
  }

  spawn(meshId, opts = {}) {
    return this.scene.spawn(meshId, opts);
  }

  spawnAssetNodes(asset, rootOffset = [0, 0, 0]) {
    const ids = [];
    for (const nd of asset.nodes) {
      if (nd.meshIdx < 0) continue;
      const skin = nd.skinIdx >= 0 ? asset.skins[nd.skinIdx] : null;
      const anim = skin && asset.animations.length > 0 ? asset.animations[0] : null;
      const id = this.scene.spawn(asset.meshIds[nd.meshIdx], {
        position: [nd.pos[0] + rootOffset[0], nd.pos[1] + rootOffset[1], nd.pos[2] + rootOffset[2]],
        rotation: nd.rot,
        scale: nd.scale,
        skin,
        animation: anim,
      });
      ids.push(id);
    }
    return ids;
  }

  addPointLight(position, color, intensity, radius) {
    return this.renderer.addPointLight(position, color, intensity, radius);
  }

  onUpdate(fn) {
    this._updateCbs.push(fn);
    return () => {
      const i = this._updateCbs.indexOf(fn);
      if (i >= 0) this._updateCbs.splice(i, 1);
    };
  }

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
    for (let i = 0; i < this._updateCbs.length; i++) this._updateCbs[i](dt, this._elapsed);
    this.scene.stepAnimations(dt);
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
