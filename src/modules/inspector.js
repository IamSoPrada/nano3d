/**
 * Nano3D DevTools Module: Built-In Live GPU Profiler & Scene Inspector (`nano3d/inspector`).
 *
 * Tree-shakeable dev-only plugin (0 bytes in production builds when guarded by `if (DEV)`):
 * - Real hardware WebGPU per-pass `timestamp-query` profiling (`Cull`, `CSM Shadows`, `VisBuffer`,
 *   `Hi-Z`, `PBR Resolve`, `Impostors`, `OIT`, `Particles`, `Real-Time GI`, `PostFX`) via transparent
 *   CommandEncoder instrumentation (+0 bytes added to Core!).
 * - Exact GPU VRAM accounting (Compressed Textures, Mega-Buffer, Framebuffers, Instances/Bones).
 * - Live Lighting, LOD, DRS, GI, & PostFX sliders with 1-click JS config copy.
 * - Live Entity Picker (`Alt+Click`) & Transform inspector straight on `SceneSoA`.
 * - Toggle anytime with `F1` (or `inspector.toggle()`).
 */

const PASS_COLORS = {
  'GPU Cull': '#38bdf8',
  'CSM Shadows': '#f59e0b',
  'VisBuffer': '#22c55e',
  'Hi-Z Pyramid': '#14b8a6',
  'PBR Resolve': '#60a5fa',
  'Blended Draws': '#facc15',
  'Impostors': '#e879f9',
  'OIT Transparent': '#2dd4bf',
  'GPU Particles': '#fb923c',
  'Real-Time GI': '#a78bfa',
  'PostFX': '#f472b6',
  'Other': '#94a3b8',
};

const STYLES = `
.n3i-panel{position:fixed;right:14px;bottom:14px;z-index:9999;width:min(390px,calc(100vw - 28px));max-height:min(76vh,640px);display:flex;flex-direction:column;background:#121722;color:#f1f5f9;border:1px solid rgba(148,163,184,.28);border-radius:16px;box-shadow:0 20px 50px rgba(0,0,0,.55);font:13px/18px "Google Sans",system-ui,-apple-system,sans-serif;overflow:hidden}
.n3i-panel[hidden]{display:none!important}
.n3i-head{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 14px;background:#182030;border-bottom:1px solid rgba(148,163,184,.18)}
.n3i-title{font-weight:700;font-size:13px;display:flex;align-items:center;gap:8px}
.n3i-pill{font:600 11px/16px "Roboto Mono",monospace;padding:2px 7px;border-radius:999px;background:rgba(56,189,248,.16);color:#7dd3fc}
.n3i-tabs{display:flex;gap:4px;padding:8px 12px 0;background:#121722;border-bottom:1px solid rgba(148,163,184,.15)}
.n3i-tab{appearance:none;border:0;background:transparent;color:#94a3b8;font:600 12px/18px inherit;padding:6px 10px 8px;border-bottom:2px solid transparent;cursor:pointer}
.n3i-tab[aria-selected="true"]{color:#f8fafc;border-bottom-color:#38bdf8}
.n3i-body{padding:12px 14px;overflow:auto;display:flex;flex-direction:column;gap:10px}
.n3i-sec{display:flex;flex-direction:column;gap:7px}
.n3i-sec-h{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:#94a3b8;display:flex;justify-content:space-between}
.n3i-bar-row{display:grid;grid-template-columns:118px minmax(0,1fr) 54px;align-items:center;gap:8px;font-size:12px}
.n3i-bar-track{height:8px;background:#1e293b;border-radius:999px;overflow:hidden}
.n3i-bar-fill{height:100%;border-radius:999px;transition:width 120ms linear}
.n3i-mono{font-family:"Roboto Mono",monospace;font-variant-numeric:tabular-nums;text-align:right}
.n3i-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
.n3i-kv{background:#182030;border:1px solid rgba(148,163,184,.14);border-radius:10px;padding:7px 9px;display:flex;flex-direction:column;gap:2px}
.n3i-k{font-size:11px;color:#94a3b8}
.n3i-v{font:600 13px/18px "Roboto Mono",monospace;color:#f8fafc}
.n3i-ctrl{display:grid;grid-template-columns:126px minmax(0,1fr) 46px;align-items:center;gap:8px;font-size:12px}
.n3i-ctrl input[type="range"]{width:100%;accent-color:#38bdf8;margin:0}
.n3i-btn{appearance:none;border:1px solid rgba(148,163,184,.28);background:#1e293b;color:#f8fafc;font:600 12px/16px inherit;padding:6px 10px;border-radius:8px;cursor:pointer}
.n3i-btn:hover{background:#293548}
.n3i-btn-pri{background:#0284c7;border-color:transparent;color:#fff}
.n3i-btn-pri:hover{background:#0369a1}
.n3i-row{display:flex;align-items:center;justify-content:space-between;gap:8px}
.n3i-note{font-size:11px;color:#94a3b8}
`;

export class InspectorPlugin {
  constructor(opts = {}) {
    this.open = !!opts.open;
    this.hotkey = opts.hotkey ?? 'F1';
    this.sampleEvery = opts.sampleEvery ?? 15;
    this.passTimings = {};
    this.totalProfiledGpuMs = 0;
    this.vramBreakdown = {};
    this.selectedEntity = 0;
    this._tab = 'gpu';
    this._frame = 0;
    this._armNext = false;
    this._reading = false;
    this._activePasses = null;
    this._pipeNames = new WeakMap();
    this._uiTimer = 0;
  }

  async init(engine) {
    this.engine = engine;
    this.r = engine.renderer;
    const d = this.r.device;
    this._hasTs = d.features.has('timestamp-query');

    if (this._hasTs) {
      this._maxPasses = 32;
      this._qs = d.createQuerySet({ type: 'timestamp', count: this._maxPasses * 2 });
      this._resolveBuf = d.createBuffer({
        size: this._maxPasses * 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this._readBuf = d.createBuffer({
        size: this._maxPasses * 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      this._installEncoderHook(d);
    }

    if (typeof document !== 'undefined') {
      this._mountUI();
      this._bindEvents();
      this._uiTimer = setInterval(() => { if (this.open) this._refreshUI(); }, 300);
    }
  }

  _indexPipelines() {
    const r = this.r;
    const map = this._pipeNames;
    const tag = (p, name) => { if (p) map.set(p, name); };
    for (const pl of r.plugins) {
      if (pl.albedoAtlas) {
        tag(pl.pCull, 'Impostors'); tag(pl.pDrawSdr, 'Impostors'); tag(pl.pDrawHdr, 'Impostors');
      } else if (pl.accumTex) {
        tag(pl.pCull, 'OIT Transparent'); tag(pl.pDraw, 'OIT Transparent');
        tag(pl.pCompSdr, 'OIT Transparent'); tag(pl.pCompHdr, 'OIT Transparent');
      } else if (pl.particleBuf) {
        tag(pl.pSim, 'GPU Particles'); tag(pl.pDrawSdr, 'GPU Particles'); tag(pl.pDrawHdr, 'GPU Particles');
      } else if (pl.giRaw || pl.giUbo) {
        tag(pl.pTrace, 'Real-Time GI'); tag(pl.pDenoise, 'Real-Time GI');
        tag(pl.pApplySdr, 'Real-Time GI'); tag(pl.pApplyHdr, 'Real-Time GI');
      } else if (pl.postUbo) {
        tag(pl.pAO, 'PostFX'); tag(pl.pBlur, 'PostFX'); tag(pl.pDown, 'PostFX');
        tag(pl.pUp, 'PostFX'); tag(pl.pComp, 'PostFX');
      }
    }
  }

  _installEncoderHook(device) {
    this._origCreateEnc = device.createCommandEncoder.bind(device);
    this._origSubmit = device.queue.submit.bind(device.queue);
    const self = this;

    device.createCommandEncoder = function profiledEncoder(desc) {
      const enc = self._origCreateEnc(desc);
      if (!self._armNext || self._reading) return enc;
      self._armNext = false;
      self._indexPipelines();

      const passes = [];
      let slot = 0;
      let coreComputeIdx = 0;
      let sawResolve = false;

      const wrapPass = (pass, slotIdx, defaultName) => {
        const entry = { slot: slotIdx, name: defaultName };
        passes.push(entry);
        const origSetPipe = pass.setPipeline.bind(pass);
        pass.setPipeline = (pipe) => {
          const matched = self._pipeNames.get(pipe);
          // The renderer merges passes over the same targets: opaque plugins count as resolve, mixed blended draws get one name
          if (matched && entry.name !== 'PBR Resolve') {
            entry.name = entry.tagged && entry.name !== matched ? 'Blended Draws' : matched;
            entry.tagged = true;
          }
          return origSetPipe(pipe);
        };
        return pass;
      };

      const origComp = enc.beginComputePass.bind(enc);
      enc.beginComputePass = (d0) => {
        if ((!d0 || !d0.timestampWrites) && slot < self._maxPasses) {
          const s = slot++;
          const d1 = { ...(d0 || {}), timestampWrites: { querySet: self._qs, beginningOfPassWriteIndex: s * 2, endOfPassWriteIndex: s * 2 + 1 } };
          // Structural core compute order: 0=Cull P1+Sh, 1=Hi-Z 1, 2=Cull P2, 3=Hi-Z 2
          const def = !sawResolve && coreComputeIdx < 4 ? (coreComputeIdx === 0 || coreComputeIdx === 2 ? 'GPU Cull' : 'Hi-Z Pyramid') : 'Other';
          if (!sawResolve) coreComputeIdx++;
          return wrapPass(origComp(d1), s, def);
        }
        return origComp(d0);
      };

      const origRend = enc.beginRenderPass.bind(enc);
      enc.beginRenderPass = (d0) => {
        if (d0 && !d0.timestampWrites && slot < self._maxPasses) {
          const s = slot++;
          const d1 = { ...d0, timestampWrites: { querySet: self._qs, beginningOfPassWriteIndex: s * 2, endOfPassWriteIndex: s * 2 + 1 } };
          let def = 'Other';
          const cLen = d0.colorAttachments?.length || 0;
          if (!sawResolve) {
            if (cLen === 0) def = 'CSM Shadows';
            // Only the resolve clears color over an existing depth. No private pipeline names here: this file is its own bundle
            else if (d0.colorAttachments[0].loadOp === 'clear' && d0.depthStencilAttachment?.depthLoadOp === 'load') {
              def = 'PBR Resolve'; sawResolve = true;
            } else def = 'VisBuffer';
          }
          return wrapPass(origRend(d1), s, def);
        }
        return origRend(d0);
      };

      const origFinish = enc.finish.bind(enc);
      enc.finish = (d0) => {
        if (passes.length > 0) {
          enc.resolveQuerySet(self._qs, 0, passes.length * 2, self._resolveBuf, 0);
          enc.copyBufferToBuffer(self._resolveBuf, 0, self._readBuf, 0, passes.length * 16);
          self._pendingPasses = passes;
        }
        return origFinish(d0);
      };
      return enc;
    };

    device.queue.submit = function profiledSubmit(cmds) {
      const res = self._origSubmit(cmds);
      if (self._pendingPasses && !self._reading) {
        const passes = self._pendingPasses;
        self._pendingPasses = null;
        self._reading = true;
        self._readBuf.mapAsync(GPUMapMode.READ).then(() => {
          const ts = new BigInt64Array(self._readBuf.getMappedRange().slice(0, passes.length * 16));
          self._readBuf.unmap();
          const sums = {};
          let total = 0;
          for (const p of passes) {
            const dtNs = Number(ts[p.slot * 2 + 1] - ts[p.slot * 2]);
            const ms = Math.max(0, dtNs / 1e6);
            sums[p.name] = (sums[p.name] || 0) + ms;
            total += ms;
          }
          // Exponential smoothing for readable steady telemetry
          for (const [k, v] of Object.entries(sums)) {
            self.passTimings[k] = self.passTimings[k] !== undefined ? +(self.passTimings[k] * 0.65 + v * 0.35).toFixed(3) : +v.toFixed(3);
          }
          self.totalProfiledGpuMs = +(self.totalProfiledGpuMs > 0 ? self.totalProfiledGpuMs * 0.65 + total * 0.35 : total).toFixed(2);
          self._reading = false;
        }).catch(() => { self._reading = false; });
      }
      return res;
    };
  }

  onBeforeRender() {
    this._frame++;
    // Zero GPU overhead while Inspector is closed; profile on offset frames (mod 15 === 7) when open!
    if (this.open && this._hasTs && !this._reading && (this._frame % this.sampleEvery === 7)) {
      this._armNext = true;
    }
  }

  computeVramBreakdown() {
    const r = this.r;
    const mb = (b) => +(b / 1048576).toFixed(2);
    const geomB = (r.megaPhysBuf?.size || 0) + (r.megaCornerBuf?.size || 0) + (r.megaIndexBuf?.size || 0) +
      (r.clusterBuf?.size || 0) + (r.boneBoundBuf?.size || 0) + (r.meshMetaBuf?.size || 0);
    const sceneB = (r.instanceBuf?.size || 0) + (r.boneBuf?.size || 0) +
      (r.candQueueBuf?.size || 0) + (r.visAndOccBuf?.size || 0) + (r.shadowQueueBuf?.size || 0);
    const px = (r.renderW || 1) * (r.renderH || 1);
    let fbB = px * (4 + 4 + 8) + (r.hizW * r.hizH * 4 * 1.34); // depth32 + vis32 + hdr64 + hiz
    const shDim = r.shadowTex?.width || 2048;
    const shLayers = r.shadowTex?.depthOrArrayLayers || 1;
    fbB += shDim * shDim * (r.shadowTex?.format === 'depth16unorm' ? 2 : 4) * shLayers;
    let plugB = 0;
    for (const pl of r.plugins) {
      if (pl.albedoAtlas) plugB += pl.atlasSize * pl.atlasSize * 4 * 2 * pl.maxSlots;
      if (pl.accumTex) plugB += px * (8 + 1);
      if (pl.particleBuf) plugB += pl.particleBuf.size + (pl.aliveBuf?.size || 0);
      if (pl.giRaw) plugB += (pl.giW * pl.giH * 8) * 4;
      if (pl.aoTex) plugB += (pl.aoW * pl.aoH * 4) * 2 + (pl.aoW * pl.aoH * 8 * 2.66);
    }
    const texMB = r.stats.vramTexturesMB || 0;
    const totalMB = +(texMB + mb(geomB + sceneB + fbB + plugB)).toFixed(2);
    this.vramBreakdown = {
      texturesMB: texMB,
      texturesUsedMB: r.stats.vramTexturesUsedMB || 0,
      savedTexMB: r.stats.vramSavedMB || 0,
      geometryMB: mb(geomB),
      sceneQueuesMB: mb(sceneB),
      framebuffersMB: mb(fbB + plugB),
      totalMB,
    };
    return this.vramBreakdown;
  }

  getReport() {
    return {
      open: this.open,
      hasTimestampQuery: this._hasTs,
      totalProfiledGpuMs: this.totalProfiledGpuMs,
      passTimings: { ...this.passTimings },
      vram: this.computeVramBreakdown(),
      selectedEntity: this.selectedEntity,
    };
  }

  toggle(force) {
    this.open = force !== undefined ? !!force : !this.open;
    if (this.open && this._hasTs && !this._reading) this._armNext = true;
    if (this._panel) {
      this._panel.hidden = !this.open;
      if (this.open) this._refreshUI();
    }
    return this.open;
  }

  _findPlugin(pred) { return this.r.plugins.find(pred) || null; }

  _mountUI() {
    if (!document.getElementById('n3i-styles')) {
      const st = document.createElement('style');
      st.id = 'n3i-styles';
      st.textContent = STYLES;
      document.head.appendChild(st);
    }
    const el = document.createElement('aside');
    el.className = 'n3i-panel';
    el.setAttribute('aria-label', 'Nano3D GPU Profiler & Scene Inspector');
    el.hidden = !this.open;
    el.innerHTML = `
      <div class="n3i-head">
        <div class="n3i-title">Nano3D DevTools <span class="n3i-pill" id="n3iTotal">—</span></div>
        <button type="button" class="n3i-btn" id="n3iClose">Close (F1)</button>
      </div>
      <div class="n3i-tabs" role="tablist">
        <button type="button" class="n3i-tab" role="tab" data-tab="gpu" aria-selected="true">GPU Profiler</button>
        <button type="button" class="n3i-tab" role="tab" data-tab="fx" aria-selected="false">Lighting &amp; FX</button>
        <button type="button" class="n3i-tab" role="tab" data-tab="scene" aria-selected="false">Scene</button>
      </div>
      <div class="n3i-body" id="n3iBody"></div>
    `;
    document.body.appendChild(el);
    this._panel = el;
    this._body = el.querySelector('#n3iBody');
    this._totalEl = el.querySelector('#n3iTotal');
    el.querySelector('#n3iClose').addEventListener('click', () => this.toggle(false));
    el.querySelectorAll('[data-tab]').forEach((b) => b.addEventListener('click', () => {
      this._tab = b.dataset.tab;
      el.querySelectorAll('[data-tab]').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
      this._renderTab();
    }));
    this._renderTab();
  }

  _bindEvents() {
    this._onKey = (e) => {
      if (e.key === this.hotkey) { e.preventDefault(); this.toggle(); }
      else if (e.key === 'Escape' && this.open) { this.toggle(false); }
    };
    this._onPick = (e) => {
      if (!e.altKey || !this.open) return;
      const rect = this.r.canvas.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = 1 - ((e.clientY - rect.top) / rect.height) * 2;
      const hit = this._pickEntityRay(nx, ny);
      if (hit >= 0) {
        this.selectedEntity = hit;
        if (this._tab === 'scene') this._renderTab();
      }
    };
    window.addEventListener('keydown', this._onKey);
    this.r.canvas.addEventListener('pointerdown', this._onPick);
  }

  _pickEntityRay(nx, ny) {
    const cam = this.engine.camera;
    const inv = cam.invViewProj;
    const unproj = (z) => {
      const x = inv[0] * nx + inv[4] * ny + inv[8] * z + inv[12];
      const y = inv[1] * nx + inv[5] * ny + inv[9] * z + inv[13];
      const w = inv[3] * nx + inv[7] * ny + inv[11] * z + inv[15];
      const zz = inv[2] * nx + inv[6] * ny + inv[10] * z + inv[14];
      return [x / w, y / w, zz / w];
    };
    const p0 = unproj(1.0), p1 = unproj(0.01);
    let dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
    const dl = Math.hypot(dx, dy, dz) || 1;
    dx /= dl; dy /= dl; dz /= dl;

    const meshBounds = new Map();
    for (const a of this.engine.assets) {
      for (let k = 0; k < a.meshIds.length; k++) {
        const m = a.meshes[k];
        const mn = m.bboxMin, mx = m.bboxMax;
        meshBounds.set(a.meshIds[k], {
          center: [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5],
          radius: Math.hypot(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]) * 0.5,
        });
      }
    }
    const sc = this.engine.scene;
    let bestId = -1, bestT = 250;
    const lim = Math.min(sc.count, 5000);
    for (let i = 0; i < lim; i++) {
      if ((sc.flags[i] & 1) === 0) continue;
      const mi = meshBounds.get(sc.meshId[i]);
      if (!mi || mi.radius > 40) continue; // skip arena floor
      const cx = sc.px[i] + mi.center[0] * sc.sx[i];
      const cy = sc.py[i] + mi.center[1] * sc.sy[i];
      const cz = sc.pz[i] + mi.center[2] * sc.sz[i];
      const rad = mi.radius * Math.max(sc.sx[i], sc.sy[i], sc.sz[i]);
      const ox = cx - p0[0], oy = cy - p0[1], oz = cz - p0[2];
      const proj = ox * dx + oy * dy + oz * dz;
      if (proj < 0 || proj > bestT) continue;
      const d2 = ox * ox + oy * oy + oz * oz - proj * proj;
      if (d2 <= rad * rad) { bestT = proj; bestId = i; }
    }
    return bestId;
  }

  _exportConfigSnippet() {
    const r = this.r;
    const gi = this._findPlugin((p) => p.giUbo);
    const fx = this._findPlugin((p) => p.postUbo);
    return [
      `engine.renderer.sunDir.set([${r.sunDir[0].toFixed(2)}, ${r.sunDir[1].toFixed(2)}, ${r.sunDir[2].toFixed(2)}]);`,
      `engine.renderer.sunIntensity = ${r.sunIntensity.toFixed(2)};`,
      `engine.renderer.ambientIntensity = ${r.ambientIntensity.toFixed(2)};`,
      `engine.renderer.lodErrorPx = ${r.lodErrorPx.toFixed(1)};`,
      `engine.renderer.setRenderScale(${r.renderScale.toFixed(2)});`,
      gi ? `await engine.use(new GIPlugin({ enabled: ${gi.enabled}, intensity: ${gi.intensity.toFixed(2)}, radius: ${gi.radius.toFixed(1)}, multiBounce: ${gi.multiBounce.toFixed(2)} }));` : '',
      fx ? `await engine.use(new PostFXPlugin({ exposure: ${fx.exposure.toFixed(2)}, bloomIntensity: ${fx.bloomIntensity.toFixed(2)}, aoPower: ${fx.aoPower.toFixed(2)}, tonemap: '${fx.tonemap ? 'aces' : 'agx'}', fxaa: ${fx.fxaa} }));` : '',
    ].filter(Boolean).join('\n');
  }

  _renderTab() {
    if (!this._body) return;
    if (this._tab === 'gpu') {
      this._body.innerHTML = `<div class="n3i-sec" id="n3iGpuBars"></div><div class="n3i-sec" id="n3iVram"></div>`;
      this._refreshUI();
      return;
    }
    if (this._tab === 'fx') {
      const r = this.r;
      const gi = this._findPlugin((p) => p.giUbo);
      const fx = this._findPlugin((p) => p.postUbo);
      const sl = (id, label, min, max, step, val) => `
        <label class="n3i-ctrl"><span>${label}</span><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}" /><span class="n3i-mono" id="${id}_v">${Number(val).toFixed(2)}</span></label>`;
      this._body.innerHTML = `
        <div class="n3i-sec">
          <div class="n3i-sec-h"><span>Lighting &amp; Renderer</span></div>
          ${sl('n3iSunInt', 'Sun Intensity', 0.2, 6.0, 0.1, r.sunIntensity)}
          ${sl('n3iSunY', 'Sun Elevation', 0.15, 1.8, 0.05, r.sunDir[1])}
          ${sl('n3iAmb', 'Ambient Light', 0.1, 2.0, 0.05, r.ambientIntensity)}
          ${sl('n3iLod', 'LOD Error (px)', 0.5, 8.0, 0.2, r.lodErrorPx)}
          ${sl('n3iDrs', 'Render Scale', 0.5, 1.0, 0.05, r.renderScale)}
        </div>
        ${gi ? `<div class="n3i-sec">
          <div class="n3i-sec-h"><span>Real-Time GI</span></div>
          ${sl('n3iGiInt', 'GI Intensity', 0, 2.5, 0.05, gi.intensity)}
          ${sl('n3iGiRad', 'GI Radius (m)', 3, 24, 0.5, gi.radius)}
          ${sl('n3iGiMb', 'Multi-Bounce', 0, 0.9, 0.05, gi.multiBounce)}
        </div>` : ''}
        ${fx ? `<div class="n3i-sec">
          <div class="n3i-sec-h"><span>PostFX (AgX / Bloom / GTAO)</span></div>
          ${sl('n3iExp', 'Exposure', 0.4, 2.0, 0.05, fx.exposure)}
          ${sl('n3iBlm', 'HDR Bloom', 0, 1.2, 0.04, fx.bloomIntensity)}
          ${sl('n3iAo', 'GTAO Power', 0, 2.5, 0.05, fx.aoPower)}
        </div>` : ''}
        <div class="n3i-row">
          <button type="button" class="n3i-btn n3i-btn-pri" id="n3iCopyCfg">Copy Config Snippet</button>
          <span class="n3i-note" id="n3iCopyMsg"></span>
        </div>
      `;
      const bind = (id, fn) => {
        const inp = this._body.querySelector(`#${id}`);
        const val = this._body.querySelector(`#${id}_v`);
        inp?.addEventListener('input', () => { const v = Number(inp.value); val.textContent = v.toFixed(2); fn(v); });
      };
      bind('n3iSunInt', (v) => { r.sunIntensity = v; });
      bind('n3iSunY', (v) => { r.sunDir[1] = v; });
      bind('n3iAmb', (v) => { r.ambientIntensity = v; });
      bind('n3iLod', (v) => { r.lodErrorPx = v; });
      bind('n3iDrs', (v) => { r.setRenderScale(v); });
      if (gi) {
        bind('n3iGiInt', (v) => { gi.intensity = v; });
        bind('n3iGiRad', (v) => { gi.radius = v; });
        bind('n3iGiMb', (v) => { gi.multiBounce = v; });
      }
      if (fx) {
        bind('n3iExp', (v) => { fx.exposure = v; fx._writeParams(); });
        bind('n3iBlm', (v) => { fx.bloomIntensity = v; fx._writeParams(); });
        bind('n3iAo', (v) => { fx.aoPower = v; fx._writeParams(); });
      }
      this._body.querySelector('#n3iCopyCfg')?.addEventListener('click', async () => {
        const txt = this._exportConfigSnippet();
        try { await navigator.clipboard?.writeText(txt); } catch {}
        this._body.querySelector('#n3iCopyMsg').textContent = 'Copied!';
      });
      return;
    }

    // Scene & Entity inspector tab
    const sc = this.engine.scene;
    const id = Math.max(0, Math.min(Math.max(0, sc.count - 1), this.selectedEntity));
    this.selectedEntity = id;
    const handle = sc.handleAt ? sc.handleAt(id) : id;
    const rig = sc.rigByEntity.get(handle);
    const activeLights = this.r.lights.filter(Boolean).length;
    this._body.innerHTML = `
      <div class="n3i-grid">
        <div class="n3i-kv"><span class="n3i-k">Total Entities</span><span class="n3i-v">${sc.count.toLocaleString('en-US')}</span></div>
        <div class="n3i-kv"><span class="n3i-k">Skinned Rigs / Bones</span><span class="n3i-v">${sc.skinnedRigs.length} / ${sc.boneCursor}</span></div>
        <div class="n3i-kv"><span class="n3i-k">Point Lights</span><span class="n3i-v">${activeLights}</span></div>
        <div class="n3i-kv"><span class="n3i-k">Active Plugins</span><span class="n3i-v">${this.r.plugins.length}</span></div>
      </div>
      <div class="n3i-sec">
        <div class="n3i-sec-h"><span>Entity #${id} (Alt+Click in scene)</span><span>mesh #${sc.meshId[id] ?? 0}</span></div>
        <div class="n3i-row">
          <button type="button" class="n3i-btn" id="n3iPrev">← Prev</button>
          <span class="n3i-note">${rig ? (rig.skin ? `Skinned (${rig.skin.jointCount} bones, anim: ${rig.anim?.name || '—'})` : `Animated node (anim: ${rig.anim?.name || '—'})`) : 'Static mesh'}</span>
          <button type="button" class="n3i-btn" id="n3iNext">Next →</button>
        </div>
        <label class="n3i-ctrl"><span>Position X</span><input type="range" id="n3iEx" min="-60" max="60" step="0.2" value="${sc.px[id] || 0}" /><span class="n3i-mono" id="n3iEx_v">${(sc.px[id] || 0).toFixed(1)}</span></label>
        <label class="n3i-ctrl"><span>Position Y</span><input type="range" id="n3iEy" min="0" max="20" step="0.1" value="${sc.py[id] || 0}" /><span class="n3i-mono" id="n3iEy_v">${(sc.py[id] || 0).toFixed(1)}</span></label>
        <label class="n3i-ctrl"><span>Position Z</span><input type="range" id="n3iEz" min="-60" max="60" step="0.2" value="${sc.pz[id] || 0}" /><span class="n3i-mono" id="n3iEz_v">${(sc.pz[id] || 0).toFixed(1)}</span></label>
        <label class="n3i-ctrl"><span>Scale</span><input type="range" id="n3iEs" min="0.2" max="4.0" step="0.05" value="${sc.sx[id] || 1}" /><span class="n3i-mono" id="n3iEs_v">${(sc.sx[id] || 1).toFixed(2)}</span></label>
      </div>
    `;
    this._body.querySelector('#n3iPrev')?.addEventListener('click', () => { this.selectedEntity = Math.max(0, id - 1); this._renderTab(); });
    this._body.querySelector('#n3iNext')?.addEventListener('click', () => { this.selectedEntity = Math.min(sc.count - 1, id + 1); this._renderTab(); });
    const bindE = (cid, fn) => {
      const inp = this._body.querySelector(`#${cid}`);
      const vl = this._body.querySelector(`#${cid}_v`);
      inp?.addEventListener('input', () => { const v = Number(inp.value); vl.textContent = v.toFixed(1); fn(v); });
    };
    bindE('n3iEx', (v) => handle >= 0 && sc.setPosition(handle, v, sc.py[id], sc.pz[id]));
    bindE('n3iEy', (v) => handle >= 0 && sc.setPosition(handle, sc.px[id], v, sc.pz[id]));
    bindE('n3iEz', (v) => handle >= 0 && sc.setPosition(handle, sc.px[id], sc.py[id], v));
    bindE('n3iEs', (v) => handle >= 0 && sc.setScale(handle, v));
  }

  _refreshUI() {
    if (!this._panel || !this.open) return;
    const total = this.totalProfiledGpuMs || this.r.stats.gpuMs || 0;
    if (this._totalEl) this._totalEl.textContent = `${total.toFixed(2)} ms GPU`;
    if (this._tab !== 'gpu') return;

    const barsEl = this._body.querySelector('#n3iGpuBars');
    const vramEl = this._body.querySelector('#n3iVram');
    if (!barsEl || !vramEl) return;

    const entries = Object.entries(this.passTimings).sort((a, b) => b[1] - a[1]);
    const budget = Math.max(16.6, total);
    barsEl.innerHTML = `<div class="n3i-sec-h"><span>Per-Pass GPU Time (16.6 ms budget)</span><span>${total.toFixed(2)} ms</span></div>` +
      (entries.length
        ? entries.map(([name, ms]) => {
            const pct = Math.min(100, (ms / budget) * 100).toFixed(1);
            const col = PASS_COLORS[name] || '#94a3b8';
            return `<div class="n3i-bar-row"><span>${name}</span><div class="n3i-bar-track"><div class="n3i-bar-fill" style="width:${pct}%;background:${col}"></div></div><span class="n3i-mono">${ms.toFixed(2)} ms</span></div>`;
          }).join('')
        : '<div class="n3i-note">Collecting hardware WebGPU timestamps…</div>');

    const v = this.computeVramBreakdown();
    vramEl.innerHTML = `
      <div class="n3i-sec-h"><span>GPU Video Memory (VRAM)</span><span>${v.totalMB} MB</span></div>
      <div class="n3i-grid">
        <div class="n3i-kv"><span class="n3i-k">Textures (${this.r.texFormat.split('-')[0].toUpperCase()} ${this.r.stats.texLayersUsed ?? 0}/${this.r.stats.texLayersAllocated ?? this.r.maxTexLayers})</span><span class="n3i-v">${v.texturesMB} MB (${v.texturesUsedMB} used)</span></div>
        <div class="n3i-kv"><span class="n3i-k">Mega-Buffer Geom</span><span class="n3i-v">${v.geometryMB} MB</span></div>
        <div class="n3i-kv"><span class="n3i-k">Framebuffers + FX</span><span class="n3i-v">${v.framebuffersMB} MB</span></div>
        <div class="n3i-kv"><span class="n3i-k">Queues &amp; Bones</span><span class="n3i-v">${v.sceneQueuesMB} MB</span></div>
      </div>`;
  }

  dispose() {
    clearInterval(this._uiTimer);
    if (this._onKey) window.removeEventListener('keydown', this._onKey);
    if (this._onPick) this.r?.canvas?.removeEventListener('pointerdown', this._onPick);
    if (this._origCreateEnc && this.r?.device) this.r.device.createCommandEncoder = this._origCreateEnc;
    if (this._origSubmit && this.r?.device?.queue) this.r.device.queue.submit = this._origSubmit;
    this._qs?.destroy(); this._resolveBuf?.destroy(); this._readBuf?.destroy();
    this._panel?.remove();
  }
}
