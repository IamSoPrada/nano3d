/**
 * Nano Horizon — Road-Anchored Box-Projected Environment Reflection Probes (`RoadProbes`).
 *
 * Bakes 40 HDR 128x128x8-mip cubemaps (~60 m spacing along `MAIN_LOOP`) directly through
 * the Nano3D WebGPU renderer with all vehicles hidden:
 *   - Mips 0..6: GGX importance-sampled specular prefilter (128 Hammersley taps, clamped <= 12 HDR)
 *   - Mip 7:     Cosine-weighted diffuse irradiance hemisphere
 * Every frame on CPU (zero allocations), selects the 2 nearest probes to the player car and
 * uploads blend weights + oriented street-corridor box dimensions for parallax-corrected reflections.
 */
import { MAIN_LOOP, getWorldSurface } from './world-data.mjs';

export const PROBE_COUNT = 40;
export const PROBE_SIZE = 128;
export const PROBE_MIPS = 8;

const FMT = 'rgba16float';

const FACE_FWD = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];
const FACE_UP = [
  [0, 1, 0],
  [0, 1, 0],
  [0, 0, -1],
  [0, 0, 1],
  [0, 1, 0],
  [0, 1, 0],
];

const WGSL_CUBE_VS = /* wgsl */ `
struct CubeVO {
  @builtin(position) p: vec4f,
  @location(0) uv: vec2f,
}
@vertex
fn vs(@builtin(vertex_index) i: u32) -> CubeVO {
  let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return CubeVO(vec4f(u * 2.0 - 1.0, 0.0, 1.0), vec2f(u.x, 1.0 - u.y));
}
fn cubeDir(uv: vec2f, f: u32) -> vec3f {
  let s = uv.x * 2.0 - 1.0;
  let t = uv.y * 2.0 - 1.0;
  switch f {
    case 0u: { return normalize(vec3f( 1.0, -t, -s)); }
    case 1u: { return normalize(vec3f(-1.0, -t,  s)); }
    case 2u: { return normalize(vec3f( s,  1.0,  t)); }
    case 3u: { return normalize(vec3f( s, -1.0, -t)); }
    case 4u: { return normalize(vec3f( s, -t,  1.0)); }
    default: { return normalize(vec3f(-s, -t, -1.0)); }
  }
}
`;

const SHADER_CAPTURE_FACE = WGSL_CUBE_VS + /* wgsl */ `
struct CaptureParams {
  f: vec4f,
  u: vec4f,
  r: vec4f,
  vp: vec4f,
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var sm: sampler;
@group(0) @binding(2) var<uniform> p: CaptureParams;

@fragment
fn fs(i: CubeVO) -> @location(0) vec4f {
  let d = cubeDir(i.uv, u32(p.f.w));
  let z = max(dot(d, p.f.xyz), 1e-4);
  let q = vec2f(dot(d, p.r.xyz) / p.u.w, dot(d, p.u.xyz)) / z;
  let baseUv = q * vec2f(0.5, -0.5) + 0.5;
  var c = vec3f(0.0);
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) {
      let off = (vec2f(f32(x), f32(y)) - 1.5) * vec2f(0.0010, 0.0018);
      let uv = clamp(baseUv + off, vec2f(0.001), vec2f(0.999)) * p.vp.xy;
      c += min(max(textureSampleLevel(src, sm, uv, 0.0).rgb, vec3f(0.0)), vec3f(12.0));
    }
  }
  return vec4f(c * (1.0 / 16.0), 1.0);
}
`;

const SHADER_PREFILTER_CUBE = WGSL_CUBE_VS + /* wgsl */ `
@group(0) @binding(0) var src: texture_cube<f32>;
@group(0) @binding(1) var sm: sampler;
@group(0) @binding(2) var<uniform> p: vec4f;

fn radicalInverse(i: u32) -> f32 {
  return f32(reverseBits(i)) * 2.3283064365386963e-10;
}

@fragment
fn fs(i: CubeVO) -> @location(0) vec4f {
  let N = cubeDir(i.uv, u32(p.x));
  if (p.y == 0.0) {
    return textureSampleLevel(src, sm, N, 0.0);
  }
  let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.9);
  let T = normalize(cross(up, N));
  let B = cross(N, T);
  var c = vec3f(0.0);
  var w = 0.0;
  let n = 128u;
  for (var k = 0u; k < n; k++) {
    let e = vec2f((f32(k) + 0.5) / f32(n), radicalInverse(k));
    let ph = 6.2831853 * e.x;
    if (p.z > 0.5) {
      let ct = sqrt(1.0 - e.y);
      let st = sqrt(e.y);
      let L = T * cos(ph) * st + B * sin(ph) * st + N * ct;
      c += textureSampleLevel(src, sm, L, 4.0).rgb;
      w += 1.0;
    } else {
      let a = p.y * p.y;
      let ct2 = (1.0 - e.y) / (1.0 + (a * a - 1.0) * e.y);
      let ct = sqrt(ct2);
      let st = sqrt(1.0 - ct2);
      let H = T * cos(ph) * st + B * sin(ph) * st + N * ct;
      let L = reflect(-N, H);
      let nl = dot(N, L);
      if (nl > 0.0) {
        c += textureSampleLevel(src, sm, L, p.w).rgb * nl;
        w += nl;
      }
    }
  }
  return vec4f(c / max(w, 1e-4), 1.0);
}
`;

function roadHeightAt(x, z) {
  const s = getWorldSurface(x, z);
  return s.road?.onRoad ? s.road.roadY : s.y;
}

export class RoadProbes {
  constructor(engine, opts = {}) {
    this.engine = engine;
    this.r = engine.renderer;
    this.d = this.r.device;
    this.car = opts.car;
    this.traffic = opts.traffic;
    this.getGarageCars = opts.getGarageCars;
    this.getActiveGarageIdx = opts.getActiveGarageIdx;
    this.skipDuringBake = opts.skipDuringBake || [];
    this.corridorHalfWidth = opts.corridorHalfWidth ?? 12;
    this.corridorHalfLength = opts.corridorHalfLength ?? 70;
    this.corridorHeight = opts.corridorHeight ?? 26;

    this.enabled = true;
    this.live = false;
    this.probing = false;
    this._pendingQueue = [];

    const L = MAIN_LOOP.length;
    this.probes = Array.from({ length: PROBE_COUNT }, (_, i) => {
      const q = MAIN_LOOP[Math.round((i * L) / PROBE_COUNT) % L];
      return {
        p: [q.x, roadHeightAt(q.x, q.z) + 1.25, q.z],
        t: [q.tx, q.tz],
      };
    });

    this.uboData = new Float32Array(4 * (2 + 2 * PROBE_COUNT));
    for (let i = 0; i < PROBE_COUNT; i++) {
      const q = this.probes[i];
      const o = 8 + i * 8;
      this.uboData[o] = q.p[0];
      this.uboData[o + 1] = q.p[1];
      this.uboData[o + 2] = q.p[2];
      this.uboData[o + 3] = this.corridorHalfWidth;
      this.uboData[o + 4] = q.t[0];
      this.uboData[o + 5] = q.t[1];
      this.uboData[o + 6] = this.corridorHalfLength;
      this.uboData[o + 7] = this.corridorHeight;
    }

    this._faceParamF32 = new Float32Array(16);
    this._savedPos = new Float32Array(3);
    this._savedTarget = new Float32Array(3);
    this._savedUp = new Float32Array(3);
  }

  async init() {
    const d = this.d;
    const T = GPUTextureUsage, U = GPUBufferUsage;

    this.envTex = d.createTexture({
      size: [PROBE_SIZE, PROBE_SIZE, 6 * PROBE_COUNT],
      mipLevelCount: PROBE_MIPS,
      format: FMT,
      usage: T.RENDER_ATTACHMENT | T.TEXTURE_BINDING,
    });
    this.envUbo = d.createBuffer({
      size: this.uboData.byteLength,
      usage: U.UNIFORM | U.COPY_DST,
    });
    this.rawCube = d.createTexture({
      size: [PROBE_SIZE, PROBE_SIZE, 6],
      mipLevelCount: PROBE_MIPS,
      format: FMT,
      usage: T.RENDER_ATTACHMENT | T.TEXTURE_BINDING,
    });
    this.sampler = d.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
    });

    const [mCap, mPref] = [
      d.createShaderModule({ label: 'probeCapture', code: SHADER_CAPTURE_FACE }),
      d.createShaderModule({ label: 'probePrefilter', code: SHADER_PREFILTER_CUBE }),
    ];
    const mkPipe = (module) =>
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: FMT }] },
      });
    [this.pCapture, this.pPrefilter] = await Promise.all([mkPipe(mCap), mkPipe(mPref)]);

    // Pre-allocate all uniform buffers & static texture views (0 buffers created during baking!)
    this._capUbos = Array.from({ length: 6 }, () => d.createBuffer({ size: 64, usage: U.UNIFORM | U.COPY_DST }));
    this._rawFaceViews = Array.from({ length: PROBE_MIPS }, (_, m) =>
      Array.from({ length: 6 }, (__, l) =>
        this.rawCube.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 }),
      ),
    );
    this._rawCubeFullView = this.rawCube.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: PROBE_MIPS });
    this._rawCubeMipViews = Array.from({ length: PROBE_MIPS }, (_, m) =>
      this.rawCube.createView({ dimension: 'cube', baseMipLevel: m, mipLevelCount: 1 }),
    );

    // Pre-build static prefilter bind groups for raw mip chain & GGX/irradiance convolution
    this._downMipBgs = [];
    for (let m = 1; m < PROBE_MIPS; m++) {
      const row = [];
      for (let l = 0; l < 6; l++) {
        const ubo = d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
        d.queue.writeBuffer(ubo, 0, new Float32Array([l, 0, 0, 0]));
        row.push({
          ubo,
          bg: d.createBindGroup({
            layout: this.pPrefilter.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: this._rawCubeMipViews[m - 1] },
              { binding: 1, resource: this.sampler },
              { binding: 2, resource: { buffer: ubo } },
            ],
          }),
        });
      }
      this._downMipBgs.push(row);
    }

    this._ggxBgs = [];
    for (let m = 0; m < PROBE_MIPS; m++) {
      const ro = (m / (PROBE_MIPS - 2)) ** 2;
      const roughParam = m === 0 ? 0 : Math.max(ro, 0.02);
      const isIrr = m === PROBE_MIPS - 1 ? 1 : 0;
      const srcMip = Math.min(4, m * 0.7);
      const row = [];
      for (let l = 0; l < 6; l++) {
        const ubo = d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
        d.queue.writeBuffer(ubo, 0, new Float32Array([l, roughParam, isIrr, srcMip]));
        row.push({
          ubo,
          bg: d.createBindGroup({
            layout: this.pPrefilter.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: this._rawCubeFullView },
              { binding: 1, resource: this.sampler },
              { binding: 2, resource: { buffer: ubo } },
            ],
          }),
        });
      }
      this._ggxBgs.push(row);
    }

    this._boundHdr = null;
    this._capBgs = null;
    this.r.setEnvironmentProbes(this.envTex, this.envUbo);
    d.queue.writeBuffer(this.envUbo, 0, this.uboData);
  }

  _ensureCaptureBgs() {
    if (this._boundHdr === this.r.hdrTex && this._capBgs) return;
    this._boundHdr = this.r.hdrTex;
    const hv = this.r._hv || this.r.hdrTex.createView();
    this._capBgs = this._capUbos.map((ubo) =>
      this.d.createBindGroup({
        layout: this.pCapture.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: hv },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: { buffer: ubo } },
        ],
      }),
    );
  }

  nearestTwo(x, z) {
    let a = 0, b = 0, d1 = 1e9, d2 = 1e9;
    for (let i = 0; i < PROBE_COUNT; i++) {
      const p = this.probes[i].p;
      const d = Math.hypot(p[0] - x, p[2] - z);
      if (d < d1) {
        d2 = d1; b = a;
        d1 = d; a = i;
      } else if (d < d2) {
        d2 = d; b = i;
      }
    }
    return [a, b, d1 / Math.max(d1 + d2, 1e-3)];
  }

  updateFrame() {
    if (this.probing) return;
    if (this._pendingQueue.length > 0) {
      const nextIdx = this._pendingQueue.shift();
      this._bakeIndicesSync([nextIdx]);
    }
    if (!this.live || !this.car) return;
    const c = this.car;
    const [a, b, w] = this.nearestTwo(c.x, c.z);
    const u = this.uboData;
    u[0] = PROBE_COUNT;
    u[1] = this.enabled ? 1 : 0;
    u[2] = a;
    u[3] = b;
    u[4] = c.x;
    u[5] = c.y + 0.8;
    u[6] = c.z;
    u[7] = w;
    this.d.queue.writeBuffer(this.envUbo, 0, u, 0, 8);
  }

  _setProbesActiveInShader(on) {
    this.uboData[0] = PROBE_COUNT;
    this.uboData[1] = on ? 1 : 0;
    this.d.queue.writeBuffer(this.envUbo, 0, this.uboData, 0, 8);
  }

  _bakeIndicesSync(indices) {
    if (!indices.length || !this.pCapture) return;
    this._ensureCaptureBgs();

    const E = this.engine;
    const R = this.r;
    const C = E.camera;
    const scene = E.scene;

    this._savedPos.set(C.position);
    this._savedTarget.set(C.target);
    this._savedUp.set(C.up);
    const savedFov = C.fov;
    const savedNear = C.near;
    const savedScale = R.renderScale;
    const savedMinPx = R.minRenderPixels;
    const savedStates = this.skipDuringBake.map((p) => [p, p?.enabled]);

    this.probing = true;
    this._setProbesActiveInShader(false);

    // Hide all traffic & garage vehicles so cars never bake into world cubemaps
    const trafficIds = this.traffic ? this.traffic.cars.flatMap((tc) => [tc.entityId, ...tc.wheelIds]) : [];
    const garageList = this.getGarageCars ? this.getGarageCars() : [];
    const allGarageIds = [];
    for (const g of garageList) {
      allGarageIds.push(g.rig.body);
      if (g.rig.glass >= 0) allGarageIds.push(g.rig.glass);
      allGarageIds.push(...g.rig.wheels);
    }

    try {
      for (const [p] of savedStates) {
        if (p) p.enabled = false;
      }
      if (trafficIds.length) scene.setVisible(trafficIds, false);
      if (allGarageIds.length) scene.setVisible(allGarageIds, false);

      // Render probe faces into a compact 512x288 HDR viewport (~39x fewer pixels than 3200x1800, >2x supersampled for 128x128)
      const targetScale = Math.min(savedScale, Math.max(512 / Math.max(1, R.width), 288 / Math.max(1, R.height)));
      R.minRenderPixels = 256 * 144;
      R.setRenderScale(targetScale);

      C.near = 0.5;
      C.fov = 90;
      const aspect = R.width / Math.max(1, R.height);
      C.aspect = aspect;
      const vpScaleX = R.renderW / Math.max(1, R.allocW);
      const vpScaleY = R.renderH / Math.max(1, R.allocH);

      for (let idxPos = 0; idxPos < indices.length; idxPos++) {
        const n = indices[idxPos];
        const pos = this.probes[n].p;
        for (const p of E.plugins || []) p.invalidate?.();

        for (let i = -1; i < 6; i++) {
          const k = Math.max(i, 0);
          const f = FACE_FWD[k];
          const uu = FACE_UP[k];
          C.position.set(pos);
          C.target.set([pos[0] + f[0] * 10, pos[1] + f[1] * 10, pos[2] + f[2] * 10]);
          C.up.set(uu);
          C.updateMatrices();
          R.render(scene, C, E._elapsed || 0, 0);
          if (i < 0) continue;

          const rx = f[1] * uu[2] - f[2] * uu[1];
          const ry = f[2] * uu[0] - f[0] * uu[2];
          const rz = f[0] * uu[1] - f[1] * uu[0];
          const fp = this._faceParamF32;
          fp[0] = f[0]; fp[1] = f[1]; fp[2] = f[2]; fp[3] = i;
          fp[4] = uu[0]; fp[5] = uu[1]; fp[6] = uu[2]; fp[7] = aspect;
          fp[8] = rx; fp[9] = ry; fp[10] = rz; fp[11] = 0;
          fp[12] = vpScaleX; fp[13] = vpScaleY; fp[14] = 0; fp[15] = 0;
          this.d.queue.writeBuffer(this._capUbos[i], 0, fp);

          const enc = this.d.createCommandEncoder();
          const rp = enc.beginRenderPass({
            colorAttachments: [{ view: this._rawFaceViews[0][i], loadOp: 'clear', storeOp: 'store' }],
          });
          rp.setPipeline(this.pCapture);
          rp.setBindGroup(0, this._capBgs[i]);
          rp.draw(3);
          rp.end();
          this.d.queue.submit([enc.finish()]);
        }

        const enc = this.d.createCommandEncoder();
        for (let m = 1; m < PROBE_MIPS; m++) {
          for (let l = 0; l < 6; l++) {
            const rp = enc.beginRenderPass({
              colorAttachments: [{ view: this._rawFaceViews[m][l], loadOp: 'clear', storeOp: 'store' }],
            });
            rp.setPipeline(this.pPrefilter);
            rp.setBindGroup(0, this._downMipBgs[m - 1][l].bg);
            rp.draw(3);
            rp.end();
          }
        }
        for (let m = 0; m < PROBE_MIPS; m++) {
          for (let l = 0; l < 6; l++) {
            const dstView = this.envTex.createView({
              dimension: '2d',
              baseMipLevel: m,
              mipLevelCount: 1,
              baseArrayLayer: n * 6 + l,
              arrayLayerCount: 1,
            });
            const rp = enc.beginRenderPass({
              colorAttachments: [{ view: dstView, loadOp: 'clear', storeOp: 'store' }],
            });
            rp.setPipeline(this.pPrefilter);
            rp.setBindGroup(0, this._ggxBgs[m][l].bg);
            rp.draw(3);
            rp.end();
          }
        }
        this.d.queue.submit([enc.finish()]);
      }
    } finally {
      if (trafficIds.length) scene.setVisible(trafficIds, true);
      const activeIdx = this.getActiveGarageIdx ? this.getActiveGarageIdx() : 0;
      const activeCar = garageList[activeIdx] || garageList[0];
      if (activeCar) {
        const activeIds = [activeCar.rig.body, ...activeCar.rig.wheels];
        if (activeCar.rig.glass >= 0) activeIds.push(activeCar.rig.glass);
        scene.setVisible(activeIds, true);
      }

      R.minRenderPixels = savedMinPx;
      R.setRenderScale(savedScale);
      C.position.set(this._savedPos);
      C.target.set(this._savedTarget);
      C.up.set(this._savedUp);
      C.fov = savedFov;
      C.near = savedNear;
      C.aspect = R.width / Math.max(1, R.height);
      C.updateMatrices();

      for (const [p, wasEnabled] of savedStates) {
        if (p) {
          p.enabled = wasEnabled;
          p.resetHistory?.();
        }
      }
      for (const p of E.plugins || []) p.invalidate?.();

      this.probing = false;
      this.live = true;
      this.updateFrame();
    }
  }

  /**
   * Immediately rebakes the 2 nearest probes around the player car and queues the remaining
   * 38 probes at 1 probe per frame (~0.4 ms/frame) so interactive time-of-day switches never hitch.
   */
  scheduleRebakeAroundCar() {
    this._pendingQueue.length = 0;
    const c = this.car;
    if (!c) {
      this._bakeIndicesSync(Array.from({ length: PROBE_COUNT }, (_, i) => i));
      return;
    }
    const order = Array.from({ length: PROBE_COUNT }, (_, i) => i).sort((ia, ib) => {
      const pa = this.probes[ia].p, pb = this.probes[ib].p;
      return (pa[0] - c.x) ** 2 + (pa[2] - c.z) ** 2 - ((pb[0] - c.x) ** 2 + (pb[2] - c.z) ** 2);
    });
    this._bakeIndicesSync(order.slice(0, 4));
    for (let i = 4; i < order.length; i++) this._pendingQueue.push(order[i]);
  }

  /** Synchronously bakes all 40 probes in queue order if lighting key changed. */
  bakeForKey(key) {
    if (this._bakedKey === key && this.live) return;
    this._pendingQueue.length = 0;
    this._bakeIndicesSync(Array.from({ length: PROBE_COUNT }, (_, i) => i));
    this._bakedKey = key;
  }

  /** Synchronously bakes all 40 road probes and awaits GPU completion (used at startup and by test tools). */
  async bakeAll(key = 'init') {
    this._pendingQueue.length = 0;
    const t0 = performance.now();
    for (let base = 0; base < PROBE_COUNT; base += 8) {
      const chunk = [];
      for (let i = base; i < Math.min(PROBE_COUNT, base + 8); i++) chunk.push(i);
      this._bakeIndicesSync(chunk);
      await this.d.queue.onSubmittedWorkDone();
    }
    this._bakedKey = key;
    return performance.now() - t0;
  }

  dispose() {
    this.r.setEnvironmentProbes(null, null);
    this.envTex?.destroy();
    this.envUbo?.destroy();
    this.rawCube?.destroy();
    for (const b of this._capUbos || []) b.destroy();
    for (const row of this._downMipBgs || []) for (const s of row) s.ubo.destroy();
    for (const row of this._ggxBgs || []) for (const s of row) s.ubo.destroy();
  }
}
