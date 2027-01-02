/**
 * Nano Horizon — Analytic Under-Chassis Contact Shadow Plugin (`CarOcclusionPlugin`).
 *
 * Draws one tight 3D oriented box per nearby car (up to 12: player + 11 closest traffic vehicles)
 * with front-face culling (`cullMode: 'front'`) after opaque & SSR passes, multiplying road HDR
 * radiance underneath the chassis without touching HDR alpha (preserving GI diffuse luminance)
 * and with zero per-frame JS allocations.
 */

const MAX_CARS = 12;

const SHADER_UNDER_CAR = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct CarBox {
  p: vec4f,
  b: vec4f,
}
@group(0) @binding(0) var<uniform> F: FrameUniforms;
@group(0) @binding(1) var<uniform> C: array<CarBox, ${MAX_CARS}>;
@group(0) @binding(2) var dep: texture_depth_2d;

struct VO {
  @builtin(position) p: vec4f,
  @location(0) @interpolate(flat) i: u32,
}

@vertex
fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) ii: u32) -> VO {
  let k = array<u32, 36>(
    0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6,
    0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7,
    0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5,
  )[v];
  let q = C[ii];
  let s = sin(q.p.w);
  let o = cos(q.p.w);
  let l = (vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32(k >> 2u)) * 2.0 - 1.0) * vec3f(q.b.x + 1.1, 0.5, q.b.y + 1.1);
  return VO(F.viewProj * vec4f(q.p.xyz + vec3f(l.x * o + l.z * s, l.y, l.z * o - l.x * s), 1.0), ii);
}

@fragment
fn fs(v: VO) -> @location(0) vec4f {
  let z = textureLoad(dep, vec2i(v.p.xy), 0);
  if (z <= 0.0) { discard; }
  let uv = v.p.xy / F.screenParams.xy;
  let h = F.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  let q = C[v.i];
  let d = h.xyz / h.w - q.p.xyz;
  let s = sin(q.p.w);
  let o = cos(q.p.w);
  let e = abs(vec2f(d.x * o - d.z * s, d.x * s + d.z * o)) - q.b.xy;
  let sd = length(max(e, vec2f(0.0))) + min(max(e.x, e.y), 0.0);
  let up = (1.0 - smoothstep(0.05, 0.16, d.y)) * smoothstep(-0.5, -0.3, d.y);
  if (up <= 0.001) { discard; }
  let occ = select(0.58 * exp(-sd / 0.24), mix(0.58, 0.93, clamp(-sd / 0.32, 0.0, 1.0)), sd < 0.0);
  let k = 1.0 - occ * up;
  return vec4f(k, k, k, 1.0);
}
`;

export class CarOcclusionPlugin {
  constructor(playerCar, trafficSystem) {
    this.requiresHDR = true;
    this.enabled = true;
    this.fused = false;
    this.car = playerCar;
    this.traffic = trafficSystem;
    this._f32 = new Float32Array(MAX_CARS * 8);
    this._bestIdx = new Int16Array(MAX_CARS - 1);
    this._bestDist = new Float32Array(MAX_CARS - 1);
    this._boundDepth = null;
    this._bg = null;
    this._ub = null;
    this._pipe = null;
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const mod = d.createShaderModule({ label: 'carOcclusion', code: SHADER_UNDER_CAR });
    const info = await mod.getCompilationInfo();
    for (const msg of info.messages) {
      if (msg.type === 'error') throw new Error(`CarOcclusion WGSL L${msg.lineNum}: ${msg.message}`);
    }
    this._ub = d.createBuffer({
      size: MAX_CARS * 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._pipe = await d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'vs' },
      fragment: {
        module: mod,
        entryPoint: 'fs',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'zero', dstFactor: 'src', operation: 'add' },
              alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'front' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });
  }

  onResize() {
    this._boundDepth = null;
    this._bg = null;
  }

  _packNearestCars() {
    const c = this.car;
    if (!c) return 0;
    const f = this._f32;
    f[0] = c.x;
    f[1] = c.y;
    f[2] = c.z;
    f[3] = c.yaw;
    f[4] = 0.90;
    f[5] = 1.95;
    f[6] = 0;
    f[7] = 1;

    const tCars = this.traffic?.cars;
    if (!tCars || !tCars.length) return 1;

    const maxExtra = Math.min(MAX_CARS - 1, 7);
    const bIdx = this._bestIdx;
    const bDist = this._bestDist;
    let used = 0;
    const maxRange2 = 85 * 85;

    for (let i = 0; i < tCars.length; i++) {
      const tc = tCars[i];
      const dx = tc.x - c.x;
      const dz = tc.z - c.z;
      const d2 = dx * dx + dz * dz;
      if (d2 > maxRange2) continue;

      if (used < maxExtra) {
        let pos = used++;
        while (pos > 0 && bDist[pos - 1] > d2) {
          bDist[pos] = bDist[pos - 1];
          bIdx[pos] = bIdx[pos - 1];
          pos--;
        }
        bDist[pos] = d2;
        bIdx[pos] = i;
      } else if (d2 < bDist[maxExtra - 1]) {
        let pos = maxExtra - 1;
        while (pos > 0 && bDist[pos - 1] > d2) {
          bDist[pos] = bDist[pos - 1];
          bIdx[pos] = bIdx[pos - 1];
          pos--;
        }
        bDist[pos] = d2;
        bIdx[pos] = i;
      }
    }

    for (let k = 0; k < used; k++) {
      const tc = tCars[bIdx[k]];
      const o = (k + 1) * 8;
      f[o] = tc.x;
      f[o + 1] = tc.y - 0.08;
      f[o + 2] = tc.z;
      f[o + 3] = tc.yaw;
      f[o + 4] = 0.86;
      f[o + 5] = 2.10;
      f[o + 6] = 0;
      f[o + 7] = 1;
    }
    return 1 + used;
  }

  prepareDraw() {
    if (!this.enabled || !this._pipe || !this.r.depthTex) return 0;
    const count = this._packNearestCars();
    if (count <= 0) return 0;
    this.r.device.queue.writeBuffer(this._ub, 0, this._f32, 0, count * 8);
    if (this._boundDepth !== this.r.depthTex || !this._bg) {
      this._boundDepth = this.r.depthTex;
      this._bg = this.r.device.createBindGroup({
        layout: this._pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.r.frameUbo } },
          { binding: 1, resource: { buffer: this._ub } },
          { binding: 2, resource: this.r.depthView },
        ],
      });
    }
    return count;
  }

  encodeInPass(rp, count) {
    if (count <= 0) return;
    rp.setPipeline(this._pipe);
    rp.setBindGroup(0, this._bg);
    rp.draw(36, count);
  }

  onAfterOpaque(enc, targetView) {
    if (this.fused) return;
    const count = this.prepareDraw();
    if (count <= 0) return;

    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this.r.depthView, depthReadOnly: true },
    });
    rp.setViewport(0, 0, this.r.renderW, this.r.renderH, 0, 1);
    rp.setScissorRect(0, 0, this.r.renderW, this.r.renderH);
    this.encodeInPass(rp, count);
    rp.end();
  }

  dispose() {
    this._ub?.destroy();
    this._ub = null;
    this._bg = null;
  }
}
