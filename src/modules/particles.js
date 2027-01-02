/**
 * Nano3D Module: 100% GPU Compute Particle System (up to 100,000 live particles, ~0.01 ms CPU!).
 *
 * - Simulates velocity, gravity, drag, curl turbulence, color & size curves fully in WGSL Compute.
 * - Compacts alive particles via atomic counter -> 1 single drawIndirect billboard call!
 * - Reads Reverse-Z depthTex directly in fragment shader for exact occlusion & soft depth-fade
 *   (zero hard floor/wall intersection seams, full HDR glow into Dual-Kawase Bloom!).
 */

const SHADER_PARTICLES = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}

struct Particle {
  posAge: vec4f,
  velLife: vec4f,
  colStart: vec4f,
  colEnd: vec4f,
  sizeGrav: vec4f, // x=sizeStart, y=sizeEnd, z=gravity, w=drag
}

struct Emitter {
  posRadius: vec4f,
  velSpread: vec4f,
  colStart: vec4f,
  colEnd: vec4f,
  lifeSize: vec4f, // x=lifeMin, y=lifeMax, z=sizeStart, w=sizeEnd
  physFlags: vec4f, // x=gravity, y=drag, z=spawnProb, w=active
}

struct Burst {
  posCount: vec4f, // xyz=pos, w=burstCount
  colSpeed: vec4f, // rgb=color, w=speed
}

struct SimParams {
  dtTimeSeed: vec4f, // x=dt, y=time, z=maxParticles, w=emitterCount
  rightVec: vec4f,   // xyz=right, w=burstCountInFrame (0..8)
  upVec: vec4f,      // xyz=up, w=floorY (-1e9 when disabled)
  bursts: array<Burst, 8>,
  depthProj: vec4f,  // x=proj[10], y=proj[14], z=1/softDistance, w=0
}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<uniform> emitters: array<Emitter, 32>;
@group(0) @binding(2) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(3) var<storage, read_write> aliveList: array<u32>;
@group(0) @binding(4) var<storage, read_write> drawArgs: array<atomic<u32>>;

fn pcg(v: u32) -> u32 {
  var s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rand01(seed: ptr<function, u32>) -> f32 {
  *seed = pcg(*seed);
  return f32(*seed & 0xffffffu) * (1.0 / 16777216.0);
}
fn randDir(seed: ptr<function, u32>) -> vec3f {
  let z = rand01(seed) * 2.0 - 1.0;
  let a = rand01(seed) * 6.2831853;
  let r = sqrt(max(0.0, 1.0 - z * z));
  return vec3f(r * cos(a), z, r * sin(a));
}

@compute @workgroup_size(64)
fn particle_step_cs(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  let maxP = u32(sim.dtTimeSeed.z);
  if (id >= maxP) { return; }
  let dt = sim.dtTimeSeed.x;
  var p = particles[id];
  var seed = pcg(id ^ u32(sim.dtTimeSeed.y * 10000.0) ^ 0x9e3779b9u);

  if (p.posAge.w >= 0.0 && p.posAge.w < p.velLife.w) {
    // Integrate alive particle + gentle curl swirl
    let age = p.posAge.w + dt;
    var vel = p.velLife.xyz;
    vel.y -= p.sizeGrav.z * dt;
    let swirl = vec3f(sin(p.posAge.y * 0.7 + sim.dtTimeSeed.y), 0.15, cos(p.posAge.x * 0.7 - sim.dtTimeSeed.y)) * 0.35;
    vel = (vel + swirl * dt) * exp(-max(0.0, p.sizeGrav.w) * dt);
    var pos = p.posAge.xyz + vel * dt;
    if (pos.y < sim.upVec.w) { pos.y = sim.upVec.w; vel.y = abs(vel.y) * 0.35; vel.x *= 0.7; vel.z *= 0.7; }
    p.posAge = vec4f(pos, age);
    p.velLife = vec4f(vel, p.velLife.w);
    particles[id] = p;
    if (age < p.velLife.w) {
      let slot = atomicAdd(&drawArgs[1], 1u);
      if (slot < maxP) { aliveList[slot] = id; } else { atomicMin(&drawArgs[1], maxP); }
      return;
    }
  }

  // Particle is dead -> check queued one-shot bursts (up to 8 distinct bursts per frame!) first, then continuous emitters
  let bCnt = min(u32(sim.rightVec.w), 8u);
  for (var bi = 0u; bi < bCnt; bi++) {
    let b = sim.bursts[bi];
    let goal = u32(b.posCount.w);
    if (goal > 0u && atomicLoad(&drawArgs[4u + bi]) < goal) {
      let bClaim = atomicAdd(&drawArgs[4u + bi], 1u);
      if (bClaim < goal) {
        let dir = randDir(&seed);
        let spd = b.colSpeed.w * (0.35 + rand01(&seed) * 0.9);
        p.posAge = vec4f(b.posCount.xyz + dir * 0.15, 0.0);
        p.velLife = vec4f(dir * spd + vec3f(0.0, spd * 0.35, 0.0), 0.45 + rand01(&seed) * 0.75);
        p.colStart = vec4f(b.colSpeed.rgb * 3.5, 1.0);
        p.colEnd = vec4f(b.colSpeed.rgb * 0.4, 0.0);
        p.sizeGrav = vec4f(0.24, 0.02, 9.5, 1.2);
        particles[id] = p;
        let slot = atomicAdd(&drawArgs[1], 1u);
        if (slot < maxP) { aliveList[slot] = id; } else { atomicMin(&drawArgs[1], maxP); }
        return;
      }
    }
  }

  let eCount = u32(sim.dtTimeSeed.w);
  if (eCount > 0u) {
    let ei = id % eCount;
    let em = emitters[ei];
    let pSpawn = 1.0 - pow(max(0.0, 1.0 - clamp(em.physFlags.z, 0.0, 0.9999)), dt * 60.0);
    if (em.physFlags.w > 0.5 && rand01(&seed) < pSpawn) {
      let off = randDir(&seed) * (em.posRadius.w * pow(rand01(&seed), 0.333));
      let vOff = randDir(&seed) * em.velSpread.w;
      let life = mix(em.lifeSize.x, em.lifeSize.y, rand01(&seed));
      p.posAge = vec4f(em.posRadius.xyz + off, rand01(&seed) * dt);
      p.velLife = vec4f(em.velSpread.xyz + vOff, life);
      p.colStart = em.colStart;
      p.colEnd = em.colEnd;
      p.sizeGrav = vec4f(em.lifeSize.z, em.lifeSize.w, em.physFlags.x, em.physFlags.y);
      particles[id] = p;
      let slot = atomicAdd(&drawArgs[1], 1u);
      if (slot < maxP) { aliveList[slot] = id; } else { atomicMin(&drawArgs[1], maxP); }
      return;
    }
  }
  particles[id].posAge.w = -1.0;
}
`;

const SHADER_PARTICLE_DRAW = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct Particle { posAge: vec4f, velLife: vec4f, colStart: vec4f, colEnd: vec4f, sizeGrav: vec4f }
struct Burst { posCount: vec4f, colSpeed: vec4f }
struct SimParams { dtTimeSeed: vec4f, rightVec: vec4f, upVec: vec4f, bursts: array<Burst, 8>, depthProj: vec4f }

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> sim: SimParams;
@group(0) @binding(2) var<storage, read> particles: array<Particle>;
@group(0) @binding(3) var<storage, read> aliveList: array<u32>;
@group(0) @binding(4) var depthTex: texture_depth_2d;

struct POut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) color: vec4f,
}

@vertex
fn particle_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> POut {
  let pid = aliveList[inst];
  let p = particles[pid];
  let t = clamp(p.posAge.w / max(p.velLife.w, 1e-4), 0.0, 1.0);
  let size = mix(p.sizeGrav.x, p.sizeGrav.y, t);
  let col = mix(p.colStart, p.colEnd, t);

  var c = vec2f(0.0);
  switch (vi) {
    case 0u: { c = vec2f(-1.0, -1.0); }
    case 1u: { c = vec2f( 1.0, -1.0); }
    case 2u: { c = vec2f( 1.0,  1.0); }
    case 3u: { c = vec2f(-1.0, -1.0); }
    case 4u: { c = vec2f( 1.0,  1.0); }
    default: { c = vec2f(-1.0,  1.0); }
  }
  let wp = p.posAge.xyz + (sim.rightVec.xyz * c.x + sim.upVec.xyz * c.y) * size;
  return POut(frame.viewProj * vec4f(wp, 1.0), c, col);
}

fn sdrEncode(hdr: vec3f) -> vec3f {
  let mapped = clamp((hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(mapped, vec3f(1.0 / 2.4)) - 0.055, mapped * 12.92, mapped <= vec3f(0.0031308));
}

@fragment
fn particle_fs(inp: POut) -> @location(0) vec4f {
  let r2 = dot(inp.uv, inp.uv);
  if (r2 > 1.0) { discard; }
  // Linear view-space Reverse-Z depth occlusion & soft intersection fade (distance-invariant!)
  let sceneZ = textureLoad(depthTex, vec2u(inp.pos.xy), 0);
  if (inp.pos.z <= sceneZ) { discard; }
  let partDist = 1.0 / max(inp.pos.w, 1e-6);
  let sceneDist = select(1e6, sim.depthProj.y / max(sceneZ + sim.depthProj.x, 1e-7), sceneZ > 0.0);
  let softFade = clamp((sceneDist - partDist) * sim.depthProj.z, 0.0, 1.0);
  let radial = pow(1.0 - r2, 1.8);
  let a = inp.color.a * radial * softFade;
  var rgb = inp.color.rgb * a;
  if (sim.depthProj.w <= 0.5) { rgb = sdrEncode(inp.color.rgb) * a; }
  return vec4f(rgb, a);
}
`;

export class ParticlePlugin {
  constructor(opts = {}) {
    this.maxParticles = opts.maxParticles ?? 32768;
    this.floorY = opts.floorY !== undefined ? opts.floorY : null;
    this.softDistance = opts.softDistance ?? 0.4;
    this.emitters = [];
    this._emittersDirty = true;
    this._burstQueue = [];
    this._simF32 = new Float32Array(80); // 320 bytes: 3 vec4f + 8 * 2 vec4f + 1 vec4f
    this._drawReset = new Uint32Array([6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage;
    this.simUbo = d.createBuffer({ size: 320, usage: U.UNIFORM | U.COPY_DST });
    this.emitterUbo = d.createBuffer({ size: 32 * 96, usage: U.UNIFORM | U.COPY_DST });
    this.particleBuf = d.createBuffer({ size: this.maxParticles * 80, usage: U.STORAGE | U.COPY_DST });
    this.aliveBuf = d.createBuffer({ size: this.maxParticles * 4, usage: U.STORAGE });
    this.drawArgs = d.createBuffer({ size: 48, usage: U.STORAGE | U.INDIRECT | U.COPY_DST });

    // Initialize all particles as dead (age = -1)
    const initData = new Float32Array(this.maxParticles * 20);
    for (let i = 0; i < this.maxParticles; i++) initData[i * 20 + 3] = -1;
    d.queue.writeBuffer(this.particleBuf, 0, initData);

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };
    const [mSim, mDraw] = await Promise.all([
      mkMod('particleSim', SHADER_PARTICLES),
      mkMod('particleDraw', SHADER_PARTICLE_DRAW),
    ]);

    const mkDraw = (format) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mDraw, entryPoint: 'particle_vs' },
      fragment: {
        module: mDraw, entryPoint: 'particle_fs',
        targets: [{
          format,
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one' }, // Additive HDR glow!
            alpha: { srcFactor: 'zero', dstFactor: 'one' }, // Keeps the receiver albedo GI reads from HDR alpha
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });

    [this.pSim, this.pDrawSdr, this.pDrawHdr] = await Promise.all([
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mSim, entryPoint: 'particle_step_cs' } }),
      mkDraw(this.r.format),
      mkDraw('rgba16float'),
    ]);

    this.bgSim = this.r._bg(this.pSim, 0, [
      [0, this.simUbo], [1, this.emitterUbo], [2, this.particleBuf], [3, this.aliveBuf], [4, this.drawArgs],
    ]);
    if (this.r.depthTex) this.onResize();
  }

  onResize() {
    if (!this.pDrawSdr || !this.r.depthTex) return;
    const entries = [
      [0, this.r.frameUbo], [1, this.simUbo], [2, this.particleBuf],
      [3, this.aliveBuf], [4, this.r.depthTex.createView()],
    ];
    this.bgDrawSdr = this.r._bg(this.pDrawSdr, 0, entries);
    this.bgDrawHdr = this.r._bg(this.pDrawHdr, 0, entries);
  }

  addEmitter(cfg) {
    const em = {
      position: cfg.position || [0, 1, 0],
      radius: cfg.radius ?? 0.6,
      velocity: cfg.velocity || [0, 3.5, 0],
      spread: cfg.spread ?? 1.2,
      colorStart: cfg.colorStart || [0.3, 1.8, 2.4, 0.9],
      colorEnd: cfg.colorEnd || [0.1, 0.4, 1.2, 0.0],
      lifeMin: cfg.lifeMin ?? 0.9,
      lifeMax: cfg.lifeMax ?? 2.2,
      sizeStart: cfg.sizeStart ?? 0.14,
      sizeEnd: cfg.sizeEnd ?? 0.02,
      gravity: cfg.gravity ?? -0.4,
      drag: cfg.drag ?? 0.35,
      spawnProb: cfg.spawnProb ?? 0.04,
      active: cfg.active !== false,
    };
    this.emitters.push(em);
    this._emittersDirty = true;
    return em;
  }

  removeEmitter(emitter) {
    const idx = typeof emitter === 'number' ? emitter : this.emitters.indexOf(emitter);
    if (idx < 0 || idx >= this.emitters.length) return false;
    this.emitters.splice(idx, 1);
    this._emittersDirty = true;
    return true;
  }

  clearEmitters() {
    if (!this.emitters.length) return;
    this.emitters.length = 0;
    this._emittersDirty = true;
  }

  /**
   * Queues an instant GPU particle burst (explosions, sparks, muzzle flash, impact).
   * Supports multiple bursts in the same frame (up to 8 per frame; overflow carries to next frame).
   */
  burst(position, count = 250, color = [2.5, 1.2, 0.3], speed = 7.0) {
    this._burstQueue.push({ position: [position[0], position[1], position[2]], count, color: [color[0], color[1], color[2]], speed });
  }

  onBeforeRender(_scene, camera, elapsedSec, dt) {
    const d = this.r.device;
    if (this._emittersDirty) {
      const buf = new Float32Array(32 * 24);
      for (let i = 0; i < Math.min(32, this.emitters.length); i++) {
        const e = this.emitters[i], o = i * 24;
        buf[o] = e.position[0]; buf[o + 1] = e.position[1]; buf[o + 2] = e.position[2]; buf[o + 3] = e.radius;
        buf[o + 4] = e.velocity[0]; buf[o + 5] = e.velocity[1]; buf[o + 6] = e.velocity[2]; buf[o + 7] = e.spread;
        buf.set(e.colorStart, o + 8);
        buf.set(e.colorEnd, o + 12);
        buf[o + 16] = e.lifeMin; buf[o + 17] = e.lifeMax; buf[o + 18] = e.sizeStart; buf[o + 19] = e.sizeEnd;
        buf[o + 20] = e.gravity; buf[o + 21] = e.drag; buf[o + 22] = e.spawnProb; buf[o + 23] = e.active ? 1 : 0;
      }
      d.queue.writeBuffer(this.emitterUbo, 0, buf);
      this._emittersDirty = false;
    }

    const v = camera.view;
    const pr = camera.proj;
    const f = this._simF32;
    const burstCount = Math.min(8, this._burstQueue.length);
    const floorVal = this.floorY !== null && this.floorY !== false && Number.isFinite(this.floorY) ? Number(this.floorY) : -1e9;
    f[0] = dt; f[1] = elapsedSec; f[2] = this.maxParticles; f[3] = Math.min(32, this.emitters.length);
    f[4] = v[0]; f[5] = v[4]; f[6] = v[8]; f[7] = burstCount; // camera right + burst count
    f[8] = v[1]; f[9] = v[5]; f[10] = v[9]; f[11] = floorVal; // camera up + floorY
    for (let i = 0; i < burstCount; i++) {
      const b = this._burstQueue.shift();
      const o = 12 + i * 8;
      f[o] = b.position[0]; f[o + 1] = b.position[1]; f[o + 2] = b.position[2]; f[o + 3] = b.count;
      f[o + 4] = b.color[0]; f[o + 5] = b.color[1]; f[o + 6] = b.color[2]; f[o + 7] = b.speed;
    }
    f[76] = pr ? pr[10] : 0.000125;
    f[77] = pr ? pr[14] : 0.1;
    f[78] = 1 / Math.max(0.01, this.softDistance);
    f[79] = this.r.hdrMode ? 1 : 0;
    d.queue.writeBuffer(this.simUbo, 0, f);
    d.queue.writeBuffer(this.drawArgs, 0, this._drawReset);
  }

  onBeforeBlend(enc) {
    if (!this.bgDrawSdr) this.onResize();
    if (!this.bgDrawSdr) return;

    // 1. Update & compact up to 100k particles on GPU
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pSim);
    cp.setBindGroup(0, this.bgSim);
    cp.dispatchWorkgroups(Math.ceil(this.maxParticles / 64), 1, 1);
    cp.end();
  }

  onAfterOpaque(enc, targetView) {
    if (!this.bgDrawSdr) return;
    // 2. Render all alive glowing HDR billboards in 1 single drawIndirect!
    const pDraw = this.r.hdrMode ? this.pDrawHdr : this.pDrawSdr;
    const bgDraw = this.r.hdrMode ? this.bgDrawHdr : this.bgDrawSdr;
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this.r.depthView, depthReadOnly: true },
    });
    rp.setPipeline(pDraw);
    rp.setBindGroup(0, bgDraw);
    rp.drawIndirect(this.drawArgs, 0);
    rp.end();
  }

  dispose() {
    this.simUbo?.destroy(); this.emitterUbo?.destroy();
    this.particleBuf?.destroy(); this.aliveBuf?.destroy(); this.drawArgs?.destroy();
  }
}
