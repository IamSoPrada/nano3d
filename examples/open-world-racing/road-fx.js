/**
 * Nano Horizon — Zero-Allocation World Response FX (`RoadFxPlugin`).
 *
 * Combines:
 *   1. Dry-asphalt tyre rubber marks (4 multiply-blended ribbons up to 700 segments each, tread ribs + depth test)
 *   2. Sun-lit & sky-lit volumetric smoke, off-road dust, and dual-component rain wheel spray (player + nearby traffic)
 *   3. Twin-pipe blue-white -> orange gearshift exhaust flames (moves with vehicle velocity)
 *   4. Velocity-stretched gravitational impact sparks
 *
 * Uses flat pre-allocated typed-array pools and in-place index sorting (0 heap allocations per frame).
 */

const WGSL_FX_COMMON = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct PuffLightParams {
  tailPosRad: vec4f,
  tailColor: vec4f,
  headPosRad: vec4f,
  headColor: vec4f,
  carPosCamFade: vec4f,
}
@group(0) @binding(0) var<uniform> F: FrameUniforms;
@group(0) @binding(1) var dep: texture_depth_2d;
@group(0) @binding(3) var<uniform> LFX: PuffLightParams;
@group(0) @binding(4) var envCube: texture_cube_array<f32>;
@group(0) @binding(5) var envSamp: sampler;

fn h2(p: vec2f) -> f32 {
  let c = vec2i(p);
  var h = (u32(c.x) * 0x9E3779B1u) ^ (u32(c.y) * 0x85EBCA77u);
  h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
  return f32((h ^ (h >> 12u)) & 0xFFFFu) / 65536.0;
}
fn vn(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(h2(i), h2(i + vec2f(1.0, 0.0)), u.x), mix(h2(i + vec2f(0.0, 1.0)), h2(i + vec2f(1.0, 1.0)), u.x), u.y);
}
fn wAt(px: vec2f, z: f32) -> f32 {
  let uv = px / F.screenParams.xy;
  let M = F.invViewProj;
  return 1.0 / max(M[0].w * (uv.x * 2.0 - 1.0) + M[1].w * (1.0 - uv.y * 2.0) + M[2].w * z + M[3].w, 1e-7);
}
`;

const SHADER_TYRE_MARK = WGSL_FX_COMMON + /* wgsl */ `
struct VO {
  @builtin(position) p: vec4f,
  @location(0) uv: vec3f,
}
@vertex
fn vs(@location(0) p: vec4f, @location(1) uv: vec2f) -> VO {
  return VO(F.viewProj * vec4f(p.xyz, 1.0), vec3f(uv, p.w));
}
@fragment
fn fs(i: VO) -> @location(0) vec4f {
  let z = textureLoad(dep, vec2i(i.p.xy), 0);
  let sw = wAt(i.p.xy, z);
  let pw = 1.0 / i.p.w;
  if (abs(sw - pw) > 0.10 + pw * 0.012) { discard; }
  let e = 1.0 - smoothstep(0.55, 1.0, abs(i.uv.x));
  let rib = 0.72 + 0.28 * smoothstep(0.15, 0.5, abs(fract(i.uv.x * 2.0 + 0.5) - 0.5) * 2.0);
  let n = 0.55 + 0.6 * vn(vec2f(i.uv.x * 5.0, i.uv.y * 2.6)) * vn(vec2f(i.uv.x * 2.0 + 7.0, i.uv.y * 0.35)) * 1.7;
  let k = 1.0 - clamp(i.uv.z * e * rib * min(n, 1.15), 0.0, 0.86) * (1.0 - smoothstep(60.0, 110.0, pw));
  return vec4f(k, k, k, 1.0);
}
`;

const SHADER_LIT_PUFF = WGSL_FX_COMMON + /* wgsl */ `
struct Puff {
  p: vec4f,
  v: vec4f,
  c: vec4f,
  s: vec4f,
}
@group(0) @binding(2) var<storage, read> P_: array<Puff>;

struct VO {
  @builtin(position) p: vec4f,
  @location(0) uv: vec2f,
  @location(1) c: vec4f,
  @location(2) s: vec3f,
  @location(3) amb: vec3f,
  @location(4) corridor: f32,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  let q = P_[ii];
  let c = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
  )[vi];
  let toC = normalize(F.camPosTime.xyz - q.p.xyz);
  var U = vec3f(0.0, 1.0, 0.0);
  let sp = length(q.v.xyz);
  var st = 1.0;
  if (q.s.y > 0.5) {
    U = q.v.xyz / max(sp, 1e-3);
    st = 1.0 + min(sp * 0.10, 2.4);
    if (q.s.y > 2.5) {
      st = 2.0 + min(sp * 0.9, 9.0);
    } else if (q.s.y > 1.5) {
      st = 2.6;
    }
  }
  let R = normalize(cross(U, toC) + vec3f(1e-5, 0.0, 0.0));
  let U2 = normalize(cross(toC, R));
  let a = q.s.z;
  let cr = vec2f(c.x * cos(a) - c.y * sin(a), c.x * sin(a) + c.y * cos(a));
  let cc = select(cr, c, q.s.y > 0.5);
  let w = q.p.xyz + (R * cc.x + select(U2, U, q.s.y > 0.5) * cc.y * st) * q.p.w;

  let L = normalize(F.sunDirInt.xyz);
  let mu = -dot(toC, L);
  let mp = clamp(mu * 0.5 + 0.5, 0.0, 1.0);
  let mp2 = mp * mp;
  let hg = 0.55 + 1.5 * (mp2 * mp2 * mp2);
  let sun = F.sunColorAmb.rgb * F.sunDirInt.w * 0.30 * hg;
  var skyIrr = vec3f(0.284, 0.336, 0.426) * F.sunColorAmb.w;
  if (LFX.carPosCamFade.w > 0.5) {
    let maxMip = f32(textureNumLevels(envCube) - 1u);
    skyIrr = textureSampleLevel(envCube, envSamp, vec3f(0.0, 1.0, 0.0), 0, maxMip).rgb;
  }
  var localLit = vec3f(0.0);
  if (LFX.tailPosRad.w > 0.1) {
    let dT = distance(q.p.xyz, LFX.tailPosRad.xyz);
    let wT = clamp(1.0 - dT / LFX.tailPosRad.w, 0.0, 1.0);
    localLit += LFX.tailColor.rgb * (wT * wT / (dT * dT + 0.65));
  }
  if (LFX.headPosRad.w > 0.1) {
    let dH = distance(q.p.xyz, LFX.headPosRad.xyz);
    let wH = clamp(1.0 - dH / LFX.headPosRad.w, 0.0, 1.0);
    localLit += LFX.headColor.rgb * (wH * wH / (dH * dH + 1.2));
  }
  var corridor = 1.0;
  if (q.s.y <= 0.5) {
    let camToCar = LFX.carPosCamFade.xyz - F.camPosTime.xyz;
    let carDist = length(camToCar);
    if (carDist > 0.5) {
      let sightDir = camToCar / carDist;
      let rel = w - F.camPosTime.xyz;
      let along = dot(rel, sightDir);
      if (along > 0.0 && along < carDist + 0.55) {
        let perp = length(rel - sightDir * along);
        corridor = smoothstep(0.62, 1.55, perp);
      }
    }
  }
  let amb = skyIrr + localLit;
  return VO(
    F.viewProj * vec4f(w, 1.0),
    c,
    vec4f(select(q.c.rgb * sun, q.c.rgb, q.s.y > 1.5), q.c.a),
    vec3f(q.s.x, q.s.y, q.v.w),
    q.c.rgb * amb,
    corridor,
  );
}

@fragment
fn fs(i: VO) -> @location(0) vec4f {
  let r2 = dot(i.uv, i.uv);
  if (r2 > 1.0) { discard; }
  let z = textureLoad(dep, vec2i(i.p.xy), 0);
  let sw = select(1e6, wAt(i.p.xy, z), z > 0.0);
  let pw = 1.0 / i.p.w;
  if (i.s.y > 1.5) {
    if (sw < pw - 0.05) { discard; }
    let core = (1.0 - r2) * (1.0 - r2);
    return vec4f(mix(i.c.rgb, vec3f(dot(i.c.rgb, vec3f(0.5))), core * 0.45) * core * i.c.a, 0.0);
  }
  // Keep camera-to-car sightline clean: large smoke/dust plumes (s.y <= 0.5) fade out near lens & along sight corridor
  let camNear = select(2.3, 0.45, i.s.y > 0.5);
  let camFar = select(5.0, 1.5, i.s.y > 0.5);
  let soft = clamp((sw - pw) / select(0.50, 0.22, i.s.y > 0.5), 0.0, 1.0) * smoothstep(camNear, camFar, pw) * i.corridor;
  if (soft <= 0.0) { discard; }
  let q = i.uv * select(1.7, 3.2, i.s.y > 0.5) + vec2f(i.s.x * 37.0, i.s.x * 91.0);
  var n: f32;
  if (i.s.y > 0.5) {
    n = vn(q) * 0.65 + vn(q * 2.3 + 5.0) * 0.35;
  } else {
    n = vn(q) * 0.55 + vn(q * 2.3 + 5.0) * 0.30 + vn(q * 5.1) * 0.15;
  }
  let body = 1.0 - r2;
  let ed = i.s.z;
  let d = smoothstep(ed * 0.75, ed * 0.75 + 0.45, n * 0.75 + body * 0.55 - 0.18) * smoothstep(0.0, 0.45, body);
  let a = clamp(i.c.a * d * soft, 0.0, 1.0);
  if (a < 0.003) { discard; }
  return vec4f((i.c.rgb * mix(1.0, 0.62, d) + i.amb) * a, a);
}
`;

const MAX_PUFFS = 900;
const MAX_SEG = 700;
// Per-puff SoA stride: 22 floats
// [0..2]=pos, [3..5]=vel, [6..8]=dir, [9]=hasDir, [10]=t, [11]=life, [12]=s0, [13]=s1, [14]=alpha, [15..17]=col, [18]=rnd, [19]=kind, [20]=rot, [21]=rv
const P_STRIDE = 22;
const WHEEL_LOCAL_X = [0.8, -0.8, 0.8, -0.8];
const WHEEL_LOCAL_Z = [1.36, 1.36, -1.3, -1.3];

export class RoadFxPlugin {
  constructor(opts, getWetness) {
    this.requiresHDR = true;
    this.enabled = true;
    this.fastMode = false;
    this.marksOn = true;
    this.car = opts.car;
    this.traffic = opts.traffic;
    this.engine = opts.engine;
    this.ground = opts.ground;
    this.carOcclusion = opts.carOcclusion || null;
    if (this.carOcclusion) this.carOcclusion.fused = true;
    this.getWetness = getWetness;

    // Flat zero-allocation particle pool
    this._pool = new Float32Array(MAX_PUFFS * P_STRIDE);
    this._count = 0;
    this._sortIdx = new Int16Array(MAX_PUFFS);
    this._sortDist = new Float32Array(MAX_PUFFS);
    this._gpuPuffs = new Float32Array(MAX_PUFFS * 16);

    // 4 flat ring buffers for dry-asphalt tyre tracks
    this._trkX = new Float32Array(4 * MAX_SEG);
    this._trkY = new Float32Array(4 * MAX_SEG);
    this._trkZ = new Float32Array(4 * MAX_SEG);
    this._trkA = new Float32Array(4 * MAX_SEG);
    this._trkL = new Float32Array(4 * MAX_SEG);
    this._trkBrk = new Uint8Array(4 * MAX_SEG);
    this._trkHead = new Int32Array(4);
    this._trkCnt = new Int32Array(4);
    this._trkLive = new Uint8Array(4);
    this._trkLastX = new Float32Array(4);
    this._trkLastZ = new Float32Array(4);
    this._trkTotalL = new Float32Array(4);

    this._wx = new Float32Array(4);
    this._wy = new Float32Array(4);
    this._wz = new Float32Array(4);
    this._markAcc = new Float32Array(4);
    this._emAcc = new Float32Array(3);

    this._vb = new Float32Array(4 * MAX_SEG * 6 * 6);
    this._markVertCount = 0;
    this._markDirty = false;
    this._seed = 1;
    this._boundDepth = null;
    this._boundEnv = null;
    this._lightF32 = new Float32Array(20);
  }

  _rnd() {
    this._seed = (this._seed * 16807) % 2147483647;
    return this._seed / 2147483647;
  }

  setFastMode(fast) {
    this.fastMode = !!fast;
  }

  clear() {
    this._count = 0;
    this._trkHead.fill(0);
    this._trkCnt.fill(0);
    this._trkLive.fill(0);
    this._trkTotalL.fill(0);
    this._emAcc.fill(0);
    this._markVertCount = 0;
    this._markDirty = false;
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const mk = async (label, code, colorBlend, buffers) => {
      const m = d.createShaderModule({ label, code });
      const inf = await m.getCompilationInfo();
      for (const x of inf.messages) {
        if (x.type === 'error') throw new Error(`RoadFx [${label}] L${x.lineNum}: ${x.message}`);
      }
      return d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: m, entryPoint: 'vs', buffers },
        fragment: {
          module: m,
          entryPoint: 'fs',
          targets: [{ format: 'rgba16float', blend: { color: colorBlend, alpha: { srcFactor: 'zero', dstFactor: 'one' } } }],
        },
        primitive: { topology: 'triangle-list' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
      });
    };

    [this._pipeMark, this._pipePuff] = await Promise.all([
      mk('tyreMark', SHADER_TYRE_MARK, { srcFactor: 'zero', dstFactor: 'src' }, [
        {
          arrayStride: 24,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 1, offset: 16, format: 'float32x2' },
          ],
        },
      ]),
      mk('litPuff', SHADER_LIT_PUFF, { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }),
    ]);

    this._vbuf = d.createBuffer({
      size: this._vb.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this._pbuf = d.createBuffer({
      size: this._gpuPuffs.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._lbuf = d.createBuffer({
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  onResize() {
    this._boundDepth = null;
  }

  onEnvironmentRebuilt() {
    this._boundEnv = null;
  }

  setCarLights(tailPos, tailCol, tailInt, headPos, headCol, headInt, envReady = false) {
    const f = this._lightF32;
    f[0] = tailPos[0]; f[1] = tailPos[1]; f[2] = tailPos[2]; f[3] = tailInt > 0.05 ? 7.5 : 0.0;
    f[4] = tailCol[0] * tailInt * 0.16; f[5] = tailCol[1] * tailInt * 0.16; f[6] = tailCol[2] * tailInt * 0.16; f[7] = 0;
    f[8] = headPos[0]; f[9] = headPos[1]; f[10] = headPos[2]; f[11] = headInt > 0.05 ? 14.0 : 0.0;
    f[12] = headCol[0] * headInt * 0.06; f[13] = headCol[1] * headInt * 0.06; f[14] = headCol[2] * headInt * 0.06; f[15] = 0;
    if (this.car) {
      f[16] = this.car.x; f[17] = this.car.y + 0.72; f[18] = this.car.z;
    }
    f[19] = envReady ? 1.0 : 0.0;
  }

  _spawn(kind, px, py, pz, vx, vy, vz, life, s0, s1, alpha, cr, cg, cb, dx = 0, dy = 0, dz = 0, hasDir = 0) {
    let slot;
    if (this._count < MAX_PUFFS) {
      slot = this._count++;
    } else {
      // Evict oldest particle slot via block shift inside typed array (zero heap alloc)
      this._pool.copyWithin(0, P_STRIDE, MAX_PUFFS * P_STRIDE);
      slot = MAX_PUFFS - 1;
    }
    const o = slot * P_STRIDE;
    const P = this._pool;
    P[o] = px; P[o + 1] = py; P[o + 2] = pz;
    P[o + 3] = vx; P[o + 4] = vy; P[o + 5] = vz;
    P[o + 6] = dx; P[o + 7] = dy; P[o + 8] = dz; P[o + 9] = hasDir;
    P[o + 10] = 0; P[o + 11] = life;
    P[o + 12] = s0; P[o + 13] = s1; P[o + 14] = alpha;
    P[o + 15] = cr; P[o + 16] = cg; P[o + 17] = cb;
    P[o + 18] = this._rnd();
    P[o + 19] = kind;
    P[o + 20] = this._rnd() * 6.2831853;
    P[o + 21] = (this._rnd() - 0.5) * 1.2;
  }

  flame() {
    const c = this.car;
    if (!c) return;
    const a = Math.sin(c.yaw);
    const b = Math.cos(c.yaw);
    for (let pipe = 0; pipe < 2; pipe++) {
      const e = pipe === 0 ? c.exhaustLeftPos : c.exhaustRightPos;
      for (let i = 0; i < 7; i++) {
        const u = i / 6;
        const back = 0.04 + u * 0.42;
        const cr = u < 0.3 ? 3.2 : 9.0;
        const cg = u < 0.3 ? 4.0 : 3.4 - 1.6 * u;
        const cb = u < 0.3 ? 7.0 : 0.6;
        this._spawn(
          2,
          e[0] - a * back, e[1], e[2] - b * back,
          c.vx - a * 2.5, 0.25 * u, c.vz - b * 2.5,
          0.05 + 0.06 * (1 - u) + this._rnd() * 0.03,
          0.055 + 0.03 * u,
          0.10 + 0.06 * u,
          0.9 - 0.5 * u,
          cr, cg, cb,
          -a, 0.02, -b, 1,
        );
      }
    }
  }

  sparks(pos, intensity, n = Math.round(40 + 60 * intensity)) {
    const c = this.car;
    if (!c) return;
    for (let i = 0; i < n; i++) {
      const sx = this._rnd() * 2 - 1;
      const sy = this._rnd() * 2 - 1;
      const sz = this._rnd() * 2 - 1;
      const vx = c.vx * 0.55 + (this._rnd() * 2 - 1) * 5;
      const vy = 1 + this._rnd() * 4.5;
      const vz = c.vz * 0.55 + (this._rnd() * 2 - 1) * 5;
      this._spawn(
        3,
        pos[0] + sx * 0.2, pos[1] + sy * 0.15, pos[2] + sz * 0.2,
        vx, vy, vz,
        0.25 + this._rnd() * 0.55,
        0.014, 0.008, 1.0,
        14.0, 6.5, 1.6,
      );
    }
  }

  _emitSpray(x, y, z, vx, vz, yaw, k) {
    const ax = Math.sin(yaw), az = Math.cos(yaw);
    const bx = Math.cos(yaw), bz = -Math.sin(yaw);
    const side = this._rnd() > 0.5 ? 1 : -1;
    const rear = this._rnd() > 0.35;
    const o = rear ? -1.55 : 1.05;
    const px = x + bx * 0.8 * side + ax * o;
    const pz = z + bz * 0.8 * side + az * o;
    const s1 = this._rnd() * 2 - 1;
    const s2 = this._rnd() * 2 - 1;
    if (this._rnd() > 0.45) {
      const vf = 0.62 + this._rnd() * 0.2;
      const vs = 0.6 + this._rnd() * 1.8;
      this._spawn(
        1,
        px + s1 * 0.12, y + 0.06, pz + s2 * 0.12,
        vx * vf + bx * side * vs, 1.0 + this._rnd() * 2.6 * k, vz * vf + bz * side * vs,
        0.22 + this._rnd() * 0.34,
        0.05, 0.16 + this._rnd() * 0.16,
        0.42 * k,
        0.85, 0.88, 0.92,
      );
    } else {
      const vf = 0.55 + this._rnd() * 0.25;
      const mistEnd = this.fastMode ? 0.62 + this._rnd() * 0.46 : 0.85 + this._rnd() * 0.72;
      const mistAlpha = this.fastMode ? 0.20 * k : 0.15 * k;
      this._spawn(
        0,
        px + s1 * 0.2, y + 0.16, pz + s2 * 0.2,
        vx * vf + (this._rnd() * 2 - 1) * 0.8, 0.5 + this._rnd() * 1.0, vz * vf + (this._rnd() * 2 - 1) * 0.8,
        this.fastMode ? 0.36 + this._rnd() * 0.44 : 0.45 + this._rnd() * 0.6,
        0.20, mistEnd,
        mistAlpha,
        0.78, 0.82, 0.88,
      );
    }
  }

  step(dt) {
    if (!(dt > 0) || !this.enabled || !this.car) return;
    const c = this.car;
    const sp = Math.hypot(c.vx, c.vz);
    const wet = this.getWetness();
    const soil = c.surface === 'offroad' || c.surface === 'sand';
    const fx = Math.sin(c.yaw), fz = Math.cos(c.yaw);
    const rx = Math.cos(c.yaw), rz = -Math.sin(c.yaw);

    for (let w = 0; w < 4; w++) {
      this._wx[w] = c.x + rx * WHEEL_LOCAL_X[w] + fx * WHEEL_LOCAL_Z[w];
      this._wy[w] = c.y + 0.04;
      this._wz[w] = c.z + rz * WHEEL_LOCAL_X[w] + fz * WHEEL_LOCAL_Z[w];
    }

    const slip = c.drifting ? 0.35 + 0.65 * c.driftIntensity : 0;
    const lock = c.braking && c.longG < -0.55 && sp > 8 ? 0.55 : 0;
    const launch = c.longG > 0.75 && sp < 16 && sp > 0.5 ? 0.6 : 0;
    const rearSlip = Math.max(slip, launch);

    // 1. Dry-road tyre smoke
    if (c.grounded && !soil && wet < 0.25 && rearSlip > 0) {
      this._emAcc[0] += 150 * rearSlip * dt;
      while (this._emAcc[0] >= 1) {
        this._emAcc[0] -= 1;
        const wi = 2 + (this._rnd() > 0.5 ? 1 : 0);
        const iv = 0.42 + this._rnd() * 0.25;
        this._spawn(
          0,
          this._wx[wi] + (this._rnd() * 2 - 1) * 0.16,
          this._wy[wi] + 0.10,
          this._wz[wi] + (this._rnd() * 2 - 1) * 0.16,
          c.vx * iv + (this._rnd() * 2 - 1) * 0.9,
          0.5 + this._rnd() * 1.0,
          c.vz * iv + (this._rnd() * 2 - 1) * 0.9,
          0.9 + this._rnd() * 1.3,
          0.26, 1.5 + this._rnd() * 1.1,
          0.34 * (0.5 + 0.5 * rearSlip),
          0.78, 0.78, 0.80,
        );
      }
    }

    // 2. Off-road / beach dust plumes (low ground-hugging wake pushed laterally so car silhouette stays crisp!)
    if (c.grounded && soil && sp > 6) {
      const dustRate = this.fastMode ? Math.min(30, sp * 1.35) : Math.min(44, sp * 1.85);
      const speedK = Math.min(1.0, (sp - 6) / 28);
      this._emAcc[1] += dustRate * dt;
      while (this._emAcc[1] >= 1) {
        this._emAcc[1] -= 1;
        const isRight = this._rnd() > 0.5;
        const sideSign = isRight ? -1 : 1; // local +X is left (WHEEL_LOCAL_X[2]=+0.8, [3]=-0.8)
        const wi = isRight ? 3 : 2;
        const iv = 0.28 + this._rnd() * 0.22;
        const latOut = (0.45 + this._rnd() * 0.85) * sideSign;
        const backPush = -(0.6 + this._rnd() * 1.2);
        const spawnX = this._wx[wi] - fx * 0.28 + rx * sideSign * 0.10 + (this._rnd() * 2 - 1) * 0.12;
        const spawnZ = this._wz[wi] - fz * 0.28 + rz * sideSign * 0.10 + (this._rnd() * 2 - 1) * 0.12;
        this._spawn(
          0,
          spawnX,
          this._wy[wi] + 0.03,
          spawnZ,
          c.vx * iv + rx * latOut + fx * backPush + (this._rnd() * 2 - 1) * 0.35,
          0.08 + this._rnd() * 0.26,
          c.vz * iv + rz * latOut + fz * backPush + (this._rnd() * 2 - 1) * 0.35,
          0.55 + this._rnd() * 0.75,
          0.14, 0.46 + this._rnd() * 0.38,
          (0.09 + 0.045 * speedK),
          0.62, 0.48, 0.34,
        );
      }
    }

    // 3. Wet-asphalt dual-layer wheel spray (player + traffic within 70 m)
    if (wet > 0.25) {
      const sprayRate = this.fastMode ? 130 : 240;
      const trafficSprayRate = this.fastMode ? 36 : 65;
      if (c.grounded && !soil && sp > 9) {
        const k = Math.min(1, sp / 45) * wet;
        this._emAcc[2] += sprayRate * k * dt;
        while (this._emAcc[2] >= 1) {
          this._emAcc[2] -= 1;
          this._emitSpray(c.x, c.y, c.z, c.vx, c.vz, c.yaw, k);
        }
      }
      const tCars = this.traffic?.cars;
      if (tCars) {
        for (let i = 0; i < tCars.length; i++) {
          const t = tCars[i];
          const dx = t.x - c.x, dz = t.z - c.z;
          if (dx * dx + dz * dz > 70 * 70 || !(t.v > 6)) continue;
          const k = Math.min(0.8, t.v / 40) * wet;
          t._sp = (t._sp || 0) + trafficSprayRate * k * dt;
          while (t._sp >= 1) {
            t._sp -= 1;
            this._emitSpray(t.x, t.y, t.z, Math.sin(t.yaw) * t.v, Math.cos(t.yaw) * t.v, t.yaw, k);
          }
        }
      }
    }

    // 4. Advance & compact active particle pool in-place
    const P = this._pool;
    const dragSmoke = Math.exp(-1.9 * dt);
    const dragBallistic = Math.exp(-1.1 * dt);
    const dragUp = Math.exp(-0.9 * dt);
    let dst = 0;
    for (let i = 0; i < this._count; i++) {
      const o = i * P_STRIDE;
      const tNext = P[o + 10] + dt;
      if (tNext >= P[o + 11]) continue;
      P[o + 10] = tNext;
      const kind = P[o + 19];
      if (kind === 2) {
        P[o] += P[o + 3] * dt;
        P[o + 1] += P[o + 4] * dt;
        P[o + 2] += P[o + 5] * dt;
      } else {
        const dr = kind !== 0 ? dragBallistic : dragSmoke;
        P[o + 3] *= dr;
        P[o + 5] *= dr;
        P[o + 4] = kind !== 0 ? P[o + 4] - 9.8 * dt : P[o + 4] * dragUp;
        P[o] += P[o + 3] * dt;
        P[o + 1] += P[o + 4] * dt;
        P[o + 2] += P[o + 5] * dt;
        P[o + 20] += P[o + 21] * dt;
      }
      if (dst !== i) {
        const dOff = dst * P_STRIDE;
        for (let k = 0; k < P_STRIDE; k++) P[dOff + k] = P[o + k];
      }
      dst++;
    }
    this._count = dst;

    // 5. Record dry-asphalt tyre mark ring buffers
    this._markAcc[0] = lock * 0.7;
    this._markAcc[1] = lock * 0.7;
    this._markAcc[2] = Math.max(slip, lock, launch);
    this._markAcc[3] = this._markAcc[2];
    const allowMark = c.grounded && !soil && wet < 0.25;

    for (let w = 0; w < 4; w++) {
      const a = allowMark ? this._markAcc[w] * 0.8 : 0;
      const isLive = this._trkLive[w] !== 0;
      if (a <= 0 && !isLive) continue;

      const wx = this._wx[w], wz = this._wz[w];
      if (isLive && Math.hypot(wx - this._trkLastX[w], wz - this._trkLastZ[w]) < 0.22) continue;

      const gy = this.ground ? this.ground(wx, wz) : this._wy[w];
      const stepLen = isLive ? Math.hypot(wx - this._trkLastX[w], wz - this._trkLastZ[w]) : 0;
      this._trkTotalL[w] = isLive ? this._trkTotalL[w] + stepLen : 0;

      const cnt = this._trkCnt[w];
      let writeIdx;
      if (cnt < MAX_SEG) {
        writeIdx = (this._trkHead[w] + cnt) % MAX_SEG;
        this._trkCnt[w] = cnt + 1;
      } else {
        writeIdx = this._trkHead[w];
        this._trkHead[w] = (writeIdx + 1) % MAX_SEG;
      }
      const slot = w * MAX_SEG + writeIdx;
      this._trkX[slot] = wx;
      this._trkY[slot] = gy + 0.012;
      this._trkZ[slot] = wz;
      this._trkA[slot] = a;
      this._trkL[slot] = this._trkTotalL[w];
      this._trkBrk[slot] = isLive ? 0 : 1;
      this._trkLastX[w] = wx;
      this._trkLastZ[w] = wz;
      this._trkLive[w] = a > 0 ? 1 : 0;
      this._markDirty = true;
    }
  }

  _rebuildMarkVertices() {
    let n = 0;
    const v = this._vb;
    const put = (px, py, pz, a, u, l) => {
      const o = n * 6;
      v[o] = px; v[o + 1] = py; v[o + 2] = pz; v[o + 3] = a; v[o + 4] = u; v[o + 5] = l;
      n++;
    };

    for (let w = 0; w < 4; w++) {
      const cnt = this._trkCnt[w];
      if (cnt < 2) continue;
      const head = this._trkHead[w];
      const base = w * MAX_SEG;
      const idxAt = (j) => base + ((head + j) % MAX_SEG);

      for (let i = 1; i < cnt; i++) {
        const sA = idxAt(i - 1);
        const sB = idxAt(i);
        if (this._trkBrk[sB]) continue;
        if ((n + 6) * 6 > v.length) break;

        // Tangent miter normal at endpoint j (j = i-1 and j = i)
        let p0x, p0z, p1x, p1z;
        for (let end = 0; end < 2; end++) {
          const j = i - 1 + end;
          const sj = idxAt(j);
          const sPrev = this._trkBrk[sj] ? sj : idxAt(Math.max(0, j - 1));
          const sNext = (j + 1 < cnt && this._trkBrk[idxAt(j + 1)]) ? sj : idxAt(Math.min(cnt - 1, j + 1));
          const dx = this._trkX[sNext] - this._trkX[sPrev];
          const dz = this._trkZ[sNext] - this._trkZ[sPrev];
          const invL = 0.125 / (Math.hypot(dx, dz) || 1);
          if (end === 0) {
            p0x = dz * invL; p0z = -dx * invL;
          } else {
            p1x = dz * invL; p1z = -dx * invL;
          }
        }

        const ax = this._trkX[sA], ay = this._trkY[sA], az = this._trkZ[sA], aa = this._trkA[sA], al = this._trkL[sA];
        const bx = this._trkX[sB], by = this._trkY[sB], bz = this._trkZ[sB], ba = this._trkA[sB], bl = this._trkL[sB];

        put(ax - p0x, ay, az - p0z, aa, -1, al);
        put(ax + p0x, ay, az + p0z, aa,  1, al);
        put(bx + p1x, by, bz + p1z, ba,  1, bl);
        put(ax - p0x, ay, az - p0z, aa, -1, al);
        put(bx + p1x, by, bz + p1z, ba,  1, bl);
        put(bx - p1x, by, bz - p1z, ba, -1, bl);
      }
    }
    this._markVertCount = n;
    this._markDirty = false;
  }

  _packSortedPuffs() {
    const cnt = this._count;
    if (cnt === 0) return 0;
    const camPos = this.engine.camera.position;
    const cx = camPos[0], cy = camPos[1], cz = camPos[2];
    const P = this._pool;
    const idx = this._sortIdx;
    const dist = this._sortDist;

    for (let i = 0; i < cnt; i++) {
      const o = i * P_STRIDE;
      const dx = P[o] - cx, dy = P[o + 1] - cy, dz = P[o + 2] - cz;
      idx[i] = i;
      dist[i] = dx * dx + dy * dy + dz * dz;
    }

    // In-place Shell sort back-to-front (descending distance, 0 heap allocations)
    for (let gap = cnt >> 1; gap > 0; gap >>= 1) {
      for (let i = gap; i < cnt; i++) {
        const ti = idx[i];
        const td = dist[i];
        let j = i;
        while (j >= gap && dist[j - gap] < td) {
          dist[j] = dist[j - gap];
          idx[j] = idx[j - gap];
          j -= gap;
        }
        dist[j] = td;
        idx[j] = ti;
      }
    }

    const out = this._gpuPuffs;
    for (let i = 0; i < cnt; i++) {
      const o = idx[i] * P_STRIDE;
      const tNorm = P[o + 10] / P[o + 11];
      const s = P[o + 12] + (P[o + 13] - P[o + 12]) * Math.sqrt(tNorm);
      const a = P[o + 14] * Math.min(1, P[o + 10] / 0.05) * (1 - tNorm) ** 1.3;
      const hasDir = P[o + 9] > 0.5;
      const g = i * 16;
      out[g] = P[o];
      out[g + 1] = P[o + 1];
      out[g + 2] = P[o + 2];
      out[g + 3] = s;
      out[g + 4] = hasDir ? P[o + 6] : P[o + 3];
      out[g + 5] = hasDir ? P[o + 7] : P[o + 4];
      out[g + 6] = hasDir ? P[o + 8] : P[o + 5];
      out[g + 7] = tNorm;
      out[g + 8] = P[o + 15];
      out[g + 9] = P[o + 16];
      out[g + 10] = P[o + 17];
      out[g + 11] = a;
      out[g + 12] = P[o + 18];
      out[g + 13] = P[o + 19];
      out[g + 14] = P[o + 20];
      out[g + 15] = 0;
    }
    return cnt;
  }

  onAfterOpaque(enc, targetView) {
    if (!this.enabled || !this._pipePuff || !this.r.depthTex) return;
    const d = this.r.device;

    if (this.marksOn && this._markDirty) {
      this._rebuildMarkVertices();
      if (this._markVertCount > 0) {
        d.queue.writeBuffer(this._vbuf, 0, this._vb, 0, this._markVertCount * 6);
      }
    }

    const occCount = this.carOcclusion ? this.carOcclusion.prepareDraw() : 0;
    const nMark = (this.enabled && this.marksOn) ? this._markVertCount : 0;
    const nPuff = this.enabled ? this._packSortedPuffs() : 0;
    if (nPuff > 0) {
      d.queue.writeBuffer(this._pbuf, 0, this._gpuPuffs, 0, nPuff * 16);
      d.queue.writeBuffer(this._lbuf, 0, this._lightF32);
    }
    if (occCount === 0 && nMark === 0 && nPuff === 0) return;

    const curEnv = this.r.envTex;
    if ((nMark > 0 || nPuff > 0) && (this._boundDepth !== this.r.depthTex || this._boundEnv !== curEnv)) {
      this._boundDepth = this.r.depthTex;
      this._boundEnv = curEnv;
      const dv = this.r.depthView;
      const ev = curEnv.createView({ dimension: 'cube-array' });
      this._bgMark = d.createBindGroup({
        layout: this._pipeMark.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.r.frameUbo } },
          { binding: 1, resource: dv },
        ],
      });
      this._bgPuff = d.createBindGroup({
        layout: this._pipePuff.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.r.frameUbo } },
          { binding: 1, resource: dv },
          { binding: 2, resource: { buffer: this._pbuf } },
          { binding: 3, resource: { buffer: this._lbuf } },
          { binding: 4, resource: ev },
          { binding: 5, resource: this.r.envSampler || this.r.texSampler },
        ],
      });
    }

    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this.r.depthView, depthReadOnly: true },
    });
    rp.setViewport(0, 0, this.r.renderW, this.r.renderH, 0, 1);
    rp.setScissorRect(0, 0, this.r.renderW, this.r.renderH);
    if (occCount > 0) {
      this.carOcclusion.encodeInPass(rp, occCount);
    }
    if (nMark > 0) {
      rp.setPipeline(this._pipeMark);
      rp.setBindGroup(0, this._bgMark);
      rp.setVertexBuffer(0, this._vbuf);
      rp.draw(nMark);
    }
    if (nPuff > 0) {
      rp.setPipeline(this._pipePuff);
      rp.setBindGroup(0, this._bgPuff);
      rp.draw(6, nPuff);
    }
    rp.end();
  }

  dispose() {
    this._vbuf?.destroy();
    this._pbuf?.destroy();
    this._lbuf?.destroy();
  }
}
