/**
 * Nano Horizon — photo mode: frozen world, free orbit camera and depth of field.
 *
 * `DepthOfFieldPlugin` gathers the HDR image along a golden-angle spiral that turns every frame, and TAA averages
 * the result. It costs nothing while the photo mode is off. The whole car stays sharp (`SUBJECT_HALF_DEPTH`).
 * `onAfterAO` blurs the half-resolution AO the same way, which would otherwise draw sharp edges back.
 */

const SUBJECT_HALF_DEPTH = 2.4;
// Above the 1e-5 s at which TAA treats a frame as frozen and stops reprojecting, so the camera can move in a still world
const PAUSED_DT = 2e-5;

export const dofShader = (format, scale) => /* wgsl */ `
struct Dof {
  size: vec2f,    // render size in full-resolution pixels
  focus: f32,
  aperture: f32,  // blur radius in pixels of an infinitely far point
  depthA: f32,
  depthB: f32,
  maxRadius: f32,
  seed: f32,
}
@group(0) @binding(0) var<uniform> dof: Dof;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var srcTex: texture_2d<f32>;
@group(0) @binding(3) var outTex: texture_storage_2d<${format}, write>;

const SCALE = ${scale};

fn viewDist(p: vec2i) -> f32 {
  let q = clamp(p * SCALE, vec2i(0), vec2i(dof.size) - 1);
  return dof.depthB / (textureLoad(depthTex, q, 0) + dof.depthA);
}
fn blurRadius(z: f32) -> f32 {
  let off = max(0.0, abs(z - dof.focus) - ${SUBJECT_HALF_DEPTH});
  return min(dof.aperture * off / max(z, 0.1), dof.maxRadius) / f32(SCALE);
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3u) {
  let dim = vec2i(dof.size) / SCALE;
  let ip = vec2i(gid.xy);
  if (any(ip >= dim)) { return; }
  let z0 = viewDist(ip);
  let r0 = blurRadius(z0);
  let src = textureLoad(srcTex, ip, 0);
  var acc = src;
  var total = 1.0;
  let turn = 6.2831853 * fract(52.9829189 * fract(dot(vec2f(ip) + 5.588238 * dof.seed, vec2f(0.06711056, 0.00583715))));
  let reach = dof.maxRadius / f32(SCALE);
  for (var i = 0; i < 56; i++) {
    let r = reach * sqrt((f32(i) + 0.5) / 56.0);
    let a = turn + f32(i) * 2.3999632;
    let q = ip + vec2i(round(vec2f(cos(a), sin(a)) * r));
    if (any(q < vec2i(0)) || any(q >= dim)) { continue; }
    let z = viewDist(q);
    var rq = blurRadius(z);
    // What lies behind must not spread over a sharper surface in front of it
    if (z > z0) { rq = min(rq, r0); }
    let s = min(textureLoad(srcTex, q, 0), vec4f(40.0));
    acc += mix(acc / total, s, smoothstep(r - 1.0, r + 1.0, rq));
    total += 1.0;
  }
  let c = acc / total;
  textureStore(outTex, ip, ${scale === 1 ? 'vec4f(c.rgb, src.a)' : 'c'});
}
`;

export class DepthOfFieldPlugin {
  constructor() {
    this.requiresHDR = true;
    this.enabled = false;
    this.focus = 7;
    this.strength = 0.5; // 0..1
    this._f = new Float32Array(8);
    this._frame = 0;
    this._targets = null;
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const target = async (format, scale) => {
      const mod = d.createShaderModule({ label: `dof ${format}`, code: dofShader(format, scale) });
      const pipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'cs' } });
      return { format, scale, pipe, scratch: null, bg: null, bound: null };
    };
    this._targets = await Promise.all([target('rgba16float', 1), target('rgba8unorm', 2)]);
    this._ub = d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  onResize() {
    this.release();
  }

  /** Frees the screen-sized copies, they are needed only in the photo mode */
  release() {
    for (const t of this._targets || []) {
      t.scratch?.destroy();
      t.out?.destroy();
      t.scratch = t.out = t.bg = t.bound = null;
    }
  }

  onAfterOpaque(enc, _targetView, _depthTex, _scene, camera) {
    if (!this.enabled || this.strength <= 0 || !this._targets) return;
    const r = this.r, f = this._f;
    const a = camera.near / (camera.far - camera.near);
    f[0] = r.renderW; f[1] = r.renderH;
    f[2] = this.focus;
    f[3] = this.strength * r.renderH * 0.03;
    f[4] = a; f[5] = a * camera.far;
    f[6] = Math.max(1, f[3]);
    f[7] = this._frame++ & 63;
    r.device.queue.writeBuffer(this._ub, 0, f);
    this._run(enc, this._targets[0], r.hdrTex);
  }

  onAfterAO(enc, aoTex) {
    if (this.enabled && this.strength > 0 && this._targets) this._run(enc, this._targets[1], aoTex);
  }

  _run(enc, t, tex) {
    const r = this.r;
    if (t.bound !== tex) {
      t.scratch?.destroy();
      t.out?.destroy();
      t.scratch = r.device.createTexture({
        label: 'dofSrc', size: [tex.width, tex.height], format: t.format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      t.out = r.device.createTexture({
        label: 'dofOut', size: [tex.width, tex.height], format: t.format,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      t.bound = tex;
      t.bg = r.device.createBindGroup({
        layout: t.pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this._ub } },
          { binding: 1, resource: r.depthTex.createView() },
          { binding: 2, resource: t.scratch.createView() },
          { binding: 3, resource: t.out.createView() },
        ],
      });
    }
    const w = Math.min(tex.width, Math.floor(r.renderW / t.scale));
    const h = Math.min(tex.height, Math.floor(r.renderH / t.scale));
    enc.copyTextureToTexture({ texture: tex }, { texture: t.scratch }, [w, h]);
    const cp = enc.beginComputePass({ label: 'dof' });
    cp.setPipeline(t.pipe);
    cp.setBindGroup(0, t.bg);
    cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    cp.end();
    enc.copyTextureToTexture({ texture: t.out }, { texture: tex }, [w, h]);
  }

  dispose() {
    this.release();
    this._ub?.destroy();
    this._targets = null;
  }
}

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

/**
 * @param {object} opts
 * @param {(x: number, z: number) => number} opts.groundY
 * @param {(on: boolean) => void} opts.onToggle
 */
export function createPhotoMode({ engine, dof, getCar, groundY, onToggle }) {
  const step = engine.step.bind(engine);
  const photo = {
    on: false, yaw: 0, pitch: 0.1, dist: 7, fov: 40,
    toggle(on = !photo.on) {
      if (on === photo.on) return;
      photo.on = dof.enabled = on;
      if (on) {
        // Start from where the game camera is
        const p = engine.camera.position, c = getCar();
        const dx = p[0] - c.x, dy = p[1] - (c.y + 0.6), dz = p[2] - c.z;
        photo.dist = clamp(Math.hypot(dx, dy, dz), 3, 20);
        photo.yaw = Math.atan2(dx, dz);
        photo.pitch = clamp(Math.atan2(dy, Math.hypot(dx, dz)), -0.1, 1.3);
      } else dof.release();
      onToggle(on);
    },
    drag(dx, dy) {
      photo.yaw -= dx * 0.005;
      photo.pitch = clamp(photo.pitch + dy * 0.004, -0.1, 1.3);
    },
    zoom(delta) {
      photo.dist = clamp(photo.dist * Math.exp(delta * 0.0012), 3, 20);
    },
    update() {
      const c = getCar(), cam = engine.camera, cp = Math.cos(photo.pitch);
      const x = c.x + Math.sin(photo.yaw) * cp * photo.dist;
      const z = c.z + Math.cos(photo.yaw) * cp * photo.dist;
      const y = Math.max(c.y + 0.6 + Math.sin(photo.pitch) * photo.dist, groundY(x, z) + 0.25);
      cam.up.set([0, 1, 0]);
      cam.fov = photo.fov;
      cam.position.set([x, y, z]);
      cam.target.set([c.x, c.y + 0.6, c.z]);
      dof.focus = Math.hypot(x - c.x, y - c.y - 0.6, z - c.z);
    },
  };
  engine.step = (dt) => step(photo.on || photo.frozen ? Math.min(dt, PAUSED_DT) : dt);
  return photo;
}
