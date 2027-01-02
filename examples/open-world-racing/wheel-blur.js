/**
 * Nano Horizon — rotational motion blur of spinning wheels (`WheelBlurPlugin`).
 *
 * TAAPlugin blurs along a straight screen vector, which cannot describe a wheel that turns 40-70 degrees
 * per frame. Here every wheel pixel is averaged along the arc it travels while the shutter is open.
 * What stands still behind the spokes (brake caliper, suspension) keeps its place and shows through them.
 *
 * Runs in `onAfterOpaque`, after tyre smoke and other blended passes, because smoke drawn later would show the
 * sharp spokes in front of it. Compute over the screen rectangle of each wheel: the cost follows the size of the
 * wheels on screen, not the resolution. HDR alpha (diffuse albedo for GI) is averaged the same way.
 * `onAfterAO` repeats it for the half-resolution AO, which would otherwise draw the sharp spokes back.
 */

const MAX_WHEELS = 12;
const STRIDE = 256;
const MIN_PIXEL_RADIUS = 7;
const MAX_ARC = Math.PI * 0.4; // One spoke step of a 5-spoke rim: a longer arc looks the same
const MIN_ARC = 0.02;
const MAX_RANGE = 60;

/** `scale` is the pixel step of the blurred texture: 1 for HDR colour, 2 for half-resolution AO. */
export const wheelBlurShader = (format, scale) => /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct Wheel {
  hub: vec4f,   // xyz, w = tyre radius
  axis: vec4f,  // outward axle, w = half width
  up: vec4f,    // w = blur arc in radians
  fwd: vec4f,   // w = 1 when the camera sees the outer side
  rect: vec4u,  // x, y, width, height in pixels
  info: vec4u,  // x = instance slot, y = frame
}
@group(0) @binding(0) var<uniform> F: FrameUniforms;
@group(0) @binding(1) var<uniform> W: Wheel;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var visTex: texture_2d<u32>;
@group(0) @binding(4) var<storage, read> drawQueue: array<vec2u>;
@group(0) @binding(5) var srcTex: texture_2d<f32>;
@group(0) @binding(6) var outTex: texture_storage_2d<${format}, write>;

const TAPS = 20;
const SCALE = ${scale};

fn worldAt(px: vec2f, z: f32) -> vec3f {
  let uv = px / F.screenParams.xy;
  let h = F.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  return h.xyz / h.w;
}

/** World to wheel space: x along the axle (outward), y and z in the wheel plane */
fn toWheel(p: vec3f) -> vec3f {
  let d = p - W.hub.xyz;
  return vec3f(dot(d, W.axis.xyz), dot(d, W.up.xyz), dot(d, W.fwd.xyz));
}

fn isWheel(ip: vec2i) -> bool {
  let v = textureLoad(visTex, ip, 0).r;
  if (v == 0xffffffffu) { return false; }
  return drawQueue[v >> 7u].x == W.info.x;
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy * u32(SCALE) >= W.rect.zw)) { return; }
  let ip = vec2i(gid.xy * u32(SCALE) + W.rect.xy);
  let z = textureLoad(depthTex, ip, 0);
  if (z <= 0.0) { return; }
  let R = W.hub.w;
  let halfW = W.axis.w;
  let cam = F.camPosTime.xyz;
  let pos = worldAt(vec2f(ip) + 0.5, z);
  let local = toWheel(pos);
  let own = isWheel(ip);
  if (own && (length(local.yz) > R + 0.006 || abs(local.x) > halfW * 1.25)) { return; }

  // Spokes are treated as a flat ring at the rim face, everything else turns on its own radius
  let faceX = halfW * 0.75;
  let ray = pos - cam;
  let c = toWheel(cam);
  let dirX = dot(ray, W.axis.xyz);
  var tFace = -1.0;
  if (W.fwd.w > 0.5 && dirX < -1e-4) { tFace = (faceX - c.x) / dirX; }
  let onFace = toWheel(cam + ray * tFace);
  let slack = 0.07 / max(length(ray), 0.1);
  let rim = tFace > 0.0 && length(onFace.yz) < R * 0.68 && tFace < 1.0 + slack;
  if (!rim && !own) { return; }

  let base = select(local, vec3f(faceX, onFace.yz), rim);
  let r = length(base.yz);
  let a0 = atan2(base.z, base.y);
  let noise = fract(52.9829189 * fract(dot(vec2f(ip), vec2f(0.06711056, 0.00583715))) + f32(W.info.y & 63u) * 0.61803399);

  var spokes = vec4f(0.0);
  var nSpokes = 0.0;
  var turning = vec4f(0.0);
  var nTurning = 0.0;
  var nStill = 0.0;
  // Nearest thing seen between the spokes on either side: colour, distance, 1 = stands still
  var side = array<vec4f, 2>(vec4f(0.0), vec4f(0.0));
  var dist = vec2f(1e3);
  var still = vec2f(0.0);

  for (var i = 0; i < TAPS; i++) {
    let da = ((f32(i) + noise) / f32(TAPS) - 0.5) * W.up.w;
    let a = a0 + da;
    let wp = W.hub.xyz + W.axis.xyz * base.x + (W.up.xyz * cos(a) + W.fwd.xyz * sin(a)) * r;
    let clip = F.viewProj * vec4f(wp, 1.0);
    if (clip.w <= 0.01) { continue; }
    let q = vec2i(floor(vec2f(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5) * F.screenParams.xy));
    let k = q - vec2i(W.rect.xy);
    if (any(k < vec2i(0)) || any(k >= vec2i(W.rect.zw))) { continue; }
    let zs = textureLoad(depthTex, q, 0);
    if (zs <= 0.0) { continue; }
    let ws = worldAt(vec2f(q) + 0.5, zs);
    let mine = isWheel(q);
    let gap = distance(ws, cam) - distance(wp, cam);
    if (!rim) {
      if (mine && abs(gap) < 0.05) { turning += textureLoad(srcTex, k / SCALE, 0); nTurning += 1.0; }
      continue;
    }
    if (gap < -0.07) { continue; } // Hidden by the body or by the tyre
    let col = textureLoad(srcTex, k / SCALE, 0);
    if (mine && toWheel(ws).x > halfW * 0.3) {
      spokes += col;
      nSpokes += 1.0;
      continue;
    }
    let s = select(0, 1, da > 0.0);
    if (abs(da) < dist[s]) {
      dist[s] = abs(da);
      side[s] = col;
      still[s] = select(1.0, 0.0, mine);
    }
    if (mine) { turning += col; nTurning += 1.0; } else { nStill += 1.0; }
  }

  let total = nSpokes + nTurning + nStill;
  if (total < 1.0) { return; }
  var behind = vec4f(0.0);
  if (nTurning + nStill > 0.0) {
    let avg = turning / max(nTurning, 1.0);
    if (rim) {
      let b0 = mix(avg, side[0], still[0]);
      let b1 = mix(avg, side[1], still[1]);
      behind = mix(b0, b1, dist[0] / (dist[0] + dist[1]));
      // The pixel itself already shows what stands behind the spokes
      if (!own) { behind = textureLoad(srcTex, vec2i(gid.xy), 0); }
    } else {
      behind = avg;
    }
  }
  textureStore(outTex, vec2i(gid.xy), (spokes + behind * (nTurning + nStill)) / total);
}
`;

export class WheelBlurPlugin {
  /**
   * @param {object} opts
   * @param {() => { wheels: number[], offsets: {x: number, radius?: number}[], radius: number, spin: number }} opts.player
   * @param {{ cars: object[] }} opts.traffic
   * @param {() => boolean} [opts.active] Lets a quality preset switch the blur off
   * @param {number} [opts.shutter=0.8] Part of the frame during which the shutter is open
   */
  constructor({ player, traffic, active = () => true, shutter = 0.8 }) {
    this.requiresHDR = true;
    this.enabled = true;
    this.shutter = shutter;
    this.player = player;
    this.traffic = traffic;
    this.active = active;
    this._buf = new ArrayBuffer(STRIDE);
    this._f = new Float32Array(this._buf);
    this._u = new Uint32Array(this._buf);
    this._lastSpin = NaN;
    this._omegaDt = 0;
    this._dt = 1 / 60;
    this._frame = 0;
    this._rects = new Int32Array(MAX_WHEELS * 4);
    this._count = 0;
    this._color = null;
    this._ao = null;
  }

  async init(engine) {
    this.r = engine.renderer;
    this.scene = engine.scene;
    const d = this.r.device;
    const C = GPUShaderStage.COMPUTE;
    const target = async (format, scale) => {
      const mod = d.createShaderModule({ label: `wheelBlur ${format}`, code: wheelBlurShader(format, scale) });
      const info = await mod.getCompilationInfo();
      for (const m of info.messages) if (m.type === 'error') throw new Error(`WheelBlur WGSL L${m.lineNum}: ${m.message}`);
      const bgl = d.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 96 } },
          { binding: 2, visibility: C, texture: { sampleType: 'depth' } },
          { binding: 3, visibility: C, texture: { sampleType: 'uint' } },
          { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 5, visibility: C, texture: { sampleType: 'unfilterable-float' } },
          { binding: 6, visibility: C, storageTexture: { access: 'write-only', format } },
        ],
      });
      const pipe = await d.createComputePipelineAsync({
        layout: d.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module: mod, entryPoint: 'cs' },
      });
      return { format, scale, bgl, pipe, scratch: null, out: null, sw: 0, sh: 0, bg: null, bound: null };
    };
    [this._color, this._ao] = await Promise.all([target('rgba16float', 1), target('rgba8unorm', 2)]);
    this._ub = d.createBuffer({ size: STRIDE * MAX_WHEELS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  onResize() {
    if (this._ao) this._color.bg = this._ao.bg = null;
  }

  /** Writes one wheel into the uniform buffer if it turns fast enough and is large enough on screen */
  _addWheel(entityId, sideSign, radius, arc) {
    if (this._count >= MAX_WHEELS || arc < MIN_ARC || entityId === undefined) return;
    const sc = this.scene, r = this.r, s = entityId & 0xfffff;
    const x = sc.px[s], y = sc.py[s], z = sc.pz[s];
    const vp = r._frameF32;
    const w = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
    if (w < radius) return;
    const rw = r.renderW, rh = r.renderH;
    const sx = ((vp[0] * x + vp[4] * y + vp[8] * z + vp[12]) / w * 0.5 + 0.5) * rw;
    const sy = (0.5 - (vp[1] * x + vp[5] * y + vp[9] * z + vp[13]) / w * 0.5) * rh;
    // Rows 0 and 1 of the view-projection carry the focal lengths; the wheel fits a sphere of 1.1 radius
    const reach = (radius * 1.1) / (w - radius * 0.9);
    const ex = reach * Math.hypot(vp[0], vp[4], vp[8]) * 0.5 * rw;
    const ey = reach * Math.hypot(vp[1], vp[5], vp[9]) * 0.5 * rh;
    if (ey < MIN_PIXEL_RADIUS) return;
    // Even origin, so that the half-resolution AO lines up
    const x0 = Math.max(0, Math.floor(sx - ex)) & ~1, y0 = Math.max(0, Math.floor(sy - ey)) & ~1;
    const x1 = Math.min(rw, Math.ceil(sx + ex)), y1 = Math.min(rh, Math.ceil(sy + ey));
    if (x1 - x0 < 2 || y1 - y0 < 2) return;

    const qx = sc.rx[s], qy = sc.ry[s], qz = sc.rz[s], qw = sc.rw[s];
    const f = this._f, u = this._u;
    f[0] = x; f[1] = y; f[2] = z; f[3] = radius;
    f[4] = (1 - 2 * (qy * qy + qz * qz)) * sideSign;
    f[5] = 2 * (qx * qy + qw * qz) * sideSign;
    f[6] = 2 * (qx * qz - qw * qy) * sideSign;
    f[7] = radius * 0.38;
    f[8] = 2 * (qx * qy - qw * qz);
    f[9] = 1 - 2 * (qx * qx + qz * qz);
    f[10] = 2 * (qy * qz + qw * qx);
    f[11] = Math.min(arc, MAX_ARC);
    f[12] = 2 * (qx * qz + qw * qy);
    f[13] = 2 * (qy * qz - qw * qx);
    f[14] = 1 - 2 * (qx * qx + qy * qy);
    const cam = this._cam;
    f[15] = (cam[0] - x) * f[4] + (cam[1] - y) * f[5] + (cam[2] - z) * f[6] > f[7] ? 1 : 0;
    u[16] = x0; u[17] = y0; u[18] = x1 - x0; u[19] = y1 - y0;
    u[20] = s; u[21] = this._frame;
    const i = this._count++;
    this._rects.set(u.subarray(16, 20), i * 4);
    r.device.queue.writeBuffer(this._ub, i * STRIDE, this._buf, 0, 96);
  }

  _collect(camera, dt) {
    this._count = 0;
    this._cam = camera.position;
    const p = this.player();
    // A paused frame (dt = 0, or 2e-5 in the photo mode) keeps the blur of the last moving one
    if (dt > 5e-5) {
      const turned = Math.abs(p.spin - this._lastSpin);
      this._omegaDt = turned < 20 ? turned : 0; // A garage switch or reset is not a turn
      this._lastSpin = p.spin;
      this._dt = dt;
      this._frame++;
    }
    for (let i = 0; i < 4; i++) {
      const o = p.offsets[i];
      this._addWheel(p.wheels[i], Math.sign(o.x) || 1, o.radius || p.radius, this._omegaDt * this.shutter);
    }
    const cars = this.traffic?.cars || [];
    const cx = this._cam[0], cz = this._cam[2];
    for (let i = 0; i < cars.length && this._count < MAX_WHEELS; i++) {
      const c = cars[i];
      if ((c.x - cx) ** 2 + (c.z - cz) ** 2 > MAX_RANGE * MAX_RANGE) continue;
      const arc = (Math.abs(c.v) / c.wheelRadius) * this._dt * this.shutter;
      for (let w = 0; w < 4; w++) this._addWheel(c.wheelIds[w], Math.sign(c.wheelOffsets[w].x) || 1, c.wheelRadius, arc);
    }
  }

  onAfterOpaque(enc, _targetView, _depthTex, _scene, camera, dt) {
    const r = this.r;
    this._count = 0;
    if (!this.enabled || !this._ao || !r.hdrTex || !r.visTex || !this.active()) return;
    this._collect(camera, dt);
    this._run(enc, this._color, r.hdrTex);
  }

  onAfterAO(enc, aoTex) {
    this._run(enc, this._ao, aoTex);
  }

  _run(enc, t, tex) {
    if (!this._count) return;
    const r = this.r, rects = this._rects, k = t.scale;
    let mw = 0, mh = 0;
    for (let i = 0; i < this._count; i++) {
      mw = Math.max(mw, rects[i * 4 + 2]);
      mh = Math.max(mh, rects[i * 4 + 3]);
    }
    if (mw > t.sw * k || mh > t.sh * k) {
      t.scratch?.destroy();
      t.out?.destroy();
      t.sw = Math.max(t.sw, Math.ceil(mw / k / 128) * 128);
      t.sh = Math.max(t.sh, Math.ceil(mh / k / 128) * 128);
      t.scratch = r.device.createTexture({
        label: 'wheelBlurSrc', size: [t.sw, t.sh], format: t.format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
      });
      t.out = r.device.createTexture({
        label: 'wheelBlurOut', size: [t.sw, t.sh], format: t.format,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
      });
      t.bg = null;
    }
    if (!t.bg || t.bound !== tex) {
      t.bound = tex;
      t.bg = r.device.createBindGroup({
        layout: t.bgl,
        entries: [
          { binding: 0, resource: { buffer: r.frameUbo } },
          { binding: 1, resource: { buffer: this._ub, size: 96 } },
          { binding: 2, resource: r.depthTex.createView() },
          { binding: 3, resource: r.visTex.createView() },
          { binding: 4, resource: { buffer: r.visAndOccBuf } },
          { binding: 5, resource: t.scratch.createView() },
          { binding: 6, resource: t.out.createView() },
        ],
      });
    }
    for (let i = 0; i < this._count; i++) {
      const x = rects[i * 4] / k, y = rects[i * 4 + 1] / k;
      // The AO texture is floor(size / 2), so an odd last column has no AO texel
      const w = Math.min(Math.ceil(rects[i * 4 + 2] / k), tex.width - x);
      const h = Math.min(Math.ceil(rects[i * 4 + 3] / k), tex.height - y);
      if (w < 1 || h < 1) continue;
      enc.copyTextureToTexture({ texture: tex, origin: [x, y] }, { texture: t.scratch }, [w, h]);
      enc.copyTextureToTexture({ texture: t.scratch }, { texture: t.out }, [w, h]);
      const cp = enc.beginComputePass({ label: 'wheelBlur' });
      cp.setPipeline(t.pipe);
      cp.setBindGroup(0, t.bg, [i * STRIDE]);
      cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      cp.end();
      enc.copyTextureToTexture({ texture: t.out }, { texture: tex, origin: [x, y] }, [w, h]);
    }
  }

  dispose() {
    this._ub?.destroy();
    for (const t of [this._color, this._ao]) { t?.scratch?.destroy(); t?.out?.destroy(); }
    this._ub = this._color = this._ao = null;
  }
}
