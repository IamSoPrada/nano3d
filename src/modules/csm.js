/**
 * Nano3D Module: 3-Cascade Texel-Snapped Directional Shadow Maps (CSM).
 *
 * Eliminates shadow shimmering via rotation-invariant bounding spheres + texel snapping,
 * providing crisp near shadows (0..18m), medium (18..68m), and far open-world shadows (68..240m).
 */
import { mat4LookAt, mat4Mul, mat4OrthoWebGPU } from '../engine/math.js';

export class CSMPlugin {
  constructor(opts = {}) {
    this.mapSize = opts.mapSize ?? 1536;
    this.splits = opts.splits || [18, 68, 220];
    this.backPadding = opts.backPadding ?? 90;
    this.cacheFarCascades = opts.cacheFarCascades !== false;
    this.maxCascadesPerFrame = opts.maxCascadesPerFrame ?? 2;
    this.teleportDist = opts.teleportDist ?? 18;
    this.activeCascadeMask = 7;
    this.stepIndex = 0;
    this._lv = new Float32Array(16);
    this._lp = new Float32Array(16);
    this._cached = [new Float32Array(16), new Float32Array(16), new Float32Array(16)];
    this._cPos = [new Float32Array(3), new Float32Array(3), new Float32Array(3)];
    this._cRad = new Float32Array(3);
    this._prevCam = new Float32Array(3);
    this._prevSun = new Float32Array(3);
    this._prevAspect = 0;
    this._lastW = 0;
    this._lastH = 0;
    this._valid = false;
    this._step = 0;
  }

  async init(engine) {
    this.engine = engine;
    this._lastW = engine.renderer.width || 0;
    this._lastH = engine.renderer.height || 0;
    const d = engine.renderer.device;
    const tex = d.createTexture({
      size: [this.mapSize, this.mapSize, 3],
      format: 'depth16unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    engine.renderer.setShadowTextureArray(tex, 3);
    this._valid = false;
  }

  invalidate() {
    this._valid = false;
  }

  onShadowRebuilt() {
    this._valid = false;
  }

  onResize(_rw, _rh, w, h) {
    if (w && h && (w !== this._lastW || h !== this._lastH)) {
      this._lastW = w;
      this._lastH = h;
      this._valid = false;
    }
  }

  updateCascades(camera, sx, sy, sz, outMatrices, outSplits) {
    const fovRad = (camera.fov * Math.PI) / 180;
    const tanY = Math.tan(fovRad * 0.5);
    const tanX = tanY * camera.aspect;

    // Camera basis vectors in world space from view matrix (rows of view are right, up, -fwd)
    const v = camera.view;
    const fx = -v[2], fy = -v[6], fz = -v[10];
    const cx = camera.position[0], cy = camera.position[1], cz = camera.position[2];

    const planes = [camera.near, this.splits[0], this.splits[1], this.splits[2]];
    outSplits[0] = this.splits[0];
    outSplits[1] = this.splits[1];
    outSplits[2] = this.splits[2];
    outSplits[3] = 3;

    const camJump2 = (cx - this._prevCam[0]) ** 2 + (cy - this._prevCam[1]) ** 2 + (cz - this._prevCam[2]) ** 2;
    const sunDiff2 = (sx - this._prevSun[0]) ** 2 + (sy - this._prevSun[1]) ** 2 + (sz - this._prevSun[2]) ** 2;
    const aspectDiff = Math.abs(camera.aspect - this._prevAspect);
    const fullReset = !this.cacheFarCascades || !this._valid ||
      camJump2 > this.teleportDist * this.teleportDist || sunDiff2 > 1e-6 || aspectDiff > 1e-4;

    this._prevCam[0] = cx; this._prevCam[1] = cy; this._prevCam[2] = cz;
    this._prevSun[0] = sx; this._prevSun[1] = sy; this._prevSun[2] = sz;
    this._prevAspect = camera.aspect;

    const singleMode = this.cacheFarCascades && this.maxCascadesPerFrame <= 1;
    let mask;
    if (fullReset) {
      mask = 7;
      this._valid = true;
      this._step = 0;
      this.stepIndex = 0;
    } else if (singleMode) {
      // 6-frame 120 FPS schedule (strictly 1 cascade/frame in peak AND average): 0, 1, 0, 0, 2, 0
      const s = this._step % 6;
      this._step = (s + 1) % 6;
      this.stepIndex = s === 3 ? 3 : (s & 3);
      mask = s === 1 ? 2 : s === 4 ? 4 : 1;
    } else {
      // 4-frame 60 FPS far-cascade schedule (at most 2 cascades/frame): 0+1, 0+2, 0+1, 0
      const s = this._step & 3;
      this._step = (s + 1) & 3;
      this.stepIndex = this._step;
      mask = s === 0 ? 3 : s === 1 ? 5 : s === 2 ? 3 : 1;
    }

    const centers = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const baseRadii = [0, 0, 0];
    const padRadii = [0, 0, 0];
    for (let c = 0; c < 3; c++) {
      const z0 = planes[c], z1 = planes[c + 1];
      const zMid = 0.5 * (z0 + z1);
      centers[c][0] = cx + fx * zMid;
      centers[c][1] = cy + fy * zMid;
      centers[c][2] = cz + fz * zMid;
      const farH = z1 * tanY, farW = z1 * tanX, dx = z1 - zMid;
      const baseR = Math.ceil(Math.sqrt(dx * dx + farW * farW + farH * farH) * 2) * 0.5;
      baseRadii[c] = baseR;
      const pad = !this.cacheFarCascades
        ? 1.0
        : (c === 0 ? (singleMode ? 1.08 : 1.0) : (c === 1 ? (singleMode ? 1.12 : 1.09) : (singleMode ? 1.18 : 1.16)));
      padRadii[c] = Math.ceil(baseR * pad * 2) * 0.5;
    }

    // Coverage guard: if fast camera yaw/motion pushed a skipped slice outside its padded cached sphere, refresh it
    if (!fullReset) {
      const covered = (c) => {
        const p = this._cPos[c], q = centers[c];
        return Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) + baseRadii[c] <= this._cRad[c];
      };
      if (singleMode) {
        // Keep peak strictly at 1 cascade/frame by prioritizing the nearest uncovered cascade
        if (!covered(0)) mask = 1;
        else if (!covered(1)) mask = 2;
        else if (!covered(2)) mask = 4;
      } else {
        const c1Ok = covered(1), c2Ok = covered(2);
        if (!(mask & 2) && !c1Ok) mask = (mask === 5 && c2Ok) ? 3 : (mask | 2);
        if (!(mask & 4) && !c2Ok) mask = (mask === 3 && c1Ok) ? 5 : (mask | 4);
      }
    }

    const upX = Math.abs(sy) > 0.98 ? 1 : 0;
    const upY = Math.abs(sy) > 0.98 ? 0 : 1;
    const halfTex = this.mapSize * 0.5;

    for (let c = 0; c < 3; c++) {
      if (!(mask & (1 << c))) {
        // Keep the exact matrix with which this cached shadow layer was rendered (zero shadow swimming!)
        outMatrices[c].set(this._cached[c]);
        continue;
      }
      const centerX = centers[c][0], centerY = centers[c][1], centerZ = centers[c][2];
      const radius = padRadii[c];
      const depthSpan = radius * 2 + this.backPadding;
      const eyeX = centerX + sx * (radius + this.backPadding);
      const eyeY = centerY + sy * (radius + this.backPadding);
      const eyeZ = centerZ + sz * (radius + this.backPadding);

      mat4LookAt(this._lv, eyeX, eyeY, eyeZ, centerX, centerY, centerZ, upX, upY, 0);
      mat4OrthoWebGPU(this._lp, -radius, radius, -radius, radius, 0.5, depthSpan + radius);
      mat4Mul(outMatrices[c], 0, this._lp, 0, this._lv, 0);

      // Texel snapping in NDC space (prevents shadow edge swimming during camera motion!)
      const m = outMatrices[c];
      const ox = m[12] * halfTex, oy = m[13] * halfTex;
      m[12] += (Math.round(ox) - ox) / halfTex;
      m[13] += (Math.round(oy) - oy) / halfTex;

      this._cached[c].set(m);
      this._cPos[c][0] = centerX; this._cPos[c][1] = centerY; this._cPos[c][2] = centerZ;
      this._cRad[c] = radius;
    }

    this.activeCascadeMask = mask;
    return mask;
  }
}
