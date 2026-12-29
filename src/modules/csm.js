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
    this._lv = new Float32Array(16);
    this._lp = new Float32Array(16);
  }

  async init(engine) {
    this.engine = engine;
    const d = engine.renderer.device;
    const tex = d.createTexture({
      size: [this.mapSize, this.mapSize, 3],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    engine.renderer.setShadowTextureArray(tex, 3);
  }

  updateCascades(camera, sx, sy, sz, outMatrices, outSplits) {
    const fovRad = (camera.fov * Math.PI) / 180;
    const tanY = Math.tan(fovRad * 0.5);
    const tanX = tanY * camera.aspect;

    // Camera basis vectors in world space from view matrix (rows of view are right, up, -fwd)
    const v = camera.view;
    const rx = v[0], ry = v[4], rz = v[8];
    const ux = v[1], uy = v[5], uz = v[9];
    const fx = -v[2], fy = -v[6], fz = -v[10];
    const cx = camera.position[0], cy = camera.position[1], cz = camera.position[2];

    const planes = [camera.near, this.splits[0], this.splits[1], this.splits[2]];
    outSplits[0] = this.splits[0];
    outSplits[1] = this.splits[1];
    outSplits[2] = this.splits[2];
    outSplits[3] = 3;

    for (let c = 0; c < 3; c++) {
      const z0 = planes[c], z1 = planes[c + 1];
      // Exact rotation-invariant bounding sphere of the frustum slice [z0, z1]
      const zMid = 0.5 * (z0 + z1);
      const centerX = cx + fx * zMid;
      const centerY = cy + fy * zMid;
      const centerZ = cz + fz * zMid;

      const farH = z1 * tanY, farW = z1 * tanX;
      const dx = z1 - zMid;
      const radius = Math.ceil(Math.sqrt(dx * dx + farW * farW + farH * farH) * 2) * 0.5;

      const upX = Math.abs(sy) > 0.98 ? 1 : 0;
      const upY = Math.abs(sy) > 0.98 ? 0 : 1;
      const depthSpan = radius * 2 + this.backPadding;
      const eyeX = centerX + sx * (radius + this.backPadding);
      const eyeY = centerY + sy * (radius + this.backPadding);
      const eyeZ = centerZ + sz * (radius + this.backPadding);

      mat4LookAt(this._lv, eyeX, eyeY, eyeZ, centerX, centerY, centerZ, upX, upY, 0);
      mat4OrthoWebGPU(this._lp, -radius, radius, -radius, radius, 0.5, depthSpan + radius);
      mat4Mul(outMatrices[c], 0, this._lp, 0, this._lv, 0);

      // Texel snapping in NDC space (prevents shadow edge swimming during camera motion!)
      const m = outMatrices[c];
      const halfTex = this.mapSize * 0.5;
      const ox = m[12] * halfTex, oy = m[13] * halfTex;
      m[12] += (Math.round(ox) - ox) / halfTex;
      m[13] += (Math.round(oy) - oy) / halfTex;
    }
  }
}
