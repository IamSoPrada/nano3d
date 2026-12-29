/**
 * Nano3D Module: Zero-WASM Physics Broadphase, Capsule Character Controller & Rapier/Jolt Zero-Alloc Bridge.
 */
import { SpatialWorld } from '../extras/physics-lite.js';

export { SpatialWorld };

/**
 * Production 3D Capsule Character Controller (zero WASM):
 * Handles gravity, jump + coyote time, smooth wall sliding against SpatialWorld AABBs,
 * automatic stair step-up, and custom terrain height callbacks.
 */
export class CapsuleController {
  constructor(world, opts = {}) {
    this.world = world;
    this.position = new Float32Array(opts.position || [0, 0, 0]);
    this.velocity = new Float32Array([0, 0, 0]);
    this.radius = opts.radius ?? 0.42;
    this.height = opts.height ?? 1.85;
    this.stepHeight = opts.stepHeight ?? 0.45;
    this.gravity = opts.gravity ?? 24.0;
    this.jumpSpeed = opts.jumpSpeed ?? 8.5;
    this.moveSpeed = opts.moveSpeed ?? 8.0;
    this.groundHeightFn = opts.groundHeightFn || (() => 0);
    this.layerMask = opts.layerMask ?? 0xffffffff;
    this.grounded = false;
    this._coyote = 0;
  }

  /**
   * Advances character physics by dt given normalized horizontal wish direction (wishX, wishZ) & jumpPressed.
   */
  step(dt, wishX = 0, wishZ = 0, jumpPressed = false) {
    const p = this.position, v = this.velocity;
    const wishLen = Math.hypot(wishX, wishZ);
    const nx = wishLen > 1e-4 ? wishX / wishLen : 0;
    const nz = wishLen > 1e-4 ? wishZ / wishLen : 0;

    // Responsive ground/air horizontal acceleration
    const accel = this.grounded ? 18.0 : 5.5;
    const tVx = nx * this.moveSpeed, tVz = nz * this.moveSpeed;
    const blend = Math.min(1, accel * dt);
    v[0] += (tVx - v[0]) * blend;
    v[2] += (tVz - v[2]) * blend;

    if (this.grounded) this._coyote = 0.12; else this._coyote = Math.max(0, this._coyote - dt);
    if (jumpPressed && this._coyote > 0) {
      v[1] = this.jumpSpeed;
      this.grounded = false;
      this._coyote = 0;
    }

    v[1] -= this.gravity * dt;

    // Axis-separated horizontal move with automatic step-up & smooth wall sliding
    const halfH = this.height * 0.5;
    p[0] += v[0] * dt;
    this._resolveHorizontal(0, halfH);
    p[2] += v[2] * dt;
    this._resolveHorizontal(2, halfH);

    // Vertical move + floor/ceiling AABB & terrain support
    p[1] += v[1] * dt;
    this.grounded = false;
    const floorY = this.groundHeightFn(p[0], p[2]);
    if (p[1] <= floorY) {
      p[1] = floorY;
      if (v[1] < 0) v[1] = 0;
      this.grounded = true;
    }

    const hits = this.world.queryOverlaps(p[0], p[1] + halfH, p[2], this.radius, halfH, this.radius, this.layerMask);
    for (const id of hits) {
      const b = this.world.bodies.get(id);
      if (!b) continue;
      const top = b.cy + b.ry, bot = b.cy - b.ry;
      if (v[1] <= 0 && p[1] >= top - this.stepHeight - 0.15) {
        p[1] = top;
        v[1] = 0;
        this.grounded = true;
      } else if (v[1] > 0 && p[1] + this.height > bot && p[1] < bot) {
        p[1] = bot - this.height;
        v[1] = 0;
      }
    }
    return this.position;
  }

  _resolveHorizontal(axis, halfH) {
    const p = this.position, v = this.velocity;
    const hits = this.world.queryOverlaps(p[0], p[1] + halfH, p[2], this.radius, halfH - 0.04, this.radius, this.layerMask);
    for (const id of hits) {
      const b = this.world.bodies.get(id);
      if (!b) continue;
      const top = b.cy + b.ry;
      // Auto step-up over low curbs/stairs (with headroom check)
      if (top - p[1] <= this.stepHeight && top > p[1]) {
        const upHits = this.world.queryOverlaps(p[0], top + halfH + 0.02, p[2], this.radius - 0.02, halfH - 0.04, this.radius - 0.02, this.layerMask);
        if (upHits.every((hid) => hid === id)) {
          p[1] = top;
          if (v[1] < 0) v[1] = 0;
          this.grounded = true;
          continue;
        }
      }
      const center = axis === 0 ? b.cx : b.cz;
      const half = axis === 0 ? b.rx : b.rz;
      const delta = p[axis] - center;
      const push = half + this.radius - Math.abs(delta);
      if (push > 0) {
        p[axis] += (delta >= 0 ? push : -push);
        v[axis] = 0;
      }
    }
  }
}

/**
 * Zero-allocation bridge to synchronize external Rapier / Jolt rigid bodies straight into Nano3D SceneSoA.
 */
export function syncRigidBodiesToSoA(pairs, sceneSoA) {
  for (let i = 0; i < pairs.length; i++) {
    const { entityId, body } = pairs[i];
    const t = body.translation();
    const r = body.rotation();
    sceneSoA.setPosition(entityId, t.x, t.y, t.z);
    sceneSoA.setRotationQuat(entityId, r.x, r.y, r.z, r.w);
  }
}
