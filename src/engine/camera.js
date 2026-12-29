/**
 * Production Reverse-Z Camera + Orbit & First-Person Game Controllers.
 */
import { mat4LookAt, mat4PerspectiveReverseZ, mat4Mul, mat4Invert, extractFrustumPlanesReverseZ } from './math.js';

const F32 = Float32Array;
const clp = (x, a, b) => Math.max(a, Math.min(b, x));

export class Camera {
  constructor(opts = {}) {
    this.fov = opts.fov ?? 60;
    this.near = opts.near ?? 0.1;
    this.far = opts.far ?? 800;
    this.aspect = opts.aspect ?? 16 / 9;

    this.position = new F32(opts.position || [0, 6, 16]);
    this.target = new F32(opts.target || [0, 1.5, 0]);
    this.up = new F32([0, 1, 0]);

    this.view = new F32(16);
    this.proj = new F32(16);
    this.viewProj = new F32(16);
    this.invViewProj = new F32(16);
    this.frustumPlanes = new F32(24);

    // Orbit / FPS controller state
    this.mode = opts.mode || 'orbit'; // 'orbit' | 'fps'
    this.yaw = opts.yaw ?? 0.45;
    this.pitch = opts.pitch ?? 0.34;
    this.distance = opts.distance ?? 18;
    this.moveSpeed = opts.moveSpeed ?? 12;

    if (this.mode === 'orbit') this.syncOrbitPosition();
    this.updateMatrices();
  }

  _sync(dst, src, k) {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    dst[0] = src[0] + k * cp * Math.sin(this.yaw);
    dst[1] = src[1] + k * sp;
    dst[2] = src[2] + k * cp * Math.cos(this.yaw);
  }
  syncOrbitPosition() { this._sync(this.position, this.target, this.distance); }
  syncFpsTarget() { this._sync(this.target, this.position, -1); }

  orbit(dx, dy) {
    this.yaw -= dx * 0.006;
    this.pitch = clp(this.pitch + dy * 0.006, -1.42, 1.42);
    this.mode === 'orbit' ? this.syncOrbitPosition() : this.syncFpsTarget();
  }

  zoom(delta) {
    this.distance = clp(this.distance * Math.exp(delta * 0.0014), 2.0, 240);
    if (this.mode === 'orbit') this.syncOrbitPosition();
  }

  pan(dx, dy) {
    if (this.mode !== 'orbit') return;
    const scale = this.distance * 0.0018;
    const rightX = Math.cos(this.yaw), rightZ = -Math.sin(this.yaw);
    const fwdX = -Math.sin(this.yaw), fwdZ = -Math.cos(this.yaw);
    this.target[0] += (-dx * rightX + dy * fwdX) * scale;
    this.target[2] += (-dx * rightZ + dy * fwdZ) * scale;
    this.syncOrbitPosition();
  }

  moveWASD(input, dt) {
    const fx = -Math.sin(this.yaw), fz = -Math.cos(this.yaw), rx = Math.cos(this.yaw), rz = -Math.sin(this.yaw);
    const kd = (a, b) => input.isDown(a) || (b && input.isDown(b));
    const step = this.moveSpeed * (kd('ShiftLeft', 'ShiftRight') ? 2.5 : 1) * dt;
    const mx = (kd('KeyW', 'ArrowUp') - kd('KeyS', 'ArrowDown')) * fx + (kd('KeyD', 'ArrowRight') - kd('KeyA', 'ArrowLeft')) * rx;
    const mz = (kd('KeyW', 'ArrowUp') - kd('KeyS', 'ArrowDown')) * fz + (kd('KeyD', 'ArrowRight') - kd('KeyA', 'ArrowLeft')) * rz;
    const my = kd('KeyE', 'Space') - kd('KeyQ', 'ControlLeft');
    if (mx || my || mz) {
      const k = step / (Math.hypot(mx, my, mz) || 1);
      const dst = this.mode === 'orbit' ? this.target : this.position;
      dst[0] += mx * k; dst[1] += my * k; dst[2] += mz * k;
      this.mode === 'orbit' ? this.syncOrbitPosition() : this.syncFpsTarget();
    }
  }

  updateMatrices() {
    mat4LookAt(
      this.view,
      this.position[0], this.position[1], this.position[2],
      this.target[0], this.target[1], this.target[2],
      this.up[0], this.up[1], this.up[2],
    );
    mat4PerspectiveReverseZ(this.proj, (this.fov * Math.PI) / 180, this.aspect, this.near, this.far);
    mat4Mul(this.viewProj, 0, this.proj, 0, this.view, 0);
    mat4Invert(this.invViewProj, this.viewProj);
    extractFrustumPlanesReverseZ(this.frustumPlanes, this.viewProj);
  }
}
