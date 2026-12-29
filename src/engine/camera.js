/**
 * Production Reverse-Z Camera + Orbit & First-Person Game Controllers.
 */
import { mat4LookAt, mat4PerspectiveReverseZ, mat4Mul, mat4Invert, extractFrustumPlanesReverseZ } from './math.js';

export class Camera {
  constructor(opts = {}) {
    this.fov = opts.fov ?? 60;
    this.near = opts.near ?? 0.1;
    this.far = opts.far ?? 800;
    this.aspect = opts.aspect ?? 16 / 9;

    this.position = new Float32Array(opts.position || [0, 6, 16]);
    this.target = new Float32Array(opts.target || [0, 1.5, 0]);
    this.up = new Float32Array([0, 1, 0]);

    this.view = new Float32Array(16);
    this.proj = new Float32Array(16);
    this.viewProj = new Float32Array(16);
    this.invViewProj = new Float32Array(16);
    this.frustumPlanes = new Float32Array(24);

    // Orbit / FPS controller state
    this.mode = opts.mode || 'orbit'; // 'orbit' | 'fps'
    this.yaw = opts.yaw ?? 0.45;
    this.pitch = opts.pitch ?? 0.34;
    this.distance = opts.distance ?? 18;
    this.moveSpeed = opts.moveSpeed ?? 12;

    if (this.mode === 'orbit') this.syncOrbitPosition();
    this.updateMatrices();
  }

  syncOrbitPosition() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    this.position[0] = this.target[0] + this.distance * cp * sy;
    this.position[1] = this.target[1] + this.distance * sp;
    this.position[2] = this.target[2] + this.distance * cp * cy;
  }

  orbit(dx, dy) {
    this.yaw -= dx * 0.006;
    this.pitch = Math.max(-1.42, Math.min(1.42, this.pitch + dy * 0.006));
    if (this.mode === 'orbit') this.syncOrbitPosition();
    else this.syncFpsTarget();
  }

  zoom(delta) {
    this.distance = Math.max(2.0, Math.min(240, this.distance * Math.exp(delta * 0.0014)));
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

  syncFpsTarget() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    this.target[0] = this.position[0] - cp * sy;
    this.target[1] = this.position[1] - sp;
    this.target[2] = this.position[2] - cp * cy;
  }

  moveWASD(input, dt) {
    const fwdX = -Math.sin(this.yaw), fwdZ = -Math.cos(this.yaw);
    const rightX = Math.cos(this.yaw), rightZ = -Math.sin(this.yaw);
    const boost = input.isDown('ShiftLeft') || input.isDown('ShiftRight') ? 2.5 : 1.0;
    const step = this.moveSpeed * boost * dt;
    let mx = 0, my = 0, mz = 0;
    if (input.isDown('KeyW') || input.isDown('ArrowUp')) { mx += fwdX; mz += fwdZ; }
    if (input.isDown('KeyS') || input.isDown('ArrowDown')) { mx -= fwdX; mz -= fwdZ; }
    if (input.isDown('KeyD') || input.isDown('ArrowRight')) { mx += rightX; mz += rightZ; }
    if (input.isDown('KeyA') || input.isDown('ArrowLeft')) { mx -= rightX; mz -= rightZ; }
    if (input.isDown('KeyE') || input.isDown('Space')) my += 1;
    if (input.isDown('KeyQ') || input.isDown('ControlLeft')) my -= 1;

    if (mx || my || mz) {
      const len = Math.hypot(mx, my, mz) || 1;
      const sx = (mx / len) * step, sy = (my / len) * step, sz = (mz / len) * step;
      if (this.mode === 'orbit') {
        this.target[0] += sx; this.target[1] += sy; this.target[2] += sz;
        this.syncOrbitPosition();
      } else {
        this.position[0] += sx; this.position[1] += sy; this.position[2] += sz;
        this.syncFpsTarget();
      }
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
