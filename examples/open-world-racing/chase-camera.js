/**
 * Nano Horizon — Long-Lens Dynamic Chase Camera (`ChaseCamera`).
 *
 * Replaces wide-angle spring lag with telephoto compression (39° -> 48..51° vertical FOV),
 * zero distance lag, velocity-heading anticipation in drifts, 120 Hz substep yaw/pitch springs,
 * cornering bank, and 3-octave organic handheld road vibration.
 */

const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

const hash1 = (i, s) => {
  const x = Math.sin(i * 127.1 + s * 311.7) * 43758.5453;
  return (x - Math.floor(x)) * 2 - 1;
};

const vnoise1 = (t, s) => {
  const i = Math.floor(t);
  const f = t - i;
  const u = f * f * (3 - 2 * f);
  return hash1(i, s) * (1 - u) + hash1(i + 1, s) * u;
};

const fbm1 = (t, s) => vnoise1(t, s) * 0.6 + vnoise1(t * 2.17 + 9, s + 1) * 0.3 + vnoise1(t * 4.6 + 31, s + 2) * 0.15;

export class ChaseCamera {
  constructor() {
    this.s = null;
    this._p = new Float32Array(3);
    this._tg = new Float32Array(3);
    this._up = new Float32Array([0, 1, 0]);
  }

  reset() {
    this.s = null;
  }

  update(dt, car, engine, getWorldSurface, yawOffset = 0) {
    if (dt <= 0 && this.s) {
      this.apply(engine);
      return;
    }
    const v = Math.hypot(car.vx, car.vz);
    const k = Math.min(1, car.speedKmh / 335);
    let want = car.yaw + yawOffset;
    if (v > 5 && car.forwardSpeed > 0 && Math.abs(yawOffset) < 0.02) {
      want += wrapAngle(Math.atan2(car.vx, car.vz) - car.yaw) * 0.65;
    }

    let S = this.s;
    if (!S) {
      S = this.s = {
        yaw: want,
        yv: 0,
        sg: 0,
        y: car.y,
        roll: 0,
        dip: 0,
        dv: 0,
        fov: 39 + k * 9,
        t: 0,
        lx: 0,
      };
    }

    if (dt > 0) {
      const n = Math.max(1, Math.ceil(dt * 120));
      const h = dt / n;
      for (let i = 0; i < n; i++) {
        const w = 6.5;
        S.yv += (w * w * wrapAngle(want - S.yaw) - 2 * w * S.yv) * h;
        S.yaw += S.yv * h;
        const wantSg = Math.max(-0.7, Math.min(0.9, car.longG * 0.3 + (car.nitroActive ? 0.45 : 0)));
        S.sg += (wantSg - S.sg) * Math.min(1, h * 4.2);
        S.y += (car.y - S.y) * Math.min(1, h * 13);
        const wantRoll = Math.max(-0.045, Math.min(0.045, -car.latG * 0.016));
        S.roll += (wantRoll - S.roll) * Math.min(1, h * 4.5);
        const wd = 11;
        S.dv += (wd * wd * (-car.longG * 0.0055 - S.dip) - 2 * 0.42 * wd * S.dv) * h;
        S.dip += S.dv * h;
        const wantLx = Math.max(-0.1, Math.min(0.1, S.yv * 0.16));
        S.lx += (wantLx - S.lx) * Math.min(1, h * 3.5);
        S.t += h * (1.0 + k * 6.0);
      }
      const targetFov = 39 + k * 9 + (car.nitroActive ? 3 : 0) + car.shiftKick * 0.7;
      S.fov += (targetFov - S.fov) * Math.min(1, dt * 4);
    }

    const dist = 6.4 + k * 0.7 + S.sg;
    const hgt = 1.42 - k * 0.12;
    const fx = Math.sin(S.yaw);
    const fz = Math.cos(S.yaw);
    const px = car.x - fx * dist;
    const pz = car.z - fz * dist;
    const py = Math.max(S.y + hgt, getWorldSurface(px, pz).y + 0.45);

    const amp = 0.0016 + k * k * 0.0042 + car.curbRumble * 0.008 + car.shiftKick * 0.0025;
    const nx = fbm1(S.t * 1.1, 1) * amp;
    const ny = fbm1(S.t * 1.1, 7) * amp;
    const nr = fbm1(S.t * 0.8, 13) * amp * 0.8;

    const yw = S.yaw + S.lx + nx;
    const base = Math.atan2(S.y + 0.92 - py, dist + 2.2);
    const pt = base + S.dip + ny;
    const cp = Math.cos(pt);
    const r = S.roll + nr;

    this._p[0] = px;
    this._p[1] = py;
    this._p[2] = pz;
    this._tg[0] = px + Math.sin(yw) * cp * 10;
    this._tg[1] = py + Math.sin(pt) * 10;
    this._tg[2] = pz + Math.cos(yw) * cp * 10;
    this._up[0] = Math.sin(r) * Math.cos(yw);
    this._up[1] = Math.cos(r);
    this._up[2] = -Math.sin(r) * Math.sin(yw);

    this.apply(engine);
  }

  apply(engine) {
    if (!this.s) return;
    engine.camera.fov = this.s.fov;
    engine.camera.up.set(this._up);
    engine.camera.position.set(this._p);
    engine.camera.target.set(this._tg);
  }
}
