/**
 * Nano Horizon — Live Backlit Title Intro & 4-Angle Cinematic Film Director (`cinematic-camera.js`).
 *
 * - `createTitleIntro`: three quarter view of the car at the right edge of the frame (the menu is on the left). When
 *   the player drives off it flies into the active chase camera over 3.3 s (quintic ease, zero cut).
 * - `createCinematicDirector`: four broadcast/film camera rigs (`low`, `tele`, `wheel`, `drone`) with
 *   automatic shot sequencing and clean TAA/CSM history cuts.
 */
import { MAIN_LOOP, getWorldSurface } from './world-data.mjs';

const mix = (a, b, k) => a + (b - a) * k;
const wrapA = (a) => Math.atan2(Math.sin(a), Math.cos(a));

const easeSmooth = (k) => {
  const c = Math.max(0, Math.min(1, k));
  return c * c * (3 - 2 * c);
};

const easeQuintic = (k) => {
  const c = Math.max(0, Math.min(1, k));
  return c * c * c * (c * (c * 6 - 15) + 10);
};

const hash1 = (i, s) => {
  const x = Math.sin(i * 127.1 + s * 311.7) * 43758.5453;
  return (x - Math.floor(x)) * 2 - 1;
};

const vnoise1 = (t, s) => {
  const i = Math.floor(t);
  const f = t - i;
  const w = f * f * (3 - 2 * f);
  return hash1(i, s) * (1 - w) + hash1(i + 1, s) * w;
};

const fbm2 = (t, s) => vnoise1(t, s) * 0.65 + vnoise1(t * 2.3 + 7, s + 1) * 0.35;

const carLocal = (c, yaw, off) => {
  const fx = Math.sin(yaw);
  const fz = Math.cos(yaw);
  return [c.x + fx * off[2] + fz * off[0], c.y + off[1], c.z + fz * off[2] - fx * off[0]];
};

const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function createTitleIntro(engine, getCar, taaPlugin) {
  const intro = {
    on: false,
    u: -1,
    T: 3.3,
    // Camera and target in car space, metres: +X is the left side of the car, +Z its front
    o: { p: [3.6, 0.95, 5.4], t: [-1.35, 0.75, 0.95], fov: 38, bulge: 0.6 },
    t: 0,

    start(opts) {
      if (opts) Object.assign(this.o, opts);
      this.on = true;
      this.u = -1;
      this.t = 0;
      taaPlugin?.resetHistory();
      for (const p of engine.plugins || []) p.invalidate?.();
    },

    go() {
      if (this.on && this.u < 0) this.u = 0;
    },

    cancel() {
      if (!this.on) return;
      this.on = false;
      this.u = -1;
    },

    apply(dt) {
      if (!this.on) return;
      const c = getCar();
      const o = this.o;
      const C = engine.camera;
      const tall = engine.canvas.height > engine.canvas.width; // A phone held upright: the whole car, in the middle
      this.t += dt;
      if (this.u >= 0) this.u += dt;
      const k = this.u < 0 ? 0 : easeQuintic(this.u / this.T);
      if (k >= 1) {
        this.on = false;
        return;
      }

      const p1x = C.position[0], p1y = C.position[1], p1z = C.position[2];
      const t1x = C.target[0], t1y = C.target[1], t1z = C.target[2];
      const u1x = C.up[0], u1y = C.up[1], u1z = C.up[2];
      const f1 = C.fov;

      const a0 = c.yaw + Math.atan2(o.p[0], o.p[2]) + Math.sin(this.t * 0.13) * 0.03;
      const dx = p1x - c.x;
      const dz = p1z - c.z;
      const a1 = Math.atan2(dx, dz);
      const r1 = Math.hypot(dx, dz);
      const a = a0 + wrapA(a1 - a0) * k;
      const r = mix(Math.hypot(o.p[0], o.p[2]) * (tall ? 1.3 : 1), r1, k) + Math.sin(Math.PI * k) * (o.bulge ?? 0.6);
      const h = mix(o.p[1], p1y - c.y, k);

      const px = c.x + Math.sin(a) * r;
      const pz = c.z + Math.cos(a) * r;
      const py = Math.max(c.y + h, getWorldSurface(px, pz).y + 0.35);

      const [t0x, t0y, t0z] = carLocal(c, c.yaw, tall ? [0, o.t[1], 0] : o.t);

      const L = Math.hypot(t1x - p1x, t1y - p1y, t1z - p1z) || 1;
      const q = r1 + 1.5;
      const ttx = p1x + ((t1x - p1x) / L) * q;
      const tty = p1y + ((t1y - p1y) / L) * q;
      const ttz = p1z + ((t1z - p1z) / L) * q;

      const kt = easeQuintic(Math.min(1, this.u < 0 ? 0 : this.u / (this.T * 0.85)));
      C.position.set([px, py, pz]);
      C.target.set([mix(t0x, ttx, kt), mix(t0y, tty, kt), mix(t0z, ttz, kt)]);
      C.up.set([mix(0, u1x, k), mix(1, u1y, k), mix(0, u1z, k)]);
      C.fov = mix(tall ? 60 : o.fov, f1, k);
    },
  };
  return intro;
}

const SEQUENCE = [
  ['low', 3.4],
  ['tele', 3.3],
  ['wheel', 2.2],
  ['drone', 3.8],
];

export function createCinematicDirector(engine, taaPlugin) {
  const st = {};
  let seqIdx = 0;
  let seqTime = 0;

  const yawSmooth = (c, dt, w) => {
    if (st.y == null) st.y = c.yaw;
    st.y += wrapA(c.yaw - st.y) * Math.min(1, dt * w);
    return st.y;
  };

  const cine = {
    cut() {
      for (const k in st) delete st[k];
      taaPlugin?.resetHistory();
      for (const p of engine.plugins || []) p.invalidate?.();
    },

    resetSequence() {
      seqIdx = 0;
      seqTime = 0;
      this.cut();
    },

    low(u, c, dt, n = 3.4) {
      const k = easeSmooth(u / n);
      const y = yawSmooth(c, dt, 7);
      const a = 0.012;
      const p = carLocal(c, y, [
        mix(2.7, -1.5, k) + fbm2(u * 2.2, 3) * 0.05,
        0.4 + fbm2(u * 2.6, 5) * 0.025,
        mix(6.6, 5.4, k),
      ]);
      p[1] = Math.max(p[1], getWorldSurface(p[0], p[2]).y + 0.28);
      const t = carLocal(c, y, [mix(-0.15, 0.1, k), 0.52, 0.5]);
      t[1] += fbm2(u * 3.1, 9) * a * 2;
      return {
        p,
        t,
        up: [fbm2(u * 1.3, 11) * 0.012, 1, 0],
        fov: 27,
        focus: dist3(p, carLocal(c, c.yaw, [0, 0.6, 1.6])),
        fstop: 1.4,
      };
    },

    tele(u, c, dt, ahead = 105, side = 12.6) {
      if (!st.p) {
        let best = 0;
        let bestD = 1e9;
        for (let j = 0; j < MAIN_LOOP.length; j++) {
          const q = MAIN_LOOP[j];
          const d = (q.x - c.x) ** 2 + (q.z - c.z) ** 2;
          if (d < bestD) {
            bestD = d;
            best = j;
          }
        }
        let s = 0;
        let i = best;
        while (s < ahead) {
          const q = MAIN_LOOP[i % MAIN_LOOP.length];
          const r = MAIN_LOOP[(i + 1) % MAIN_LOOP.length];
          s += Math.hypot(r.x - q.x, r.z - q.z);
          i++;
        }
        const q = MAIN_LOOP[i % MAIN_LOOP.length];
        const px = q.x + q.nx * side;
        const pz = q.z + q.nz * side;
        st.p = [px, Math.max(c.y + 1.15, getWorldSurface(px, pz).y + 1.15), pz];
        st.a = null;
      }
      const T = carLocal(c, c.yaw, [0, 0.62, 0.2]);
      const dx = T[0] - st.p[0];
      const dy = T[1] - st.p[1];
      const dz = T[2] - st.p[2];
      const yw = Math.atan2(dx, dz);
      const dd = Math.max(0.5, Math.hypot(dx, dz));
      if (st.a == null) {
        st.a = yw;
        st.v = 0;
      }
      const e = wrapA(yw - st.a);
      const w = 15;
      st.v += (w * w * e - 1.35 * w * st.v) * dt;
      st.a += st.v * dt;
      const ff = st.a + (st.l != null ? wrapA(yw - st.l) * 0.9 : 0);
      st.l = yw;
      const n = 0.0016;
      const a = ff + fbm2(u * 2.4, 21) * n;
      const pt = Math.atan2(dy, dd) + fbm2(u * 2.4, 23) * n;
      return {
        p: [...st.p],
        t: [st.p[0] + Math.sin(a) * dd, st.p[1] + Math.tan(pt) * dd, st.p[2] + Math.cos(a) * dd],
        fov: Math.max(9, Math.min(30, 2 * Math.atan(3.4 / dd) * 57.29578)),
        focus: dd,
        fstop: 2.0,
      };
    },

    wheel(u, c) {
      const s = c.speedKmh / 335;
      const p = carLocal(c, c.yaw, [
        1.92 + fbm2(u * 9, 31) * 0.006 * s,
        0.50 + fbm2(u * 13, 33) * 0.012 * s,
        -3.05,
      ]);
      p[1] = Math.max(p[1], getWorldSurface(p[0], p[2]).y + 0.25);
      const t = carLocal(c, c.yaw, [0.62, 0.50 + fbm2(u * 11, 35) * 0.02 * s, 2.4]);
      return {
        p,
        t,
        up: [fbm2(u * 5, 37) * 0.006 + 0.02, 1, 0],
        fov: 44,
        focus: 2.0,
        fstop: 2.0,
      };
    },

    drone(u, c, dt, n = 3.6) {
      const k = easeSmooth(u / n);
      const y = yawSmooth(c, dt, 3.5);
      const a = mix(2.55, 1.15, k);
      const r = mix(12.5, 7.4, k);
      const p = carLocal(c, y, [Math.sin(a) * r, mix(6.2, 1.35, k) + fbm2(u * 0.9, 41) * 0.05, Math.cos(a) * r]);
      p[1] = Math.max(p[1], getWorldSurface(p[0], p[2]).y + 0.45);
      const t = carLocal(c, y, [0, 0.6, mix(3.0, 0.6, k)]);
      return {
        p,
        t,
        up: [Math.sin(k * Math.PI) * 0.05, 1, 0],
        fov: mix(40, 30, k),
        focus: dist3(p, carLocal(c, c.yaw, [0, 0.6, 0])),
        fstop: 1.8,
      };
    },

    updateAuto(dt, car) {
      const [kind, dur] = SEQUENCE[seqIdx];
      if (seqTime === 0) this.cut();
      const shot = this[kind](seqTime, car, dt, dur);
      engine.camera.up.set(shot.up || [0, 1, 0]);
      engine.camera.position.set(shot.p);
      engine.camera.target.set(shot.t);
      engine.camera.fov = shot.fov;
      seqTime += dt;
      if (seqTime >= dur) {
        seqIdx = (seqIdx + 1) % SEQUENCE.length;
        seqTime = 0;
      }
    },
  };

  return cine;
}
