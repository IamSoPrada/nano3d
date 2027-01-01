// The driver on foot and in the car: walking, running, first and third person camera, getting in and out.
// Directions as in vehicle.js: forward = (sin yaw, cos yaw), left = (cos yaw, -sin yaw). Car space: +x left, +y up, +z forward.

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, t) => { const k = clamp((t - a) / (b - a), 0, 1); return k * k * (3 - 2 * k); };
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const damp = (rate, dt) => 1 - Math.exp(-rate * dt);

const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mix3 = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

const qMul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const qInv = (q) => [-q[0], -q[1], -q[2], q[3]];
const qAxis = (a, rad) => { const s = Math.sin(rad / 2); return [a[0] * s, a[1] * s, a[2] * s, Math.cos(rad / 2)]; };
const qRot = (q, v) => { const t = cross(q, v).map((x) => x * 2), u = cross(q, t); return [v[0] + q[3] * t[0] + u[0], v[1] + q[3] * t[1] + u[1], v[2] + q[3] * t[2] + u[2]]; };
const qFromTo = (a, b) => {
  const u = norm(a), v = norm(b), d = dot(u, v), c = cross(u, v);
  if (d < -0.9999) return qAxis(norm(Math.abs(u[0]) < 0.9 ? cross(u, [1, 0, 0]) : cross(u, [0, 1, 0])), Math.PI);
  const l = Math.hypot(c[0], c[1], c[2], 1 + d); return [c[0] / l, c[1] / l, c[2] / l, (1 + d) / l];
};
const qMix = (a, b, t) => {
  const s = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0 ? -1 : 1;
  const q = a.map((x, i) => lerp(x, b[i] * s, t)), l = Math.hypot(...q); return q.map((x) => x / l);
};
const X = [1, 0, 0], Y = [0, 1, 0];

const RADIUS = 0.3;                         // body radius for collisions, m
const WALK = 1.5, RUN = 5.4;                // m/s
const STEP_UP = 0.6; // Metres: junction mouths lie up to 0.5 m below the road edge, walls and props are solids
const SEAT_TIME = 3.3;                      // seconds from the handle to both hands on the wheel
const DOOR_SPOT = [1.36, -0.76], DOOR_YAW = -1.25; // where the driver stands to open the door, outside its swing (car x, z), and faces
const LOOPS = { walk_fast: 0.9, jog: 2.1, run: 4.2 }; // clip and the speed it starts at

export class Character {
  /**
   * @param {object} o
   * @param {object} o.engine
   * @param {object} o.asset   loaded driver.n3d
   * @param {object} o.meta    driver-meta.json
   * @param {object} o.car     PlayerVehicle
   * @param {(x: number, z: number) => { y: number, surface: string }} o.ground
   * @param {() => object} o.cabin  entry of CABINS for the current car
   * @param {(type: string, p?: object) => void} [o.onEvent]  step, doorOpen, doorShut, seated, left, blocked
   */
  constructor({ engine, asset, meta, car, ground, cabin, onEvent }) {
    Object.assign(this, { engine, car, ground, cabin, onEvent });
    this.scene = engine.scene;
    this.clips = Object.fromEntries(asset.animations.map((a) => [a.name, a]));
    this.clipSpeed = Object.fromEntries(Object.entries(meta.clips).map(([k, v]) => [k, v.speed]));
    this.id = engine.spawn(asset.meshByName.driver, { position: [0, -50, 0], skin: asset.skins[0], animation: this.clips.sit, noMotionBlur: true });
    this.rig = this.scene.rigByEntity.get(this.id);

    const j = (n) => meta.joints.indexOf(`Bip01_${n}`);
    this.J = { spine1: j('Spine1'), spine2: j('Spine2'), neck: j('Neck'), head: j('Head') };
    for (const s of ['L', 'R']) this.J[s] = {
      arm: [j(`${s}_UpperArm`), j(`${s}_Forearm`), j(`${s}_Hand`)], leg: [j(`${s}_Thigh`), j(`${s}_Calf`), j(`${s}_Foot`)],
      fingers: [1, 2, 3, 4].map((f) => [j(`${s}_Finger${f}`), j(`${s}_Finger${f}1`), j(`${s}_Finger${f}2`)]),
    };
    const n = this.n = meta.joints.length;
    this.parents = asset.skins[0].parents;
    this.wq = Array.from({ length: n }, () => [0, 0, 0, 1]); this.wp = Array.from({ length: n }, () => [0, 0, 0]);
    this.lq = Array.from({ length: n }, () => [0, 0, 0, 1]); this.lp = Array.from({ length: n }, () => [0, 0, 0]);
    // Joints that some clip leaves alone keep the last value set by code, so they start from the rest pose every frame
    this.loose = [];
    for (let k = 0; k < n; k++) if (!asset.animations.every((a) => a.channels.some((c) => c.jointIdx === k && c.path === 1))) this.loose.push(k);
    this._prepareFingers();

    this.state = 'drive';                   // drive, toCar, seat, walk
    this.seatT = SEAT_TIME; this.seatDir = 1; this.visible = true;
    this.x = car.x; this.y = car.y; this.z = car.z; this.yaw = car.yaw;
    this.vx = 0; this.vz = 0; this.speed = 0;
    this.camYaw = car.yaw; this.camPitch = 0.12; this.firstPerson = false; this.boom = 3;
    this.freeCamera = false;                // The game holds the camera: menu shots
    this.spot = [...DOOR_SPOT]; this.spotYaw = DOOR_YAW;
    this.footLift = { L: 0, R: 0 }; this.pelvisDrop = 0; this.headBob = 0;
    this.solids = { circles: [], boxes: [], rails: [] };
    this.traffic = [];
    engine.onPostAnimate(() => this._pose());
  }

  get onFoot() { return this.state === 'walk' || this.state === 'toCar'; }
  get inCar() { return this.state === 'drive'; }

  /** Joint angles of a closed fist, found from the way the fingers already bend in the rest pose. */
  _prepareFingers() {
    const { restRot, restPos } = this.rig;
    for (let k = 0; k < this.n; k++) { this.lq[k] = [...restRot.slice(k * 4, k * 4 + 4)]; this.lp[k] = [...restPos.slice(k * 3, k * 3 + 3)]; }
    this._fk();
    this.flat = { L: [...this.wq[this.J.L.leg[2]]], R: [...this.wq[this.J.R.leg[2]]] }; // Feet flat on the ground
    this.curl = [];
    for (const s of ['L', 'R']) for (const [a, b, c] of this.J[s].fingers) {
      const axis = cross(sub(this.wp[b], this.wp[a]), sub(this.wp[c], this.wp[b]));
      if (Math.hypot(...axis) < 1e-6) continue;
      const u = norm(axis);
      for (const [k, rad] of [[a, 0.75], [b, 1.0], [c, 0.7]])
        this.curl.push({ side: s, k, rest: [...this.lq[k]], fist: qMul(qInv(this.wq[this.parents[k]]), qMul(qAxis(u, rad), this.wq[k])) });
    }
    this.restLocal = this.lq.map((q) => [...q]);
  }

  // ---------------------------------------------------------------- input

  look(dx, dy) {
    this.camYaw = wrap(this.camYaw - dx * 0.0035);
    this.camPitch = clamp(this.camPitch + dy * 0.003, this.firstPerson ? -1.1 : -0.45, 1.1);
  }

  /** Distance from the driver to the outline of the car. */
  distToCar() {
    const [lx, lz] = this._toCar(this.x, this.z), o = this._carBox();
    return Math.hypot(Math.max(0, Math.abs(lx) - o.halfW), Math.max(0, lz - o.front, o.rear - lz));
  }

  canEnter() { return this.state === 'walk' && this.distToCar() < 2.2 && Math.abs(this.y - this.car.y) < 1.5; }

  /** The F key. Returns false when nothing can be done here. */
  interact() {
    if (this.state === 'toCar') { this.state = 'walk'; return true; }
    if (this.canEnter()) {
      if (!this._doorFree()) { this.onEvent?.('blocked'); return false; }
      const [lx, lz] = this._toCar(this.x, this.z), o = this._carBox();
      const side = o.halfW + 0.55, end = lz > (o.front + o.rear) / 2 ? o.front + 0.55 : o.rear - 0.55;
      this.path = [[...DOOR_SPOT]];
      if (lx < o.halfW + 0.25) this.path.unshift([side, end]);
      if (lx < -o.halfW * 0.5 && lz < o.front && lz > o.rear) this.path.unshift([-side, end]);
      this.pathTime = 0; this.state = 'toCar';
      return true;
    }
    if (this.state === 'drive') {
      if (this.car.speedMs > 0.4 || !this.car.grounded) return false;
      if (!this._doorFree()) { this.onEvent?.('blocked'); return false; }
      this.spot = [...DOOR_SPOT]; this.spotYaw = DOOR_YAW;
      this.state = 'seat'; this.seatDir = -1; this.seatT = SEAT_TIME;
      return true;
    }
    return false;
  }

  /** Put the driver straight into the seat (reset, car change, race start). */
  sitNow() {
    this.state = 'drive'; this.seatT = SEAT_TIME; this.car.doorOpen = 0; this.car.parked = false;
    this.scene.playAnimation(this.rig, this.clips.sit, {}); this.clip = 'sit';
  }

  // ---------------------------------------------------------------- update

  update(dt, input) {
    dt = Math.min(dt, 0.05);
    if (this.state === 'walk') this._walk(dt, input);
    else if (this.state === 'toCar') this._walkToCar(dt, input);
    else if (this.state === 'seat') this._seat(dt);
    else this._play('sit', 0.3);
    if (this.onFoot) {
      this.scene.setPosition(this.id, this.x, this.y, this.z);
      this.scene.setRotationQuat(this.id, 0, Math.sin(this.yaw / 2), 0, Math.cos(this.yaw / 2));
    } else {
      const c = this.car, q = c.bodyQuat;
      this.scene.setPosition(this.id, c.x, c.y + c.suspSquat, c.z);
      this.scene.setRotationQuat(this.id, q[0], q[1], q[2], q[3]);
    }
    this.dt = dt;
  }

  _walk(dt, input) {
    const f = (input.up ? 1 : 0) - (input.down ? 1 : 0), l = (input.left ? 1 : 0) - (input.right ? 1 : 0);
    const s = Math.sin(this.camYaw), c = Math.cos(this.camYaw), len = Math.hypot(f, l) || 1;
    const top = f || l ? (input.run ? RUN : WALK) * (this.firstPerson && f < 0 ? 0.7 : 1) : 0;
    this._move(dt, (s * f + c * l) / len * top, (c * f - s * l) / len * top);

    let want = this.yaw; this.reverse = false;
    if (this.speed > 0.25) {
      want = Math.atan2(this.vx, this.vz);
      if (this.firstPerson && Math.cos(want - this.camYaw) < -0.2) { want += Math.PI; this.reverse = true; }
    } else if (this.firstPerson && Math.abs(wrap(this.camYaw - this.yaw)) > 0.8) want = this.camYaw;
    this.yaw = wrap(this.yaw + clamp(wrap(want - this.yaw) * damp(11, dt), -9 * dt, 9 * dt));
    this._locomotion(dt);
  }

  _walkToCar(dt, input) {
    this.pathTime += dt;
    if (this.pathTime > 9 || input.up || input.down || input.left || input.right) { this.state = 'walk'; return; } // The player takes over
    const [lx, lz] = this._toCar(this.x, this.z), [tx, tz] = this.path[0], d = Math.hypot(tx - lx, tz - lz);
    if (d < (this.path.length > 1 ? 0.35 : 0.1)) {
      this.path.shift();
      if (!this.path.length) {
        this.spot = [lx, lz]; this.spotYaw = wrap(this.yaw - this.car.yaw);
        this.state = 'seat'; this.seatDir = 1; this.seatT = 0; this.vx = this.vz = this.speed = 0;
      }
      return;
    }
    const [wx, wz] = this._dirToWorld((tx - lx) / d, (tz - lz) / d), v = this.path.length > 1 ? 2 : Math.min(WALK, 0.5 + d * 1.8);
    this._move(dt, wx * v, wz * v);
    const face = this.path.length === 1 && d < 0.6 ? this.car.yaw + DOOR_YAW : Math.atan2(wx, wz);
    this.yaw = wrap(this.yaw + wrap(face - this.yaw) * damp(9, dt));
    this._locomotion(dt);
  }

  _move(dt, tvx, tvz) {
    const k = damp(tvx || tvz ? 8 : 11, dt);
    this.vx += (tvx - this.vx) * k; this.vz += (tvz - this.vz) * k;
    const px = this.x, pz = this.z, h0 = this.ground(px, pz).y;
    let nx = px + this.vx * dt, nz = pz + this.vz * dt;
    const passable = (x, z) => { const h = this.ground(x, z).y; return h > -0.25 && h - h0 < STEP_UP + 1.1 * Math.hypot(x - px, z - pz); };
    if (!passable(nx, nz)) { if (passable(nx, pz)) nz = pz; else if (passable(px, nz)) nx = px; else { nx = px; nz = pz; } }
    [nx, nz] = this._collide(nx, nz, px, pz, true);
    if (dt > 0) { const v = Math.hypot(nx - px, nz - pz) / dt; this.speed += (Math.min(v, RUN + 1) - this.speed) * damp(14, dt); }
    this.x = nx; this.z = nz;
    const g = this.ground(nx, nz); this.surface = g.surface;
    this.y = Math.abs(g.y - this.y) > 1 ? g.y : this.y + (g.y - this.y) * damp(16, dt);
  }

  /** Push a circle of RADIUS out of everything solid. `px, pz` is the place before the step. */
  _collide(x, z, px, pz, withCar) {
    const out = (cx, cz, r) => {
      const dx = x - cx, dz = z - cz, d2 = dx * dx + dz * dz, R = r + RADIUS;
      if (d2 < R * R && d2 > 1e-8) { const d = Math.sqrt(d2); x = cx + dx / d * R; z = cz + dz / d * R; }
    };
    const box = (bx, bz, yaw, x0, x1, z0, z1) => {
      const s = Math.sin(yaw), c = Math.cos(yaw), dx = x - bx, dz = z - bz;
      let lx = dx * c - dz * s, lz = dx * s + dz * c;
      const qx = clamp(lx, x0, x1), qz = clamp(lz, z0, z1), ex = lx - qx, ez = lz - qz, d = Math.hypot(ex, ez);
      if (d >= RADIUS) return;
      if (d > 1e-6) { lx = qx + ex / d * RADIUS; lz = qz + ez / d * RADIUS; } else {
        const m = Math.min(lx - x0, x1 - lx, lz - z0, z1 - lz);
        if (m === lx - x0) lx = x0 - RADIUS; else if (m === x1 - lx) lx = x1 + RADIUS; else if (m === lz - z0) lz = z0 - RADIUS; else lz = z1 + RADIUS;
      }
      x = bx + lx * c + lz * s; z = bz - lx * s + lz * c;
    };
    for (const o of this.solids.circles) if (Math.abs(o.x - x) < 20 && Math.abs(o.z - z) < 20) out(o.x, o.z, o.radius);
    for (const b of this.solids.boxes) if (Math.abs(b.x - x) < 60 && Math.abs(b.z - z) < 60) box(b.x, b.z, b.yaw, b.x0, b.x1, b.z0, b.z1);
    for (const r of this.solids.rails) {
      if (Math.abs(r.x - x) > r.len || Math.abs(r.z - z) > r.len) continue;
      const tx = Math.sin(r.yaw), tz = Math.cos(r.yaw), dx = x - r.x, dz = z - r.z;
      if (Math.abs(dx * tx + dz * tz) > r.len / 2 + 0.1) continue;
      const side = (px - r.x) * tz - (pz - r.z) * tx >= 0 ? 1 : -1, gap = RADIUS + (side > 0 ? 0.08 : 0.28) - (dx * tz - dz * tx) * side;
      if (gap > 0) { x += tz * side * gap; z -= tx * side * gap; }
    }
    for (const t of this.traffic) if (Math.abs(t.x - x) < 6 && Math.abs(t.z - z) < 6) box(t.x, t.z, t.yaw, -0.98, 0.98, -2.35, 2.35);
    if (withCar) { const o = this._carBox(); box(this.car.x, this.car.z, this.car.yaw, -o.halfW, o.halfW, o.rear, o.front); }
    return [x, z];
  }

  _carBox() {
    const w = this.car.wheelOffsets;
    return { halfW: Math.max(Math.abs(w[0].x), Math.abs(w[2].x)) + 0.13, front: Math.max(w[0].z, w[1].z) + 0.97, rear: Math.min(w[2].z, w[3].z) - 0.97 };
  }
  _dirToWorld(lx, lz) { const s = Math.sin(this.car.yaw), c = Math.cos(this.car.yaw); return [lx * c + lz * s, lz * c - lx * s]; }
  _toWorld(lx, lz) { const d = this._dirToWorld(lx, lz); return [this.car.x + d[0], this.car.z + d[1]]; }
  _toCar(x, z) { const s = Math.sin(this.car.yaw), c = Math.cos(this.car.yaw), dx = x - this.car.x, dz = z - this.car.z; return [dx * c - dz * s, dx * s + dz * c]; }

  /** Is there room to stand by the driver's door? */
  _doorFree() {
    for (const [lx, lz] of [DOOR_SPOT, [1.3, 0]]) {
      const [x, z] = this._toWorld(lx, lz), [cx, cz] = this._collide(x, z, this.car.x, this.car.z, false);
      const h = this.ground(x, z).y;
      if (Math.hypot(cx - x, cz - z) > 0.08 || h < -0.25 || Math.abs(h - this.car.y) > 0.8) return false;
    }
    return true;
  }

  // ---------------------------------------------------------------- clips

  _play(name, fade, startTime = 0) {
    if (this.clip === name) return;
    this.clip = name; this.scene.playAnimation(this.rig, this.clips[name], { fade, startTime, loop: true });
  }

  _locomotion(dt) {
    const v = this.speed, was = this.clip;
    let want = 'idle';
    // A clip starts at its speed and is kept a little below it, so it does not flicker at the border
    if (v > 0.25) { want = 'walk_fast'; for (const [n, from] of Object.entries(LOOPS)) if (v > from * (was === n ? 0.85 : 1)) want = n; }
    const phase = was && was !== 'idle' && was in LOOPS ? (this.rig.time / this.clips[was].duration % 1 + 1) % 1 : 0.1;
    if (want !== was) { this._play(want, want === 'idle' || was === 'idle' || !(was in LOOPS) ? 0.25 : 0.2, want === 'idle' ? 0 : phase * this.clips[want].duration); this._phase = phase; }
    this.rig.speed = want === 'idle' ? 1 : clamp(v / this.clipSpeed[want], 0.5, 1.6) * (this.reverse ? -1 : 1);
    if (want !== 'idle') {
      const now = (this.rig.time / this.clips[want].duration % 1 + 1) % 1, old = this._phase ?? now;
      for (const at of [0.28, 0.78]) if (Math.abs(now - old) < 0.5 && (old - at) * (now - at) < 0) this.onEvent?.('step', { speed: v, surface: this.surface, pos: [this.x, this.y, this.z] });
      this._phase = now;
    }
  }

  // ---------------------------------------------------------------- getting in and out

  _seat(dt) {
    const was = this.seatT, t = this.seatT = clamp(was + dt * this.seatDir * (this.seatDir < 0 ? 1.1 : 1), 0, SEAT_TIME);
    const passed = (at) => (was - at) * (t - at) < 0 || (t === at && was !== at);
    this.car.doorOpen = smooth(0.4, 1.05, t) * (1 - smooth(2.45, 3.0, t));
    if (passed(0.42)) this.onEvent?.(this.seatDir > 0 ? 'doorOpen' : 'doorShut');
    if (passed(2.96)) this.onEvent?.(this.seatDir > 0 ? 'doorShut' : 'doorOpen');
    this._play(t > 1.55 ? 'sit' : 'idle', 0.45); this.rig.speed = 1;
    if (this.seatDir > 0 && t >= SEAT_TIME) { this.state = 'drive'; this.car.doorOpen = 0; this.onEvent?.('seated'); }
    if (this.seatDir < 0 && t <= 0) {
      this.state = 'walk'; this.car.doorOpen = 0;
      [this.x, this.z] = this._toWorld(...this.spot); this.y = this.ground(this.x, this.z).y; this.yaw = wrap(this.car.yaw + this.spotYaw);
      this.vx = this.vz = this.speed = 0; this.footLift.L = this.footLift.R = this.pelvisDrop = 0;
      this.onEvent?.('left');
    }
  }

  /** Everything about the body in car space at second `t` of getting in. */
  _seatKeys(t) {
    const cab = this.cabin(), H = cab.hips, floor = (cab.floor ?? 0.23) + 0.09;
    const high = (x, z) => { const [wx, wz] = this._toWorld(x, z); return this.ground(wx, wz).y - this.car.y - this.car.suspSquat; };
    const [sx, sz] = this.spot, gapX = 1.16, gapZ = H[2] + 0.12;
    const a = smooth(0.95, 1.65, t), b = smooth(1.6, 2.3, t);          // step into the gap, then sit down
    const px = lerp(lerp(sx, gapX, a), H[0], b), pz = lerp(lerp(sz, gapZ, a), H[2], b);
    const onHandle = smooth(0.05, 0.38, t) * (1 - smooth(0.75, 1.05, t));
    const stand = high(px, pz) + 0.88;
    const pelvis = [px - onHandle * 0.05, lerp(stand - onHandle * 0.03, H[1], b) + Math.sin(b * Math.PI) * 0.06, pz + onHandle * 0.03];
    const stood = lerp(this.spotYaw, DOOR_YAW, smooth(0, 0.35, t)), yaw = lerp(stood, 0, smooth(0.95, 1.9, t));
    const foot = (side, out, gap, seat, t0, t1, t2, t3) => {            // one step to the gap, one into the car
      const s = Math.sin(stood), c = Math.cos(stood);
      const p0 = [sx + side * 0.1 * c, 0, sz - side * 0.1 * s]; p0[1] = high(p0[0], p0[2]) + 0.1;
      const p1 = [gap[0], high(...gap) + 0.1, gap[1]];
      const u = smooth(t0, t1, t), w = smooth(t2, t3, t), p = mix3(mix3(p0, p1, u), seat, w);
      p[1] += Math.sin(u * Math.PI) * 0.1 + Math.sin(w * Math.PI) * out; return p;
    };
    const pedal = Math.min(H[2] + 0.74, 0.74);
    return {
      pelvis, yaw, sit: b,
      lean: lerp(0, -(cab.lean ?? 0.3), smooth(1.9, 2.5, t)) + Math.sin(smooth(1.45, 2.45, t) * Math.PI) * 0.55 + onHandle * 0.42,
      R: foot(-1, 0.3, [gapX - 0.16, gapZ + 0.04], [H[0] - 0.11, floor + 0.05, pedal], 1.0, 1.35, 1.5, 2.05),
      L: foot(1, 0.32, [gapX + 0.1, gapZ + 0.02], [H[0] + 0.1, floor + 0.03, pedal - 0.06], 1.2, 1.6, 2.0, 2.6),
      legs: smooth(0, 0.25, t),
      onHandle, pull: smooth(2.25, 2.5, t) * (1 - smooth(2.9, 3.1, t)),
      onWheel: { R: smooth(2.2, 2.8, t), L: smooth(3.0, SEAT_TIME, t) },
    };
  }

  /** A point on the door in car space, turned with the door. */
  _onDoor(p) { const c = this.cabin(); return add(c.hinge, qRot(qAxis(c.axis, c.open * this.car.doorOpen), sub(p, c.hinge))); }

  // ---------------------------------------------------------------- pose, after the clips and before the picture

  _fk(from = 0) {
    const { lq, lp, wq, wp, parents } = this;
    for (let k = from; k < this.n; k++) {
      const p = parents[k];
      if (p < 0) { wq[k] = lq[k]; wp[k] = lp[k]; } else { wq[k] = qMul(wq[p], lq[k]); wp[k] = add(wp[p], qRot(wq[p], lp[k])); }
    }
  }
  _turn(k, q) { const p = this.parents[k], w = qMul(q, this.wq[k]); this.lq[k] = p < 0 ? w : qMul(qInv(this.wq[p]), w); this._fk(k); }

  /** Two-bone reach: the end joint goes to `target`, the middle joint bends toward `pole`. */
  _reach([a, b, c], target, pole, w, keepEnd) {
    if (w <= 0) return;
    const A = this.wp[a], B = this.wp[b], C = this.wp[c], end = this.wq[c], goal = mix3(C, target, w);
    const ab = Math.hypot(...sub(B, A)), bc = Math.hypot(...sub(C, B)), to = sub(goal, A);
    const D = clamp(Math.hypot(...to), Math.abs(ab - bc) + 0.01, (ab + bc) * 0.998), d = norm(to);
    const bend = norm(mix3(norm(sub(sub(B, A), d.map((x) => x * dot(sub(B, A), d)))), norm(pole), w)), side = norm(add(bend, d, -dot(bend, d)));
    const cosA = clamp((ab * ab + D * D - bc * bc) / (2 * ab * D), -1, 1), mid = add(add(A, d, ab * cosA), side, ab * Math.sqrt(1 - cosA * cosA));
    this._turn(a, qFromTo(sub(B, A), sub(mid, A)));
    this._turn(b, qFromTo(sub(this.wp[c], this.wp[b]), sub(add(A, d, D), this.wp[b])));
    if (keepEnd) this._turn(c, qMul(keepEnd === true ? end : keepEnd, qInv(this.wq[c])));
  }

  _pose() {
    const { rig, scene, J } = this, dt = this.dt ?? 0;
    if (!this.visible) return;
    for (let k = 0; k < this.n; k++) { const q = rig.localRot, p = rig.localPos; this.lq[k] = [q[k * 4], q[k * 4 + 1], q[k * 4 + 2], q[k * 4 + 3]]; this.lp[k] = [p[k * 3], p[k * 3 + 1], p[k * 3 + 2]]; }
    for (const k of this.loose) this.lq[k] = [...this.restLocal[k]];
    const grip = { L: 0.25, R: 0.25 };
    this._fk();
    if (this.onFoot) this._poseWalk(dt); else this._poseSeat(grip);
    for (const f of this.curl) this.lq[f.k] = qMix(f.rest, f.fist, grip[f.side]);
    for (let k = 0; k < this.n; k++) scene.setBoneRotation(rig, k, ...this.lq[k]);
    scene.setBonePosition(rig, 0, ...this.lp[0]);
    this._fk();
    if (!this.freeCamera && (this.firstPerson && this.state !== 'drive' || this.cockpit && this.state === 'drive')) this._eyes(dt);
  }

  _poseWalk(dt) {
    const J = this.J, s = Math.sin(this.yaw), c = Math.cos(this.yaw);
    // Feet follow the ground: each ankle moves by the height under it, the hips go down to the lower foot
    const want = {};
    for (const k of ['L', 'R']) { const p = this.wp[J[k].leg[2]]; want[k] = clamp(this.ground(this.x + p[0] * c + p[2] * s, this.z - p[0] * s + p[2] * c).y - this.y, -0.35, 0.35); }
    const k = damp(18, dt), fade = 1 - clamp((this.speed - 2.5) / 2, 0, 0.7);
    for (const f of ['L', 'R']) this.footLift[f] += (want[f] * fade - this.footLift[f]) * k;
    this.pelvisDrop += (Math.min(0, this.footLift.L, this.footLift.R) - this.pelvisDrop) * k;
    const feet = { L: this.wp[J.L.leg[2]], R: this.wp[J.R.leg[2]] }, knees = {};
    for (const f of ['L', 'R']) knees[f] = norm(add(sub(this.wp[J[f].leg[1]], mix3(this.wp[J[f].leg[0]], feet[f], 0.5)), [0, 0, 0.05]));
    this.lp[0] = add(this.lp[0], Y, this.pelvisDrop); this._fk();
    for (const f of ['L', 'R']) this._reach(J[f].leg, add(feet[f], Y, this.footLift[f]), knees[f], 1, true);

    // The upper body and the head turn to where the player looks
    const off = wrap(this.camYaw - this.yaw), seen = this.firstPerson || Math.abs(off) < 1.9;
    this.twist = lerp(this.twist ?? 0, seen ? clamp(off, -1.25, 1.25) * (this.firstPerson ? 1 : 0.45) : 0, damp(this.firstPerson ? 30 : 6, dt));
    for (const [joint, part] of this.firstPerson ? [[J.spine1, 0.35], [J.spine2, 0.35], [J.neck, 0.3]] : [[J.neck, 0.45], [J.head, 0.55]]) this._turn(joint, qAxis(Y, this.twist * part));
  }

  _poseSeat(grip) {
    const J = this.J, cab = this.cabin(), K = this._seatKeys(this.seatT), car = this.car;
    this.lp[0] = K.pelvis; this.lq[0] = qMul(qAxis(Y, K.yaw), this.lq[0]); this._fk();
    for (const j of [J.spine1, J.spine2]) this._turn(j, qAxis(qRot(qAxis(Y, K.yaw), X), K.lean / 2));
    this._turn(J.neck, qAxis(qRot(qAxis(Y, K.yaw), X), -K.lean * 0.7));
    if (this.state === 'drive') this._turn(J.head, qAxis(Y, clamp(car.steerAngle * 0.7, -0.35, 0.35)));

    const fwd = qRot(qAxis(Y, K.yaw), [0, 0, 1]);
    const gas = this.state === 'drive' ? car.throttle ?? 0 : 0, brake = this.state === 'drive' && car.braking ? 1 : 0;
    for (const s of ['R', 'L']) {
      const t = add(K[s], [0, 0, s === 'R' ? 0.03 * Math.max(gas, brake) : 0]);
      if (s === 'R') t[0] += 0.09 * brake;
      this._reach(J[s].leg, t, norm(add(fwd, Y, lerp(0.05, 0.9, K.sit))), K.legs, qMul(qMul(qAxis(Y, K.yaw), qAxis(X, -0.55 * K.sit)), this.flat[s]));
    }

    // Hands: the outer handle, then the door from inside, then the wheel. The wheel plane leans toward the driver
    const turn = this.state === 'drive' ? car.handTurn : 0, { tilt, grip: hold } = cab;
    for (const s of ['L', 'R']) {
      const sx = s === 'L' ? 1 : -1, a = (s === 'L' ? hold : Math.PI - hold) - turn, r = cab.wheelRadius;
      const rim = add(cab.wheel, [Math.cos(a) * r, Math.sin(a) * r * Math.cos(tilt), Math.sin(a) * r * Math.sin(tilt)]);
      const wrist = add(rim, [sx * 0.028, -0.02, -0.085]);
      if (s === 'L' && K.pull > 0) this._reach(J.L.arm, this._onDoor([cab.hinge[0] - 0.13, 0.74, -0.05]), [0.6, -0.8, -0.3], K.pull);
      if (s === 'L' && K.onHandle > 0) {
        this._reach(J.L.arm, this._onDoor(add(cab.handle ?? [0.93, 0.77, -0.43], [0.1, 0.03, -0.03])), [0.5, -1, 0.4], K.onHandle);
        this._palm('L', qRot(qAxis(Y, cab.open * car.doorOpen * (cab.axis[1] ? 1 : 0)), [-0.85, -0.35, 0.3]), [0, -0.3, 1], K.onHandle);
      }
      this._reach(J[s].arm, wrist, [sx * 0.75, -1, -0.25], K.onWheel[s]);
      if (K.onWheel[s] > 0) this._palm(s, [0, 0.25, 1], [-sx, 0, 0], K.onWheel[s]);
      grip[s] = Math.max(0.25, K.onWheel[s] * 0.95, s === 'L' ? Math.max(K.pull * 0.8, K.onHandle * 0.6) : 0);
    }
  }

  /** Turn the hand so the fingers point along `dir` and the palm faces `palm`. */
  _palm(s, dir, palm, w) {
    const [, , h] = this.J[s].arm, f = this.J[s].fingers;
    const before = this.wq[h];
    this._turn(h, qFromTo(sub(this.wp[f[1][0]], this.wp[h]), dir));
    const across = norm(sub(this.wp[f[0][0]], this.wp[f[3][0]])), d = norm(dir);     // little finger to index finger
    const n = cross(across, d).map((x) => x * (s === 'L' ? -1 : 1)), flat = norm(add(palm, d, -dot(palm, d)));
    this._turn(h, qAxis(d, Math.atan2(dot(cross(n, flat), d), dot(n, flat))));
    this._turn(h, qMul(qMix(before, this.wq[h], w), qInv(this.wq[h])));
  }

  // ---------------------------------------------------------------- cameras

  _bodyToWorld(p) {
    if (this.onFoot) { const s = Math.sin(this.yaw), c = Math.cos(this.yaw); return [this.x + p[0] * c + p[2] * s, this.y + p[1], this.z - p[0] * s + p[2] * c]; }
    const r = qRot([...this.car.bodyQuat], p); return [this.car.x + r[0], this.car.y + this.car.suspSquat + r[1], this.car.z + r[2]];
  }

  /** First person: the camera sits just in front of the eyes, so the head stays behind it. */
  _eyes(dt) {
    const cam = this.engine.camera, head = this._bodyToWorld(this.wp[this.J.head]);
    const yaw = this.camYaw, cp = Math.cos(this.camPitch), dir = [Math.sin(yaw) * cp, -Math.sin(this.camPitch), Math.cos(yaw) * cp];
    if (this.onFoot) { // Half of the head's own bounce is enough
      const own = head[1] - this.y; this.headBob = Math.abs(own - this.headBob) > 0.3 ? own : lerp(this.headBob, own, damp(5, dt));
      head[1] = this.y + lerp(own, this.headBob, 0.6);
    }
    const reach = this.inCar ? 0.1 : 0.17;
    const p = [head[0] + Math.sin(yaw) * reach, head[1] + 0.09, head[2] + Math.cos(yaw) * reach];
    cam.fov = this.inCar ? 68 : 66;
    cam.up.set(Y); cam.position.set(p); cam.target.set(add(p, dir));
  }

  /** Third person over the right shoulder. Also used while the driver gets in or out. */
  thirdPersonCamera(dt) {
    const s = Math.sin(this.camYaw), c = Math.cos(this.camYaw), cp = Math.cos(this.camPitch), seat = this.state === 'seat';
    let at = [this.x, this.y + 1.5, this.z];
    if (seat) { const k = this._seatKeys(this.seatT).pelvis, [wx, wz] = this._toWorld(k[0], k[2]); at = [wx, this.car.y + k[1] + 0.55, wz]; }
    this.focus = this.focus && Math.hypot(...sub(at, this.focus)) < 3 ? mix3(this.focus, at, damp(14, dt)) : at;
    const want = (seat ? 3.6 : 2.7) + clamp((this.speed - 2) * 0.16, 0, 0.6), side = seat ? 0 : 0.42;
    const from = add(this.focus, [-c * side, 0, s * side]), back = [-s * cp, Math.sin(this.camPitch), -c * cp];
    let free = want;
    for (let d = 0.4; d <= want; d += 0.15) {
      const p = add(from, back, d);
      if (p[1] < this.ground(p[0], p[2]).y + 0.25 || this._cameraHits(p)) { free = Math.max(0.5, d - 0.2); break; }
    }
    this.boom = free < this.boom ? free : this.boom + (free - this.boom) * damp(4, dt);
    const p = add(from, back, this.boom), cam = this.engine.camera;
    cam.fov = 50; cam.up.set(Y); cam.position.set(p); cam.target.set(from);
  }

  _cameraHits(p) {
    for (const b of this.solids.boxes) {
      if (Math.abs(b.x - p[0]) > 60 || Math.abs(b.z - p[2]) > 60 || p[1] > b.top) continue;
      const s = Math.sin(b.yaw), c = Math.cos(b.yaw), dx = p[0] - b.x, dz = p[2] - b.z, lx = dx * c - dz * s, lz = dx * s + dz * c;
      if (lx > b.x0 - 0.25 && lx < b.x1 + 0.25 && lz > b.z0 - 0.25 && lz < b.z1 + 0.25) return true;
    }
    if (p[1] < this.car.y + 1.25) { const [lx, lz] = this._toCar(p[0], p[2]), o = this._carBox(); if (Math.abs(lx) < o.halfW + 0.15 && lz < o.front + 0.15 && lz > o.rear - 0.15) return true; }
    return false;
  }

  setVisible(v) { this.visible = v; this.scene.setVisible(this.id, v); }
}
