/**
 * NANO HORIZON — Stage 3 Next-Gen Vehicle Physics & Multi-Lane Real AI Traffic.
 *
 * Physics Upgrade:
 * - Independent 4-Corner Spring-Damper Wheel Suspension (each wheel samples terrain/curbs/ramps
 *   and articulates independently in the wheel arch!)
 * - Pacejka-inspired Lateral Slip-Angle Tire Curve (peak grip at ~9 deg -> progressive heroic drift!)
 * - Longitudinal & Lateral Weight Transfer + High-Speed Aero Downforce (> 150 km/h)
 * - Per-car real performance specs (Ferrari 458 V8, Lamborghini Aventador V12, Khronos Concept GT, Nano GT-R)
 * - Tactile FIA Apex Curb Rumble tracking + Gearshift surge impulse + 3D Doppler Traffic Pass-by detection
 */
import {
  MAIN_LOOP, MAIN_LOOP_LENGTH, ROAD_SEGMENTS, getWorldSurface, queryRoad, roadCrown, getDistrictName,
} from './world-data.mjs';

const MAIN_HALF_WIDTH = ROAD_SEGMENTS[0].halfWidth;

const DEFAULT_WHEEL_OFFSETS = [
  { x:  0.94, y: 0.36, z:  1.42, front: true },  // FL
  { x: -0.94, y: 0.36, z:  1.42, front: true },  // FR
  { x:  0.96, y: 0.36, z: -1.44, front: false }, // RL
  { x: -0.96, y: 0.36, z: -1.44, front: false }, // RR
];

export const CAR_PHYSICS_SPECS = {
  ferrari:   { accel: 36.5, nitroPush: 25.0, maxSpeed: 81.0, nitroMax: 96.5, grip: 1.06, driftSnap: 1.08, redlineRpm: 9000 },
  aventador: { accel: 40.5, nitroPush: 28.0, maxSpeed: 85.0, nitroMax: 101.5, grip: 1.12, driftSnap: 1.00, redlineRpm: 8700 },
  porsche:   { accel: 36.0, nitroPush: 25.5, maxSpeed: 80.0, nitroMax: 95.5, grip: 1.04, driftSnap: 1.16, redlineRpm: 7400 },
  bmwm4:     { accel: 38.5, nitroPush: 26.5, maxSpeed: 83.0, nitroMax: 98.5, grip: 1.14, driftSnap: 1.10, redlineRpm: 7600 },
};

const NO_CONTROLS = {};
const PARK_BRAKE = 14; // m/s²

const GEAR_RATIOS = [0.18, 0.31, 0.46, 0.63, 0.81, 1.00];

function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

function quatMul(out, a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  out[0] = aw * bx + ax * bw + ay * bz - az * by;
  out[1] = aw * by - ax * bz + ay * bw + az * bx;
  out[2] = aw * bz + ax * by - ay * bx + az * bw;
  out[3] = aw * bw - ax * bx - ay * by - az * bz;
  return out;
}

function quatFromAxisAngle(out, ax, ay, az, rad) {
  const h = rad * 0.5, s = Math.sin(h);
  out[0] = ax * s; out[1] = ay * s; out[2] = az * s; out[3] = Math.cos(h);
  return out;
}

function rotateVecByQuat(out, v, q) {
  const x = v[0], y = v[1], z = v[2];
  const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const ix = qw * x + qy * z - qz * y;
  const iy = qw * y + qz * x - qx * z;
  const iz = qw * z + qx * y - qy * x;
  const iw = -qx * x - qy * y - qz * z;
  out[0] = ix * qw + iw * -qx + iy * -qz - iz * -qy;
  out[1] = iy * qw + iw * -qy + iz * -qx - ix * -qz;
  out[2] = iz * qw + iw * -qz + ix * -qy - iy * -qx;
  return out;
}

/**
 * Pacejka-inspired smooth lateral slip multiplier:
 * Peaks cleanly at ~9 deg slip angle, tapers gently into controllable power-oversteer drift!
 */
function pacejkaFactor(slipRad, driftMode) {
  const B = driftMode ? 4.2 : 8.5;
  const C = driftMode ? 1.25 : 1.48;
  const x = Math.abs(slipRad);
  const peak = Math.sin(C * Math.atan(B * x));
  return x > 1e-4 ? peak / x : B * C;
}

export class PlayerVehicle {
  constructor(colliders = []) {
    this.colliders = colliders;
    this.rails = [];      // guardrail pieces { x, y, z, yaw, len }, local +X faces the road
    this.railEnds = [];   // free ends of the rails { x, y, z }
    this._scrapeTimer = 0;
    const startPt = MAIN_LOOP[12];
    this.x = startPt.x;
    this.y = startPt.y + 0.08;
    this.z = startPt.z;
    this.vx = 0; this.vy = 0; this.vz = 0;
    this.yaw = Math.atan2(startPt.tx, startPt.tz);
    this.yawRate = 0;

    // 4-Corner Independent Spring-Damper Suspension State
    this.spec = CAR_PHYSICS_SPECS.ferrari;
    this.wheelOffsets = DEFAULT_WHEEL_OFFSETS;
    this.wheelRadius = 0.36;
    this.wheelTravel = new Float32Array(4);    // vertical displacement per wheel (-0.08 .. +0.11m)
    this.wheelTravelVel = new Float32Array(4);
    this.pitch = 0;
    this.roll = 0;
    this.suspPitch = 0;
    this.suspRoll = 0;
    this.doorOpen = 0; // 0 = shut, 1 = wide open
    this.parked = false; // Nobody drives: the car brakes to a stop and stays
    this.suspSquat = 0;
    this.steerAngle = 0;
    this.wheelSpin = 0;

    // Tactile telemetry & sense-of-speed outputs
    this.grounded = true;
    this.airtime = 0;
    this.jumpOriginX = this.x;
    this.jumpOriginZ = this.z;
    this.surface = 'asphalt';
    this.curbRumble = 0;      // 0..1 intensity when tires hit FIA red-white apex curbs!
    this.longG = 0;           // longitudinal acceleration in G's (drives camera surge!)
    this.latG = 0;            // lateral cornering G's (drives camera banking!)
    this.shiftKick = 0;       // momentary upshift surge & backfire flash timer!
    this.district = getDistrictName(this.x, this.z);
    this.speedMs = 0;
    this.speedKmh = 0;
    this.forwardSpeed = 0;
    this.gear = 1;
    this.rpm = 1250;
    this.nitro = 100;
    this.nitroActive = false;
    this.braking = false;
    this.throttle = 0;

    // Drift & stunt scoring
    this.drifting = false;
    this.driftIntensity = 0;
    this.driftAngleDeg = 0;
    this.driftPoints = 0;
    this.driftCombo = 1;
    this.driftHoldTimer = 0;
    this.totalScore = 0;

    // World attachment anchors
    this.bodyQuat = new Float32Array([0, 0, 0, 1]);
    this.rearLeftPos = new Float32Array(3);
    this.rearRightPos = new Float32Array(3);
    this.exhaustLeftPos = new Float32Array(3);
    this.exhaustRightPos = new Float32Array(3);
    this.headLightPos = new Float32Array(3);
    this.tailLightPos = new Float32Array(3);

    this._qYaw = new Float32Array(4);
    this._qPitch = new Float32Array(4);
    this._qRoll = new Float32Array(4);
    this._qTmp = new Float32Array(4);
    this._qWheel = new Float32Array(4);
    this._vTmp = new Float32Array(3);
    this._prevGear = 1;

    this.onEvent = null;
  }

  setWheelSpec(wheelsObj, carId = 'ferrari') {
    this.spec = CAR_PHYSICS_SPECS[carId] || CAR_PHYSICS_SPECS.ferrari;
    if (!wheelsObj || !wheelsObj.wheel_fl) {
      this.wheelOffsets = DEFAULT_WHEEL_OFFSETS;
      this.wheelRadius = 0.36;
      return;
    }
    this.wheelOffsets = [
      { ...wheelsObj.wheel_fl, front: true },
      { ...wheelsObj.wheel_fr, front: true },
      { ...wheelsObj.wheel_rl, front: false },
      { ...wheelsObj.wheel_rr, front: false },
    ];
    this.wheelRadius = wheelsObj.wheel_fl.radius || 0.36;
  }

  resetToRoad() {
    let bestI = 0, bestD2 = 1e12;
    for (let i = 0; i < MAIN_LOOP.length; i++) {
      const p = MAIN_LOOP[i];
      const d2 = (p.x - this.x) ** 2 + (p.z - this.z) ** 2;
      if (d2 < bestD2) { bestD2 = d2; bestI = i; }
    }
    const p = MAIN_LOOP[bestI];
    this.x = p.x; this.y = p.y + 0.14; this.z = p.z;
    this.vx = 0; this.vy = 0; this.vz = 0;
    this.yaw = Math.atan2(p.tx, p.tz);
    this.yawRate = 0; this.pitch = 0; this.roll = 0;
    this.suspPitch = 0; this.suspRoll = 0; this.suspSquat = 0;
    this.wheelTravel.fill(0); this.wheelTravelVel.fill(0);
    this.grounded = true; this.airtime = 0;
    this.driftPoints = 0; this.driftCombo = 1;
  }

  step(dt, controls, trafficCars = []) {
    const subSteps = 3; // 180 Hz internal physics for ultra-crisp suspension & high-speed stability!
    const h = Math.min(dt, 0.05) / subSteps;
    for (let s = 0; s < subSteps; s++) {
      this._substep(h, controls, trafficCars);
    }
    this.district = getDistrictName(this.x, this.z);
  }

  _substep(dt, ctrl, trafficCars) {
    if (this.parked) {
      ctrl = NO_CONTROLS;
      if (this.grounded) {
        const v = Math.hypot(this.vx, this.vz), k = v > 0 ? Math.max(0, v - PARK_BRAKE * dt) / v : 0;
        this.vx *= k; this.vz *= k; this.yawRate *= k;
      }
    }
    const gas = ctrl.gas ? 1 : 0;
    const brake = ctrl.brake ? 1 : 0;
    const steerIn = (ctrl.left ? 1 : 0) - (ctrl.right ? 1 : 0);
    const handbrake = !!ctrl.handbrake;
    const wantNitro = !!ctrl.nitro && this.nitro > 2.5 && (gas > 0 || this.forwardSpeed > 8);
    const sp = this.spec;

    this.throttle = gas;
    this.nitroActive = wantNitro;
    if (this.shiftKick > 0) this.shiftKick = Math.max(0, this.shiftKick - dt * 4.5);

    const fx = Math.sin(this.yaw), fz = Math.cos(this.yaw);
    const rx = Math.cos(this.yaw), rz = -Math.sin(this.yaw);

    let vFwd = this.vx * fx + this.vz * fz;
    let vLat = this.vx * rx + this.vz * rz;
    const speedHoriz = Math.hypot(vFwd, vLat);

    // Speed-sensitive steering (crisp micro-corrections at 330 km/h, nimble hairpins at 60 km/h!)
    const speedFactor = clamp(1.0 - (speedHoriz / 122) * 0.62, 0.30, 1.0);
    const targetSteer = steerIn * 0.56 * speedFactor;
    this.steerAngle += (targetSteer - this.steerAngle) * Math.min(1, dt * 12.5);

    // Sample center + 4-corner wheel ground contacts!
    const surf = getWorldSurface(this.x, this.z);
    this.surface = surf.surface;
    const isOffroad = surf.surface === 'offroad' || surf.surface === 'sand';

    // Aero downforce grows quadratically with speed (>150 km/h plants the supercar firmly!)
    const downforceGrip = 1.0 + Math.min(0.45, (vFwd * vFwd) * 0.000055);
    const surfaceGrip = isOffroad ? 0.66 : (surf.surface === 'curb' ? 0.92 : 1.0);
    const gripScale = surfaceGrip * sp.grip * downforceGrip;

    // Nitro management
    if (wantNitro) {
      this.nitro = Math.max(0, this.nitro - dt * 21.5);
    } else {
      const recharge = (this.drifting ? 27.0 : (!this.grounded ? 20.0 : 7.0));
      this.nitro = Math.min(100, this.nitro + dt * recharge);
    }

    const maxSpeed = wantNitro ? sp.nitroMax : (isOffroad ? 58.0 : sp.maxSpeed);
    let longAccel = 0;
    this.braking = false;

    if (this.grounded) {
      if (gas > 0) {
        const ratio = clamp(vFwd / maxSpeed, 0, 1);
        // Explosive supercar launch + surging mid-range + nitro afterburner!
        const torqueCurve = 1.15 - ratio * 0.58;
        const enginePush = (sp.accel * torqueCurve + (wantNitro ? sp.nitroPush : 0)) * (isOffroad ? 0.78 : 1.0);
        longAccel += enginePush;
      }
      if (brake > 0) {
        if (vFwd > 1.8) {
          longAccel -= 52.0 * gripScale;
          this.braking = true;
        } else {
          if (vFwd > -20.0) longAccel -= 22.0;
          this.braking = true;
        }
      }
      if (handbrake && Math.abs(vFwd) > 2.0) {
        longAccel -= Math.sign(vFwd) * 11.0;
        this.braking = true;
      }

      const aeroDrag = 0.0018 * vFwd * Math.abs(vFwd);
      const rollDrag = (isOffroad ? 0.42 : 0.085) * vFwd;
      const netAccel = longAccel - aeroDrag - rollDrag;
      vFwd += netAccel * dt;
      if (vFwd > maxSpeed) vFwd += (maxSpeed - vFwd) * Math.min(1, dt * 4.5);

      // Longitudinal weight transfer (G-force): braking weights front (sharper turn-in), accel squats rear!
      this.longG += (clamp(netAccel / 9.81, -3.5, 3.5) - this.longG) * Math.min(1, dt * 10);
      const frontLoadBonus = clamp(-this.longG * 0.08, -0.10, 0.16);

      // Pacejka slip-angle lateral grip & progressive drift dynamics
      const slipRad = speedHoriz > 4.0 ? Math.atan2(vLat, Math.max(2.0, Math.abs(vFwd))) : 0;
      const sharpCorner = Math.abs(steerIn) > 0.5 && speedHoriz > 21 && (handbrake || Math.abs(vLat) > 4.0);
      const driftMode = (handbrake && speedHoriz > 8.5) || sharpCorner;

      const pac = pacejkaFactor(slipRad, driftMode);
      const latGrip = clamp((driftMode ? 2.45 : 7.8) * (0.45 + 0.10 * pac) * gripScale, 1.8, 13.5);
      const turnDir = vFwd >= -0.5 ? 1 : -1;
      const turnAuthority = clamp(speedHoriz / 7.2, 0, 1) * (driftMode ? 1.32 * sp.driftSnap : (1.06 + frontLoadBonus));
      const targetYawRate = this.steerAngle * 3.95 * turnAuthority * turnDir;
      this.yawRate += (targetYawRate - this.yawRate) * Math.min(1, dt * (driftMode ? 7.5 : 13.0));
      this.yaw += this.yawRate * dt;

      // Controlled rear-tail drift kick + gentle counter-steer stability assist
      if (driftMode && Math.abs(steerIn) > 0.1) {
        vLat -= steerIn * Math.min(speedHoriz * 0.34, 13.0) * dt * 2.05 * sp.driftSnap;
      }
      vLat *= Math.exp(-latGrip * dt);

      this.latG += (clamp((this.yawRate * vFwd) / 9.81, -3.0, 3.0) - this.latG) * Math.min(1, dt * 9.0);

      const nfx = Math.sin(this.yaw), nfz = Math.cos(this.yaw);
      const nrx = Math.cos(this.yaw), nrz = -Math.sin(this.yaw);
      this.vx = nfx * vFwd + nrx * vLat;
      this.vz = nfz * vFwd + nrz * vLat;

      // Crisp body pitch/roll weight transfer + gearshift kick (tuned so arches stay flush over grounded wheels)
      const tgtPitch = clamp(-this.longG * 0.012 - this.shiftKick * 0.010, -0.034, 0.034);
      const tgtRoll = clamp(this.latG * 0.016, -0.042, 0.042);
      this.suspPitch += (tgtPitch - this.suspPitch) * Math.min(1, dt * 11.0);
      this.suspRoll += (tgtRoll - this.suspRoll) * Math.min(1, dt * 11.0);
      this.suspSquat += (0 - this.suspSquat) * Math.min(1, dt * 11.0);
    } else {
      this.yaw += steerIn * 0.45 * dt;
      this.vy -= 21.5 * dt;
      this.vx *= Math.exp(-0.12 * dt);
      this.vz *= Math.exp(-0.12 * dt);
      this.longG *= Math.exp(-dt * 4);
      this.latG *= Math.exp(-dt * 4);
      this.airtime += dt;
    }

    // Integrate 3D world position
    const prevX = this.x, prevY = this.y, prevZ = this.z;
    this.x += this.vx * dt;
    this.z += this.vz * dt;
    this.y += this.vy * dt;

    // The body rides on the least-squares plane through its 4 wheel contacts: over a kerb it rises wheel by wheel,
    // and a height step tilts it only as far as the wheels really stand
    const cYaw = Math.cos(this.yaw), sYaw = Math.sin(this.yaw);
    const contacts = this.wheelOffsets.map((w) => getWorldSurface(this.x + w.x * cYaw + w.z * sYaw, this.z - w.x * sYaw + w.z * cYaw));
    const wheelMidZ = this.wheelOffsets.reduce((sum, w) => sum + w.z, 0) / 4;
    const meanY = contacts.reduce((sum, c) => sum + c.y, 0) / 4;
    let sumXH = 0, sumZH = 0, sumXX = 0, sumZZ = 0;
    this.wheelOffsets.forEach((w, i) => {
      const h = contacts[i].y - meanY, armZ = w.z - wheelMidZ;
      sumXH += w.x * h; sumXX += w.x * w.x;
      sumZH += armZ * h; sumZZ += armZ * armZ;
    });
    const groundY = meanY - wheelMidZ * sumZH / sumZZ;

    if (this.grounded) {
      const slopeDy = groundY - prevY;
      const expectedVy = slopeDy / Math.max(dt, 1e-4);
      if (groundY < prevY - 1.35 && speedHoriz > 24) {
        this.grounded = false;
        this.vy = Math.max(1.5, expectedVy * 0.35);
        this.airtime = 0; this.jumpOriginX = this.x; this.jumpOriginZ = this.z;
      } else {
        this.y = groundY;
        this.vy = expectedVy * 0.5;
      }
    } else if (this.y <= groundY) {
      const impactVel = Math.abs(this.vy);
      this.y = groundY; this.vy = 0; this.grounded = true;
      this.suspSquat = -Math.min(0.20, impactVel * 0.014);
      for (let w = 0; w < 4; w++) this.wheelTravelVel[w] = Math.min(2.5, impactVel * 0.25);
      if (impactVel > 2.2) this.onEvent?.('landing', { impactVel });
      this.airtime = 0;
    }

    if (this.y < -0.55) {
      this.resetToRoad();
      this.onEvent?.('waterReset', {});
      return;
    }

    // 4-Corner Individual Wheel Ground Sampling + Curb Rumble Strip Detection!
    let curbHits = 0;
    for (let i = 0; i < 4; i++) {
      const ws = contacts[i];
      if (ws.surface === 'curb') curbHits++;
      // Spring-damper toward exact ground delta under this corner!
      const targetComp = this.grounded ? clamp(ws.y - this.y, -0.07, 0.11) : -0.085;
      const springF = (targetComp - this.wheelTravel[i]) * 140 - this.wheelTravelVel[i] * 18;
      this.wheelTravelVel[i] += springF * dt;
      this.wheelTravel[i] = clamp(this.wheelTravel[i] + this.wheelTravelVel[i] * dt, -0.09, 0.12);
    }
    const targetCurb = (this.grounded && curbHits > 0 && speedHoriz > 6)
      ? clamp((curbHits * 0.5) * clamp(speedHoriz / 45, 0.25, 1.0), 0, 1)
      : 0;
    this.curbRumble += (targetCurb - this.curbRumble) * Math.min(1, dt * 16);

    // Smooth slope alignment (+pitch tilts +Z nose DOWN, +roll lifts +X LEFT side!)
    const targetSlopePitch = this.grounded
      ? clamp(-Math.atan(sumZH / sumZZ), -0.58, 0.58)
      : clamp(-this.vy * 0.024, -0.32, 0.28);
    const targetSlopeRoll = this.grounded ? clamp(Math.atan(sumXH / sumXX), -0.47, 0.47) : 0;
    this.pitch += (targetSlopePitch - this.pitch) * Math.min(1, dt * 9.5);
    this.roll += (targetSlopeRoll - this.roll) * Math.min(1, dt * 9.5);

    // Collisions vs buildings & canyon mesas
    const carRad = 1.65;
    for (let i = 0; i < this.colliders.length; i++) {
      const c = this.colliders[i];
      const dx = this.x - c.x, dz = this.z - c.z;
      const minD = carRad + c.radius;
      const d2 = dx * dx + dz * dz;
      if (d2 < minD * minD && d2 > 1e-6) {
        const d = Math.sqrt(d2), nx = dx / d, nz = dz / d;
        this.x = c.x + nx * minD; this.z = c.z + nz * minD;
        const vn = this.vx * nx + this.vz * nz;
        if (vn < 0) {
          this.vx -= nx * vn * 1.42; this.vz -= nz * vn * 1.42;
          this.vx *= 0.74; this.vz *= 0.74;
          if (-vn > 5.0) {
            this.onEvent?.('impact', { pos: [this.x - nx * 1.4, this.y + 0.65, this.z - nz * 1.4], intensity: clamp(-vn / 28, 0.2, 1) });
          }
        }
      }
    }

    // AI traffic collisions, Near-Miss bonus & 3D Doppler Pass-by Whoosh!
    for (let i = 0; i < trafficCars.length; i++) {
      const tc = trafficCars[i];
      const dx = this.x - tc.x, dz = this.z - tc.z;
      const d2 = dx * dx + dz * dz;
      const minD = this.parked ? 2.2 : 3.15; // Traffic passes a parked car closely, only contact may push it
      if (d2 < minD * minD && d2 > 1e-5) {
        const d = Math.sqrt(d2), nx = dx / d, nz = dz / d;
        this.x = tc.x + nx * minD; this.z = tc.z + nz * minD;
        const vn = this.vx * nx + this.vz * nz;
        if (vn < 0) {
          this.vx -= nx * vn * 1.35; this.vz -= nz * vn * 1.35;
          this.vx *= 0.78; this.vz *= 0.78;
          this.onEvent?.('impact', { pos: [this.x - nx * 1.3, this.y + 0.7, this.z - nz * 1.3], intensity: clamp(-vn / 25, 0.3, 1) });
        }
        tc.nearMissCooldown = 3.0;
        tc.whooshCooldown = 2.0;
      } else {
        if (d2 < 38.0 && speedHoriz > 26.0 && tc.whooshCooldown <= 0) {
          tc.whooshCooldown = 2.4;
          this.onEvent?.('trafficWhoosh', { pos: [tc.x, tc.y + 1.0, tc.z], speedKmh: speedHoriz * 3.6 });
        }
        if (d2 < 23.0 && speedHoriz > 30.5 && tc.nearMissCooldown <= 0) {
          tc.nearMissCooldown = 4.0;
          const pts = Math.round(250 * this.driftCombo);
          this.totalScore += pts;
          this.nitro = Math.min(100, this.nitro + 12);
          this.onEvent?.('nearMiss', { points: pts, speedKmh: Math.round(speedHoriz * 3.6) });
        }
      }
    }

    this._collideRails(dt, prevX, prevZ);

    // Telemetry, Gearbox Upshift Kick & RPM
    this.forwardSpeed = vFwd;
    this.speedMs = Math.hypot(this.vx, this.vz);
    this.speedKmh = this.speedMs * 3.6;
    this.wheelSpin += (vFwd / this.wheelRadius) * dt;

    if (vFwd < -0.8) {
      this.gear = 0;
      this.rpm = 1600 + clamp(Math.abs(vFwd) / 20, 0, 1) * 5200;
    } else {
      let g = 1;
      for (let i = 0; i < GEAR_RATIOS.length; i++) {
        if (vFwd <= sp.nitroMax * GEAR_RATIOS[i]) { g = i + 1; break; }
        g = 6;
      }
      if (g > this._prevGear && g >= 2 && this.speedKmh > 48 && gas > 0) {
        this.shiftKick = 1.0;
        this.onEvent?.('gearshift', { gear: g, upshift: true });
      }
      this.gear = g;
      this._prevGear = g;
      const gLo = g === 1 ? 0 : sp.nitroMax * GEAR_RATIOS[g - 2] * 0.74;
      const gHi = sp.nitroMax * GEAR_RATIOS[g - 1];
      const frac = clamp((vFwd - gLo) / Math.max(1, gHi - gLo), 0, 1);
      const targetRpm = 1250 + frac * (sp.redlineRpm - 1450) + (wantNitro ? 420 : 0);
      this.rpm += (targetRpm - this.rpm) * Math.min(1, dt * 13.0);
    }

    // Drift detection & combo bank
    const slipDeg = speedHoriz > 6 ? (Math.atan2(Math.abs(vLat), Math.max(2, Math.abs(vFwd))) * 180) / Math.PI : 0;
    this.driftAngleDeg = slipDeg;
    const isDriftingNow = this.grounded && speedHoriz > 12 && slipDeg > 10.0;
    this.drifting = isDriftingNow;
    this.driftIntensity = isDriftingNow ? clamp((slipDeg - 7.5) / 28, 0, 1) : 0;

    if (isDriftingNow) {
      this.driftPoints += (slipDeg * 2.8 + speedHoriz * 2.3) * this.driftCombo * dt;
      this.driftHoldTimer = 1.65;
      if (this.driftPoints > 450 * this.driftCombo && this.driftCombo < 5) this.driftCombo++;
    } else if (this.driftHoldTimer > 0) {
      this.driftHoldTimer -= dt;
      if (this.driftHoldTimer <= 0) {
        const banked = Math.round(this.driftPoints);
        if (banked >= 120) {
          this.totalScore += banked;
          this.onEvent?.('driftBank', { points: banked, combo: this.driftCombo });
        }
        this.driftPoints = 0; this.driftCombo = 1;
      }
    }
  }

  /** Guardrails against the car's real outline: it slides along the rail, and a hit with a corner turns it. */
  _collideRails(dt, prevX, prevZ) {
    this._scrapeTimer -= dt;
    const w = this.wheelOffsets;
    const halfW = Math.max(Math.abs(w[0].x), Math.abs(w[2].x)) + 0.13;
    const front = Math.max(w[0].z, w[1].z) + 0.97, rear = Math.min(w[2].z, w[3].z) - 0.97;
    const inReach = (o) => this.y < o.y + 0.7 && this.y > o.y - 1.5;

    for (const end of this.railEnds) {
      const dx = end.x - this.x, dz = end.z - this.z;
      if (dx * dx + dz * dz > 16 || !inReach(end)) continue;
      const sinY = Math.sin(this.yaw), cosY = Math.cos(this.yaw);
      const lx = dx * cosY - dz * sinY, lz = dx * sinY + dz * cosY;
      const inX = halfW - Math.abs(lx), inZ = Math.min(front - lz, lz - rear);
      if (inX <= 0 || inZ <= 0) continue;
      const sx = inX < inZ ? -Math.sign(lx) : 0, sz = inX < inZ ? 0 : (front - lz < lz - rear ? -1 : 1);
      this._railContact(sx * cosY + sz * sinY, sz * cosY - sx * sinY, Math.min(inX, inZ), dx, dz);
    }

    for (const rail of this.rails) {
      const reach = rail.len * 0.5 + 3;
      if (Math.abs(this.x - rail.x) > reach || Math.abs(this.z - rail.z) > reach || !inReach(rail)) continue;
      const tx = Math.sin(rail.yaw), tz = Math.cos(rail.yaw);
      // The side comes from the position before this step, so a fast car cannot end up behind the rail
      const side = (prevX - rail.x) * tz - (prevZ - rail.z) * tx >= 0 ? 1 : -1;
      const nx = tz * side, nz = -tx * side, face = side > 0 ? 0.083 : 0.285;   // beam in front, posts behind
      const sinY = Math.sin(this.yaw), cosY = Math.cos(this.yaw);
      let depth = 0, sum = 0, armX = 0, armZ = 0;   // the hit lands between the touching corners, nearer to the deeper one
      for (const lx of [-halfW, halfW]) for (const lz of [rear, front]) {
        const ax = lx * cosY + lz * sinY, az = lz * cosY - lx * sinY;
        const dx = this.x + ax - rail.x, dz = this.z + az - rail.z;
        if (Math.abs(dx * tx + dz * tz) > rail.len * 0.5) continue;
        const d = face - (dx * nx + dz * nz);
        // A corner that was already behind the rail came around its end, and the end handles it
        if (d - (prevX - this.x) * nx - (prevZ - this.z) * nz > 0.5) continue;
        if (d > 0) { depth = Math.max(depth, d); sum += d; armX += ax * d; armZ += az * d; }
      }
      if (depth > 0) this._railContact(nx, nz, depth, armX / sum, armZ / sum);
    }
  }

  /** Push the car out along the normal and apply the hit at `arm`, the contact point relative to the car. */
  _railContact(nx, nz, depth, armX, armZ) {
    this.x += nx * depth; this.z += nz * depth;
    const turnN = armZ * nx - armX * nz, turnT = armZ * nz + armX * nx;   // how strongly each direction turns the car
    const gyration2 = 2.0;                                                 // yaw inertia / mass of a 4.5 x 2 m car, m^2
    const vn = this.vx * nx + this.vz * nz + this.yawRate * turnN;
    if (vn >= 0) return;
    const hit = -vn * (vn < -3 ? 1.2 : 1) / (1 + turnN * turnN / gyration2);
    const slide = this.vx * nz - this.vz * nx + this.yawRate * turnT;
    const rub = clamp(-slide / (1 + turnT * turnT / gyration2), -0.3 * hit, 0.3 * hit);
    this.vx += nx * hit + nz * rub; this.vz += nz * hit - nx * rub;
    this.yawRate = clamp(this.yawRate + (turnN * hit + turnT * rub) / gyration2, -5, 5);

    const pos = [this.x + armX, this.y + 0.6, this.z + armZ];
    if (vn < -3) {
      this.onEvent?.('impact', { pos, intensity: clamp(-vn / 28, 0.15, 1) });
      this._scrapeTimer = 0.1;
    } else if (Math.abs(slide) > 6) {
      this.curbRumble = Math.max(this.curbRumble, 0.5);
      if (this._scrapeTimer <= 0) {
        this.onEvent?.('scrape', { pos });
        this._scrapeTimer = 0.05;
      }
    }
  }

  /** Angle of the steering wheel in the cabin, radians. As far as both hands can hold it */
  get handTurn() { return Math.max(-0.5, Math.min(0.5, this.steerAngle * 1.1)); }

  syncSceneEntities(scene, carIds) {
    quatFromAxisAngle(this._qYaw, 0, 1, 0, this.yaw);
    quatFromAxisAngle(this._qPitch, 1, 0, 0, this.pitch + this.suspPitch);
    quatFromAxisAngle(this._qRoll, 0, 0, 1, this.roll + this.suspRoll);
    quatMul(this._qTmp, this._qYaw, this._qPitch);
    quatMul(this.bodyQuat, this._qTmp, this._qRoll);

    const by = this.y + this.suspSquat;
    const q = this.bodyQuat;
    scene.setPosition(carIds.body, this.x, by, this.z);
    scene.setRotationQuat(carIds.body, q[0], q[1], q[2], q[3]);
    if (carIds.glass >= 0) {
      scene.setPosition(carIds.glass, this.x, by, this.z);
      scene.setRotationQuat(carIds.glass, q[0], q[1], q[2], q[3]);
    }
    if (carIds.dash >= 0) {
      scene.setPosition(carIds.dash, this.x, by, this.z);
      scene.setRotationQuat(carIds.dash, q[0], q[1], q[2], q[3]);
    }
    if (carIds.steer >= 0) {
      // The steering wheel is modelled around its own centre and turns in its tilted plane, together with the driver's hands
      const { wheel, tilt } = carIds.cabin;
      quatFromAxisAngle(this._qTmp, 0, -Math.sin(tilt), Math.cos(tilt), -this.handTurn);
      quatMul(this._qWheel, q, this._qTmp);
      rotateVecByQuat(this._vTmp, wheel, q);
      scene.setPosition(carIds.steer, this.x + this._vTmp[0], by + this._vTmp[1], this.z + this._vTmp[2]);
      scene.setRotationQuat(carIds.steer, this._qWheel[0], this._qWheel[1], this._qWheel[2], this._qWheel[3]);
    }
    if (carIds.door?.length) {
      // The door turns around its hinge: place = hinge - turned(hinge), then the pose of the body
      const { hinge, axis, open } = carIds.cabin;
      quatFromAxisAngle(this._qTmp, axis[0], axis[1], axis[2], open * this.doorOpen);
      rotateVecByQuat(this._vTmp, hinge, this._qTmp);
      for (let k = 0; k < 3; k++) this._vTmp[k] = hinge[k] - this._vTmp[k];
      rotateVecByQuat(this._vTmp, this._vTmp, q);
      quatMul(this._qWheel, q, this._qTmp);
      for (const id of carIds.door) {
        scene.setPosition(id, this.x + this._vTmp[0], by + this._vTmp[1], this.z + this._vTmp[2]);
        scene.setRotationQuat(id, this._qWheel[0], this._qWheel[1], this._qWheel[2], this._qWheel[3]);
      }
    }

    // 4 independent articulated wheels (independent vertical suspension travel + steering + rolling spin!)
    const wOffs = this.wheelOffsets;
    for (let i = 0; i < 4; i++) {
      const wo = wOffs[i];
      this._vTmp[0] = wo.x;
      this._vTmp[1] = wo.y - this.suspSquat * 0.5 + this.wheelTravel[i];
      this._vTmp[2] = wo.z;
      rotateVecByQuat(this._vTmp, this._vTmp, q);
      if (this.grounded) {
        const g = getWorldSurface(this.x + this._vTmp[0], this.z + this._vTmp[2]).y + wo.y - by;
        this._vTmp[1] = clamp(g, this._vTmp[1] - 0.2, this._vTmp[1] + 0.2);
      }
      scene.setPosition(carIds.wheels[i], this.x + this._vTmp[0], by + this._vTmp[1], this.z + this._vTmp[2]);

      quatFromAxisAngle(this._qTmp, 0, 1, 0, wo.front ? this.steerAngle : 0);
      quatFromAxisAngle(this._qRoll, 1, 0, 0, this.wheelSpin);
      quatMul(this._qPitch, this._qTmp, this._qRoll);
      quatMul(this._qWheel, q, this._qPitch);
      scene.setRotationQuat(carIds.wheels[i], this._qWheel[0], this._qWheel[1], this._qWheel[2], this._qWheel[3]);

      if (carIds.calipers?.length) {
        quatMul(this._qWheel, q, this._qTmp); // Steering without the spin
        scene.setPosition(carIds.calipers[i], this.x + this._vTmp[0], by + this._vTmp[1], this.z + this._vTmp[2]);
        scene.setRotationQuat(carIds.calipers[i], this._qWheel[0], this._qWheel[1], this._qWheel[2], this._qWheel[3]);
      }
    }

    const setAnchor = (out, lx, ly, lz) => {
      this._vTmp[0] = lx; this._vTmp[1] = ly; this._vTmp[2] = lz;
      rotateVecByQuat(this._vTmp, this._vTmp, q);
      out[0] = this.x + this._vTmp[0]; out[1] = by + this._vTmp[1]; out[2] = this.z + this._vTmp[2];
    };
    const rl = wOffs[2], rr = wOffs[3];
    setAnchor(this.rearLeftPos, rl.x, 0.14, rl.z);
    setAnchor(this.rearRightPos, rr.x, 0.14, rr.z);
    setAnchor(this.exhaustLeftPos, 0.24, 0.34, -2.34);
    setAnchor(this.exhaustRightPos, -0.24, 0.34, -2.34);
    setAnchor(this.headLightPos, 0.0, 1.0, 6.4);
    setAnchor(this.tailLightPos, 0.0, 0.85, -3.2);
  }
}

const CAR_HW = 0.95, CAR_HL = 2.35; // Half width and half length of a car in traffic

export class TrafficSystem {
  constructor(engine, specs, count = 28) {
    this.scene = engine.scene;
    this.cars = [];
    this._qYaw = new Float32Array(4);
    this._qPitch = new Float32Array(4);
    this._qBody = new Float32Array(4);
    this._qSteer = new Float32Array(4);
    this._qSpin = new Float32Array(4);
    this._qLocal = new Float32Array(4);
    this._qWheel = new Float32Array(4);
    this._vTmp = new Float32Array(3);
    this._near = [];

    for (let i = 0; i < count; i++) {
      const dir = (i & 1) ? 1 : -1;
      const laneOff = dir > 0 ? 4.5 : -4.5;
      const speed = 16.5 + ((i * 37) % 10) * 1.25;
      const spec = specs[i % specs.length];
      const entityId = this.scene.spawn(spec.bodyMesh, { position: [0, 2, 0] });
      const wheelIds = spec.wheelMeshes.map((wm) => this.scene.spawn(wm, { position: [0, 2, 0], castShadow: false }));
      const wheelRadius = spec.wheelOffsets[0]?.radius || 0.34;
      this.cars.push({
        entityId, wheelIds, wheelOffsets: spec.wheelOffsets, wheelRadius,
        wheelSpin: (i * 1.17) % (Math.PI * 2),
        dir, laneOff, speed, v: speed, // v = speed now, speed = cruising speed
        u: (i + 0.5) / count * MAIN_LOOP.length, s: 0, // Place on the loop: point index with a fraction, and metres
        lat: laneOff, goal: laneOff * dir, slope: 0, // Metres from the centre line, wanted place, sideways metres per metre
        hw: CAR_HW, hl: CAR_HL, margin: 0.7, think: i * 0.007, wait: 0, back: false, steer: 0,
        x: 0, y: 2, z: 0, yaw: 0,
        nearMissCooldown: 0, whooshCooldown: 0,
      });
    }
    this.step(0);
  }

  /** Puts an obstacle ({ x, z, yaw?, vx?, vz? }: a car when it has a yaw, else a person) into road coordinates */
  _onRoad(o) {
    const pts = MAIN_LOOP, n = pts.length;
    let best = 0, d2 = Infinity;
    for (let i = 0; i < n; i++) {
      const d = (pts[i].x - o.x) ** 2 + (pts[i].z - o.z) ** 2;
      if (d < d2) { d2 = d; best = i; }
    }
    if (d2 > 400) return null;
    const p = pts[best], h = Math.hypot(p.tx, p.tz), dx = o.x - p.x, dz = o.z - p.z, isCar = o.yaw != null;
    const a = isCar ? o.yaw - Math.atan2(p.tx, p.tz) : 0, c = Math.abs(Math.cos(a)), q = Math.abs(Math.sin(a));
    return {
      s: p.s + (dx * p.tx + dz * p.tz) / h, lat: dx * p.nx + dz * p.nz, dir: 1,
      v: ((o.vx || 0) * p.tx + (o.vz || 0) * p.tz) / h, guest: true, margin: isCar ? 0.8 : 1.1, pass: isCar ? 9 : 6,
      hw: isCar ? q * CAR_HL + c * CAR_HW : 0.35, hl: isCar ? c * CAR_HL + q * CAR_HW : 0.35,
    };
  }

  /**
   * Chooses the place across the road (`goal`) and the speed of one car. Sideways values are measured from the
   * centre line toward the car's own side, so its lane is at +4.5 and oncoming cars are at -4.5.
   */
  _plan(c, items, dt) {
    const L = MAIN_LOOP_LENGTH, near = this._near, me = c.lat * c.dir, lane = c.laneOff * c.dir;
    let n = 0;
    for (const q of items) {
      if (q === c) continue;
      let d = (q.s - c.s) * c.dir;
      d -= Math.round(d / L) * L;
      const v = q.v * q.dir * c.dir;
      if (d > 30 + c.v * 3.2 || d < -60 || (q.guest && v < -3)) continue; // The player racing at a car is the player's risk
      const e = near[n] || (near[n] = {});
      n++;
      e.d = d; e.v = v; e.x = q.lat * c.dir; e.to = q.guest ? e.x : q.goal * q.dir * c.dir; e.w = q.hw + CAR_HW + q.margin; e.l = q.hl + CAR_HL; e.slack = q.margin * 0.55; e.pass = q.pass;
      e.held = !q.guest && q.dir === c.dir && d > 0 && q.v < q.speed * 0.5 && Math.abs(me - e.x) < e.w - 0.3; // Waits for something ahead: nobody jumps the queue
      e.back = e.held && q.back;
      // Waits far enough from a standing obstacle to drive around it in one arc later
      const way = Math.min(e.x - e.w < -3 ? 9 : me - e.x + e.w, e.x + e.w > 7.4 ? 9 : e.x + e.w - me) - e.slack;
      e.room = Math.abs(v) < 0.5 && q.guest ? 4 + 2 * Math.max(0, way) : 3.5;
    }

    const aside = (e, x) => { // Metres still to go sideways on the way to `x` before `e` is clear. Aims for the full margin, drives on with half of it
      const side = x < e.x ? -1 : 1;
      return e.w - e.slack - side * (me - e.x) - 0.7 * Math.max(0, side * c.slope) * Math.max(0, e.d - e.l);
    };
    const free = (x) => { // Speed the road allows on the way to `x`
      let v = c.speed;
      for (let i = 0; i < n; i++) {
        const e = near[i], gap = e.d - e.l;
        if (e.d < 0) continue;
        if (Math.abs(x - e.x) < e.w - 0.05 || (e.held && gap > 0)) {
          const g = gap - e.room;
          v = Math.min(v, e.v < -0.5 ? Math.sqrt(10 * Math.max(0, g / 2 - 5)) : g > 0 ? Math.sqrt(e.v * e.v + 10 * g) : Math.max(0, e.v + g * 0.5));
        } else {
          const left = aside(e, x);
          if (left > 0.05) v = Math.min(v, Math.max(0, e.v + Math.max(0, gap - 0.4) * 0.85 / Math.sqrt(left)));
        }
      }
      return v;
    };
    c.think -= dt;
    if (c.think <= 0) {
      c.think = 0.2;
      const shut = (x) => { // Somebody is beside the car on the way to `x`, or comes up fast from behind
        for (let i = 0; i < n; i++) {
          const e = near[i], gap = Math.abs(e.d) - e.l, side = me < e.x ? -1 : 1, room = Math.min(side * (x - e.x), side * (x - e.to)) - e.w + 0.1;
          if (room >= 0 || Math.abs(x - me) < 0.3) continue;
          if (gap < 1.2 && Math.abs(me - e.x) > e.w * 0.6) return true;
          const closing = e.d < 0 ? e.v - c.v : c.v - e.v;
          if (Math.abs(me - e.x) > e.w - 0.3 && e.v > -0.5 && gap < 2 + Math.max(0, closing) * (e.d < 0 ? 1.8 : 0.6)) return true;
        }
        return false;
      };
      let best = -Infinity, goal = c.goal;
      const offer = (x) => {
        if (x < -3 || x > 7.4) return;
        const v = free(x), score = v + 8 * Math.min(1, v) - 0.5 * Math.abs(x - lane) - 0.25 * Math.abs(x - c.goal) - (shut(x) ? 1000 : 0);
        if (score > best) { best = score; goal = x; }
      };
      offer(lane); offer(c.goal);
      for (let i = 0; i < n; i++) if (near[i].d > -near[i].l && !near[i].held) { offer(near[i].x - near[i].w); offer(near[i].x + near[i].w); }
      c.goal = best > -500 ? goal : me;
    }

    let limit = free(c.goal), tight = false, give = false, shutBehind = false;
    for (let i = 0; i < n; i++) {
      const e = near[i], off = Math.abs(me - e.x), gap = e.d - e.l;
      if (e.pass && Math.abs(e.d) < e.l + 14 && off < e.w + 1.5) limit = Math.min(limit, Math.max(e.pass, e.v + 6));
      if (e.d < 0) { if (-gap - 2 * e.l < 1.5 && off < e.w) shutBehind = true; continue; }
      if (e.held) { if (e.back && gap < 5 && off < e.w) tight = give = true; continue; } // The car ahead needs room to back up
      const left = aside(e, c.goal);
      if (Math.abs(e.v) < 0.5 && left > 0.05 && gap < Math.max(1, 2 * Math.sqrt(left / 0.17) - 1) + (c.back ? 2 : 0)) tight = true;
    }
    // Stands too close to steer out: wait a moment, then back up until there is room for the turn
    c.wait = tight && Math.abs(c.v) < 0.3 && limit < 0.6 ? c.wait + dt : 0;
    if (c.wait > 1.2 || give) c.back = true;
    if (!tight) c.back = false;
    if (c.back) limit = shutBehind ? 0 : -1.6;
    c.v += clamp(limit - c.v, -16 * dt, 3.5 * dt);
  }

  step(dt, obstacles = []) {
    const pts = MAIN_LOOP, n = pts.length, sc = this.scene;
    if (dt > 0) {
      const items = [...this.cars];
      for (const o of obstacles) { const q = this._onRoad(o); if (q) items.push(q); }
      for (const c of this.cars) this._plan(c, items, dt);
    }
    for (let i = 0; i < this.cars.length; i++) {
      const c = this.cars[i];
      if (c.nearMissCooldown > 0) c.nearMissCooldown -= dt;
      if (c.whooshCooldown > 0) c.whooshCooldown -= dt;
      const from = pts[Math.floor(c.u) % n], to = pts[(Math.floor(c.u) + 1) % n];
      const span = Math.hypot(to.x - from.x, to.y - from.y, to.z - from.z);
      c.u = (c.u + c.dir * c.v * dt / span + n) % n;
      c.wheelSpin += (c.v / c.wheelRadius) * dt;

      // Steer toward the wanted place: the wheels turn a real car along an arc, it never slides sideways
      const way = Math.abs(c.v) * dt, bend = Math.min(0.17, 3 / (c.v * c.v + 0.01)), gone = c.goal - c.lat * c.dir;
      const want = c.v < 0 ? 0 : clamp(Math.sign(gone) * Math.min(Math.sqrt(1.5 * bend * Math.abs(gone)), Math.abs(gone) * 0.5), -0.5, 0.5);
      const turn = clamp(want - c.slope, -bend * way, bend * way);
      c.slope += turn;
      c.lat += c.slope * c.v * dt * c.dir;

      const i0 = Math.floor(c.u) % n, i1 = (i0 + 1) % n, t = c.u - Math.floor(c.u);
      const a = pts[i0], b = pts[i1];
      c.s = a.s + ((i1 ? b.s : MAIN_LOOP_LENGTH) - a.s) * t;
      const cx = a.x + (b.x - a.x) * t, cy = a.y + (b.y - a.y) * t, cz = a.z + (b.z - a.z) * t;
      const nx = a.nx + (b.nx - a.nx) * t, nz = a.nz + (b.nz - a.nz) * t;
      const tx = (a.tx + (b.tx - a.tx) * t) * c.dir, ty = (a.ty + (b.ty - a.ty) * t) * c.dir, tz = (a.tz + (b.tz - a.tz) * t) * c.dir;
      const curv = (a.curv + (b.curv - a.curv) * t) * c.dir;

      c.x = cx + nx * c.lat; c.y = cy + roadCrown(c.lat, MAIN_HALF_WIDTH); c.z = cz + nz * c.lat;
      c.yaw = Math.atan2(tx + nx * c.slope * c.dir, tz + nz * c.slope * c.dir);
      const pitch = -Math.asin(clamp(ty, -0.45, 0.45));

      quatFromAxisAngle(this._qYaw, 0, 1, 0, c.yaw);
      quatFromAxisAngle(this._qPitch, 1, 0, 0, pitch);
      quatMul(this._qBody, this._qYaw, this._qPitch);

      sc.setPosition(c.entityId, c.x, c.y, c.z);
      sc.setRotationQuat(c.entityId, this._qBody[0], this._qBody[1], this._qBody[2], this._qBody[3]);

      // Independently spin all 4 NPC wheels + subtly steer front wheels into highway curves!
      c.steer += (clamp(-curv * 2.1 - (way > 1e-4 ? turn / way : 0) * 2.7, -0.5, 0.5) - c.steer) * Math.min(1, way * 1.5);
      quatFromAxisAngle(this._qSpin, 1, 0, 0, c.wheelSpin);
      for (let w = 0; w < 4; w++) {
        const wo = c.wheelOffsets[w];
        this._vTmp[0] = wo.x; this._vTmp[1] = wo.y; this._vTmp[2] = wo.z;
        rotateVecByQuat(this._vTmp, this._vTmp, this._qBody);
        sc.setPosition(c.wheelIds[w], c.x + this._vTmp[0], c.y + this._vTmp[1], c.z + this._vTmp[2]);

        if (wo.front) {
          quatFromAxisAngle(this._qSteer, 0, 1, 0, c.steer);
          quatMul(this._qLocal, this._qSteer, this._qSpin);
          quatMul(this._qWheel, this._qBody, this._qLocal);
        } else {
          quatMul(this._qWheel, this._qBody, this._qSpin);
        }
        sc.setRotationQuat(c.wheelIds[w], this._qWheel[0], this._qWheel[1], this._qWheel[2], this._qWheel[3]);
      }
    }
  }
}
