/**
 * Zero-allocation 3D math utilities operating directly on Float32Array views.
 * Column-major matrices matching WGSL mat4x4f and WebGPU [0, 1] Reverse-Z clip space.
 */

export function mat4Identity(out, o = 0) {
  out.fill(0, o, o + 16);
  out[o] = out[o + 5] = out[o + 10] = out[o + 15] = 1;
  return out;
}

export function mat4FromTRS(out, o, px, py, pz, qx, qy, qz, qw, sx, sy, sz) {
  const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
  const xx = qx * x2, xy = qx * y2, xz = qx * z2;
  const yy = qy * y2, yz = qy * z2, zz = qz * z2;
  const wx = qw * x2, wy = qw * y2, wz = qw * z2;
  out[o] = (1 - (yy + zz)) * sx;
  out[o + 1] = (xy + wz) * sx;
  out[o + 2] = (xz - wy) * sx;
  out[o + 3] = 0;
  out[o + 4] = (xy - wz) * sy;
  out[o + 5] = (1 - (xx + zz)) * sy;
  out[o + 6] = (yz + wx) * sy;
  out[o + 7] = 0;
  out[o + 8] = (xz + wy) * sz;
  out[o + 9] = (yz - wx) * sz;
  out[o + 10] = (1 - (xx + yy)) * sz;
  out[o + 11] = 0;
  out[o + 12] = px;
  out[o + 13] = py;
  out[o + 14] = pz;
  out[o + 15] = 1;
}

const _m = new Float32Array(16);
export function mat4Mul(out, oo, a, ao, b, bo) {
  for (let c = 0; c < 16; c += 4)
    for (let r = 0; r < 4; r++)
      _m[c + r] = a[ao + r] * b[bo + c] + a[ao + 4 + r] * b[bo + c + 1] + a[ao + 8 + r] * b[bo + c + 2] + a[ao + 12 + r] * b[bo + c + 3];
  out.set(_m, oo);
}

export function mat4PerspectiveReverseZ(out, fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (far - near);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = near * nf;
  out[11] = -1;
  out[14] = far * near * nf;
}

export function mat4OrthoWebGPU(out, l, r, b, t, n, f) {
  const rl = 1 / (r - l), tb = 1 / (t - b), fn = 1 / (f - n);
  out.fill(0);
  out[0] = 2 * rl;
  out[5] = 2 * tb;
  out[10] = -fn;
  out[12] = -(r + l) * rl;
  out[13] = -(t + b) * tb;
  out[14] = -n * fn;
  out[15] = 1;
}

export function mat4LookAt(out, ex, ey, ez, tx, ty, tz, ux, uy, uz) {
  let zx = ex - tx, zy = ey - ty, zz = ez - tz;
  let len = Math.hypot(zx, zy, zz);
  if (len < 1e-8) { zx = 0; zy = 0; zz = 1; }
  else { zx /= len; zy /= len; zz /= len; }

  let xx = uy * zz - uz * zy, xy = uz * zx - ux * zz, xz = ux * zy - uy * zx;
  len = Math.hypot(xx, xy, xz);
  if (len < 1e-6) {
    // View direction is parallel to `up` (e.g. top-down camera [0, H, 0] -> [0, 0, 0] with up [0, 1, 0])
    if (Math.abs(zy) < 0.999) { ux = 0; uy = 1; uz = 0; }
    else { ux = 0; uy = 0; uz = zy > 0 ? -1 : 1; }
    xx = uy * zz - uz * zy; xy = uz * zx - ux * zz; xz = ux * zy - uy * zx;
    len = Math.hypot(xx, xy, xz) || 1;
  }
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * ex + xy * ey + xz * ez);
  out[13] = -(yx * ex + yy * ey + yz * ez);
  out[14] = -(zx * ex + zy * ey + zz * ez);
  out[15] = 1;
}

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const perp = (v) => cross(v, Math.abs(v[0]) < Math.abs(v[1]) ? [1, 0, 0] : [0, 1, 0]);
const firstUnit = (...vs) => {
  for (const v of vs) {
    const l = Math.hypot(...v);
    if (l > 0) return v.map((x) => x / l);
  }
  return [1, 0, 0];
};
const snap = (s) => (Math.abs(s) < 1e-7 ? 0 : s);

/**
 * Splits a matrix into position, unit quaternion and scale. Collapsed axes report scale 0;
 * their direction is rebuilt from the remaining axes, so the rotation is always valid.
 */
export function mat4DecomposeTRS(m, o = 0) {
  const px = m[o + 12], py = m[o + 13], pz = m[o + 14];
  let c0x = m[o], c0y = m[o + 1], c0z = m[o + 2];
  let c1x = m[o + 4], c1y = m[o + 5], c1z = m[o + 6];
  const c2x = m[o + 8], c2y = m[o + 9], c2z = m[o + 10];
  const det = c0x * (c1y * c2z - c1z * c2y) - c1x * (c0y * c2z - c0z * c2y) + c2x * (c0y * c1z - c0z * c1y);
  let sx = Math.hypot(c0x, c0y, c0z);
  const sy = Math.hypot(c1x, c1y, c1z), sz = Math.hypot(c2x, c2y, c2z);
  if (det < 0) sx = -sx;
  const c1 = [c1x, c1y, c1z], c2 = [c2x, c2y, c2z];
  if (sx) { c0x /= sx; c0y /= sx; c0z /= sx; }
  else [c0x, c0y, c0z] = firstUnit(cross(c1, c2), perp(c1), perp(c2));
  if (sy) { c1x /= sy; c1y /= sy; c1z /= sy; }
  // Re-orthogonalize columns so mirrored/sheared ancestor hierarchies always yield a unit SO(3) quaternion
  const d01 = c0x * c1x + c0y * c1y + c0z * c1z;
  c1x -= d01 * c0x; c1y -= d01 * c0y; c1z -= d01 * c0z;
  const l1 = Math.hypot(c1x, c1y, c1z);
  if (l1 > 1e-13) { c1x /= l1; c1y /= l1; c1z /= l1; }
  else { const c0 = [c0x, c0y, c0z]; [c1x, c1y, c1z] = firstUnit(cross(c2, c0), perp(c0)); }
  const r2x = c0y * c1z - c0z * c1y, r2y = c0z * c1x - c0x * c1z, r2z = c0x * c1y - c0y * c1x;

  const tr = c0x + c1y + r2z;
  let qx, qy, qz, qw;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    qw = 0.25 * s; qx = (c1z - r2y) / s; qy = (r2x - c0z) / s; qz = (c0y - c1x) / s;
  } else if (c0x > c1y && c0x > r2z) {
    const s = Math.sqrt(1 + c0x - c1y - r2z) * 2;
    qw = (c1z - r2y) / s; qx = 0.25 * s; qy = (c0y + c1x) / s; qz = (r2x + c0z) / s;
  } else if (c1y > r2z) {
    const s = Math.sqrt(1 + c1y - c0x - r2z) * 2;
    qw = (r2x - c0z) / s; qx = (c0y + c1x) / s; qy = 0.25 * s; qz = (c1z + r2y) / s;
  } else {
    const s = Math.sqrt(1 + r2z - c0x - c1y) * 2;
    qw = (c0y - c1x) / s; qx = (r2x + c0z) / s; qy = (c1z + r2y) / s; qz = 0.25 * s;
  }
  const ql = Math.hypot(qx, qy, qz, qw) || 1;
  return { pos: [px, py, pz], rot: [qx / ql, qy / ql, qz / ql, qw / ql], scale: [snap(sx), snap(sy), snap(sz)] };
}

const _aug = new Float64Array(32);
export function mat4Invert(out, m) {
  _aug.fill(0);
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) _aug[r * 8 + c] = m[c * 4 + r];
    _aug[r * 8 + 4 + r] = 1;
  }
  for (let i = 0; i < 4; i++) {
    let piv = i;
    for (let r = i + 1; r < 4; r++) if (Math.abs(_aug[r * 8 + i]) > Math.abs(_aug[piv * 8 + i])) piv = r;
    const pv = _aug[piv * 8 + i];
    if (Math.abs(pv) < 1e-12) { mat4Identity(out); return false; }
    if (piv !== i) for (let c = 0; c < 8; c++) { const t = _aug[i * 8 + c]; _aug[i * 8 + c] = _aug[piv * 8 + c]; _aug[piv * 8 + c] = t; }
    const inv = 1 / pv;
    for (let c = 0; c < 8; c++) _aug[i * 8 + c] *= inv;
    for (let r = 0; r < 4; r++) {
      if (r === i) continue;
      const f = _aug[r * 8 + i];
      if (f) for (let c = 0; c < 8; c++) _aug[r * 8 + c] -= f * _aug[i * 8 + c];
    }
  }
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) out[c * 4 + r] = _aug[r * 8 + 4 + c];
  return true;
}

export function extractFrustumPlanesReverseZ(out24, vp) {
  const sp = (i, a, b, c, d) => {
    const inv = 1 / (Math.hypot(a, b, c) || 1), o = i * 4;
    out24[o] = a * inv; out24[o + 1] = b * inv; out24[o + 2] = c * inv; out24[o + 3] = d * inv;
  };
  for (let r = 0; r < 2; r++) {
    sp(r * 2, vp[3] + vp[r], vp[7] + vp[4 + r], vp[11] + vp[8 + r], vp[15] + vp[12 + r]);
    sp(r * 2 + 1, vp[3] - vp[r], vp[7] - vp[4 + r], vp[11] - vp[8 + r], vp[15] - vp[12 + r]);
  }
  sp(4, vp[2], vp[6], vp[10], vp[14]);
  sp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
}

export function quatFromEulerYXZ(out, o, rx, ry, rz) {
  const cx = Math.cos(rx * 0.5), sx = Math.sin(rx * 0.5);
  const cy = Math.cos(ry * 0.5), sy = Math.sin(ry * 0.5);
  const cz = Math.cos(rz * 0.5), sz = Math.sin(rz * 0.5);
  out[o] = sx * cy * cz + cx * sy * sz;
  out[o + 1] = cx * sy * cz - sx * cy * sz;
  out[o + 2] = cx * cy * sz - sx * sy * cz;
  out[o + 3] = cx * cy * cz + sx * sy * sz;
}

export function quatSlerp(out, o, a, ao, b, bo, t) {
  // Fast shortest-path NLERP (zero trig, industry standard for skeletal animation tracks)
  const ax = a[ao], ay = a[ao + 1], az = a[ao + 2], aw = a[ao + 3];
  let bx = b[bo], by = b[bo + 1], bz = b[bo + 2], bw = b[bo + 3];
  if (ax * bx + ay * by + az * bz + aw * bw < 0) { bx = -bx; by = -by; bz = -bz; bw = -bw; }
  const s0 = 1 - t;
  const rx = s0 * ax + t * bx, ry = s0 * ay + t * by, rz = s0 * az + t * bz, rw = s0 * aw + t * bw;
  const inv = 1 / (Math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw) || 1);
  out[o] = rx * inv; out[o + 1] = ry * inv; out[o + 2] = rz * inv; out[o + 3] = rw * inv;
}
