/**
 * Optional Game-Dev Spatial Hash Broadphase & Raycast Module (kept outside core <=16 KB bundle).
 * Plug directly into Nano3D's SceneSoA for instant shooting, picking, and 3D character collision.
 */

export class SpatialWorld {
  constructor(cellSize = 4.0) {
    this.cellSize = cellSize;
    this.invCell = 1 / cellSize;
    this.cells = new Map();
    this.bodies = new Map(); // id -> { id, cx, cy, cz, rx, ry, rz, layer }
  }

  _key(ix, iy, iz) { return `${ix},${iy},${iz}`; }

  upsertAABB(id, cx, cy, cz, rx, ry, rz, layer = 1) {
    this.remove(id);
    const body = { id, cx, cy, cz, rx, ry, rz, layer, keys: [] };
    const x0 = Math.floor((cx - rx) * this.invCell), x1 = Math.floor((cx + rx) * this.invCell);
    const y0 = Math.floor((cy - ry) * this.invCell), y1 = Math.floor((cy + ry) * this.invCell);
    const z0 = Math.floor((cz - rz) * this.invCell), z1 = Math.floor((cz + rz) * this.invCell);
    for (let x = x0; x <= x1; x++) {
      for (let y = y0; y <= y1; y++) {
        for (let z = z0; z <= z1; z++) {
          const k = this._key(x, y, z);
          let set = this.cells.get(k);
          if (!set) { set = new Set(); this.cells.set(k, set); }
          set.add(body);
          body.keys.push(k);
        }
      }
    }
    this.bodies.set(id, body);
  }

  remove(id) {
    const b = this.bodies.get(id);
    if (!b) return;
    for (const k of b.keys) {
      const s = this.cells.get(k);
      if (s) { s.delete(b); if (s.size === 0) this.cells.delete(k); }
    }
    this.bodies.delete(id);
  }

  queryOverlaps(cx, cy, cz, rx, ry, rz, layerMask = 0xffffffff) {
    const out = [];
    const seen = new Set();
    const x0 = Math.floor((cx - rx) * this.invCell), x1 = Math.floor((cx + rx) * this.invCell);
    const y0 = Math.floor((cy - ry) * this.invCell), y1 = Math.floor((cy + ry) * this.invCell);
    const z0 = Math.floor((cz - rz) * this.invCell), z1 = Math.floor((cz + rz) * this.invCell);
    for (let x = x0; x <= x1; x++) {
      for (let y = y0; y <= y1; y++) {
        for (let z = z0; z <= z1; z++) {
          const set = this.cells.get(this._key(x, y, z));
          if (!set) continue;
          for (const b of set) {
            if (seen.has(b.id) || (b.layer & layerMask) === 0) continue;
            seen.add(b.id);
            if (Math.abs(cx - b.cx) <= rx + b.rx && Math.abs(cy - b.cy) <= ry + b.ry && Math.abs(cz - b.cz) <= rz + b.rz) {
              out.push(b.id);
            }
          }
        }
      }
    }
    return out;
  }

  raycast(ox, oy, oz, dx, dy, dz, maxDist = 200, layerMask = 0xffffffff) {
    let bestT = maxDist;
    let bestId = -1;
    const invX = Math.abs(dx) > 1e-8 ? 1 / dx : 1e12;
    const invY = Math.abs(dy) > 1e-8 ? 1 / dy : 1e12;
    const invZ = Math.abs(dz) > 1e-8 ? 1 / dz : 1e12;

    for (const b of this.bodies.values()) {
      if ((b.layer & layerMask) === 0) continue;
      const t1 = (b.cx - b.rx - ox) * invX, t2 = (b.cx + b.rx - ox) * invX;
      const t3 = (b.cy - b.ry - oy) * invY, t4 = (b.cy + b.ry - oy) * invY;
      const t5 = (b.cz - b.rz - oz) * invZ, t6 = (b.cz + b.rz - oz) * invZ;
      const tmin = Math.max(Math.min(t1, t2), Math.min(t3, t4), Math.min(t5, t6));
      const tmax = Math.min(Math.max(t1, t2), Math.max(t3, t4), Math.max(t5, t6));
      if (tmax >= Math.max(0, tmin) && tmin < bestT) {
        bestT = Math.max(0, tmin);
        bestId = b.id;
      }
    }
    return bestId >= 0 ? { id: bestId, distance: bestT, point: [ox + dx * bestT, oy + dy * bestT, oz + dz * bestT] } : null;
  }
}
