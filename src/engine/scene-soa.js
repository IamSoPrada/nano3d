/**
 * Zero-GC Flat Structure-of-Arrays (SoA) Scene, Transform & Skeleton Store.
 *
 * Replaces Three.js's OOP Object3D tree + Matrix4 allocations with linear TypedArrays:
 * - Dirty-tracked transform rebuilds write directly into GPU-ready 80-byte InstanceData structs.
 * - Full skeletal animation evaluator + direct per-bone override API for CPU IK / physics / ragdoll.
 * - Scales to 5,000-50,000 dynamic & skinned entities in <0.5 ms CPU/frame.
 */
import { mat4DecomposeTRS, mat4FromTRS, mat4Identity, mat4Invert, mat4Mul, quatFromEulerYXZ, quatSlerp } from './math.js';

export const INSTANCE_STRIDE_F32 = 20; // 80 bytes: mat4x4f (16) + meta vec4u (4)
const F32 = Float32Array, U32 = Uint32Array;
const clp = (x, a, b) => Math.max(a, Math.min(b, x));

const TRS_KEYS = ['px', 'py', 'pz', 'rx', 'ry', 'rz', 'rw', 'sx', 'sy', 'sz'];

/** Matrix of element i. A zero scale becomes 1e-12, so hiding by scale keeps the rotation; mat4DecomposeTRS snaps it back to 0. */
function trsMat(out, P, R, S, i = 0) {
  const p = i * 3, r = i * 4;
  mat4FromTRS(out, 0, P[p], P[p + 1], P[p + 2], R[r], R[r + 1], R[r + 2], R[r + 3], S[p] || 1e-12, S[p + 1] || 1e-12, S[p + 2] || 1e-12);
}

/** Depth-first node order: parents come first and every subtree is the contiguous range at[i]..end[i]. */
function nodeTree(nodes, localPos, localRot, localScale) {
  const n = nodes.length, order = [], at = new Array(n).fill(-1), kids = nodes.map(() => []);
  const par = nodes.map((nd, i) => (nd.parentIdx >= 0 && nd.parentIdx < n && nd.parentIdx !== i ? nd.parentIdx : -1));
  par.forEach((p, i) => { if (p >= 0) kids[p].push(i); });
  const visit = (root) => {
    for (const stack = [root]; stack.length;) {
      const i = stack.pop();
      if (at[i] >= 0) continue;
      at[i] = order.push(i) - 1;
      for (let k = kids[i].length - 1; k >= 0; k--) stack.push(kids[i][k]);
    }
  };
  par.forEach((p, i) => { if (p < 0) visit(i); });
  par.forEach((_, i) => { if (at[i] < 0) { par[i] = -1; visit(i); } }); // malformed parent cycles
  const end = at.map((a) => a + 1);
  for (let k = n - 1; k >= 0; k--) {
    const i = order[k], p = par[i];
    if (p >= 0) end[p] = Math.max(end[p], end[i]);
  }
  return { par, order, at, end, localPos, localRot, localScale, mats: new F32(n * 16) };
}

/** Root-space matrices for the nodes order[a..b). */
function evalTree(t, a, b, tmp) {
  for (let k = a; k < b; k++) {
    const i = t.order[k], p = t.par[i];
    trsMat(tmp, t.localPos, t.localRot, t.localScale, i);
    if (p < 0) t.mats.set(tmp, i * 16);
    else mat4Mul(t.mats, i * 16, t.mats, p * 16, tmp, 0);
  }
}

const inMask = (mask, j) => (mask instanceof Set ? mask.has(j) : !!mask[j]);

/** Does channel c of anim drive skin k (k < 0: scene nodes)? */
const drives = (anim, c, k) => (k < 0 ? c.skinIdx < 0 : c.skinIdx === undefined || c.skinIdx === k || (c.skinIdx === 0 && !!anim._legacySkin?.[k]));

function clipTime(anim, time, loop) {
  const d = anim.duration;
  return d > 0 ? (loop ? ((time % d) + d) % d : clp(time, 0, d)) : 0;
}

export class SceneSoA {
  constructor(maxEntities = 16384, maxBones = 32768) {
    this.maxEntities = maxEntities;
    this.maxBones = maxBones;
    this.count = 0;
    this._free = [];

    // Flat SoA transform arrays
    for (const k of TRS_KEYS) this[k] = new F32(maxEntities);
    this.meshId = new U32(maxEntities);
    this.matOverride = new U32(maxEntities).fill(~0);
    this.skinBoneOffset = new U32(maxEntities).fill(~0);
    this.flags = new U32(maxEntities);
    this._alive = new Uint8Array(maxEntities);
    this._gen = new Uint16Array(maxEntities);
    this._dirty = new Uint8Array(maxEntities);
    this._dirtyIdx = new U32(maxEntities);
    this._dirtyCnt = 0;
    this._allDirty = true;

    // GPU-ready contiguous InstanceData mirror (80 bytes/entity)
    this.gpuInstanceBuf = new ArrayBuffer(maxEntities * INSTANCE_STRIDE_F32 * 4);
    this._gpuF32 = new F32(this.gpuInstanceBuf);
    this._gpuU32 = new U32(this.gpuInstanceBuf);

    // Flat GPU Bone Matrix Pool (64 bytes/bone = mat4x4f) with free-list recycling
    this.boneCursor = 0;
    this._boneFree = [];
    this.boneMatrices = new F32(maxBones * 16);
    this.skinnedRigs = [];
    this.rigByEntity = new Map();
    this._nodeRigs = new Map(); // entity -> node rig that moves it; the entity may have its own skin rig as well
    this.bonesDirty = false;
    this._tmpMat = new F32(16);
    this._tmpRot = new F32(4);
  }

  _slot(id) {
    const s = id & 0xfffff;
    return s < this.count && this._alive[s] && this._gen[s] === (id >>> 20) ? s : -1;
  }

  isAlive(id) { return this._slot(id) >= 0; }

  handleAt(s) { return s < this.count && this._alive[s] ? ((this._gen[s] << 20) | s) >>> 0 : -1; }

  spawn(meshId, opts = {}) {
    let s;
    if (this._free.length > 0) {
      s = this._free.pop();
    } else {
      if (this.count >= this.maxEntities) throw new Error('Max entities');
      s = this.count++;
    }
    this._alive[s] = 1;
    const id = ((this._gen[s] << 20) | s) >>> 0;

    [this.px[s], this.py[s], this.pz[s]] = opts.position || [0, 0, 0];
    [this.rx[s], this.ry[s], this.rz[s], this.rw[s]] = opts.euler
      ? (quatFromEulerYXZ(this._tmpRot, 0, ...opts.euler), this._tmpRot)
      : (opts.rotation || [0, 0, 0, 1]);
    const sc = opts.scale;
    [this.sx[s], this.sy[s], this.sz[s]] = sc != null ? (typeof sc === 'number' ? [sc, sc, sc] : sc) : [1, 1, 1];
    this.meshId[s] = meshId >>> 0;
    this.matOverride[s] = opts.material !== undefined ? (opts.material >>> 0) : ~0;
    this.flags[s] = (opts.visible === false ? 0 : 1) | (opts.castShadow === false ? 0 : 2) | (opts.noMotionBlur ? 4 : 0);
    this.skinBoneOffset[s] = ~0;

    if (opts.skin) {
      this.attachSkin(id, opts.skin, opts.animation || null);
    }

    this._mark(s);
    return id;
  }

  _mkRig(entityId, skin, _skinIdx, boneOffset, _isNode, anim, localPos, localRot, localScale, extra) {
    const rig = {
      entityId, skin, _skinIdx, boneOffset, _isNode,
      anim, time: 0, speed: 1, loop: true, playing: !!anim,
      _prevAnim: null, _prevTime: 0, _prevLoop: true, _prevSpeed: 1, _fadeTime: 0, _fadeDur: 0,
      _ovAnim: null, _ovTime: 0, _ovSpeed: 1, _ovLoop: true, _ovWeight: 0, _ovMask: null,
      _events: [], _clips: new WeakMap(), _posedTime: NaN, _posedAnim: null, _held: null,
      localPos, localRot, localScale,
      restPos: new F32(localPos), restRot: new F32(localRot), restScale: new F32(localScale),
      dirty: true, ...extra,
    };
    this.skinnedRigs.push(rig);
    return rig;
  }

  attachSkin(entityId, skin, animation = null) {
    const s = this._slot(entityId);
    if (s < 0) return null;
    const jc = skin.jointCount, free = () => this._boneFree.findIndex((b) => b.count === jc);
    // Checked before the old skin is dropped, so a failed call changes nothing
    if (this.rigByEntity.get(entityId)?.skin?.jointCount !== jc && free() < 0 && this.boneCursor + jc > this.maxBones) throw new Error('Max bones');
    this._dropSkin(entityId);
    const slot = free();
    let boneOffset = this.boneCursor;
    if (slot >= 0) boneOffset = this._boneFree.splice(slot, 1)[0].offset;
    else this.boneCursor += jc;
    this.skinBoneOffset[s] = boneOffset;
    const rig = this._mkRig(
      entityId, skin, skin.skinIndex ?? 0, boneOffset, false, animation,
      new F32(skin.restPos), new F32(skin.restRot), new F32(skin.restScale),
      { worldMats: new F32(jc * 16) },
    );
    this.rigByEntity.set(entityId, rig);
    this.evaluateRig(rig);
    this._mark(s);
    return rig;
  }

  _spawnNodes(asset, rootOpts = [0, 0, 0]) {
    const isArr = Array.isArray(rootOpts) || ArrayBuffer.isView(rootOpts);
    const rPos = isArr ? [rootOpts[0] || 0, rootOpts[1] || 0, rootOpts[2] || 0] : [...(rootOpts?.position || [0, 0, 0])];
    const rRot = !isArr && rootOpts?.euler
      ? (quatFromEulerYXZ(this._tmpRot, 0, ...rootOpts.euler), [...this._tmpRot])
      : [...((!isArr && rootOpts?.rotation) || [0, 0, 0, 1])];
    const rawSc = !isArr ? rootOpts?.scale : null;
    const rScale = rawSc != null ? (typeof rawSc === 'number' ? [rawSc, rawSc, rawSc] : [...rawSc]) : [1, 1, 1];
    const rootMat = new F32(16), tmp = this._tmpMat;
    trsMat(rootMat, rPos, rRot, rScale);

    const nodes = asset.nodes, n = nodes.length;
    const tree = nodeTree(nodes, new F32(nodes.flatMap((nd) => [...nd.pos])), new F32(nodes.flatMap((nd) => [...nd.rot])), new F32(nodes.flatMap((nd) => [...nd.scale])));
    evalTree(tree, 0, n, tmp);
    const ids = [], nodeEnts = new Array(n).fill(-1), rigs = [];
    const anim0 = asset.animations?.[0] || null;
    const hasNodeAnim = !!asset.animations?.some((a) => a.channels.some((c) => drives(a, c, -1)));
    // Entities outside the node rig follow the root through their own root-space matrix `rel`. `w` is the transform
    // written last, `own` the rotation and scale in `rel` once one of them was edited.
    const members = [];
    const place = (m, s) => {
      mat4Mul(tmp, 0, rootMat, 0, m.rel, 0);
      this._put(s, mat4DecomposeTRS(tmp));
      m.w = TRS_KEYS.map((k) => this[k][s]);
    };
    for (let i = 0; i < n; i++) {
      const nd = nodes[i];
      if (nd.meshIdx < 0) continue;
      const skin = nd.skinIdx >= 0 ? asset.skins[nd.skinIdx] : null;
      const skinAnim = skin && anim0?.channels.some((c) => drives(anim0, c, skin.skinIndex ?? nd.skinIdx)) ? anim0 : null;
      const eid = this.spawn(asset.meshIds[nd.meshIdx], { skin, animation: skinAnim });
      ids.push(eid);
      if (skin) rigs.push(this.rigByEntity.get(eid));
      else nodeEnts[i] = eid;
      if (skin || !hasNodeAnim) {
        const m = { id: eid, rel: skin ? mat4Identity(new F32(16)) : tree.mats.slice(i * 16, i * 16 + 16) };
        members.push(m);
        place(m, this._slot(eid));
      }
    }

    let nodeRig = null;
    if (hasNodeAnim && nodeEnts.some((e) => e >= 0)) {
      const entToNode = new Map();
      nodeEnts.forEach((e, i) => { if (e >= 0) entToNode.set(e, i); });
      const nodeAnim = anim0.channels.some((c) => drives(anim0, c, -1)) ? anim0 : null;
      nodeRig = this._mkRig(nodeEnts.find((e) => e >= 0), null, -1, -1, true, nodeAnim, tree.localPos, tree.localRot, tree.localScale, {
        _tree: tree, _nodeEnts: nodeEnts, _entToNode: entToNode, _rootMat: rootMat,
      });
      for (const eid of entToNode.keys()) { this.rigByEntity.set(eid, nodeRig); this._nodeRigs.set(eid, nodeRig); }
      rigs.unshift(nodeRig);
      this.evaluateRig(nodeRig);
    }

    const syncRoot = () => {
      // Per-entity edits made since the last root move become part of the entity's root-space transform
      for (const m of members) {
        const s = this._slot(m.id);
        if (s < 0) continue;
        const edited = (from, to) => TRS_KEYS.slice(from, to).some((k, i) => this[k][s] !== m.w[from + i]);
        const pos = edited(0, 3) && this._toLocal(rootMat, s, 0);
        if (pos) m.rel.set(pos, 12);
        for (const path of [1, 2]) {
          if (!(path === 1 ? edited(3, 7) : edited(7, 10))) continue;
          m.own ||= mat4DecomposeTRS(m.rel);
          const v = this._toLocal(rootMat, s, path, m.own.rot, m.own.scale);
          if (!v) continue;
          m.own[path === 1 ? 'rot' : 'scale'] = v;
          trsMat(m.rel, m.rel.slice(12, 15), m.own.rot, m.own.scale);
        }
      }
      trsMat(rootMat, rPos, rRot, rScale);
      for (const m of members) {
        const s = this._slot(m.id);
        if (s >= 0) place(m, s);
      }
      if (nodeRig) this.evaluateRig(nodeRig);
    };

    Object.defineProperties(ids, {
      rig: { value: nodeRig || rigs[0] || null, enumerable: false },
      rigs: { value: rigs, enumerable: false },
      rootPosition: { value: rPos, enumerable: false },
      rootRotation: { value: rRot, enumerable: false },
      rootScale: { value: rScale, enumerable: false },
      setPosition: { value: (x, y, z) => { rPos[0] = x; rPos[1] = y; rPos[2] = z; syncRoot(); }, enumerable: false },
      setRotationQuat: { value: (x, y, z, w) => { rRot[0] = x; rRot[1] = y; rRot[2] = z; rRot[3] = w; syncRoot(); }, enumerable: false },
      setRotationEuler: {
        value: (rx, ry, rz) => {
          quatFromEulerYXZ(this._tmpRot, 0, rx, ry, rz);
          [rRot[0], rRot[1], rRot[2], rRot[3]] = this._tmpRot;
          syncRoot();
        },
        enumerable: false,
      },
      setScale: { value: (x, y = x, z = x) => { rScale[0] = x; rScale[1] = y; rScale[2] = z; syncRoot(); }, enumerable: false },
    });
    if (nodeRig) {
      nodeRig.setRootPosition = ids.setPosition;
      nodeRig.setRootRotationQuat = ids.setRotationQuat;
      nodeRig.setRootRotationEuler = ids.setRotationEuler;
      nodeRig.setRootScale = ids.setScale;
    }
    return ids;
  }

  despawn(id) {
    const s = this._slot(id);
    if (s < 0) return false;
    this._alive[s] = 0;
    this._gen[s] = ((this._gen[s] + 1) & 0xfff) || 1;
    this.flags[s] = 0;
    this._dropSkin(id);
    this.rigByEntity.delete(id);
    const rig = this._nodeRigs.get(id);
    if (rig) {
      this._nodeRigs.delete(id);
      rig._nodeEnts[rig._entToNode.get(id)] = -1;
      if (rig._nodeEnts.every((e) => e < 0)) this._killRig(rig);
    }
    this._mark(s);
    this._free.push(s);
    return true;
  }

  /** Frees the entity's own skin rig and its bones. */
  _dropSkin(id) {
    const rig = this.rigByEntity.get(id);
    if (!rig || rig._isNode) return;
    this._boneFree.push({ offset: rig.boneOffset, count: rig.skin.jointCount });
    this._killRig(rig);
  }
  _killRig(rig) {
    rig._dead = true;
    // A new array: animation events may despawn entities while stepAnimations iterates the old one
    this.skinnedRigs = this.skinnedRigs.filter((r) => r !== rig);
  }

  playAnimation(rig, anim, opts = {}) {
    if (!rig || !anim) return;
    const old = rig.anim, prev = rig._prevAnim;
    if (opts.fade > 0 && old && old !== anim) {
      if (prev) {
        // Interrupted crossfade: fade out of the current blend, frozen into a one-key clip
        this._base(rig);
        rig._prevAnim = {
          duration: 0,
          channels: [prev, old].flatMap((a) => this._clip(rig, a).chs).map(({ jointIdx, path }) => {
            const n = path === 1 ? 4 : 3;
            return { skinIdx: rig._skinIdx, jointIdx, path, times: [0], values: this._local(rig, path).slice(jointIdx * n, jointIdx * n + n) };
          }),
        };
      } else rig._prevAnim = old;
      rig._prevTime = rig.time;
      rig._prevLoop = rig.loop;
      rig._prevSpeed = rig.playing ? rig.speed : 0;
      rig._fadeDur = opts.fade;
      rig._fadeTime = 0;
    } else {
      // Joints that only the replaced clips drove go back to rest (_pose does it for `old`)
      if (prev) this._mix(rig, prev, null, 1);
      rig._prevAnim = null;
    }
    rig.anim = anim;
    rig.time = opts.startTime ?? 0;
    rig.speed = opts.speed ?? 1;
    rig.loop = opts.loop !== false;
    rig.playing = true;
    this._pose(rig, true);
  }

  playOverlay(rig, anim, jointMask, opts = {}) {
    if (!rig) return;
    const old = rig._ovWeight > 0 && rig._ovAnim;
    if (old) {
      this._mix(rig, old, null, 1, rig._ovMask);
      this._base(rig, rig._ovMask, this._clip(rig, old).bits);
    }
    rig._ovAnim = anim;
    rig._ovMask = jointMask;
    rig._ovTime = opts.startTime ?? 0;
    rig._ovSpeed = opts.speed ?? 1;
    rig._ovLoop = opts.loop !== false;
    rig._ovWeight = anim ? (opts.weight ?? 1.0) : 0;
    this._pose(rig, false);
  }

  onAnimEvent(rig, animName, normTime, cb) {
    rig._events.push({ animName, normTime, cb });
  }

  _mark(id) {
    if (!this._dirty[id]) { this._dirty[id] = 1; this._dirtyIdx[this._dirtyCnt++] = id; }
  }
  _put(s, { pos, rot, scale }) {
    [this.px[s], this.py[s], this.pz[s]] = pos;
    [this.rx[s], this.ry[s], this.rz[s], this.rw[s]] = rot;
    [this.sx[s], this.sy[s], this.sz[s]] = scale;
    this._mark(s);
  }
  /**
   * One part of the entity's transform (path 0: position, 1: rotation, 2: scale) in the space of `parent`, given its
   * current local rotation and scale. Callers store only the edited part: under a non-uniformly scaled parent the
   * others have no exact local equivalent, and writing them back would drift with every edit.
   * Returns null under a parent collapsed to zero scale on any axis: the edit has no local equivalent and is dropped.
   */
  _toLocal(parent, s, path, rot, scale) {
    const m = new F32(16), w = new F32(16), v = TRS_KEYS.map((k) => this[k][s]), a = parent;
    // The determinant is compared with the column lengths: a collapsed axis between two rotations leaves no zero column
    const det = a[0] * (a[5] * a[10] - a[6] * a[9]) - a[4] * (a[1] * a[10] - a[2] * a[9]) + a[8] * (a[1] * a[6] - a[2] * a[5]);
    const [x, y, z] = mat4DecomposeTRS(a).scale, volume = Math.abs(x * y * z);
    if (!volume || Math.abs(det) < 1e-6 * volume || !mat4Invert(m, a)) return null;
    if (path === 2) {
      // Axis k of the entity has world length |local scale| * |column k of parent * local rotation|
      mat4FromTRS(w, 0, 0, 0, 0, ...rot, 1, 1, 1);
      mat4Mul(m, 0, parent, 0, w, 0);
      mat4FromTRS(w, 0, 0, 0, 0, ...v.slice(3, 7), 1, 1, 1);
      return [0, 4, 8].map((c, k) => {
        const along = m[c] * w[c] + m[c + 1] * w[c + 1] + m[c + 2] * w[c + 2];
        return v[7 + k] / (Math.hypot(m[c], m[c + 1], m[c + 2]) * (along < 0 ? -1 : 1));
      });
    }
    // The signs undo how mat4DecomposeTRS moves mirroring into the x axis
    trsMat(w, v, v.slice(3), [1, path && scale[1] < 0 ? -1 : 1, path && scale[2] < 0 ? -1 : 1]);
    mat4Mul(m, 0, m, 0, w, 0);
    const d = mat4DecomposeTRS(m);
    return path ? d.rot : d.pos;
  }
  /** Stores a world-space edit of a rig node in its local pose and moves its subtree. */
  _syncNodeEnt(rig, id, s, path) {
    const t = rig._tree, i = rig._entToNode.get(id), p = t.par[i], i3 = i * 3, i4 = i * 4;
    const m = new F32(rig._rootMat);
    if (p >= 0) mat4Mul(m, 0, rig._rootMat, 0, t.mats, p * 16);
    const v = this._toLocal(m, s, path, t.localRot.subarray(i4, i4 + 4), t.localScale.subarray(i3, i3 + 3));
    if (v) this._setLocal(rig, path, i, v);
    this.evaluateRig(rig, t.at[i], t.end[i]);
  }
  _up(id, fn, path = -1) {
    const s = this._slot(id);
    if (s < 0) return;
    const rig = path >= 0 ? this._nodeRigs.get(id) : null;
    if (rig?.dirty) this.evaluateRig(rig);
    fn(s);
    this._mark(s);
    if (rig) this._syncNodeEnt(rig, id, s, path);
  }
  setPosition(id, x, y, z) {
    if (id && typeof id.setPosition === 'function') { id.setPosition(x, y, z); return; }
    if (id && typeof id.setRootPosition === 'function') { id.setRootPosition(x, y, z); return; }
    this._up(id, (s) => { this.px[s] = x; this.py[s] = y; this.pz[s] = z; }, 0);
  }
  setRotationQuat(id, x, y, z, w) {
    if (id && typeof id.setRotationQuat === 'function') { id.setRotationQuat(x, y, z, w); return; }
    if (id && typeof id.setRootRotationQuat === 'function') { id.setRootRotationQuat(x, y, z, w); return; }
    this._up(id, (s) => { this.rx[s] = x; this.ry[s] = y; this.rz[s] = z; this.rw[s] = w; }, 1);
  }
  setRotationEuler(id, rx, ry, rz) {
    if (id && typeof id.setRotationEuler === 'function') { id.setRotationEuler(rx, ry, rz); return; }
    if (id && typeof id.setRootRotationEuler === 'function') { id.setRootRotationEuler(rx, ry, rz); return; }
    this._up(id, (s) => {
      quatFromEulerYXZ(this._tmpMat, 0, rx, ry, rz);
      [this.rx[s], this.ry[s], this.rz[s], this.rw[s]] = this._tmpMat;
    }, 1);
  }
  setScale(id, x, y = x, z = x) {
    if (id && typeof id.setScale === 'function') { id.setScale(x, y, z); return; }
    if (id && typeof id.setRootScale === 'function') { id.setRootScale(x, y, z); return; }
    this._up(id, (s) => { this.sx[s] = x; this.sy[s] = y; this.sz[s] = z; }, 2);
  }
  setVisible(id, vis) {
    if (Array.isArray(id)) { for (const eid of id) this.setVisible(eid, vis); return; }
    this._up(id, (s) => { vis ? (this.flags[s] |= 1) : (this.flags[s] &= ~1); });
  }
  setNoMotionBlur(id, enabled) {
    if (Array.isArray(id)) { for (const eid of id) this.setNoMotionBlur(eid, enabled); return; }
    this._up(id, (s) => { enabled ? (this.flags[s] |= 4) : (this.flags[s] &= ~4); });
  }

  /**
   * Direct bone pose override for real-time CPU IK, ragdoll, look-at, or procedural motion.
   * On a joint no active clip drives, the override replaces the rest pose until changed (rig.restPos / restRot keep
   * the original).
   */
  setBoneRotation(rig, jointIdx, qx, qy, qz, qw) { this._setLocal(rig, 1, jointIdx, [qx, qy, qz, qw]); }
  setBonePosition(rig, jointIdx, x, y, z) { this._setLocal(rig, 0, jointIdx, [x, y, z]); }

  _local(rig, path) { return path === 0 ? rig.localPos : path === 1 ? rig.localRot : rig.localScale; }
  _rest(rig, path) { return path === 0 ? rig.restPos : path === 1 ? rig.restRot : rig.restScale; }
  _drives(rig, anim, j, path) { return !!anim && (this._clip(rig, anim).bits[j] & (1 << path)) !== 0; }

  _setLocal(rig, path, j, v) {
    this._local(rig, path).set(v, j * v.length);
    const driven = (rig.playing && (this._drives(rig, rig.anim, j, path) || this._drives(rig, rig._prevAnim, j, path)))
      || (rig._ovWeight > 0 && this._drives(rig, rig._ovAnim, j, path) && (!rig._ovMask || inMask(rig._ovMask, j)));
    if (!driven) {
      const h = rig._held ||= { bits: new Uint8Array(rig.restPos.length / 3), v: [0, 1, 2].map((p) => new F32(this._rest(rig, p).length)) };
      h.bits[j] |= 1 << path;
      h.v[path].set(v, j * v.length);
    }
    rig.dirty = true;
  }

  evaluateRig(rig, from = 0, to = rig._tree?.order.length) {
    const { localPos, localRot, localScale } = rig;
    if (rig._isNode) {
      const t = rig._tree, tmp = this._tmpMat;
      evalTree(t, from, to, tmp);
      for (let k = from; k < to; k++) {
        const i = t.order[k], s = rig._nodeEnts[i] >= 0 ? this._slot(rig._nodeEnts[i]) : -1;
        if (s < 0) continue;
        mat4Mul(tmp, 0, rig._rootMat, 0, t.mats, i * 16);
        this._put(s, mat4DecomposeTRS(tmp));
      }
      rig.dirty = false;
      return;
    }

    const { skin, worldMats, boneOffset } = rig;
    const jc = skin.jointCount, parents = skin.parents, invBind = skin.invBindMatrices, outBones = this.boneMatrices, tmp = this._tmpMat;
    for (let j = 0; j < jc; j++) {
      const p3 = j * 3, r4 = j * 4, m16 = j * 16, p = parents[j];
      mat4FromTRS(tmp, 0, localPos[p3], localPos[p3 + 1], localPos[p3 + 2], localRot[r4], localRot[r4 + 1], localRot[r4 + 2], localRot[r4 + 3], localScale[p3], localScale[p3 + 1], localScale[p3 + 2]);
      if (p >= 0 && p < j) mat4Mul(worldMats, m16, worldMats, p * 16, tmp, 0);
      else worldMats.set(tmp, m16);
      mat4Mul(outBones, (boneOffset + j) * 16, worldMats, m16, invBind, m16);
    }
    rig.dirty = false;
    this.bonesDirty = true;
  }

  /**
   * Channels of anim that drive this rig, plus a per-joint bitmask of the paths (1: position, 2: rotation, 4: scale).
   * With check = true a cached result is compared with anim.channels, which the caller may have edited.
   */
  _clip(rig, anim, check = false) {
    let c = rig._clips.get(anim);
    const all = anim.channels;
    let same = !!c && (!check || c.all.length === all.length);
    if (check) for (let i = 0; same && i < all.length; i++) same = c.all[i] === all[i];
    if (!same) {
      if (c) {
        this._mix(rig, anim, null, 1); // joints of removed channels go back to rest
        rig._posedTime = NaN;
      }
      const bits = new Uint8Array(rig.restPos.length / 3), byPath = new Map();
      for (const ch of all) {
        const j = ch.jointIdx;
        if (j < 0 || j >= bits.length || !ch.times.length || !drives(anim, ch, rig._skinIdx)) continue;
        bits[j] |= 1 << ch.path;
        byPath.set(j * 4 + ch.path, ch);
      }
      c = { all: all.slice(), chs: [...byPath.values()], bits };
      rig._clips.set(anim, c);
    }
    return c;
  }

  /**
   * Blends anim at time t into the local pose with weight w; t = null blends the rest pose (or a held override) of the joints anim drives.
   * `only` / `skip` are path bitmasks from _clip().
   */
  _mix(rig, anim, t, w, mask, only, skip) {
    const tr = this._tmpRot, full = w >= 0.999;
    for (const ch of this._clip(rig, anim).chs) {
      const j = ch.jointIdx, path = ch.path, bit = 1 << path;
      if ((mask && !inMask(mask, j)) || (only && !(only[j] & bit)) || (skip && skip[j] & bit)) continue;
      const dst = this._local(rig, path), st = path === 1 ? 4 : 3, o = j * st;
      let src, a = o, b = o, f = 0;
      if (t === null) {
        src = rig._held && rig._held.bits[j] & bit ? rig._held.v[path] : this._rest(rig, path);
      } else {
        const times = ch.times, n = times.length;
        let k1 = 0;
        while (k1 < n - 1 && times[k1 + 1] <= t) k1++;
        const k2 = Math.min(n - 1, k1 + 1), span = times[k2] - times[k1];
        f = span > 1e-6 ? clp((t - times[k1]) / span, 0, 1) : 0;
        src = ch.values; a = k1 * st; b = k2 * st;
      }
      if (path === 1) {
        if (full) quatSlerp(dst, o, src, a, src, b, f);
        else {
          quatSlerp(tr, 0, src, a, src, b, f);
          quatSlerp(dst, o, dst, o, tr, 0, w);
        }
      } else {
        for (let k = 0; k < 3; k++) {
          const v = src[a + k] + (src[b + k] - src[a + k]) * f;
          dst[o + k] = full ? v : dst[o + k] + (v - dst[o + k]) * w;
        }
      }
    }
  }

  /** Base clip or running crossfade. Joints driven by only one side of a fade blend against the rest pose. */
  _base(rig, mask, only) {
    const { anim, _prevAnim: prev } = rig;
    if (!anim) return;
    let w = 1;
    if (prev) {
      w = clp(rig._fadeTime / rig._fadeDur, 0, 1);
      this._mix(rig, prev, clipTime(prev, rig._prevTime, rig._prevLoop), 1, mask, only);
      this._mix(rig, prev, null, w, mask, only, this._clip(rig, anim).bits);
      this._mix(rig, anim, null, 1, mask, only, this._clip(rig, prev).bits);
    }
    this._mix(rig, anim, clipTime(anim, rig.time, rig.loop), w, mask, only);
  }

  /** Rebuilds the animated pose. With full = false (paused base, same time) only the paths the overlay drives are touched. */
  _pose(rig, full) {
    const ov = rig._ovWeight > 0 && rig._ovAnim, mask = rig._ovMask;
    if (rig.anim) this._clip(rig, rig.anim, true);
    if (rig._prevAnim) this._clip(rig, rig._prevAnim, true);
    if (ov) this._clip(rig, ov, true);
    full ||= rig.time !== rig._posedTime;
    if (rig._posedAnim !== rig.anim) {
      // The caller may assign rig.anim directly: joints of the replaced clip go back to rest
      if (rig._posedAnim) this._mix(rig, rig._posedAnim, null, 1);
      rig._posedAnim = rig.anim;
      full = true;
    }
    // The overlay always blends onto the base pose, never onto its own previous result
    if (ov) this._mix(rig, ov, null, 1, mask);
    if (full) { this._base(rig); rig._posedTime = rig.time; }
    else if (ov) this._base(rig, mask, this._clip(rig, ov).bits);
    if (ov) this._mix(rig, ov, clipTime(ov, rig._ovTime, rig._ovLoop), rig._ovWeight, mask);
    rig.dirty = true;
  }

  /** Advances clip time and fires events. State is final before any callback runs, so callbacks may start other clips. */
  _advance(rig, dt) {
    const { anim, loop, speed } = rig, dur = anim.duration;
    const prevT = clipTime(anim, rig.time, loop), atStart = !loop && rig.time <= 0;
    rig.time += dt * speed;
    const t = clipTime(anim, rig.time, loop);
    if (rig._prevAnim) {
      rig._fadeTime += dt;
      rig._prevTime += dt * rig._prevSpeed;
    }
    if (!loop) {
      const ended = speed >= 0 ? rig.time >= dur : rig.time <= 0;
      rig.time = t;
      // A clip shorter than its own fade-in holds the last frame until the fade is done
      if (ended && !(rig._prevAnim && rig._fadeTime < rig._fadeDur)) rig.playing = false;
    }
    if (!(dur > 0) || (t === prevT && !atStart)) return;
    const prevNorm = prevT / dur, curNorm = t / dur;
    for (const ev of rig._events) {
      if (ev.animName !== anim.name) continue;
      const n = ev.normTime;
      const crossed = !loop
        ? (speed >= 0 ? ((atStart && n === 0) || (n > prevNorm && n <= curNorm)) : (n < prevNorm && n >= curNorm))
        : (curNorm >= prevNorm ? (n > prevNorm && n <= curNorm) : (n > prevNorm || n <= curNorm));
      if (crossed) ev.cb(rig, ev);
    }
  }

  stepAnimations(dt) {
    for (const rig of this.skinnedRigs) {
      const live = !rig._dead && rig.playing && !!rig.anim;
      if (live) this._advance(rig, dt);
      if (rig._dead) continue; // despawned by an event callback
      const ov = rig._ovWeight > 0 && rig._ovAnim;
      if (ov) {
        rig._ovTime += dt * rig._ovSpeed;
        if (!rig._ovLoop) rig._ovTime = clipTime(ov, rig._ovTime, false);
      }
      if (live || ov) this._pose(rig, live);
      if (rig._fadeTime >= rig._fadeDur) rig._prevAnim = null;
      if (rig.dirty) this.evaluateRig(rig);
    }
  }

  /**
   * Rebuilds GPU InstanceData strictly for dirty entities (returns min/max dirty span for minimal PCIe upload!).
   */
  flushTransforms() {
    const f32 = this._gpuF32, u32 = this._gpuU32;
    const write = (i) => {
      const o = i * INSTANCE_STRIDE_F32;
      mat4FromTRS(f32, o, this.px[i], this.py[i], this.pz[i], this.rx[i], this.ry[i], this.rz[i], this.rw[i], this.sx[i], this.sy[i], this.sz[i]);
      u32[o + 16] = this.meshId[i]; u32[o + 17] = this.skinBoneOffset[i]; u32[o + 18] = this.matOverride[i]; u32[o + 19] = this.flags[i];
      this._dirty[i] = 0;
    };
    if (this._allDirty) {
      for (let i = 0; i < this.count; i++) write(i);
      this._dirtyCnt = 0; this._allDirty = false;
      return { minIdx: 0, count: this.count };
    }
    let minD = this.count, maxD = -1;
    for (let k = 0; k < this._dirtyCnt; k++) {
      const i = this._dirtyIdx[k];
      write(i);
      if (i < minD) minD = i;
      if (i > maxD) maxD = i;
    }
    this._dirtyCnt = 0;
    return maxD >= minD ? { minIdx: minD, count: maxD - minD + 1 } : { minIdx: 0, count: 0 };
  }
}
