/**
 * Regression checks for the scene graph, animation mixer, legacy .n3d files and the packaged command-line tools.
 * Run by test/test-roundtrip.mjs (suite 6). Every entry is [description, async (tmpDir) => void].
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { serializeN3D } from '../src/converter/cli.mjs';
import { compileMesh } from '../src/converter/geom-pack.mjs';
import { decodeN3D } from '../src/engine/format.js';
import { SceneSoA } from '../src/engine/scene-soa.js';
import { QualityPlugin } from '../src/modules/quality.js';
import { upgradeN3DFile } from '../tools/upgrade-n3d.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const F = Float32Array;
const IDENT = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** Deterministic pseudo-random numbers, so a failure is reproducible from its seed. */
function random(seed) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const range = (lo, hi) => lo + next() * (hi - lo);
  return {
    next, range,
    int: (n) => Math.floor(next() * n),
    vec: (r) => [range(-r, r), range(-r, r), range(-r, r)],
    quat: () => {
      const q = [range(-1, 1), range(-1, 1), range(-1, 1), range(-1, 1)], l = Math.hypot(...q) || 1;
      return q.map((v) => v / l);
    },
  };
}

function near(actual, expected, eps, message) {
  for (let i = 0; i < expected.length; i++) {
    assert.ok(Math.abs(actual[i] - expected[i]) <= eps, `${message}: got [${[...actual].map((v) => +v.toFixed(4))}], expected [${[...expected].map((v) => +v.toFixed(4))}]`);
  }
}
/** q and -q are the same rotation. */
function nearQuat(a, b, eps, message) {
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  near(a, dot < 0 ? [...b].map((v) => -v) : b, eps, message);
}

// ---- Reference math: rigid transforms with uniform scale, independent of src/engine/math.js ----
const qMul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const qInv = (q) => [-q[0], -q[1], -q[2], q[3]];
const qRot = (q, v) => qMul(qMul(q, [...v, 0]), qInv(q)).slice(0, 3);
const compose = (a, b) => ({ p: qRot(a.q, b.p).map((v, i) => v * a.s + a.p[i]), q: qMul(a.q, b.q), s: a.s * b.s });
const inverse = (a) => ({ p: qRot(qInv(a.q), a.p).map((v) => -v / a.s), q: qInv(a.q), s: 1 / a.s });

const entity = (scene, id) => {
  const s = scene._slot(id);
  return {
    p: [scene.px[s], scene.py[s], scene.pz[s]],
    q: [scene.rx[s], scene.ry[s], scene.rz[s], scene.rw[s]],
    s: [scene.sx[s], scene.sy[s], scene.sz[s]],
  };
};
const node = (o = {}) => ({ meshIdx: 0, skinIdx: -1, parentIdx: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1], ...o });
const spawnNodes = (scene, nodes, animations = []) => scene._spawnNodes({ meshIds: [0], nodes, skins: [], animations });
/** A clip on node `i` that makes the asset node-animated without moving anything visible. */
const nodeClip = (i) => ({ name: 'n', duration: 1, channels: [{ skinIdx: -1, jointIdx: i, path: 0, times: new F([0, 1]), values: new F(6) }] });

/** A chain of `n` joints resting at the origin. */
const chain = (n) => ({
  skinIndex: 0,
  jointCount: n,
  parents: Int16Array.from({ length: n }, (_, i) => i - 1),
  invBindMatrices: new F(Array.from({ length: n }, () => IDENT).flat()),
  restPos: new F(n * 3),
  restRot: new F(Array.from({ length: n }, () => [0, 0, 0, 1]).flat()),
  restScale: new F(n * 3).fill(1),
});
/** A 1 s clip holding joint -> x. */
const clip = (name, joints) => ({
  name,
  duration: 1,
  channels: Object.entries(joints).map(([j, x]) => ({ skinIdx: 0, jointIdx: +j, path: 0, times: new F([0, 1]), values: new F([x, 0, 0, x, 0, 0]) })),
});
function spawnRig(joints) {
  const scene = new SceneSoA(4, 64);
  const rig = scene.rigByEntity.get(scene.spawn(0, { skin: chain(joints) }));
  return { scene, rig, x: (j) => rig.localPos[j * 3], step: (n) => { for (let i = 0; i < n; i++) scene.stepAnimations(1 / 60); } };
}

/**
 * Straightforward model of the documented mixer, independent of src/engine/scene-soa.js: base clip or crossfade, then
 * the overlay. A joint no clip drives shows rest[path][joint].
 */
function referenceMixer(rest) {
  const lerp = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  const nlerp = (a, b, t) => {
    const dot = a.reduce((sum, v, i) => sum + v * b[i], 0), r = a.map((v, i) => v * (1 - t) + (dot < 0 ? -b[i] : b[i]) * t), l = Math.hypot(...r) || 1;
    return r.map((v) => v / l);
  };
  const mix = (path, a, b, t) => (path === 1 ? nlerp : lerp)(a, b, t);
  const wrap = (c, t, loop) => (c.duration > 0 ? (loop ? ((t % c.duration) + c.duration) % c.duration : Math.min(c.duration, Math.max(0, t))) : 0);
  const find = (c, j, p) => c.channels.find((ch) => ch.jointIdx === j && ch.path === p && (ch.skinIdx ?? 0) === 0);
  const sample = (c, j, p, t) => {
    const ch = find(c, j, p);
    if (!ch) return rest[p][j];
    const n = p === 1 ? 4 : 3, key = (i) => [...ch.values.slice(i * n, i * n + n)];
    let k = 0;
    while (k < ch.times.length - 1 && ch.times[k + 1] <= t) k++;
    if (k === ch.times.length - 1 || t <= ch.times[k]) return key(k);
    return mix(p, key(k), key(k + 1), (t - ch.times[k]) / (ch.times[k + 1] - ch.times[k]));
  };
  // Layers are { c: clip, t: time, loop, speed }; an interrupted crossfade leaves { frozen: pose } as the previous layer
  let base = null, prev = null, playing = false, fadeT = 0, fadeD = 0, over = null;
  const at = (l, j, p) => (l.frozen ? l.frozen[p][j] ?? rest[p][j] : sample(l.c, j, p, wrap(l.c, l.t, l.loop)));
  const blend = (j, p) => {
    if (!base) return rest[p][j];
    return prev ? mix(p, at(prev, j, p), at(base, j, p), Math.min(1, fadeT / fadeD)) : at(base, j, p);
  };
  return {
    pose(j, p) {
      const b = blend(j, p);
      return over && (!over.mask || over.mask.has(j)) && find(over.c, j, p) ? mix(p, b, at(over, j, p), over.weight) : b;
    },
    driven: (j, p) => !!prev?.frozen || [base, prev, over].some((l) => l && find(l.c, j, p)),
    play(c, { fade, loop, speed, startTime }) {
      if (fade > 0 && base && base.c !== c) {
        const drove = (j, p) => (prev?.frozen ? prev.frozen[p][j] : prev && find(prev.c, j, p)) || find(base.c, j, p);
        prev = prev
          ? { frozen: rest.map((joints, p) => joints.map((_, j) => (drove(j, p) ? blend(j, p) : undefined))) }
          : { ...base, speed: playing ? base.speed : 0 };
        fadeT = 0;
        fadeD = fade;
      } else prev = null;
      base = { c, t: startTime, loop, speed };
      playing = true;
    },
    overlay(c, mask, { weight, loop, speed }) { over = c && { c, mask, weight, loop, speed, t: 0 }; },
    step(dt) {
      if (playing && base) {
        base.t += dt * base.speed;
        if (prev) { fadeT += dt; if (!prev.frozen) prev.t += dt * prev.speed; }
        if (!base.loop) {
          const ended = base.t >= base.c.duration;
          base.t = wrap(base.c, base.t, false);
          if (ended && !(prev && fadeT < fadeD)) playing = false;
        }
        if (prev && fadeT >= fadeD) prev = null;
      }
      if (over) over.t += dt * over.speed;
    },
  };
}

/** A two-skin file without explicit skin indices, as written before v1.1.3. */
function twoSkinFile(restA, restB, channels) {
  const skin = (rest) => ({ ...chain(1), restPos: new F(rest) });
  const mesh = (name, skinIdx) => compileMesh({
    name, skinIdx,
    isSkinned: true,
    positions: new F([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new F([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new F([0, 0, 1, 0, 0, 1]),
    tangents: new F([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
    joints: new Uint8Array(12),
    weights: new F([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    indices: new Uint32Array([0, 1, 2]),
    triMaterials: new Uint16Array([0]),
  }, skin(restA), { quantBits: 12, lods: false });
  return serializeN3D({
    compiledMeshes: [mesh('a', 0), mesh('b', 1)],
    materials: [{ baseColor: [1, 1, 1, 1], emissive: [0, 0, 0], metallic: 0, roughness: 0.5, normalScale: 1, alphaCutoff: 0.5, albedoTex: -1, normalTex: -1, ormTex: -1, emissiveTex: -1, alphaMode: 0, doubleSided: false }],
    textures: [],
    skins: [skin(restA), skin(restB)],
    animations: [{ name: 'move', duration: 1, channels }],
    nodes: [node({ skinIdx: 0 }), node({ meshIdx: 1, skinIdx: 1 })],
    explicitSkinIdx: false,
  }).buffer;
}
const moveTo = (x) => ({ skinIdx: 0, jointIdx: 0, path: 0, times: new F([0, 1]), values: new F([x, 0, 0, x, 0, 0]) });
async function boneX(buffer) {
  const asset = await decodeN3D(buffer);
  const scene = new SceneSoA(4, 8);
  const ids = scene._spawnNodes({ ...asset, meshIds: [0, 1] });
  scene.stepAnimations(0.25);
  return ids.map((id) => scene.rigByEntity.get(id).localPos[0]);
}

export const regressions = [
  ['zero scale hides a node and keeps its rotation', () => {
    const q = [0, Math.SQRT1_2, 0, Math.SQRT1_2];
    for (const anims of [[], [nodeClip(3)]]) {
      const scene = new SceneSoA(8, 8);
      const ids = spawnNodes(scene, [
        node({ scale: [0, 0, 0] }), node({ scale: [1, 0, 1], rot: q }), node({ parentIdx: 0, pos: [1, 0, 0] }), node({ meshIdx: -1 }),
      ], anims);
      near(entity(scene, ids[0]).s, [0, 0, 0], 0, 'zero scale');
      near(entity(scene, ids[1]).s, [1, 0, 1], 1e-6, 'one collapsed axis');
      nearQuat(entity(scene, ids[1]).q, q, 1e-6, 'rotation with a collapsed axis');
      near(entity(scene, ids[2]).s, [0, 0, 0], 0, 'child of a zero-scale node');
      ids.setScale(0);
      for (const id of ids) near(entity(scene, id).s, [0, 0, 0], 0, 'group.setScale(0)');
      ids.setScale(2);
      near(entity(scene, ids[1]).s, [2, 0, 2], 1e-6, 'scale after showing the group again');
      nearQuat(entity(scene, ids[1]).q, q, 1e-6, 'rotation after showing the group again');
    }
  }],

  ['edits under a parent flattened on one axis are dropped', () => {
    for (let seed = 1; seed <= 120; seed++) {
      const rnd = random(seed * 13), scene = new SceneSoA(8, 8);
      const ids = spawnNodes(scene, [node({ meshIdx: -1, rot: rnd.quat() }), node({ parentIdx: 0, pos: [1, 0, 0], rot: rnd.quat() })], seed % 2 ? [nodeClip(0)] : []);
      ids.setRotationQuat(...rnd.quat());
      const before = entity(scene, ids[0]);
      ids.setScale(1, 0, 1);
      scene.setPosition(ids[0], 3, 1, 2);
      scene.setRotationQuat(ids[0], ...rnd.quat());
      scene.setScale(ids[0], 2);
      ids.setScale(1);
      const { p, q, s } = entity(scene, ids[0]);
      near(p, before.p, 1e-5, `seed ${seed} position`);
      nearQuat(q, before.q, 1e-5, `seed ${seed} rotation`);
      near(s, before.s, 1e-5, `seed ${seed} scale`);
    }
  }],

  ['a bone override on a free joint survives crossfades and overlays', () => {
    const { scene, rig, x, step } = spawnRig(3);
    scene.playAnimation(rig, clip('a', { 0: 1 }));
    scene.setBonePosition(rig, 2, 7, 0, 0);
    scene.setBoneRotation(rig, 2, 1, 0, 0, 0);
    step(5);
    scene.playAnimation(rig, clip('b', { 0: 2 }), { fade: 0.2 });
    step(5);
    near([x(2)], [7], 1e-5, 'during a crossfade');
    step(30);
    scene.playOverlay(rig, clip('o', { 1: 3 }), new Set([1, 2]), { weight: 0.5 });
    step(5);
    near([x(1), x(2)], [1.5, 7], 1e-5, 'under an overlay mask');
    scene.playOverlay(rig, null);
    step(5);
    near([x(1), x(2)], [0, 7], 1e-5, 'after the overlay');
    nearQuat(rig.localRot.slice(8, 12), [1, 0, 0, 0], 1e-6, 'rotation override');
  }],

  ['a joint driven only by the old clip fades to rest', () => {
    const { scene, rig, x, step } = spawnRig(2);
    scene.playAnimation(rig, clip('a', { 0: 1, 1: 10 }));
    step(3);
    scene.playAnimation(rig, clip('b', { 0: 2 }), { fade: 0.2 });
    let last = x(1);
    near([last], [10], 1e-5, 'start of the fade');
    for (let i = 0; i < 12; i++) {
      step(1);
      assert.ok(x(1) <= last + 1e-5 && last - x(1) < 1.5, `joint must fade smoothly: ${last} -> ${x(1)}`);
      last = x(1);
    }
    step(5);
    near([x(1)], [0], 1e-5, 'after the fade');
    // Without a fade the joint returns to rest at once
    scene.playAnimation(rig, clip('c', { 1: 10 }));
    scene.playAnimation(rig, clip('d', { 0: 2 }));
    near([x(1)], [0], 1e-5, 'after a hard switch');
  }],

  ['replacing or stopping an overlay releases the joints of its mask', () => {
    const { scene, rig, x, step } = spawnRig(3);
    scene.playAnimation(rig, clip('a', { 0: 1 }));
    scene.playOverlay(rig, clip('o1', { 1: 10 }), new Set([1]));
    step(5);
    scene.playOverlay(rig, clip('o2', { 2: 5 }), new Set([2]));
    near([x(1), x(2)], [0, 5], 1e-5, 'after replacing the overlay');
    step(5);
    near([x(1), x(2)], [0, 5], 1e-5, 'some frames later');
    scene.playOverlay(rig, null);
    near([x(0), x(1), x(2)], [1, 0, 0], 1e-5, 'after stopping the overlay');
  }],

  ['random clips, crossfades, overlays and bone overrides match a reference mixer', () => {
    const J = 4, PATHS = [0, 1, 2];
    for (let seed = 1; seed <= 150; seed++) {
      const rnd = random(seed * 7919);
      const value = (p) => (p === 1 ? rnd.quat() : rnd.vec(1)).map(Math.fround);
      const rest = PATHS.map((p) => Array.from({ length: J }, () => value(p)));
      const clips = Array.from({ length: 4 }, (_, c) => {
        const channels = [];
        for (let j = 0; j < J; j++) {
          for (const path of PATHS) {
            if (rnd.next() > 0.35) continue;
            const n = 1 + rnd.int(4), times = new F(n);
            for (let i = 0, t = rnd.range(0, 0.1); i < n; i++, t += rnd.range(0.05, 0.4)) times[i] = t;
            const skinIdx = rnd.next() < 0.8 ? 0 : rnd.next() < 0.5 ? undefined : 1; // 1: another skin, must be ignored
            channels.push({ skinIdx, jointIdx: j, path, times, values: new F(Array.from({ length: n }, () => value(path)).flat()) });
          }
        }
        return { name: `c${c}`, duration: rnd.next() < 0.1 ? 0 : rnd.range(0.2, 1.2), channels };
      });
      const scene = new SceneSoA(2, 16);
      const rig = scene.rigByEntity.get(scene.spawn(0, {
        skin: { ...chain(J), restPos: new F(rest[0].flat()), restRot: new F(rest[1].flat()), restScale: new F(rest[2].flat()) },
      }));
      const mixer = referenceMixer(rest);
      const log = [];
      const check = () => {
        for (let j = 0; j < J; j++) {
          for (const p of PATHS) {
            const n = p === 1 ? 4 : 3, got = [rig.localPos, rig.localRot, rig.localScale][p].slice(j * n, j * n + n);
            (p === 1 ? nearQuat : near)(got, mixer.pose(j, p), 2e-3, `seed ${seed} joint ${j} path ${p} after ${log.slice(-4).join(', ')}`);
          }
        }
      };
      for (let op = 0; op < 40; op++) {
        const kind = rnd.next();
        if (kind < 0.22) {
          const c = clips[rnd.int(4)];
          const o = { fade: rnd.next() < 0.7 ? rnd.range(0.05, 0.6) : 0, loop: rnd.next() < 0.6, speed: rnd.next() < 0.8 ? 1 : rnd.range(0.3, 2), startTime: rnd.next() < 0.7 ? 0 : rnd.range(0, 0.5) };
          log.push(`play ${c.name} ${JSON.stringify(o)}`);
          mixer.play(c, o);
          scene.playAnimation(rig, c, o);
        } else if (kind < 0.36) {
          const c = rnd.next() < 0.3 ? null : clips[rnd.int(4)], mask = rnd.next() < 0.4 ? null : new Set([rnd.int(J), rnd.int(J)]);
          const o = { weight: rnd.range(0.1, 1), loop: rnd.next() < 0.6, speed: 1 };
          log.push(`overlay ${c?.name} on ${mask ? [...mask] : 'all'} ${JSON.stringify(o)}`);
          mixer.overlay(c, mask, o);
          scene.playOverlay(rig, c, mask, o);
        } else if (kind < 0.46) {
          const j = rnd.int(J), p = rnd.int(2), v = value(p);
          if (!mixer.driven(j, p)) {
            log.push(`override joint ${j} path ${p}`);
            rest[p][j] = v;
            if (p) scene.setBoneRotation(rig, j, ...v);
            else scene.setBonePosition(rig, j, ...v);
          }
        }
        check();
        const dt = rnd.range(0.005, 0.05);
        for (let i = rnd.int(12); i >= 0; i--) {
          mixer.step(dt);
          scene.stepAnimations(dt);
          check();
        }
      }
    }
  }],

  ['a bone override never changes the rest pose', () => {
    const { scene, rig, step } = spawnRig(3);
    const turn = [0, 0, Math.sin(Math.PI / 36), Math.cos(Math.PI / 36)]; // 10 degrees
    scene.playAnimation(rig, clip('a', { 0: 1 }));
    for (let i = 0; i < 5; i++) {
      step(1);
      scene.setBoneRotation(rig, 2, ...qMul([...rig.restRot.slice(8, 12)], turn));
      scene.setBonePosition(rig, 2, rig.restPos[6] + 1, 0, 0);
      nearQuat(rig.localRot.slice(8, 12), turn, 1e-6, `rotation relative to rest, frame ${i}`);
      near(rig.localPos.slice(6, 9), [1, 0, 0], 1e-6, `position relative to rest, frame ${i}`);
    }
  }],

  ['moving rig.time of a paused rig updates the pose under an overlay', () => {
    const { scene, rig, x, step } = spawnRig(2);
    const ramp = { name: 'r', duration: 1, channels: [{ skinIdx: 0, jointIdx: 0, path: 0, times: new F([0, 1]), values: new F([0, 0, 0, 10, 0, 0]) }] };
    scene.playAnimation(rig, ramp);
    scene.playOverlay(rig, clip('o', { 1: 3 }));
    rig.playing = false;
    for (const t of [0.2, 0.5, 0.9]) {
      rig.time = t;
      step(1);
      near([x(0), x(1)], [t * 10, 3], 1e-4, `rig.time = ${t}`);
    }
  }],

  ['edits of anim.channels take effect while the clip plays', () => {
    const { scene, rig, x, step } = spawnRig(2);
    const a = clip('a', { 0: 1 });
    scene.playAnimation(rig, a);
    step(2);
    a.channels[0] = clip('b', { 0: 7 }).channels[0];
    step(1);
    near([x(0)], [7], 1e-5, 'channel replaced');
    a.channels[0] = clip('b', { 1: 4 }).channels[0];
    step(1);
    near([x(0), x(1)], [0, 4], 1e-5, 'channel moved to another joint');
    a.channels.push(clip('b', { 0: 2 }).channels[0]);
    step(1);
    near([x(0), x(1)], [2, 4], 1e-5, 'channel added');
  }],

  ['a paused rig keeps bone overrides, fades out where it stopped and follows clip edits', () => {
    const { scene, rig, x, step } = spawnRig(5);
    const ramp = { name: 'r', duration: 10, channels: [0, 1, 4].map((jointIdx) => ({ skinIdx: 0, jointIdx, path: 0, times: new F([0, 10]), values: new F([0, 0, 0, 10, 0, 0]) })) };
    scene.playAnimation(rig, ramp, { startTime: 4 });
    rig.playing = false;
    scene.setBonePosition(rig, 0, 7, 0, 0);
    step(5);
    near([x(0), x(1)], [7, 4], 1e-4, 'override while paused');
    scene.playOverlay(rig, clip('o', { 2: 3, 3: 3, 4: 3 }), new Set([2]));
    scene.setBonePosition(rig, 3, 9, 0, 0); // the overlay clip drives joint 3 and 4, its mask leaves them out
    scene.setBonePosition(rig, 4, 6, 0, 0);
    step(5);
    near([x(2), x(3)], [3, 9], 1e-4, 'override outside the overlay mask');
    scene.playOverlay(rig, null);
    step(1);
    near([x(2), x(3)], [0, 9], 1e-4, 'after stopping the overlay');

    scene.playOverlay(rig, clip('o', { 2: 3 }));
    ramp.channels[1] = { ...ramp.channels[1], values: new F([0, 0, 0, 20, 0, 0]) };
    step(1);
    near([x(1), x(2)], [8, 3], 1e-4, 'channel edited while paused');

    scene.playAnimation(rig, clip('b', { 1: 0 }), { fade: 1 });
    step(30);
    near([x(1)], [4], 1e-3, 'halfway through the fade from the paused clip');
    step(60);
    near([x(0), x(1), x(4)], [7, 0, 6], 1e-3, 'overrides of the paused joints after the fade');
  }],

  ['assigning rig.anim directly releases the joints of the old clip', () => {
    const { scene, rig, x, step } = spawnRig(3);
    scene.playAnimation(rig, clip('a', { 0: 5, 1: 5 }));
    scene.playOverlay(rig, clip('o', { 2: 3 }));
    step(1);
    rig.anim = clip('b', { 1: 2 });
    step(1);
    near([x(0), x(1), x(2)], [0, 2, 3], 1e-5, 'another clip');
    rig.anim = null;
    step(1);
    near([x(0), x(1), x(2)], [0, 0, 3], 1e-5, 'no clip');
    rig.playing = false;
    rig.anim = clip('c', { 0: 4 });
    step(1);
    near([x(0), x(1), x(2)], [4, 0, 3], 1e-5, 'another clip while paused');
  }],

  ['random group and entity moves match a reference transform tree', () => {
    for (let seed = 1; seed <= 60; seed++) {
      const rnd = random(seed), animated = seed % 2 === 0, N = 7;
      const nodes = Array.from({ length: N }, (_, i) => {
        const s = rnd.range(0.5, 2);
        return node({ parentIdx: rnd.int(i + 1) - 1, pos: rnd.vec(3), rot: rnd.quat(), scale: [s, s, s] });
      });
      nodes.push(node({ meshIdx: -1 }));
      const scene = new SceneSoA(16, 8);
      const ids = spawnNodes(scene, nodes, animated ? [nodeClip(N)] : []);
      let root = { p: [0, 0, 0], q: [0, 0, 0, 1], s: 1 };
      const world = [];
      for (let i = 0; i < N; i++) {
        const local = { p: nodes[i].pos, q: nodes[i].rot, s: nodes[i].scale[0] };
        world[i] = nodes[i].parentIdx < 0 ? local : compose(world[nodes[i].parentIdx], local);
      }
      const below = (i, a) => { for (let p = i; p >= 0; p = nodes[p].parentIdx) if (p === a) return true; return false; };
      for (let op = 0; op < 30; op++) {
        const kind = rnd.int(3), v = kind === 0 ? rnd.vec(10) : kind === 1 ? rnd.quat() : rnd.range(0.5, 2);
        const edit = (t) => (kind === 0 ? { ...t, p: v } : kind === 1 ? { ...t, q: v } : { ...t, s: v });
        const call = (target) => (kind === 0 ? scene.setPosition(target, ...v) : kind === 1 ? scene.setRotationQuat(target, ...v) : scene.setScale(target, v));
        if (rnd.next() < 0.4) {
          const next = edit(root), delta = compose(next, inverse(root));
          for (let i = 0; i < N; i++) world[i] = compose(delta, world[i]);
          root = next;
          call(ids);
        } else {
          const e = rnd.int(N), next = edit(world[e]), delta = compose(next, inverse(world[e]));
          // Only node-animated assets keep a live hierarchy; otherwise every entity stands alone
          for (let i = 0; i < N; i++) if (i !== e && animated && below(i, e)) world[i] = compose(delta, world[i]);
          world[e] = next;
          call(ids[e]);
        }
        if (rnd.next() < 0.3) scene.stepAnimations(0.1);
        for (let i = 0; i < N; i++) {
          const got = entity(scene, ids[i]), want = world[i], at = `seed ${seed} op ${op} node ${i}`;
          near(got.p, want.p, 2e-2, `${at} position`);
          nearQuat(got.q, want.q, 1e-3, `${at} rotation`);
          near(got.s, [want.s, want.s, want.s], 1e-3 * want.s + 1e-4, `${at} scale`);
        }
      }
    }
  }],

  ['moving one node of an animated asset re-evaluates only its subtree', () => {
    const N = 300, scene = new SceneSoA(N + 4, 8);
    const ids = spawnNodes(scene, [...Array.from({ length: N }, (_, i) => node({ pos: [i, 0, 0] })), node({ parentIdx: 5 }), node({ meshIdx: -1 })], [nodeClip(N + 1)]);
    let writes = 0;
    const mark = scene._mark;
    scene._mark = function (s) { writes++; return mark.call(this, s); };
    for (let i = 0; i < N; i++) scene.setPosition(ids[i], i, 1, 0);
    assert.ok(writes <= 3 * N, `${N} moves wrote ${writes} transforms`);
    near(entity(scene, ids[N]).p, [5, 1, 0], 1e-5, 'child follows its parent');
  }],

  ['attaching a second skin frees the first one', () => {
    const scene = new SceneSoA(4, 8);
    const id = scene.spawn(0, { skin: chain(4) });
    for (let i = 0; i < 10; i++) scene.attachSkin(id, chain(4));
    assert.equal(scene.skinnedRigs.length, 1);
    assert.equal(scene.boneCursor, 4);
    assert.equal(scene.skinnedRigs[0], scene.rigByEntity.get(id));
  }],

  ['a failed attachSkin leaves the old skin attached', () => {
    const scene = new SceneSoA(4, 8);
    const id = scene.spawn(0, { skin: chain(4) }), rig = scene.rigByEntity.get(id), offset = scene.skinBoneOffset[scene._slot(id)];
    assert.throws(() => scene.attachSkin(id, chain(6)), /Max bones/);
    assert.equal(scene.rigByEntity.get(id), rig);
    assert.deepEqual(scene.skinnedRigs, [rig]);
    assert.equal(scene.skinBoneOffset[scene._slot(id)], offset);
    scene.playAnimation(rig, clip('a', { 1: 3 }));
    near([rig.localPos[3]], [3], 1e-6, 'the old skin still animates');
    scene.attachSkin(id, chain(4)); // the entity's own bones are reused even when the buffer is full
    assert.equal(scene.skinnedRigs.length, 1);
  }],

  ['a skin attached to an entity of a node-animated asset keeps following the asset', () => {
    const scene = new SceneSoA(8, 16);
    const ids = spawnNodes(scene, [node({ pos: [0, 2, 0] }), node({ parentIdx: 0, pos: [1, 0, 0] })], [nodeClip(1)]);
    scene.attachSkin(ids[0], chain(2));
    const rig = scene.rigByEntity.get(ids[0]);
    assert.equal(rig.skin.jointCount, 2);
    ids.setPosition(10, 0, 0);
    near(entity(scene, ids[0]).p, [10, 2, 0], 1e-5, 'after moving the asset');
    scene.setPosition(ids[0], 5, 5, 5);
    scene.stepAnimations(0.1);
    near(entity(scene, ids[0]).p, [5, 5, 5], 1e-5, 'after moving the entity');
    scene.playAnimation(rig, clip('a', { 1: 3 }));
    near([rig.localPos[3]], [3], 1e-6, 'own skeleton');
    const bones = scene.boneCursor;
    for (const id of ids) scene.despawn(id);
    assert.equal(scene.skinnedRigs.length, 0, 'both rigs are removed');
    scene.spawn(0, { skin: chain(2) });
    assert.equal(scene.boneCursor, bones, 'the bones are reused');
  }],

  ['repeated edits under a non-uniformly scaled parent do not drift', () => {
    const rz = (deg) => [0, 0, Math.sin((deg * Math.PI) / 360), Math.cos((deg * Math.PI) / 360)];
    for (const turning of [false, true]) {
      const scene = new SceneSoA(8, 8);
      const ids = spawnNodes(scene, [node({ scale: [3, 1, 1] }), node({ parentIdx: 0, pos: [1, 0, 0] })], [nodeClip(0)]);
      for (let i = 1; i <= 180; i++) {
        scene.setRotationQuat(ids[1], ...rz(turning ? i * 2 : 30));
        scene.stepAnimations(1 / 60);
        const { p, s } = entity(scene, ids[1]);
        assert.ok(s.every((v) => v > 0.9 && v < 3.1), `${turning ? 'turning' : 'same angle'}, call ${i}: scale ${s}`);
        near(p, [3, 0, 0], 1e-4, 'position');
      }
      for (let i = 0; i < 20; i++) scene.setScale(ids[1], 2, 0.5, 1);
      near(entity(scene, ids[1]).s, [2, 0.5, 1], 1e-3, 'scale set 20 times');
    }
  }],

  ['edits of entities in a non-uniformly scaled group never change their other parts', () => {
    const rz = (a) => [0, 0, Math.sin(a / 2), Math.cos(a / 2)];
    for (const skinned of [false, true]) {
      for (const path of [0, 1, 2]) {
        const scene = new SceneSoA(8, 8);
        const nodes = [node({ skinIdx: skinned ? 0 : -1 })];
        const ids = scene._spawnNodes({ meshIds: [0], nodes, skins: [chain(2)], animations: [] });
        for (let i = 1; i <= 600; i++) {
          const t = i / 60;
          ids.setScale(1 + 0.3 * Math.cos(5 * t), 1 + 0.3 * Math.sin(2 * t), 1);
          ids.setRotationQuat(...rz(0.7 * t));
          if (path === 0) scene.setPosition(ids[0], t, 1, 0);
          else if (path === 1) scene.setRotationQuat(ids[0], ...rz(t));
          else scene.setScale(ids[0], 2, 0.5, 1);
        }
        ids.setRotationQuat(0, 0, 0, 1);
        ids.setScale(1);
        const { q, s } = entity(scene, ids[0]), what = `${skinned ? 'skinned' : 'static'} entity, path ${path}`;
        if (path !== 2) near(s, [1, 1, 1], 1e-3, `${what}: scale`);
        if (path !== 1) nearQuat(q, [0, 0, 0, 1], 1e-3, `${what}: rotation`);
      }
    }
  }],

  ['entities of static and node-animated assets react to edits and group moves in the same way', () => {
    for (let seed = 1; seed <= 60; seed++) {
      const rnd = random(seed * 31), N = 4;
      const scale = () => [0, 1, 2].map(() => rnd.range(0.5, 2) * (rnd.next() < 0.3 ? -1 : 1));
      const nodes = Array.from({ length: N }, () => node({ pos: rnd.vec(3), rot: rnd.quat(), scale: scale() }));
      const groups = [[], [nodeClip(N)]].map((animations) => {
        const scene = new SceneSoA(16, 8);
        return { scene, ids: spawnNodes(scene, [...nodes, node({ meshIdx: -1 })], animations) };
      });
      for (let op = 0; op < 30; op++) {
        const kind = rnd.int(3), e = rnd.next() < 0.4 ? -1 : rnd.int(N);
        const v = kind === 0 ? rnd.vec(10) : kind === 1 ? rnd.quat() : scale();
        for (const { scene, ids } of groups) {
          scene[['setPosition', 'setRotationQuat', 'setScale'][kind]](e < 0 ? ids : ids[e], ...v);
          ids.setPosition(...ids.rootPosition); // static entities take in edits when the group moves
        }
        for (let i = 0; i < N; i++) {
          const [a, b] = groups.map(({ scene, ids }) => entity(scene, ids[i])), at = `seed ${seed} op ${op} node ${i}`;
          near(a.p, b.p, 1e-2, `${at} position`);
          nearQuat(a.q, b.q, 1e-2, `${at} rotation`);
          near(a.s, b.s, 1e-2, `${at} scale`);
        }
      }
    }
  }],

  ['writing the current transform back to a mirrored node changes nothing', () => {
    for (let seed = 1; seed <= 60; seed++) {
      const rnd = random(seed * 17), scene = new SceneSoA(8, 8);
      const scale = () => [0, 1, 2].map(() => rnd.range(0.5, 2) * (rnd.next() < 0.5 ? -1 : 1));
      const ids = spawnNodes(scene, [node({ rot: rnd.quat(), scale: scale() }), node({ parentIdx: 0, pos: [1, 2, 3], rot: rnd.quat() })], [nodeClip(1)]);
      const before = ids.map((id) => entity(scene, id));
      const { p, q, s } = before[0];
      for (const edit of [() => scene.setPosition(ids[0], ...p), () => scene.setRotationQuat(ids[0], ...q), () => scene.setScale(ids[0], ...s)]) {
        edit();
        ids.forEach((id, i) => {
          const now = entity(scene, id), at = `seed ${seed} node ${i} after ${edit}`;
          near(now.p, before[i].p, 1e-3, at);
          nearQuat(now.q, before[i].q, 1e-3, at);
          near(now.s, before[i].s, 1e-3, at);
        });
      }
    }
  }],

  ['a node edit right after a clip change uses the new pose of its parent', () => {
    const scene = new SceneSoA(8, 8);
    const ids = spawnNodes(scene, [node(), node({ parentIdx: 0, pos: [1, 0, 0] })], [nodeClip(0)]);
    const move = { name: 'm', duration: 1, channels: [{ skinIdx: -1, jointIdx: 0, path: 0, times: new F([0]), values: new F([10, 0, 0]) }] };
    scene.playAnimation(ids.rig, move);
    scene.setPosition(ids[1], 12, 0, 0);
    scene.stepAnimations(1 / 60);
    near(entity(scene, ids[1]).p, [12, 0, 0], 1e-5, 'child');
  }],

  ['despawned rigs leave no trace in reused bones, slots and lookups', () => {
    const scene = new SceneSoA(4, 2);
    const first = scene.spawn(0, { skin: chain(2) }), rig = scene.rigByEntity.get(first);
    scene.playAnimation(rig, clip('a', { 0: 5 }));
    let second = -1;
    scene.onAnimEvent(rig, 'a', 0.5, () => {
      scene.despawn(first);
      second = scene.spawn(0, { skin: chain(2) }); // takes over the bones
    });
    scene.stepAnimations(0.6);
    assert.ok(second >= 0, 'the event fired');
    near(scene.boneMatrices.slice(12, 15), [0, 0, 0], 1e-6, 'bones of the new entity');
    scene.despawn(second);
    assert.equal(scene.skinBoneOffset[scene._slot(scene.spawn(0))], 0xffffffff, 'an entity without skin in the reused slot');
    const ids = spawnNodes(scene, [node()], [nodeClip(0)]);
    scene.despawn(ids[0]);
    assert.equal(scene._nodeRigs.size, 0);
    assert.equal(scene.rigByEntity.size, 0);
  }],

  ['a chain of 10000 nodes spawns and follows its root', () => {
    const N = 10000, scene = new SceneSoA(8, 8);
    const nodes = Array.from({ length: N }, (_, i) => node({ meshIdx: i === 0 || i === N - 1 ? 0 : -1, parentIdx: i - 1, pos: [i ? 0.01 : 0, 0, 0] }));
    const ids = spawnNodes(scene, nodes, [nodeClip(0)]);
    ids.setPosition(0, 1, 0);
    near(entity(scene, ids[1]).p, [(N - 1) * 0.01, 1, 0], 0.05, 'last node');
  }],

  ['old two-skin files: a clip moves another skin only if it has the same skeleton', async (tmp) => {
    const other = twoSkinFile([0, 0, 0], [0, 2, 0], [moveTo(5)]);
    near(await boneX(other), [5, 0], 1e-5, 'different skeletons');
    near(await boneX(twoSkinFile([0, 0, 0], [0, 0, 0], [moveTo(5)])), [5, 5], 1e-5, 'same skeleton');
    // The same joint and path twice in one clip can only come from a converter that lost the skin index
    near(await boneX(twoSkinFile([0, 0, 0], [0, 2, 0], [moveTo(5), moveTo(5)])), [5, 5], 1e-5, 'repeated channel');

    const file = path.join(tmp, 'two_skins.n3d');
    fs.writeFileSync(file, other);
    const plain = await upgradeN3DFile(file);
    near(await boneX(fs.readFileSync(file)), [5, 0], 1e-5, 'different skeletons after the upgrade');
    assert.ok(!plain.warnings.some((w) => w.includes('which skin')), 'an unambiguous file needs no warning');
    fs.writeFileSync(file, twoSkinFile([0, 0, 0], [0, 0, 0], [moveTo(5)]));
    const shared = await upgradeN3DFile(file);
    near(await boneX(fs.readFileSync(file)), [5, 5], 1e-5, 'same skeleton after the upgrade');
    assert.ok(shared.warnings.some((w) => w.includes('drives skins 0, 1')), 'an ambiguous file must be reported');
  }],

  ['the installed package runs nano3d-convert and nano3d-upgrade, and backups are never replaced', (tmp) => {
    const app = path.join(tmp, 'app'), win = process.platform === 'win32';
    fs.mkdirSync(app);
    fs.writeFileSync(path.join(app, 'package.json'), '{"name":"app","version":"1.0.0","private":true}');
    // Settings npm passes to its scripts (this test runs under `npm test`) must not leak into the nested npm
    const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => !/^npm_/i.test(k)));
    const run = (cmd, args, cwd = app) => execFileSync(cmd, args, { cwd, env, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], shell: win });
    const packed = JSON.parse(run('npm', ['pack', '--json', '--ignore-scripts', '--pack-destination', tmp], ROOT));
    const { filename } = Array.isArray(packed) ? packed[0] : Object.values(packed)[0];
    run('npm', ['install', '--offline', '--ignore-scripts', '--no-audit', '--no-fund', path.join(tmp, filename.replace(/^@/, '').replace('/', '-'))]);
    const bin = (name, ...args) => run(path.join(app, 'node_modules', '.bin', name), args);

    fs.writeFileSync(path.join(app, 'tri.obj'), 'v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\n');
    const file = path.join(app, 'tri.n3d');
    bin('nano3d-convert', 'tri.obj', '-o', 'tri.n3d');
    assert.ok(fs.existsSync(file), 'nano3d-convert wrote no file');

    const original = fs.readFileSync(file);
    bin('nano3d-upgrade', 'tri.n3d');
    assert.ok(fs.readFileSync(`${file}.bak`).equals(original), '.bak must hold the original');
    fs.writeFileSync(file, twoSkinFile([0, 0, 0], [0, 0, 0], [moveTo(5)]));
    const second = fs.readFileSync(file);
    bin('nano3d-upgrade', 'tri.n3d');
    assert.ok(fs.readFileSync(`${file}.bak`).equals(original), 'a second run replaced the first backup');
    assert.ok(fs.readFileSync(`${file}.bak1`).equals(second), 'the second run must write .bak1');
  }],

  ['the docs install the package by its npm name, and npm may publish it', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
    for (const doc of ['README.md', 'docs/README.ru.md']) {
      const names = [...fs.readFileSync(path.join(ROOT, doc), 'utf8').matchAll(/^npm install (\S+)$/gm)].map((m) => m[1]);
      assert.deepEqual(names, [pkg.name], `${doc}: install command`);
    }
    assert.ok(!pkg.private, 'npm refuses a private package');
    assert.equal(pkg.publishConfig.access, 'public', 'a scoped package is closed by default');
  }],

  ['QualityPlugin targets pixel budgets (1600x900 balanced, 960x540 floor) and adapts proactively before FPS drops', async () => {
    const makeFake = (w, h) => {
      const csm = { cacheFarCascades: true, stepIndex: 0, updateCascades() {} };
      const r = {
        width: w, height: h, renderW: w, renderH: h, renderScale: 1, lodErrorPx: 2,
        stats: { gpuMs: 10 },
        setRenderScale(s) {
          const floor = w * h >= 960 * 540 ? Math.min(1, Math.sqrt((960 * 540) / (w * h))) : 0.25;
          this.renderScale = Math.max(floor, Math.min(1, s));
          this.renderW = Math.round(w * this.renderScale);
          this.renderH = Math.round(h * this.renderScale);
        },
      };
      return { renderer: r, plugins: [csm], csm, lastFrameCpuMs: 0.8 };
    };

    // On 3200x1800 Retina, balanced targets ~1600x900 (0.50), performance ~1280x720 (0.40), floor 960x540 (0.30)
    const hi = makeFake(3200, 1800);
    const qHi = new QualityPlugin({ preset: 'balanced', adaptiveDRS: true });
    await qHi.init(hi);
    assert.ok(Math.abs(hi.renderer.renderScale - 0.5) < 0.03, `3200x1800 balanced expected ~0.50 (1600x900), got ${hi.renderer.renderScale}`);
    qHi.setPreset('performance');
    assert.ok(Math.abs(hi.renderer.renderScale - 0.4) < 0.03, `3200x1800 performance expected ~0.40 (1280x720), got ${hi.renderer.renderScale}`);

    // On 1600x900 1x monitor, balanced stays at 1.0 (1600x900, never 800x450!) and floor is 0.60 (960x540)
    const lo = makeFake(1600, 900);
    const qLo = new QualityPlugin({ preset: 'balanced', adaptiveDRS: true });
    await qLo.init(lo);
    assert.ok(Math.abs(lo.renderer.renderScale - 1.0) < 0.02, `1600x900 balanced expected 1.0, got ${lo.renderer.renderScale}`);

    // Proactive drop BEFORE FPS drops: 60.0 FPS (dt = 1/60) but gpuMs = 15.2 (> 14.5 ms)
    qHi.setPreset('balanced');
    qHi._warmup = 0;
    const beforeDrop = hi.renderer.renderScale;
    hi.renderer.stats.gpuMs = 15.2;
    for (let i = 0; i < 20; i++) qHi.onBeforeRender(null, null, i / 60, 1 / 60);
    const afterDrop = hi.renderer.renderScale;
    assert.ok(afterDrop < beforeDrop - 0.01, `Expected proactive scale drop at gpuMs=15.2 before FPS fell (${beforeDrop} -> ${afterDrop})`);

    // Step-up waits >= 2.5 s at gpuMs < 12 ms AND avoids far-cascade CSM frames (only steps up when stepIndex & 3 === 3)
    hi.renderer.stats.gpuMs = 10.2;
    hi.csm.stepIndex = 1; // far cascade frame: must defer step-up
    for (let i = 0; i < 165; i++) qHi.onBeforeRender(null, null, 1 + i / 60, 1 / 60);
    assert.equal(hi.renderer.renderScale, afterDrop, 'Must defer step-up while CSM is on a far-cascade frame');
    hi.csm.stepIndex = 3; // cascade-0-only frame: now step-up proceeds
    qHi.onBeforeRender(null, null, 4, 1 / 60);
    assert.ok(hi.renderer.renderScale > afterDrop + 0.01, 'Expected step-up on cascade-0-only frame once gpuMs < 12 ms');
  }],

  ['TAAPlugin generates 16 distinct centered Halton(2,3) subpixel phases and resets on teleport or sun jump', async () => {
    const { TAAPlugin } = await import('../src/modules/taa.js');
    const taa = new TAAPlugin();
    const cam = {
      position: new Float32Array([0, 5, 10]),
      target: new Float32Array([0, 2, 0]),
      view: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      fov: 60,
    };
    const r = { sunDir: new Float32Array([0.4, 0.8, 0.3]), sunIntensity: 3.5 };
    const seen = new Set();
    let sumX = 0, sumY = 0;
    const first = taa.getJitter(1600, 900, cam, r);
    for (let i = 0; i < 16; i++) {
      const [jx, jy] = i === 0 ? first : taa.getJitter(1600, 900, cam, r);
      // NDC shift for +-0.5 internal pixel must stay within (-1/rw, +1/rw) and (-1/rh, +1/rh)
      assert.ok(Math.abs(jx) <= 1 / 1600 + 1e-7 && Math.abs(jy) <= 1 / 900 + 1e-7, `Jitter out of 1px bounds: ${jx}, ${jy}`);
      seen.add(`${jx.toFixed(7)},${jy.toFixed(7)}`);
      sumX += jx; sumY += jy;
    }
    assert.equal(seen.size, 16, 'Expected 16 distinct Halton(2,3) phases');
    assert.ok(Math.abs(sumX) < 0.2 / 1600 && Math.abs(sumY) < 0.2 / 900, '16-phase Halton jitter mean must stay centered near 0');
    const cycle16 = taa.getJitter(1600, 900, cam, r);
    assert.ok(Math.abs(cycle16[0] - first[0]) < 1e-7 && Math.abs(cycle16[1] - first[1]) < 1e-7, 'Phase 16 must repeat phase 0');

    taa.needsReset = false; // cleared after frame 0 resolve
    taa.getJitter(1600, 900, cam, r);
    assert.equal(taa.needsReset, false, 'Steady camera should not request history reset');
    cam.position[0] = 50; // teleport > 18m
    taa.getJitter(1600, 900, cam, r);
    assert.equal(taa.needsReset, true, 'Camera teleport must flag history reset');
  }],

  ['ClusteredLightsPlugin packs 1100+ point & cone spotlights while preserving first light index order', async () => {
    const { ClusteredLightsPlugin } = await import('../src/modules/clustered-lights.js');
    const cl = new ClusteredLightsPlugin({ maxLights: 2048 });
    const lights = [
      { position: [0, 2, 10], color: [1, 0.95, 0.85], intensity: 40, radius: 50, dir: [0, -0.1, -1], innerCos: 0.9, outerCos: 0.5 },
      { position: [0, 1, 14], color: [1, 0.1, 0.05], intensity: 12, radius: 18 },
    ];
    for (let i = 0; i < 1100; i++) {
      lights.push({ position: [(i % 50) * 4 - 100, 8.85, Math.floor(i / 50) * 6 - 60], color: [1, 0.7, 0.4], intensity: 600, radius: 46, dir: [0, -1, 0], innerCos: 0.86, outerCos: 0.30, softBias: 4.0 });
    }
    const cam = {
      position: new Float32Array([0, 4, 20]),
      view: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -4, -20, 1]),
      proj: new Float32Array([1.0, 0, 0, 0, 0, 1.73, 0, 0, 0, 0, 0.0001, -1, 0, 0, 0.2, 0]),
    };
    const count = cl.packSceneLights(lights, cam);
    assert.ok(count > 200, `Expected > 200 active lights packed past 64-UBO cap, got ${count}`);
    // First two lights (HEAD=0, TAIL=1) must remain in slots 0 and 1
    assert.equal(cl.packedLightData[0], 0);
    assert.equal(cl.packedLightData[2], 10);
    assert.equal(cl.packedLightData[12], 0);
    assert.equal(cl.packedLightData[14], 14);
    // Slot 0 has spotlight cone scale > 0; slot 1 is omni (spotScale == 0, spotOffset == 1)
    assert.ok(Math.hypot(cl.packedLightData[8], cl.packedLightData[9], cl.packedLightData[10]) > 1.0, 'Headlight must encode non-zero scaled spotlight axis');
    assert.equal(cl.packedLightData[19], 1.0, 'Omni point light must encode spotOffset = 1.0');
  }],

  ['WeatherSystem wets in ~20s, dries in ~120s with puddles drying last, and SSRPlugin exports 28-step config', async () => {
    const { WeatherSystem } = await import('../examples/open-world-racing/weather.js');
    const { SSRPlugin } = await import('../src/modules/ssr.js');

    const w = new WeatherSystem('auto');
    assert.ok(w.wetness > 0.85, `Expected post-rain wet start on boot, got ${w.wetness}`);

    w.setWeather('clear', { instant: true });
    assert.equal(w.wetness, 0);
    assert.equal(w.filmWetness, 0);
    assert.equal(w.puddleWetness, 0);

    w.setWeather('rain', { instant: false });
    for (let s = 0; s < 22; s++) w.step(1.0);
    assert.ok(w.wetness > 0.9, `Expected wet road after ~20s of rain, got ${w.wetness}`);

    w.setWeather('clear', { instant: false });
    for (let s = 0; s < 75; s++) w.step(1.0);
    assert.ok(w.puddleWetness > w.filmWetness + 0.15, `Puddles must dry after asphalt film (film=${w.filmWetness}, puddle=${w.puddleWetness})`);
    for (let s = 0; s < 55; s++) w.step(1.0);
    assert.equal(w.wetness, 0, 'Road must be completely dry after ~120-130s of clear weather');

    const ssr = new SSRPlugin();
    assert.equal(ssr.requiresHDR, true);
    assert.equal(ssr.requiresNormals, true);
    assert.equal(ssr.maxSteps, 28);
    assert.equal(ssr.maxRadiance, 14);
  }],

  ['VolumetricsPlugin configures 1/4-res 16-step fog, 24+3-step 420-980m clouds, and nearest lamp halo packing', async () => {
    const { VolumetricsPlugin } = await import('../src/modules/volumetrics.js');
    const vol = new VolumetricsPlugin();
    assert.equal(vol.requiresHDR, true);
    assert.equal(vol.replacesCoreFog, true);
    assert.equal(vol.fogSteps, 16);
    assert.equal(vol.cloudSteps, 24);
    assert.equal(vol.cloudShadowSteps, 3);
    assert.equal(vol.cloudBottom, 420);
    assert.equal(vol.cloudTop, 980);

    const lights = Array.from({ length: 80 }, (_, i) => ({
      position: [i * 5, 8.85, 0],
      color: [1, 0.68, 0.36],
      intensity: 900,
      radius: 46,
      dir: [0, -1, 0],
      outerCos: 0.30,
    }));
    const n = vol.packHaloLights(lights, [12, 2, 0]);
    assert.equal(n, vol.maxHaloLights);
    // Closest lamp to x=12 is i=2 (x=10), so slot 0 must hold x=10
    assert.equal(vol.haloData[0], 10);
  }],

  ['Stage 8: SceneSoA noMotionBlur flag and QualityPlugin presets + 5-rung step-down/reverse-step-up ladder', async () => {
    const { SceneSoA } = await import('../src/engine/scene-soa.js');
    const { QualityPlugin } = await import('../src/modules/quality.js');
    const { SSRPlugin } = await import('../src/modules/ssr.js');
    const { ClusteredLightsPlugin } = await import('../src/modules/clustered-lights.js');
    const { VolumetricsPlugin } = await import('../src/modules/volumetrics.js');
    const { TAAPlugin } = await import('../src/modules/taa.js');

    const scene = new SceneSoA(16, 16);
    const carEnt = scene.spawn(0, { noMotionBlur: true });
    const propEnt = scene.spawn(0, {});
    assert.equal(scene.flags[0] & 4, 4, 'noMotionBlur must set flag bit 4');
    assert.equal(scene.flags[1] & 4, 0, 'default entity must not set bit 4');
    scene.flushTransforms();
    const u32 = new Uint32Array(scene.gpuInstanceBuf);
    assert.equal(u32[19] & 4, 4);
    scene.setNoMotionBlur(carEnt, false);
    scene.flushTransforms();
    assert.equal(u32[19] & 4, 0);
    scene.setNoMotionBlur(carEnt, true);
    scene.flushTransforms();
    assert.equal(u32[19] & 4, 4);
    assert.ok(propEnt >= 0);

    const ssr = new SSRPlugin();
    const clustered = new ClusteredLightsPlugin({ maxLights: 512 });
    const vol = new VolumetricsPlugin({ maxHaloLights: 32 });
    const taa = new TAAPlugin({ motionBlur: 0.65 });
    const csm = { updateCascades: true, cacheFarCascades: true, stepIndex: 3 };
    const quality = new QualityPlugin({ preset: 'balanced', sampleInterval: 0.2, cooldownSec: 1.0 });
    const mockEngine = {
      lastFrameCpuMs: 1.0,
      plugins: [quality, csm, clustered, ssr, vol, taa],
      renderer: {
        width: 3200,
        height: 1800,
        renderScale: 1.0,
        lodErrorPx: 2.0,
        stats: { gpuMs: 10.0 },
        setRenderScale(s) { this.renderScale = s; },
      },
    };
    await quality.init(mockEngine);

    // 1. Performance preset: <= 1280x720, TAA + ClusteredLights ON, SSR + Volumetrics + MotionBlur OFF
    quality.setPreset('performance');
    assert.ok(mockEngine.renderer.renderScale <= 0.41, `performance scale=${mockEngine.renderer.renderScale}`);
    assert.equal(ssr.enabled, false);
    assert.equal(vol.enabled, false);
    assert.equal(clustered.enabled, true);
    assert.equal(taa.enabled, true);
    assert.equal(taa.motionBlur, 0);

    // 2. Ultra preset: full 1.0 scale, all effects ON at full steps
    quality.setPreset('ultra');
    assert.equal(mockEngine.renderer.renderScale, 1.0);
    assert.equal(ssr.enabled, true);
    assert.equal(ssr.maxSteps, 36);
    assert.equal(vol.enabled, true);
    assert.ok(vol.fogSteps >= 22);
    assert.equal(taa.motionBlur, 0.65);

    // High preset: the pixels of balanced with the steps and mesh detail of ultra
    quality.setPreset('high');
    assert.equal(quality.resolvedPreset, 'high');
    assert.equal(quality.fastMode, false);
    assert.equal(mockEngine.renderer.renderScale, 0.5);
    assert.equal(mockEngine.renderer.lodErrorPx, 1.5);
    assert.equal(ssr.maxSteps, 36);
    assert.equal(ssr.resolutionScale, 1.0);
    assert.equal(vol.fogSteps, 24);
    assert.equal(vol.cloudSteps, 36);
    assert.equal(taa.motionBlur, 0.65);
    // Plugins that keep their fast mode on ultra keep it here too, the others run in full
    const fastKept = { fastAtNativeRes: true, fastMode: false };
    const fastDropped = { fastMode: true };
    quality._applyFastModeToPlugin(fastKept, quality.fastMode);
    quality._applyFastModeToPlugin(fastDropped, quality.fastMode);
    assert.equal(fastKept.fastMode, true);
    assert.equal(fastDropped.fastMode, false);

    // 3. Balanced preset + 5-rung step-down ladder (SSR steps -> SSR res -> lamp count -> fog/cloud steps -> resolution)
    quality.setPreset('balanced');
    assert.equal(mockEngine.renderer.renderScale, 0.5);
    assert.equal(ssr.enabled, true);
    assert.equal(ssr.maxSteps, 28);
    assert.equal(ssr.resolutionScale, 1.0);
    assert.equal(clustered.maxActiveLights, 512);
    assert.equal(vol.enabled, true);
    assert.equal(vol.fogSteps, 16);
    assert.equal(vol.cloudSteps, 24);
    assert.equal(taa.motionBlur, 0.65);
    assert.equal(quality.degradeLevel, 0);

    // Advance past 1.0s warmup
    quality.onBeforeRender(null, null, 1.1, 1.1);

    const feedWindow = (gpuMs) => {
      mockEngine.renderer.stats.gpuMs = gpuMs;
      for (let i = 0; i < 4; i++) quality.onBeforeRender(null, null, 2.0, 0.052);
    };

    feedWindow(15.6);
    assert.equal(quality.degradeLevel, 1);
    assert.equal(ssr.maxSteps, 16);
    assert.equal(mockEngine.renderer.renderScale, 0.5);

    feedWindow(15.6);
    assert.equal(quality.degradeLevel, 2);
    assert.equal(ssr.resolutionScale, 0.5);
    assert.equal(mockEngine.renderer.renderScale, 0.5);

    feedWindow(15.6);
    assert.equal(quality.degradeLevel, 3);
    assert.equal(clustered.maxActiveLights, 96);
    assert.equal(vol.activeHaloLights, 12);
    assert.equal(mockEngine.renderer.renderScale, 0.5);

    feedWindow(15.6);
    assert.equal(quality.degradeLevel, 4);
    assert.equal(vol.fogSteps, 10);
    assert.equal(vol.cloudSteps, 14);
    assert.equal(mockEngine.renderer.renderScale, 0.5);

    feedWindow(15.6);
    assert.equal(quality.degradeLevel, 4);
    assert.equal(mockEngine.renderer.renderScale, 0.45, 'Internal resolution must drop LAST after all 4 shader rungs');

    // Reverse step-up order: internal resolution restores FIRST, then 4 -> 3 -> 2 -> 1 -> 0
    const feedRecovery = (frames) => {
      mockEngine.renderer.stats.gpuMs = 10.2;
      for (let i = 0; i < frames; i++) quality.onBeforeRender(null, null, 5.0, 1 / 60);
    };

    feedRecovery(73);
    assert.equal(mockEngine.renderer.renderScale, 0.5, 'Internal resolution must restore FIRST');
    assert.equal(quality.degradeLevel, 4);

    feedRecovery(37);
    assert.equal(quality.degradeLevel, 3);
    assert.equal(vol.fogSteps, 16);

    feedRecovery(37);
    assert.equal(quality.degradeLevel, 2);
    assert.equal(clustered.maxActiveLights, 512);

    feedRecovery(37);
    assert.equal(quality.degradeLevel, 1);
    assert.equal(ssr.resolutionScale, 1.0);

    feedRecovery(37);
    assert.equal(quality.degradeLevel, 0);
    assert.equal(ssr.maxSteps, 28);
  }],

  ['Stage 9: 120 FPS mode (2:1 120Hz frame pacing at 60 FPS, displayHz >= 110 detection, peak-1-cascade CSM, 960x540 -> 2240x1260 TSR, targetFps=120 thresholds)', async () => {
    const { Nano3D } = await import('../src/engine/index.js');
    const { Camera } = await import('../src/engine/camera.js');
    const { CSMPlugin } = await import('../src/modules/csm.js');
    const { QualityPlugin } = await import('../src/modules/quality.js');
    const { SSRPlugin } = await import('../src/modules/ssr.js');

    // 1. Peak-1-cascade CSM schedule (`maxCascadesPerFrame = 1`): strictly 1 cascade per frame in peak AND average after reset
    const cam = new Camera({ mode: 'fps', fov: 60, near: 0.2, far: 1650, aspect: 16 / 9, position: [0, 3, 0], target: [0, 3, -20] });
    cam.updateMatrices();
    const csm = new CSMPlugin({ mapSize: 1536, splits: [22, 76, 210] });
    csm.maxCascadesPerFrame = 1;
    const mats = [new Float32Array(16), new Float32Array(16), new Float32Array(16)];
    const splits = new Float32Array(4);
    const popcount = (m) => (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1);

    const m0 = csm.updateCascades(cam, -0.5, 0.7, -0.5, mats, splits);
    assert.equal(m0, 7, 'Initial reset frame must populate all 3 cascades');
    const seenMasks = [];
    for (let f = 1; f <= 24; f++) {
      // Simulate 162 km/h driving (45 m/s * 1/120 s = 0.375 m/frame) + gentle cornering
      const yaw = f * 0.008;
      cam.position[0] += Math.sin(yaw) * 0.375;
      cam.position[2] -= Math.cos(yaw) * 0.375;
      cam.target[0] = cam.position[0] + Math.sin(yaw) * 20;
      cam.target[2] = cam.position[2] - Math.cos(yaw) * 20;
      cam.updateMatrices();
      const mask = csm.updateCascades(cam, -0.5, 0.7, -0.5, mats, splits);
      assert.equal(popcount(mask), 1, `Frame ${f} in 120 FPS mode rendered ${popcount(mask)} cascades (mask=${mask}), expected peak 1!`);
      seenMasks.push(mask);
    }
    assert.ok(seenMasks.includes(1) && seenMasks.includes(2) && seenMasks.includes(4), `Expected all cascades 0,1,2 to rotate individually: ${seenMasks.join(',')}`);

    // 2. 120 Hz rAF cadence: exact every-other-frame (2:1) pacing when maxFps=60, 1:1 when maxFps=120, and 1:1 on jittery 60 Hz
    const origWin = globalThis.window, origRaf = globalThis.requestAnimationFrame, origCaf = globalThis.cancelAnimationFrame, origPerf = globalThis.performance, origGcs = globalThis.getComputedStyle;
    try {
      let rafCb = null, nowMs = 1000;
      globalThis.performance = { now: () => nowMs };
      globalThis.requestAnimationFrame = (cb) => { rafCb = cb; return 1; };
      globalThis.cancelAnimationFrame = () => { rafCb = null; };
      globalThis.window = { devicePixelRatio: 2 };
      globalThis.getComputedStyle = () => ({ aspectRatio: '16 / 9' });

      const fakeCanvas = { width: 1600, height: 900, style: {}, getBoundingClientRect: () => ({ width: 1600, height: 900 }) };
      const eng = Object.create(Nano3D.prototype);
      eng.canvas = fakeCanvas;
      eng.camera = cam;
      eng.plugins = [];
      eng.maxFps = 60;
      eng.maxCanvasPixels = 0;
      eng.displayHz = 0;
      eng._running = false;
      eng._raf = 0;
      eng._fpsFrames = 0;
      eng._fpsTimer = 0;
      eng.fps = 0;
      const steppedDts = [];
      eng.step = (dt) => { steppedDts.push(dt); };
      eng.renderer = {
        width: 3200, height: 1800, renderScale: 0.5, lodErrorPx: 2.2, stats: { gpuMs: 6.5 },
        resize(w, h) { this.width = w; this.height = h; },
        setRenderScale(s) { this.renderScale = s; },
      };

      // Simulate 120 Hz display (8.333 ms per rAF) while maxFps = 60 -> must render strictly every 2nd tick (24 of 48)!
      eng.start();
      for (let i = 0; i < 48; i++) {
        nowMs += 1000 / 120;
        const cb = rafCb;
        cb(nowMs);
      }
      assert.equal(steppedDts.length, 24, `Expected exact 2:1 pacing (24 steps over 48 120Hz ticks), got ${steppedDts.length}`);
      assert.ok(steppedDts.slice(1).every((dt) => Math.abs(dt - 1 / 60) < 0.001), `Expected uniform 16.67ms intervals, got ${steppedDts.slice(0, 6)}`);
      assert.ok(eng.displayHz >= 115 && eng.displayHz <= 125, `Expected displayHz ~ 120 even while pacing at 60 FPS, got ${eng.displayHz}`);

      // Switch to 120 FPS mode via QualityPlugin.setTargetFps(120):
      // - canvas caps to 2240x1260, internal targets ~960x540 (scale ~ 0.43), csm.maxCascadesPerFrame = 1, maxFps = 120
      const ssr = new SSRPlugin();
      const quality = new QualityPlugin({ preset: 'balanced', sampleInterval: 0.2, cooldownSec: 1.0 });
      eng.plugins.push(quality, csm, ssr);
      csm.maxCascadesPerFrame = 2;
      await quality.init(eng);
      quality.setTargetFps(120);

      assert.equal(eng.maxFps, 120);
      assert.equal(csm.maxCascadesPerFrame, 1);
      assert.equal(eng.renderer.width, 2240);
      assert.equal(eng.renderer.height, 1260);
      assert.ok(Math.abs(eng.renderer.renderScale - 960 / 2240) <= 0.015, `Expected ~960x540 scale (~0.43) on 2240x1260, got ${eng.renderer.renderScale}`);

      // Verify 1:1 rAF pacing in 120 FPS mode on 120 Hz display
      steppedDts.length = 0;
      for (let i = 0; i < 24; i++) {
        nowMs += 1000 / 120;
        rafCb(nowMs);
      }
      assert.equal(steppedDts.length, 24, `Expected 1:1 120Hz rendering when maxFps=120, got ${steppedDts.length}`);

      // Verify recalculated 120 FPS GPU threshold (~7.25 ms): 7.6 ms must trigger step-down rung 1!
      quality.onBeforeRender(null, null, 1.1, 1.1);
      eng.renderer.stats.gpuMs = 7.6;
      for (let i = 0; i < 26; i++) quality.onBeforeRender(null, null, 2.0, 1 / 120);
      assert.equal(quality.degradeLevel, 1, '7.6 ms GPU (> 7.25 ms 120FPS gate) must step down rung 1');

      // Switching back to 60 FPS restores 3200x1800 canvas, 1600x900 internal (0.5), and 2-cascade CSM
      quality.setTargetFps(60);
      assert.equal(eng.maxFps, 60);
      assert.equal(csm.maxCascadesPerFrame, 2);
      assert.equal(eng.renderer.width, 3200);
      assert.equal(eng.renderer.height, 1800);
      assert.equal(eng.renderer.renderScale, 0.5);
      eng.stop();

      // Verify jittery 60 Hz display (15.4 ms / 17.9 ms alternating) renders 100% 1:1 at maxFps = 60 and detects ~60 Hz
      eng.displayHz = 0;
      eng._rafSamples = null;
      steppedDts.length = 0;
      eng.start();
      for (let i = 0; i < 30; i++) {
        nowMs += (i & 1) ? 15.4 : 17.93;
        rafCb(nowMs);
      }
      assert.equal(steppedDts.length, 30, `Jittery 60 Hz must render 30/30 ticks without false skipping, got ${steppedDts.length}`);
      assert.ok(eng.displayHz >= 56 && eng.displayHz <= 64, `Expected displayHz ~ 60, got ${eng.displayHz}`);
      eng.stop();
    } finally {
      globalThis.window = origWin;
      globalThis.requestAnimationFrame = origRaf;
      globalThis.cancelAnimationFrame = origCaf;
      globalThis.performance = origPerf;
      globalThis.getComputedStyle = origGcs;
    }
  }],
  ['racing: the car cannot drive through a guardrail', async () => {
    const { PlayerVehicle } = await import('../examples/open-world-racing/vehicle.js');
    const { generateWorldPlacement, getWorldSurface } = await import('../examples/open-world-racing/world-data.mjs');
    const { guardrails, railEnds } = generateWorldPlacement('low');
    assert.ok(guardrails.length > 100, `expected guardrails in the world, got ${guardrails.length}`);
    const crash = (rail, side, kmh, deg, rails) => {
      const a = (deg * Math.PI) / 180, v = kmh / 3.6, tx = Math.sin(rail.yaw), tz = Math.cos(rail.yaw), nx = tz * side, nz = -tx * side;
      const dx = tx * Math.cos(a) - nx * Math.sin(a), dz = tz * Math.cos(a) - nz * Math.sin(a), car = new PlayerVehicle([]);
      Object.assign(car, { rails, railEnds: rails.length ? railEnds : [], x: rail.x + nx * 4 - dx, z: rail.z + nz * 4 - dz, yaw: Math.atan2(dx, dz), vx: dx * v, vz: dz * v });
      car.y = getWorldSurface(car.x, car.z).y;
      let impacts = 0, nearest = Infinity;
      car.onEvent = (type) => { if (type === 'impact') impacts++; };
      for (let i = 0; i < 24; i++) {
        car.step(1 / 60, {});
        const along = (car.x - rail.x) * tx + (car.z - rail.z) * tz;
        if (Math.abs(along) < rail.len / 2) nearest = Math.min(nearest, (car.x - rail.x) * nx + (car.z - rail.z) * nz);
      }
      return { impacts, nearest };
    };
    for (const rail of [guardrails[20], guardrails[90], guardrails[150]]) for (const side of [1, -1]) for (const [kmh, deg] of [[80, 90], [340, 90], [200, 45]]) {
      const hit = crash(rail, side, kmh, deg, guardrails);
      assert.ok(hit.impacts > 0 && hit.nearest > 0.8, `${kmh} km/h at ${deg} deg: ${hit.impacts} impacts, car centre came to ${hit.nearest.toFixed(2)} m`);
    }
    assert.ok(crash(guardrails[90], 1, 200, 90, []).nearest < 0, 'the test drive must cross the line when no rail is there');
  }],
  ['skin weight bytes of every vertex add up to exactly 255', () => {
    const n = 300, positions = new Float32Array(n * 3), normals = new Float32Array(n * 3), uvs = new Float32Array(n * 2), joints = new Uint16Array(n * 4), weights = new Float32Array(n * 4);
    let seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 3; k++) positions[i * 3 + k] = rnd();
      normals[i * 3 + 1] = 1;
      for (let k = 0; k < 4; k++) { joints[i * 4 + k] = k; weights[i * 4 + k] = rnd(); }
    }
    weights.set([0.5, 0.5, 0, 0], 0); // 127.5 twice: plain rounding gave 128 + 128 = 256
    const indices = Uint32Array.from({ length: n }, (_, i) => i), tangents = new Float32Array(n * 4).fill(1), triMaterials = new Uint16Array(n / 3);
    const bytes = compileMesh({ name: 'skin', skinIdx: 0, isSkinned: true, positions, normals, uvs, tangents, joints, weights, indices, triMaterials }, chain(4), { quantBits: 12, lods: false }).physWeights;
    assert.ok(bytes?.length >= n * 4, 'the compiled mesh has no weights');
    for (let i = 0; i < bytes.length; i += 4) assert.equal(bytes[i] + bytes[i + 1] + bytes[i + 2] + bytes[i + 3], 255, `vertex ${i / 4}`);
  }],
  ['racing: a parked car ignores the throttle and stops', async () => {
    const { PlayerVehicle } = await import('../examples/open-world-racing/vehicle.js');
    const { getWorldSurface } = await import('../examples/open-world-racing/world-data.mjs');
    const drive = (parked) => {
      const car = new PlayerVehicle([]);
      Object.assign(car, { x: 0, z: 232, yaw: 0, vx: 0, vz: 10, parked });
      car.y = getWorldSurface(car.x, car.z).y;
      for (let i = 0; i < 120; i++) car.step(1 / 60, { forward: true, KeyW: true, throttle: 1 });
      return Math.hypot(car.vx, car.vz);
    };
    assert.ok(drive(true) < 0.05, `a parked car still moves at ${drive(true).toFixed(2)} m/s`);
    assert.ok(drive(false) > 1, 'the same car must keep rolling when it is not parked');
  }],
  ['racing: traffic drives around a car left on the road', async () => {
    const { TrafficSystem } = await import('../examples/open-world-racing/vehicle.js');
    const { MAIN_LOOP } = await import('../examples/open-world-racing/world-data.mjs');
    const offset = { x: 0.9, y: 0.3, z: 1.4, radius: 0.34, front: true };
    const spec = [{ bodyMesh: 0, wheelMeshes: [0, 0, 0, 0], wheelOffsets: [offset, offset, offset, offset] }];
    for (const [point, lat, turn] of [[40, 4.5, 0], [24, 4.5, Math.PI / 2], [150, -3, 0.8]]) {
      let id = 0;
      const scene = { spawn: () => id++, setPosition() {}, setRotationQuat() {} };
      const p = MAIN_LOOP[point], left = { x: p.x + p.nx * lat, z: p.z + p.nz * lat, yaw: Math.atan2(p.tx, p.tz) + turn };
      const traffic = new TrafficSystem({ scene }, spec, 28);
      traffic.step(0);
      for (const c of traffic.cars) if (Math.hypot(c.x - left.x, c.z - left.z) < 45) c.u = (c.u + 12) % MAIN_LOOP.length;
      const still = traffic.cars.map(() => 0), passed = new Set(), where = `car at point ${point}, ${lat} m from the centre`;
      for (let k = 0; k < 90 * 30; k++) {
        traffic.step(1 / 30, [left]);
        traffic.cars.forEach((c, i) => {
          still[i] = Math.abs(c.v) < 0.3 ? still[i] + 1 / 30 : 0;
          assert.ok(still[i] < 15, `${where}: traffic car ${i} stands for 15 s`);
          const away = Math.hypot(c.x - left.x, c.z - left.z);
          assert.ok(away > 1.9, `${where}: traffic car ${i} drives through it`);
          if (away < 9) passed.add(i);
          for (let j = 0; j < i; j++) {
            const o = traffic.cars[j];
            assert.ok(k < 60 || Math.hypot(c.x - o.x, c.z - o.z) > 1.8, `${where}: traffic cars ${i} and ${j} drive through each other`);
          }
        });
      }
      assert.ok(passed.size >= 8, `${where}: only ${passed.size} of 28 traffic cars came past`);
    }
  }],
  ['racing: the steering wheel of every garage car is its own mesh and turns with the hands', async () => {
    const { PlayerVehicle } = await import('../examples/open-world-racing/vehicle.js');
    const { CABINS } = await import('../examples/open-world-racing/cabins.mjs');
    const meshes = new Map();
    for (const file of ['ferrari_458', 'aventador', 'bmw_dashboard']) {
      const raw = fs.readFileSync(new URL(`../examples/open-world-racing/assets/${file}.n3d`, import.meta.url));
      for (const m of (await decodeN3D(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length))).meshes) meshes.set(m.name, m);
    }
    for (const [prefix, cabin] of Object.entries(CABINS)) {
      const m = meshes.get(`${prefix}_steer`);
      assert.ok(m, `${prefix} has no steering wheel mesh`);
      // The rim must lie around the zero point of the mesh in the tilted plane, otherwise the wheel wobbles when it turns
      const c = Math.cos(cabin.tilt), s = Math.sin(cabin.tilt), reach = [0, 0, 0, 0];
      for (let i = 0; i < m.physCount; i++) {
        const x = m.physPositions[i * 4], up = m.physPositions[i * 4 + 1] * c + m.physPositions[i * 4 + 2] * s;
        reach[0] = Math.max(reach[0], x); reach[1] = Math.max(reach[1], -x); reach[2] = Math.max(reach[2], up); reach[3] = Math.max(reach[3], -up);
      }
      for (const r of reach) assert.ok(Math.abs(r - cabin.wheelRadius) < 0.03, `${prefix}: the rim reaches ${reach.map((v) => v.toFixed(3))} m, hands hold it at ${cabin.wheelRadius}`);

      const pos = {}, rot = {}, car = new PlayerVehicle([]);
      const scene = { setPosition: (id, ...v) => { pos[id] = v; }, setRotationQuat: (id, ...v) => { rot[id] = v; } };
      const ids = { body: 0, glass: -1, dash: -1, steer: 1, door: [], wheels: [], calipers: [], cabin };
      const pose = (angle) => { car.steerAngle = angle; car.syncSceneEntities(scene, ids); return { pos: pos[1], rot: rot[1] }; };
      const mid = pose(0), left = pose(0.4), right = pose(-0.4);
      const turned = (a, b) => 2 * Math.acos(Math.min(1, Math.abs(a.rot.reduce((t, v, i) => t + v * b.rot[i], 0))));
      assert.ok(turned(mid, left) > 0.4 && turned(mid, right) > 0.4 && turned(left, right) > 0.8, `${prefix}: the wheel does not turn`);
      assert.deepEqual(left.pos, mid.pos, `${prefix}: the centre of the wheel moves`);
    }
  }],
  ['racing: every race gate is a mesh of the pack and its legs stand clear of lamps, trees and the road', async () => {
    const { RACE_CHECKPOINTS, generateWorldPlacement, getWorldSurface } = await import('../examples/open-world-racing/world-data.mjs');
    const { GATE_X } = await import('../examples/open-world-racing/race-gate.mjs');
    const raw = fs.readFileSync(new URL('../examples/open-world-racing/assets/roadside.n3d', import.meta.url));
    const names = new Set((await decodeN3D(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length))).meshes.map((m) => m.name));
    const banners = RACE_CHECKPOINTS.map((_, i) => i === RACE_CHECKPOINTS.length - 1 ? 'gate_finish' : `gate_${i + 1}`);
    for (const name of ['gate_frame', 'gate_lights', ...banners]) assert.ok(names.has(name), `roadside.n3d has no ${name}`);
    const game = fs.readFileSync(new URL('../examples/open-world-racing/game.js', import.meta.url), 'utf8');
    assert.equal(+game.match(/const GATE_LEG = ([\d.]+)/)[1], GATE_X, 'the solid legs and the drawn legs differ');

    const world = generateWorldPlacement('high');
    const solid = ['lamps', 'trafficLights', 'oaks', 'spruces', 'palms'].flatMap((k) => { assert.ok(world[k]?.length, `no ${k} in the world`); return world[k].map((o) => [k, o]); });
    RACE_CHECKPOINTS.forEach((cp, i) => {
      for (const side of [1, -1]) {
        const x = cp.x + side * GATE_X * cp.tz, z = cp.z - side * GATE_X * cp.tx;
        for (const [kind, o] of solid) assert.ok(Math.hypot(o.x - x, o.z - z) > 1, `gate ${i + 1}: a leg stands in ${kind}`);
        const step = getWorldSurface(x, z).y - cp.y;
        assert.ok(Math.abs(step) < 0.6, `gate ${i + 1}: the ground is ${step.toFixed(2)} m from the foot of a leg`);
      }
    });
  }],
  ['racing: the driver on foot crosses every downtown kerb in both directions', async () => {
    const { Character } = await import('../examples/open-world-racing/character.js');
    const { MAIN_LOOP, ROAD_SEGMENTS, getWorldSurface } = await import('../examples/open-world-racing/world-data.mjs');
    const half = ROAD_SEGMENTS[0].halfWidth, blocked = [];
    const car = { x: 9999, z: 9999, yaw: 0, wheelOffsets: [[0.8, 1.2], [-0.8, 1.2], [0.8, -1.5], [-0.8, -1.5]].map(([x, z]) => ({ x, z })) };
    for (let i = 0; i < MAIN_LOOP.length; i++) for (const side of [1, -1]) for (const dir of [1, -1]) {
      const p = MAIN_LOOP[i], nx = p.nx * side, nz = p.nz * side, from = half + (dir > 0 ? -1.5 : 4.5), along = (i * 2.7) % 9;
      const x = p.x + nx * from + p.tx * along, z = p.z + nz * from + p.tz * along;
      const walker = Object.assign(Object.create(Character.prototype), { ground: getWorldSurface, solids: { circles: [], boxes: [], rails: [] }, traffic: [], car, x, z, y: 0, vx: 0, vz: 0, speed: 0 });
      for (let k = 0; k < 240; k++) walker._move(1 / 60, nx * dir * 1.5, nz * dir * 1.5);
      if (Math.hypot(walker.x - x, walker.z - z) < 5) blocked.push(`${i}/${side}/${dir}`);
    }
    assert.equal(blocked.length, 0, `${blocked.length} crossings are blocked: ${blocked.slice(0, 5).join(' ')}`);
  }],
  ['package: every entry loads, and the minified Modern Pack has all that a separate game needs', async () => {
    const root = new URL('../', import.meta.url);
    const pkg = JSON.parse(fs.readFileSync(new URL('package.json', root), 'utf8'));
    for (const [entry, target] of Object.entries(pkg.exports)) {
      assert.ok(!target.types || fs.existsSync(new URL(target.types, root)), `${entry}: no types`);
      assert.ok(Object.keys(await import(new URL(target.import ?? target, root))).length, `${entry} exports nothing`);
    }
    const source = await import('../src/modules/index.js'), min = await import('../dist/nano3d-modern.min.js');
    assert.deepEqual(Object.keys(min).sort(), Object.keys(source).sort());
    const code = fs.readFileSync(new URL('dist/nano3d-modern.min.js', root), 'utf8');
    const game = new URL('examples/open-world-racing/', root);
    const engineSource = ['engine', 'modules'].flatMap((d) => fs.readdirSync(new URL(`src/${d}/`, root)).map((f) => fs.readFileSync(new URL(`src/${d}/${f}`, root), 'utf8'))).join('\n');
    for (const f of fs.readdirSync(game).filter((n) => n.endsWith('.js'))) {
      for (const [, owner, name] of fs.readFileSync(new URL(f, game), 'utf8').matchAll(/\b(renderer|r|particles|audio)\.(_[a-zA-Z]\w*)/g)) {
        assert.ok(new RegExp(`\\b${name}\\b`).test(engineSource), `${f} reads ${owner}.${name}, which the engine does not have`);
        assert.ok(new RegExp(`\\b${name}\\b`).test(code), `${f} reads ${owner}.${name}, which the minifier renames`);
      }
    }
  }],
  ['racing: menu and race sounds are loud enough, do not clip and do not click at the ends', async () => {
    const { renderUiSounds } = await import('../examples/open-world-racing/ui-sounds.js');
    const sounds = renderUiSounds();
    assert.deepEqual(Object.keys(sounds).sort(), ['back', 'checkpoint', 'finish', 'move', 'nearMiss', 'select', 'start']);
    for (const [name, channels] of Object.entries(sounds)) {
      assert.equal(channels.length, 2, `${name} is not stereo`);
      for (const b of channels) {
        let peak = 0;
        for (const v of b) { assert.ok(Number.isFinite(v), `${name} has a broken sample`); peak = Math.max(peak, Math.abs(v)); }
        assert.ok(peak > 0.04 && peak < 0.9, `${name}: peak ${peak.toFixed(3)}`);
        assert.ok(Math.abs(b[0]) < 0.01 && Math.abs(b[b.length - 1]) < 0.01, `${name} starts or ends with a click`);
      }
    }
  }],
];
