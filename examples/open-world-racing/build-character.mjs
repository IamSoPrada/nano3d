/**
 * Builds assets/driver.n3d, the playable character, from Microsoft Rocketbox (MIT, see THIRD_PARTY.md).
 *
 *   RAW_DIR=<folder with the FBX and TGA files> [AVATAR=20] node build-character.mjs
 *
 * The 2048 px atlases are cut into tiles, because the engine keeps all textures in one array of 512 px layers.
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { SIZE, clamp, mix } from './texture-tools.mjs';

// FBXLoader only needs these to create textures, which are not used here
globalThis.window ??= globalThis;
globalThis.document ??= { createElementNS: () => ({ addEventListener() {}, removeEventListener() {} }) };
const THREE = await import('three');
const { FBXLoader } = await import('three/examples/jsm/loaders/FBXLoader.js');

const HERE = path.dirname(fileURLToPath(import.meta.url));
const RAW = process.env.RAW_DIR, OUT = process.env.OUT_FILE ?? path.join(HERE, 'assets/driver.n3d');
// Rocketbox adults without separate hair cards: number of the avatar -> prefix of its textures
const AVATARS = { 11: 'm001', 12: 'm007', 16: 'm019', 20: 'm027' };
const AVATAR = process.env.AVATAR ?? '20', TEX = AVATARS[AVATAR];
if (!TEX) throw new Error(`AVATAR must be one of ${Object.keys(AVATARS).join(', ')}`);
if (!RAW) throw new Error(`Set RAW_DIR to the folder with Male_Adult_${AVATAR}.fbx, the ${TEX} textures and the clips`);
const CM = 0.01, FPS = 30, ATLAS = 2048;

// travel: 'strip' takes the forward motion out (the game moves the character), 'keep' leaves the hips path
const CLIPS = [
  { name: 'idle', file: 'm_idle_neutral_01', loop: true },
  { name: 'walk', file: 'm_walk_neutral_01', loop: true },
  { name: 'walk_fast', file: 'm_walk_fast_01', loop: true },
  { name: 'jog', file: 'm_run_neutral_01', loop: true },
  { name: 'run', file: 'm_run_fast_01', loop: true },
  { name: 'sit', file: 'm_sit_chair_idle_neutral_01', loop: true, from: 2, to: 7, blend: 0.8 },
  { name: 'sit_down', file: 'm_sit_down_chair_left' },
  { name: 'stand_up', file: 'm_sit_stand_up_chair_left' },
];

const loadFBX = (name) => {
  const b = fs.readFileSync(path.join(RAW, name));
  const g = new FBXLoader().parse(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), '');
  g.updateMatrixWorld(true);
  return g;
};

// ---------------------------------------------------------------- skeleton and mesh

const model = loadFBX(`Male_Adult_${AVATAR}.fbx`);
let mesh = null;
model.traverse((o) => { if (o.isSkinnedMesh) mesh = o; });
const geo = mesh.geometry, at = geo.attributes, skinBones = mesh.skeleton.bones;
// The file lists the bones in no useful order: parents go first here, so joint 0 is Bip01, the hips
const bones = [];
let hipsBone = skinBones[0];
while (hipsBone.parent?.isBone) hipsBone = hipsBone.parent;
hipsBone.traverse((o) => { if (o.isBone) bones.push(o); });
if (hipsBone.name !== 'Bip01' || skinBones.some((b) => !bones.includes(b))) throw new Error(`Unexpected skeleton root ${hipsBone.name}`);
const jointOf = skinBones.map((b) => bones.indexOf(b));
const restQ = bones.map((b) => b.quaternion.clone()), restP = bones.map((b) => b.position.clone().multiplyScalar(CM));
if (!hipsBone.parent.matrixWorld.equals(new THREE.Matrix4())) throw new Error('The armature has its own transform, which this script does not handle');
const scaled = (m) => { const r = m.clone(); for (const i of [12, 13, 14]) r.elements[i] *= CM; return r; };
const invBind = bones.map((b) => scaled(mesh.skeleton.boneInverses[skinBones.indexOf(b)] ?? b.matrixWorld.clone().invert()));

/** Triangles of one source material, cut into an n x n grid of tiles; a tile is wider than its cell so that no triangle is cut */
function tiles(matName, n) {
  const mats = [].concat(mesh.material), id = mats.findIndex((m) => m.name === matName), idx = geo.index;
  const cells = new Map();
  let over = 0;
  for (const g of geo.groups) {
    if (g.materialIndex !== id) continue;
    for (let i = g.start; i < g.start + g.count; i += 3) {
      const t = [0, 1, 2].map((k) => (idx ? idx.getX(i + k) : i + k));
      const u = t.map((v) => at.uv.getX(v)), w = t.map((v) => 1 - at.uv.getY(v));
      const cx = Math.min(n - 1, Math.floor(clamp((Math.min(...u) + Math.max(...u)) / 2) * n)), cy = Math.min(n - 1, Math.floor(clamp((Math.min(...w) + Math.max(...w)) / 2) * n));
      over = Math.max(over, cx / n - Math.min(...u), Math.max(...u) - (cx + 1) / n, cy / n - Math.min(...w), Math.max(...w) - (cy + 1) / n);
      const k = cy * n + cx;
      if (!cells.has(k)) cells.set(k, []);
      cells.get(k).push(...t);
    }
  }
  over += 8 / ATLAS; // room for mipmaps
  console.log(`  ${matName}: ${cells.size} tiles, overlap ${(over * 100).toFixed(1)}%, ${Math.round(SIZE / (1 / n + 2 * over))} px atlas`);
  const V = new THREE.Vector3(), N = new THREE.Vector3(), nm = new THREE.Matrix3().getNormalMatrix(mesh.bindMatrix);
  return [...cells].map(([k, list]) => {
    const s = 1 / n + 2 * over, x0 = (k % n) / n - over, y0 = Math.floor(k / n) / n - over;
    const map = new Map(), d = { pos: [], nor: [], uv: [], jnt: [], wgt: [], idx: [] };
    for (const v of list) {
      if (!map.has(v)) {
        map.set(v, map.size);
        V.fromBufferAttribute(at.position, v).applyMatrix4(mesh.bindMatrix).multiplyScalar(CM);
        N.fromBufferAttribute(at.normal, v).applyMatrix3(nm).normalize();
        d.pos.push(V.x, V.y, V.z); d.nor.push(N.x, N.y, N.z);
        d.uv.push((at.uv.getX(v) - x0) / s, (1 - at.uv.getY(v) - y0) / s);
        const w = [0, 1, 2, 3].map((c) => at.skinWeight.getComponent(v, c)), sum = w.reduce((a, b) => a + b, 0);
        d.jnt.push(...[0, 1, 2, 3].map((c) => (w[c] > 0 ? jointOf[at.skinIndex.getComponent(v, c)] : 0)));
        d.wgt.push(...w.map((x) => x / sum));
      }
      d.idx.push(map.get(v));
    }
    return { x0, y0, s, d };
  });
}

// ---------------------------------------------------------------- textures

const ffmpeg = (args, input) => execFileSync('ffmpeg', ['-v', 'error', ...args], { input, maxBuffer: 64 << 20 });
const readTGA = (name) => ffmpeg(['-i', path.join(RAW, `${name}.tga`), '-f', 'rawvideo', '-pix_fmt', 'rgba', '-']);
const toPng = (rgba) => ffmpeg(['-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${SIZE}x${SIZE}`, '-i', '-', '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', 'rgb24', '-'], rgba);

/** Cuts a tile out with area filtering; f(rgb, out) converts one pixel */
function cut(src, { x0, y0, s }, f) {
  const out = Buffer.alloc(SIZE * SIZE * 4, 255), step = (s * ATLAS) / SIZE, c = [0, 0, 0], n = 3;
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    c.fill(0);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const fx = clamp(x0 * ATLAS + (x + (i + 0.5) / n) * step - 0.5, 0, ATLAS - 1.001), fy = clamp(y0 * ATLAS + (y + (j + 0.5) / n) * step - 0.5, 0, ATLAS - 1.001);
      const ix = Math.floor(fx), iy = Math.floor(fy), a = fx - ix, b = fy - iy, o = (iy * ATLAS + ix) * 4, r = o + ATLAS * 4;
      for (let k = 0; k < 3; k++) c[k] += mix(mix(src[o + k], src[o + 4 + k], a), mix(src[r + k], src[r + 4 + k], a), b) / (n * n);
    }
    f(c, out, (y * SIZE + x) * 4, x0 + (x / SIZE) * s, y0 + (y / SIZE) * s);
  }
  return toPng(out);
}
const colour = (c, o, i) => { for (let k = 0; k < 3; k++) o[i + k] = Math.round(c[k]); };
// Green points up in the source maps, as glTF wants it
const normal = (c, o, i) => {
  const x = c[0] / 127.5 - 1, y = c[1] / 127.5 - 1, z = Math.max(0.05, c[2] / 127.5 - 1), l = Math.hypot(x, y, z);
  [x, y, z].forEach((v, k) => { o[i + k] = Math.round((v / l * 0.5 + 0.5) * 255); });
};
// Specular level to roughness: cloth and hair stay dull, skin gets a soft highlight, the eyeball (its own island) is wet
const EYE = [0.262, 0.932, 0.045];
const orm = (base, gain, eye) => (c, o, i, u, v) => {
  const wet = eye ? 1 - clamp((Math.hypot(u - eye[0], v - eye[1]) - eye[2]) / 0.01) : 0;
  o[i] = 255; o[i + 1] = Math.round(255 * mix(clamp(base - gain * Math.sqrt(c[0] / 255), 0.2, 1), 0.18, wet)); o[i + 2] = 0;
};

// ---------------------------------------------------------------- clips

/** Keeps only the keys that a linear blend of their neighbours cannot replace */
function reduce(times, vals, n, tol) {
  const keep = [0], last = times.length - 1;
  const bad = (a, b) => {
    for (let i = a + 1; i < b; i++) {
      const f = (times[i] - times[a]) / (times[b] - times[a]);
      for (let k = 0; k < n; k++) if (Math.abs(mix(vals[a * n + k], vals[b * n + k], f) - vals[i * n + k]) > tol) return true;
    }
    return false;
  };
  for (let a = 0; a < last;) {
    let b = a + 1;
    while (b < last && !bad(a, b + 1)) b++;
    keep.push(b); a = b;
  }
  if (keep.length === 2 && !bad(0, last) && [...Array(n).keys()].every((k) => Math.abs(vals[k] - vals[last * n + k]) <= tol)) keep.pop();
  return { times: new Float32Array(keep.map((i) => times[i])), vals: new Float32Array(keep.flatMap((i) => [...vals.slice(i * n, i * n + n)])) };
}

function bakeClip({ name, file, loop, from = 0, to, blend = 0 }) {
  const g = loadFBX(`${file}.max.fbx`), clip = g.animations.reduce((a, b) => (b.tracks.length > a.tracks.length ? b : a));
  const rig = new Map(); g.traverse((o) => { if (o.isBone && !rig.has(o.name)) rig.set(o.name, o); });
  const mixer = new THREE.AnimationMixer(g);
  mixer.clipAction(clip).play();
  const end = to ?? clip.duration, count = Math.round((end - from) * FPS) + 1, fade = Math.round(blend * FPS);
  const rot = bones.map(() => new Float32Array(count * 4)), hips = new Float32Array(count * 3), times = Array.from({ length: count }, (_, i) => i / FPS);
  const hipScale = restP[0].y / (rig.get('Bip01').position.y * CM || restP[0].y);
  const sample = (i, t, w) => {
    mixer.setTime(Math.min(t, clip.duration - 1e-4));
    bones.forEach((b, j) => {
      const q = (rig.get(b.name)?.quaternion ?? restQ[j]).clone();
      if (w < 1) q.slerp(new THREE.Quaternion().fromArray(rot[j], i * 4), 1 - w);
      const p = i ? new THREE.Quaternion().fromArray(rot[j], (i - 1) * 4) : restQ[j];
      if (q.dot(p) < 0) q.set(-q.x, -q.y, -q.z, -q.w);
      q.toArray(rot[j], i * 4);
    });
    const p = rig.get('Bip01').position;
    [p.x, p.y, p.z].forEach((v, k) => { hips[i * 3 + k] = mix(hips[i * 3 + k], v * CM, w); });
  };
  for (let i = 0; i < count; i++) sample(i, from + times[i], 1);
  // A loop cut out of a longer clip: its end blends into what came before its start
  for (let i = count - fade; fade && i < count; i++) sample(i, from - (count - 1 - i) / FPS, (i - (count - fade) + 1) / fade);
  const L = (count - 1) * 3, speed = Math.hypot(hips[L] - hips[0], hips[L + 2] - hips[2]) / times[count - 1];
  if (loop) for (const k of [0, 2]) {
    const d = hips[L + k] - hips[k], a = name === 'sit' ? hips[k] : 0;
    for (let i = 0; i < count; i++) hips[i * 3 + k] -= d * i / (count - 1) + a;
  }
  const ch = [{ joint: 0, path: 'translation', ...reduce(times, hips, 3, 0.0008) }];
  rot.forEach((v, j) => {
    const r = reduce(times, v, 4, 0.0012);
    if (r.times.length === 1 && restQ[j].angleTo(new THREE.Quaternion().fromArray(r.vals)) < 0.003) return;
    ch.push({ joint: j, path: 'rotation', ...r });
  });
  const missing = bones.filter((b) => !rig.has(b.name)).map((b) => b.name);
  console.log(`  ${name.padEnd(9)} ${times[count - 1].toFixed(2)} s, ${speed.toFixed(2)} m/s, ${ch.length} channels, ${ch.reduce((s, c) => s + c.times.length, 0)} keys, hip scale ${hipScale.toFixed(3)}, hips ${[...hips.slice(0, 3)].map((x) => x.toFixed(2))} to ${[...hips.slice(L)].map((x) => x.toFixed(2))}${missing.length ? `, not in the clip: ${missing.join(' ')}` : ''}`);
  return { name, ch, seconds: times[count - 1], speed };
}

// ---------------------------------------------------------------- glTF

const images = [], materials = [], prims = [];
for (const [src, n, base, gain, eye] of [[`${TEX}_body`, 3, 1, 0.55], [`${TEX}_head`, 3, 1, 0.75, EYE]]) {
  const [col, nor, spe] = ['color', 'normal', 'specular'].map((k) => readTGA(`${src}_${k}`));
  for (const t of tiles(src, n)) {
    const i = images.length;
    images.push(cut(col, t, colour), cut(nor, t, normal), cut(spe, t, orm(base, gain, eye)));
    prims.push({ d: t.d, material: materials.length });
    materials.push({
      name: `${src}_${materials.length}`, normalTexture: { index: i + 1 }, occlusionTexture: { index: i + 2 },
      pbrMetallicRoughness: { baseColorTexture: { index: i }, metallicRoughnessTexture: { index: i + 2 }, metallicFactor: 0, roughnessFactor: 1 },
    });
  }
}
const clips = CLIPS.map(bakeClip);

const chunks = [], bufferViews = [], accessors = [];
let size = 0;
const push = (data) => {
  const raw = Buffer.isBuffer(data) ? data : Buffer.from(data.buffer, data.byteOffset, data.byteLength), pad = (4 - (raw.length & 3)) & 3;
  bufferViews.push({ buffer: 0, byteOffset: size, byteLength: raw.length });
  chunks.push(raw, Buffer.alloc(pad)); size += raw.length + pad;
  return bufferViews.length - 1;
};
const acc = (data, componentType, type, n, bounds) => {
  const a = { bufferView: push(data), componentType, count: data.length / n, type };
  if (bounds) { a.min = Array(n).fill(Infinity); a.max = Array(n).fill(-Infinity); data.forEach((v, i) => { a.min[i % n] = Math.min(a.min[i % n], v); a.max[i % n] = Math.max(a.max[i % n], v); }); }
  return accessors.push(a) - 1;
};
const F = (a) => new Float32Array(a);
const gltf = {
  asset: { version: '2.0', generator: 'Nano Horizon character' }, scene: 0, scenes: [{ nodes: [0, bones.length] }],
  nodes: [...bones.map((b, i) => {
    const children = b.children.map((c) => bones.indexOf(c)).filter((c) => c >= 0);
    return { name: b.name, translation: restP[i].toArray(), rotation: restQ[i].toArray(), ...(children.length ? { children } : {}) };
  }), { name: 'driver', mesh: 0, skin: 0 }],
  skins: [{ joints: bones.map((_, i) => i), skeleton: 0, inverseBindMatrices: acc(F(invBind.flatMap((m) => m.elements)), 5126, 'MAT4', 16) }],
  meshes: [{ name: 'driver', primitives: prims.map(({ d, material }) => ({
    attributes: {
      POSITION: acc(F(d.pos), 5126, 'VEC3', 3, true), NORMAL: acc(F(d.nor), 5126, 'VEC3', 3), TEXCOORD_0: acc(F(d.uv), 5126, 'VEC2', 2),
      JOINTS_0: acc(new Uint16Array(d.jnt), 5123, 'VEC4', 4), WEIGHTS_0: acc(F(d.wgt), 5126, 'VEC4', 4),
    },
    indices: acc(new Uint32Array(d.idx), 5125, 'SCALAR', 1), material,
  })) }],
  animations: clips.map(({ name, ch }) => ({
    name, channels: ch.map((c, sampler) => ({ sampler, target: { node: c.joint, path: c.path } })),
    samplers: ch.map((c) => ({ input: acc(c.times, 5126, 'SCALAR', 1, true), output: acc(c.vals, 5126, c.path === 'rotation' ? 'VEC4' : 'VEC3', c.path === 'rotation' ? 4 : 3) })),
  })),
  materials, images: images.map((png) => ({ bufferView: push(png), mimeType: 'image/png' })), textures: images.map((_, source) => ({ source })),
  accessors, bufferViews, buffers: [],
};
gltf.buffers.push({ byteLength: size });
let json = Buffer.from(JSON.stringify(gltf));
json = Buffer.concat([json, Buffer.alloc((4 - (json.length & 3)) & 3, 0x20)]);
const head = Buffer.alloc(20), bin = Buffer.alloc(8);
[0x46546c67, 2, 28 + json.length + size, json.length, 0x4e4f534a].forEach((v, i) => head.writeUInt32LE(v, i * 4));
bin.writeUInt32LE(size, 0); bin.writeUInt32LE(0x004e4942, 4);
const glb = `${OUT}.tmp.glb`;
fs.writeFileSync(glb, Buffer.concat([head, json, bin, ...chunks]));
const report = convertFile(glb, OUT, { texSize: SIZE, quantBits: 14, auditPsnr: true });
if (process.env.KEEP_GLB) fs.copyFileSync(glb, process.env.KEEP_GLB);
fs.unlinkSync(glb);
// The .n3d file keeps no bone names, and the game needs them for inverse kinematics
fs.writeFileSync(OUT.replace(/\.n3d$/, '-meta.json'), `${JSON.stringify({
  source: `Microsoft Rocketbox, Male_Adult_${AVATAR}, MIT License, Copyright (c) 2020 Microsoft`,
  joints: bones.map((b) => b.name),
  clips: Object.fromEntries(clips.map((c) => [c.name, { seconds: +c.seconds.toFixed(3), speed: +c.speed.toFixed(3) }])),
}, null, 1)}\n`);
console.log(`${path.basename(OUT)}: ${(report.total_bytes / 1024).toFixed(0)} KB, body ${report.body_gzip_kb} KB, textures ${report.textures_kb} KB, ${materials.length} materials, LODs ${report.meshes[0].lodTris}`, report.warnings);
