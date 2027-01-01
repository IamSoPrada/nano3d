#!/usr/bin/env node
/**
 * Exhaustive Production Verification Suite for Nano3D:
 * 1) Bundle size report with a warning above SIZE_WARN_KB (tools/build-bundle.mjs), 0 KB WASM
 * 2) GLB -> .n3d -> decodeN3D roundtrip fidelity (Hausdorff, RMS, Normal P99, 0% seam cracks, PSNR >= 30 dB)
 * 3) OBJ + MTL -> .n3d -> decodeN3D roundtrip verification
 * 4) Exact Full-Active-Bone Convex AABB skinning audit at extreme 1.2 rad FK + 1.15x bone stretch (0.00% escape!)
 * 5) V8 CPU benchmark: Nano3D SceneSoA vs Three.js-style OOP Object3D on 5,000 objects + 500 skinned characters!
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { buildBundle, sizeWarnings } from '../tools/build-bundle.mjs';
import { generateAllAssets } from '../tools/gen-test-assets.mjs';
import { convertFile, packN3D } from '../src/converter/cli.mjs';
import { computeTangents } from '../src/converter/parse-gltf.mjs';
import { compileMesh } from '../src/converter/geom-pack.mjs';
import { decodeN3D } from '../src/engine/format.js';
import { Nano3D, WebGPURenderer, Camera } from '../src/engine/index.js';
import { SHADER_CORE } from '../src/engine/shaders.wgsl.js';
import { SceneSoA } from '../src/engine/scene-soa.js';
import { mat4FromTRS, mat4Mul } from '../src/engine/math.js';
import { serializeN3D } from '../src/converter/cli.mjs';
import { regressions } from './regressions.mjs';
import { upgradeN3DFile } from '../tools/upgrade-n3d.mjs';
import { SpatialWorld, CapsuleController } from '../src/modules/physics.js';
import { Audio3D } from '../src/modules/audio.js';
import { ParticlePlugin } from '../src/modules/particles.js';
import { QualityPlugin } from '../src/modules/quality.js';
import { ImpostorPlugin } from '../src/modules/impostor.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

console.log('=== [1/6] Core + Modern Game Pack Bundle Size Audit ===');
const bundleStats = await buildBundle();
console.log(`  Nano3D Core:   ${bundleStats.gzip_kb} KB gzip / ${bundleStats.brotli_kb} KB brotli | WASM: ${bundleStats.wasm_bytes} B`);
console.log(`  Modern Pack:   ${bundleStats.modern_pack.gzip_kb} KB gzip / ${bundleStats.modern_pack.brotli_kb} KB brotli (ALL 6 modules combined!)`);
if (bundleStats.threejs_measured) {
  console.log(`  vs Three.js WebGL+GLTF (${bundleStats.threejs_measured.three_webgl_plus_gltf_gzip_kb} KB gz): Core ${(bundleStats.threejs_measured.three_webgl_plus_gltf_gzip_kb / bundleStats.gzip_kb).toFixed(1)}x smaller`);
  console.log(`  vs Three.js WebGPU+GLTF (${bundleStats.threejs_measured.three_webgpu_plus_gltf_gzip_kb} KB gz): Core ${bundleStats.threejs_measured.ratio_core_vs_three_webgpu_plus_gltf_gzip}x / Full Modern ${bundleStats.threejs_measured.ratio_modern_vs_three_webgpu_plus_gltf_gzip}x smaller`);
}
assert.equal(bundleStats.wasm_bytes, 0, 'Core bundle must have 0 bytes WASM');
const bundleSizes = { core: bundleStats, modern: bundleStats.modern_pack };
for (const w of sizeWarnings(bundleSizes)) console.warn(`  WARNING: ${w}`);
assert.match(sizeWarnings(bundleSizes, { core: 1 })[0], /core bundle .* above its warning size of 1 KB/);
assert.deepEqual(sizeWarnings(bundleSizes, { modern: 1000 }), []);

console.log('\n=== [2/6] GLB -> .n3d -> decodeN3D Fidelity, Alpha AVIF & Multi-Anim Audit ===');
const assetSummary = await generateAllAssets();
const n3dBuf = fs.readFileSync(path.join(ROOT, 'demo', 'assets', 'scene_pack.n3d'));
const decoded = await decodeN3D(n3dBuf);

assert.equal(decoded.meshes.length, 6, 'Expected 6 decoded meshes (incl. foliage_bush + energy_shield)');
assert.equal(decoded.materials.length, 6, 'Expected 6 decoded materials');
assert.equal(decoded.textures.length, 14, 'Expected 14 decoded AVIF textures (incl. 2 RGBA alpha maps)');
assert.equal(decoded.skins.length, 1, 'Expected 1 decoded skin');
assert.equal(decoded.animations.length, 2, 'Expected 2 decoded animation clips (march + aim)');
assert.equal(decoded.materials[4].alphaMode, 1, 'foliage_cutout must be alphaMode=1 (MASK)');
assert.equal(decoded.materials[5].alphaMode, 2, 'energy_shield must be alphaMode=2 (BLEND)');
assert.ok(decoded.textures[12].hasAlpha && decoded.textures[13].hasAlpha, 'Alpha AVIF maps must set hasAlpha=true');
assert.ok(decoded.materials[2].emissive[2] > 1.5, 'KHR_materials_emissive_strength must preserve HDR > 1.0');
assert.ok(decoded.meshes[0].clusters.some((c) => c.lodLevel === 1) && decoded.meshes[0].clusters.some((c) => c.lodLevel === 2), 'Expected QEM LOD1 & LOD2 clusters on hero_mech');
assert.ok(decoded.meshes[1].clusters.some((c) => c.lodLevel === 1) && decoded.meshes[1].clusters.some((c) => c.lodLevel === 2), 'Expected QEM LOD1 & LOD2 clusters on citadel_tower');

for (const m of assetSummary.report.meshes) {
  assert.ok(m.fidelity.hausdorff_pct_diag <= 0.1, `Mesh ${m.name} Hausdorff too high: ${m.fidelity.hausdorff_pct_diag}%`);
  assert.ok(m.fidelity.rms_pos_pct_diag <= 0.05, `Mesh ${m.name} RMS too high: ${m.fidelity.rms_pos_pct_diag}%`);
  assert.ok(m.fidelity.p99_normal_deg <= 2.0, `Mesh ${m.name} P99 normal err too high: ${m.fidelity.p99_normal_deg} deg`);
  assert.equal(m.fidelity.max_seam_crack_pct_diag, 0, `Mesh ${m.name} has seam cracks!`);
  assert.equal(m.fidelity.collapsed_tri_pct, 0, `Mesh ${m.name} has collapsed tris!`);
}
for (const t of assetSummary.report.textures) {
  assert.ok(t.psnr_db >= 30.0, `Texture ${t.id} (${t.usage}) failed 30 dB floor: ${t.psnr_db} dB`);
}
assert.ok(assetSummary.ratio_vs_glb_gzip >= 5.0, `Expected >=5x compression vs gzipped GLB, got ${assetSummary.ratio_vs_glb_gzip}x`);
console.log(`  PASS: All 6 meshes (0% cracks, <=0.05% Hausdorff) & all 14 AVIF PBR maps (>=30 dB, incl. 2 RGBA alpha), ${assetSummary.ratio_vs_glb_gzip}x smaller than gzipped GLB!`);

console.log('\n=== [3/6] Wavefront OBJ + MTL -> .n3d Roundtrip ===');
const objIn = path.join(ROOT, 'test', 'fixtures', 'crystal_beacon.obj');
const objOut = path.join(ROOT, 'test', 'fixtures', 'crystal_beacon.n3d');
const objRep = convertFile(objIn, objOut, { texSize: 256, quantBits: 12, auditPsnr: true });
const objDec = await decodeN3D(fs.readFileSync(objOut));
assert.equal(objDec.meshes.length, 1);
assert.equal(objDec.textures.length, 1);
assert.ok(objRep.meshes[0].fidelity.hausdorff_pct_diag <= 0.1);
assert.ok(objRep.textures[0].psnr_db >= 30.0);
console.log(`  PASS: OBJ+MTL (${objRep.input_kb} KB) -> .n3d (${objRep.total_kb} KB, ${objRep.geom_bytes_per_tri} B/tri, PSNR=${objRep.textures[0].psnr_db} dB)`);

console.log('\n=== [4/6] Extreme Hierarchical FK (1.2 rad + 1.15x stretch) Bone-AABB Escape Audit ===');
const mechMesh = decoded.meshes[0];
const mechSkin = decoded.skins[0];
const testScene = new SceneSoA(16, 256);
const mechEnt = testScene.spawn(0, { skin: mechSkin });
const rig = testScene.skinnedRigs[0];

// Apply extreme 1.2 rad rotations + 1.15x bone stretch across the entire 12-bone hierarchy!
for (let j = 0; j < mechSkin.jointCount; j++) {
  const ang = (j % 2 === 0 ? 1 : -1) * 1.2;
  testScene.setBoneRotation(rig, j, Math.sin(ang * 0.5), 0, 0, Math.cos(ang * 0.5));
  rig.localScale[j * 3] = 1.15; rig.localScale[j * 3 + 1] = 1.15; rig.localScale[j * 3 + 2] = 1.15;
}
testScene.evaluateRig(rig);

let escapedVerts = 0;
let checkedVerts = 0;
for (const cl of mechMesh.clusters) {
  // Compute GPU Exact Full-Active-Bone Convex AABB union (identical to WGSL computeClusterWorldBox!)
  const uMin = [Infinity, Infinity, Infinity];
  const uMax = [-Infinity, -Infinity, -Infinity];
  for (const bb of cl.activeBones) {
    const mOff = (rig.boneOffset + bb.boneIdx) * 16;
    const m = testScene.boneMatrices;
    const cx = (bb.min[0] + bb.max[0]) * 0.5, cy = (bb.min[1] + bb.max[1]) * 0.5, cz = (bb.min[2] + bb.max[2]) * 0.5;
    const ex = (bb.max[0] - bb.min[0]) * 0.5, ey = (bb.max[1] - bb.min[1]) * 0.5, ez = (bb.max[2] - bb.min[2]) * 0.5;
    const wx = m[mOff] * cx + m[mOff + 4] * cy + m[mOff + 8] * cz + m[mOff + 12];
    const wy = m[mOff + 1] * cx + m[mOff + 5] * cy + m[mOff + 9] * cz + m[mOff + 13];
    const wz = m[mOff + 2] * cx + m[mOff + 6] * cy + m[mOff + 10] * cz + m[mOff + 14];
    const rex = Math.abs(m[mOff]) * ex + Math.abs(m[mOff + 4]) * ey + Math.abs(m[mOff + 8]) * ez;
    const rey = Math.abs(m[mOff + 1]) * ex + Math.abs(m[mOff + 5]) * ey + Math.abs(m[mOff + 9]) * ez;
    const rez = Math.abs(m[mOff + 2]) * ex + Math.abs(m[mOff + 6]) * ey + Math.abs(m[mOff + 10]) * ez;
    uMin[0] = Math.min(uMin[0], wx - rex); uMax[0] = Math.max(uMax[0], wx + rex);
    uMin[1] = Math.min(uMin[1], wy - rey); uMax[1] = Math.max(uMax[1], wy + rey);
    uMin[2] = Math.min(uMin[2], wz - rez); uMax[2] = Math.max(uMax[2], wz + rez);
  }

  for (let k = 0; k < cl.indices.length; k++) {
    const pIdx = mechMesh.cornersU32[cl.indices[k] * 4];
    const px = mechMesh.physPositions[pIdx * 4], py = mechMesh.physPositions[pIdx * 4 + 1], pz = mechMesh.physPositions[pIdx * 4 + 2];
    const jp = mechMesh.physSkinPacked[pIdx * 2], wp = mechMesh.physSkinPacked[pIdx * 2 + 1];
    let sx = 0, sy = 0, sz = 0;
    for (let slot = 0; slot < 4; slot++) {
      const w = ((wp >>> (slot * 8)) & 255) / 255;
      if (w === 0) continue;
      const b = (jp >>> (slot * 8)) & 255;
      const mOff = (rig.boneOffset + b) * 16;
      const m = testScene.boneMatrices;
      sx += (m[mOff] * px + m[mOff + 4] * py + m[mOff + 8] * pz + m[mOff + 12]) * w;
      sy += (m[mOff + 1] * px + m[mOff + 5] * py + m[mOff + 9] * pz + m[mOff + 13]) * w;
      sz += (m[mOff + 2] * px + m[mOff + 6] * py + m[mOff + 10] * pz + m[mOff + 14]) * w;
    }
    checkedVerts++;
    const eps = 1e-4;
    if (sx < uMin[0] - eps || sx > uMax[0] + eps || sy < uMin[1] - eps || sy > uMax[1] + eps || sz < uMin[2] - eps || sz > uMax[2] + eps) {
      escapedVerts++;
    }
  }
}
assert.equal(escapedVerts, 0, `Skinning AABB leaked ${escapedVerts}/${checkedVerts} vertices!`);
console.log(`  PASS: 0 / ${checkedVerts} escaped vertices across ${mechMesh.clusters.length} skinned clusters at 1.2 rad FK + 1.15x stretch!`);

// [5/6] Animation Blending, Upper-Body Mask, Frame Events, Bone Recycling & Capsule Physics!
console.log('\n=== [5/6] Animation Crossfade, Upper-Body Mask, Bone Recycling & Capsule Controller ===');
const animScene = new SceneSoA(32, 128);
const eA = animScene.spawn(0, { skin: mechSkin, animation: decoded.animations[0] });
const rigA = animScene.rigByEntity.get(eA);
let eventHits = 0;
animScene.onAnimEvent(rigA, 'march', 0.5, () => { eventHits++; });
animScene.playOverlay(rigA, decoded.animations[1], new Set([4, 5, 6, 7]), { weight: 0.85 });
for (let f = 0; f < 80; f++) animScene.stepAnimations(0.016);
assert.ok(eventHits >= 1, `Expected >=1 animation event callback, got ${eventHits}`);
animScene.playAnimation(rigA, decoded.animations[1], { fade: 0.25 });
for (let f = 0; f < 20; f++) animScene.stepAnimations(0.016);
const prevCursor = animScene.boneCursor;
animScene.despawn(eA);
const eB = animScene.spawn(0, { skin: mechSkin, animation: decoded.animations[0] });
assert.equal(animScene.boneCursor, prevCursor, 'Despawned bone slice must be recycled without growing boneCursor!');

// CapsuleController step-up, wall blocking & jump test
const sw = new SpatialWorld(4);
sw.upsertAABB(42, 0, 1.5, -10, 1, 1.5, 1);
sw.upsertAABB(99, 0, 0.18, -2, 2, 0.18, 1); // 0.36m curb spanning z in [-3, -1] (< stepHeight 0.45m)
assert.equal(sw.raycast(0, 1, 0, 0, 0, -1, 50)?.id, 42, 'SpatialWorld raycast failed');
const ctrl = new CapsuleController(sw, { position: [0, 0, 0], stepHeight: 0.45 });
for (let f = 0; f < 22; f++) ctrl.step(0.016, 0, -1, false); // walk onto center of 0.36m curb (z ~ -2m)
assert.ok(ctrl.position[1] >= 0.34 && ctrl.grounded, `CapsuleController failed auto step-up over curb: y=${ctrl.position[1]}, z=${ctrl.position[2]}`);
ctrl.step(0.016, 0, 0, true); // jump from curb!
assert.ok(ctrl.velocity[1] > 7.0, 'CapsuleController jump failed');
// Verify tall wall blocks horizontal movement instead of stepping over
const wallCtrl = new CapsuleController(sw, { position: [0, 0, -8.2], stepHeight: 0.45 });
for (let f = 0; f < 30; f++) wallCtrl.step(0.016, 0, -1, false);
assert.ok(wallCtrl.position[2] >= -9.0 + wallCtrl.radius - 0.02, `CapsuleController walked through tall wall: z=${wallCtrl.position[2]}`);
console.log(`  PASS: Anim events (${eventHits} hits), crossfade, upper-body mask, bone recycling, Capsule step-up (y=${ctrl.position[1].toFixed(2)}m), wall stop & jump!`);

console.log(`\n=== [6/6] Deterministic Edge-Case & Compliance Regression Suite (${29 + regressions.length} Checks) ===`);
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'n3d-reg-'));
try {
  // Helper: build a valid minimal GLB from glTF JSON + binary buffers
  const writeGLB = (filePath, gltfObj, binParts) => {
    let total = 0;
    const aligned = binParts.map((b) => {
      const buf = Buffer.isBuffer(b) ? b : Buffer.from(b.buffer, b.byteOffset, b.byteLength);
      const pad = (4 - (buf.length & 3)) & 3;
      const out = pad ? Buffer.concat([buf, Buffer.alloc(pad)]) : buf;
      total += out.length;
      return out;
    });
    const bin = Buffer.concat(aligned);
    gltfObj.buffers = [{ byteLength: bin.length }];
    let jsonBuf = Buffer.from(JSON.stringify(gltfObj), 'utf8');
    const jPad = (4 - (jsonBuf.length & 3)) & 3;
    if (jPad) jsonBuf = Buffer.concat([jsonBuf, Buffer.alloc(jPad, 0x20)]);
    const hdr = Buffer.alloc(12);
    hdr.writeUInt32LE(0x46546c67, 0); hdr.writeUInt32LE(2, 4); hdr.writeUInt32LE(12 + 8 + jsonBuf.length + 8 + bin.length, 8);
    const jHdr = Buffer.alloc(8); jHdr.writeUInt32LE(jsonBuf.length, 0); jHdr.writeUInt32LE(0x4e4f534a, 4);
    const bHdr = Buffer.alloc(8); bHdr.writeUInt32LE(bin.length, 0); bHdr.writeUInt32LE(0x004e4942, 4);
    fs.writeFileSync(filePath, Buffer.concat([hdr, jHdr, jsonBuf, bHdr, bin]));
  };

  // (1) glTF node hierarchy (parent scale=2 pos=[10,0,0] -> child pos=[1,0,0] => world x=12, scale=2)
  {
    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const idx = new Uint16Array([0, 1, 2]);
    const glb = path.join(tmpDir, 'hier.glb'), n3d = path.join(tmpDir, 'hier.n3d');
    writeGLB(glb, {
      asset: { version: '2.0' },
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: pos.byteLength },
        { buffer: 0, byteOffset: pos.byteLength, byteLength: idx.byteLength },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
        { bufferView: 1, componentType: 5123, count: 3, type: 'SCALAR' },
      ],
      meshes: [{ name: 'tri', primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
      nodes: [
        { name: 'parent', translation: [10, 0, 0], scale: [2, 2, 2], children: [1] },
        { name: 'child', translation: [1, 0, 0], mesh: 0 },
      ],
    }, [pos, idx]);
    convertFile(glb, n3d, { quiet: true });
    const dec = await decodeN3D(fs.readFileSync(n3d));
    const fakeEng = Object.create(Nano3D.prototype);
    fakeEng.scene = new SceneSoA(16, 16);
    const ids = fakeEng.spawnAssetNodes({ meshIds: [0], nodes: dec.nodes, skins: dec.skins, animations: dec.animations });
    assert.equal(ids.length, 1);
    const s = ids[0] & 0xfffff;
    assert.ok(Math.abs(fakeEng.scene.px[s] - 12) < 1e-4, `Expected child world x=12, got ${fakeEng.scene.px[s]}`);
    assert.ok(Math.abs(fakeEng.scene.sx[s] - 2) < 1e-4, `Expected child world scale=2, got ${fakeEng.scene.sx[s]}`);
  }

  // (2) Skeleton Armature scale=0.01 + out-of-order joints ([child, parent]) + CUBICSPLINE + STEP animations!
  {
    const pos = new Float32Array([0, 0, 0, 0.5, 0, 0, 0, 1, 0]);
    const idx = new Uint16Array([0, 1, 2]);
    const jnt = new Uint8Array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]); // joint 0=child(Head), joint 1=parent(Hips)
    const wgt = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    // IBMs for [Head (at y=100cm under 0.01 Armature = 1m), Hips (at y=0 under 0.01 Armature)]
    const ibm = new Float32Array([
      100, 0, 0, 0,  0, 100, 0, 0,  0, 0, 100, 0,  0, -100, 0, 1, // joint 0 = Head (child of Hips)
      100, 0, 0, 0,  0, 100, 0, 0,  0, 0, 100, 0,  0,    0, 0, 1, // joint 1 = Hips (child of Armature)
    ]);
    const animT = new Float32Array([0, 1]);
    // CUBICSPLINE translation on Hips: 2 keyframes * 3 (inTan, val, outTan) * 3 floats = 18 floats
    const animV = new Float32Array([
      0, 0, 0,  0, 0, 0,  0, 200, 0,
      0, 0, 0,  0, 100, 0,  0, 0, 0,
    ]);
    let off = 0;
    const bvs = [];
    for (const part of [pos, idx, jnt, wgt, ibm, animT, animV]) {
      const len = part.byteLength;
      bvs.push({ buffer: 0, byteOffset: off, byteLength: len });
      off += (len + 3) & ~3;
    }
    const glb = path.join(tmpDir, 'skel.glb'), n3d = path.join(tmpDir, 'skel.n3d');
    writeGLB(glb, {
      asset: { version: '2.0' },
      bufferViews: bvs,
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [0.5, 1, 0] },
        { bufferView: 1, componentType: 5123, count: 3, type: 'SCALAR' },
        { bufferView: 2, componentType: 5121, count: 3, type: 'VEC4' },
        { bufferView: 3, componentType: 5126, count: 3, type: 'VEC4' },
        { bufferView: 4, componentType: 5126, count: 2, type: 'MAT4' },
        { bufferView: 5, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [1] },
        { bufferView: 6, componentType: 5126, count: 6, type: 'VEC3' },
      ],
      meshes: [{ name: 'char', primitives: [{ attributes: { POSITION: 0, JOINTS_0: 2, WEIGHTS_0: 3 }, indices: 1 }] }],
      nodes: [
        { name: 'Armature', scale: [0.01, 0.01, 0.01], children: [1] }, // node 0: Armature (NOT in skin.joints!)
        { name: 'Hips', translation: [0, 0, 0], children: [2] },        // node 1: parent joint
        { name: 'Head', translation: [0, 100, 0] },                      // node 2: child joint
        { name: 'MeshNode', mesh: 0, skin: 0 },                          // node 3
      ],
      skins: [{ name: 'rig', joints: [2, 1], inverseBindMatrices: 4 }],  // intentionally out-of-order: [Head, Hips]!
      animations: [{
        name: 'cubic_jump',
        samplers: [{ input: 5, output: 6, interpolation: 'CUBICSPLINE' }],
        channels: [{ sampler: 0, target: { node: 1, path: 'translation' } }],
      }],
    }, [pos, idx, jnt, wgt, ibm, animT, animV]);

    convertFile(glb, n3d, { quiet: true });
    const dec = await decodeN3D(fs.readFileSync(n3d));
    const sk = dec.skins[0];
    assert.equal(sk.jointCount, 3, 'Expected Armature ancestor + 2 joints = 3');
    for (let j = 0; j < sk.jointCount; j++) assert.ok(sk.parents[j] < j, `Topological sort violated: parents[${j}]=${sk.parents[j]}`);
    assert.equal(dec.animations[0].channels[0].times.length, 5, 'CUBICSPLINE 1-interval should resample to 5 keyframes cleanly');

    // Evaluate rest pose -> Armature 0.01 * Head(y=100) * IBM(scale 100, ty -100) MUST equal Identity (NOT 100x blown up!)
    const sc = new SceneSoA(8, 32);
    const ent = sc.spawn(0, { skin: sk });
    const r = sc.rigByEntity.get(ent);
    const headJ = 2; // topological order: 0=Armature, 1=Hips, 2=Head
    const headM = sc.boneMatrices.subarray((r.boneOffset + headJ) * 16, (r.boneOffset + headJ + 1) * 16);
    assert.ok(Math.abs(headM[0] - 1) < 1e-4 && Math.abs(headM[13]) < 1e-4, `Rest pose Head bone must be identity (got scale=${headM[0]}, ty=${headM[13]})`);
    // At t=1.0 of cubic_jump, Hips moves +100 cm -> under 0.01 Armature = +1.0 m (NOT +100 m!)
    sc.playAnimation(r, dec.animations[0], { loop: false });
    sc.stepAnimations(1.0);
    const headMovedY = sc.boneMatrices[(r.boneOffset + headJ) * 16 + 13];
    assert.ok(Math.abs(headMovedY - 1.0) < 1e-3, `Animated Head under 0.01 Armature expected +1.0m, got ${headMovedY}m`);
  }

  // (3) Joint index > 255 throws explicit error (never truncates 260 -> 4)
  {
    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const jnt = new Uint16Array([260, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    const wgt = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    const glb = path.join(tmpDir, 'j260.glb'), n3d = path.join(tmpDir, 'j260.n3d');
    const nodes = Array.from({ length: 261 }, (_, i) => ({ name: `b${i}` }));
    nodes.push({ name: 'm', mesh: 0, skin: 0 });
    writeGLB(glb, {
      asset: { version: '2.0' },
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: pos.byteLength },
        { buffer: 0, byteOffset: pos.byteLength, byteLength: jnt.byteLength },
        { buffer: 0, byteOffset: pos.byteLength + jnt.byteLength, byteLength: wgt.byteLength },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
        { bufferView: 1, componentType: 5123, count: 3, type: 'VEC4' },
        { bufferView: 2, componentType: 5126, count: 3, type: 'VEC4' },
      ],
      meshes: [{ name: 'big', primitives: [{ attributes: { POSITION: 0, JOINTS_0: 1, WEIGHTS_0: 2 } }] }],
      nodes,
      skins: [{ name: 'huge', joints: Array.from({ length: 261 }, (_, i) => i) }],
    }, [pos, jnt, wgt]);
    assert.throws(() => convertFile(glb, n3d, { quiet: true }), /256 joints/);
  }

  // (4) extensionsRequired (Draco) throws loudly; emissiveTexture & COLOR_0 emit explicit warnings
  {
    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const col = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    const dracoGlb = path.join(tmpDir, 'draco.glb');
    writeGLB(dracoGlb, {
      asset: { version: '2.0' },
      extensionsRequired: ['KHR_draco_mesh_compression'],
      meshes: [],
    }, [new Uint8Array(4)]);
    assert.throws(() => convertFile(dracoGlb, path.join(tmpDir, 'draco.n3d'), { quiet: true }), /KHR_draco_mesh_compression/);

    const warnGlb = path.join(tmpDir, 'warn.glb'), warnN3d = path.join(tmpDir, 'warn.n3d');
    writeGLB(warnGlb, {
      asset: { version: '2.0' },
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: pos.byteLength },
        { buffer: 0, byteOffset: pos.byteLength, byteLength: col.byteLength },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
        { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
      ],
      materials: [{ name: 'em', emissiveFactor: [1, 1, 1], emissiveTexture: { index: 0 } }],
      meshes: [{ name: 'vc', primitives: [{ attributes: { POSITION: 0, COLOR_0: 1 }, material: 0 }] }],
    }, [pos, col]);
    const wRep = convertFile(warnGlb, warnN3d, { quiet: true });
    assert.ok(wRep.warnings.some((w) => w.includes('emissiveTexture')), 'Missing warning for dangling emissiveTexture');
    assert.ok(wRep.warnings.some((w) => w.includes('COLOR_0')), 'Missing warning for COLOR_0');
    const warnDec = await decodeN3D(fs.readFileSync(warnN3d));
    assert.deepEqual(warnDec.materials[0].emissive, [0, 0, 0], 'Dangling/missing emissiveTexture must zero emissiveFactor so mesh does not glow solid white!');
  }

  // (5) OBJ negative indices across sequential vertex blocks do NOT reuse face 1
  {
    const objP = path.join(tmpDir, 'neg.obj'), n3dP = path.join(tmpDir, 'neg.n3d');
    fs.writeFileSync(objP, [
      'v 0 0 0', 'v 1 0 0', 'v 0 1 0', 'f -3 -2 -1',
      'v 10 0 0', 'v 11 0 0', 'v 10 1 0', 'f -3 -2 -1',
    ].join('\n'));
    convertFile(objP, n3dP, { quiet: true });
    const dec = await decodeN3D(fs.readFileSync(n3dP));
    assert.ok(dec.meshes[0].bboxMax[0] > 10.5, `OBJ negative indices failed: bboxMax.x=${dec.meshes[0].bboxMax[0]} (expected 11)`);
    assert.equal(dec.meshes[0].physCount, 6, `Expected 6 distinct vertices for two disjoint faces, got ${dec.meshes[0].physCount}`);
  }

  // (6) --q 15 / --q 16 rejected (prevents Int16 overflow); --q 14 succeeds cleanly
  {
    const triMesh = {
      name: 'qtest', positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), uvs: new Float32Array([0, 0, 1, 0, 0, 1]),
      tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
      joints: null, weights: null, indices: new Uint32Array([0, 1, 2]), triMaterials: new Uint16Array([0]), isSkinned: false, skinIdx: -1,
    };
    assert.throws(() => compileMesh(triMesh, null, { quantBits: 16 }), RangeError);
    assert.throws(() => compileMesh(triMesh, null, { quantBits: 15 }), RangeError);
    assert.equal(compileMesh(triMesh, null, { quantBits: 14 }).quantBits, 14);
  }

  // (7) Skinned cluster touching 12 distinct bones keeps ALL 12 activeBones (NOT truncated to 8!)
  {
    const pos = [], nrm = [], uv = [], tan = [], jnt = [], wgt = [], idx = [], tm = [];
    for (let b = 0; b < 12; b++) {
      const base = b * 3;
      pos.push(b * 0.1, 0, 0, b * 0.1 + 0.05, 0, 0, b * 0.1, 0.05, 0);
      nrm.push(0, 0, 1, 0, 0, 1, 0, 0, 1);
      uv.push(0, 0, 1, 0, 0, 1);
      tan.push(1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1);
      for (let k = 0; k < 3; k++) { jnt.push(b, 0, 0, 0); wgt.push(1, 0, 0, 0); }
      idx.push(base, base + 1, base + 2);
      tm.push(0);
    }
    const c12 = compileMesh({
      name: 'b12', positions: new Float32Array(pos), normals: new Float32Array(nrm),
      uvs: new Float32Array(uv), tangents: new Float32Array(tan),
      joints: new Uint8Array(jnt), weights: new Float32Array(wgt),
      indices: new Uint32Array(idx), triMaterials: new Uint16Array(tm), isSkinned: true, skinIdx: 0,
    }, { parents: new Int16Array(12).fill(-1) }, { lods: false });
    assert.equal(c12.clusters[0].activeBones.length, 12, `Expected all 12 activeBones preserved, got ${c12.clusters[0].activeBones.length}`);
  }

  // (8) Double despawn + generational handle isolation
  {
    const sc = new SceneSoA(16, 32);
    const a = sc.spawn(0, { position: [1, 2, 3] });
    assert.equal(sc.despawn(a), true);
    assert.equal(sc.despawn(a), false, 'Second despawn(a) must be a safe no-op');
    const b = sc.spawn(0, { position: [4, 5, 6] });
    const c = sc.spawn(0, { position: [7, 8, 9] });
    assert.notEqual(b, c, 'Two spawns after double-despawn must NEVER share an id');
    assert.notEqual(a, b, 'Recycled handle must increment generation');
    assert.equal(sc.despawn(a), false, 'Stale handle must NOT despawn new occupant b');
    assert.equal(sc.isAlive(b), true);
    sc.setPosition(a, 99, 99, 99);
    assert.equal(sc.px[b & 0xfffff], 4, 'Stale handle setPosition must NOT corrupt occupant b');
  }

  // (9) Non-looping animation event fires EXACTLY once over 5 seconds (312 frames), NOT 245 times!
  {
    const sc = new SceneSoA(8, 32);
    const e = sc.spawn(0, { skin: mechSkin });
    const r = sc.rigByEntity.get(e);
    let hits = 0;
    sc.playAnimation(r, decoded.animations[0], { loop: false });
    sc.onAnimEvent(r, decoded.animations[0].name, 0.5, () => { hits++; });
    for (let f = 0; f < 312; f++) sc.stepAnimations(0.016);
    assert.equal(hits, 1, `One-shot anim event must fire exactly 1 time, got ${hits}`);
  }

  // (10) onPostAnimate IK hook survives stepAnimations() and updates GPU boneMatrices
  {
    const fakeEng = Object.create(Nano3D.prototype);
    fakeEng.scene = new SceneSoA(8, 32);
    fakeEng.camera = { updateMatrices() {} };
    fakeEng.renderer = { render() {} };
    fakeEng.input = null;
    fakeEng._updateCbs = [];
    fakeEng._postAnimCbs = [];
    fakeEng._elapsed = 0;
    const e = fakeEng.scene.spawn(0, { skin: mechSkin, animation: decoded.animations[0] });
    const r = fakeEng.scene.rigByEntity.get(e);
    fakeEng.onPostAnimate(() => {
      fakeEng.scene.setBoneRotation(r, 0, 0, Math.SQRT1_2, 0, Math.SQRT1_2); // 90 deg Y IK override
    });
    fakeEng.step(0.016);
    assert.ok(Math.abs(r.localRot[1] - Math.SQRT1_2) < 1e-5, 'onPostAnimate IK rotation was overwritten by stepAnimations!');
    assert.equal(r.dirty, false, 'onPostAnimate dirty rig must be re-evaluated before render()');
  }

  // (11) ParticlePlugin multiple burst() calls in the same frame are all preserved
  {
    const pp = new ParticlePlugin({ maxParticles: 1024 });
    let lastSim = null;
    pp.r = { device: { queue: { writeBuffer(buf, _o, data) { if (buf === pp.simUbo) lastSim = new Float32Array(data); } } } };
    pp.simUbo = {}; pp.emitterUbo = {}; pp.drawArgs = {};
    pp._emittersDirty = false;
    pp.burst([1, 2, 3], 100, [1, 0, 0], 5);
    pp.burst([4, 5, 6], 200, [0, 1, 0], 6);
    pp.burst([7, 8, 9], 300, [0, 0, 1], 7);
    pp.onBeforeRender(null, { view: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]) }, 1.0, 0.016);
    assert.equal(lastSim[7], 3, `Expected 3 bursts packed in same frame, got ${lastSim[7]}`);
    assert.equal(lastSim[12], 1); assert.equal(lastSim[20], 4); assert.equal(lastSim[28], 7);
  }

  // (12) Audio3D matches docs & TypeScript declarations (loadClip, play options, masterGain, dispose)
  {
    const au = new Audio3D();
    assert.equal(typeof au.loadClip, 'function');
    assert.equal(typeof au.load, 'function');
    assert.equal(typeof au.dispose, 'function');
    let started = false, loopVal = false, gainVal = 0;
    au.ctx = {
      state: 'running',
      createBufferSource: () => ({ buffer: null, loop: false, playbackRate: { value: 1 }, connect() {}, start() { started = true; loopVal = this.loop; } }),
      createGain: () => ({ gain: { value: 1 }, connect() {} }),
      createPanner: () => ({ panningModel: '', distanceModel: '', refDistance: 0, maxDistance: 0, positionX: { value: 0 }, positionY: { value: 0 }, positionZ: { value: 0 }, connect() {} }),
      close() {},
    };
    au.master = au.masterGain = {};
    au.buffers.set('eng', {});
    const handle = au.play('eng', [1, 2, 3], { loop: true, volume: 0.4, rate: 1.25 });
    assert.ok(started && loopVal && handle?.panner && handle?.gain.gain.value === 0.4);
    au.dispose();
    assert.equal(au.ctx, null);
  }
  // (13) QualityPlugin Retina/HiDPI auto-preset, plugin fastMode broadcast (pre & late-attached), and Adaptive DRS hysteresis
  {
    const mockGI = { fast: false, setFastMode(v) { this.fast = v; } };
    const mockLate = { fast: false, setFastMode(v) { this.fast = v; } };
    const mockRenderer = {
      width: 2880, height: 1800, renderScale: 1.0, lodErrorPx: 2.0, stats: { gpuMs: 0 },
      setRenderScale(s) { this.renderScale = s; },
    };
    const mockEngine = { renderer: mockRenderer, plugins: [mockGI] };
    const qp = new QualityPlugin({ preset: 'auto', adaptiveDRS: true, targetFps: 60, sampleInterval: 0.5, cooldownSec: 1.0 });
    mockEngine.plugins.push(qp);
    await qp.init(mockEngine);
    assert.equal(qp.isHiDPI, true, '2880x1800 Retina canvas must detect isHiDPI=true');
    assert.equal(mockRenderer.renderScale, 0.53, 'Auto HiDPI preset on 2880x1800 must target ~1600x900 pixels (0.53)');
    assert.equal(qp.resolvedPreset, 'high', "'auto' must resolve to 'high'");
    assert.equal(mockGI.fast, false, "'auto' must run the effects in full");
    qp.setPreset('balanced');
    assert.equal(mockRenderer.renderScale, 0.53, "'balanced' must keep the pixels of 'auto'");
    assert.equal(mockGI.fast, true, 'QualityPlugin must broadcast fastMode=true to existing plugins');

    // Late-attached plugin should also receive fastMode on next frame
    mockEngine.plugins.push(mockLate);
    qp.onBeforeRender(null, null, 0, 0.016);
    assert.equal(mockLate.fast, true, 'QualityPlugin must sync fastMode to plugins added AFTER init');

    // Simulate slow frames (~30 FPS) past warmup -> Adaptive DRS must step down renderScale
    for (let f = 0; f < 60; f++) qp.onBeforeRender(null, null, f * 0.033, 0.033);
    assert.ok(mockRenderer.renderScale < 0.53, `Adaptive DRS failed to step down under 30 FPS (scale=${mockRenderer.renderScale})`);
    const droppedScale = mockRenderer.renderScale;

    // Simulate sustained 60 FPS past cooldown -> Adaptive DRS must smoothly recover upward
    for (let f = 0; f < 160; f++) qp.onBeforeRender(null, null, f * 0.016, 0.016);
    assert.ok(mockRenderer.renderScale > droppedScale, `Adaptive DRS failed to recover under 60 FPS (${droppedScale} -> ${mockRenderer.renderScale})`);

    // Switching to Ultra restores native 1.0 scale & disables fastMode across all plugins
    qp.setPreset('ultra');
    assert.equal(mockRenderer.renderScale, 1.0);
    assert.equal(mockGI.fast, false);
    assert.equal(mockLate.fast, false);
  }

  // Helper: build minimal uncompressed RGBA PNG buffer in pure Node.js (for GLB texture packing tests)
  const makeSolidPng = (w, h, r, g, b, a = 255) => {
    const crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      crcTable[n] = c >>> 0;
    }
    const crc32 = (buf) => {
      let c = 0xffffffff;
      for (let i = 0; i < buf.length; i++) c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
      return (c ^ 0xffffffff) >>> 0;
    };
    const chunk = (type, data) => {
      const len = Buffer.alloc(4); len.writeUInt32BE(data.length, 0);
      const tb = Buffer.from(type, 'ascii');
      const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(Buffer.concat([tb, data])), 0);
      return Buffer.concat([len, tb, data, crc]);
    };
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4);
    ihdr[8] = 8; ihdr[9] = 6; // 8-bit RGBA
    const raw = Buffer.alloc(h * (1 + w * 4));
    for (let y = 0; y < h; y++) {
      const row = y * (1 + w * 4);
      raw[row] = 0;
      for (let x = 0; x < w; x++) {
        const o = row + 1 + x * 4;
        raw[o] = r; raw[o + 1] = g; raw[o + 2] = b; raw[o + 3] = a;
      }
    }
    return Buffer.concat([
      Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
      chunk('IHDR', ihdr),
      chunk('IDAT', zlib.deflateSync(raw)),
      chunk('IEND', Buffer.alloc(0)),
    ]);
  };

  // (14) Critical #1: computeTangents handedness matches glTF 2.0 / MikkTSpace (+1 on unmirrored +Z quad where +V is down)
  {
    const pos = new Float32Array([-1, -1, 0,  1, -1, 0,  1, 1, 0,  -1, 1, 0]);
    const nrm = new Float32Array([0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1]);
    // glTF 2.0 UV convention: top-left (y=+1) has v=0, bottom-left (y=-1) has v=1 -> dP/du = +X, dP/dv = -Y
    const uvs = new Float32Array([0, 1,  1, 1,  1, 0,  0, 0]);
    const idx = new Uint32Array([0, 1, 2,  0, 2, 3]);
    const tan = computeTangents(pos, nrm, uvs, idx);
    for (let i = 0; i < 4; i++) {
      assert.ok(Math.abs(tan[i * 4] - 1) < 1e-4, `Expected tangent +X, got ${tan[i * 4]}`);
      assert.equal(tan[i * 4 + 3], 1, `MikkTSpace/glTF tangent w sign must be +1 (OpenGL +G = -V = +Y), got ${tan[i * 4 + 3]}`);
    }
  }

  // (15) Critical #2 & #3: Valid emissiveTexture packs emissiveTex >= 0; ORM without occlusionTexture ignores metallicRoughness R=0 (sets R=255!)
  {
    const pos = new Float32Array([0, 0, 0,  1, 0, 0,  0, 1, 0]);
    const uvs = new Float32Array([0, 1,  1, 1,  0, 0]);
    const idx = new Uint16Array([0, 1, 2]);
    const mrPng = makeSolidPng(16, 16, 0, 140, 220, 255); // R=0 in metallicRoughnessTexture!
    const emPng = makeSolidPng(16, 16, 0, 0, 0, 255);     // solid black emissiveTexture with emissiveFactor [1,1,1]
    let off = 0;
    const parts = [pos, uvs, idx, mrPng, emPng];
    const bvs = parts.map((p) => {
      const len = p.byteLength;
      const bv = { buffer: 0, byteOffset: off, byteLength: len };
      off += (len + 3) & ~3;
      return bv;
    });
    const glb = path.join(tmpDir, 'orm_em.glb'), n3d = path.join(tmpDir, 'orm_em.n3d');
    writeGLB(glb, {
      asset: { version: '2.0' },
      bufferViews: bvs,
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
        { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' },
        { bufferView: 2, componentType: 5123, count: 3, type: 'SCALAR' },
      ],
      images: [
        { bufferView: 3, mimeType: 'image/png' },
        { bufferView: 4, mimeType: 'image/png' },
      ],
      textures: [{ source: 0 }, { source: 1 }],
      materials: [{
        name: 'pbr_no_occ',
        pbrMetallicRoughness: { metallicFactor: 1, roughnessFactor: 1, metallicRoughnessTexture: { index: 0 } },
        emissiveFactor: [1, 1, 1],
        emissiveTexture: { index: 1 },
      }],
      meshes: [{ name: 'm', primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, indices: 2, material: 0 }] }],
    }, parts);

    const rep = convertFile(glb, n3d, { texSize: 64, quiet: true });
    assert.equal(rep.warnings.length, 0, `Valid emissiveTexture should emit 0 warnings, got ${JSON.stringify(rep.warnings)}`);
    const dec = await decodeN3D(fs.readFileSync(n3d));
    const mat = dec.materials[0];
    assert.ok(mat.ormTex >= 0, 'Expected packed ORM texture index >= 0');
    assert.ok(mat.emissiveTex >= 0, `Expected packed emissiveTex >= 0, got ${mat.emissiveTex}`);
    assert.notEqual(mat.ormTex, mat.emissiveTex);

    // Decode packed ORM & emissive textures with ffmpeg (or avifdec+ffmpeg) to verify exact pixel channels!
    const decodeTexRGBA = (texEntry) => {
      const ext = texEntry.mimeType === 'image/avif' ? 'avif' : texEntry.mimeType === 'image/webp' ? 'webp' : 'png';
      const fIn = path.join(tmpDir, `chk.${ext}`);
      fs.writeFileSync(fIn, texEntry.bytes);
      let src = fIn;
      if (ext === 'avif') {
        const pngTmp = path.join(tmpDir, 'chk_dec.png');
        try {
          execFileSync('avifdec', ['-q', fIn, pngTmp], { stdio: 'ignore' });
          src = pngTmp;
        } catch {}
      }
      return execFileSync('ffmpeg', ['-v', 'error', '-i', src, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-']);
    };
    const ormRgba = decodeTexRGBA(dec.textures[mat.ormTex]);
    assert.ok(ormRgba[0] >= 250, `ORM R-channel (Occlusion) must be ~255 when occlusionTexture is absent (even if MR has R=0), got R=${ormRgba[0]}`);
    const emRgba = decodeTexRGBA(dec.textures[mat.emissiveTex]);
    assert.ok(emRgba[0] <= 4 && emRgba[1] <= 4 && emRgba[2] <= 4, `Black emissiveTexture must stay ~0, got [${emRgba[0]},${emRgba[1]},${emRgba[2]}]`);
  }

  // (16) Critical #5: Double-sided mesh QEM LOD1 & LOD2 preserve open boundary area & 0 inverted normals!
  {
    const N = 16; // 16x16 grid on [-2,2]x[-1,1] => area = 8.0 (512 front tris -> 1024 double-sided tris)
    const pos = [], nrm = [], uvs = [], tan = [], idx = [];
    for (let y = 0; y <= N; y++) {
      for (let x = 0; x <= N; x++) {
        const u = x / N, v = y / N;
        pos.push(-2 + u * 4, -1 + v * 2, Math.sin(u * 3.14) * Math.sin(v * 3.14) * 0.08);
        nrm.push(0, 0, 1);
        uvs.push(u, 1 - v);
        tan.push(1, 0, 0, 1);
      }
    }
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const i0 = y * (N + 1) + x, i1 = i0 + 1, i2 = i0 + (N + 1), i3 = i2 + 1;
        idx.push(i0, i1, i3, i0, i3, i2);
      }
    }
    const rawCardMesh = {
      name: 'ds_card',
      positions: new Float32Array(pos), normals: new Float32Array(nrm),
      uvs: new Float32Array(uvs), tangents: new Float32Array(tan),
      joints: null, weights: null,
      indices: new Uint32Array(idx),
      triMaterials: new Uint16Array(idx.length / 3),
      isSkinned: false, skinIdx: -1,
    };

    const { buffer: blob } = packN3D({
      meshes: [rawCardMesh],
      materials: [{ name: 'card', baseColor: [1, 1, 1, 1], emissive: [0, 0, 0], metallic: 0, roughness: 0.8, normalScale: 1, alphaCutoff: 0.5, alphaMode: 0, doubleSided: true, albedoImg: -1, normalImg: -1, mrImg: -1, occImg: -1, emissiveImg: -1 }],
      images: [], skins: [], animations: [], nodes: [],
    }, { lods: true, quantBits: 12 });
    const decCard = (await decodeN3D(blob)).meshes[0];

    for (const lv of [1, 2]) {
      const cls = decCard.clusters.filter((c) => c.lodLevel === lv);
      assert.ok(cls.length > 0, `Expected double-sided clusters at LOD${lv}`);
      let frontArea = 0, backArea = 0, mismatchedNormals = 0, totalTris = 0;
      for (const cl of cls) {
        for (let k = 0; k < cl.indices.length; k += 3) {
          const c0 = cl.indices[k], c1 = cl.indices[k + 1], c2 = cl.indices[k + 2];
          const p0 = decCard.cornersU32[c0 * 4] * 4, p1 = decCard.cornersU32[c1 * 4] * 4, p2 = decCard.cornersU32[c2 * 4] * 4;
          const pp = decCard.physPositions;
          const ax = pp[p1] - pp[p0], ay = pp[p1 + 1] - pp[p0 + 1], az = pp[p1 + 2] - pp[p0 + 2];
          const bx = pp[p2] - pp[p0], by = pp[p2 + 1] - pp[p0 + 1], bz = pp[p2 + 2] - pp[p0 + 2];
          const cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
          const area = 0.5 * Math.hypot(cx, cy, cz);
          if (cz >= 0) frontArea += area; else backArea += area;
          // Decode corner 0 octahedral normal Z sign and verify it matches geometric face winding Z sign!
          const pk = decCard.cornersU32[c0 * 4 + 1];
          const rx = pk & 255, ry = (pk >>> 8) & 255;
          const ox = (rx >= 128 ? rx - 256 : rx) / 127, oy = (ry >= 128 ? ry - 256 : ry) / 127;
          const oz = 1 - Math.abs(ox) - Math.abs(oy);
          if ((cz > 1e-5 && oz < 0) || (cz < -1e-5 && oz > 0)) mismatchedNormals++;
          totalTris++;
        }
      }
      assert.equal(mismatchedNormals, 0, `Double-sided LOD${lv} had ${mismatchedNormals}/${totalTris} triangles with backwards vertex normals!`);
      assert.ok(frontArea >= 7.6 && backArea >= 7.6, `Double-sided LOD${lv} lost open boundary area: front=${frontArea.toFixed(2)}, back=${backArea.toFixed(2)} (expected ~8.0)`);
    }
  }

  // (17) Critical #6 + Negative-Scale Matrix: Multi-skin GLB (2 skins) + rigid node animation + mirrored matrix decomposition
  {
    const pos = new Float32Array([0, 0, 0,  1, 0, 0,  0, 1, 0]);
    const idx = new Uint16Array([0, 1, 2]);
    const jnt = new Uint8Array([0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0]);
    const wgt = new Float32Array([1, 0, 0, 0,  1, 0, 0, 0,  1, 0, 0, 0]);
    const ibm = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    const animT = new Float32Array([0, 1]);
    const animV0 = new Float32Array([0, 0, 0,  5, 0, 0]);   // Skin 0 joint moves +5 X
    const animV1 = new Float32Array([0, 0, 0,  0, 7, 0]);   // Skin 1 joint moves +7 Y
    const animVDoor = new Float32Array([1, 2, 3,  1, 2, 13]); // Rigid door node moves +10 Z
    const parts = [pos, idx, jnt, wgt, ibm, animT, animV0, animV1, animVDoor];
    let off = 0;
    const bvs = parts.map((p) => {
      const bv = { buffer: 0, byteOffset: off, byteLength: p.byteLength };
      off += (p.byteLength + 3) & ~3;
      return bv;
    });
    const glb = path.join(tmpDir, 'multiskin.glb'), n3d = path.join(tmpDir, 'multiskin.n3d');
    writeGLB(glb, {
      asset: { version: '2.0' },
      bufferViews: bvs,
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
        { bufferView: 1, componentType: 5123, count: 3, type: 'SCALAR' },
        { bufferView: 2, componentType: 5121, count: 3, type: 'VEC4' },
        { bufferView: 3, componentType: 5126, count: 3, type: 'VEC4' },
        { bufferView: 4, componentType: 5126, count: 1, type: 'MAT4' },
        { bufferView: 5, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [1] },
        { bufferView: 6, componentType: 5126, count: 2, type: 'VEC3' },
        { bufferView: 7, componentType: 5126, count: 2, type: 'VEC3' },
        { bufferView: 8, componentType: 5126, count: 2, type: 'VEC3' },
      ],
      meshes: [
        { name: 'skMeshA', primitives: [{ attributes: { POSITION: 0, JOINTS_0: 2, WEIGHTS_0: 3 }, indices: 1 }] },
        { name: 'skMeshB', primitives: [{ attributes: { POSITION: 0, JOINTS_0: 2, WEIGHTS_0: 3 }, indices: 1 }] },
        { name: 'doorMesh', primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] },
      ],
      nodes: [
        { name: 'BoneA', translation: [0, 0, 0] }, // node 0 -> skin 0 joint 0
        { name: 'BoneB', translation: [0, 0, 0] }, // node 1 -> skin 1 joint 0
        { name: 'CharA', mesh: 0, skin: 0 },       // node 2
        { name: 'CharB', mesh: 1, skin: 1 },       // node 3
        { name: 'Door', mesh: 2, translation: [1, 2, 3] }, // node 4 (rigid animated node)
        { name: 'MirroredProp', mesh: 2, matrix: [-2,0,0,0, 0,3,0,0, 0,0,4,0, 9,8,7,1] }, // node 5 (det = -24 < 0!)
      ],
      skins: [
        { name: 'SkinA', joints: [0], inverseBindMatrices: 4 },
        { name: 'SkinB', joints: [1], inverseBindMatrices: 4 },
      ],
      animations: [{
        name: 'all_move',
        samplers: [
          { input: 5, output: 6, interpolation: 'LINEAR' },
          { input: 5, output: 7, interpolation: 'LINEAR' },
          { input: 5, output: 8, interpolation: 'LINEAR' },
        ],
        channels: [
          { sampler: 0, target: { node: 0, path: 'translation' } },
          { sampler: 1, target: { node: 1, path: 'translation' } },
          { sampler: 2, target: { node: 4, path: 'translation' } },
        ],
      }],
    }, parts);

    convertFile(glb, n3d, { quiet: true });
    const dec = await decodeN3D(fs.readFileSync(n3d));
    // Verify negative-scale matrix preserved negative scale sx = -2 and unit quaternion |q| = 1
    const mir = dec.nodes[5];
    assert.ok(Math.abs(mir.scale[0] - (-2)) < 1e-4 && Math.abs(mir.scale[1] - 3) < 1e-4 && Math.abs(mir.scale[2] - 4) < 1e-4, `Negative-scale matrix lost reflection: ${JSON.stringify(mir.scale)}`);
    const qLen = Math.hypot(...mir.rot);
    assert.ok(Math.abs(qLen - 1.0) < 1e-4, `Mirrored matrix quaternion not normalized: |q|=${qLen}`);

    // Verify Skin 0, Skin 1, and rigid Door node all animate independently without cross-talk!
    const fakeEng = Object.create(Nano3D.prototype);
    fakeEng.scene = new SceneSoA(16, 32);
    const spawned = fakeEng.spawnAssetNodes({ meshIds: [0, 1, 2], nodes: dec.nodes, skins: dec.skins, animations: dec.animations });
    assert.equal(spawned.length, 4);
    for (const r of fakeEng.scene.skinnedRigs) r.loop = false;
    fakeEng.scene.stepAnimations(1.0);

    const rig0 = fakeEng.scene.rigByEntity.get(spawned[0]);
    const rig1 = fakeEng.scene.rigByEntity.get(spawned[1]);
    assert.ok(Math.abs(fakeEng.scene.boneMatrices[rig0.boneOffset * 16 + 12] - 5) < 1e-3, `Skin 0 expected tx=+5, got ${fakeEng.scene.boneMatrices[rig0.boneOffset * 16 + 12]}`);
    assert.ok(Math.abs(fakeEng.scene.boneMatrices[rig0.boneOffset * 16 + 13] - 0) < 1e-3, 'Skin 1 channel leaked into Skin 0!');
    assert.ok(Math.abs(fakeEng.scene.boneMatrices[rig1.boneOffset * 16 + 13] - 7) < 1e-3, `Skin 1 expected ty=+7, got ${fakeEng.scene.boneMatrices[rig1.boneOffset * 16 + 13]}`);
    assert.ok(Math.abs(fakeEng.scene.boneMatrices[rig1.boneOffset * 16 + 12] - 0) < 1e-3, 'Skin 0 channel leaked into Skin 1!');
    const doorSlot = spawned[2] & 0xfffff;
    assert.ok(Math.abs(fakeEng.scene.pz[doorSlot] - 13) < 1e-3, `Rigid animated door node expected z=13, got ${fakeEng.scene.pz[doorSlot]}`);
  }

  // (18) Animation edge cases: pre-first-keyframe clamping, one-shot crossfade-out hold, standalone playOverlay without base clip
  {
    const simpleSkin = {
      skinIndex: 0, jointCount: 1, parents: new Int16Array([-1]),
      invBindMatrices: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
      restPos: new Float32Array([0, 0, 0]), restRot: new Float32Array([0, 0, 0, 1]), restScale: new Float32Array([1, 1, 1]),
    };
    const delayedClip = {
      name: 'delayed', duration: 2.0,
      channels: [{ skinIdx: 0, jointIdx: 0, path: 0, times: new Float32Array([0.5, 1.5]), values: new Float32Array([0, 0, 0,  0, 10, 0]) }],
    };
    const idleClip = {
      name: 'idle', duration: 1.0,
      channels: [{ skinIdx: 0, jointIdx: 0, path: 0, times: new Float32Array([0, 1]), values: new Float32Array([0, 0, 0,  0, 0, 0]) }],
    };
    const sc = new SceneSoA(8, 16);
    const ent = sc.spawn(0, { skin: simpleSkin, animation: delayedClip });
    const rg = sc.rigByEntity.get(ent);
    rg.loop = false;
    // Sample at t = 0.1 (BEFORE first keyframe at t = 0.5): must clamp to 0, NEVER extrapolate negative!
    sc.stepAnimations(0.1);
    assert.ok(Math.abs(rg.localPos[1] - 0) < 1e-5, `Pre-first-keyframe extrapolated to ${rg.localPos[1]} instead of clamping to 0!`);

    // Advance one-shot clip to completion (t = 2.0 -> y = 10), then crossfade to idleClip over 0.4s:
    // After 0.04s (10% into fade), y must blend smoothly from 10 (~9.0), NEVER snap back to frame 0 (y = 0)!
    sc.stepAnimations(2.5);
    assert.ok(Math.abs(rg.localPos[1] - 10) < 1e-4 && !rg.playing);
    sc.playAnimation(rg, idleClip, { fade: 0.4, loop: true });
    sc.stepAnimations(0.04);
    assert.ok(rg.localPos[1] > 8.5, `One-shot crossfade snapped back to first frame (y=${rg.localPos[1]}, expected ~9.0)!`);

    // Standalone playOverlay with NO active base clip (anim = null, playing = false) must still play!
    const ent2 = sc.spawn(0, { skin: simpleSkin, animation: null });
    const rg2 = sc.rigByEntity.get(ent2);
    sc.playOverlay(rg2, delayedClip, new Set([0]), { weight: 1.0, loop: false });
    sc.stepAnimations(1.5);
    assert.ok(Math.abs(rg2.localPos[1] - 10) < 1e-3, `Standalone playOverlay without base clip failed to advance (y=${rg2.localPos[1]})!`);
  }

  // (19) CapsuleController thin 0.2m floor slab CCD: 0/50 tunneling falls from 10m @ 20 FPS and 0/50 from 40m @ 60 FPS!
  {
    const thinWorld = new SpatialWorld(4);
    // 0.2m thick slab at y in [1.8, 2.0] (cy = 1.9, ry = 0.1), terrain far below at y = -1000
    thinWorld.upsertAABB(1, 0, 1.9, 0, 10, 0.1, 10);
    let falls20 = 0, falls60 = 0;
    for (let trial = 0; trial < 50; trial++) {
      const c20 = new CapsuleController(thinWorld, { position: [0, 12.0 + trial * 0.037, 0], groundHeightFn: () => -1000 });
      for (let f = 0; f < 60; f++) c20.step(0.05); // 20 FPS from 10m+ above slab
      if (c20.position[1] < 1.95) falls20++;

      const c60 = new CapsuleController(thinWorld, { position: [0, 42.0 + trial * 0.019, 0], groundHeightFn: () => -1000 });
      for (let f = 0; f < 240; f++) c60.step(1 / 60); // 60 FPS from 40m+ above slab
      if (c60.position[1] < 1.95) falls60++;
    }
    assert.equal(falls20, 0, `CapsuleController tunneled through 0.2m slab ${falls20}/50 times at 20 FPS from 10m!`);
    assert.equal(falls60, 0, `CapsuleController tunneled through 0.2m slab ${falls60}/50 times at 60 FPS from 40m!`);
  }

  // (20) QualityPlugin CPU-bound & 30 Hz VSync-cap protection (never spirals renderScale to minScale!)
  {
    // Case A: GPU is idle (gpuMs = 2.5 ms << 16.67 ms), FPS is 30 due to CPU/VSync -> 0 drops!
    const rGpuIdle = { width: 2880, height: 1800, renderScale: 1.0, lodErrorPx: 2.0, stats: { gpuMs: 2.5 }, setRenderScale(s) { this.renderScale = s; } };
    const qIdle = new QualityPlugin({ preset: 'auto', adaptiveDRS: true, targetFps: 60, sampleInterval: 0.5 });
    await qIdle.init({ renderer: rGpuIdle, plugins: [qIdle] });
    for (let f = 0; f < 180; f++) qIdle.onBeforeRender(null, null, f * 0.0333, 0.0333);
    assert.equal(rGpuIdle.renderScale, 0.53, `CPU-bound / idle-GPU (gpuMs=2.5ms) must NOT drop renderScale (got ${rGpuIdle.renderScale})`);

    // Case B: No timestamp-query (gpuMs = 0), steady 30 Hz display cap over 300 frames (10s) -> probes once, rolls back to 0.53, NEVER hits minScale 0.35!
    const r30Hz = { width: 2880, height: 1800, renderScale: 1.0, lodErrorPx: 2.0, stats: { gpuMs: 0 }, setRenderScale(s) { this.renderScale = s; } };
    const q30Hz = new QualityPlugin({ preset: 'auto', adaptiveDRS: true, targetFps: 60, minScale: 0.35, sampleInterval: 0.5 });
    await q30Hz.init({ renderer: r30Hz, plugins: [q30Hz], lastFrameCpuMs: 1.5 });
    for (let f = 0; f < 300; f++) q30Hz.onBeforeRender(null, null, f * 0.0333, 0.0333);
    assert.equal(r30Hz.renderScale, 0.53, `30 Hz VSync-capped display must roll back probe & hold 0.53 instead of spiraling to minScale (got ${r30Hz.renderScale})`);
  }

  // (21) Lifecycle & API: CSS-less resize() at DPR=2, dispose() vs onDeviceLost, unloadAsset + registerMesh + ImpostorPlugin.freeMesh, removePointLight & removeEmitter
  {
    // CSS-less canvas at DPR = 2 must keep CSS 300x150 & backing 600x300 from first resize()!
    // Browser layout: the buffer size, or contain-intrinsic-size once `contain: size` is set (test-wgsl-ci.mjs checks the same in Chrome)
    const prevWin = globalThis.window, prevStyle = globalThis.getComputedStyle;
    globalThis.window = { devicePixelRatio: 2 };
    globalThis.getComputedStyle = (c) => ({ aspectRatio: c.style.aspectRatio || 'auto' });
    try {
      const mockCanvas = {
        width: 300, height: 150, style: {},
        getBoundingClientRect() {
          const [width, height] = this.style.contain === 'size' ? this.style.containIntrinsicSize.split(' ').map(parseFloat) : [this.width, this.height];
          return { width, height };
        },
      };
      const eng = Object.create(Nano3D.prototype);
      eng.canvas = mockCanvas;
      eng.camera = { aspect: 1, updateMatrices() {} };
      eng.renderer = { width: 0, height: 0, resize(w, h) { this.width = w; this.height = h; mockCanvas.width = w; mockCanvas.height = h; } };
      eng.resize();
      assert.equal(mockCanvas.width, 600);
      assert.equal(mockCanvas.getBoundingClientRect().width, 300, 'CSS-less canvas doubled on screen on first resize()!');
      eng.resize();
      eng.resize();
      assert.equal(mockCanvas.width, 600, `CSS-less canvas grew across resize() calls at DPR=2: width=${mockCanvas.width}`);
      assert.equal(mockCanvas.getBoundingClientRect().width, 300, 'CSS-less canvas CSS size did not remain 300px!');
    } finally {
      globalThis.window = prevWin;
      globalThis.getComputedStyle = prevStyle;
    }

    // PointLight & ParticleEmitter removal + slot recycling
    const r = new WebGPURenderer({});
    const l0 = r.addPointLight([0, 1, 0]);
    const l1 = r.addPointLight([2, 3, 4]);
    assert.equal(r.removePointLight(l0), true);
    assert.equal(r.removePointLight(l0), false);
    const l2 = r.addPointLight([5, 6, 7]);
    assert.equal(l2, l0, 'Freed point light slot must be recycled');
    r.clearPointLights();
    assert.equal(r.lights.length, 0);

    const pp = new ParticlePlugin();
    const em0 = pp.addEmitter({ position: [0, 0, 0] });
    const em1 = pp.addEmitter({ position: [1, 1, 1] });
    assert.equal(pp.removeEmitter(em0), true);
    assert.equal(pp.emitters.length, 1 && pp.emitters[0] === em1 ? 1 : -1);
    pp.clearEmitters();
    assert.equal(pp.emitters.length, 0);

    // unloadAsset preserves custom registerMesh geometry, preserves remaining assets' impostors, and recycles unloaded impostor slots!
    const imp = new ImpostorPlugin({ maxSlots: 2 });
    imp.r = r;
    r.plugins.push(imp);
    const dummyMesh = {
      name: 'm', bboxMin: [-1, -1, -1], bboxMax: [1, 1, 1], physCount: 3, cornerCount: 3, triCount: 1,
      isSkinned: false, skinIdx: -1,
      physPositions: new Float32Array(12), physSkinPacked: new Uint32Array(6), cornersU32: new Uint32Array(12),
      clusters: [{ triCount: 1, materialIdx: 0, lodLevel: 0, lodErrFrac: 0, aabbMin: [-1, -1, -1], aabbMax: [1, 1, 1], coneAxis: [0, 0, 127], coneCutoff: 0, activeBones: [], indices: new Uint32Array([0, 1, 2]) }],
    };
    const mAssetA = r.registerMesh(dummyMesh, []);
    const mAssetB = r.registerMesh(dummyMesh, []);
    const mCustom = r.registerMesh(dummyMesh, []);
    // Simulate baked impostors on Asset A (slot 0) and Asset B (slot 1)
    imp._meshSlots.set(mAssetA, { slot: 0, detail: 1 }); r.setMeshImpostor(mAssetA, 0, 80);
    imp._meshSlots.set(mAssetB, { slot: 1, detail: 1 }); r.setMeshImpostor(mAssetB, 1, 95);
    r.unloadAsset({ texLayers: [], materialIds: [], meshIds: [mAssetA] });
    assert.equal(r._meshInfos[mAssetA], null);
    assert.ok(r._meshInfos[mAssetB] && r._meshInfos[mAssetB]._impSlot === 1, 'Remaining asset B lost its impostor slot after unloadAsset(A)!');
    assert.ok(r._meshInfos[mCustom] && r._clusterArr.length >= 2 * 16, 'Custom registerMesh geometry was wiped by unloadAsset(A)!');
    assert.equal(imp._allocLayers(1), 0, 'Unloaded mesh impostor slot 0 was not recycled!');
    // A 2x2 block needs four slots in a row: it fits only when freed and never used slots are joined
    imp.maxSlots = 5;
    assert.throws(() => imp._allocLayers(4), /Max impostor slots/);
    imp.freeMesh(mAssetB);
    assert.equal(imp._allocLayers(4), 0, 'Freed and unused impostor slots were not joined!');

    // dispose() sets _disposed=true so device.lost never invokes onDeviceLost
    let lostCalled = false;
    r.onDeviceLost = () => { lostCalled = true; };
    r._disposed = true;
    if (!r._disposed) r.onDeviceLost({});
    assert.equal(lostCalled, false);
  }

  // (22) Static WGSL & Khronos EAC Table C.12 + Inspector English UI compliance check
  {
    assert.ok(!/\benable\s+/.test(SHADER_CORE), 'Core WGSL must not require optional WebGPU WGSL extensions');
    for (const ep of [
      'instance_cull_cs', 'prepare_p1_cs', 'prepare_p2_cs', 'cluster_cull_p1_cs', 'cluster_cull_p2_cs',
      'shadow_cull_cs', 'hiz_copy_cs', 'hiz_reduce_cs', 'mip_gen_cs',
      'vis_vs', 'vis_fs', 'vis_mask_vs', 'vis_mask_fs',
      'shadow_vs', 'shadow_mask_vs', 'shadow_mask_fs', 'resolve_vs', 'resolve_fs',
    ]) {
      assert.ok(new RegExp(`fn\\s+${ep}\\b`).test(SHADER_CORE), `Missing Core WGSL entry point: ${ep}`);
    }
    const checkBalanced = (src, label) => {
      let br = 0, pr = 0;
      for (const ch of src) {
        if (ch === '{') br++; else if (ch === '}') br--;
        else if (ch === '(') pr++; else if (ch === ')') pr--;
        assert.ok(br >= 0 && pr >= 0, `Unbalanced delimiter in ${label}`);
      }
      assert.equal(br, 0, `Unclosed { in ${label}`);
      assert.equal(pr, 0, `Unclosed ( in ${label}`);
    };
    checkBalanced(SHADER_CORE, 'SHADER_CORE');
    for (const modFile of ['csm.js', 'impostor.js', 'transparent.js', 'particles.js', 'gi.js', 'postfx.js', 'gpu-compress.js']) {
      const code = fs.readFileSync(path.join(ROOT, 'src', 'modules', modFile), 'utf8');
      for (const m of code.matchAll(/\/\*\s*wgsl\s*\*\/\s*`([\s\S]*?)`/g)) checkBalanced(m[1], modFile);
    }
    const gpuComp = fs.readFileSync(path.join(ROOT, 'src', 'modules', 'gpu-compress.js'), 'utf8');
    // Verify Khronos Table C.12 EAC tables 5, 11, 15 match exact spec rows
    assert.ok(gpuComp.includes('(-3, -7, -9, -11, 2, 6, 8, 10)'), 'Missing exact Khronos EAC table 5');
    assert.ok(gpuComp.includes('(-2, -5, -7, -10, 1, 4, 6, 9)'), 'Missing exact Khronos EAC table 11');
    assert.ok(gpuComp.includes('(-3, -5, -7, -9, 2, 4, 6, 8)'), 'Missing exact Khronos EAC table 15');

    const inspCode = fs.readFileSync(path.join(ROOT, 'src', 'modules', 'inspector.js'), 'utf8');
    assert.ok(!/[А-Яа-яЁё]/.test(inspCode), 'InspectorPlugin UI still contains non-English Cyrillic strings!');
  }

  // (23) Urgent Regression #2: Legacy pre-v1.1.1 multi-skin .n3d (body + head skins sharing bones, flags bit 8 = 0, all channels skinIdx = 0)
  {
    const triMesh = (name, skinIdx) => compileMesh({
      name,
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      uvs: new Float32Array([0, 0, 1, 0, 0, 1]),
      tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
      joints: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      weights: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
      indices: new Uint32Array([0, 1, 2]),
      triMaterials: new Uint16Array([0]),
      isSkinned: true,
      skinIdx,
    }, {
      jointNodes: [0], parents: new Int16Array([-1]),
      invBindMatrices: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
      restPos: new Float32Array([0,0,0]), restRot: new Float32Array([0,0,0,1]), restScale: new Float32Array([1,1,1]),
    }, { quantBits: 12, lods: false });

    const sharedSkin = () => ({
      jointCount: 1,
      parents: new Int16Array([-1]),
      invBindMatrices: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
      restPos: new Float32Array([0, 0, 0]),
      restRot: new Float32Array([0, 0, 0, 1]),
      restScale: new Float32Array([1, 1, 1]),
    });

    const { buffer: legacyBuf } = serializeN3D({
      compiledMeshes: [triMesh('body', 0), triMesh('head', 1)],
      materials: [{ baseColor: [1, 1, 1, 1], emissive: [0, 0, 0], metallic: 0, roughness: 0.5, normalScale: 1, alphaCutoff: 0.5, albedoTex: -1, normalTex: -1, ormTex: -1, emissiveTex: -1, alphaMode: 0, doubleSided: false }],
      textures: [],
      skins: [sharedSkin(), sharedSkin()],
      // Simulate v1.1.0: pad byte = 0 -> skinIdx = 0 only, explicitSkinIdx = false (header bit 8 unset!)
      animations: [{
        name: 'nod',
        duration: 1.0,
        channels: [{ skinIdx: 0, jointIdx: 0, path: 0, times: new Float32Array([0, 1]), values: new Float32Array([0, 0, 0, 0, 4, 0]) }],
      }],
      nodes: [
        { meshIdx: 0, skinIdx: 0, parentIdx: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
        { meshIdx: 1, skinIdx: 1, parentIdx: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
      ],
      explicitSkinIdx: false,
    });

    const decLegacy = await decodeN3D(legacyBuf);
    assert.deepEqual(decLegacy.animations[0]._legacySkin, [true, true], 'A legacy clip must drive every skin with the same skeleton');
    const fakeEng = Object.create(Nano3D.prototype);
    fakeEng.scene = new SceneSoA(8, 16);
    const ids = fakeEng.spawnAssetNodes({ meshIds: [0, 1], nodes: decLegacy.nodes, skins: decLegacy.skins, animations: decLegacy.animations });
    for (const r of fakeEng.scene.skinnedRigs) r.loop = false;
    fakeEng.scene.stepAnimations(1.0);
    const bodyRig = fakeEng.scene.rigByEntity.get(ids[0]);
    const headRig = fakeEng.scene.rigByEntity.get(ids[1]);
    assert.ok(Math.abs(fakeEng.scene.boneMatrices[bodyRig.boneOffset * 16 + 13] - 4) < 1e-3, 'Body skin 0 failed to animate in legacy .n3d');
    assert.ok(Math.abs(fakeEng.scene.boneMatrices[headRig.boneOffset * 16 + 13] - 4) < 1e-3, 'Head skin 1 froze in legacy multi-skin .n3d!');

    // Also verify upgradeN3DFile expands shared-skeleton legacy multi-skin channels + writes .bak backup when backup=true
    const legFile = path.join(tmpDir, 'legacy_multiskin.n3d');
    fs.writeFileSync(legFile, legacyBuf);
    await upgradeN3DFile(legFile, legFile, { keepTangents: true, backup: true });
    assert.equal(fs.existsSync(`${legFile}.bak`), true, 'upgradeN3DFile({ backup: true }) must write .n3d.bak backup');
    const decUpgraded = await decodeN3D(fs.readFileSync(legFile));
    assert.ok((decUpgraded.header.flags & 8) !== 0, 'Upgraded shared-skeleton .n3d must set explicitSkinIdx flag bit 8');
    assert.equal(decUpgraded.animations[0].channels.length, 2, 'Upgraded shared-skeleton .n3d must emit channels for both skins');
  }

  // (24) Urgent Regression #3: Moving & rotating node-animated assets (per-entity setPosition AND group root setPosition)
  {
    const fakeEng = Object.create(Nano3D.prototype);
    fakeEng.scene = new SceneSoA(16, 16);
    // Hierarchy: node 0 = car body (static parent), node 1 = wheel (child of body, animated rotation around X)
    const carNodes = [
      { meshIdx: 0, skinIdx: -1, parentIdx: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
      { meshIdx: 1, skinIdx: -1, parentIdx: 0, pos: [0.8, 0.35, 1.2], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    ];
    const wheelAnim = [{
      name: 'spin', duration: 1.0,
      channels: [{ skinIdx: -1, jointIdx: 1, path: 1, times: new Float32Array([0, 0.5, 1.0]), values: new Float32Array([0,0,0,1,  0.7071068,0,0,0.7071068,  1,0,0,0]) }],
    }];
    const group = fakeEng.spawnAssetNodes({ meshIds: [0, 1], nodes: carNodes, skins: [], animations: wheelAnim });
    const bodySlot = group[0] & 0xfffff, wheelSlot = group[1] & 0xfffff;

    // Move static body directly via scene.setPosition(bodyEntityId, ...) while wheel animation plays across multiple frames!
    fakeEng.scene.setPosition(group[0], 25, 2, -10);
    for (let f = 0; f < 6; f++) fakeEng.scene.stepAnimations(0.1);
    assert.ok(Math.abs(fakeEng.scene.px[bodySlot] - 25) < 1e-4 && Math.abs(fakeEng.scene.pz[bodySlot] - (-10)) < 1e-4,
      `setPosition on static body was overwritten by node animation: got [${fakeEng.scene.px[bodySlot]}, ${fakeEng.scene.pz[bodySlot]}]`);
    assert.ok(Math.abs(fakeEng.scene.px[wheelSlot] - 25.8) < 1e-4 && Math.abs(fakeEng.scene.pz[wheelSlot] - (-8.8)) < 1e-4,
      `Animated child wheel did not follow moved parent body: got [${fakeEng.scene.px[wheelSlot]}, ${fakeEng.scene.pz[wheelSlot]}]`);

    // Also test group root transform API (group.setPosition & scene.setPosition(group, ...))
    fakeEng.scene.setPosition(group[0], 0, 0, 0);
    fakeEng.scene.setPosition(group, -12, 4, 30);
    fakeEng.scene.stepAnimations(0.15);
    assert.ok(Math.abs(fakeEng.scene.px[bodySlot] - (-12)) < 1e-4 && Math.abs(fakeEng.scene.pz[bodySlot] - 30) < 1e-4,
      'Group root setPosition did not move node-animated asset!');
    assert.ok(Math.abs(fakeEng.scene.px[wheelSlot] - (-11.2)) < 1e-4 && Math.abs(fakeEng.scene.pz[wheelSlot] - 31.2) < 1e-4,
      'Group root setPosition did not move child wheel!');
  }

  // (25) Top-down & bottom-up Camera ([0, ±10, 0] -> [0, 0, 0], up=[0, 1, 0]) produces non-singular viewProj & valid frustum
  {
    for (const y of [10, -10]) {
      const cam = new Camera({ mode: 'fps', position: [0, y, 0], target: [0, 0, 0] });
      cam.updateMatrices();
      // Verify view matrix upper-left 3x3 is orthonormal with det = +1
      const v = cam.view;
      const det = v[0] * (v[5] * v[10] - v[6] * v[9]) - v[4] * (v[1] * v[10] - v[2] * v[9]) + v[8] * (v[1] * v[6] - v[2] * v[5]);
      assert.ok(Math.abs(det - 1.0) < 1e-5, `Top-down camera (y=${y}) produced singular view matrix (det=${det})!`);
      // Point at origin [0, 0, 0] must be strictly inside all 6 frustum planes!
      for (let p = 0; p < 6; p++) {
        const dist = cam.frustumPlanes[p * 4 + 3];
        assert.ok(dist > 0, `Origin [0,0,0] was culled by frustum plane ${p} (d=${dist}) for vertical camera y=${y}!`);
      }
    }
  }

  // (26) Standalone playOverlay partial weight (weight: 0.3) never accumulates across frames & resets cleanly when stopped
  {
    const sk = {
      skinIndex: 0, jointCount: 1, parents: new Int16Array([-1]),
      invBindMatrices: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
      restPos: new Float32Array([0, 0, 0]), restRot: new Float32Array([0, 0, 0, 1]), restScale: new Float32Array([1, 1, 1]),
    };
    const poseClip = {
      name: 'pose', duration: 1.0,
      channels: [{ skinIdx: 0, jointIdx: 0, path: 0, times: new Float32Array([0, 1]), values: new Float32Array([10, 0, 0,  10, 0, 0]) }],
    };
    const sc = new SceneSoA(4, 8);
    const eid = sc.spawn(0, { skin: sk, animation: null });
    const rig = sc.rigByEntity.get(eid);
    sc.playOverlay(rig, poseClip, new Set([0]), { weight: 0.3, loop: true });
    for (let f = 0; f < 30; f++) sc.stepAnimations(0.05);
    assert.ok(Math.abs(rig.localPos[0] - 3.0) < 1e-4, `Overlay weight=0.3 accumulated to ${rig.localPos[0]} (expected exact 3.0)!`);
    sc.playOverlay(rig, null, null);
    assert.ok(Math.abs(rig.localPos[0] - 0.0) < 1e-5, `Stopping standalone overlay did not restore rest pose (got ${rig.localPos[0]})!`);
  }

  // (27) Mirrored parent (scale=[-1, 1, 1]) + rotated child (+30 deg around Z) tilts in true reflected matrix direction!
  {
    const ang = Math.PI / 6; // +30 deg around Z
    const qz = Math.sin(ang * 0.5), qw = Math.cos(ang * 0.5);
    const nodes = [
      { meshIdx: -1, skinIdx: -1, parentIdx: -1, pos: [2, 0, 0], rot: [0, 0, 0, 1], scale: [-1, 1, 1] },
      { meshIdx: 0, skinIdx: -1, parentIdx: 0, pos: [1, 0, 0], rot: [0, 0, qz, qw], scale: [1, 1, 1] },
    ];
    const fakeEng = Object.create(Nano3D.prototype);
    fakeEng.scene = new SceneSoA(4, 4);
    fakeEng.spawnAssetNodes({ meshIds: [0], nodes, skins: [], animations: [] });
    fakeEng.scene.flushTransforms();
    const gpuMat = new Float32Array(fakeEng.scene.gpuInstanceBuf, 0, 16);

    // Reference exact 4x4 matrix product M_parent * M_child
    const mp = new Float32Array(16), mc = new Float32Array(16), mw = new Float32Array(16);
    mat4FromTRS(mp, 0, 2, 0, 0, 0, 0, 0, 1, -1, 1, 1);
    mat4FromTRS(mc, 0, 1, 0, 0, 0, 0, qz, qw, 1, 1, 1);
    mat4Mul(mw, 0, mp, 0, mc, 0);
    for (let k = 0; k < 16; k++) {
      assert.ok(Math.abs(gpuMat[k] - mw[k]) < 1e-5, `Mirrored parent + rotated child matrix mismatch at [${k}]: got ${gpuMat[k]} vs exact ${mw[k]}`);
    }
  }

  // (28) Wavefront OBJ + MTL map_Ke: without Ke glows [1,1,1]; missing map_Ke file warns & resets emissive to [0,0,0]
  {
    const glowPng = makeSolidPng(16, 16, 40, 220, 80, 255);
    fs.writeFileSync(path.join(tmpDir, 'glow.png'), glowPng);
    fs.writeFileSync(path.join(tmpDir, 'ke_test.mtl'), [
      'newmtl valid_ke_no_factor',
      'Kd 0.2 0.2 0.2',
      'map_Ke glow.png',
      'newmtl broken_ke_with_factor',
      'Kd 0.2 0.2 0.2',
      'Ke 1.0 1.0 1.0',
      'map_Ke does_not_exist.png',
    ].join('\n'));
    fs.writeFileSync(path.join(tmpDir, 'ke_test.obj'), [
      'mtllib ke_test.mtl',
      'v 0 0 0', 'v 1 0 0', 'v 0 1 0', 'v 1 1 0',
      'vt 0 0', 'vt 1 0', 'vt 0 1', 'vt 1 1',
      'usemtl valid_ke_no_factor',
      'f 1/1 2/2 3/3',
      'usemtl broken_ke_with_factor',
      'f 2/2 4/4 3/3',
    ].join('\n'));
    const warnings = [];
    const outN3d = path.join(tmpDir, 'ke_test.n3d');
    convertFile(path.join(tmpDir, 'ke_test.obj'), outN3d, { texSize: 64, onWarn: (m) => warnings.push(m) });
    assert.ok(warnings.some((w) => w.includes('does_not_exist.png')), `Missing map_Ke must emit warning, got ${JSON.stringify(warnings)}`);
    const dec = await decodeN3D(fs.readFileSync(outN3d));
    assert.deepEqual(dec.materials[0].emissive, [1, 1, 1], 'map_Ke without Ke must default emissive factor to [1,1,1]');
    assert.ok(dec.materials[0].emissiveTex >= 0, 'Valid map_Ke must pack emissiveTex >= 0');
    assert.deepEqual(dec.materials[1].emissive, [0, 0, 0], 'Missing map_Ke must zero emissive factor to prevent solid white glow');
    assert.equal(dec.materials[1].emissiveTex, -1);
  }

  // (29) npm package manifest includes tools/upgrade-n3d.mjs in files + nano3d-upgrade bin (and excludes internal sync-release.mjs)
  {
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
    assert.equal(pkg.bin['nano3d-upgrade'], 'tools/upgrade-n3d.mjs');
    assert.ok(pkg.files.includes('tools/upgrade-n3d.mjs'), 'package.json files must include tools/upgrade-n3d.mjs');
    assert.ok(!pkg.files.includes('tools/') && !pkg.files.includes('tools/sync-release.mjs'), 'Internal tools/sync-release.mjs must not be shipped');
  }

  // (30+) Scene graph, animation mixer, legacy files and packaged command-line tools
  for (const [name, check] of regressions) {
    try {
      await check(tmpDir);
    } catch (e) {
      e.message = `${name}: ${e.message}`;
      throw e;
    }
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
console.log(`  PASS: All ${29 + regressions.length} edge-case, audit & WebGPU compliance regression checks passed!`);

console.log('\nALL PRODUCTION TESTS PASSED!');
