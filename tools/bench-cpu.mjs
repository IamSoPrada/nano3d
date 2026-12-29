#!/usr/bin/env node
/**
 * Standalone V8 CPU Scene Update + Skinning + Culling Benchmark (`npm run bench:cpu`).
 * Compares Nano3D SceneSoA against BOTH:
 *   1) Standard Three.js Scene (`THREE.Mesh` + `THREE.Skeleton` + CPU Frustum)
 *   2) Optimized Three.js `InstancedMesh` (for static geometry) + `THREE.Skeleton` (for skinned rigs)
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { generateAllAssets } from './gen-test-assets.mjs';
import { decodeN3D } from '../src/engine/format.js';
import { SceneSoA } from '../src/engine/scene-soa.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const n3dPath = path.join(ROOT, 'demo', 'assets', 'scene_pack.n3d');
if (!fs.existsSync(n3dPath)) await generateAllAssets();

const decoded = await decodeN3D(fs.readFileSync(n3dPath));
const mechSkin = decoded.skins[0];
const marchAnim = decoded.animations[0];

const N_OBJ = 5000;
const N_SKIN = 500;
const N_STATIC = N_OBJ - N_SKIN;
const ITERS = 40;

// 1. Nano3D SceneSoA
const nanoScene = new SceneSoA(N_OBJ, N_SKIN * mechSkin.jointCount + 64);
for (let i = 0; i < N_OBJ; i++) {
  nanoScene.spawn(i < N_SKIN ? 0 : (1 + (i % 2)), {
    position: [(i % 70) * 2 - 70, 0, Math.floor(i / 70) * 2 - 70],
    skin: i < N_SKIN ? mechSkin : null,
    animation: i < N_SKIN ? marchAnim : null,
  });
}
nanoScene.flushTransforms();

// 2. Three.js OOP Scene (Mesh + Skeleton)
const threeScene = new THREE.Scene();
const threeObjs = [];
const threeSkels = [];
const dummyGeo = new THREE.BoxGeometry(1, 1, 1);
const dummyMat = new THREE.MeshStandardMaterial();
for (let i = 0; i < N_OBJ; i++) {
  const obj = new THREE.Mesh(dummyGeo, dummyMat);
  obj.position.set((i % 70) * 2 - 70, 0, Math.floor(i / 70) * 2 - 70);
  threeScene.add(obj);
  threeObjs.push(obj);
  if (i < N_SKIN) {
    const bones = [];
    for (let j = 0; j < mechSkin.jointCount; j++) {
      const b = new THREE.Bone();
      b.position.set(mechSkin.restPos[j * 3], mechSkin.restPos[j * 3 + 1], mechSkin.restPos[j * 3 + 2]);
      const p = mechSkin.parents[j];
      if (p >= 0) bones[p].add(b); else obj.add(b);
      bones.push(b);
    }
    threeSkels.push(new THREE.Skeleton(bones));
  }
}

// 3. Three.js Optimized InstancedMesh (4,500 static instances) + 500 Skeletons
const instScene = new THREE.Scene();
const instMesh = new THREE.InstancedMesh(dummyGeo, dummyMat, N_STATIC);
instScene.add(instMesh);
const tmpObj = new THREE.Object3D();
for (let i = 0; i < N_STATIC; i++) {
  const k = i + N_SKIN;
  tmpObj.position.set((k % 70) * 2 - 70, 0, Math.floor(k / 70) * 2 - 70);
  tmpObj.updateMatrix();
  instMesh.setMatrixAt(i, tmpObj.matrix);
}
instMesh.instanceMatrix.needsUpdate = true;
const instSkinObjs = [];
const instSkels = [];
for (let i = 0; i < N_SKIN; i++) {
  const obj = new THREE.Mesh(dummyGeo, dummyMat);
  obj.position.set((i % 70) * 2 - 70, 0, Math.floor(i / 70) * 2 - 70);
  instScene.add(obj);
  instSkinObjs.push(obj);
  const bones = [];
  for (let j = 0; j < mechSkin.jointCount; j++) {
    const b = new THREE.Bone();
    b.position.set(mechSkin.restPos[j * 3], mechSkin.restPos[j * 3 + 1], mechSkin.restPos[j * 3 + 2]);
    const p = mechSkin.parents[j];
    if (p >= 0) bones[p].add(b); else obj.add(b);
    bones.push(b);
  }
  instSkels.push(new THREE.Skeleton(bones));
}

const threeCam = new THREE.PerspectiveCamera(60, 16 / 9, 0.1, 800);
threeCam.position.set(0, 15, 45);
threeCam.lookAt(0, 0, 0);
threeCam.updateMatrixWorld();
const frustum = new THREE.Frustum();
frustum.setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(threeCam.projectionMatrix, threeCam.matrixWorldInverse));
const sphere = new THREE.Sphere(new THREE.Vector3(), 1.5);

// Warmup
for (let w = 0; w < 5; w++) {
  for (let i = 0; i < 1000; i++) nanoScene.setRotationEuler(i, 0, w * 0.1, 0);
  nanoScene.stepAnimations(0.016);
  nanoScene.flushTransforms();
  for (let i = 0; i < 1000; i++) threeObjs[i].rotation.y = w * 0.1;
  threeScene.updateMatrixWorld(true);
  instScene.updateMatrixWorld(true);
}

const median = (arr) => { const s = [...arr].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };

const nanoTimes = [];
for (let it = 0; it < ITERS; it++) {
  const t0 = performance.now();
  for (let i = 0; i < 1000; i++) nanoScene.setRotationEuler(i, 0, it * 0.05, 0);
  nanoScene.stepAnimations(0.016);
  nanoScene.flushTransforms();
  nanoTimes.push(performance.now() - t0);
}

const threeTimes = [];
let visCount = 0;
for (let it = 0; it < ITERS; it++) {
  const t0 = performance.now();
  for (let i = 0; i < 1000; i++) threeObjs[i].rotation.y = it * 0.05;
  for (let s = 0; s < threeSkels.length; s++) {
    const bones = threeSkels[s].bones;
    for (let j = 1; j < bones.length; j++) bones[j].rotation.x = Math.sin(it * 0.1 + j) * 0.5;
  }
  threeScene.updateMatrixWorld(true);
  for (let s = 0; s < threeSkels.length; s++) threeSkels[s].update();
  for (let i = 0; i < N_OBJ; i++) {
    sphere.center.setFromMatrixPosition(threeObjs[i].matrixWorld);
    if (frustum.intersectsSphere(sphere)) visCount++;
  }
  threeTimes.push(performance.now() - t0);
}

const instTimes = [];
for (let it = 0; it < ITERS; it++) {
  const t0 = performance.now();
  // Update 500 skinned + 500 dynamic static instances (same 1,000 moving objects!)
  for (let i = 0; i < N_SKIN; i++) instSkinObjs[i].rotation.y = it * 0.05;
  for (let i = 0; i < 500; i++) {
    const k = i + N_SKIN;
    tmpObj.position.set((k % 70) * 2 - 70, 0, Math.floor(k / 70) * 2 - 70);
    tmpObj.rotation.set(0, it * 0.05, 0);
    tmpObj.updateMatrix();
    instMesh.setMatrixAt(i, tmpObj.matrix);
  }
  instMesh.instanceMatrix.needsUpdate = true;
  for (let s = 0; s < instSkels.length; s++) {
    const bones = instSkels[s].bones;
    for (let j = 1; j < bones.length; j++) bones[j].rotation.x = Math.sin(it * 0.1 + j) * 0.5;
  }
  instScene.updateMatrixWorld(true);
  for (let s = 0; s < instSkels.length; s++) instSkels[s].update();
  instTimes.push(performance.now() - t0);
}

const nanoMed = median(nanoTimes);
const threeMed = median(threeTimes);
const instMed = median(instTimes);

console.log(`=== V8 CPU Scene Benchmark (5,000 objects: 4,500 static + 500 skinned / 6,000 bones, 1,000 moving/frame) ===`);
console.log(`  Nano3D SceneSoA:                    ${nanoMed.toFixed(3)} ms/frame (2 indirect GPU draws, GPU frustum+Hi-Z+LOD)`);
console.log(`  Three.js InstancedMesh + Skeleton:  ${instMed.toFixed(3)} ms/frame (${(instMed / nanoMed).toFixed(2)}x vs Nano3D; no per-instance frustum/LOD)`);
console.log(`  Three.js OOP Mesh + Skeleton:       ${threeMed.toFixed(3)} ms/frame (${(threeMed / nanoMed).toFixed(2)}x vs Nano3D; before 4k+ draw calls, vis=${visCount})`);
