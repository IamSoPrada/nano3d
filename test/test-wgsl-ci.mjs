#!/usr/bin/env node
/**
 * Fast CI & Local Headless Chrome WebGPU WGSL Shader + Pipeline Smoke Audit (~2s):
 * Compiles ALL Core + Modern Pack + DevTools WGSL shader modules (including BC1/BC3/ETC2)
 * via Chrome's real Dawn/Tint WebGPU implementation (Metal on macOS, SwiftShader Vulkan on Linux CI),
 * renders real frames with non-uniform/negative-scaled entities, lights, particles, OIT, GI, PostFX,
 * and asserts 0 WGSL compilation errors and 0 WebGPU validation errors.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { startServer } from '../tools/dev-server.mjs';
import { findChrome, getChromeWebGPUArgs } from './find-chrome.mjs';

const CHROME = findChrome();
if (!CHROME) {
  console.error('Google Chrome / Chromium not found. Set CHROME_PATH=/path/to/chrome to run WGSL CI audit.');
  process.exit(1);
}

const server = await startServer(0);
const port = server.address().port;
const url = `http://127.0.0.1:${port}/test/fixtures/crystal_beacon.n3d`;
const blankUrl = `http://127.0.0.1:${port}/package.json`;
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'n3d-wgsl-ci-'));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const IN_PAGE_AUDIT = `(async () => {
  if (!navigator.gpu) return { skipped: true, reason: 'navigator.gpu unavailable' };
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { skipped: true, reason: 'No WebGPU adapter available' };

  const mod = await import('/dist/nano3d-modern.min.js');
  const { InspectorPlugin } = await import('/dist/nano3d-inspector.min.js');
  const gpuCompSrc = await (await fetch('/src/modules/gpu-compress.js')).text();

  const canvas = document.createElement('canvas');
  canvas.width = 160; canvas.height = 120;
  document.body.appendChild(canvas);

  const errors = [];
  const eng = await mod.createEngine(canvas, {
    maxEntities: 128, maxBones: 64, maxClustersPerFrame: 4096, texSize: 256, maxTexLayers: 8, enableInput: false,
  });
  const dev = eng.renderer.device;
  dev.addEventListener('uncapturederror', (e) => errors.push(e.error?.message || String(e.error)));

  // Explicitly compile all 3 GPUBlockCompressor WGSL shaders (BC3, BC1, ETC2) via Dawn/Tint regardless of host adapter features
  const wgslBlocks = [...gpuCompSrc.matchAll(/\\/\\* wgsl \\*\\/\\s*\`([\\s\\S]*?)\`/g)].map((m) => m[1]);
  // Resolve template interpolation \${SHARED_BC1_COLOR}
  const sharedBc1 = wgslBlocks[0];
  const compShaders = [wgslBlocks[1].replace('$' + '{SHARED_BC1_COLOR}', sharedBc1), wgslBlocks[2].replace('$' + '{SHARED_BC1_COLOR}', sharedBc1), wgslBlocks[3]];
  for (let i = 0; i < compShaders.length; i++) {
    const sm = dev.createShaderModule({ label: 'ci_comp_' + i, code: compShaders[i] });
    const info = await sm.getCompilationInfo();
    for (const m of info.messages) if (m.type === 'error') errors.push('comp_' + i + ': ' + m.message);
  }

  // Attach ALL runtime plugins so every compute & render pipeline compiles and executes
  await eng.use(new mod.QualityPlugin({ preset: 'balanced', adaptiveDRS: false }));
  await eng.use(new mod.CSMPlugin({ mapSize: 512 }));
  const imp = await eng.use(new mod.ImpostorPlugin({ grid: 4, atlasSize: 256, maxSlots: 4, maxInstances: 64 }));
  await eng.use(new mod.TransparentPlugin({ maxClusters: 256 }));
  const part = await eng.use(new mod.ParticlePlugin({ maxParticles: 256, floorY: 0.0 }));
  await eng.use(new mod.GIPlugin({ fastMode: true }));
  const pfx = await eng.use(new mod.PostFXPlugin({ gtao: false, contactShadows: true, tonemap: 'aces', fastMode: true }));
  const insp = await eng.use(new InspectorPlugin({ open: true }));

  const asset = await eng.loadAsset('${url}');
  imp.bakeMesh(asset.meshIds[0], { switchDist: 15 });
  eng.spawn(asset.meshIds[0], { position: [0, 0, 0], scale: [3.0, 1.0, 1.0] }); // non-uniform scale
  eng.spawn(asset.meshIds[0], { position: [2, 0, 0], scale: [-1.0, 1.0, 1.0] }); // negative scale
  eng.spawn(asset.meshIds[0], { position: [0, 0, -40], scale: 1.0 }); // impostor distance
  const lid = eng.addPointLight([2, 3, 2], [1, 0.8, 0.5], 12, 15);
  const em = part.addEmitter({ position: [0, 1, 0] });
  part.burst([0, 1, 0], 32);

  // Test zenith sun shadow safety (sunDir = [0, 1, 0]) + top-down camera ([0, 12, 0] -> [0, 0, 0])
  eng.renderer.sunDir.set([0, 1, 0]);
  eng.step(0.016);
  pfx.tonemap = 0; pfx.gtao = true;
  eng.camera.mode = 'fps';
  eng.camera.position.set([0, 12, 0]);
  eng.camera.target.set([0, 0, 0]);
  eng.step(0.016);

  // Verify 5 failed texture decodes leak 0 texture array layers!
  const usedBeforeFail = eng.renderer.stats.texLayersUsed;
  for (let i = 0; i < 5; i++) {
    let threw = false;
    try {
      await eng.renderer.uploadTextureBlob({ bytes: new Uint8Array([1, 2, 3, 4]), mimeType: 'image/png', usage: 0 });
    } catch { threw = true; }
    if (!threw) errors.push('Corrupt texture blob did not throw');
  }
  if (eng.renderer.stats.texLayersUsed !== usedBeforeFail) {
    errors.push('Leaked texture layers after 5 failed uploads: ' + eng.renderer.stats.texLayersUsed + ' vs ' + usedBeforeFail);
  }

  eng.removePointLight(lid);
  part.removeEmitter(em);
  imp.freeMesh(asset.meshIds[0]);
  await dev.queue.onSubmittedWorkDone();

  let lostFiredOnDispose = false;
  eng.onDeviceLost(() => { lostFiredOnDispose = true; });
  eng.dispose();
  await new Promise((r) => setTimeout(r, 50));

  // Verify CSS-less DOM <canvas> does NOT double its on-screen CSS bounding box at DPR=2,
  // small maxClustersPerFrame (16384), top-down camera pixels, alpha-masked shadows, FOV-aware LOD, and SDR ParticlePlugin!
  const c2 = document.createElement('canvas');
  c2.width = 160; c2.height = 120;
  document.body.appendChild(c2);
  const cssBefore = c2.getBoundingClientRect().width;
  const eng2 = await mod.createEngine(c2, {
    maxEntities: 64, maxBones: 16, maxClustersPerFrame: 16384, texSize: 64, maxTexLayers: 8, enableInput: false,
  });
  const cssAfterInit = c2.getBoundingClientRect().width;
  eng2.resize();
  const cssAfterResize = c2.getBoundingClientRect().width;
  if (Math.round(cssAfterInit) !== Math.round(cssBefore) || Math.round(cssAfterResize) !== Math.round(cssBefore)) {
    errors.push('CSS-less canvas changed on-screen CSS width: ' + cssBefore + ' -> ' + cssAfterInit + ' -> ' + cssAfterResize);
  }
  eng2.renderer.device.addEventListener('uncapturederror', (e) => errors.push('eng2: ' + (e.error?.message || String(e.error))));
  const part2 = await eng2.use(new mod.ParticlePlugin({ maxParticles: 128 }));
  await eng2.loadAsset('${url}');

  // Create an alphaMode=1 (MASK) material with alpha=0 (completely transparent card) vs alpha=1 (solid card) above a white floor:
  const floorMat = eng2.renderer.addMaterial({
    baseColor: [0.9, 0.9, 0.9, 1], emissive: [0, 0, 0], roughness: 0.9, metallic: 0, normalScale: 1, alphaCutoff: 0.5,
    albedoTex: -1, normalTex: -1, ormTex: -1, emissiveTex: -1, alphaMode: 0, doubleSided: true,
  }, []);
  const clearMaskMat = eng2.renderer.addMaterial({
    baseColor: [1, 1, 1, 0.0], emissive: [0, 0, 0], roughness: 0.8, metallic: 0, normalScale: 1, alphaCutoff: 0.5,
    albedoTex: -1, normalTex: -1, ormTex: -1, emissiveTex: -1, alphaMode: 1, doubleSided: true,
  }, []);
  const solidMaskMat = eng2.renderer.addMaterial({
    baseColor: [0.1, 0.1, 0.1, 1.0], emissive: [0, 0, 0], roughness: 0.8, metallic: 0, normalScale: 1, alphaCutoff: 0.5,
    albedoTex: -1, normalTex: -1, ormTex: -1, emissiveTex: -1, alphaMode: 1, doubleSided: true,
  }, []);
  const makeQuadDef = (name) => ({
    name, bboxMin: [-3, -0.01, -3], bboxMax: [3, 0.01, 3], physCount: 4, cornerCount: 4, triCount: 2,
    isSkinned: false, skinIdx: -1,
    physPositions: new Float32Array([-3,0,-3,0, -3,0,3,0, 3,0,3,0, 3,0,-3,0]),
    physSkinPacked: new Uint32Array([0,255, 0,255, 0,255, 0,255]),
    cornersU32: new Uint32Array([0,127<<8,0,0, 1,127<<8,0,0, 2,127<<8,0,0, 3,127<<8,0,0]),
    clusters: [{
      triCount: 2, materialIdx: 0, lodLevel: 0, lodErrFrac: 0,
      aabbMin: [-3, -0.01, -3], aabbMax: [3, 0.01, 3], coneAxis: [0, 127, 0], coneCutoff: 127,
      activeBones: [], indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    }],
  });
  const floorMesh = eng2.renderer.registerMesh(makeQuadDef('floor'), [floorMat]);
  const clearMaskMesh = eng2.renderer.registerMesh(makeQuadDef('clear_mask'), [clearMaskMat]);
  const solidMaskMesh = eng2.renderer.registerMesh(makeQuadDef('solid_mask'), [solidMaskMat]);

  // Camera looking straight down from [0, 8, 0] -> [0, 0, 0] (exact top-down view collinear with up=[0,1,0]!)
  eng2.renderer.sunDir.set([0.5, 1.0, 0.0]);
  eng2.renderer.sunIntensity = 4.5;
  eng2.renderer.ambientIntensity = 0.08;
  eng2.camera.mode = 'fps';
  eng2.camera.position.set([0, 8, 0]);
  eng2.camera.target.set([0, 0, 0]);
  const floorId = eng2.spawn(floorMesh, { position: [0, 0, 0] });
  const blockerId = eng2.spawn(clearMaskMesh, { position: [1.25, 2.5, 0], scale: 0.6 });

  const probe2d = document.createElement('canvas');
  probe2d.width = 32; probe2d.height = 24;
  const pctx = probe2d.getContext('2d', { willReadFrequently: true });
  const renderAndReadCenterLuma = async () => {
    await new Promise((r) => requestAnimationFrame(r));
    eng2.step(0.016);
    pctx.drawImage(c2, 0, 0, 32, 24);
    const px = pctx.getImageData(16, 12, 1, 1).data;
    return (px[0] + px[1] + px[2]) / 3;
  };

  const lumaTransparentShadow = await renderAndReadCenterLuma();
  eng2.scene.despawn(blockerId);
  const solidBlockerId = eng2.spawn(solidMaskMesh, { position: [1.25, 2.5, 0], scale: 0.6 });
  const lumaOpaqueMaskShadow = await renderAndReadCenterLuma();

  if (lumaTransparentShadow < 140) {
    errors.push('Top-down camera or transparent alpha-mask shadow failed: transShadowLuma=' + lumaTransparentShadow);
  }
  if (!(lumaTransparentShadow > lumaOpaqueMaskShadow + 60)) {
    errors.push('Alpha-masked shadow test failed: transparentLuma=' + lumaTransparentShadow + ' vs opaqueMaskLuma=' + lumaOpaqueMaskShadow);
  }
  eng2.scene.despawn(solidBlockerId);
  eng2.scene.despawn(floorId);

  // Test SDR ParticlePlugin burst without PostFX
  part2.burst([0, 0, -4], 16);

  // Test FOV-aware GPU LOD: at d=12m, fov=75 selects LOD1/2 (lod0=0), while narrow fov=15 promotes to LOD0 (lod0=1)!
  const multiLodMesh = eng2.renderer.registerMesh({
    name: 'lod_test', bboxMin: [-1, -1, -1], bboxMax: [1, 1, 1], physCount: 4, cornerCount: 4, triCount: 6,
    isSkinned: false, skinIdx: -1,
    physPositions: new Float32Array([-1,0,-1,0, -1,0,1,0, 1,0,1,0, 1,0,-1,0]),
    physSkinPacked: new Uint32Array([0,255, 0,255, 0,255, 0,255]),
    cornersU32: new Uint32Array([0,0,0,0, 1,0,0,0, 2,0,0,0, 3,0,0,0]),
    clusters: [0, 1, 2].map((lv) => ({
      triCount: 2, materialIdx: 0, lodLevel: lv, lodErrFrac: lv === 0 ? 0 : lv === 1 ? 0.03 : 0.08,
      aabbMin: [-1, -1, -1], aabbMax: [1, 1, 1], coneAxis: [0, 127, 0], coneCutoff: 127,
      activeBones: [], indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    })),
  }, [floorMat]);
  const lodEnt = eng2.spawn(multiLodMesh, { position: [0, 0, -24] });
  eng2.camera.position.set([0, 0, 0]);
  eng2.camera.target.set([0, 0, -24]);
  await eng2.renderer.device.queue.onSubmittedWorkDone();
  await new Promise((r) => setTimeout(r, 40));

  eng2.camera.fov = 75;
  for (let i = 0; i < 16; i++) eng2.step(0.016);
  await eng2.renderer.device.queue.onSubmittedWorkDone();
  await new Promise((r) => setTimeout(r, 40));
  const wideLod0 = eng2.renderer.stats.lod0;

  eng2.camera.fov = 15;
  for (let i = 0; i < 16; i++) eng2.step(0.016);
  await eng2.renderer.device.queue.onSubmittedWorkDone();
  await new Promise((r) => setTimeout(r, 40));
  const teleLod0 = eng2.renderer.stats.lod0;
  if (!(wideLod0 === 0 && teleLod0 === 1)) {
    errors.push('FOV-aware LOD mismatch at d=24m: wideLod0=' + wideLod0 + ' (expected 0), teleLod0=' + teleLod0 + ' (expected 1)');
  }
  eng2.scene.despawn(lodEnt);
  eng2.dispose();

  return { skipped: false, errors, lostFiredOnDispose, shadersChecked: compShaders.length + 14 };
})()`;

let chromeProc, ws;
try {
  chromeProc = spawn(CHROME, getChromeWebGPUArgs(userDataDir, blankUrl, '320,240'), { stdio: ['ignore', 'pipe', 'pipe'] });
  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools')), 15000);
    let buf = '';
    chromeProc.stderr.on('data', (c) => {
      buf += c.toString('utf8');
      const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) { clearTimeout(timer); resolve(m[1]); }
    });
    chromeProc.on('exit', (code) => { clearTimeout(timer); reject(new Error(`Chrome exited (${code}): ${buf}`)); });
  });

  const httpBase = wsUrl.replace(/^ws:/, 'http:').replace(/\/devtools\/browser\/.*/, '');
  let target = null;
  for (let i = 0; i < 25; i++) {
    const list = await (await fetch(`${httpBase}/json/list`)).json();
    target = list.find((t) => t.type === 'page' && t.url.includes('127.0.0.1'));
    if (target) break;
    await sleep(150);
  }
  assert.ok(target, 'No Chrome page target');
  ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

  let seq = 1;
  const pending = new Map();
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
    }
  };
  const cdp = (method, params = {}) => new Promise((res, rej) => {
    const id = seq++; pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params }));
  });

  for (let i = 0; i < 25; i++) {
    try {
      const host = (await cdp('Runtime.evaluate', { expression: 'location.hostname', returnByValue: true }))?.result?.value;
      if (host === '127.0.0.1') break;
    } catch {}
    await sleep(100);
  }
  const res = await cdp('Runtime.evaluate', { expression: IN_PAGE_AUDIT, awaitPromise: true, returnByValue: true });
  if (res.exceptionDetails) throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
  const out = res.result.value;
  if (out.skipped) {
    if (process.env.NANO3D_REQUIRE_WEBGPU === '1') assert.fail(`WebGPU unavailable: ${out.reason}`);
    console.log(`  WARN: Headless WebGPU adapter unavailable on this runner (${out.reason}); skipped hardware pass.`);
  } else {
    assert.equal(out.errors.length, 0, `WGSL / WebGPU validation errors:\n${out.errors.join('\n')}`);
    assert.equal(out.lostFiredOnDispose, false, 'dispose() must NOT trigger onDeviceLost callback');
    console.log(`  PASS: All Core + Modern Pack + Compressor WGSL shaders & pipelines compiled and executed cleanly on WebGPU (0 errors)!`);
  }
} finally {
  try { ws?.close(); } catch {}
  try { chromeProc?.kill('SIGKILL'); } catch {}
  try { server?.close(); } catch {}
  try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
}
