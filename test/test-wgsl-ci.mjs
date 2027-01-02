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
  globalThis.__n3dStage = 'requestAdapter';
  if (!navigator.gpu) return { skipped: true, reason: 'navigator.gpu unavailable' };
  let adapter = (await navigator.gpu.requestAdapter()) || (await navigator.gpu.requestAdapter({ forceFallbackAdapter: true }));
  if (!adapter) {
    await new Promise((r) => setTimeout(r, 400));
    adapter = (await navigator.gpu.requestAdapter()) || (await navigator.gpu.requestAdapter({ forceFallbackAdapter: true }));
  }
  if (!adapter) return { skipped: true, reason: 'No WebGPU adapter available' };
  const adapterLabel = [adapter.info?.vendor, adapter.info?.architecture, adapter.info?.device || adapter.info?.description].filter(Boolean).join(' / ') || 'WebGPU';
  globalThis.__n3dStage = 'import-bundles';

  const mod = await import('/dist/nano3d-modern.min.js');
  const { InspectorPlugin } = await import('/dist/nano3d-inspector.min.js');
  const gpuCompSrc = await (await fetch('/src/modules/gpu-compress.js')).text();

  const canvas = document.createElement('canvas');
  canvas.width = 160; canvas.height = 120;
  document.body.appendChild(canvas);

  const errors = [];
  const readCanvasPixels = async (eng, normCoords) => {
    const r = eng.renderer, dev = r.device;
    if (!r._ciReadbackReady) {
      r.context.configure({
        device: dev, format: r.format, alphaMode: 'opaque',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      r._ciReadbackReady = true;
    }
    eng.step(0.016);
    const tex = r.context.getCurrentTexture();
    const w = tex.width, h = tex.height;
    const bpr = Math.ceil((w * 4) / 256) * 256;
    const buf = dev.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: h }, [w, h, 1]);
    dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(buf.getMappedRange());
    const bgra = r.format === 'bgra8unorm';
    const out = normCoords.map(([u, v]) => {
      const x = Math.min(w - 1, Math.max(0, Math.floor(u * w)));
      const y = Math.min(h - 1, Math.max(0, Math.floor(v * h)));
      const o = y * bpr + x * 4;
      return bgra ? [bytes[o + 2], bytes[o + 1], bytes[o]] : [bytes[o], bytes[o + 1], bytes[o + 2]];
    });
    buf.unmap();
    buf.destroy();
    return out;
  };
  globalThis.__n3dStage = 'eng1:createEngine';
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
  globalThis.__n3dStage = 'eng2:createEngine';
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

  const renderAndReadCenterLuma = async () => {
    const [px] = await readCanvasPixels(eng2, [[0.5, 0.5]]);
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

  // The first bone switches the resolve to its skinned variant: a standing quad that its bone lays flat must be lit like the floor
  const lyingMesh = eng2.renderer.registerMesh({
    ...makeQuadDef('lying'), bboxMin: [-3, -3, -3], bboxMax: [3, 3, 3], isSkinned: true, skinIdx: 0,
    physPositions: new Float32Array([-3,3,0,0, -3,-3,0,0, 3,-3,0,0, 3,3,0,0]),
    cornersU32: new Uint32Array([0,0,0,0, 1,0,0,0, 2,0,0,0, 3,0,0,0]),
    clusters: [{
      triCount: 2, materialIdx: 0, lodLevel: 0, lodErrFrac: 0,
      aabbMin: [-3, -3, -0.01], aabbMax: [3, 3, 0.01], coneAxis: [0, 0, 127], coneCutoff: 127,
      activeBones: [{ boneIdx: 0, min: [-3, -3, -0.01], max: [3, 3, 0.01] }], indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    }],
  }, [floorMat]);
  const lyingId = eng2.spawn(lyingMesh, { position: [0, 0, 0], skin: {
    skinIndex: 0, jointCount: 1, parents: new Int16Array([-1]),
    invBindMatrices: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
    restPos: new Float32Array(3), restRot: new Float32Array([-Math.SQRT1_2, 0, 0, Math.SQRT1_2]), restScale: new Float32Array([1, 1, 1]),
  } });
  const lumaSkinned = await renderAndReadCenterLuma();
  if (Math.abs(lumaSkinned - lumaTransparentShadow) > 4) {
    errors.push('A skinned quad must be lit like the static floor: skinned=' + lumaSkinned + ' floor=' + lumaTransparentShadow);
  }
  eng2.scene.despawn(lyingId);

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

  // A canvas without CSS size at devicePixelRatio 2 keeps its display size, and page styles win whenever they change
  Object.defineProperty(window, 'devicePixelRatio', { value: 2, configurable: true });
  const sheet = document.createElement('style');
  sheet.textContent = '.big { width: 200px; height: 150px } .fit { max-width: 100% } .wide { width: 200px; aspect-ratio: 4 / 1 }';
  const box = document.createElement('div');
  const c3 = document.createElement('canvas');
  c3.width = 100; c3.height = 90;
  box.append(c3);
  document.body.append(sheet, box);
  const smallEngine = { maxEntities: 64, maxBones: 16, maxClustersPerFrame: 4096, texSize: 64, maxTexLayers: 4, enableInput: false };
  // A page may resize the canvas and create the engine again, even from another copy of the library
  globalThis.__n3dStage = 'eng3:createEngine';
  (await mod.createEngine(c3, smallEngine)).dispose();
  c3.width = 160; c3.height = 120;
  const copy = await import('/dist/nano3d-modern.min.js?copy');
  (await copy.createEngine(c3, smallEngine)).dispose();
  const eng3 = await mod.createEngine(c3, smallEngine);
  eng3.renderer.device.addEventListener('uncapturederror', (e) => errors.push('eng3: ' + (e.error?.message || String(e.error))));
  const expectCanvas = (what, w, h, dpr = 2) => {
    eng3.resize();
    const rect = c3.getBoundingClientRect();
    const got = [c3.width, c3.height, Math.round(rect.width), Math.round(rect.height)].join(), want = [w * dpr, h * dpr, w, h].join();
    if (got !== want) errors.push('Canvas size, ' + what + ': [buffer w, h, displayed w, h] = ' + got + ', expected ' + want);
  };
  expectCanvas('no CSS', 160, 120);
  expectCanvas('no CSS, second resize', 160, 120);
  c3.className = 'big';
  expectCanvas('class added', 200, 150);
  c3.className = '';
  expectCanvas('class removed', 160, 120);
  c3.style.width = '300px'; c3.style.height = '100px';
  expectCanvas('inline size added', 300, 100);
  c3.style.width = c3.style.height = '';
  expectCanvas('inline size removed', 160, 120);
  c3.className = 'fit';
  box.style.width = '80px';
  expectCanvas('max-width in a narrow box', 80, 60);
  box.style.width = '1000px';
  expectCanvas('max-width in a wide box', 160, 120);
  c3.className = 'wide';
  expectCanvas('page aspect-ratio', 200, 50);
  c3.className = '';
  expectCanvas('page aspect-ratio removed', 160, 120);
  Object.defineProperty(window, 'devicePixelRatio', { value: 1, configurable: true });
  expectCanvas('devicePixelRatio 1', 160, 120, 1);

  // Zero scale draws nothing (seen from below: an engine that turns 0 into 1 leaves the quad facing down)
  const plain = { roughness: 1, metallic: 0, normalScale: 1, alphaCutoff: 0.5, albedoTex: -1, normalTex: -1, ormTex: -1, emissiveTex: -1, alphaMode: 0, doubleSided: true };
  const whiteMesh = eng3.renderer.registerMesh(makeQuadDef('white'), [eng3.renderer.addMaterial({ ...plain, baseColor: [0.5, 0.5, 0.5, 1], emissive: [0, 0, 0] }, [])]);
  const glowMat = eng3.renderer.addMaterial({ ...plain, baseColor: [0, 0, 0, 1], emissive: [4, 4, 4] }, []);
  eng3.camera.mode = 'fps';
  eng3.camera.position.set([0, -8, 0]);
  eng3.camera.target.set([0, 0, 0]);
  const centre = async () => (await readCanvasPixels(eng3, [[0.5, 0.5]]))[0];
  const empty = await centre();
  const quad = eng3.spawnAssetNodes({ meshIds: [whiteMesh], skins: [], animations: [], nodes: [{ meshIdx: 0, skinIdx: -1, parentIdx: -1, pos: [0, 0, 0], rot: [0, 0, 1, 0], scale: [1, 1, 1] }] });
  const shown = await centre();
  quad.setScale(0);
  const hidden = await centre();
  if (String(shown) === String(empty) || String(hidden) !== String(empty)) errors.push('Zero scale: empty ' + empty + ', shown ' + shown + ', hidden ' + hidden);
  eng3.scene.despawn(quad[0]);

  // (Textures and buffers of this device can be read back)
  // Light bounced from a glowing wall onto a grey floor must not depend on whether the sun reaches the floor
  const dev3 = eng3.renderer.device, createTexture = dev3.createTexture.bind(dev3);
  dev3.createTexture = (d) => createTexture({ ...d, usage: d.usage | GPUTextureUsage.COPY_SRC });
  const createBuffer = dev3.createBuffer.bind(dev3);
  dev3.createBuffer = (d) => createBuffer(d.usage & GPUBufferUsage.MAP_READ ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
  const gi = await eng3.use(new mod.GIPlugin({ multiBounce: 0, temporalAlpha: 0 }));
  eng3.renderer.sunDir.set([0.3, 0.95, 0]);
  eng3.camera.position.set([0, 2.2, 4]);
  eng3.camera.target.set([0, 0.3, -1]);
  let floor3 = eng3.spawn(whiteMesh, { position: [0, 0, 0] });
  const wall3 = eng3.spawn(whiteMesh, { position: [0, 1, -1.5], euler: [Math.PI / 2, 0, 0], scale: 0.33, material: glowMat, castShadow: false });
  const impostorCount = async (plugin, device) => {
    const buf = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(plugin.impArgs, 0, buf, 0, 16);
    device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    return new Uint32Array(buf.getMappedRange())[1];
  };
  const half = (h) => { const e = (h >> 10) & 31, m = h & 1023; return e ? 2 ** (e - 15) * (1 + m / 1024) : (2 ** -14 * m) / 1024; };
  const bounce = async () => {
    for (let i = 0; i < 4; i++) eng3.step(0.016);
    const w = gi.giW, h = gi.giH, bytesPerRow = Math.ceil((w * 8) / 256) * 256;
    const buf = dev3.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev3.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: gi.giRaw }, { buffer: buf, bytesPerRow }, [w, h]);
    dev3.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const px = new Uint16Array(buf.getMappedRange());
    // Mean color over a block of floor in front of the wall
    const sum = [0, 0, 0];
    let n = 0;
    for (let y = Math.round(h * 0.64); y < h * 0.7; y++) for (let x = Math.round(w * 0.45); x < w * 0.55; x++, n++) for (let k = 0; k < 3; k++) sum[k] += half(px[(y * bytesPerRow) / 2 + x * 4 + k]);
    return sum.map((v) => v / n);
  };
  const green = async () => (await bounce())[1];
  // The color of the sun and the sky must not tint the floor: bounce / bounce without the albedo factor (debug mode 5)
  const expectAlbedo = async (what) => {
    const got = await bounce();
    eng3.renderer.debugMode = 5;
    const raw = await bounce();
    eng3.renderer.debugMode = 0;
    const albedo = got.map((v, k) => v / raw[k]);
    if (!albedo.every((v) => Math.abs(v - 0.5) < 0.05)) errors.push('GI albedo of a grey 0.5 floor, ' + what + ': ' + albedo.map((v) => v.toFixed(2)));
  };
  const lit = await green();
  const roof3 = eng3.spawn(whiteMesh, { position: [2.2, 7, 0], scale: 0.5 }); // out of view, shades the floor
  const shaded = await green();
  const sunColor3 = [...eng3.renderer.sunColor];
  eng3.renderer.sunColor.set([1, 0.45, 0.15]);
  await expectAlbedo('orange sun, shaded');
  eng3.scene.despawn(roof3);
  await expectAlbedo('orange sun, lit');
  eng3.renderer.sunColor.set(sunColor3);
  if (!(lit > 0.02 && Math.abs(shaded / lit - 1) < 0.15)) errors.push('GI bounce depends on direct light: lit floor ' + lit.toFixed(4) + ', shaded floor ' + shaded.toFixed(4));
  // A floor with a fifth of the albedo reflects a fifth of the bounce
  const darkMat = eng3.renderer.addMaterial({ ...plain, baseColor: [0.1, 0.1, 0.1, 1], emissive: [0, 0, 0] }, []);
  eng3.scene.despawn(floor3);
  floor3 = eng3.spawn(whiteMesh, { position: [0, 0, 0], material: darkMat });
  const dark = await green();
  // The color of a glowing floor says nothing about its albedo
  eng3.scene.despawn(floor3);
  floor3 = eng3.spawn(whiteMesh, { position: [0, 0, 0], material: eng3.renderer.addMaterial({ ...plain, baseColor: [0.5, 0.5, 0.5, 1], emissive: [60, 6, 6] }, []) });
  await expectAlbedo('red glow');
  if (!(Math.abs(dark / shaded - 0.2) < 0.05)) errors.push('GI bounce ignores the floor albedo: albedo 0.5 ' + shaded.toFixed(4) + ', albedo 0.1 ' + dark.toFixed(4));
  for (const id of [floor3, wall3]) eng3.scene.despawn(id);

  // GI reads the surface albedo from HDR alpha: impostors write their own, transparent surfaces and particles keep it
  const glassMesh = eng3.renderer.registerMesh(makeQuadDef('glass'), [eng3.renderer.addMaterial({ ...plain, alphaMode: 2, baseColor: [0.9, 0.2, 0.1, 0.6], emissive: [0, 0, 0] }, [])]);
  const farMesh = eng3.renderer.registerMesh(makeQuadDef('far'), [eng3.renderer.addMaterial({ ...plain, baseColor: [0.3, 0.3, 0.3, 1], emissive: [0, 0, 0] }, [])]);
  await eng3.use(new mod.TransparentPlugin({ maxClusters: 64 }));
  const part3 = await eng3.use(new mod.ParticlePlugin({ maxParticles: 512 }));
  const imp3 = await eng3.use(new mod.ImpostorPlugin({ grid: 8, atlasSize: 512, maxSlots: 4, maxInstances: 8 }));
  eng3.renderer.width = 0;
  eng3.resize(); // recreates the HDR target with COPY_SRC
  eng3.camera.position.set([0, 8, 0]);
  eng3.camera.target.set([0, 0, 0]);
  const hdrCentre = async (frames = 1) => {
    for (let i = 0; i < frames; i++) eng3.step(0.016);
    const buf = dev3.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev3.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: eng3.renderer.hdrTex, origin: [80, 60] }, { buffer: buf, bytesPerRow: 256 }, [1, 1]);
    dev3.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    return [...new Uint16Array(buf.getMappedRange()).slice(0, 4)].map(half);
  };
  const expectAlpha = (what, px, alpha, before) => {
    const drawn = !before || px.slice(0, 3).some((v, i) => Math.abs(v - before[i]) > 0.02);
    if (!drawn || !(Math.abs(px[3] - alpha) < 0.02)) errors.push('HDR alpha, ' + what + ': ' + px.map((v) => v.toFixed(3)) + ', expected alpha ' + alpha + (drawn ? '' : ' (nothing was drawn)'));
  };
  floor3 = eng3.spawn(whiteMesh, { position: [0, 0, 0] });
  const bare = await hdrCentre(2);
  expectAlpha('opaque floor', bare, 0.5);
  const metalMat = eng3.renderer.addMaterial({ ...plain, metallic: 1, baseColor: [0.5, 0.5, 0.5, 1], emissive: [0, 0, 0] }, []);
  const metal = eng3.spawn(whiteMesh, { position: [0, 1, 0], material: metalMat, castShadow: false });
  expectAlpha('metal', await hdrCentre(), 0, bare);
  eng3.scene.despawn(metal);
  const glass = eng3.spawn(glassMesh, { position: [0, 1, 0], scale: 0.5, castShadow: false });
  expectAlpha('floor behind glass', await hdrCentre(), 0.5, bare);
  eng3.scene.despawn(glass);
  part3.burst([0, 1, 0], 400, [3, 1, 0.5], 0.5);
  expectAlpha('floor behind particles', await hdrCentre(2), 0.5, bare);
  eng3.scene.despawn(floor3);
  // Fog hides the surface, so what it covers reflects less
  eng3.camera.far = 2000;
  eng3.camera.position.set([0, 700, 0]);
  const fogged = eng3.spawn(whiteMesh, { position: [0, 0, 0], scale: 200 });
  expectAlpha('opaque floor in fog', await hdrCentre(2), 0.5 * (1 - 0.85 ** 2));
  eng3.scene.despawn(fogged);
  eng3.camera.position.set([0, 8, 0]);
  // A slanted wall reaches far from the plane of every baked view, so without the height atlas its impostor is displaced
  const slope = makeQuadDef('slope'), slopeBox = { bboxMin: [-1, -1, -2], bboxMax: [1, 1, 2] };
  Object.assign(slope, slopeBox, { physPositions: new Float32Array([-1,1,2,0, -1,-1,2,0, 1,-1,-2,0, 1,1,-2,0]) });
  Object.assign(slope.clusters[0], { aabbMin: slopeBox.bboxMin, aabbMax: slopeBox.bboxMax });
  const slopeMat = eng3.renderer.addMaterial({ ...plain, baseColor: [0.2, 0.2, 0.2, 1], emissive: [0, 0, 0] }, []);
  const hdrFrame = async () => {
    for (let i = 0; i < 2; i++) eng3.step(0.016);
    const w = eng3.renderer.hdrTex.width, h = eng3.renderer.hdrTex.height, bytesPerRow = Math.ceil((w * 8) / 256) * 256;
    const buf = dev3.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev3.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: eng3.renderer.hdrTex }, { buffer: buf, bytesPerRow }, [w, h]);
    dev3.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const px = new Uint16Array(buf.getMappedRange());
    return Array.from({ length: w * h }, (_, i) => half(px[(Math.floor(i / w) * bytesPerRow) / 2 + (i % w) * 4 + 3]));
  };
  for (let i = 0; i < 40; i++) eng3.step(0.1); // the particles burn out
  const slopes = [0, 1, 2].map((detail) => { // 0 stays a mesh
    const mesh = eng3.renderer.registerMesh(slope, [slopeMat]);
    return { detail, mesh, overlap: 0 };
  });
  for (const o of slopes) {
    if (o.detail) imp3.bakeMesh(o.mesh, { switchDist: 3, detail: o.detail });
    o.masks = [];
    for (const deg of [0, 10, 20, 30]) {
      const a = (deg * Math.PI) / 180;
      eng3.camera.position.set([4.1 * Math.sin(a), 2.87, 4.1 * Math.cos(a)]);
      const empty = await hdrFrame();
      const ent = eng3.spawn(o.mesh, { position: [0, 0, 0] });
      o.masks.push((await hdrFrame()).map((v, i) => Math.abs(v - empty[i]) > 0.3));
      if ((await impostorCount(imp3, dev3)) !== (o.detail ? 1 : 0)) errors.push('Slanted wall, detail ' + o.detail + ': wrong impostor count');
      eng3.scene.despawn(ent);
    }
    // Shared pixels / all pixels of the impostor and the mesh, mean of the four views
    o.masks.forEach((m, k) => {
      const ref = slopes[0].masks[k];
      o.overlap += m.filter((v, i) => v && ref[i]).length / Math.max(1, m.filter((v, i) => v || ref[i]).length) / 4;
    });
    if (o.detail) imp3.freeMesh(o.mesh);
  }
  // Measured: 0.79 with the height atlas, 0.67 without it
  if (!slopes.every((o) => o.overlap > 0.74)) errors.push('Impostor of a slanted wall must cover its mesh, overlap: ' + slopes.map((o) => o.overlap.toFixed(3)));
  eng3.camera.position.set([0, 8, 0]);
  imp3.bakeMesh(farMesh, { switchDist: 4 });
  eng3.spawn(farMesh, { position: [0, 0, 0] });
  for (let i = 0; i < 40; i++) eng3.step(0.1); // the particles burn out
  expectAlpha('impostor', await hdrCentre(), 0.3);
  if (!(await impostorCount(imp3, dev3))) errors.push('HDR alpha: the impostor was not drawn');

  // Stage 1 & 3: PostFX tonemaps once at internal viewport before FXAA; targets stay allocated at max canvas size across setRenderScale
  eng3.renderer.setRenderScale(0.5);
  const pfx3 = await eng3.use(new mod.PostFXPlugin({ fxaa: true, gtao: false, contactShadows: false, bloom: false }));
  if (!pfx3.toneTex || pfx3.toneTex.width !== eng3.renderer.width || pfx3.toneTex.height !== eng3.renderer.height) {
    errors.push('PostFX toneTex missing or not allocated at max canvas width x height');
  } else {
    const recPasses = (fxaa) => {
      pfx3.fxaa = fxaa;
      const passes = [], enc = dev3.createCommandEncoder(), orig = enc.beginRenderPass.bind(enc);
      enc.beginRenderPass = (desc) => { passes.push(desc); return orig(desc); };
      const sw = eng3.renderer.context.getCurrentTexture().createView();
      const qs = adapter.features.has('timestamp-query') ? dev3.createQuerySet({ type: 'timestamp', count: 2 }) : null;
      pfx3.onPostProcess(enc, eng3.renderer.hdrTex, eng3.renderer.depthTex, sw, eng3.camera, qs);
      dev3.queue.submit([enc.finish()]);
      qs?.destroy();
      return { passes, hasTs: !!qs };
    };
    const pOn = recPasses(true), pOff = recPasses(false);
    if (pOn.passes.length !== 2) errors.push('PostFX fxaa=true expected 2 render passes, got ' + pOn.passes.length);
    else if (pOn.hasTs && (pOn.passes[0].timestampWrites || pOn.passes[1].timestampWrites?.endOfPassWriteIndex !== 1)) {
      errors.push('PostFX fxaa=true must record endOfPassWriteIndex=1 on pass 2 only');
    }
    if (pOff.passes.length !== 1) errors.push('PostFX fxaa=false expected 1 render pass, got ' + pOff.passes.length);
    else if (pOff.hasTs && pOff.passes[0].timestampWrites?.endOfPassWriteIndex !== 1) {
      errors.push('PostFX fxaa=false must record endOfPassWriteIndex=1 on its single pass');
    }
    const samplePfx = async (fxaa) => { pfx3.fxaa = fxaa; return (await readCanvasPixels(eng3, [[0.5, 0.5]]))[0]; };
    const pxOn = await samplePfx(true), pxOff = await samplePfx(false);
    if (pxOff[0] < 20 || Math.abs(pxOn[0] - pxOff[0]) > 3) {
      errors.push('PostFX fxaa=true vs false pixel mismatch: ' + pxOn[0] + ' vs ' + pxOff[0]);
    }
  }

  // Stage 1b: OceanWaterPlugin uses hardware read-only depthStencilAttachment and skips render pass when no water is in view
  const { OceanWaterPlugin } = await import('/examples/open-world-racing/ocean-water.js');
  const ocean = await eng3.use(new OceanWaterPlugin('sunset'));
  const countOceanPasses = (pos, tgt, far) => {
    eng3.camera.far = far;
    eng3.camera.position.set(pos);
    eng3.camera.target.set(tgt);
    eng3.camera.updateMatrices();
    const passes = [], enc = dev3.createCommandEncoder(), orig = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (desc) => { passes.push(desc); return orig(desc); };
    ocean.onAfterOpaque(enc, eng3.renderer.hdrTex.createView(), eng3.renderer.depthTex, eng3.scene, eng3.camera, 0.016);
    dev3.queue.submit([enc.finish()]);
    return passes;
  };
  if (countOceanPasses([0, 10, 0], [0, 30, -1], 500).length !== 0) {
    errors.push('OceanWaterPlugin drew water when camera looked straight up into sky');
  }
  if (countOceanPasses([60, 8, 272], [60, 2, 272], 25).length !== 0) {
    errors.push('OceanWaterPlugin drew water when camera looked down at dry inland downtown road');
  }
  const coastPasses = countOceanPasses([380, 6, 40], [520, 0, 40], 1650);
  if (coastPasses.length !== 1 || !coastPasses[0].depthStencilAttachment?.depthReadOnly) {
    errors.push('OceanWaterPlugin coastal view expected 1 render pass with depthReadOnly=true');
  }
  ocean.enabled = false;

  // Stage 2: Far shadow cascade cache (0+1, 0+2, 0+1, 0), honest frozen UBO matrices on skipped cascades, and full resets
  const csm3 = await eng3.use(new mod.CSMPlugin({ mapSize: 512, splits: [18, 68, 220] }));
  eng3.renderer.setRenderScale(1.0);
  eng3.camera.far = 400;
  eng3.camera.fov = 60;
  eng3.renderer.sunDir.set([0.4, 0.85, 0.35]);
  const moveCam = (x, z, tx = x, tz = z - 40) => {
    let uboF32 = null;
    const origWB = dev3.queue.writeBuffer.bind(dev3.queue);
    dev3.queue.writeBuffer = (buf, off, data, ...rest) => {
      if (buf === eng3.renderer.frameUbo && off === 0) {
        const ab = ArrayBuffer.isView(data) ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) : data.slice(0);
        uboF32 = new Float32Array(ab);
      }
      return origWB(buf, off, data, ...rest);
    };
    eng3.camera.position.set([x, 6, z]);
    eng3.camera.target.set([tx, 2, tz]);
    eng3.step(0.016);
    dev3.queue.writeBuffer = origWB;
    return {
      draws: eng3.renderer.stats.shadowDrawCalls,
      m1: uboF32.slice(64, 80),
      m2: uboF32.slice(80, 96),
    };
  };
  const sameMat = (a, b) => a.every((v, i) => v === b[i]);
  const f0 = moveCam(0, 0);
  const f1 = moveCam(0.3, -0.4);   // 0+1: m1 updates, m2 stays frozen
  const f2 = moveCam(0.6, -0.8);   // 0+2: m1 stays frozen, m2 updates
  const f3 = moveCam(0.9, -1.2);   // 0+1: m1 updates, m2 stays frozen
  const f4 = moveCam(1.2, -1.6);   // 0:   both m1 and m2 stay frozen
  if (f0.draws !== 3) errors.push('CSM initial reset frame expected 3 cascade draws, got ' + f0.draws);
  const sched = [f1.draws, f2.draws, f3.draws, f4.draws].join(',');
  if (sched !== '2,2,2,1') errors.push('CSM 4-frame schedule expected 2,2,2,1 shadow draws, got ' + sched);
  if (!sameMat(f0.m2, f1.m2) || sameMat(f0.m1, f1.m1)) errors.push('CSM step 0+1 must freeze cascade 2 UBO matrix and update cascade 1');
  if (!sameMat(f1.m1, f2.m1) || sameMat(f1.m2, f2.m2)) errors.push('CSM step 0+2 must freeze cascade 1 UBO matrix and update cascade 2');
  if (!sameMat(f3.m1, f4.m1) || !sameMat(f2.m2, f4.m2)) errors.push('CSM step 0-only must freeze both cascade 1 and cascade 2 UBO matrices');

  // Reset checks: teleport, sun change, canvas resize, and shadow texture rebuild
  if (moveCam(120, -180).draws !== 3) errors.push('CSM teleport did not trigger full 3-cascade reset');
  moveCam(120.2, -180.2);
  eng3.renderer.sunDir.set([-0.6, 0.5, -0.5]);
  if (moveCam(120.4, -180.4).draws !== 3) errors.push('CSM sun direction change did not trigger full 3-cascade reset');
  moveCam(120.6, -180.6);
  eng3.resize(200, 140);
  if (moveCam(120.8, -180.8).draws !== 3) errors.push('CSM canvas resize did not trigger full 3-cascade reset');
  moveCam(121.0, -181.0);
  csm3.invalidate?.();
  if (moveCam(121.2, -181.2).draws !== 3) errors.push('CSM invalidate() did not trigger full 3-cascade reset');

  // Stage 3: Hitch-free setRenderScale keeps all GPUTextures intact and clamps viewport edges with zero outside-viewport bleed
  {
    const r3 = eng3.renderer;
    r3.setRenderScale(1.0);
    eng3.step(0.016);
    const snapTex = () => [r3.depthTex, r3.visTex, r3.hdrTex, r3.hizTex, pfx3.toneTex, pfx3.aoTex];
    const tBefore = snapTex();
    for (const sc of [0.5, 0.72, 0.4, 1.0]) {
      r3.setRenderScale(sc);
      eng3.step(0.016);
      const tNow = snapTex();
      if (tNow.some((t, i) => t !== tBefore[i])) {
        errors.push('setRenderScale(' + sc + ') reallocated render target texture(s) instead of using viewport/scissor');
        break;
      }
    }

    // Fill full [width, height] hdrTex & toneTex with blazing white emissive [20, 20, 20] at scale 1.0,
    // then switch to scale 0.5 with a dark scene + bloom + fxaa + gtao and verify bottom/right edge pixels do not bleed white!
    pfx3.bloom = true; pfx3.gtao = true; pfx3.fxaa = true;
    const blazingMat = r3.addMaterial({ ...plain, baseColor: [1, 1, 1, 1], emissive: [20, 20, 20] }, []);
    const dimMat = r3.addMaterial({ ...plain, baseColor: [0.04, 0.04, 0.04, 1], emissive: [0, 0, 0] }, []);
    eng3.camera.position.set([0, 6, 0]);
    eng3.camera.target.set([0, 0, 0]);
    r3.setRenderScale(1.0);
    const bigWhite = eng3.spawn(whiteMesh, { position: [0, 0, 0], scale: 20, material: blazingMat });
    eng3.step(0.016);
    eng3.scene.despawn(bigWhite);

    r3.setRenderScale(0.5);
    const bigDim = eng3.spawn(whiteMesh, { position: [0, 0, 0], scale: 20, material: dimMat });
    eng3.step(0.016);
    const [cPx, cornerPx, rightPx] = await readCanvasPixels(eng3, [[0.5, 0.5], [0.99, 0.99], [0.99, 0.5]]);
    const centerL = cPx[0], cornerL = cornerPx[0], rightL = rightPx[0];
    if (cornerL > centerL + 12 || rightL > centerL + 12) {
      errors.push('Outside-viewport bright pixels bled into scaled edge: center=' + centerL + ', right=' + rightL + ', corner=' + cornerL);
    }
    eng3.scene.despawn(bigDim);
  }

  // Stage 4: TAAPlugin jittered vs unjittered matrices, per-entity motion vectors, meshDepthTex terrain guard, and AO->TAA->Bloom->Tonemap upscale
  {
    const r3 = eng3.renderer;
    r3.setRenderScale(0.5);
    if (!mod.TAAPlugin) {
      errors.push('TAAPlugin not exported from Modern Pack');
    } else {
      const taa3 = await eng3.use(new mod.TAAPlugin());
      eng3.camera.position.set([0, 2, 8]);
      eng3.camera.target.set([0, 0.5, 0]);
      const capFrameUbo = () => {
        let ubo = null;
        const orig = dev3.queue.writeBuffer.bind(dev3.queue);
        dev3.queue.writeBuffer = (buf, off, data, ...rest) => {
          if (buf === r3.frameUbo && off === 0) {
            const ab = ArrayBuffer.isView(data) ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) : data.slice(0);
            ubo = new Float32Array(ab);
          }
          return orig(buf, off, data, ...rest);
        };
        eng3.step(0.016);
        dev3.queue.writeBuffer = orig;
        return ubo;
      };
      const u0 = capFrameUbo();
      const unjit0 = Float32Array.from(r3.unjitViewProj);
      const u1 = capFrameUbo();
      const jitVP0 = u0.slice(0, 16), jitVP1 = u1.slice(0, 16), prevVP1 = u1.slice(16, 32);
      if (jitVP0.every((v, i) => v === jitVP1[i])) errors.push('TAA must jitter frame.viewProj across consecutive frames');
      if (!prevVP1.every((v, i) => v === jitVP0[i])) errors.push('Hi-Z frame.prevViewProj must hold previous frame JITTERED viewProj');
      if (!r3.prevUnjitViewProj.every((v, i) => v === unjit0[i])) errors.push('renderer.prevUnjitViewProj must hold UNJITTERED previous viewProj');
      if (jitVP0.every((v, i) => v === unjit0[i])) errors.push('frame.viewProj must differ from unjittered camera.viewProj when TAA is active');
      if (!taa3.outputTex || taa3.outputTex.width !== r3.width || taa3.outputTex.height !== r3.height) {
        errors.push('TAA outputTex must match full canvas size');
      }

      // Spawn a moving mesh across the center of view and verify velTex records non-zero horizontal velocity at center pixel
      const mover = eng3.spawn(whiteMesh, { position: [-0.8, 0.5, 0], scale: 0.6 });
      eng3.step(0.016);
      eng3.scene.setPosition(mover, 0.4, 0.5, 0);
      eng3.step(0.016);
      const readVelCenter = async () => {
        const cx = r3.renderW >> 1, cy = r3.renderH >> 1;
        const vb = dev3.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = dev3.createCommandEncoder();
        enc.copyTextureToBuffer({ texture: taa3.velTex, origin: [cx, cy] }, { buffer: vb, bytesPerRow: 256 }, [1, 1]);
        dev3.queue.submit([enc.finish()]);
        await vb.mapAsync(GPUMapMode.READ);
        const h16 = new Uint16Array(vb.getMappedRange()).slice(0, 4);
        const res = [...h16].map(half);
        vb.unmap(); vb.destroy();
        return res;
      };
      const velMesh = await readVelCenter();
      if (!(Math.abs(velMesh[0]) > 0.02)) {
        errors.push('TAA velTex did not capture moving entity horizontal motion vector: vx=' + velMesh[0]);
      }

      // Now attach a custom onAfterOpaque pass that writes closer depth over center (like terrain/grass) WITHOUT updating visTex;
      // while the behind-terrain mesh moves again, meshDepthTex != depthTex must reject the mesh motion vector (vx ~ 0)!
      const dPipe = await dev3.createRenderPipelineAsync({
        layout: 'auto',
        vertex: {
          module: dev3.createShaderModule({ code: '@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));return vec4f(p[i],0.95,1);}' }),
          entryPoint: 'vs',
        },
        fragment: {
          module: dev3.createShaderModule({ code: '@fragment fn fs()->@location(0) vec4f{return vec4f(0.2,0.3,0.2,0.2);}' }),
          entryPoint: 'fs',
          targets: [{ format: 'rgba16float' }],
        },
        primitive: { topology: 'triangle-list' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
      });
      const fakeTerrain = {
        enabled: true,
        onAfterOpaque(enc, tv, dt) {
          if (!this.enabled) return;
          const p = enc.beginRenderPass({
            colorAttachments: [{ view: tv, loadOp: 'load', storeOp: 'store' }],
            depthStencilAttachment: { view: dt.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
          });
          p.setPipeline(dPipe); p.draw(3); p.end();
        },
      };
      await eng3.use(fakeTerrain);
      eng3.scene.setPosition(mover, -0.8, 0.5, 0);
      eng3.step(0.016);
      fakeTerrain.enabled = false;
      eng3.scene.despawn(mover);
      const velCovered = await readVelCenter();
      if (Math.abs(velCovered[0]) > 0.002) {
        errors.push('TAA used behind-terrain visTex entity motion despite depth overwrite: vx=' + velCovered[0]);
      }

      // Verify fallback path when taa3.enabled = false restores PostFX FXAA seamlessly
      taa3.enabled = false;
      eng3.step(0.016);
      taa3.enabled = true;
      eng3.step(0.016);
    }
  }

  // Stage 5: ClusteredLightsPlugin illuminates surfaces from light index > 64 and enforces spotlight cones within 8-storage-buffer WebGPU 1.0 limit
  {
    if (!mod.ClusteredLightsPlugin) {
      errors.push('ClusteredLightsPlugin not exported from Modern Pack');
    } else {
      const cl3 = await eng3.use(new mod.ClusteredLightsPlugin({ maxLights: 512 }));
      eng3.renderer.setRenderScale(1.0);
      eng3.renderer.sunIntensity = 0;
      eng3.renderer.ambientIntensity = 0;
      eng3.camera.position.set([50, 7, 0.1]);
      eng3.camera.target.set([50, 0, 0]);
      const testFloor = eng3.spawn(whiteMesh, { position: [50, 0, 0], castShadow: false });
      eng3.renderer.clearPointLights();
      // Fill first 120 slots (> 64 legacy UBO cap!) with distant lights that do not reach (50,0,0)
      for (let i = 0; i < 120; i++) {
        eng3.addPointLight([400 + i * 2, 10, 400], [0, 0, 1], 100, 15);
      }
      // Light #120: bright green spotlight at (50, 0.35, 0) pointing UPWARD [0, +1, 0] (shares floor froxel, so per-pixel cone must reject it!)
      eng3.addPointLight([50, 0.35, 0], [0, 1, 0], 600, 25, { dir: [0, 1, 0], innerCos: 0.86, outerCos: 0.35 });
      // Light #121: warm red spotlight at (50, 5, 0) pointing DOWNWARD [0, -1, 0] — must light floor even though index 121 >> 64!
      const downId = eng3.addPointLight([50, 5, 0], [1, 0.1, 0.05], 320, 25, { dir: [0, -1, 0], innerCos: 0.86, outerCos: 0.30, softBias: 1.0 });

      const pxLit = await hdrCentre(2);
      if (!(pxLit[0] > 0.12 && pxLit[1] < pxLit[0] * 0.25)) {
        errors.push('Clustered spotlight #121 failed to light floor or upward cone #120 leaked green: rgb=' + pxLit.slice(0, 3).map((v) => v.toFixed(3)));
      }

      // Disabling ClusteredLightsPlugin falls back to legacy 64-light UBO (where index 121 is beyond 64 -> dark floor)
      cl3.setEnabled(false);
      const pxLegacy = await hdrCentre(2);
      if (!(pxLegacy[0] < 0.02)) {
        errors.push('ClusteredLightsPlugin fallback to 64-light UBO did not deactivate clustered buffer: r=' + pxLegacy[0]);
      }
      cl3.setEnabled(true);
      eng3.removePointLight(downId);
      eng3.renderer.clearPointLights();
      eng3.scene.despawn(testFloor);
    }
  }

  // Stage 6: SSRPlugin tile-culls 8x8 reflective tiles, skips dry frames, reflects previous HDR <= 14.0, and preserves HDR alpha
  {
    if (!mod.SSRPlugin) {
      errors.push('SSRPlugin not exported from Modern Pack');
    } else {
      const ssr3 = await eng3.use(new mod.SSRPlugin());
      if (!eng3.renderer.normalTex) {
        errors.push('requiresNormals did not allocate renderer.normalTex');
      }
      const readSsrTiles = async () => {
        const b = dev3.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = dev3.createCommandEncoder();
        enc.copyBufferToBuffer(ssr3.indirectArgsBuf, 0, b, 0, 16);
        dev3.queue.submit([enc.finish()]);
        await b.mapAsync(GPUMapMode.READ);
        const cnt = new Uint32Array(b.getMappedRange())[1];
        b.unmap(); b.destroy();
        return cnt;
      };

      eng3.renderer.sunIntensity = 1.0;
      eng3.renderer.ambientIntensity = 0.2;
      eng3.camera.position.set([80, 2.0, 5.5]);
      eng3.camera.target.set([80, 0.4, -2.0]);
      const dryFloor = eng3.spawn(whiteMesh, { position: [80, 0, 0], scale: 3.0, castShadow: false });
      const neonWall = eng3.spawn(whiteMesh, {
        position: [80, 2.0, -3.2], euler: [Math.PI / 2, 0, 0], scale: 1.5,
        material: eng3.renderer.addMaterial({ ...plain, baseColor: [0, 0, 0, 1], emissive: [40, 0.5, 0.5] }, []),
        castShadow: false,
      });

      // Dry state (wetness = 0, no reflective materials): SSR pass must skip completely
      ssr3.wetness = 0;
      ssr3.allowDryClearcoat = false;
      eng3.step(0.016);
      if (ssr3.lastActive !== false) {
        errors.push('SSRPlugin did not skip pass when dry (wetness=0)');
      }

      // Wet state (wetness = 1), but matte mesh has reflWeight=0: tile-cull compute must emit 0 active tiles!
      ssr3.wetness = 1;
      eng3.step(0.016);
      const matteTiles = await readSsrTiles();
      if (matteTiles !== 0) {
        errors.push('SSRPlugin tile cull emitted active tiles on matte mesh with reflWeight=0: ' + matteTiles);
      }
      const readFloorPx = async (frames = 1) => {
        for (let i = 0; i < frames; i++) eng3.step(0.016);
        const buf = dev3.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = dev3.createCommandEncoder();
        enc.copyTextureToBuffer({ texture: eng3.renderer.hdrTex, origin: [80, 94] }, { buffer: buf, bytesPerRow: 256 }, [1, 1]);
        dev3.queue.submit([enc.finish()]);
        await buf.mapAsync(GPUMapMode.READ);
        const px = [...new Uint16Array(buf.getMappedRange()).slice(0, 4)].map(half);
        buf.unmap(); buf.destroy();
        return px;
      };
      const baseFloorPx = await readFloorPx(1);

      // Now write reflective puddle normal (upward +Y, rough=0.06, reflWeight=0.82) on lower half of screen via custom road-like pass
      const wetRoadPipe = await dev3.createRenderPipelineAsync({
        layout: 'auto',
        vertex: {
          module: dev3.createShaderModule({ code: '@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,0.15));return vec4f(p[i],0.5,1);}' }),
          entryPoint: 'vs',
        },
        fragment: {
          module: dev3.createShaderModule({ code: '@fragment fn fs()->@location(0) vec4f{return vec4f(128.0/255.0,128.0/255.0,0.06,0.82);}' }),
          entryPoint: 'fs',
          targets: [{ format: 'rgba8unorm' }],
        },
        primitive: { topology: 'triangle-list' },
      });
      const fakeWetMask = {
        enabled: true,
        onOpaque(enc) {
          if (!this.enabled) return;
          const rp = enc.beginRenderPass({
            colorAttachments: [{ view: eng3.renderer.normalTex.createView(), loadOp: 'load', storeOp: 'store' }],
          });
          rp.setPipeline(wetRoadPipe); rp.draw(3); rp.end();
        },
      };
      // Insert fakeWetMask BEFORE ssr3 in plugins list so ssr3 sees its normalTex output
      const ssrIdx = eng3.renderer.plugins.indexOf(ssr3);
      eng3.renderer.plugins.splice(ssrIdx, 0, fakeWetMask);

      const reflPx = await readFloorPx(3);
      const activeTiles = await readSsrTiles();
      const totalTiles = Math.ceil(eng3.renderer.renderW / 8) * Math.ceil(eng3.renderer.renderH / 8);
      if (!(activeTiles > 0 && activeTiles < totalTiles)) {
        errors.push('SSRPlugin expected partial 8x8 tile culling (0 < ' + activeTiles + ' < ' + totalTiles + ')');
      }
      if (!(reflPx[0] > baseFloorPx[0] + 0.35 && reflPx[0] <= 14.5)) {
        errors.push('SSRPlugin did not reflect red emissive wall onto wet floor: before=' + baseFloorPx[0].toFixed(3) + ', after=' + reflPx[0].toFixed(3));
      }
      if (Math.abs(reflPx[3] - baseFloorPx[3]) > 0.01) {
        errors.push('SSRPlugin corrupted HDR alpha needed by GI: before=' + baseFloorPx[3].toFixed(3) + ', after=' + reflPx[3].toFixed(3));
      }

      fakeWetMask.enabled = false;
      eng3.renderer.plugins.splice(eng3.renderer.plugins.indexOf(fakeWetMask), 1);
      ssr3.wetness = 0;
      eng3.scene.despawn(dryFloor);
      eng3.scene.despawn(neonWall);
    }
  }

  // Stage 7: VolumetricsPlugin quarter-res 96^3 3D noise, 16-step CSM shafts, closed-form lamp halos, and 24+3-step 3D clouds
  {
    if (!mod.VolumetricsPlugin) {
      errors.push('VolumetricsPlugin not exported from Modern Pack');
    } else {
      const vol3 = await eng3.use(new mod.VolumetricsPlugin({ maxHaloLights: 16 }));
      if (!vol3.noiseTex || vol3.noiseTex.width !== 96 || vol3.noiseTex.depthOrArrayLayers !== 96) {
        errors.push('VolumetricsPlugin must bake a 96x96x96 3D Worley-FBM noise texture');
      }
      if (!vol3.volTex || vol3.volTex.width !== Math.max(2, eng3.renderer.allocW >> 2)) {
        errors.push('VolumetricsPlugin volTex must allocate at 1/4 resolution');
      }
      eng3.renderer.clearPointLights();
      eng3.renderer.sunIntensity = 0;
      eng3.renderer.ambientIntensity = 0;
      eng3.camera.position.set([120, 4, 20]);
      eng3.camera.target.set([120, 4, 0]);
      vol3.fogDensity = 0.006;
      vol3.cloudCoverage = 0.0;
      const noHaloPx = await hdrCentre(2);
      const haloLamp = eng3.addPointLight([120, 5.2, 8], [1.0, 0.65, 0.30], 1400, 46, { dir: [0, -1, 0], innerCos: 0.86, outerCos: 0.30 });
      const withHaloPx = await hdrCentre(2);
      const dR = withHaloPx[0] - noHaloPx[0], dB = withHaloPx[2] - noHaloPx[2];
      if (!(dR > 0.06 && dR > dB * 2.0)) {
        errors.push('VolumetricsPlugin closed-form streetlamp airlight halo missing: dR=' + dR.toFixed(3) + ', dB=' + dB.toFixed(3));
      }
      eng3.removePointLight(haloLamp);
      vol3.enabled = false;
    }
  }

  // Stage 8: Material-flag clearcoat in normalTex.a and noMotionBlur entity flag in TAA velTex
  {
    const ccMat = eng3.renderer.addMaterial({
      baseColor: [0.85, 0.05, 0.05, 1.0],
      emissive: [0, 0, 0],
      metallic: 0.72,
      roughness: 0.16,
      normalScale: 1.0,
      alphaCutoff: 0.5,
      albedoTex: -1,
      normalTex: -1,
      ormTex: -1,
      emissiveTex: -1,
      alphaMode: 0,
      doubleSided: true,
      clearcoat: 1.0,
    }, []);
    const matteMat = eng3.renderer.addMaterial({
      baseColor: [0.3, 0.3, 0.3, 1.0],
      emissive: [0, 0, 0],
      metallic: 0.0,
      roughness: 0.8,
      normalScale: 1.0,
      alphaCutoff: 0.5,
      albedoTex: -1,
      normalTex: -1,
      ormTex: -1,
      emissiveTex: -1,
      alphaMode: 0,
      doubleSided: true,
      clearcoat: 0.0,
    }, []);
    const prevCamMode = eng3.camera.mode;
    eng3.camera.mode = 'fps';
    eng3.renderer.sunIntensity = 3.5;
    eng3.renderer.ambientIntensity = 0.8;
    eng3.camera.position.set([220, 2.6, 5.0]);
    eng3.camera.target.set([220, 0.0, 0.0]);
    const taa8 = eng3.plugins.find((p) => p.velTex);
    const carPanel = eng3.spawn(whiteMesh, { position: [218.2, 0.0, 0.0], scale: [0.28, 1, 0.8], material: ccMat, noMotionBlur: true });
    const roadPanel = eng3.spawn(whiteMesh, { position: [221.8, 0.0, 0.0], scale: [0.28, 1, 0.8], material: matteMat, noMotionBlur: false });
    taa8.motionBlur = 0.75;
    eng3.step(0.016);
    eng3.camera.position.set([220.2, 2.6, 5.0]);
    eng3.camera.target.set([220.2, 0.0, 0.0]);
    eng3.step(0.016);

    // Read normalTex & velTex on lower-middle screen row to verify clearcoat normalTex.a (> 0.10) vs matte (0)
    const rw8 = eng3.renderer.renderW, rh8 = eng3.renderer.renderH;
    const midY = Math.floor(rh8 * 0.62);
    const leftX = Math.floor(rw8 * 0.30), rightX = Math.floor(rw8 * 0.70);
    const nrmBpr = 256;
    const nrmRb = dev3.createBuffer({ size: nrmBpr * 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const velRb = dev3.createBuffer({ size: nrmBpr * 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    {
      const enc = dev3.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: eng3.renderer.normalTex, origin: [leftX, midY, 0] }, { buffer: nrmRb, offset: 0, bytesPerRow: nrmBpr }, [1, 1, 1]);
      enc.copyTextureToBuffer({ texture: eng3.renderer.normalTex, origin: [rightX, midY, 0] }, { buffer: nrmRb, offset: nrmBpr, bytesPerRow: nrmBpr }, [1, 1, 1]);
      enc.copyTextureToBuffer({ texture: taa8.velTex, origin: [leftX, midY, 0] }, { buffer: velRb, offset: 0, bytesPerRow: nrmBpr }, [1, 1, 1]);
      enc.copyTextureToBuffer({ texture: taa8.velTex, origin: [rightX, midY, 0] }, { buffer: velRb, offset: nrmBpr, bytesPerRow: nrmBpr }, [1, 1, 1]);
      dev3.queue.submit([enc.finish()]);
    }
    await Promise.all([nrmRb.mapAsync(GPUMapMode.READ), velRb.mapAsync(GPUMapMode.READ)]);
    const nrmBytes = new Uint8Array(nrmRb.getMappedRange().slice(0));
    nrmRb.unmap(); nrmRb.destroy();
    const velWords = new Uint16Array(velRb.getMappedRange().slice(0));
    velRb.unmap(); velRb.destroy();

    const ccAlpha = nrmBytes[3] / 255;
    const matteAlpha = nrmBytes[nrmBpr + 3] / 255;
    if (!(ccAlpha > 0.06 && matteAlpha < 0.01)) {
      errors.push('Material clearcoat normalTex.a mismatch: clearcoat=' + ccAlpha.toFixed(3) + ', matte=' + matteAlpha.toFixed(3));
    }
    const carVelZSigned = (velWords[2] & 0x8000) !== 0;
    const roadVelZSigned = (velWords[(nrmBpr >> 1) + 2] & 0x8000) !== 0;
    if (!(carVelZSigned && !roadVelZSigned)) {
      errors.push('TAA noMotionBlur entity flag not encoded in velTex.z sign: carSigned=' + carVelZSigned + ', roadSigned=' + roadVelZSigned);
    }
    eng3.scene.despawn(carPanel);
    eng3.scene.despawn(roadPanel);
    eng3.camera.mode = prevCamMode;
  }

  eng3.step(0.016);
  await dev3.queue.onSubmittedWorkDone();

  eng3.dispose();

  // Stage 9: Unified EnvironmentPlugin + Shared WGSL_LIGHTING Parity (Core Mesh vs Road vs Impostor),
  // Ready Brightness (ambientIntensity enters once at bake time), 2-Bounce 3D SH Grid & Shadowed Spotlights
  {
    globalThis.__n3dStage = 'eng9:createEngine';
    const c9 = document.createElement('canvas'); c9.width = 128; c9.height = 96;
    document.body.appendChild(c9);
    const eng9 = await mod.createEngine(c9, {
      maxEntities: 64, maxBones: 8, maxClustersPerFrame: 2048, texSize: 64, maxTexLayers: 32, enableInput: false,
      camera: { fov: 45, near: 0.2, far: 600, mode: 'fps' },
    });
    const r9 = eng9.renderer, dev9 = r9.device;
    dev9.addEventListener('uncapturederror', (e) => errors.push('eng9: ' + (e.error?.message || String(e.error))));
    const origCT9 = dev9.createTexture.bind(dev9);
    dev9.createTexture = (d) => origCT9({ ...d, usage: d.usage | GPUTextureUsage.COPY_SRC });
    const origCB9 = dev9.createBuffer.bind(dev9);
    dev9.createBuffer = (d) => origCB9(d.usage & GPUBufferUsage.MAP_READ ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });

    const { SkyAtmospherePlugin, getSkyShaderWGSL } = await import('/examples/open-world-racing/sky-atmosphere.js');
    const { TerrainRoadPlugin } = await import('/examples/open-world-racing/terrain-road.js');

    // Attach ImpostorPlugin, SSRPlugin, GIPlugin, TerrainRoadPlugin BEFORE EnvironmentPlugin to prove registration-order invariance!
    await eng9.use(new mod.CSMPlugin({ mapSize: 512, splits: [22, 76, 210] }));
    const cl9 = await eng9.use(new mod.ClusteredLightsPlugin({ maxLights: 128 }));
    const imp9 = await eng9.use(new mod.ImpostorPlugin({ grid: 8, atlasSize: 256, maxSlots: 2, maxInstances: 16 }));
    const tr9 = await eng9.use(new TerrainRoadPlugin('sunset', { assetsBase: '/examples/open-world-racing/assets/surfaces' }));
    const sky9 = await eng9.use(new SkyAtmospherePlugin('sunset'));
    sky9.setPreset('sunset', 0.72);
    await eng9.use(new mod.SSRPlugin({ wetness: 0, allowDryClearcoat: false }));
    const gi9 = await eng9.use(new mod.GIPlugin({ enabled: false, fastMode: true }));
    await eng9.use(new mod.PostFXPlugin({ gtao: false, contactShadows: false, bloom: false, fxaa: false, fastMode: true }));
    r9.width = 0;
    eng9.resize(); // recreate hdrTex with COPY_SRC

    const readHdrCenter9 = async (frames = 2) => {
      for (let i = 0; i < frames; i++) eng9.step(0.016);
      const cx = r9.renderW >> 1, cy = r9.renderH >> 1;
      const buf = dev9.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = dev9.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: r9.hdrTex, origin: [cx, cy] }, { buffer: buf, bytesPerRow: 256 }, [1, 1]);
      dev9.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const px = [...new Uint16Array(buf.getMappedRange()).slice(0, 4)].map(half);
      buf.unmap(); buf.destroy();
      return px;
    };

    // Identical grey dielectric material: albedo = [0.5, 0.5, 0.5], roughness = 0.85, metallic = 0.0
    const greyMat9 = r9.addMaterial({
      baseColor: [0.5, 0.5, 0.5, 1.0], emissive: [0, 0, 0], roughness: 0.85, metallic: 0.0,
      normalScale: 1.0, alphaCutoff: 0.5, albedoTex: -1, normalTex: -1, ormTex: -1, emissiveTex: -1,
      alphaMode: 0, doubleSided: true, clearcoat: 0.0,
    }, []);
    const greyQuad9 = r9.registerMesh({
      name: 'grey_parity', bboxMin: [-4, -0.01, -4], bboxMax: [4, 0.01, 4], physCount: 4, cornerCount: 4, triCount: 2,
      isSkinned: false, skinIdx: -1,
      physPositions: new Float32Array([-4,0,-4,0, -4,0,4,0, 4,0,4,0, 4,0,-4,0]),
      physSkinPacked: new Uint32Array([0,255, 0,255, 0,255, 0,255]),
      cornersU32: new Uint32Array([0,127<<8,0,0, 1,127<<8,0,0, 2,127<<8,0,0, 3,127<<8,0,0]),
      clusters: [{
        triCount: 2, materialIdx: 0, lodLevel: 0, lodErrFrac: 0,
        aabbMin: [-4, -0.01, -4], aabbMax: [4, 0.01, 4], coneAxis: [0, 127, 0], coneCutoff: 127,
        activeBones: [], indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
      }],
    }, [greyMat9]);

    // Sunset setup right over the Downtown road lane (x=3.2, z=278, roadY ~ 2.30)
    r9.sunDir.set([-0.84, 0.24, -0.48]);
    r9.sunColor.set([1.0, 0.72, 0.42]);
    r9.sunIntensity = 4.2;
    r9.ambientIntensity = 0.72;
    tr9.enabled = false;
    eng9.camera.position.set([3.2, 11.0, 283.0]);
    eng9.camera.target.set([3.2, 2.30, 278.0]);

    // 9a: Record legacy fallback HDR radiance BEFORE EnvironmentPlugin is attached
    const coreEnt9 = eng9.spawn(greyQuad9, { position: [3.2, 2.30, 278.0], castShadow: false });
    const legacyFallbackPx = await readHdrCenter9(2);

    // Attach EnvironmentPlugin AFTER Impostor/TerrainRoad/SSR/GI!
    if (!mod.EnvironmentPlugin) {
      errors.push('EnvironmentPlugin not exported from Modern Pack');
    } else {
      const env9 = await eng9.use(new mod.EnvironmentPlugin({
        probeSize: 64,
        probes: [],
        skyShaderWGSL: getSkyShaderWGSL(),
        skySource: sky9,
        skipDuringBake: [gi9],
      }));
      env9.bakeSkyLayer();
      const sunsetCorePx = await readHdrCenter9(2);

      // At warm sunset (horizon=[1.05, 0.56, 0.30]), unified Layer 0 makes shadows/grey warmer (R > B), unlike legacy cold blue!
      if (!(sunsetCorePx[0] > sunsetCorePx[2] * 1.15)) {
        errors.push('Stage 1 sunset Layer 0 grey quad must be warm (R > 1.15*B), got rgb=' + sunsetCorePx.slice(0, 3).map((v) => v.toFixed(4)));
      }

      // 9b: Stage 2 Grey Material Parity — Core Mesh vs Road Shader vs 8x8 Octahedral Impostor!
      // 1) Measure Road Shader (TerrainRoadPlugin with uniform grey [0.5, rough=0.85, metal=0.0, N=+Y])
      eng9.scene.setVisible(coreEnt9, false);
      tr9.enabled = true;
      tr9.setWetness(0, 0, false);
      tr9.setGreyCalibrationMode(true);
      const sunsetRoadPx = await readHdrCenter9(2);
      tr9.setGreyCalibrationMode(false);
      tr9.enabled = false;

      // 2) Measure Impostor (ImpostorPlugin baked from the exact same greyQuad9 mesh, switchDist=2 m so it renders as impostor!)
      imp9.bakeMesh(greyQuad9, { switchDist: 2.0 });
      eng9.scene.setVisible(coreEnt9, true);
      const sunsetImpPx = await readHdrCenter9(2);
      if ((await impostorCount(imp9, dev9)) !== 1) {
        errors.push('Stage 2 parity test expected greyQuad9 to render via ImpostorPlugin');
      }
      imp9.freeMesh(greyQuad9);

      const lum = (p) => p[0] * 0.2126 + p[1] * 0.7152 + p[2] * 0.0722;
      const coreL = lum(sunsetCorePx), roadL = lum(sunsetRoadPx), impL = lum(sunsetImpPx);
      const diffCoreRoad = Math.abs(roadL - coreL) / Math.max(coreL, 1e-4);
      const diffCoreImp = Math.abs(impL - coreL) / Math.max(coreL, 1e-4);
      // Thresholds: Core <-> Road <= 1.5% (same f32 WGSL_LIGHTING, only fp16 + sub-pixel worldPos);
      // Core <-> Impostor <= 5.0% (8-bit sRGB albedo +-0.4% + 8-bit 128/255 normal 0.22 deg grazing sunset tilt ~1.6%)
      if (!(diffCoreRoad <= 0.015)) {
        errors.push('Stage 2 Core vs Road grey brightness parity exceeded 1.5%: core=' + sunsetCorePx.slice(0, 3).map((v) => v.toFixed(4)) +
          ', road=' + sunsetRoadPx.slice(0, 3).map((v) => v.toFixed(4)) + ' (diff=' + (diffCoreRoad * 100).toFixed(2) + '%)');
      }
      if (!(diffCoreImp <= 0.05)) {
        errors.push('Stage 2 Core vs Impostor grey brightness parity exceeded 5.0%: core=' + sunsetCorePx.slice(0, 3).map((v) => v.toFixed(4)) +
          ', imp=' + sunsetImpPx.slice(0, 3).map((v) => v.toFixed(4)) + ' (diff=' + (diffCoreImp * 100).toFixed(2) + '%)');
      }

      // 9c: Rule 1 — Surface shaders never multiply/divide envCube by frame.sunColorAmb.w directly
      r9.sunIntensity = 0;
      env9.bakeSkyLayer();
      const pureEnvPx1 = await readHdrCenter9(2);
      // Intercept frameUbo write to double sunColorAmb.w (index 139) WITHOUT rebaking env9: surface output must stay identical!
      const origWB9 = dev9.queue.writeBuffer.bind(dev9.queue);
      dev9.queue.writeBuffer = (buf, off, data, ...rest) => {
        if (buf === r9.frameUbo && off === 0) {
          const copy = new Float32Array(ArrayBuffer.isView(data) ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) : data.slice(0));
          copy[139] *= 2.5;
          return origWB9(buf, off, copy);
        }
        return origWB9(buf, off, data, ...rest);
      };
      const pureEnvPx2 = await readHdrCenter9(1);
      dev9.queue.writeBuffer = origWB9;
      if (Math.abs(lum(pureEnvPx2) - lum(pureEnvPx1)) > 0.002) {
        errors.push('Rule 1 violated: surface shader scaled environment radiance by frame.sunColorAmb.w (' + lum(pureEnvPx1).toFixed(4) + ' vs ' + lum(pureEnvPx2).toFixed(4) + ')');
      }

      // 9d: Stage 4 — Shadowed Spotlight casts real depth shadow behind occluder
      env9.enabled = false;
      r9.ambientIntensity = 0;
      const spotId = eng9.addPointLight([3.2, 7.5, 278.0], [1.0, 0.85, 0.6], 180, 30, { dir: [0, -1, 0], innerCos: 0.88, outerCos: 0.30, softBias: 0.5 });
      env9.enabled = true;
      r9.ambientIntensity = 0.001;
      env9.bakeSkyLayer();
      env9.setSpotShadowsMode('on');
      env9.getStreetlampIndices = () => [spotId];
      env9.getAnchor = () => [3.2, 2.5, 278.0];
      for (let i = 0; i < 15; i++) eng9.step(0.05); // ramp smooth lamp fade weight to 1.0
      const unblockedSpotPx = await readHdrCenter9(2);
      const blocker9 = eng9.spawn(greyQuad9, { position: [3.2, 4.8, 278.0], scale: 0.35 });
      env9.invalidateStaticLampCache();
      const shadowedSpotPx = await readHdrCenter9(3);
      if (!(lum(unblockedSpotPx) > 0.25 && lum(shadowedSpotPx) < lum(unblockedSpotPx) * 0.15)) {
        errors.push('Stage 4 spotlight shadow failed to occlude floor: unblocked=' + lum(unblockedSpotPx).toFixed(4) + ', shadowed=' + lum(shadowedSpotPx).toFixed(4));
      }
      eng9.scene.despawn(blocker9);
      eng9.removePointLight(spotId);
      env9.setSpotShadowsMode('off');

      // 9e: Stage 3 — 2-Bounce 3D L1-SH Light Grid + Interior Point Dilation
      r9.sunIntensity = 4.2;
      r9.ambientIntensity = 0.72;
      env9.bakeSkyLayer();
      const bounceWall9 = eng9.spawn(greyQuad9, {
        position: [3.2, 4.0, 275.4],
        euler: [Math.PI * 0.5, 0, 0],
        scale: 0.6,
        material: r9.addMaterial({ ...plain, baseColor: [0.95, 0.25, 0.10, 1], emissive: [3.5, 0.8, 0.2] }, []),
        castShadow: false,
      });
      const beforeGridPx = await readHdrCenter9(2);
      const gridStats9 = await env9.bakeLightGrid({
        minX: 1.2, maxX: 5.2, minZ: 276.0, maxZ: 280.0, stepXZ: 2.0,
        yLevels: [2.9, 5.2], borderFade: 0.8, passes: 2,
        isPointValid: (x) => x > 1.5, // marks x=1.2 slice as interior building -> filled by 3D dilation!
      });
      const afterGridPx = await readHdrCenter9(2);
      if (!(gridStats9.totalPoints === 18 && gridStats9.invalidPoints === 6 && afterGridPx[0] > beforeGridPx[0] + 0.04)) {
        errors.push('Stage 3 2-bounce SH grid failed to add warm wall bounce or dilate interior cells: beforeR=' +
          beforeGridPx[0].toFixed(4) + ', afterR=' + afterGridPx[0].toFixed(4));
      }
      env9.setLightGridEnabled(false);
      eng9.scene.despawn(bounceWall9);

      // 9e2: Continuous weather drift + rebakeTimeOfDay must NEVER leave dynamic entities invisible in GPU instanceBuf or corrupt unjitViewProj
      {
        const dynCar9 = eng9.spawn(greyQuad9, { position: [3.2, 2.33, 278.0] });
        const slot9 = dynCar9 & 0xfffff;
        const gpuU32 = new Uint32Array(eng9.scene.gpuInstanceBuf);
        env9.probes = [{ p: [3.2, 3.2, 278.0], t: [0, 1], hw: 18, hl: 32, h: 24 }];
        env9.probeCount = 1;
        await env9.setProbeSize(16);
        await env9.setProbeSize(32);
        env9.getDynamicEntityIds = () => [dynCar9];
        eng9.camera.position.set([3.2, 3.2, 281.5]);
        eng9.camera.target.set([3.2, 2.33, 278.0]);
        eng9.step(0.016);
        env9.rebakeTimeOfDay('tod_test');
        if ((gpuU32[slot9 * 20 + 19] & 1) !== 1) {
          errors.push('EnvironmentPlugin rebakeTimeOfDay left dynamic entity invisible in GPU instanceBuf');
        }
        for (let step = 0; step < 20; step++) {
          env9.notifyWeather(1.0 - step * 0.05);
          eng9.step(0.016);
          if ((gpuU32[slot9 * 20 + 19] & 1) !== 1) {
            errors.push('EnvironmentPlugin notifyWeather hid dynamic entity during frame ' + step);
            break;
          }
          for (let k = 0; k < 16; k++) {
            if (Math.abs(r9.unjitViewProj[k] - eng9.camera.viewProj[k]) > 1e-4) {
              errors.push('EnvironmentPlugin corrupted renderer.unjitViewProj during weather step ' + step);
              break;
            }
          }
        }
        const litCarPx = await readHdrCenter9(1);
        if (!(lum(litCarPx) > 0.1)) {
          errors.push('Dynamic entity disappeared after weather/time-of-day rebake: lum=' + lum(litCarPx));
        }
        env9.getDynamicEntityIds = null;
        env9.probes = [];
        env9.probeCount = 0;
        await env9.setProbeSize(16);
        eng9.scene.despawn(dynCar9);
      }

      // 9f: Rule 5 — Disposing EnvironmentPlugin restores exact legacy Core fallback picture
      r9.sunIntensity = 4.2;
      r9.ambientIntensity = 0.72;
      env9.dispose();
      r9.plugins.splice(r9.plugins.indexOf(env9), 1);
      const restoredFallbackPx = await readHdrCenter9(2);
      if (Math.abs(lum(restoredFallbackPx) - lum(legacyFallbackPx)) > 0.005) {
        errors.push('Rule 5 fallback mismatch after EnvironmentPlugin.dispose(): before=' + lum(legacyFallbackPx).toFixed(4) + ', after=' + lum(restoredFallbackPx).toFixed(4));
      }
    }
    eng9.dispose();
  }

  // Also instantiate unminified /src/ modules so WGSL reserved-keyword errors hidden by bundle minification are caught
  {
    globalThis.__n3dStage = 'rawMod:createEngine';
    const rawMod = await import('/src/modules/index.js');
    const cRaw = document.createElement('canvas'); cRaw.width = 64; cRaw.height = 48;
    const eRaw = await rawMod.createEngine(cRaw, { maxEntities: 16, maxBones: 8, maxClustersPerFrame: 1024, texSize: 64, maxTexLayers: 4, enableInput: false });
    eRaw.renderer.device.addEventListener('uncapturederror', (e) => errors.push('raw: ' + (e.error?.message || String(e.error))));
    await eRaw.use(new rawMod.CSMPlugin({ mapSize: 256 }));
    await eRaw.use(new rawMod.ClusteredLightsPlugin({ maxLights: 128 }));
    await eRaw.use(new rawMod.TransparentPlugin({ maxClusters: 64 }));
    await eRaw.use(new rawMod.ParticlePlugin({ maxParticles: 64 }));
    await eRaw.use(new rawMod.ImpostorPlugin({ grid: 4, atlasSize: 128, maxSlots: 1, maxInstances: 8 }));
    await eRaw.use(new rawMod.SSRPlugin());
    await eRaw.use(new rawMod.VolumetricsPlugin({ maxHaloLights: 8 }));
    await eRaw.use(new rawMod.EnvironmentPlugin({ probeSize: 32, probes: [] }));
    await eRaw.use(new rawMod.GIPlugin({ fastMode: true }));
    await eRaw.use(new rawMod.TAAPlugin());
    await eRaw.use(new rawMod.PostFXPlugin({ fastMode: true }));
    eRaw.step(0.016);
    eRaw.dispose();
  }

  return { skipped: false, errors, lostFiredOnDispose, shadersChecked: compShaders.length + 14, adapterLabel };
})()`;

let chromeProc, ws;
let chromeStderr = '';
try {
  chromeProc = spawn(CHROME, getChromeWebGPUArgs(userDataDir, blankUrl, '320,240'), { stdio: ['ignore', 'pipe', 'pipe'] });
  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Timed out waiting for Chrome DevTools:\n${chromeStderr}`)), 15000);
    let resolved = false;
    chromeProc.stderr.on('data', (c) => {
      chromeStderr = (chromeStderr + c.toString('utf8')).slice(-8192);
      if (!resolved) {
        const m = chromeStderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (m) { resolved = true; clearTimeout(timer); resolve(m[1]); }
      }
    });
    chromeProc.on('exit', (code) => {
      if (!resolved) { clearTimeout(timer); reject(new Error(`Chrome exited (${code}): ${chromeStderr}`)); }
    });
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
  if (res.exceptionDetails) {
    let stage = 'unknown';
    try { stage = (await cdp('Runtime.evaluate', { expression: 'globalThis.__n3dStage || "unknown"', returnByValue: true }))?.result?.value || 'unknown'; } catch {}
    const msg = res.exceptionDetails.exception?.description || res.exceptionDetails.text;
    throw new Error(`${msg} (stage: ${stage})\n--- Chrome stderr (tail) ---\n${chromeStderr.trim()}`);
  }
  const out = res.result.value;
  if (out.skipped) {
    if (process.env.NANO3D_REQUIRE_WEBGPU === '1') {
      assert.fail(`WebGPU unavailable: ${out.reason}\n--- Chrome stderr (tail) ---\n${chromeStderr.trim()}`);
    }
    console.log(`  WARN: Headless WebGPU adapter unavailable on this runner (${out.reason}); skipped hardware pass.`);
  } else {
    assert.equal(out.errors.length, 0, `WGSL / WebGPU validation errors:\n${out.errors.join('\n')}`);
    assert.equal(out.lostFiredOnDispose, false, 'dispose() must NOT trigger onDeviceLost callback');
    console.log(`  PASS: All Core + Modern Pack + Compressor WGSL shaders & pipelines compiled and executed cleanly on WebGPU [${out.adapterLabel}] (0 errors)!`);
  }
} finally {
  try { ws?.close(); } catch {}
  try { chromeProc?.kill('SIGKILL'); } catch {}
  try { server?.close(); } catch {}
  try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
}
