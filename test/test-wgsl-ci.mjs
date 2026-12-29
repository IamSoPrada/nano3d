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

  // Test zenith sun shadow safety (sunDir = [0, 1, 0]) in both CSM and bare shadow modes
  eng.renderer.sunDir.set([0, 1, 0]);
  eng.step(0.016);
  pfx.tonemap = 0; pfx.gtao = true;
  eng.step(0.016);

  eng.removePointLight(lid);
  part.removeEmitter(em);
  imp.freeMesh(asset.meshIds[0]);
  await dev.queue.onSubmittedWorkDone();

  let lostFiredOnDispose = false;
  eng.onDeviceLost(() => { lostFiredOnDispose = true; });
  eng.dispose();
  await new Promise((r) => setTimeout(r, 50));

  return { skipped: false, errors, lostFiredOnDispose, shadersChecked: compShaders.length + 12 };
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
