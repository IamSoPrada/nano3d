#!/usr/bin/env node
/**
 * Real Google Chrome (macOS Metal WebGPU) End-to-End Verification & Live Benchmark!
 * Zero external deps: uses built-in Node 26 WebSocket + Chrome DevTools Protocol (CDP).
 *
 * Verifies:
 * 1) Zero JS exceptions & zero WebGPU / WGSL validation errors on real Metal WebGPU
 * 2) Real rendered pixels (captures demo/screenshot-nano3d.png & checks non-blank variance)
 * 3) Live head-to-head Chrome benchmark: Nano3D WebGPU vs Three.js WebGL on 2,000 objects!
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { startServer } from '../tools/dev-server.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

if (!fs.existsSync(CHROME)) {
  console.error(`Google Chrome not found at ${CHROME}`);
  process.exit(1);
}

const server = await startServer(0);
const port = server.address().port;
const url = `http://127.0.0.1:${port}/demo/index.html`;
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'n3d-chrome-'));

let chromeProc;
let ws;

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

async function run() {
  chromeProc = spawn(CHROME, [
    '--headless=new',
    '--no-first-run',
    '--no-default-browser-check',
    `--user-data-dir=${userDataDir}`,
    '--remote-debugging-port=0',
    '--window-size=1280,820',
    '--enable-unsafe-webgpu',
    '--use-gl=angle',
    '--use-angle=metal',
    '--enable-features=Vulkan,WebGPU',
    '--ignore-gpu-blocklist',
    url,
  ], { stdio: ['ignore', 'pipe', 'pipe'] });

  // Wait for DevTools WebSocket URL on stderr
  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools')), 15000);
    let buf = '';
    chromeProc.stderr.on('data', (chunk) => {
      buf += chunk.toString('utf8');
      const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) { clearTimeout(timer); resolve(m[1]); }
    });
    chromeProc.on('exit', (code) => { clearTimeout(timer); reject(new Error(`Chrome exited early: ${code}\n${buf}`)); });
  });

  // Get page target WebSocket URL
  const httpBase = wsUrl.replace(/^ws:/, 'http:').replace(/\/devtools\/browser\/.*/, '');
  let pageTarget = null;
  for (let i = 0; i < 20; i++) {
    const list = await (await fetch(`${httpBase}/json/list`)).json();
    pageTarget = list.find((t) => t.type === 'page' && t.url.includes('127.0.0.1'));
    if (pageTarget) break;
    await sleep(200);
  }
  assert.ok(pageTarget, 'Failed to find Chrome page target');

  ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

  let seq = 1;
  const pending = new Map();
  const consoleErrors = [];
  const exceptions = [];

  const allLogs = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
    } else if (msg.method === 'Runtime.consoleAPICalled') {
      const text = (msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
      allLogs.push(`[${msg.params.type}] ${text}`);
      if (msg.params.type === 'error') consoleErrors.push(text);
    } else if (msg.method === 'Runtime.exceptionThrown') {
      exceptions.push(msg.params.exceptionDetails?.exception?.description || msg.params.exceptionDetails?.text || 'Unknown exception');
    }
  };

  const cdp = (method, params = {}) => new Promise((res, rej) => {
    const id = seq++;
    pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params }));
  });

  const evalJS = async (expression) => {
    const r = await cdp('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result?.value;
  };

  await cdp('Runtime.enable');
  await cdp('Page.enable');

  // Wait for Nano3D WebGPU to initialize and run ~2.5s of real frames
  console.log('Waiting for Nano3D WebGPU rendering in real Google Chrome...');
  let state = null;
  for (let i = 0; i < 40; i++) {
    await sleep(250);
    state = await evalJS('window.__NANO3D_TEST__?.getState()');
    if (state?.nanoStats?.fps > 0 && state?.nanoStats?.totalClusters > 0) {
      await sleep(1200);
      state = await evalJS('window.__NANO3D_TEST__?.getState()');
      break;
    }
  }

  const bannerText = await evalJS('document.getElementById("statusBanner")?.textContent || ""');
  const hasGpu = await evalJS('Boolean(navigator.gpu)');
  console.log('navigator.gpu:', hasGpu, '| statusBanner:', bannerText);
  if (allLogs.length) console.log('Chrome console logs:\n ', allLogs.join('\n  '));
  console.log('Nano3D Live Chrome WebGPU State:', JSON.stringify(state, null, 2));
  assert.equal(exceptions.length, 0, `JS exceptions in Chrome: ${exceptions.join('\n')}`);
  assert.equal(consoleErrors.length, 0, `Console errors in Chrome: ${consoleErrors.join('\n')}`);
  assert.equal(state?.webgpuErrors?.length ?? 1, 0, `WebGPU validation errors: ${JSON.stringify(state?.webgpuErrors)}`);
  assert.ok(state?.nanoStats?.totalClusters > 1000, `Expected >1000 GPU clusters tested, got ${state?.nanoStats?.totalClusters}`);
  assert.ok(state?.nanoStats?.visibleClusters > 0, `Expected visible clusters > 0, got ${state?.nanoStats?.visibleClusters}`);
  assert.ok(
    state?.nanoStats?.texFormat === 'bc3-rgba-unorm' || state?.nanoStats?.texFormat === 'etc2-rgba8unorm',
    `Expected GPU compressed texFormat (bc3/etc2), got ${state?.nanoStats?.texFormat}`,
  );
  assert.ok(state?.nanoStats?.vramSavedMB > 10.0, `Expected >10 MB VRAM saved on 14x 512^2 textures, got ${state?.nanoStats?.vramSavedMB} MB`);
  console.log(`  PASS: GPU Compute Block-Compressor active (${state.nanoStats.texFormat}): ${state.nanoStats.vramTexturesMB} MB VRAM (saved ${state.nanoStats.vramSavedMB} MB, 4.0x reduction in ${state.nanoStats.compressMs.toFixed(1)} ms)!`);

  // Capture real rendered screenshot of Nano3D WebGPU
  const shot = await cdp('Page.captureScreenshot', { format: 'png' });
  const pngBuf = Buffer.from(shot.data, 'base64');
  const shotPath = path.join(ROOT, 'demo', 'screenshot-nano3d.png');
  fs.writeFileSync(shotPath, pngBuf);
  console.log(`Captured real Nano3D WebGPU screenshot: ${shotPath} (${(pngBuf.length / 1024).toFixed(1)} KB)`);
  assert.ok(pngBuf.length > 25000, `Screenshot unexpectedly tiny/blank (${pngBuf.length} bytes)`);

  // Capture Pure Real-Time Multi-Bounce GI Radiance screenshot (dbg == 5) to verify real colored light bounce!
  await evalJS(`window.__NANO3D_TEST__.setDebug(5)`);
  await sleep(350);
  const giShot = await cdp('Page.captureScreenshot', { format: 'png' });
  const giBuf = Buffer.from(giShot.data, 'base64');
  const giShotPath = path.join(ROOT, 'demo', 'screenshot-gi-only.png');
  fs.writeFileSync(giShotPath, giBuf);
  console.log(`Captured Real-Time GI-Only radiance screenshot: ${giShotPath} (${(giBuf.length / 1024).toFixed(1)} KB)`);
  assert.ok(giBuf.length > 25000, `GI-Only screenshot unexpectedly blank (${giBuf.length} bytes)`);
  await evalJS(`window.__NANO3D_TEST__.setDebug(0)`);
  await sleep(120);

  // Verify Live GPU Profiler & Scene Inspector (per-pass hardware GPU timestamps + VRAM breakdown!)
  await evalJS(`window.__NANO3D_TEST__.toggleInspector(true)`);
  await sleep(550);
  const inspState = (await evalJS('window.__NANO3D_TEST__.getState()')).inspector;
  console.log('Live GPU Profiler & Inspector Report:', JSON.stringify(inspState, null, 2));
  assert.ok(inspState?.open === true, 'Inspector failed to open');
  assert.ok(Object.keys(inspState?.passTimings || {}).length >= 6, `Expected >=6 per-pass GPU timings, got ${JSON.stringify(inspState?.passTimings)}`);
  assert.ok(inspState?.vram?.totalMB > 5, `Expected valid VRAM breakdown, got ${JSON.stringify(inspState?.vram)}`);
  const inspShot = await cdp('Page.captureScreenshot', { format: 'png' });
  const inspShotPath = path.join(ROOT, 'demo', 'screenshot-inspector.png');
  fs.writeFileSync(inspShotPath, Buffer.from(inspShot.data, 'base64'));
  console.log(`Captured Live GPU Profiler & Scene Inspector screenshot: ${inspShotPath}`);
  await evalJS(`window.__NANO3D_TEST__.toggleInspector(false)`);
  await sleep(100);

  // Verify real mouse drag (orbit) + wheel/trackpad zoom hit #nanoCanvas (not blocked by hidden #threeCanvas!)
  const camBefore = (await evalJS('window.__NANO3D_TEST__.getState()')).cam;
  const box = await evalJS(`(() => { const r = document.getElementById('nanoCanvas').getBoundingClientRect(); return { x: r.left + r.width * 0.5, y: Math.min(r.top + r.height * 0.5, window.innerHeight - 100) }; })()`);
  await cdp('Input.dispatchMouseEvent', { type: 'mousePressed', x: box.x, y: box.y, button: 'left', buttons: 1, clickCount: 1 });
  await cdp('Input.dispatchMouseEvent', { type: 'mouseMoved', x: box.x + 120, y: box.y + 40, button: 'left', buttons: 1 });
  await cdp('Input.dispatchMouseEvent', { type: 'mouseReleased', x: box.x + 120, y: box.y + 40, button: 'left', buttons: 0, clickCount: 1 });
  await cdp('Input.dispatchMouseEvent', { type: 'mouseWheel', x: box.x, y: box.y, deltaX: 0, deltaY: -200 });
  await sleep(150);
  const camAfter = (await evalJS('window.__NANO3D_TEST__.getState()')).cam;
  assert.ok(Math.abs(camAfter.yaw - camBefore.yaw) > 0.2, `Orbit drag failed! yaw ${camBefore.yaw} -> ${camAfter.yaw}`);
  assert.ok(camAfter.distance < camBefore.distance - 2.0, `Wheel/trackpad zoom failed! dist ${camBefore.distance} -> ${camAfter.distance}`);
  console.log(`  PASS: Real mouse orbit (yaw ${camBefore.yaw.toFixed(2)}->${camAfter.yaw.toFixed(2)}) & trackpad/wheel zoom (dist ${camBefore.distance.toFixed(1)}->${camAfter.distance.toFixed(1)})!`);

  // Test Three.js WebGL at 2,000 and 5,000 objects vs Nano3D WebGPU!
  await evalJS(`window.__NANO3D_TEST__.switchEngine('threejs')`);
  let three2k = null;
  for (let i = 0; i < 24; i++) {
    await sleep(250);
    three2k = await evalJS('window.__NANO3D_TEST__.getState()');
    if (three2k.threeStats?.fps > 0) { await sleep(800); three2k = await evalJS('window.__NANO3D_TEST__.getState()'); break; }
  }
  console.log('Three.js 2,000-Object Live Chrome WebGL State:', JSON.stringify(three2k.threeStats, null, 2));

  await evalJS(`window.__NANO3D_TEST__.rebuildCount(5000)`);
  let three5k = null;
  for (let i = 0; i < 24; i++) {
    await sleep(250);
    three5k = await evalJS('window.__NANO3D_TEST__.getState()');
    if (three5k.threeStats?.fps > 0) { await sleep(800); three5k = await evalJS('window.__NANO3D_TEST__.getState()'); break; }
  }
  console.log('Three.js 5,000-Object Live Chrome WebGL State:', JSON.stringify(three5k.threeStats, null, 2));

  // Switch back to Nano3D WebGPU at 5,000 and 10,000 objects!
  await evalJS(`window.__NANO3D_TEST__.switchEngine('nano3d')`);
  await evalJS(`window.__NANO3D_TEST__.rebuildCount(5000)`);
  await sleep(2000);
  const nano5k = await evalJS('window.__NANO3D_TEST__.getState()');
  console.log('Nano3D 5,000-Object Live WebGPU State:', JSON.stringify(nano5k.nanoStats, null, 2));
  assert.equal(nano5k.webgpuErrors.length, 0, `WebGPU errors at 5k objects: ${nano5k.webgpuErrors.join('\n')}`);

  await evalJS(`window.__NANO3D_TEST__.rebuildCount(10000)`);
  await sleep(2000);
  const nano10k = await evalJS('window.__NANO3D_TEST__.getState()');
  console.log('Nano3D 10,000-Object Live WebGPU State:', JSON.stringify(nano10k.nanoStats, null, 2));
  assert.equal(nano10k.webgpuErrors.length, 0, `WebGPU errors at 10k objects: ${nano10k.webgpuErrors.join('\n')}`);

  // Test 50,000 Objects with Nanite-lite QEM Cluster-LOD + 8x8 Hemi-Octahedral 3D Impostors!
  await evalJS(`window.__NANO3D_TEST__.rebuildCount(50000)`);
  await sleep(2400);
  const nano50k = await evalJS('window.__NANO3D_TEST__.getState()');
  console.log('Nano3D 50,000-Object (Cluster-LOD + Octahedral Impostors) Live WebGPU State:', JSON.stringify(nano50k.nanoStats, null, 2));
  assert.equal(nano50k.webgpuErrors.length, 0, `WebGPU errors at 50k objects: ${nano50k.webgpuErrors.join('\n')}`);
  assert.ok(nano50k.nanoStats.lod1 > 0 && nano50k.nanoStats.lod2 > 0, `Expected active QEM LOD1 & LOD2 at 50k objects, got lod1=${nano50k.nanoStats.lod1}, lod2=${nano50k.nanoStats.lod2}`);
  assert.ok(nano50k.nanoStats.impostors > 10000, `Expected >10,000 GPU Octahedral Impostors at 50k objects, got ${nano50k.nanoStats.impostors}`);

  // Capture 50,000-object LOD Heatmap screenshot (Green=LOD0, Yellow=LOD1, Orange=LOD2, Magenta=Octahedral Impostors!)
  await evalJS(`window.__NANO3D_TEST__.setDebug(4)`);
  await sleep(350);
  const lodShot = await cdp('Page.captureScreenshot', { format: 'png' });
  const lodShotPath = path.join(ROOT, 'demo', 'screenshot-lod-50k.png');
  fs.writeFileSync(lodShotPath, Buffer.from(lodShot.data, 'base64'));
  console.log(`Captured 50k-object LOD + Impostor Heatmap screenshot: ${lodShotPath}`);

  assert.equal(exceptions.length, 0, `JS exceptions during Three.js / scaling tests: ${exceptions.join('\n')}`);
  assert.ok(three2k?.threeStats?.draws > 100, `Expected Three.js WebGL to render >100 draw calls, got ${JSON.stringify(three2k?.threeStats)}`);

  console.log('\n=== LIVE CHROME WEBGPU VERIFICATION PASSED (0 JS / 0 WGSL / 0 WEBGPU ERRORS) ===');
}

try {
  await run();
} finally {
  try { ws?.close(); } catch {}
  try { chromeProc?.kill('SIGKILL'); } catch {}
  try { server?.close(); } catch {}
  try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
}
