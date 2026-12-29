#!/usr/bin/env node
/**
 * Real Apple Metal WebGPU Hardware-Decoded PSNR & Speed Audit for GPUBlockCompressor:
 * Compresses all 14 scene_pack.n3d AVIF textures (albedo, DXT5nm normalXY, ORM, RGBA alpha cutout & OIT shield)
 * directly on GPU into BC3, ETC2-RGBA8, and BC1, samples the hardware-decompressed GPU texture back out,
 * and measures exact real hardware-decoded PSNR (dB), compression ms, and 4x/8x VRAM savings!
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { startServer } from '../tools/dev-server.mjs';

const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const server = await startServer(0);
const port = server.address().port;
const url = `http://127.0.0.1:${port}/demo/index.html`;
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'n3d-comp-'));

let chromeProc, ws;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const IN_PAGE_BENCH = `(async () => {
  const { createEngine, GPUBlockCompressor, decodeN3D } = await import('/dist/nano3d-modern.min.js');
  const ab = await (await fetch('/demo/assets/scene_pack.n3d')).arrayBuffer();
  const decoded = await decodeN3D(ab);

  const canvas = document.createElement('canvas');
  canvas.width = 64; canvas.height = 64;

  const READ_WGSL = \`
    @group(0) @binding(0) var srcArr: texture_2d_array<f32>;
    @group(0) @binding(1) var<uniform> params: vec4u;
    @group(0) @binding(2) var<storage, read_write> outPx: array<u32>;
    @compute @workgroup_size(8, 8)
    fn read_cs(@builtin(global_invocation_id) gid: vec3u) {
      if (gid.x >= params.y || gid.y >= params.y) { return; }
      let c = clamp(textureLoad(srcArr, vec2i(gid.xy), i32(params.x), 0), vec4f(0.0), vec4f(1.0));
      let r = u32(round(c.r * 255.0));
      let g = u32(round(c.g * 255.0));
      let b = u32(round(c.b * 255.0));
      let a = u32(round(c.a * 255.0));
      outPx[gid.y * params.y + gid.x] = r | (g << 8u) | (b << 16u) | (a << 24u);
    }
  \`;

  async function readLayerPixels(device, texArray, layer, sz) {
    const mod = device.createShaderModule({ code: READ_WGSL });
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'read_cs' } });
    const ubo = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ubo, 0, new Uint32Array([layer, sz, 0, 0]));
    const bytes = sz * sz * 4;
    const dst = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const rd = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: texArray.createView({ dimension: '2d-array' }) },
        { binding: 1, resource: { buffer: ubo } },
        { binding: 2, resource: { buffer: dst } },
      ],
    });
    const enc = device.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(pipe); cp.setBindGroup(0, bg);
    cp.dispatchWorkgroups(Math.ceil(sz / 8), Math.ceil(sz / 8));
    cp.end();
    enc.copyBufferToBuffer(dst, 0, rd, 0, bytes);
    device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const out = new Uint8Array(rd.getMappedRange().slice(0));
    rd.unmap(); ubo.destroy(); dst.destroy(); rd.destroy();
    return out;
  }

  function psnr(ref, dec, usage, hasAlpha, dxt5nm) {
    const n = ref.length / 4;
    let sse = 0, ch = 0;
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      if (usage === 1) {
        // Normal map: compare (Nx, Ny) — with DXT5nm, GPU decodes Nx in A (o+3) and Ny in G (o+1)!
        const dx = ref[o] - (dxt5nm ? dec[o + 3] : dec[o]);
        const dy = ref[o + 1] - dec[o + 1];
        sse += dx * dx + dy * dy;
        ch += 2;
      } else {
        const cMax = hasAlpha ? 4 : 3;
        for (let c = 0; c < cMax; c++) { const d = ref[o + c] - dec[o + c]; sse += d * d; }
        ch += cMax;
      }
    }
    const mse = sse / Math.max(1, ch);
    return mse < 1e-6 ? 99.0 : +(10 * Math.log10((255 * 255) / mse)).toFixed(2);
  }

  // First grab ground-truth uncompressed RGBA8 pixels via Nano3D without compressor
  const refEng = await createEngine(canvas, { maxEntities: 16, maxBones: 16, maxClustersPerFrame: 1024, texSize: 512, maxTexLayers: 16, enableInput: false });
  const refPixels = [];
  for (let i = 0; i < decoded.textures.length; i++) {
    const layer = await refEng.renderer.uploadTextureBlob(decoded.textures[i]);
    refPixels.push(await readLayerPixels(refEng.renderer.device, refEng.renderer.texArray, layer, 512));
  }
  const rawVramMB = refEng.renderer.stats.vramTexturesMB;
  const supportsBC = refEng.renderer.supportsBC;
  const supportsETC2 = refEng.renderer.supportsETC2;
  refEng.dispose();

  const results = { supportsBC, supportsETC2, rawVramMB, formats: {} };
  const testFmts = [];
  if (supportsBC) testFmts.push('bc3', 'bc1');
  if (supportsETC2) testFmts.push('etc2');

  for (const fmt of testFmts) {
    const errors = [];
    const eng = await createEngine(canvas, { maxEntities: 16, maxBones: 16, maxClustersPerFrame: 1024, texSize: 512, maxTexLayers: 16, enableInput: false });
    eng.renderer.device.addEventListener('uncapturederror', (e) => errors.push(e.error?.message || String(e.error)));
    await eng.use(new GPUBlockCompressor({ format: fmt }));
    const t0 = performance.now();
    for (let i = 0; i < decoded.textures.length; i++) {
      await eng.renderer.uploadTextureBlob(decoded.textures[i]);
    }
    await eng.renderer.device.queue.onSubmittedWorkDone();
    const totalGpuMs = +(performance.now() - t0).toFixed(2);

    const perTex = [];
    for (let i = 0; i < decoded.textures.length; i++) {
      const dec = await readLayerPixels(eng.renderer.device, eng.renderer.texArray, i, 512);
      const t = decoded.textures[i];
      // For BC1 (no alpha), evaluate RGB channels only
      const score = psnr(refPixels[i], dec, t.usage, fmt === 'bc1' ? false : t.hasAlpha, eng.renderer.dxt5nm);
      perTex.push({ id: i, usage: t.usage, hasAlpha: t.hasAlpha, psnr_db: score });
    }
    const minPsnr = Math.min(...perTex.map((x) => x.psnr_db));
    const avgPsnr = +(perTex.reduce((s, x) => s + x.psnr_db, 0) / perTex.length).toFixed(2);
    results.formats[fmt] = {
      activeFormat: eng.renderer.texFormat,
      vramMB: eng.renderer.stats.vramTexturesMB,
      vramSavedMB: eng.renderer.stats.vramSavedMB,
      vramRatio: +(rawVramMB / eng.renderer.stats.vramTexturesMB).toFixed(2),
      totalGpuMs,
      minPsnr,
      avgPsnr,
      errors,
      perTex,
    };
    eng.dispose();
  }
  return results;
})()`;

try {
  chromeProc = spawn(CHROME, [
    '--headless=new', '--no-first-run', '--no-default-browser-check',
    `--user-data-dir=${userDataDir}`, '--remote-debugging-port=0', '--window-size=640,480',
    '--enable-unsafe-webgpu', '--use-gl=angle', '--use-angle=metal',
    '--enable-features=Vulkan,WebGPU', '--ignore-gpu-blocklist', url,
  ], { stdio: ['ignore', 'pipe', 'pipe'] });

  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools')), 15000);
    let buf = '';
    chromeProc.stderr.on('data', (c) => {
      buf += c.toString('utf8');
      const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) { clearTimeout(timer); resolve(m[1]); }
    });
  });

  const httpBase = wsUrl.replace(/^ws:/, 'http:').replace(/\/devtools\/browser\/.*/, '');
  let target = null;
  for (let i = 0; i < 20; i++) {
    const list = await (await fetch(`${httpBase}/json/list`)).json();
    target = list.find((t) => t.type === 'page' && t.url.includes('127.0.0.1'));
    if (target) break;
    await sleep(200);
  }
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

  await sleep(600);
  const evalRes = await cdp('Runtime.evaluate', { expression: IN_PAGE_BENCH, awaitPromise: true, returnByValue: true });
  if (evalRes.exceptionDetails) throw new Error(evalRes.exceptionDetails.exception?.description || evalRes.exceptionDetails.text);
  const r = evalRes.result.value;

  console.log(`=== Apple Metal WebGPU GPUBlockCompressor Audit (Raw RGBA8 = ${r.rawVramMB} MB, BC=${r.supportsBC}, ETC2=${r.supportsETC2}) ===`);
  for (const [fmt, info] of Object.entries(r.formats)) {
    console.log(`\n[${fmt.toUpperCase()} -> ${info.activeFormat}]`);
    console.log(`  VRAM: ${info.vramMB} MB (saved ${info.vramSavedMB} MB, ${info.vramRatio}x smaller!) | 14x 512^2 full mips compressed in ${info.totalGpuMs} ms`);
    console.log(`  Hardware-decoded PSNR: avg = ${info.avgPsnr} dB, min = ${info.minPsnr} dB | WebGPU errors = ${info.errors.length}`);
    for (const t of info.perTex) {
      const kind = t.usage === 1 ? 'normal(DXT5nm)' : t.usage === 2 ? 'orm' : t.hasAlpha ? 'albedo+alpha' : 'albedo';
      console.log(`    tex[${String(t.id).padStart(2)}] ${kind.padEnd(15)} -> ${t.psnr_db} dB`);
    }
    assert.equal(info.errors.length, 0, `${fmt} WebGPU errors: ${info.errors.join('\n')}`);
    assert.ok(info.vramRatio >= (fmt === 'bc1' ? 7.9 : 3.9), `${fmt} VRAM ratio too low: ${info.vramRatio}x`);
    assert.ok(info.minPsnr >= 33.0, `${fmt} min hardware PSNR too low: ${info.minPsnr} dB`);
    assert.ok(info.avgPsnr >= 37.0, `${fmt} avg hardware PSNR too low: ${info.avgPsnr} dB`);
  }
  console.log('\n=== GPU BLOCK-COMPRESSOR HARDWARE AUDIT PASSED (0 ERRORS, 4x/8x VRAM, HIGH PSNR) ===');
} finally {
  try { ws?.close(); } catch {}
  try { chromeProc?.kill('SIGKILL'); } catch {}
  try { server?.close(); } catch {}
  try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
}
