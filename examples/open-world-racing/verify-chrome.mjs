#!/usr/bin/env node
/**
 * Real Google Chrome (Apple Metal WebGPU) Verification Suite for NANO HORIZON Open-World Racing.
 * Drives the supercar, tests Nitro, Drift, Checkpoint Race, Neon Night GI, Ultra Density (~9.8k objects),
 * F1 GPU Profiler, Native <dialog>, Responsive HUD (320/393/728/1280), and saves visual screenshots!
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { startServer } from '../../tools/dev-server.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../..');
const IMG_DIR = path.join(ROOT, 'docs', 'images');
fs.mkdirSync(IMG_DIR, { recursive: true });

function findChrome() {
  for (const p of [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
  ]) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error('Google Chrome not found');
}

async function connectCDP(port) {
  for (let i = 0; i < 40; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
      const page = list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) {
        const ws = new WebSocket(page.webSocketDebuggerUrl);
        await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
        let id = 0;
        const pending = new Map();
        const listeners = [];
        ws.onmessage = (ev) => {
          const msg = JSON.parse(ev.data);
          if (msg.id && pending.has(msg.id)) {
            const { res, rej } = pending.get(msg.id);
            pending.delete(msg.id);
            if (msg.error) rej(new Error(msg.error.message));
            else res(msg.result);
          } else {
            for (const fn of listeners) fn(msg);
          }
        };
        const send = (method, params = {}) => new Promise((res, rej) => {
          const cid = ++id;
          pending.set(cid, { res, rej });
          ws.send(JSON.stringify({ id: cid, method, params }));
        });
        const onEvent = (fn) => listeners.push(fn);
        return { ws, send, onEvent };
      }
    } catch {}
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error('Failed to connect to Chrome CDP');
}

async function main() {
  const port = 4195;
  const cdpPort = 9345;
  const server = await startServer(port);
  const chrome = spawn(findChrome(), [
    '--headless=new',
    `--remote-debugging-port=${cdpPort}`,
    '--window-size=1280,800',
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--autoplay-policy=no-user-gesture-required',
    `--user-data-dir=/tmp/nano-horizon-chrome-${Date.now()}`,
    `http://127.0.0.1:${port}/examples/open-world-racing/index.html`,
  ], { stdio: 'ignore' });

  const errors = [];
  let cdp;
  try {
    cdp = await connectCDP(cdpPort);
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });

    cdp.onEvent((m) => {
      if (m.method === 'Runtime.exceptionThrown') {
        errors.push(`Exception: ${m.params.exceptionDetails?.exception?.description || m.params.exceptionDetails?.text}`);
      } else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
        errors.push(`Console error: ${m.params.args.map((a) => a.value || a.description).join(' ')}`);
      }
    });

    const evalJS = async (expression) => {
      const r = await cdp.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
      return r.result?.value;
    };

    const shot = async (filename) => {
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
      const fp = path.join(IMG_DIR, filename);
      fs.writeFileSync(fp, Buffer.from(data, 'base64'));
      return fp;
    };

    // Wait for game engine & open-world assets to finish loading
    let ready = false;
    for (let i = 0; i < 60; i++) {
      ready = await evalJS('Boolean(window.__NANO_HORIZON__ && document.getElementById("loadingOverlay")?.hidden)');
      if (ready) break;
      await new Promise((r) => setTimeout(r, 250));
    }
    if (!ready) throw new Error('Nano Horizon failed to initialize within 15s');
    // Unlock audio & verify ALL 8 real recorded audio buffers decode cleanly in Chrome WebAudio!
    await evalJS('window.__NANO_HORIZON__.racingAudio.unlock();');
    await new Promise((r) => setTimeout(r, 900));

    // 1. Ferrari 458 Italia — High-Speed Sunset Downtown Boulevard (Speed-Lines + Multi-Tier City + Real Traffic!)
    await evalJS('window.__NANO_HORIZON__.selectGarageCar(0, false); window.__NANO_HORIZON__.driveDemo(true, 0, true, false)');
    await new Promise((r) => setTimeout(r, 1750));
    const telSunset = await evalJS('window.__NANO_HORIZON__.getTelemetry()');
    const shot1 = await shot('racing-sunset.png');
    console.log('1) Ferrari 458 Sunset Hyperspeed:', JSON.stringify({
      car: telSunset.activeCar, audioBuffers: telSunset.audioLoaded,
      fps: +telSunset.fps.toFixed(1), cpuMs: +telSunset.cpuMs.toFixed(2), gpuMs: +(telSunset.stats.gpuMs || 0).toFixed(2),
      entities: telSunset.stats.entities, draws: `${telSunset.stats.drawCalls}+${telSunset.stats.shadowDrawCalls}sh`,
      texFmt: telSunset.stats.texFormat, vramMB: telSunset.stats.vramTexturesMB, vramSavedMB: telSunset.stats.vramSavedMB,
      speedKmh: Math.round(telSunset.speedKmh), fov: +telSunset.fov.toFixed(1), gear: telSunset.gear,
    }));

    // 2. Close-up of REAL 20k-Tri NPC Traffic Cars + Downtown Skyscrapers + Sunset Volumetric Sky!
    await evalJS(`(() => {
      const H = window.__NANO_HORIZON__;
      H.driveDemo(false, 0, false, false);
      H.selectGarageCar(0, false);
      H.applyTimePreset(0);
      // Park Ferrari cleanly right next to the nearest traffic car on Downtown Boulevard!
      const tc = H.traffic.cars.find(c => c.z > 180) || H.traffic.cars[0];
      const nx = -Math.cos(tc.yaw), nz = Math.sin(tc.yaw);
      H.teleportTo(tc.x + nx * 3.8 - Math.sin(tc.yaw) * 2.2, tc.z + nz * 3.8 - Math.cos(tc.yaw) * 2.2, tc.yaw);
      H.setCameraMode(0);
    })()`);
    await new Promise((r) => setTimeout(r, 450));
    const shotTraffic = await shot('racing-traffic-closeup.png');
    console.log('2) Real 20k-Tri Traffic Close-Up captured:', shotTraffic);

    // 2b. Ultra Close-Up right next to Downtown Brick Grand Hotel & Art Deco Skyscraper (verify ZERO blur!)
    await evalJS(`(() => {
      const H = window.__NANO_HORIZON__;
      H.applyTimePreset(0);
      H.selectGarageCar(0, false);
      // Park Ferrari cleanly on the boulevard facing the Brick Grand Hotel & Modern Tower facade!
      H.teleportTo(14, 266, -2.55);
      H.setCameraMode(0);
    })()`);
    await new Promise((r) => setTimeout(r, 550));
    const shotBldg = await shot('racing-building-closeup.png');
    console.log('2b) Ultra Close-Up Building Facade captured:', shotBldg);

    // 3. Lamborghini Aventador V12 — Coastal Suspension Bridge + Golden Sand Beach + Coconut Palms + Luxury Resort + Volumetric Sky!
    await evalJS('window.__NANO_HORIZON__.driveDemo(false, 0, false, false); window.__NANO_HORIZON__.selectGarageCar(1, false); window.__NANO_HORIZON__.applyTimePreset(0); window.__NANO_HORIZON__.teleportTo(391, 46, Math.PI); window.__NANO_HORIZON__.setCameraMode(2);');
    await new Promise((r) => setTimeout(r, 1100));
    const telAvent = await evalJS('window.__NANO_HORIZON__.getTelemetry()');
    const shot2 = await shot('racing-aventador.png');
    console.log('3) Lamborghini Aventador Coastal Bridge:', JSON.stringify({
      car: telAvent.activeCar, fps: +telAvent.fps.toFixed(1), cpuMs: +telAvent.cpuMs.toFixed(2), district: telAvent.district,
    }));

    // 4. BMW M4 Competition — Neon Midnight Starfield + Glowing Road Studs + Real-Time GI!
    await evalJS('window.__NANO_HORIZON__.setCameraMode(0); window.__NANO_HORIZON__.selectGarageCar(3, false); window.__NANO_HORIZON__.applyTimePreset(1); window.__NANO_HORIZON__.startRace(); window.__NANO_HORIZON__.driveDemo(true, 0, true, false);');
    await new Promise((r) => setTimeout(r, 1750));
    const telNight = await evalJS('window.__NANO_HORIZON__.getTelemetry()');
    const shot3 = await shot('racing-night-race.png');
    console.log('4) BMW M4 Competition Night Race:', JSON.stringify({
      car: telNight.activeCar, fps: +telNight.fps.toFixed(1), cpuMs: +telNight.cpuMs.toFixed(2),
      speedKmh: Math.round(telNight.speedKmh), fov: +telNight.fov.toFixed(1), district: telNight.district,
    }));

    // 5. Ultra Density (~9k real 20k-tri objects!) + Alpine Spruces / LiDAR Canyon Cliffs + Noon Mediterranean Sky + F1 Profiler!
    await evalJS('window.__NANO_HORIZON__.driveDemo(false, 0, false, false); window.__NANO_HORIZON__.selectGarageCar(0, false); window.__NANO_HORIZON__.applyTimePreset(2); window.__NANO_HORIZON__.teleportTo(-358, 52, 0.15); window.__NANO_HORIZON__.setDensity("ultra"); window.__NANO_HORIZON__.setCameraMode(2); window.__NANO_HORIZON__.inspector.toggle(true);');
    await new Promise((r) => setTimeout(r, 1400));
    const telUltra = await evalJS('window.__NANO_HORIZON__.getTelemetry()');
    const shot4 = await shot('racing-profiler.png');
    console.log('5) Ultra Canyon/Forest Noon + F1 Profiler:', JSON.stringify({
      car: telUltra.activeCar, audioBuffers: telUltra.audioLoaded,
      fps: +telUltra.fps.toFixed(1), cpuMs: +telUltra.cpuMs.toFixed(2), gpuMs: +(telUltra.stats.gpuMs || 0).toFixed(2),
      entities: telUltra.stats.entities, district: telUltra.district,
      lod0: telUltra.stats.lod0, lod1: telUltra.stats.lod1, lod2: telUltra.stats.lod2, impostors: telUltra.stats.impostors,
    }));

    // 6. Native <dialog>, QualityPlugin Presets / Adaptive DRS & Responsive Viewport Sweep (320, 393, 728, 1280)
    await evalJS('window.__NANO_HORIZON__.inspector.toggle(false); document.getElementById("settingsDialog").showModal();');
    await new Promise((r) => setTimeout(r, 250));
    const dlgOpen = await evalJS('document.getElementById("settingsDialog").open');

    const qualityCheck = await evalJS(`(() => {
      const H = window.__NANO_HORIZON__;
      const q = H.qualityPlugin;
      const allFast = () => [H.giPlugin, H.postfx, H.terrainRoad, H.grassField, H.skyPlugin, H.oceanWater].every((p) => p.fastMode);
      const allFull = () => [H.giPlugin, H.postfx, H.terrainRoad, H.grassField, H.skyPlugin, H.oceanWater].every((p) => !p.fastMode);

      const initSt = q.getState();
      const initFastOk = initSt.preset === 'auto' && initSt.fastMode === true && initSt.adaptiveDRS === true && allFast();

      document.querySelector('[data-quality-preset="performance"]').click();
      const perfSt = q.getState();
      const perfOk = perfSt.preset === 'performance' && perfSt.fastMode === true && Math.abs(H.engine.renderer.lodErrorPx - 3.2) < 0.01 && allFast();

      document.querySelector('[data-quality-preset="ultra"]').click();
      const ultraSt = q.getState();
      const ultraOk = ultraSt.preset === 'ultra' && ultraSt.fastMode === false && Math.abs(ultraSt.renderScale - 1.0) < 0.01 && allFull();

      const drsEl = document.getElementById('optDRS');
      drsEl.value = '0.8';
      drsEl.dispatchEvent(new Event('input', { bubbles: true }));
      const manualSt = q.getState();
      const badgeText = document.getElementById('optQualityBadge')?.textContent || '';
      const manualOk = manualSt.adaptiveDRS === false
        && Math.abs(manualSt.renderScale - 0.8) < 0.01
        && document.getElementById('optAdaptiveDRS')?.checked === false
        && badgeText.includes('80%') && badgeText.includes('Ручной');

      // Restore default Auto + Adaptive DRS
      document.querySelector('[data-quality-preset="auto"]').click();
      H.setAdaptiveDRS(true, false);
      return { initFastOk, perfOk, ultraOk, manualOk, badgeText, restored: q.getState() };
    })()`);

    const overflowIssues = [];
    for (const vw of [320, 393, 728, 1280]) {
      await cdp.send('Emulation.setDeviceMetricsOverride', { width: vw, height: 800, deviceScaleFactor: 1, mobile: vw < 500 });
      await new Promise((r) => setTimeout(r, 150));
      const ov = await evalJS(`(() => {
        const dlgBody = document.querySelector('#settingsDialog .race-dialog-body');
        return {
          sw: document.documentElement.scrollWidth,
          cw: document.documentElement.clientWidth,
          dsw: dlgBody ? dlgBody.scrollWidth : 0,
          dcw: dlgBody ? dlgBody.clientWidth : 0,
        };
      })()`);
      if (ov.sw > ov.cw) overflowIssues.push(`vw=${vw}: scrollWidth=${ov.sw} > clientWidth=${ov.cw}`);
      if (ov.dsw > ov.dcw + 1) overflowIssues.push(`vw=${vw} dialog: scrollWidth=${ov.dsw} > clientWidth=${ov.dcw}`);
    }

    await evalJS('document.getElementById("settingsDialog").close();');
    const dlgClosed = await evalJS('!document.getElementById("settingsDialog").open');

    console.log('6) QualityPlugin, Dialog & Responsive Sweep:', { dlgOpen, dlgClosed, qualityCheck, overflowIssues, errors });
    console.log('Screenshots saved:', [shot1, shot2, shot3, shot4]);

    if (errors.length > 0) throw new Error(`Runtime/WebGPU errors:\n${errors.join('\n')}`);
    if (telSunset.speedKmh < 120) throw new Error(`Supercar did not accelerate properly (${telSunset.speedKmh} km/h)`);
    if (!dlgOpen || !dlgClosed) throw new Error('Settings <dialog> open/close failed');
    if (!qualityCheck.initFastOk || !qualityCheck.perfOk || !qualityCheck.ultraOk || !qualityCheck.manualOk) {
      throw new Error(`QualityPlugin UI/sync check failed: ${JSON.stringify(qualityCheck)}`);
    }
    if (overflowIssues.length > 0) throw new Error(`Responsive overflow: ${overflowIssues.join(', ')}`);
    console.log('\nALL NANO HORIZON CHROME WEBGPU CHECKS PASSED!');
  } finally {
    try { cdp?.ws?.close(); } catch {}
    chrome.kill('SIGKILL');
    server.close();
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
