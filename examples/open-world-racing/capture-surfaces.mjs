#!/usr/bin/env node
/**
 * Captures 4 exact fixed-camera AAA surface comparison screenshots (`--prefix before|after`):
 *   1. `<prefix>-road.png`          — Low-angle highway asphalt, markings, puddles, curbs & reflections
 *   2. `<prefix>-grass-terrain.png` — Horizon Valley meadow grass, hillside soil, biome transition & trees
 *   3. `<prefix>-water-coast.png`   — Golden sunset ocean water, shoreline foam, beach sand & palms
 *   4. `<prefix>-canyon.png`        — Sunset Red Canyon cliffs, rocky slopes, highway curve & pines
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { startServer } from '../../tools/dev-server.mjs';

const prefix = process.argv.includes('--prefix')
  ? process.argv[process.argv.indexOf('--prefix') + 1]
  : 'before';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../..');
const IMG_DIR = path.join(ROOT, 'docs', 'images');
fs.mkdirSync(IMG_DIR, { recursive: true });

function findChrome() {
  for (const p of [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
  ]) if (fs.existsSync(p)) return p;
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
            if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
          } else for (const fn of listeners) fn(msg);
        };
        const send = (method, params = {}) => new Promise((res, rej) => {
          const cid = ++id; pending.set(cid, { res, rej });
          ws.send(JSON.stringify({ id: cid, method, params }));
        });
        return { ws, send, onEvent: (fn) => listeners.push(fn) };
      }
    } catch {}
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error('Failed to connect to Chrome CDP');
}

async function main() {
  const port = 4197;
  const cdpPort = 9347;
  const server = await startServer(port);
  const chrome = spawn(findChrome(), [
    '--headless=new',
    `--remote-debugging-port=${cdpPort}`,
    '--window-size=1280,800',
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--autoplay-policy=no-user-gesture-required',
    `--user-data-dir=/tmp/nano-surf-chrome-${Date.now()}`,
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
      if (m.method === 'Runtime.exceptionThrown') errors.push(`EXC: ${m.params.exceptionDetails?.exception?.description || m.params.exceptionDetails?.text}`);
      else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(`ERR: ${m.params.args.map((a) => a.value || a.description).join(' ')}`);
    });

    const evalJS = async (expression) => {
      const r = await cdp.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
      return r.result?.value;
    };
    const shot = async (name) => {
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
      const fp = path.join(IMG_DIR, `${prefix}-${name}.png`);
      fs.writeFileSync(fp, Buffer.from(data, 'base64'));
      return fp;
    };

    let ready = false;
    for (let i = 0; i < 60; i++) {
      if (await evalJS('Boolean(window.__NANO_HORIZON__ && document.getElementById("loadingOverlay")?.hidden)')) {
        ready = true; break;
      }
      if (errors.length) break;
      await new Promise((r) => setTimeout(r, 250));
    }
    if (!ready) {
      const sub = await evalJS('document.getElementById("loadingSub")?.textContent || ""').catch(() => '');
      throw new Error(`Init failed! loadingSub="${sub}"\nErrors:\n${errors.join('\n')}`);
    }
    await new Promise((r) => setTimeout(r, 700));

    // Exact 4 deterministic surface viewpoints (parked Ferrari/Aventador + chase camera stabilized!)
    const shots = [
      {
        name: 'road',
        carIdx: 0, time: 0, // Sunset Downtown Highway Asphalt + Curbs + Buildings
        x: -118, z: 270, yaw: 1.48,
      },
      {
        name: 'grass-terrain',
        carIdx: 0, time: 2, // Bright Noon Horizon Valley Meadow + Hillside + Biome Blend
        x: -22, z: -158, yaw: 2.95,
      },
      {
        name: 'water-coast',
        carIdx: 1, time: 0, // Golden Sunset Ocean Water + Shoreline + Beach Sand + Palms
        x: 418, z: 58, yaw: 1.25,
      },
      {
        name: 'canyon',
        carIdx: 0, time: 0, // Sunset Red Canyon Cliffs + Highway Curve + Alpine Pines
        x: -358, z: 48, yaw: 0.25,
      },
    ];

    for (const s of shots) {
      await evalJS(`(() => {
        const H = window.__NANO_HORIZON__;
        H.driveDemo(false, 0, false, false);
        H.selectGarageCar(${s.carIdx}, false);
        H.applyTimePreset(${s.time});
        H.setCameraMode(0);
        H.teleportTo(${s.x}, ${s.z}, ${s.yaw});
        const ban = document.getElementById('eventBanner');
        if (ban) ban.dataset.visible = 'false';
      })()`);
      // Let chase camera smoothly settle behind car
      await new Promise((r) => setTimeout(r, 1100));
      const fp = await shot(s.name);
      const tel = await evalJS('window.__NANO_HORIZON__.getTelemetry()');
      console.log(`SHOT [${prefix}-${s.name}] -> ${fp} | fps=${tel.fps.toFixed(1)} cpu=${tel.cpuMs.toFixed(2)}ms gpu=${(tel.stats.gpuMs||0).toFixed(2)}ms`);
    }

    if (errors.length) throw new Error(`Chrome errors:\n${errors.join('\n')}`);
    console.log(`\nALL 4 [${prefix}] SURFACE SHOTS CAPTURED CLEANLY!`);
  } finally {
    try { cdp?.ws?.close(); } catch {}
    chrome.kill('SIGKILL');
    server.close();
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
