/**
 * Dual-Engine Production Benchmark & Interactive 3D Playground:
 * Runs Nano3D (from actual dist/nano3d.min.js + scene_pack.n3d) and Three.js
 * (from node_modules/three + the EXACT source scene_pack.glb) on identical worlds.
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import {
  createEngine, CSMPlugin, TransparentPlugin, ParticlePlugin, PostFXPlugin, Audio3D, GPUBlockCompressor, ImpostorPlugin, GIPlugin,
} from '../dist/nano3d-modern.min.js';
import { InspectorPlugin } from '../dist/nano3d-inspector.min.js';

const nanoCanvas = document.getElementById('nanoCanvas');
const threeCanvas = document.getElementById('threeCanvas');
const statusBanner = document.getElementById('statusBanner');
const sceneSummary = document.getElementById('sceneSummary');

const el = {
  badge: document.getElementById('activeBadge'),
  fps: document.getElementById('mFps'),
  cpu: document.getElementById('mCpu'),
  draws: document.getElementById('mDraws'),
  gpu: document.getElementById('mGpu'),
  ents: document.getElementById('mEnts'),
  clusters: document.getElementById('mClusters'),
  culled: document.getElementById('mCulled'),
  rescued: document.getElementById('mRescued'),
  sizeChip: document.getElementById('sizeRatioChip'),
  nanoCore: document.getElementById('sNanoCore'),
  threeGl: document.getElementById('sThreeGl'),
  threeGpu: document.getElementById('sThreeGpu'),
  n3d: document.getElementById('sN3d'),
  glb: document.getElementById('sGlb'),
  total: document.getElementById('sTotal'),
};

function showStatus(msg) {
  if (!msg) { statusBanner.classList.remove('visible'); statusBanner.textContent = ''; return; }
  statusBanner.textContent = msg;
  statusBanner.classList.add('visible');
}

// Deterministic scene layout shared 1:1 by both Nano3D and Three.js
function buildWorldLayout(totalObjects) {
  const layout = [];
  const mechCount = Math.min(240, Math.max(24, Math.floor(totalObjects * 0.08)));
  const grid = Math.ceil(Math.sqrt(totalObjects));
  const spacing = 3.6;

  // Center ring of marching armored mechs + dramatic towers & crystal beacons
  let placed = 0;
  for (let i = 0; i < mechCount; i++) {
    const ring = Math.floor(i / 24);
    const angle = ((i % 24) / 24) * Math.PI * 2 + ring * 0.18;
    const rad = 5.5 + ring * 3.8;
    layout.push({
      kind: 'mech',
      x: Math.cos(angle) * rad,
      y: 0,
      z: Math.sin(angle) * rad,
      rotY: -angle + Math.PI * 0.5,
      scale: 1.0,
      phase: (i * 0.17) % 1.2,
    });
    placed++;
  }

  for (let i = placed; i < totalObjects; i++) {
    const idx = i - placed;
    const gx = (idx % grid) - grid * 0.5;
    const gz = Math.floor(idx / grid) - grid * 0.5;
    let x = gx * spacing + ((idx * 17) % 7) * 0.18;
    let z = gz * spacing + ((idx * 31) % 7) * 0.18;
    if (Math.hypot(x, z) < 16) {
      const a = idx * 2.399963;
      x = Math.cos(a) * (20 + (idx % 30) * 1.4);
      z = Math.sin(a) * (20 + (idx % 30) * 1.4);
    }
    const isTower = (idx % 3) !== 0;
    layout.push({
      kind: isTower ? 'tower' : 'crystal',
      x, y: 0, z,
      rotY: (idx * 0.73) % (Math.PI * 2),
      scale: isTower ? (0.75 + (idx % 5) * 0.14) : (0.85 + (idx % 4) * 0.16),
      phase: idx * 0.31,
    });
  }
  return { layout, mechCount };
}

// State
let activeMode = 'nano3d';
let targetCount = 2000;
let debugMode = 0;
let nanoEngine = null;
let nanoPack = null;
let nanoDynamicIds = [];
let nanoParticles = null;
let nanoGI = null;
let nanoPostFX = null;
let nanoInspector = null;
const audio3d = new Audio3D();
let threeCtx = null;
let bundleStats = null;
let assetStats = null;
const webgpuErrors = [];

async function loadStatsJSON() {
  try {
    const [bResp, aResp] = await Promise.all([
      fetch('/dist/bundle-stats.json'),
      fetch('/demo/assets/asset-stats.json'),
    ]);
    if (bResp.ok) bundleStats = await bResp.json();
    if (aResp.ok) assetStats = await aResp.json();
    if (bundleStats && assetStats) {
      const nanoTotal = bundleStats.gzip_kb + assetStats.n3d_kb;
      const threeGlTotal = (bundleStats.threejs_measured?.three_webgl_plus_gltf_gzip_kb || 203) + assetStats.glb_gzip_kb;
      const ratio = (threeGlTotal / nanoTotal).toFixed(1);
      el.nanoCore.textContent = `${bundleStats.gzip_kb} КБ (${bundleStats.brotli_kb} br)`;
      const mpEl = document.getElementById('modernPackBadge');
      if (mpEl && bundleStats.modern_pack) mpEl.textContent = `${bundleStats.modern_pack.gzip_kb} КБ gz`;
      el.threeGl.textContent = `${bundleStats.threejs_measured?.three_webgl_plus_gltf_gzip_kb ?? '—'} КБ`;
      el.threeGpu.textContent = `${bundleStats.threejs_measured?.three_webgpu_plus_gltf_gzip_kb ?? '—'} КБ`;
      el.n3d.textContent = `${assetStats.n3d_kb} КБ`;
      el.glb.textContent = `${assetStats.glb_kb} / ${assetStats.glb_gzip_kb} КБ`;
      el.total.textContent = `${nanoTotal.toFixed(1)} vs ${threeGlTotal.toFixed(1)} КБ`;
      el.sizeChip.textContent = `${ratio}× легче`;
    }
  } catch (err) {
    console.warn('Stats load skipped:', err);
  }
}

async function initNano3D(count) {
  if (nanoEngine) {
    nanoEngine.dispose();
    nanoEngine = null;
  }
  nanoDynamicIds = [];

  nanoEngine = await createEngine(nanoCanvas, {
    maxEntities: Math.max(65536, count + 64),
    maxBones: 16384,
    maxClustersPerFrame: 262144,
    texSize: 512,
    maxTexLayers: 32,
    camera: { mode: 'orbit', target: [0, 2.0, 0], yaw: 0.55, pitch: 0.34, distance: 26 },
  });

  nanoEngine.renderer.device.addEventListener('uncapturederror', (ev) => {
    webgpuErrors.push(ev.error?.message || String(ev.error));
    console.error('[WebGPU Error]', ev.error);
  });

  nanoEngine.renderer.debugMode = debugMode;

  // Attach full Modern Game Pack + GPU BC3/ETC2 Compressor + 8x8 Octahedral 3D Impostors + Real-Time Multi-Bounce GI!
  await nanoEngine.use(new GPUBlockCompressor());
  await nanoEngine.use(new CSMPlugin({ mapSize: 1536, splits: [20, 72, 220] }));
  const nanoImpostors = await nanoEngine.use(new ImpostorPlugin({ grid: 8, atlasSize: 1024 }));
  await nanoEngine.use(new TransparentPlugin());
  nanoParticles = await nanoEngine.use(new ParticlePlugin({ maxParticles: 32768, floorY: 0.04 }));
  nanoGI = await nanoEngine.use(new GIPlugin({ radius: 11.5, intensity: 0.95, multiBounce: 0.5 }));
  nanoPostFX = await nanoEngine.use(new PostFXPlugin({ gtao: true, contactShadows: true, bloom: true, fxaa: true, bloomIntensity: 0.30 }));
  nanoInspector = await nanoEngine.use(new InspectorPlugin({ open: false }));

  nanoPack = await nanoEngine.loadAsset('/demo/assets/scene_pack.n3d');

  // Auto-bake 64-angle Hemi-Octahedral 3D Impostors straight on GPU (~2 ms each, 0 KB in .n3d!)
  nanoImpostors.bakeMesh(nanoPack.meshByName.citadel_tower, { switchDist: 92 });
  nanoImpostors.bakeMesh(nanoPack.meshByName.crystal_beacon, { switchDist: 76 });
  if (nanoPack.meshByName.foliage_bush !== undefined) {
    nanoImpostors.bakeMesh(nanoPack.meshByName.foliage_bush, { switchDist: 65 });
  }

  // Dynamic gameplay point lights + GPU Particle plasma fountains!
  nanoEngine.addPointLight([8, 4.5, 6], [1.0, 0.68, 0.28], 34, 28);
  nanoEngine.addPointLight([-9, 4.5, -6], [0.22, 0.88, 1.0], 34, 28);
  nanoEngine.addPointLight([0, 5.5, 0], [0.28, 0.92, 1.0], 28, 22);

  nanoParticles.addEmitter({ position: [0, 1.4, 0], radius: 2.2, velocity: [0, 2.8, 0], spread: 0.9, colorStart: [0.3, 2.2, 3.0, 0.9], colorEnd: [0.1, 0.5, 1.4, 0.0], sizeStart: 0.14, sizeEnd: 0.02, spawnProb: 0.055 });
  nanoParticles.addEmitter({ position: [8, 2.2, 6], radius: 0.7, velocity: [0, 3.4, 0], spread: 1.1, colorStart: [3.2, 1.4, 0.35, 0.95], colorEnd: [1.2, 0.2, 0.05, 0.0], sizeStart: 0.16, sizeEnd: 0.02, gravity: 1.5, spawnProb: 0.045 });
  nanoParticles.addEmitter({ position: [-9, 2.2, -6], radius: 0.7, velocity: [0, 3.4, 0], spread: 1.1, colorStart: [0.35, 2.4, 3.2, 0.95], colorEnd: [0.1, 0.4, 1.2, 0.0], sizeStart: 0.16, sizeEnd: 0.02, gravity: 1.5, spawnProb: 0.045 });

  // Arena ground + Translucent OIT Energy Shield Domes + Alpha-Mask Foliage Bushes!
  nanoEngine.spawn(nanoPack.meshByName.arena_floor, { position: [0, 0, 0], scale: count > 10000 ? 3.6 : 1.0, castShadow: false });
  if (nanoPack.meshByName.energy_shield !== undefined) {
    nanoEngine.spawn(nanoPack.meshByName.energy_shield, { position: [0, 0, 0], scale: 1.25, castShadow: false });
    nanoEngine.spawn(nanoPack.meshByName.energy_shield, { position: [12, 0, 8], scale: 0.95, castShadow: false });
    nanoEngine.spawn(nanoPack.meshByName.energy_shield, { position: [-12, 0, -8], scale: 0.95, castShadow: false });
  }
  if (nanoPack.meshByName.foliage_bush !== undefined) {
    for (let f = 0; f < 40; f++) {
      const a = (f / 40) * Math.PI * 2;
      const r = f < 16 ? (7.4 + (f % 2) * 1.4) : (13.2 + (f % 3) * 1.9);
      nanoEngine.spawn(nanoPack.meshByName.foliage_bush, {
        position: [Math.cos(a) * r, 0, Math.sin(a) * r],
        euler: [0, a * 1.7, 0],
        scale: 0.95 + (f % 4) * 0.22,
      });
    }
  }

  const { layout, mechCount } = buildWorldLayout(count);
  const mMech = nanoPack.meshByName.hero_mech;
  const mTower = nanoPack.meshByName.citadel_tower;
  const mCrystal = nanoPack.meshByName.crystal_beacon;
  const upperMask = new Set([4, 5, 6, 7]);

  for (let li = 0; li < layout.length; li++) {
    const item = layout[li];
    if (item.kind === 'mech') {
      const id = nanoEngine.spawn(mMech, {
        position: [item.x, item.y, item.z],
        euler: [0, item.rotY, 0],
        scale: item.scale,
        skin: nanoPack.skins[0],
        animation: nanoPack.animations[0],
      });
      const rig = nanoEngine.scene.skinnedRigs[nanoEngine.scene.skinnedRigs.length - 1];
      rig.time = item.phase;
      // Half of mechs blend upper-body aim overlay simultaneously with march!
      if ((li & 1) === 0 && nanoPack.animations[1]) {
        nanoEngine.scene.playOverlay(rig, nanoPack.animations[1], upperMask, { weight: 0.75 });
      }
      nanoDynamicIds.push({ id, baseY: item.y, baseRot: item.rotY, phase: item.phase, kind: 'mech' });
    } else if (item.kind === 'tower') {
      nanoEngine.spawn(mTower, { position: [item.x, item.y, item.z], euler: [0, item.rotY, 0], scale: item.scale });
    } else {
      const id = nanoEngine.spawn(mCrystal, { position: [item.x, item.y, item.z], euler: [0, item.rotY, 0], scale: item.scale });
      nanoDynamicIds.push({ id, baseY: item.y, baseRot: item.rotY, phase: item.phase, kind: 'crystal' });
    }
  }

  nanoEngine.onUpdate((_dt, t) => {
    audio3d.setListener(nanoEngine.camera);
    for (let i = 0; i < nanoDynamicIds.length; i++) {
      const d = nanoDynamicIds[i];
      if (d.kind === 'crystal') {
        nanoEngine.scene.setRotationEuler(d.id, 0, d.baseRot + t * 0.9, 0);
      }
    }
  });

  sceneSummary.textContent = `Nano3D: ${count.toLocaleString('ru-RU')} объектов (${mechCount} скин-мехов), .n3d ${assetStats?.n3d_kb ?? 50} КБ`;
  if (activeMode === 'nano3d') nanoEngine.start();
}

async function initThreeJS(count) {
  if (threeCtx) {
    cancelAnimationFrame(threeCtx.raf);
    threeCtx.renderer.dispose();
    threeCtx = null;
  }

  const renderer = new THREE.WebGLRenderer({ canvas: threeCanvas, antialias: true, powerPreference: 'high-performance' });
  const rect = threeCanvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  renderer.setPixelRatio(dpr);
  renderer.setSize(Math.max(1, rect.width || 1280), Math.max(1, rect.height || 720), false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1b273b);
  scene.fog = new THREE.Fog(0x1b273b, 120, 420);

  const camera = new THREE.PerspectiveCamera(60, (rect.width || 1280) / (rect.height || 720), 0.1, 800);
  const sun = new THREE.DirectionalLight(0xfff4e0, 3.0);
  sun.position.set(40, 62, 32);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = -55; sun.shadow.camera.right = 55;
  sun.shadow.camera.top = 55; sun.shadow.camera.bottom = -55;
  scene.add(sun);
  scene.add(new THREE.HemisphereLight(0x6d8bb5, 0x1c2026, 0.9));

  const p1 = new THREE.PointLight(0xffad47, 32, 26); p1.position.set(8, 4.5, 6); scene.add(p1);
  const p2 = new THREE.PointLight(0x38d9ff, 32, 26); p2.position.set(-9, 4.5, -6); scene.add(p2);

  const loader = new GLTFLoader();
  const gltf = await loader.loadAsync('/demo/assets/scene_pack.glb');
  const byName = {};
  gltf.scene.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; byName[o.name] = o; } });

  const floorMesh = byName.arena_floor_node || byName.arena_floor;
  const towerMesh = byName.citadel_tower_node || byName.citadel_tower;
  const crystalMesh = byName.crystal_beacon_node || byName.crystal_beacon;
  const foliageMesh = byName.foliage_bush_node || byName.foliage_bush;
  const shieldMesh = byName.energy_shield_node || byName.energy_shield;

  if (floorMesh) {
    const fl = floorMesh.clone();
    fl.castShadow = false; fl.receiveShadow = true;
    scene.add(fl);
  }
  if (shieldMesh) {
    for (const [sx, sy, sz, sc] of [[0, 0, 0, 1.25], [12, 0, 8, 0.95], [-12, 0, -8, 0.95]]) {
      const sh = shieldMesh.clone();
      sh.position.set(sx, sy, sz);
      sh.scale.setScalar(sc);
      sh.castShadow = false;
      scene.add(sh);
    }
  }
  if (foliageMesh) {
    for (let f = 0; f < 36; f++) {
      const a = (f / 36) * Math.PI * 2;
      const r = 13.5 + (f % 3) * 2.1;
      const fb = foliageMesh.clone();
      fb.position.set(Math.cos(a) * r, 0, Math.sin(a) * r);
      fb.rotation.y = a * 1.7;
      fb.scale.setScalar(0.85 + (f % 4) * 0.18);
      scene.add(fb);
    }
  }

  const { layout, mechCount } = buildWorldLayout(count);
  const mixers = [];
  const crystals = [];
  const clip = gltf.animations[0];

  for (const item of layout) {
    if (item.kind === 'mech') {
      const clone = SkeletonUtils.clone(gltf.scene);
      // Keep only the skinned mech node + skeleton in each clone
      clone.children.slice().forEach((ch) => {
        if (
          ch.name === 'citadel_tower_node' || ch.name === 'crystal_beacon_node' ||
          ch.name === 'arena_floor_node' || ch.name === 'foliage_bush_node' || ch.name === 'energy_shield_node'
        ) {
          clone.remove(ch);
        }
      });
      clone.position.set(item.x, item.y, item.z);
      clone.rotation.y = item.rotY;
      scene.add(clone);
      if (clip) {
        const mixer = new THREE.AnimationMixer(clone);
        const act = mixer.clipAction(clip);
        act.play();
        mixer.setTime(item.phase);
        mixers.push(mixer);
      }
    } else if (item.kind === 'tower' && towerMesh) {
      const m = towerMesh.clone();
      m.position.set(item.x, item.y, item.z);
      m.rotation.y = item.rotY;
      m.scale.setScalar(item.scale);
      scene.add(m);
    } else if (crystalMesh) {
      const m = crystalMesh.clone();
      m.position.set(item.x, item.y, item.z);
      m.rotation.y = item.rotY;
      m.scale.setScalar(item.scale);
      scene.add(m);
      crystals.push({ m, baseRot: item.rotY });
    }
  }

  let yaw = 0.55, pitch = 0.34, dist = 26, dragging = false, px = 0, py = 0;
  const onDown = (e) => { dragging = true; px = e.clientX; py = e.clientY; };
  const onUp = () => { dragging = false; };
  const onMove = (e) => {
    if (!dragging) return;
    yaw -= (e.clientX - px) * 0.006;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - py) * 0.006));
    px = e.clientX; py = e.clientY;
  };
  const onWheel = (e) => { e.preventDefault(); dist = Math.max(3, Math.min(200, dist * (1 + e.deltaY * 0.0012))); };
  threeCanvas.addEventListener('pointerdown', onDown);
  window.addEventListener('pointerup', onUp);
  window.addEventListener('pointermove', onMove);
  threeCanvas.addEventListener('wheel', onWheel, { passive: false });

  threeCtx = {
    renderer, scene, camera, mixers, crystals, raf: 0,
    fps: 0, cpuMs: 0, draws: 0, entities: count, bones: mechCount * 12,
    elapsed: 0, frames: 0, timer: 0, last: performance.now(),
  };

  const loop = (now) => {
    if (!threeCtx || activeMode !== 'threejs') return;
    const dt = Math.min(0.05, Math.max(0.0001, (now - threeCtx.last) * 0.001));
    threeCtx.last = now;
    threeCtx.elapsed += dt;

    const t0 = performance.now();
    camera.position.set(dist * Math.cos(pitch) * Math.sin(yaw), 2 + dist * Math.sin(pitch), dist * Math.cos(pitch) * Math.cos(yaw));
    camera.lookAt(0, 2, 0);
    for (let i = 0; i < mixers.length; i++) mixers[i].update(dt);
    for (let i = 0; i < crystals.length; i++) crystals[i].m.rotation.y = crystals[i].baseRot + threeCtx.elapsed * 0.9;
    renderer.render(scene, camera);
    threeCtx.cpuMs = performance.now() - t0;
    threeCtx.draws = renderer.info.render.calls;

    threeCtx.frames++;
    threeCtx.timer += dt;
    if (threeCtx.timer >= 0.4) {
      threeCtx.fps = threeCtx.frames / threeCtx.timer;
      threeCtx.frames = 0;
      threeCtx.timer = 0;
    }
    threeCtx.raf = requestAnimationFrame(loop);
  };

  sceneSummary.textContent = `Three.js WebGL: ${count.toLocaleString('ru-RU')} объектов (${mechCount} скин-мехов), .glb ${assetStats?.glb_kb ?? 858} КБ`;
  if (activeMode === 'threejs') threeCtx.raf = requestAnimationFrame(loop);
}

function updateTelemetryUI() {
  if (activeMode === 'nano3d' && nanoEngine) {
    const s = nanoEngine.getStats();
    el.badge.textContent = 'Nano3D WebGPU';
    el.badge.className = 'n3-chip';
    el.fps.textContent = s.fps > 0 ? s.fps.toFixed(0) : '…';
    el.cpu.textContent = `${s.cpuFrameMs.toFixed(2)} мс`;
    el.draws.textContent = `${s.drawCalls} + ${s.shadowDrawCalls} sh`;
    el.gpu.textContent = s.gpuMs > 0 ? `${s.gpuMs.toFixed(2)} мс` : 'n/a';
    el.ents.textContent = `${s.entities.toLocaleString('ru-RU')} / ${s.bones.toLocaleString('ru-RU')}`;
    el.clusters.textContent = `${s.visibleClusters.toLocaleString('ru-RU')} / ${s.totalClusters.toLocaleString('ru-RU')}`;
    el.culled.textContent = `${s.hizOccluded.toLocaleString('ru-RU')} / ${s.frustumCulled.toLocaleString('ru-RU')}`;
    const lodEl = document.getElementById('mLod');
    if (lodEl) lodEl.textContent = `${s.lod0} / ${s.lod1} / ${s.lod2} / ${s.impostors}`;
    el.rescued.textContent = `${s.p2Rescued}`;
    const vramEl = document.getElementById('mVram');
    if (vramEl) {
      const fmt = s.texFormat === 'bc3-rgba-unorm' ? 'BC3' : s.texFormat === 'etc2-rgba8unorm' ? 'ETC2' : s.texFormat === 'bc1-rgba-unorm' ? 'BC1' : 'RGBA8';
      vramEl.textContent = `${fmt} ${s.vramTexturesMB.toFixed(1)} МБ (−${s.vramSavedMB.toFixed(1)} МБ)`;
    }
  } else if (activeMode === 'threejs' && threeCtx) {
    el.badge.textContent = 'Three.js WebGL';
    el.badge.className = 'n3-chip n3-chip-amber';
    el.fps.textContent = threeCtx.fps > 0 ? threeCtx.fps.toFixed(0) : '…';
    el.cpu.textContent = `${threeCtx.cpuMs.toFixed(2)} мс`;
    el.draws.textContent = `${threeCtx.draws.toLocaleString('ru-RU')}`;
    el.gpu.textContent = 'WebGL';
    el.ents.textContent = `${threeCtx.entities.toLocaleString('ru-RU')} / ${threeCtx.bones.toLocaleString('ru-RU')}`;
    el.clusters.textContent = '— (per-object)';
    el.culled.textContent = 'CPU Frustum';
    el.rescued.textContent = '—';
  }
}

async function switchEngine(mode) {
  activeMode = mode;
  document.querySelectorAll('[data-engine]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.engine === mode)));
  nanoCanvas.hidden = mode !== 'nano3d';
  threeCanvas.hidden = mode !== 'threejs';

  if (mode === 'nano3d') {
    if (threeCtx) cancelAnimationFrame(threeCtx.raf);
    if (!nanoEngine) {
      try {
        await initNano3D(targetCount);
        showStatus('');
      } catch (err) {
        showStatus(`WebGPU недоступен: ${err.message}. Переключитесь на Three.js WebGL или откройте в Chrome/Safari с WebGPU.`);
        return;
      }
    } else {
      nanoEngine.resize();
      nanoEngine.start();
    }
  } else {
    nanoEngine?.stop();
    await initThreeJS(targetCount);
  }
}

async function rebuildCount(count) {
  targetCount = count;
  document.querySelectorAll('[data-count]').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.count) === count)));
  if (activeMode === 'nano3d') await initNano3D(count);
  else await initThreeJS(count);
}

// Wire toolbar buttons
document.querySelectorAll('[data-engine]').forEach((b) => b.addEventListener('click', () => switchEngine(b.dataset.engine)));
document.querySelectorAll('[data-count]').forEach((b) => b.addEventListener('click', () => rebuildCount(Number(b.dataset.count))));
document.querySelectorAll('[data-debug]').forEach((b) => b.addEventListener('click', () => {
  debugMode = Number(b.dataset.debug);
  document.querySelectorAll('[data-debug]').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  if (nanoEngine) nanoEngine.renderer.debugMode = debugMode;
}));

document.getElementById('burstBtn')?.addEventListener('click', () => {
  if (nanoParticles) {
    nanoParticles.burst([0, 2.5, 0], 2000, [3.0, 1.3, 0.35], 9.5);
    audio3d.playSynth('explosion', [0, 2.5, 0], 0.5);
  }
});
document.getElementById('togglePostBtn')?.addEventListener('click', (e) => {
  if (!nanoPostFX) return;
  const on = !(nanoPostFX.gtao && nanoPostFX.bloom);
  nanoPostFX.gtao = on; nanoPostFX.contactShadows = on; nanoPostFX.bloom = on; nanoPostFX.fxaa = on;
  e.currentTarget.textContent = on ? 'ON (AgX+FXAA)' : 'OFF (Raw)';
});
document.getElementById('toggleGiBtn')?.addEventListener('click', (e) => {
  if (!nanoGI) return;
  nanoGI.enabled = !nanoGI.enabled;
  e.currentTarget.textContent = nanoGI.enabled ? 'ON (Bitmask)' : 'OFF';
});
document.getElementById('toggleInspBtn')?.addEventListener('click', () => nanoInspector?.toggle());

// Modal dialog wiring handled in index.html data-dialog-open/close helper

window.addEventListener('resize', () => {
  nanoEngine?.resize();
  if (threeCtx) {
    const r = threeCanvas.getBoundingClientRect();
    threeCtx.renderer.setSize(Math.max(1, r.width), Math.max(1, r.height), false);
    threeCtx.camera.aspect = Math.max(1, r.width) / Math.max(1, r.height);
    threeCtx.camera.updateProjectionMatrix();
  }
});

// Expose telemetry hook for automated Chrome WebGPU verification
window.__NANO3D_TEST__ = {
  getState: () => ({
    mode: activeMode,
    webgpuErrors,
    cam: nanoEngine ? { yaw: nanoEngine.camera.yaw, pitch: nanoEngine.camera.pitch, distance: nanoEngine.camera.distance, target: [...nanoEngine.camera.target] } : null,
    nanoStats: nanoEngine ? nanoEngine.getStats() : null,
    inspector: nanoInspector ? nanoInspector.getReport() : null,
    threeStats: threeCtx ? { fps: threeCtx.fps, cpuMs: threeCtx.cpuMs, draws: threeCtx.draws } : null,
  }),
  switchEngine,
  rebuildCount,
  setDebug: (d) => { debugMode = d; if (nanoEngine) nanoEngine.renderer.debugMode = d; },
  toggleInspector: (open) => nanoInspector?.toggle(open),
};

// Boot
await loadStatsJSON();
setInterval(updateTelemetryUI, 250);
await switchEngine('nano3d');
