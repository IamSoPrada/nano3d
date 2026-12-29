#!/usr/bin/env node
/**
 * NANO HORIZON — Photorealistic Botanical Tree Compiler (`botanical_trees.n3d`).
 *
 * Replaces solid opaque blob trees with true AAA SpeedTree-grade botanical trees
 * generated via `@dgreenheck/ez-tree` (MIT) using real photographed CC0 bark PBR maps
 * (Color + NormalGL + AO/Roughness ORM) and real photographed alpha-cutout (`MASK`)
 * pine needle & oak leaf branch cards (with 8-pass RGB alpha-bleed dilation for zero
 * mipmap halos and spherical crown-blended foliage normals for natural sunset lighting!).
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { convertFile } from '../../src/converter/cli.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets');

function findFFmpeg() {
  for (const p of ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', '/usr/bin/ffmpeg']) {
    if (fs.existsSync(p)) return p;
  }
  return 'ffmpeg';
}
const FFMPEG = findFFmpeg();

function decodeBytesToRGBA(bytes, size = 512) {
  return new Uint8Array(execFileSync(FFMPEG, [
    '-v', 'error', '-i', 'pipe:0',
    '-vf', `scale=${size}:${size}:flags=lanczos`,
    '-f', 'rawvideo', '-pix_fmt', 'rgba', '-',
  ], { input: bytes, maxBuffer: 32 * 1024 * 1024 }));
}

function encodeRGBAToPNG(rgba, w, h, keepAlpha = false) {
  return execFileSync(FFMPEG, [
    '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${w}x${h}`, '-i', '-',
    '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', keepAlpha ? 'rgba' : 'rgb24', '-',
  ], { input: Buffer.from(rgba), maxBuffer: 32 * 1024 * 1024 });
}

/**
 * Dilates opaque RGB outward into transparent (`alpha < 32`) pixels over `passes` iterations
 * so bilinear filtering, BC3 block compression, and GPU mipmaps NEVER produce white/dark halos
 * around fine pine needles and serrated oak leaves!
 */
function dilateAlphaRGB(rgba, w, h, passes = 10) {
  let src = new Uint8Array(rgba);
  let dst = new Uint8Array(rgba);
  let solid = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) solid[i] = src[i * 4 + 3] >= 36 ? 1 : 0;

  for (let p = 0; p < passes; p++) {
    const nextSolid = new Uint8Array(solid);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (solid[idx]) continue;
        let r = 0, g = 0, b = 0, cnt = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= w) continue;
            const ni = yy * w + xx;
            if (solid[ni]) {
              r += src[ni * 4]; g += src[ni * 4 + 1]; b += src[ni * 4 + 2];
              cnt++;
            }
          }
        }
        if (cnt > 0) {
          dst[idx * 4]     = Math.round(r / cnt);
          dst[idx * 4 + 1] = Math.round(g / cnt);
          dst[idx * 4 + 2] = Math.round(b / cnt);
          nextSolid[idx] = 1;
        }
      }
    }
    src = new Uint8Array(dst);
    solid = nextSolid;
  }
  // Fill any far background pixels with average foliage green instead of white/black
  let avgR = 0, avgG = 0, avgB = 0, ac = 0;
  for (let i = 0; i < w * h; i++) {
    if (rgba[i * 4 + 3] >= 128) { avgR += rgba[i * 4]; avgG += rgba[i * 4 + 1]; avgB += rgba[i * 4 + 2]; ac++; }
  }
  const fR = Math.round(avgR / Math.max(1, ac));
  const fG = Math.round(avgG / Math.max(1, ac));
  const fB = Math.round(avgB / Math.max(1, ac));
  for (let i = 0; i < w * h; i++) {
    if (!solid[i]) { dst[i * 4] = fR; dst[i * 4 + 1] = fG; dst[i * 4 + 2] = fB; }
    // Keep exact original alpha channel!
    dst[i * 4 + 3] = rgba[i * 4 + 3];
  }
  return dst;
}

function packBarkORM(aoBytes, roughBytes, size = 512) {
  const ao = decodeBytesToRGBA(aoBytes, size);
  const rgh = decodeBytesToRGBA(roughBytes, size);
  const orm = new Uint8Array(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const o = i * 4;
    orm[o]     = ao[o];                        // R = Ambient Occlusion
    orm[o + 1] = Math.max(150, rgh[o]);        // G = Roughness (matte realistic wood bark!)
    orm[o + 2] = 0;                            // B = Metallic (0)
    orm[o + 3] = 255;
  }
  return encodeRGBAToPNG(orm, size, size, false);
}

function writeGLB(outPath, { meshes, materials, images }) {
  const binChunks = [];
  let binOffset = 0;
  const bufferViews = [], accessors = [];
  const pushBuf = (typedOrBuf, target) => {
    const raw = Buffer.isBuffer(typedOrBuf)
      ? typedOrBuf
      : Buffer.from(typedOrBuf.buffer, typedOrBuf.byteOffset, typedOrBuf.byteLength);
    const pad = (4 - (binOffset & 3)) & 3;
    if (pad) { binChunks.push(Buffer.alloc(pad)); binOffset += pad; }
    const bvIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: raw.length, ...(target ? { target } : {}) });
    binChunks.push(raw); binOffset += raw.length;
    return bvIdx;
  };
  const pushAcc = (typed, compType, type, target, computeMinMax = false) => {
    const bv = pushBuf(typed, target);
    const compCnt = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : type === 'VEC3' ? 3 : 4;
    const count = typed.length / compCnt;
    const acc = { bufferView: bv, componentType: compType, count, type };
    if (computeMinMax) {
      const mn = Array(compCnt).fill(Infinity), mx = Array(compCnt).fill(-Infinity);
      for (let i = 0; i < count; i++) for (let k = 0; k < compCnt; k++) {
        const v = typed[i * compCnt + k];
        if (v < mn[k]) mn[k] = v; if (v > mx[k]) mx[k] = v;
      }
      acc.min = mn; acc.max = mx;
    }
    const idx = accessors.length;
    accessors.push(acc);
    return idx;
  };

  const gltfImages = images.map((im) => ({ bufferView: pushBuf(im.bytes), mimeType: im.mimeType }));
  const gltfTextures = gltfImages.map((_, i) => ({ source: i }));
  const gltfMeshes = meshes.map((m) => ({
    name: m.name,
    primitives: m.prims.map((pr) => ({
      attributes: {
        POSITION: pushAcc(pr.data.positions, 5126, 'VEC3', 34962, true),
        NORMAL: pushAcc(pr.data.normals, 5126, 'VEC3', 34962),
        TEXCOORD_0: pushAcc(pr.data.uvs, 5126, 'VEC2', 34962),
      },
      indices: pushAcc(pr.data.indices, 5125, 'SCALAR', 34963),
      material: pr.materialIdx,
    })),
  }));
  const gltfNodes = gltfMeshes.map((m, i) => ({ name: `${m.name}_node`, mesh: i }));
  const gltf = {
    asset: { version: '2.0', generator: 'Nano3D Botanical Tree Compiler (ez-tree MIT)' },
    scene: 0, scenes: [{ nodes: gltfNodes.map((_, i) => i) }],
    nodes: gltfNodes, meshes: gltfMeshes, materials,
    textures: gltfTextures, images: gltfImages, accessors, bufferViews, buffers: [{ byteLength: binOffset }],
  };
  const jsonBytes = Buffer.from(JSON.stringify(gltf), 'utf8');
  const jsonPad = (4 - (jsonBytes.length & 3)) & 3;
  const jsonChunk = Buffer.concat([jsonBytes, Buffer.alloc(jsonPad, 0x20)]);
  const binPad = (4 - (binOffset & 3)) & 3;
  const binBody = Buffer.concat([...binChunks, Buffer.alloc(binPad)]);
  const totalLen = 12 + 8 + jsonChunk.length + 8 + binBody.length;
  const out = Buffer.allocUnsafe(totalLen);
  out.writeUInt32LE(0x46546c67, 0); out.writeUInt32LE(2, 4); out.writeUInt32LE(totalLen, 8);
  out.writeUInt32LE(jsonChunk.length, 12); out.writeUInt32LE(0x4e4f534a, 16);
  jsonChunk.copy(out, 20);
  const binHdrOff = 20 + jsonChunk.length;
  out.writeUInt32LE(binBody.length, binHdrOff); out.writeUInt32LE(0x004e4942, binHdrOff + 4);
  binBody.copy(out, binHdrOff + 8);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, out);
  return out.length;
}

// ============================================================================
// Load `@dgreenheck/ez-tree` cleanly in Node & Capture All Embedded CC0 Textures
// ============================================================================
const capturedUrls = [];
globalThis.document = {
  createElementNS: (_ns, tag) => {
    const el = { tagName: tag, addEventListener() {}, removeEventListener() {} };
    Object.defineProperty(el, 'src', {
      set(v) { capturedUrls.push(v); },
      get() { return ''; },
    });
    return el;
  },
};

const ezPath = '/tmp/ez-tree-gen/node_modules/@dgreenheck/ez-tree/build/ez-tree.es.js';
const { Tree } = await import(ezPath);

function dataUrlToBuf(url) {
  const m = url.match(/^data:image\/(\w+);base64,(.+)$/);
  if (!m) throw new Error('Invalid embedded data URL in ez-tree');
  return Buffer.from(m[2], 'base64');
}

// Exact embedded order in ez-tree.es.js:
// 0..3 birch, 4..7 oak (ao,col,nor,rgh), 8..11 pine (ao,col,nor,rgh), 12..15 willow, 16 ash, 17 aspen, 18 oak leaf, 19 pine leaf
const oakBarkAO    = dataUrlToBuf(capturedUrls[4]);
const oakBarkCol   = dataUrlToBuf(capturedUrls[5]);
const oakBarkNor   = dataUrlToBuf(capturedUrls[6]);
const oakBarkRgh   = dataUrlToBuf(capturedUrls[7]);
const pineBarkAO   = dataUrlToBuf(capturedUrls[8]);
const pineBarkCol  = dataUrlToBuf(capturedUrls[9]);
const pineBarkNor  = dataUrlToBuf(capturedUrls[10]);
const pineBarkRgh  = dataUrlToBuf(capturedUrls[11]);
const oakLeafRaw   = dataUrlToBuf(capturedUrls[18]);
const pineLeafRaw  = dataUrlToBuf(capturedUrls[19]);

console.log('Processing real photographed CC0 bark PBR & alpha-dilated pine/oak foliage maps...');
const pineBarkOrmPng = packBarkORM(pineBarkAO, pineBarkRgh, 512);
const oakBarkOrmPng  = packBarkORM(oakBarkAO, oakBarkRgh, 512);

// Decode 1024x1024 leaf branch photos to crisp 512x512 RGBA with 10-pass RGB alpha-bleed dilation (zero white/black halo!)
const pineLeafDilated = dilateAlphaRGB(decodeBytesToRGBA(pineLeafRaw, 512), 512, 512, 10);
const oakLeafDilated  = dilateAlphaRGB(decodeBytesToRGBA(oakLeafRaw, 512), 512, 512, 10);
// Slightly strengthen fine pine needle alpha coverage at 512px so individual needles stay rich & crisp through mipmaps!
for (let i = 0; i < 512 * 512; i++) {
  const a = pineLeafDilated[i * 4 + 3];
  if (a > 24) pineLeafDilated[i * 4 + 3] = Math.min(255, Math.round(Math.pow(a / 255, 0.72) * 255));
}
const pineLeafPng = encodeRGBAToPNG(pineLeafDilated, 512, 512, true);
const oakLeafPng  = encodeRGBAToPNG(oakLeafDilated, 512, 512, true);

/**
 * Generates an ez-tree preset, normalizes to real-world height, fixes Three.js flipY UV convention
 * to glTF top-left UVs, and applies AAA crown-spherical normal blending on foliage cards!
 */
function buildBotanicalTree(presetName, opts) {
  const t = new Tree();
  t.loadPreset(presetName);
  // Keep full gnarled silhouettes & rich branching while optimizing tiny twig ring counts for 60 FPS!
  if (opts.tweak) opts.tweak(t.options);
  t.generate();

  const bGeo = t.branchesMesh.geometry;
  const lGeo = t.leavesMesh.geometry;

  const extractGeo = (geo, uvScaleX = 1, uvScaleY = 1) => {
    const pos = new Float32Array(geo.attributes.position.array);
    const nrm = new Float32Array(geo.attributes.normal.array);
    const uvIn = geo.attributes.uv.array;
    const uvs = new Float32Array(uvIn.length);
    for (let i = 0; i < uvIn.length; i += 2) {
      uvs[i] = uvIn[i] * uvScaleX;
      // CRITICAL: Three.js Texture.flipY=true -> glTF/WebGPU flipY=false!
      uvs[i + 1] = 1.0 - uvIn[i + 1] * uvScaleY;
    }
    const idx = new Uint32Array(geo.index.array);
    return { positions: pos, normals: nrm, uvs, indices: idx };
  };

  const br = extractGeo(bGeo, t.options.bark.textureScale.x, 1 / t.options.bark.textureScale.y);
  const lf = extractGeo(lGeo, 1, 1);

  // Compute combined bounding box across trunk + leaves
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const g of [br, lf]) {
    for (let i = 0; i < g.positions.length; i += 3) {
      const x = g.positions[i], y = g.positions[i + 1], z = g.positions[i + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  }
  const dy = Math.max(1e-4, maxY - minY);
  const sc = opts.targetHeight / dy;
  const cx = (minX + maxX) * 0.5;
  const cz = (minZ + maxZ) * 0.5;

  for (const g of [br, lf]) {
    for (let i = 0; i < g.positions.length; i += 3) {
      g.positions[i]     = (g.positions[i] - cx) * sc;
      g.positions[i + 1] = (g.positions[i + 1] - minY) * sc + opts.sinkY;
      g.positions[i + 2] = (g.positions[i + 2] - cz) * sc;
    }
  }

  // AAA Foliage Lighting Secret: blend crossed-card normals smoothly outward from crown center + upward!
  // Eliminates harsh dark card seams while preserving warm sunset & sky volume across the canopy!
  const crownCenterY = opts.targetHeight * 0.56;
  for (let i = 0; i < lf.positions.length; i += 3) {
    const px = lf.positions[i], py = lf.positions[i + 1] - crownCenterY, pz = lf.positions[i + 2];
    const pl = Math.hypot(px, py, pz) || 1;
    let nx = (px / pl) * 0.72 + lf.normals[i] * 0.12;
    let ny = (py / pl) * 0.52 + 0.42 + lf.normals[i + 1] * 0.12;
    let nz = (pz / pl) * 0.72 + lf.normals[i + 2] * 0.12;
    const nl = Math.hypot(nx, ny, nz) || 1;
    lf.normals[i] = nx / nl; lf.normals[i + 1] = ny / nl; lf.normals[i + 2] = nz / nl;
  }

  const size = [+((maxX - minX) * sc).toFixed(2), +(dy * sc).toFixed(2), +((maxZ - minZ) * sc).toFixed(2)];
  console.log(`  + ${opts.name.padEnd(12)} branches=${((br.indices.length / 3) | 0)} tris, leaves=${((lf.indices.length / 3) | 0)} tris | size=${size.join('x')} m`);
  return { br, lf };
}

const pine = buildBotanicalTree('Pine Large', {
  name: 'tree_pine',
  targetHeight: 16.5,
  sinkY: -0.35,
  tweak(o) {
    o.seed = 4219;
    o.branch.segments[0] = 8;
    o.branch.segments[1] = 5;
    o.branch.segments[2] = 4;
    o.branch.sections[0] = 10;
    o.branch.sections[1] = 6;
    o.branch.sections[2] = 4;
    // Lush full alpine evergreen needle clusters!
    o.leaves.size = o.leaves.size * 1.18;
    o.leaves.count = Math.min(20, o.leaves.count);
  },
});

const oak = buildBotanicalTree('Oak Large', {
  name: 'tree_oak',
  targetHeight: 13.5,
  sinkY: -0.30,
  tweak(o) {
    o.seed = 8831;
    o.branch.segments[0] = 8;
    o.branch.segments[1] = 5;
    o.branch.segments[2] = 4;
    o.branch.segments[3] = 3;
    o.branch.sections[0] = 9;
    o.branch.sections[1] = 6;
    o.branch.sections[2] = 4;
    o.leaves.size = o.leaves.size * 1.15;
    o.leaves.count = Math.min(18, o.leaves.count);
  },
});

const images = [
  { bytes: pineBarkCol,    mimeType: 'image/jpeg' }, // 0
  { bytes: pineBarkNor,    mimeType: 'image/jpeg' }, // 1
  { bytes: pineBarkOrmPng, mimeType: 'image/png'  }, // 2
  { bytes: pineLeafPng,    mimeType: 'image/png'  }, // 3 (RGBA alpha-cutout!)
  { bytes: oakBarkCol,     mimeType: 'image/jpeg' }, // 4
  { bytes: oakBarkNor,     mimeType: 'image/jpeg' }, // 5
  { bytes: oakBarkOrmPng,  mimeType: 'image/png'  }, // 6
  { bytes: oakLeafPng,     mimeType: 'image/png'  }, // 7 (RGBA alpha-cutout!)
];

const materials = [
  {
    name: 'pine_bark_pbr',
    pbrMetallicRoughness: {
      baseColorFactor: [0.92, 0.86, 0.80, 1],
      metallicFactor: 0.0,
      roughnessFactor: 1.0,
      baseColorTexture: { index: 0 },
      metallicRoughnessTexture: { index: 2 },
    },
    normalTexture: { index: 1, scale: 1.1 },
    occlusionTexture: { index: 2 },
  },
  {
    name: 'pine_needles_mask',
    pbrMetallicRoughness: {
      baseColorFactor: [0.84, 0.94, 0.82, 1],
      metallicFactor: 0.0,
      roughnessFactor: 0.78,
      baseColorTexture: { index: 3 },
    },
    alphaMode: 'MASK',
    alphaCutoff: 0.34,
    doubleSided: true,
  },
  {
    name: 'oak_bark_pbr',
    pbrMetallicRoughness: {
      baseColorFactor: [0.94, 0.90, 0.84, 1],
      metallicFactor: 0.0,
      roughnessFactor: 1.0,
      baseColorTexture: { index: 4 },
      metallicRoughnessTexture: { index: 6 },
    },
    normalTexture: { index: 5, scale: 1.1 },
    occlusionTexture: { index: 6 },
  },
  {
    name: 'oak_leaves_mask',
    pbrMetallicRoughness: {
      baseColorFactor: [0.86, 0.94, 0.78, 1],
      metallicFactor: 0.0,
      roughnessFactor: 0.72,
      baseColorTexture: { index: 7 },
    },
    alphaMode: 'MASK',
    alphaCutoff: 0.40,
    doubleSided: true,
  },
];

const meshes = [
  { name: 'tree_pine', prims: [{ data: pine.br, materialIdx: 0 }, { data: pine.lf, materialIdx: 1 }] },
  { name: 'tree_oak',  prims: [{ data: oak.br,  materialIdx: 2 }, { data: oak.lf,  materialIdx: 3 }] },
];

const glbPath = path.join(OUT_DIR, '_botanical_trees_tmp.glb');
const n3dPath = path.join(OUT_DIR, 'botanical_trees.n3d');
const glbBytes = writeGLB(glbPath, { meshes, materials, images });
const glbGz = zlib.gzipSync(fs.readFileSync(glbPath), { level: 9 }).length;
const rep = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 12, auditPsnr: true });
fs.unlinkSync(glbPath);

console.log(`\nDONE! botanical_trees.n3d: ${(rep.total_bytes / 1024).toFixed(1)} KB (${(glbBytes / rep.total_bytes).toFixed(2)}x smaller than ${(glbBytes / 1048576).toFixed(2)} MB raw GLB / ${(glbGz / rep.total_bytes).toFixed(2)}x vs gz GLB) | ${materials.length} mats | ${rep.textures.length} AVIF maps!`);
