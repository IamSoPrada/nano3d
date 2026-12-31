#!/usr/bin/env node
/**
 * NANO HORIZON — Photoscanned CC0 Urban Streetscape & Furniture Pack (`urban_props.n3d`).
 *
 * Compiles REAL photoscanned Poly Haven CC0 1K glTF 3D models into a compact zero-WASM `.n3d`
 * pack with 3-level Half-Edge QEM Cluster-LODs and AVIF PBR maps (`albedo + normal + ORM`):
 *   - `urban_lamp`    : Poly Haven `street_lamp_01` (cast-iron pedestrian sidewalk lamp + warm emissive lantern)
 *   - `urban_planter` : Poly Haven `planter_box_01` + `shrub_02` (sidewalk planter overflowing with leafy greenery)
 *   - `urban_shrub`   : Poly Haven `shrub_02` (standalone photoscanned landscaping bush)
 *   - `urban_bench`   : Poly Haven `painted_wooden_bench` (photoscanned sidewalk bench)
 *   - `urban_hydrant` : Poly Haven `fire_hydrant` (photoscanned cast-iron red street fire hydrant)
 *   - `urban_trash`   : Poly Haven `metal_trash_can` (photoscanned galvanized sidewalk trash bin)
 *   - `urban_utility` : Poly Haven `utility_box_01` (photoscanned sidewalk electrical/traffic utility cabinet)
 *   - `urban_ac`      : Poly Haven `exterior_aircon_unit` (photoscanned building facade/rooftop HVAC unit)
 *   - `urban_barrier` : Poly Haven `concrete_road_barrier` (photoscanned weathered Jersey highway barrier)
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { computeMissingNormals } from '../../src/converter/parse-gltf.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets');
const SRC_DIR = '/tmp/nano-urban-cc0';

function findFFmpeg() {
  for (const p of ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', '/usr/bin/ffmpeg']) {
    if (fs.existsSync(p)) return p;
  }
  return 'ffmpeg';
}
const FFMPEG = findFFmpeg();

function decodeImageToRGBA(filePath, size = 512) {
  return new Uint8Array(execFileSync(FFMPEG, [
    '-v', 'error', '-i', filePath,
    '-vf', `scale=${size}:${size}:flags=lanczos`,
    '-f', 'rawvideo', '-pix_fmt', 'rgba', '-',
  ], { maxBuffer: 32 * 1024 * 1024 }));
}

function encodeRGBAToPNG(rgba, w, h, keepAlpha = false) {
  return execFileSync(FFMPEG, [
    '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${w}x${h}`, '-i', '-',
    '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', keepAlpha ? 'rgba' : 'rgb24', '-',
  ], { input: Buffer.from(rgba), maxBuffer: 32 * 1024 * 1024 });
}

function dilateAlphaRGB(rgba, w, h, passes = 8) {
  let src = new Uint8Array(rgba);
  let dst = new Uint8Array(rgba);
  let solid = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) solid[i] = src[i * 4 + 3] >= 48 ? 1 : 0;
  for (let p = 0; p < passes; p++) {
    const nextSolid = new Uint8Array(solid);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (solid[idx]) continue;
        let r = 0, g = 0, b = 0, cnt = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy; if (yy < 0 || yy >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx; if (xx < 0 || xx >= w) continue;
            const ni = yy * w + xx;
            if (solid[ni]) { r += src[ni * 4]; g += src[ni * 4 + 1]; b += src[ni * 4 + 2]; cnt++; }
          }
        }
        if (cnt > 0) {
          dst[idx * 4] = Math.round(r / cnt);
          dst[idx * 4 + 1] = Math.round(g / cnt);
          dst[idx * 4 + 2] = Math.round(b / cnt);
          nextSolid[idx] = 1;
        }
      }
    }
    src = new Uint8Array(dst);
    solid = nextSolid;
  }
  for (let i = 0; i < w * h; i++) dst[i * 4 + 3] = rgba[i * 4 + 3];
  return dst;
}

function readRawAccessor(gltf, binBuf, accIdx) {
  const acc = gltf.accessors[accIdx];
  const bv = gltf.bufferViews[acc.bufferView];
  const compCnt = acc.type === 'SCALAR' ? 1 : acc.type === 'VEC2' ? 2 : acc.type === 'VEC3' ? 3 : 4;
  const Ctor = {
    5120: Int8Array, 5121: Uint8Array, 5122: Int16Array,
    5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array,
  }[acc.componentType];
  const bpe = Ctor.BYTES_PER_ELEMENT;
  const start = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const stride = bv.byteStride || compCnt * bpe;
  const out = acc.componentType === 5126
    ? new Float32Array(acc.count * compCnt)
    : new Uint32Array(acc.count * compCnt);
  const dv = new DataView(binBuf.buffer, binBuf.byteOffset, binBuf.byteLength);
  for (let i = 0; i < acc.count; i++) {
    for (let k = 0; k < compCnt; k++) {
      const off = start + i * stride + k * bpe;
      let val;
      if (acc.componentType === 5126) val = dv.getFloat32(off, true);
      else if (acc.componentType === 5125) val = dv.getUint32(off, true);
      else if (acc.componentType === 5123) val = dv.getUint16(off, true);
      else if (acc.componentType === 5121) val = dv.getUint8(off);
      else if (acc.componentType === 5122) val = dv.getInt16(off, true);
      else val = dv.getInt8(off);
      out[i * compCnt + k] = val;
    }
  }
  return out;
}

function rotateQuat(v, q) {
  if (!q) return v;
  const [x, y, z] = v;
  const [qx, qy, qz, qw] = q;
  const ix = qw * x + qy * z - qz * y;
  const iy = qw * y + qz * x - qx * z;
  const iz = qw * z + qx * y - qy * x;
  const iw = -qx * x - qy * y - qz * z;
  return [
    ix * qw + iw * -qx + iy * -qz - iz * -qy,
    iy * qw + iw * -qy + iz * -qx - ix * -qz,
    iz * qw + iw * -qz + ix * -qy - iy * -qx,
  ];
}

/**
 * Loads selected node indices (and optional primitive filter) from a Poly Haven 1K glTF,
 * applying node TRS transforms in world space.
 */
function loadPolyHavenGLTF(id, { nodeIndices = null, matFilter = null, texSize = 512, isMask = false } = {}) {
  const dir = path.join(SRC_DIR, id);
  const gltfPath = path.join(dir, `${id}.gltf`);
  const gltf = JSON.parse(fs.readFileSync(gltfPath, 'utf8'));
  const binBuf = fs.readFileSync(path.resolve(dir, gltf.buffers[0].uri));

  const useNodes = nodeIndices || gltf.scenes[0].nodes;
  const prList = [];

  for (const ni of useNodes) {
    const node = gltf.nodes[ni];
    if (node.mesh == null) continue;
    const tr = node.translation || [0, 0, 0];
    const rot = node.rotation || null;
    const sc = node.scale || [1, 1, 1];
    const mesh = gltf.meshes[node.mesh];

    for (const pr of mesh.primitives) {
      if (matFilter && !matFilter(pr.material, gltf.materials[pr.material])) continue;
      const rawPos = readRawAccessor(gltf, binBuf, pr.attributes.POSITION);
      const indices = pr.indices !== undefined
        ? readRawAccessor(gltf, binBuf, pr.indices)
        : Uint32Array.from({ length: rawPos.length / 3 }, (_, i) => i);
      const rawNrm = pr.attributes.NORMAL !== undefined
        ? readRawAccessor(gltf, binBuf, pr.attributes.NORMAL)
        : computeMissingNormals(rawPos, indices);
      const uvs = pr.attributes.TEXCOORD_0 !== undefined
        ? readRawAccessor(gltf, binBuf, pr.attributes.TEXCOORD_0)
        : new Float32Array((rawPos.length / 3) * 2);

      const vc = rawPos.length / 3;
      const positions = new Float32Array(rawPos.length);
      const normals = new Float32Array(rawNrm.length);
      for (let i = 0; i < vc; i++) {
        const o = i * 3;
        const scaled = [rawPos[o] * sc[0], rawPos[o + 1] * sc[1], rawPos[o + 2] * sc[2]];
        const rPos = rotateQuat(scaled, rot);
        positions[o]     = rPos[0] + tr[0];
        positions[o + 1] = rPos[1] + tr[1];
        positions[o + 2] = rPos[2] + tr[2];

        const rNrm = rotateQuat([rawNrm[o], rawNrm[o + 1], rawNrm[o + 2]], rot);
        const nl = Math.hypot(rNrm[0], rNrm[1], rNrm[2]) || 1;
        normals[o]     = rNrm[0] / nl;
        normals[o + 1] = rNrm[1] / nl;
        normals[o + 2] = rNrm[2] / nl;
      }
      prList.push({ positions, normals, uvs, indices });
    }
  }

  let vTot = 0, iTot = 0;
  for (const p of prList) { vTot += p.positions.length / 3; iTot += p.indices.length; }
  const positions = new Float32Array(vTot * 3);
  const normals = new Float32Array(vTot * 3);
  const uvs = new Float32Array(vTot * 2);
  const indices = new Uint32Array(iTot);
  let vo = 0, io = 0;
  for (const p of prList) {
    const vc = p.positions.length / 3;
    positions.set(p.positions, vo * 3);
    normals.set(p.normals, vo * 3);
    uvs.set(p.uvs, vo * 2);
    for (let k = 0; k < p.indices.length; k++) indices[io + k] = p.indices[k] + vo;
    vo += vc;
    io += p.indices.length;
  }

  const mat = gltf.materials[0];
  const pbr = mat.pbrMetallicRoughness || {};
  const texPath = (tRef) => {
    if (!tRef || tRef.index === undefined) return null;
    const srcIdx = gltf.textures[tRef.index].source;
    return path.resolve(dir, gltf.images[srcIdx].uri);
  };

  const albFile = texPath(pbr.baseColorTexture);
  const norFile = texPath(mat.normalTexture);
  const armFile = texPath(pbr.metallicRoughnessTexture);

  let albRgba = decodeImageToRGBA(albFile, texSize);
  if (isMask) albRgba = dilateAlphaRGB(albRgba, texSize, texSize, 8);
  const norRgba = decodeImageToRGBA(norFile, texSize);
  const armRgba = decodeImageToRGBA(armFile, texSize);

  return {
    data: { positions, normals, uvs, indices },
    albedoPng: encodeRGBAToPNG(albRgba, texSize, texSize, isMask),
    normalPng: encodeRGBAToPNG(norRgba, texSize, texSize, false),
    ormPng:    encodeRGBAToPNG(armRgba, texSize, texSize, false),
    metallic: pbr.metallicFactor ?? 1.0,
    roughness: pbr.roughnessFactor ?? 1.0,
    alphaCutoff: mat.alphaCutoff ?? 0.45,
  };
}

function decimateSpatialUV(data, gridRes = 42) {
  const { positions, normals, uvs, indices } = data;
  const vCount = positions.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vCount; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-5);
  const invCell = gridRes / span;
  const cellMap = new Map();
  const vertToNew = new Uint32Array(vCount);
  const accum = [];

  for (let i = 0; i < vCount; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    const u = uvs[i * 2], v = uvs[i * 2 + 1];
    const gx = Math.floor((x - minX) * invCell);
    const gy = Math.floor((y - minY) * invCell);
    const gz = Math.floor((z - minZ) * invCell);
    const gu = Math.floor(u * 14);
    const gv = Math.floor(v * 14);
    const key = `${gx},${gy},${gz},${gu},${gv}`;
    let id = cellMap.get(key);
    if (id === undefined) {
      id = accum.length;
      cellMap.set(key, id);
      accum.push({ px: 0, py: 0, pz: 0, nx: 0, ny: 0, nz: 0, u: 0, v: 0, cnt: 0 });
    }
    const c = accum[id];
    c.px += x; c.py += y; c.pz += z;
    c.nx += normals[i * 3]; c.ny += normals[i * 3 + 1]; c.nz += normals[i * 3 + 2];
    c.u += u; c.v += v;
    c.cnt++;
    vertToNew[i] = id;
  }

  const outV = accum.length;
  const outPos = new Float32Array(outV * 3);
  const outNrm = new Float32Array(outV * 3);
  const outUv = new Float32Array(outV * 2);
  for (let i = 0; i < outV; i++) {
    const c = accum[i];
    const inv = 1 / c.cnt;
    outPos[i * 3] = c.px * inv;
    outPos[i * 3 + 1] = c.py * inv;
    outPos[i * 3 + 2] = c.pz * inv;
    const nl = Math.hypot(c.nx, c.ny, c.nz) || 1;
    outNrm[i * 3] = c.nx / nl;
    outNrm[i * 3 + 1] = c.ny / nl;
    outNrm[i * 3 + 2] = c.nz / nl;
    outUv[i * 2] = c.u * inv;
    outUv[i * 2 + 1] = c.v * inv;
  }

  const outIdxList = [];
  const seenTri = new Set();
  for (let i = 0; i < indices.length; i += 3) {
    const a = vertToNew[indices[i]];
    const b = vertToNew[indices[i + 1]];
    const c = vertToNew[indices[i + 2]];
    if (a === b || b === c || a === c) continue;
    const k = a < b
      ? (a < c ? `${a},${b},${c}` : `${c},${a},${b}`)
      : (b < c ? `${b},${c},${a}` : `${c},${a},${b}`);
    if (seenTri.has(k)) continue;
    seenTri.add(k);
    outIdxList.push(a, b, c);
  }
  return { positions: outPos, normals: outNrm, uvs: outUv, indices: new Uint32Array(outIdxList) };
}

function normalizeGeom(data, { targetHeight = null, targetWidth = null, exactScale = null, liftY = 0.0 } = {}) {
  const vc = data.positions.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vc; i++) {
    const x = data.positions[i * 3], y = data.positions[i * 3 + 1], z = data.positions[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  let sx = 1, sy = 1, sz = 1;
  if (exactScale) {
    [sx, sy, sz] = exactScale;
  } else if (targetHeight) {
    sx = sy = sz = targetHeight / Math.max(1e-4, maxY - minY);
  } else if (targetWidth) {
    sx = sy = sz = targetWidth / Math.max(1e-4, maxX - minX);
  }
  const cx = (minX + maxX) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const pos = new Float32Array(data.positions.length);
  for (let i = 0; i < vc; i++) {
    pos[i * 3]     = (data.positions[i * 3] - cx) * sx;
    pos[i * 3 + 1] = (data.positions[i * 3 + 1] - minY) * sy + liftY;
    pos[i * 3 + 2] = (data.positions[i * 3 + 2] - cz) * sz;
  }
  return { positions: pos, normals: new Float32Array(data.normals), uvs: new Float32Array(data.uvs), indices: new Uint32Array(data.indices) };
}

function writeGLB(outPath, { meshes, materials, images }) {
  const binChunks = [];
  let binOffset = 0;
  const bufferViews = [], accessors = [];
  const pushBuf = (typedOrBuf, target) => {
    const raw = Buffer.isBuffer(typedOrBuf) ? typedOrBuf : Buffer.from(typedOrBuf.buffer, typedOrBuf.byteOffset, typedOrBuf.byteLength);
    const pad = (4 - (binOffset & 3)) & 3;
    if (pad) { binChunks.push(Buffer.alloc(pad)); binOffset += pad; }
    const bvIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: raw.length, ...(target ? { target } : {}) });
    binChunks.push(raw); binOffset += raw.length;
    return bvIdx;
  };
  const pushAcc = (typed, compType, type, target, mm = false) => {
    const bv = pushBuf(typed, target);
    const cc = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : 3;
    const count = typed.length / cc;
    const acc = { bufferView: bv, componentType: compType, count, type };
    if (mm) {
      const mn = Array(cc).fill(Infinity), mx = Array(cc).fill(-Infinity);
      for (let i = 0; i < count; i++) for (let k = 0; k < cc; k++) {
        const v = typed[i * cc + k]; if (v < mn[k]) mn[k] = v; if (v > mx[k]) mx[k] = v;
      }
      acc.min = mn; acc.max = mx;
    }
    const idx = accessors.length; accessors.push(acc); return idx;
  };
  const gltfImages = images.map((png) => ({ bufferView: pushBuf(png), mimeType: 'image/png' }));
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
    asset: { version: '2.0', generator: 'Nano3D Poly Haven CC0 Urban Streetscape Compiler' },
    extensionsUsed: ['KHR_materials_emissive_strength'],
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
  const bh = 20 + jsonChunk.length;
  out.writeUInt32LE(binBody.length, bh); out.writeUInt32LE(0x004e4942, bh + 4);
  binBody.copy(out, bh + 8);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, out);
  return out.length;
}

console.log('Compiling 8 REAL photoscanned Poly Haven CC0 urban streetscape models...');

const mLampPost  = loadPolyHavenGLTF('street_lamp_01', { nodeIndices: [0], matFilter: (mi) => mi === 0 });
const mLampGlass = loadPolyHavenGLTF('street_lamp_01', { nodeIndices: [0], matFilter: (mi) => mi !== 0 });
const mPlanter   = loadPolyHavenGLTF('planter_box_01', { nodeIndices: [0] });
const mShrub     = loadPolyHavenGLTF('shrub_02', { nodeIndices: [1], isMask: true });
const mBench     = loadPolyHavenGLTF('painted_wooden_bench', { nodeIndices: [0] });
const mHydrant   = loadPolyHavenGLTF('fire_hydrant', { nodeIndices: [0, 1, 2, 3, 4] });
const mTrash     = loadPolyHavenGLTF('metal_trash_can', { nodeIndices: [0, 2, 3] });
const mUtility   = loadPolyHavenGLTF('utility_box_01', { nodeIndices: [0] });
const mAircon    = loadPolyHavenGLTF('exterior_aircon_unit', { nodeIndices: [0], matFilter: (mi) => mi === 0 });
const mBarrier   = loadPolyHavenGLTF('concrete_road_barrier', { nodeIndices: [0] });

const images = [];
const materials = [];
function regPBR(name, loaded, opts = {}) {
  const baseIdx = images.length;
  images.push(loaded.albedoPng, loaded.normalPng, loaded.ormPng);
  const matIdx = materials.length;
  materials.push({
    name,
    pbrMetallicRoughness: {
      baseColorFactor: opts.baseColor || [1, 1, 1, 1],
      metallicFactor: opts.metallic ?? loaded.metallic,
      roughnessFactor: opts.roughness ?? loaded.roughness,
      baseColorTexture: { index: baseIdx },
      metallicRoughnessTexture: { index: baseIdx + 2 },
    },
    normalTexture: { index: baseIdx + 1, scale: 1.0 },
    occlusionTexture: { index: baseIdx + 2 },
    ...(opts.isMask ? { alphaMode: 'MASK', alphaCutoff: 0.42, doubleSided: true } : {}),
  });
  return matIdx;
}

const matLamp    = regPBR('ph_street_lamp_01', mLampPost);
const matPlanter = regPBR('ph_planter_box_01', mPlanter);
const matShrub   = regPBR('ph_shrub_02_mask',  mShrub, { isMask: true, baseColor: [0.95, 0.98, 0.92, 1] });
const matBench   = regPBR('ph_wooden_bench',   mBench);
const matHydrant = regPBR('ph_fire_hydrant',   mHydrant);
const matTrash   = regPBR('ph_metal_trash',    mTrash);
const matUtility = regPBR('ph_utility_box',    mUtility);
const matAircon  = regPBR('ph_exterior_ac',    mAircon);
const matBarrier = regPBR('ph_road_barrier',   mBarrier);

// Warm glowing glass lantern globe for `street_lamp_01` (material #9 -> total 10 materials, well inside 128!)
const matLanternGlow = materials.length;
materials.push({
  name: 'ph_lantern_warm_glow',
  pbrMetallicRoughness: { baseColorFactor: [1.0, 0.88, 0.66, 1], metallicFactor: 0.05, roughnessFactor: 0.18 },
  emissiveFactor: [1.0, 0.78, 0.44],
  extensions: { KHR_materials_emissive_strength: { emissiveStrength: 3.2 } },
});

// Normalize & decimate dense photogrammetry scans to crisp real-time budgets (630..3,000 tris LOD0 -> 3 QEM LODs)
const gLampAll = (() => {
  // Normalize post & lantern glass together in the exact same coordinate frame (`4.35m` tall)
  const postDec = decimateSpatialUV(mLampPost.data, 56);
  const glassDec = decimateSpatialUV(mLampGlass.data, 28);
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const d of [postDec, glassDec]) {
    for (let i = 0; i < d.positions.length; i += 3) {
      const x = d.positions[i], y = d.positions[i + 1], z = d.positions[i + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  }
  const sc = 4.35 / Math.max(1e-4, maxY - minY);
  const cx = (minX + maxX) * 0.5, cz = (minZ + maxZ) * 0.5;
  const xform = (d) => {
    const pos = new Float32Array(d.positions.length);
    for (let i = 0; i < pos.length; i += 3) {
      pos[i]     = (d.positions[i] - cx) * sc;
      pos[i + 1] = (d.positions[i + 1] - minY) * sc;
      pos[i + 2] = (d.positions[i + 2] - cz) * sc;
    }
    return { positions: pos, normals: d.normals, uvs: d.uvs, indices: d.indices };
  };
  return [
    { materialIdx: matLamp,        data: xform(postDec) },
    { materialIdx: matLanternGlow, data: xform(glassDec) },
  ];
})();

const gPlanterBox = normalizeGeom(decimateSpatialUV(mPlanter.data, 40), { exactScale: [1.75, 1.35, 2.25] }); // ~1.60 x 0.57 x 0.93m
const gShrubInBox = normalizeGeom(decimateSpatialUV(mShrub.data, 36),   { exactScale: [0.62, 0.58, 0.52], liftY: 0.36 });
const gShrubSolo  = normalizeGeom(decimateSpatialUV(mShrub.data, 38),   { targetHeight: 1.35, liftY: -0.05 });
const gBench      = normalizeGeom(mBench.data,                          { targetWidth: 1.62 });
const gHydrant    = normalizeGeom(decimateSpatialUV(mHydrant.data, 34), { targetHeight: 0.82 });
const gTrash      = normalizeGeom(decimateSpatialUV(mTrash.data, 34),   { targetHeight: 0.96 });
const gUtility    = normalizeGeom(decimateSpatialUV(mUtility.data, 38), { targetHeight: 1.38 });
const gAircon     = normalizeGeom(decimateSpatialUV(mAircon.data, 34),  { targetHeight: 0.92 });
const gBarrier    = normalizeGeom(decimateSpatialUV(mBarrier.data, 38), { targetWidth: 2.10 });

const meshes = [
  { name: 'urban_lamp',    prims: gLampAll },
  { name: 'urban_planter', prims: [{ materialIdx: matPlanter, data: gPlanterBox }, { materialIdx: matShrub, data: gShrubInBox }] },
  { name: 'urban_shrub',   prims: [{ materialIdx: matShrub,   data: gShrubSolo }] },
  { name: 'urban_bench',   prims: [{ materialIdx: matBench,   data: gBench }] },
  { name: 'urban_hydrant', prims: [{ materialIdx: matHydrant, data: gHydrant }] },
  { name: 'urban_trash',   prims: [{ materialIdx: matTrash,   data: gTrash }] },
  { name: 'urban_utility', prims: [{ materialIdx: matUtility, data: gUtility }] },
  { name: 'urban_ac',      prims: [{ materialIdx: matAircon,  data: gAircon }] },
  { name: 'urban_barrier', prims: [{ materialIdx: matBarrier, data: gBarrier }] },
];

for (const m of meshes) {
  const tris = m.prims.reduce((s, p) => s + ((p.data.indices.length / 3) | 0), 0);
  console.log(`  + ${m.name.padEnd(16)} ${String(tris).padStart(5)} photoscanned tris (${m.prims.length} prims)`);
}

const glbPath = path.join(OUT_DIR, '_urban_props_tmp.glb');
const n3dPath = path.join(OUT_DIR, 'urban_props.n3d');
const glbBytes = writeGLB(glbPath, { meshes, materials, images });
const glbGz = zlib.gzipSync(fs.readFileSync(glbPath), { level: 9 }).length;
const rep = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 12, auditPsnr: true });
fs.unlinkSync(glbPath);

console.log(`\nDONE! urban_props.n3d: ${(rep.total_bytes / 1024).toFixed(1)} KB (${(glbBytes / rep.total_bytes).toFixed(2)}x smaller than ${(glbBytes / 1048576).toFixed(2)} MB raw GLB / ${(glbGz / rep.total_bytes).toFixed(2)}x vs gz GLB) | ${materials.length} mats | ${rep.textures.length} AVIF maps!`);
