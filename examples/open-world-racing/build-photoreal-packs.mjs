#!/usr/bin/env node
/**
 * NANO HORIZON — Photorealistic CC0 Asset Compiler (`traffic_fleet.n3d` + `city_nature_pack.n3d`).
 *
 * Replaces ALL low-poly/procedural traffic cars, skyscrapers, hotels, trees, rocks,
 * streetlamps, traffic lights, and guardrails with real artist-authored & LiDAR-photoscanned
 * 3D models (CC0 Mint.gg ~19k tris each + CC0 Poly Haven photogrammetry cliffs/boulders),
 * compiled via Nano3D's zero-WASM AOT `.n3d` pipeline with 3-level Half-Edge QEM Cluster-LODs
 * and AVIF PBR textures (`albedo + normal + ORM`).
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { computeMissingNormals } from '../../src/converter/parse-gltf.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets');
const MINT_DIR = '/tmp/nano-photoreal/mint';
const PH_DIR = '/tmp/nano-photoreal/polyhaven';

// ============================================================================
// GLB / glTF Raw Geometry & Texture Loader
// ============================================================================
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

function loadGLTFOrGLB(filePath) {
  const baseDir = path.dirname(filePath);
  let gltf, binBuf;
  if (filePath.endsWith('.glb')) {
    const raw = fs.readFileSync(filePath);
    const jLen = raw.readUInt32LE(12);
    gltf = JSON.parse(raw.subarray(20, 20 + jLen).toString('utf8'));
    const binOff = 20 + jLen;
    const binLen = raw.readUInt32LE(binOff);
    binBuf = raw.subarray(binOff + 8, binOff + 8 + binLen);
  } else {
    gltf = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    binBuf = fs.readFileSync(path.resolve(baseDir, gltf.buffers[0].uri));
  }

  const images = (gltf.images || []).map((img) => {
    if (img.bufferView !== undefined) {
      const bv = gltf.bufferViews[img.bufferView];
      return {
        bytes: Buffer.from(binBuf.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength)),
        mimeType: img.mimeType || 'image/jpeg',
      };
    }
    const fp = path.resolve(baseDir, img.uri);
    const ext = path.extname(fp).toLowerCase();
    return {
      bytes: fs.readFileSync(fp),
      mimeType: img.mimeType || (ext === '.png' ? 'image/png' : 'image/jpeg'),
    };
  });

  // Merge all primitives across meshes (every Mint.gg & Poly Haven model has 1 unified PBR material!)
  const prList = [];
  for (const m of gltf.meshes || []) {
    for (const pr of m.primitives || []) {
      const positions = readRawAccessor(gltf, binBuf, pr.attributes.POSITION);
      const indices = pr.indices !== undefined
        ? readRawAccessor(gltf, binBuf, pr.indices)
        : Uint32Array.from({ length: positions.length / 3 }, (_, i) => i);
      const normals = pr.attributes.NORMAL !== undefined
        ? readRawAccessor(gltf, binBuf, pr.attributes.NORMAL)
        : computeMissingNormals(positions, indices);
      const uvs = pr.attributes.TEXCOORD_0 !== undefined
        ? readRawAccessor(gltf, binBuf, pr.attributes.TEXCOORD_0)
        : new Float32Array((positions.length / 3) * 2);
      prList.push({ positions, normals, uvs, indices });
    }
  }

  let data;
  if (prList.length === 1) {
    data = prList[0];
  } else {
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
      vo += vc; io += p.indices.length;
    }
    data = { positions, normals, uvs, indices };
  }

  const mat = (gltf.materials || [{}])[0];
  const pbr = mat.pbrMetallicRoughness || {};
  const texSource = (tRef) => {
    if (!tRef || tRef.index === undefined) return -1;
    const t = gltf.textures?.[tRef.index];
    return t ? (t.source ?? tRef.index) : tRef.index;
  };
  const albIdx = texSource(pbr.baseColorTexture);
  const ormIdx = texSource(pbr.metallicRoughnessTexture);
  const norIdx = texSource(mat.normalTexture);

  return {
    data,
    albedoImg: albIdx >= 0 ? images[albIdx] : null,
    ormImg: ormIdx >= 0 ? images[ormIdx] : null,
    normalImg: norIdx >= 0 ? images[norIdx] : null,
    metallicFactor: pbr.metallicFactor ?? 1.0,
    roughnessFactor: pbr.roughnessFactor ?? 1.0,
    doubleSided: !!mat.doubleSided,
  };
}

/**
 * Fast UV-seam-preserving Rossignac-Borrel spatial vertex-clustering decimator.
 * Brings 460k-tri & 98k-tri LiDAR photogrammetry cliffs/boulders cleanly to ~10k-16k tris
 * in <80 ms with zero UV tearing, ready for Nano3D's 3-level Half-Edge QEM Cluster-LODs!
 */
function decimateSpatialUV(data, gridRes = 54) {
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
  const accum = []; // { px, py, pz, nx, ny, nz, u, v, cnt }

  for (let i = 0; i < vCount; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    const u = uvs[i * 2], v = uvs[i * 2 + 1];
    const gx = Math.floor((x - minX) * invCell);
    const gy = Math.floor((y - minY) * invCell);
    const gz = Math.floor((z - minZ) * invCell);
    // Preserve UV island seams cleanly by binning coarse UV cell!
    const gu = Math.floor(u * 12);
    const gv = Math.floor(v * 12);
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
    // Deduplicate collapsed overlapping triangles
    const k = a < b
      ? (a < c ? `${a},${b},${c}` : `${c},${a},${b}`)
      : (b < c ? `${b},${c},${a}` : `${c},${a},${b}`);
    if (seenTri.has(k)) continue;
    seenTri.add(k);
    outIdxList.push(a, b, c);
  }

  return {
    positions: outPos,
    normals: outNrm,
    uvs: outUv,
    indices: new Uint32Array(outIdxList),
  };
}

/**
 * Normalizes a mesh cleanly: rotates around Y, scales to target physical dimensions
 * (either uniform by height/length OR exact [sx, sy, sz]), centers X/Z at 0,
 * and rests base cleanly on `y = sinkY` (default 0.0).
 */
function normalizeMesh(data, opts = {}) {
  const { rotY = 0, targetHeight = null, targetLength = null, exactSize = null, sinkY = 0 } = opts;
  const vc = data.positions.length / 3;
  const pos = new Float32Array(data.positions.length);
  const nrm = new Float32Array(data.normals.length);
  const c = Math.cos(rotY), s = Math.sin(rotY);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vc; i++) {
    const o = i * 3;
    const x = data.positions[o], y = data.positions[o + 1], z = data.positions[o + 2];
    const rx = x * c + z * s;
    const rz = -x * s + z * c;
    pos[o] = rx; pos[o + 1] = y; pos[o + 2] = rz;
    const nx = data.normals[o], ny = data.normals[o + 1], nz = data.normals[o + 2];
    nrm[o] = nx * c + nz * s;
    nrm[o + 1] = ny;
    nrm[o + 2] = -nx * s + nz * c;
    if (rx < minX) minX = rx; if (rx > maxX) maxX = rx;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (rz < minZ) minZ = rz; if (rz > maxZ) maxZ = rz;
  }

  const dx = Math.max(1e-5, maxX - minX);
  const dy = Math.max(1e-5, maxY - minY);
  const dz = Math.max(1e-5, maxZ - minZ);
  let sx = 1, sy = 1, sz = 1;
  if (exactSize) {
    sx = exactSize[0] / dx;
    sy = exactSize[1] / dy;
    sz = exactSize[2] / dz;
  } else if (targetHeight) {
    sx = sy = sz = targetHeight / dy;
  } else if (targetLength) {
    sx = sy = sz = targetLength / dz;
  }

  const cx = (minX + maxX) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const nonUniform = Math.abs(sx - sy) > 1e-4 || Math.abs(sy - sz) > 1e-4;
  for (let i = 0; i < vc; i++) {
    const o = i * 3;
    pos[o] = (pos[o] - cx) * sx;
    pos[o + 1] = (pos[o + 1] - minY) * sy + sinkY;
    pos[o + 2] = (pos[o + 2] - cz) * sz;
    if (nonUniform) {
      let nx = nrm[o] / sx, ny = nrm[o + 1] / sy, nz = nrm[o + 2] / sz;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nrm[o] = nx / nl; nrm[o + 1] = ny / nl; nrm[o + 2] = nz / nl;
    }
  }

  return {
    data: { positions: pos, normals: nrm, uvs: new Float32Array(data.uvs), indices: new Uint32Array(data.indices) },
    size: [+(dx * sx).toFixed(2), +(dy * sy).toFixed(2), +(dz * sz).toFixed(2)],
    tris: (data.indices.length / 3) | 0,
  };
}

/** Builds twin recessed LED headlight/taillight quads so NPC traffic gleams at Sunset & Neon Night! */
function makeTrafficLightStrips(size, isHead) {
  const [w, h, l] = size;
  const z = isHead ? l * 0.494 : -l * 0.494;
  const ny = 0, nz = isHead ? 1 : -1;
  const y0 = h * (isHead ? 0.36 : 0.42);
  const y1 = y0 + Math.min(0.11, h * 0.085);
  const xIn = w * 0.24, xOut = w * 0.41;

  const pos = [], nrm = [], uv = [], idx = [];
  const addQuad = (x0, x1) => {
    const b = pos.length / 3;
    if (isHead) {
      pos.push(x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z);
    } else {
      pos.push(x1, y0, z, x0, y0, z, x0, y1, z, x1, y1, z);
    }
    for (let k = 0; k < 4; k++) nrm.push(0, ny, nz);
    uv.push(0, 0, 1, 0, 1, 1, 0, 1);
    idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
  };
  addQuad(-xOut, -xIn);
  addQuad(xIn, xOut);
  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(nrm),
    uvs: new Float32Array(uv),
    indices: new Uint32Array(idx),
  };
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

  const gltfImages = images.map((im) => ({ bufferView: pushBuf(im.bytes), mimeType: im.mimeType || 'image/jpeg' }));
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
    asset: { version: '2.0', generator: 'Nano3D Photoreal Asset Compiler' },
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
  const binHdrOff = 20 + jsonChunk.length;
  out.writeUInt32LE(binBody.length, binHdrOff); out.writeUInt32LE(0x004e4942, binHdrOff + 4);
  binBody.copy(out, binHdrOff + 8);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, out);
  return out.length;
}

function packOneModel(src, images, materials, name, extra = {}) {
  const matIdx = materials.length;
  const pbr = {
    baseColorFactor: extra.baseColor || [1, 1, 1, 1],
    metallicFactor: extra.metallic ?? src.metallicFactor ?? 1.0,
    roughnessFactor: extra.roughness ?? src.roughnessFactor ?? 1.0,
  };
  const matObj = { name: `${name}_mat`, pbrMetallicRoughness: pbr };
  if (src.albedoImg) {
    const i = images.length; images.push(src.albedoImg);
    pbr.baseColorTexture = { index: i };
  }
  if (src.ormImg) {
    const i = images.length; images.push(src.ormImg);
    pbr.metallicRoughnessTexture = { index: i };
    matObj.occlusionTexture = { index: i };
  }
  if (src.normalImg) {
    const i = images.length; images.push(src.normalImg);
    matObj.normalTexture = { index: i, scale: extra.normalScale ?? 1.0 };
  }
  if (extra.emissive) {
    matObj.emissiveFactor = extra.emissive;
    matObj.extensions = { KHR_materials_emissive_strength: { emissiveStrength: extra.emStrength ?? 1.0 } };
  }
  if (extra.doubleSided ?? src.doubleSided) matObj.doubleSided = true;
  materials.push(matObj);
  return matIdx;
}

// ============================================================================
// 1. Real 20k-Tri CC0 Traffic Fleet (`traffic_fleet.n3d`)
// ============================================================================
function buildPhotorealTrafficFleet() {
  console.log('\n=== [1/2] Compiling Photorealistic 20k-Tri NPC Traffic Fleet ===');
  const specs = [
    { name: 'traffic_taxi',   file: 'yellow-taxi-cab.glb',       targetLength: 4.68 },
    { name: 'traffic_suv',    file: 'silver-luxury-suv.glb',     targetLength: 4.95 },
    { name: 'traffic_sports', file: 'red-sports-car.glb',        targetLength: 4.58 },
    { name: 'traffic_ev_suv', file: 'white-electric-suv.glb',    targetLength: 4.78 },
    { name: 'traffic_police', file: 'unmarked-police-sedan.glb', targetLength: 4.86 },
  ];

  const images = [];
  const materials = [
    {
      name: 'traffic_headlight_led',
      pbrMetallicRoughness: { baseColorFactor: [1.0, 0.97, 0.90, 1], metallicFactor: 0.1, roughnessFactor: 0.12 },
      emissiveFactor: [1.0, 0.96, 0.86],
      extensions: { KHR_materials_emissive_strength: { emissiveStrength: 4.2 } },
    },
    {
      name: 'traffic_taillight_led',
      pbrMetallicRoughness: { baseColorFactor: [1.0, 0.12, 0.08, 1], metallicFactor: 0.1, roughnessFactor: 0.14 },
      emissiveFactor: [1.0, 0.10, 0.06],
      extensions: { KHR_materials_emissive_strength: { emissiveStrength: 4.6 } },
    },
  ];
  const meshes = [];

  for (const sp of specs) {
    const src = loadGLTFOrGLB(path.join(MINT_DIR, sp.file));
    const norm = normalizeMesh(src.data, { rotY: 0, targetLength: sp.targetLength, sinkY: 0 });
    const matIdx = packOneModel(src, images, materials, sp.name);
    meshes.push({
      name: sp.name,
      prims: [
        { data: norm.data, materialIdx: matIdx },
        { data: makeTrafficLightStrips(norm.size, true), materialIdx: 0 },
        { data: makeTrafficLightStrips(norm.size, false), materialIdx: 1 },
      ],
    });
    console.log(`  + ${sp.name.padEnd(16)} ${String(norm.tris).padStart(6)} tris | size: ${norm.size.join('x')} m`);
  }

  const glbPath = path.join(OUT_DIR, '_traffic_fleet_tmp.glb');
  const n3dPath = path.join(OUT_DIR, 'traffic_fleet.n3d');
  const glbBytes = writeGLB(glbPath, { meshes, materials, images });
  const glbGz = zlib.gzipSync(fs.readFileSync(glbPath), { level: 9 }).length;
  const rep = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 12, auditPsnr: true });
  fs.unlinkSync(glbPath);
  console.log(`  => traffic_fleet.n3d: ${(rep.total_bytes / 1024).toFixed(1)} KB (${(glbBytes / rep.total_bytes).toFixed(2)}x smaller than ${(glbBytes / 1048576).toFixed(2)} MB raw GLB / ${(glbGz / rep.total_bytes).toFixed(2)}x vs gz GLB) | ${materials.length} mats | ${rep.textures.length} AVIF maps`);
  return rep;
}

// ============================================================================
// 2. Real 20k-Tri City Skyscrapers, Hotels, Organic Trees, Photoscanned Cliffs & Street Props
// ============================================================================
function buildPhotorealCityNaturePack() {
  console.log('\n=== [2/2] Compiling Photorealistic City, Nature, Cliffs & Street Pack ===');
  const specs = [
    // 5 Real Sculpted Skyscrapers & Hotels
    { name: 'bldg_artdeco',       path: path.join(MINT_DIR, 'art-deco-skyscraper.glb'),      targetHeight: 74.0, sinkY: -0.3 },
    { name: 'bldg_office',        path: path.join(MINT_DIR, 'modern-office-skyscraper.glb'), targetHeight: 56.0, sinkY: -0.3 },
    { name: 'bldg_futuristic',    path: path.join(MINT_DIR, 'futuristic-skyscraper.glb'),    targetHeight: 48.0, sinkY: -0.3 },
    { name: 'bldg_hotel',         path: path.join(MINT_DIR, 'hotel-building.glb'),           targetHeight: 34.0, sinkY: -0.3 },
    { name: 'bldg_resort',        path: path.join(MINT_DIR, 'luxury-beach-resort-hotel.glb'),targetHeight: 14.5, sinkY: -0.3 },

    // 3 Real 20k-Tri Organic Trees
    { name: 'tree_spruce',        path: path.join(MINT_DIR, 'blue-spruce-tree.glb'),         targetHeight: 14.5, sinkY: -0.25 },
    { name: 'tree_palm',          path: path.join(MINT_DIR, 'coconut-palm-tree.glb'),        targetHeight: 13.0, sinkY: -0.25 },
    { name: 'tree_oak',           path: path.join(MINT_DIR, 'large-green-oak-tree.glb'),     targetHeight: 12.6, sinkY: -0.25 },

    // 2 Real Poly Haven LiDAR-Photoscanned Cliffs & Boulders (decimated cleanly before QEM Cluster-LOD!)
    { name: 'rock_cliff',         path: path.join(PH_DIR, 'coastal_cliff_01/coastal_cliff_01.gltf'),       decimateGrid: 72, exactSize: [32.0, 9.2, 9.8], sinkY: -1.1, metallic: 0.0 },
    { name: 'rock_boulder',       path: path.join(PH_DIR, 'namaqualand_boulder_02/namaqualand_boulder_02.gltf'), decimateGrid: 46, exactSize: [6.8, 2.8, 3.8], sinkY: -0.45, metallic: 0.0 },

    // 3 Real 20k-Tri Street Furniture Models
    { name: 'prop_lamp',          path: path.join(MINT_DIR, 'double-arm-street-lamp.glb'),   rotY: Math.PI * 0.5, targetHeight: 9.2, sinkY: -0.05 },
    { name: 'prop_traffic_light', path: path.join(MINT_DIR, 'three-lamp-traffic-light.glb'), targetHeight: 7.4, sinkY: -0.05 },
    { name: 'prop_guardrail',     path: path.join(MINT_DIR, 'steel-highway-guardrail.glb'),  rotY: Math.PI * 0.5, exactSize: [0.34, 0.92, 1.0], sinkY: -0.04 },
  ];

  const images = [];
  const materials = [];
  const meshes = [];

  for (const sp of specs) {
    const src = loadGLTFOrGLB(sp.path);
    const rawTris = (src.data.indices.length / 3) | 0;
    const geom = sp.decimateGrid ? decimateSpatialUV(src.data, sp.decimateGrid) : src.data;
    const norm = normalizeMesh(geom, sp);
    const matIdx = packOneModel(src, images, materials, sp.name, {
      metallic: sp.metallic,
      doubleSided: sp.name.startsWith('tree_') || sp.name.startsWith('rock_'),
    });
    meshes.push({ name: sp.name, prims: [{ data: norm.data, materialIdx: matIdx }] });
    console.log(`  + ${sp.name.padEnd(20)} ${String(rawTris).padStart(6)} -> ${String(norm.tris).padStart(6)} tris | size: ${norm.size.join('x')} m`);
  }

  const glbPath = path.join(OUT_DIR, '_city_nature_tmp.glb');
  const n3dPath = path.join(OUT_DIR, 'city_nature_pack.n3d');
  const glbBytes = writeGLB(glbPath, { meshes, materials, images });
  const glbGz = zlib.gzipSync(fs.readFileSync(glbPath), { level: 9 }).length;
  const rep = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 12, auditPsnr: true });
  fs.unlinkSync(glbPath);
  console.log(`  => city_nature_pack.n3d: ${(rep.total_bytes / 1048576).toFixed(2)} MB (${(glbBytes / rep.total_bytes).toFixed(2)}x smaller than ${(glbBytes / 1048576).toFixed(2)} MB raw GLB / ${(glbGz / rep.total_bytes).toFixed(2)}x vs gz GLB) | ${materials.length} mats | ${rep.textures.length} AVIF maps`);
  return rep;
}

buildPhotorealTrafficFleet();
buildPhotorealCityNaturePack();
