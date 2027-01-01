#!/usr/bin/env node
/**
 * NANO HORIZON — AOT Real-World GLB (incl. Draco!) -> Zero-WASM `.n3d` Vehicle Compiler.
 *
 * Compiles real museum-grade open-source 3D car models into ultra-compact zero-WASM `.n3d`:
 *  1. Ferrari 458 Italia (`mrdoob/three.js` ferrari.glb — CC BY 4.0 by vicent091036, Draco-decoded offline!)
 *  2. Khronos Concept GT (`KhronosGroup/glTF-Sample-Assets` CarConcept.glb — CC BY 4.0)
 *  3. Kenney Racing Truck (`KenneyNL/Starter-Kit-Racing` vehicle-truck-red.glb — CC0)
 *
 * Separates body, OIT tinted glass, and 4 axle-centered independent wheels (`wheel_fl/fr/rl/rr`)
 * so steering & rolling spin pivot around each real wheel hub to sub-millimeter precision,
 * then packs via Nano3D's `convertFile()` with Q14 + 3-level QEM Cluster-LODs + AVIF PBR maps!
 */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import { createRequire } from 'node:module';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { computeMissingNormals } from '../../src/converter/parse-gltf.mjs';
import { prepareFerrari, refineFerrari } from './ferrari-details.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../..');
const OUT_DIR = path.join(HERE, 'assets');
const RAW_DIR = process.env.RAW_DIR ?? '/tmp/nano-horizon-raw';

// ============================================================================
// Offline Draco Decoder Loader (uses devDependency three's pure-JS/WASM Draco offline -> 0 B WASM at runtime!)
// ============================================================================
let _dracoMod = null;
async function getDraco() {
  if (_dracoMod) return _dracoMod;
  const dracoDir = path.join(ROOT, 'node_modules/three/examples/jsm/libs/draco/gltf');
  const jsCode = fs.readFileSync(path.join(dracoDir, 'draco_decoder.js'), 'utf8');
  const wasmBinary = fs.readFileSync(path.join(dracoDir, 'draco_decoder.wasm'));
  const sandbox = {
    console, Math, Array, Float32Array, Uint32Array, Uint16Array, Int32Array, Int16Array, Uint8Array, Int8Array,
    ArrayBuffer, DataView, WebAssembly, Promise, setTimeout, clearTimeout, TextDecoder, TextEncoder,
    Buffer, process, URL, __dirname: dracoDir, __filename: path.join(dracoDir, 'draco_decoder.js'),
    require: createRequire(import.meta.url),
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.runInNewContext(jsCode, sandbox);
  _dracoMod = await sandbox.DracoDecoderModule({ wasmBinary });
  return _dracoMod;
}

function decodeDracoPrimitive(draco, binBuf, gltf, prim) {
  const ext = prim.extensions.KHR_draco_mesh_compression;
  const bv = gltf.bufferViews[ext.bufferView];
  const raw = binBuf.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);

  const decoder = new draco.Decoder();
  const buf = new draco.DecoderBuffer();
  buf.Init(new Int8Array(raw.buffer, raw.byteOffset, raw.byteLength), raw.byteLength);

  const geomType = decoder.GetEncodedGeometryType(buf);
  if (geomType !== draco.TRIANGULAR_MESH) throw new Error(`Unsupported Draco geom type: ${geomType}`);
  const mesh = new draco.Mesh();
  const status = decoder.DecodeBufferToMesh(buf, mesh);
  if (!status.ok() || mesh.ptr === 0) throw new Error(`Draco decode failed: ${status.error_msg()}`);

  const numVerts = mesh.num_points();
  const numFaces = mesh.num_faces();
  const indices = new Uint32Array(numFaces * 3);
  const ia = new draco.DracoInt32Array();
  for (let f = 0; f < numFaces; f++) {
    decoder.GetFaceFromMesh(mesh, f, ia);
    indices[f * 3] = ia.GetValue(0);
    indices[f * 3 + 1] = ia.GetValue(1);
    indices[f * 3 + 2] = ia.GetValue(2);
  }
  draco.destroy(ia);

  const readAttr = (attrName, comps) => {
    const uid = ext.attributes[attrName];
    if (uid === undefined) return null;
    const attr = decoder.GetAttributeByUniqueId(mesh, uid);
    if (!attr || attr.ptr === 0) return null;
    const fa = new draco.DracoFloat32Array();
    decoder.GetAttributeFloatForAllPoints(mesh, attr, fa);
    const out = new Float32Array(numVerts * comps);
    for (let i = 0; i < out.length; i++) out[i] = fa.GetValue(i);
    draco.destroy(fa);
    return out;
  };

  const positions = readAttr('POSITION', 3);
  let normals = readAttr('NORMAL', 3);
  let uvs = readAttr('TEXCOORD_0', 2);
  if (!normals) normals = computeMissingNormals(positions, indices);
  if (!uvs) uvs = new Float32Array(numVerts * 2);

  draco.destroy(mesh);
  draco.destroy(buf);
  draco.destroy(decoder);
  return { positions, normals, uvs, indices };
}

// ============================================================================
// Standard GLB Reader + Scene Graph World-Matrix Baker
// ============================================================================
function readRawAccessor(gltf, binBuf, accIdx) {
  const acc = gltf.accessors[accIdx];
  const bv = gltf.bufferViews[acc.bufferView];
  const compCnt = acc.type === 'SCALAR' ? 1 : acc.type === 'VEC2' ? 2 : acc.type === 'VEC3' ? 3 : 4;
  const Ctor = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }[acc.componentType];
  const bpe = Ctor.BYTES_PER_ELEMENT;
  const start = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const stride = bv.byteStride || compCnt * bpe;
  const out = acc.componentType === 5126 ? new Float32Array(acc.count * compCnt) : new Uint32Array(acc.count * compCnt);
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

function mat4Ident() { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); }
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c*4], b1 = b[c*4+1], b2 = b[c*4+2], b3 = b[c*4+3];
    o[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
    o[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
    o[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
    o[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
  }
  return o;
}
function nodeLocalMat(nd) {
  if (nd.matrix) return new Float32Array(nd.matrix);
  const t = nd.translation || [0, 0, 0];
  const r = nd.rotation || [0, 0, 0, 1];
  const s = nd.scale || [1, 1, 1];
  const [x, y, z, w] = r;
  const x2 = x+x, y2 = y+y, z2 = z+z;
  const xx = x*x2, xy = x*y2, xz = x*z2, yy = y*y2, yz = y*z2, zz = z*z2;
  const wx = w*x2, wy = w*y2, wz = w*z2;
  const m = new Float32Array(16);
  m[0] = (1 - (yy + zz)) * s[0]; m[1] = (xy + wz) * s[0];       m[2] = (xz - wy) * s[0];       m[3] = 0;
  m[4] = (xy - wz) * s[1];       m[5] = (1 - (xx + zz)) * s[1]; m[6] = (yz + wx) * s[1];       m[7] = 0;
  m[8] = (xz + wy) * s[2];       m[9] = (yz - wx) * s[2];       m[10] = (1 - (xx + yy)) * s[2]; m[11] = 0;
  m[12] = t[0]; m[13] = t[1]; m[14] = t[2]; m[15] = 1;
  return m;
}
function mat4RotY(rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  return new Float32Array([c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1]);
}
function mat4ScaleTrans(sx, sy, sz, tx, ty, tz) {
  return new Float32Array([sx,0,0,0, 0,sy,0,0, 0,0,sz,0, tx,ty,tz,1]);
}
function transformPrim(prim, m) {
  const vc = prim.positions.length / 3;
  const positions = new Float32Array(prim.positions.length);
  const normals = new Float32Array(prim.normals.length);
  const det =
    m[0]*(m[5]*m[10]-m[6]*m[9]) - m[4]*(m[1]*m[10]-m[2]*m[9]) + m[8]*(m[1]*m[6]-m[2]*m[5]);
  for (let i = 0; i < vc; i++) {
    const o = i * 3;
    const x = prim.positions[o], y = prim.positions[o+1], z = prim.positions[o+2];
    positions[o]   = m[0]*x + m[4]*y + m[8]*z  + m[12];
    positions[o+1] = m[1]*x + m[5]*y + m[9]*z  + m[13];
    positions[o+2] = m[2]*x + m[6]*y + m[10]*z + m[14];
    const nx = prim.normals[o], ny = prim.normals[o+1], nz = prim.normals[o+2];
    let tnx = m[0]*nx + m[4]*ny + m[8]*nz;
    let tny = m[1]*nx + m[5]*ny + m[9]*nz;
    let tnz = m[2]*nx + m[6]*ny + m[10]*nz;
    const nl = Math.hypot(tnx, tny, tnz) || 1;
    normals[o] = tnx / nl; normals[o+1] = tny / nl; normals[o+2] = tnz / nl;
  }
  const indices = new Uint32Array(prim.indices);
  if (det < 0) {
    for (let i = 0; i < indices.length; i += 3) {
      const tmp = indices[i+1]; indices[i+1] = indices[i+2]; indices[i+2] = tmp;
    }
  }
  return { positions, normals, uvs: new Float32Array(prim.uvs), indices };
}

function mergePrimsByMaterial(items) {
  const byMat = new Map();
  for (const it of items) {
    if (!byMat.has(it.matIdx)) byMat.set(it.matIdx, []);
    byMat.get(it.matIdx).push(it.data);
  }
  const out = [];
  for (const [matIdx, list] of byMat.entries()) {
    let vTot = 0, iTot = 0;
    for (const p of list) { vTot += p.positions.length / 3; iTot += p.indices.length; }
    const positions = new Float32Array(vTot * 3);
    const normals = new Float32Array(vTot * 3);
    const uvs = new Float32Array(vTot * 2);
    const indices = new Uint32Array(iTot);
    let vo = 0, io = 0;
    for (const p of list) {
      const vc = p.positions.length / 3;
      positions.set(p.positions, vo * 3);
      normals.set(p.normals, vo * 3);
      uvs.set(p.uvs, vo * 2);
      for (let k = 0; k < p.indices.length; k++) indices[io + k] = p.indices[k] + vo;
      vo += vc; io += p.indices.length;
    }
    out.push({ materialIdx: matIdx, data: { positions, normals, uvs, indices } });
  }
  return out;
}

async function loadGLBTree(filePath) {
  const raw = fs.readFileSync(filePath);
  const jLen = raw.readUInt32LE(12);
  const gltf = JSON.parse(raw.subarray(20, 20 + jLen).toString('utf8'));
  const binOff = 20 + jLen;
  const binLen = raw.readUInt32LE(binOff);
  const binBuf = raw.subarray(binOff + 8, binOff + 8 + binLen);

  const hasDraco = (gltf.extensionsUsed || []).includes('KHR_draco_mesh_compression');
  const draco = hasDraco ? await getDraco() : null;

  // Decode every mesh primitive once
  const decodedMeshes = (gltf.meshes || []).map((m) =>
    (m.primitives || []).map((pr) => {
      let data;
      if (pr.extensions?.KHR_draco_mesh_compression) {
        data = decodeDracoPrimitive(draco, binBuf, gltf, pr);
      } else {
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
        data = { positions, normals, uvs, indices };
      }
      return { data, matIdx: pr.material ?? 0 };
    }),
  );

  // Extract embedded OR external-URI images (PNG/JPEG)
  const baseDir = path.dirname(filePath);
  const images = (gltf.images || []).map((img) => {
    if (img.bufferView !== undefined) {
      const bv = gltf.bufferViews[img.bufferView];
      return {
        bytes: Buffer.from(binBuf.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength)),
        mimeType: img.mimeType || 'image/png',
      };
    }
    if (img.uri) {
      const extPath = path.resolve(baseDir, img.uri);
      if (fs.existsSync(extPath)) {
        return {
          bytes: fs.readFileSync(extPath),
          mimeType: img.uri.endsWith('.jpg') || img.uri.endsWith('.jpeg') ? 'image/jpeg' : 'image/png',
        };
      }
    }
    return null;
  });

  // Traverse scene graph computing world matrices & ancestor names
  const nodes = gltf.nodes || [];
  const rootNodes = gltf.scenes?.[gltf.scene ?? 0]?.nodes || [0];
  const entries = [];
  const visit = (idx, parentMat, ancestors) => {
    const nd = nodes[idx];
    const worldMat = mat4Mul(parentMat, nodeLocalMat(nd));
    const pathNames = [...ancestors, nd.name || `node_${idx}`];
    if (nd.mesh !== undefined) {
      for (const pr of decodedMeshes[nd.mesh]) {
        entries.push({
          nodeName: nd.name || '',
          pathNames,
          worldMat,
          matIdx: pr.matIdx,
          matName: gltf.materials?.[pr.matIdx]?.name || '',
          data: pr.data,
        });
      }
    }
    for (const ch of nd.children || []) visit(ch, worldMat, pathNames);
  };
  for (const r of rootNodes) visit(r, mat4Ident(), []);

  return { gltf, images, entries };
}

function writeCleanGLB(outPath, { meshes, materials, images }) {
  const binChunks = [];
  let binOffset = 0;
  const bufferViews = [];
  const accessors = [];

  const pushBuf = (typedOrBuf, target) => {
    const raw = Buffer.isBuffer(typedOrBuf)
      ? typedOrBuf
      : Buffer.from(typedOrBuf.buffer, typedOrBuf.byteOffset, typedOrBuf.byteLength);
    const pad = (4 - (binOffset & 3)) & 3;
    if (pad) { binChunks.push(Buffer.alloc(pad)); binOffset += pad; }
    const bvIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: raw.length, ...(target ? { target } : {}) });
    binChunks.push(raw);
    binOffset += raw.length;
    return bvIdx;
  };

  const pushAcc = (typed, compType, type, target, computeMinMax = false) => {
    const bv = pushBuf(typed, target);
    const compCnt = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : type === 'VEC3' ? 3 : 4;
    const count = typed.length / compCnt;
    const acc = { bufferView: bv, componentType: compType, count, type };
    if (computeMinMax) {
      const mn = Array(compCnt).fill(Infinity), mx = Array(compCnt).fill(-Infinity);
      for (let i = 0; i < count; i++) {
        for (let k = 0; k < compCnt; k++) {
          const v = typed[i * compCnt + k];
          if (v < mn[k]) mn[k] = v;
          if (v > mx[k]) mx[k] = v;
        }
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
    asset: { version: '2.0', generator: 'Nano3D Real Vehicle AOT Compiler' },
    extensionsUsed: ['KHR_materials_emissive_strength'],
    scene: 0,
    scenes: [{ nodes: gltfNodes.map((_, i) => i) }],
    nodes: gltfNodes,
    meshes: gltfMeshes,
    materials,
    textures: gltfTextures.length ? gltfTextures : undefined,
    images: gltfImages.length ? gltfImages : undefined,
    accessors,
    bufferViews,
    buffers: [{ byteLength: binOffset }],
  };

  const jsonBytes = Buffer.from(JSON.stringify(gltf), 'utf8');
  const jsonPad = (4 - (jsonBytes.length & 3)) & 3;
  const jsonChunk = Buffer.concat([jsonBytes, Buffer.alloc(jsonPad, 0x20)]);
  const binPad = (4 - (binOffset & 3)) & 3;
  const binBody = Buffer.concat([...binChunks, Buffer.alloc(binPad)]);
  const totalLen = 12 + 8 + jsonChunk.length + 8 + binBody.length;
  const out = Buffer.allocUnsafe(totalLen);
  out.writeUInt32LE(0x46546c67, 0);
  out.writeUInt32LE(2, 4);
  out.writeUInt32LE(totalLen, 8);
  out.writeUInt32LE(jsonChunk.length, 12);
  out.writeUInt32LE(0x4e4f534a, 16);
  jsonChunk.copy(out, 20);
  const binHdrOff = 20 + jsonChunk.length;
  out.writeUInt32LE(binBody.length, binHdrOff);
  out.writeUInt32LE(0x004e4942, binHdrOff + 4);
  binBody.copy(out, binHdrOff + 8);
  fs.writeFileSync(outPath, out);
  return out.length;
}

function computeBounds(list) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const it of list) {
    const p = it.data.positions;
    for (let i = 0; i < p.length; i += 3) {
      if (p[i] < minX) minX = p[i]; if (p[i] > maxX) maxX = p[i];
      if (p[i+1] < minY) minY = p[i+1]; if (p[i+1] > maxY) maxY = p[i+1];
      if (p[i+2] < minZ) minZ = p[i+2]; if (p[i+2] > maxZ) maxZ = p[i+2];
    }
  }
  return { minX, minY, minZ, maxX, maxY, maxZ, cx: (minX+maxX)*0.5, cy: (minY+maxY)*0.5, cz: (minZ+maxZ)*0.5 };
}

function shiftPrims(list, dx, dy, dz) {
  return list.map((it) => {
    const pos = new Float32Array(it.data.positions);
    for (let i = 0; i < pos.length; i += 3) { pos[i] += dx; pos[i+1] += dy; pos[i+2] += dz; }
    return { matIdx: it.matIdx, data: { ...it.data, positions: pos } };
  });
}

// ============================================================================
// Compile a real multi-part car GLB into standardized +Z forward `.n3d`!
// ============================================================================
async function compileVehicle({
  id, name, glbPath, outN3dName, rotateYRad, targetLength,
  classifyPart, customizeMaterial, prepare, refine, stripTextures = false, generateLods = true, quantBits = 12,
}) {
  console.log(`\n=== Compiling ${name} (${path.basename(glbPath)}) ===`);
  const { gltf, images, entries } = await loadGLBTree(glbPath);
  prepare?.(gltf, images);

  // Step 1: Rotate & compute raw bounds to scale cleanly to real-world targetLength & ground y=0
  const preRot = mat4RotY(rotateYRad);
  const transformed = entries.map((e) => ({
    ...e,
    data: transformPrim(e.data, mat4Mul(preRot, e.worldMat)),
  }));
  const rawB = computeBounds(transformed);
  const rawLen = rawB.maxZ - rawB.minZ;
  const sc = targetLength / (rawLen || 1);
  const normMat = mat4ScaleTrans(sc, sc, sc, -rawB.cx * sc, -rawB.minY * sc, -rawB.cz * sc);

  const buckets = { body: [], glass: [], wheel_fl: [], wheel_fr: [], wheel_rl: [], wheel_rr: [] };
  for (const e of transformed) {
    const part = classifyPart(e);
    if (!part) continue;
    buckets[part].push({
      matIdx: e.matIdx,
      data: transformPrim(e.data, normMat),
    });
  }

  // Center each wheel cleanly around its exact hub origin [0,0,0] and record its exact car-space offset!
  const wheelMeta = {};
  for (const wk of ['wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr']) {
    if (buckets[wk].length === 0) continue;
    const wb = computeBounds(buckets[wk]);
    const radius = (wb.maxY - wb.minY) * 0.5;
    wheelMeta[wk] = {
      x: +wb.cx.toFixed(4),
      y: +wb.cy.toFixed(4),
      z: +wb.cz.toFixed(4),
      radius: +radius.toFixed(4),
    };
    buckets[wk] = shiftPrims(buckets[wk], -wb.cx, -wb.cy, -wb.cz);
  }

  const finalBodyBounds = computeBounds([...buckets.body, ...buckets.glass]);
  refine?.(buckets);

  // Customize materials for vivid PBR + HDR headlights/taillights + OIT glass!
  const usedMatSet = new Set();
  for (const list of Object.values(buckets)) for (const it of list) usedMatSet.add(it.matIdx);
  const oldToNewMat = new Map();
  const materials = [];
  const usedImgSet = new Set();

  for (const oldIdx of [...usedMatSet].sort((a, b) => a - b)) {
    const src = gltf.materials?.[oldIdx] || {};
    const m = JSON.parse(JSON.stringify(src));
    if (stripTextures) {
      if (m.pbrMetallicRoughness) {
        delete m.pbrMetallicRoughness.baseColorTexture;
        delete m.pbrMetallicRoughness.metallicRoughnessTexture;
      }
      delete m.normalTexture;
      delete m.occlusionTexture;
      delete m.emissiveTexture;
    }
    // Strip extensions Nano3D ignores cleanly
    if (m.extensions) {
      const keepEm = m.extensions.KHR_materials_emissive_strength;
      m.extensions = keepEm ? { KHR_materials_emissive_strength: keepEm } : undefined;
    }
    customizeMaterial?.(m, oldIdx);
    // Remap textures -> images directly
    const remapTex = (texInfo) => {
      if (!texInfo) return;
      const srcImg = gltf.textures?.[texInfo.index]?.source;
      if (srcImg === undefined || !images[srcImg]) return;
      usedImgSet.add(srcImg);
      texInfo._srcImg = srcImg;
    };
    remapTex(m.pbrMetallicRoughness?.baseColorTexture);
    remapTex(m.pbrMetallicRoughness?.metallicRoughnessTexture);
    remapTex(m.normalTexture);
    remapTex(m.occlusionTexture);
    delete m.emissiveTexture;
    oldToNewMat.set(oldIdx, materials.length);
    materials.push(m);
  }

  const oldToNewImg = new Map();
  const outImages = [];
  for (const oldImg of [...usedImgSet].sort((a, b) => a - b)) {
    oldToNewImg.set(oldImg, outImages.length);
    outImages.push(images[oldImg]);
  }
  for (const m of materials) {
    for (const ti of [m.pbrMetallicRoughness?.baseColorTexture, m.pbrMetallicRoughness?.metallicRoughnessTexture, m.normalTexture, m.occlusionTexture]) {
      if (ti && ti._srcImg !== undefined) {
        ti.index = oldToNewImg.get(ti._srcImg);
        delete ti._srcImg;
        delete ti.extensions;
      }
    }
  }

  // Remap material indices & build final named meshes
  const meshes = [];
  for (const [partName, list] of Object.entries(buckets)) {
    if (list.length === 0) continue;
    const remapped = list.map((it) => ({ matIdx: oldToNewMat.get(it.matIdx), data: it.data }));
    meshes.push({ name: `${id}_${partName}`, prims: mergePrimsByMaterial(remapped) });
  }

  const tmpGlb = path.join(RAW_DIR, `${id}_clean.glb`);
  const outN3d = path.join(OUT_DIR, outN3dName);
  const srcBytes = fs.statSync(glbPath).size;
  const cleanBytes = writeCleanGLB(tmpGlb, { meshes, materials, images: outImages });

  // Compile via Nano3D's production AOT compiler (zero WASM!)
  const report = convertFile(tmpGlb, outN3d, { texSize: 512, quantBits, lods: generateLods, auditPsnr: true });
  const srcGzBytes = zlib.gzipSync(fs.readFileSync(glbPath), { level: 6 }).length;

  const totalTris = meshes.reduce((a, m) => a + m.prims.reduce((b, p) => b + p.data.indices.length / 3, 0), 0);
  console.log(`  Compiled ${name}: ${Math.round(totalTris).toLocaleString()} tris | ${materials.length} mats | ${report.textures.length} AVIF layers`);
  console.log(`  Source GLB: ${(srcBytes/1024).toFixed(1)} KB raw (${(srcGzBytes/1024).toFixed(1)} KB gz) -> ${outN3dName}: ${report.total_kb} KB (${(srcBytes/report.total_bytes).toFixed(2)}x smaller!)`);
  console.log(`  Wheels:`, wheelMeta);

  return {
    id,
    name,
    n3d: `./assets/${outN3dName}`,
    sourceGlbKb: +(srcBytes / 1024).toFixed(1),
    compiledN3dKb: report.total_kb,
    triangles: Math.round(totalTris),
    texLayers: report.textures.length,
    bounds: {
      width: +(finalBodyBounds.maxX - finalBodyBounds.minX).toFixed(3),
      height: +(finalBodyBounds.maxY - finalBodyBounds.minY).toFixed(3),
      length: +(finalBodyBounds.maxZ - finalBodyBounds.minZ).toFixed(3),
    },
    wheels: wheelMeta,
    hasGlass: buckets.glass.length > 0,
  };
}

// ============================================================================
// Optimize Real Recorded Audio Samples with ffmpeg (clean compact OGG/MP3!)
// ============================================================================
function optimizeAudio() {
  const audioDir = path.join(OUT_DIR, 'audio');
  const ffmpeg = fs.existsSync('/opt/homebrew/bin/ffmpeg') ? '/opt/homebrew/bin/ffmpeg' : 'ffmpeg';
  const run = (args) => execFileSync(ffmpeg, ['-v', 'error', '-y', ...args]);

  // 1. Trim boost.mp3 (10.5s 416KB) -> tight seamless 3.2s turbo jet roar loop (boost.ogg ~40KB)
  if (fs.existsSync(path.join(audioDir, 'boost.mp3'))) {
    run(['-ss', '1.2', '-t', '3.2', '-i', path.join(audioDir, 'boost.mp3'),
      '-vn', '-af', 'afade=t=in:st=0:d=0.12,afade=t=out:st=3.05:d=0.15',
      '-c:a', 'libopus', '-b:a', '96k', path.join(audioDir, 'boost.ogg')]);
  }
  // 2. Compress crash.mp3 (770kbps 172KB) -> crisp punchy crash.ogg (~22KB, strip embedded cover art via -vn!)
  if (fs.existsSync(path.join(audioDir, 'crash.mp3'))) {
    run(['-i', path.join(audioDir, 'crash.mp3'),
      '-vn', '-c:a', 'libopus', '-b:a', '96k', path.join(audioDir, 'crash.ogg')]);
  }
  // 3. Trim honk.mp3 (6.3s 104KB) -> snappy 0.55s sports car horn blast (honk.ogg ~10KB)
  if (fs.existsSync(path.join(audioDir, 'honk.mp3'))) {
    run(['-ss', '0.05', '-t', '0.55', '-i', path.join(audioDir, 'honk.mp3'),
      '-vn', '-af', 'afade=t=out:st=0.45:d=0.10',
      '-c:a', 'libopus', '-b:a', '96k', path.join(audioDir, 'honk.ogg')]);
  }

  // Remove oversized source mp3s we replaced with compact opus ogg
  for (const f of ['boost.mp3', 'crash.mp3', 'honk.mp3']) {
    const fp = path.join(audioDir, f);
    if (fs.existsSync(fp)) fs.unlinkSync(fp);
  }
  console.log('\nOptimized real audio suite:');
  for (const f of fs.readdirSync(audioDir).sort()) {
    const sz = fs.statSync(path.join(audioDir, f)).size;
    console.log(`  audio/${f.padEnd(20)} ${(sz / 1024).toFixed(1)} KB`);
  }
}

const FERRARI_URL = 'https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/ferrari.glb';

/** Ferrari 458 Italia (from mrdoob/three.js, CC BY 4.0 by vicent091036). Originally faces -Z, so it is turned to +Z */
async function compileFerrari() {
  const src = path.join(RAW_DIR, 'ferrari.glb');
  if (!fs.existsSync(src)) {
    const res = await fetch(FERRARI_URL);
    if (!res.ok) throw new Error(`${FERRARI_URL}: HTTP ${res.status}`);
    fs.writeFileSync(src, Buffer.from(await res.arrayBuffer()));
  }
  return compileVehicle({
    id: 'ferrari',
    name: 'Ferrari 458 Italia',
    glbPath: src,
    outN3dName: 'ferrari_458.n3d',
    rotateYRad: Math.PI,
    targetLength: 4.56,
    quantBits: 12,
    generateLods: false,
    prepare: prepareFerrari,
    refine: refineFerrari,
    classifyPart: (e) => {
      const p = e.pathNames.join('/').toLowerCase();
      if (p.includes('wheel_fl')) return 'wheel_fl';
      if (p.includes('wheel_fr')) return 'wheel_fr';
      if (p.includes('wheel_rl')) return 'wheel_rl';
      if (p.includes('wheel_rr')) return 'wheel_rr';
      if (e.matName === 'Glass_Gray') return 'glass';
      return 'body';
    },
    customizeMaterial: (m) => {
      const nm = m.name || '';
      if (!m.pbrMetallicRoughness) m.pbrMetallicRoughness = {};
      if (nm === 'Body_Color') {
        // Iconic Ferrari Rosso Corsa metallic gloss!
        m.pbrMetallicRoughness.baseColorFactor = [0.84, 0.04, 0.04, 1.0];
        m.pbrMetallicRoughness.metallicFactor = 0.72;
        m.pbrMetallicRoughness.roughnessFactor = 0.16;
      } else if (nm === 'Taillight_Glass') {
        // Blazing HDR crimson Ferrari circular LED taillights (casts real red GI!)
        m.pbrMetallicRoughness.baseColorFactor = [1.0, 0.08, 0.04, 1.0];
        m.emissiveFactor = [1.0, 0.07, 0.04];
        m.extensions = { KHR_materials_emissive_strength: { emissiveStrength: 5.2 } };
      } else if (nm === 'Projector_Glass' || nm === 'Turn_Signal_LED') {
        // Crisp Xenon/LED headlights
        m.pbrMetallicRoughness.baseColorFactor = [0.96, 0.98, 1.0, 1.0];
        m.emissiveFactor = [0.95, 0.97, 1.0];
        m.extensions = { KHR_materials_emissive_strength: { emissiveStrength: 4.2 } };
      } else if (nm === 'Glass_Gray') {
        // Sleek dark tinted OIT cockpit glass
        m.pbrMetallicRoughness.baseColorFactor = [0.06, 0.10, 0.16, 0.56];
        m.pbrMetallicRoughness.metallicFactor = 0.25;
        m.pbrMetallicRoughness.roughnessFactor = 0.05;
        m.alphaMode = 'BLEND';
        m.doubleSided = true;
      } else if (nm === 'Carbon_Fiber') {
        m.pbrMetallicRoughness.baseColorFactor = [0.08, 0.09, 0.11, 1.0];
        m.pbrMetallicRoughness.metallicFactor = 0.45;
        m.pbrMetallicRoughness.roughnessFactor = 0.34;
      } else if (nm === 'Headlight_Glass') {
        m.pbrMetallicRoughness.baseColorFactor = [0.06, 0.07, 0.08, 0.08];
        m.pbrMetallicRoughness.metallicFactor = 0.0;
        m.pbrMetallicRoughness.roughnessFactor = 0.05;
        m.alphaMode = 'BLEND';
        m.doubleSided = true;
      } else if (nm === 'metal_chrome') {
        m.pbrMetallicRoughness.baseColorFactor = [0.92, 0.94, 0.96, 1.0];
        m.pbrMetallicRoughness.metallicFactor = 0.98;
        m.pbrMetallicRoughness.roughnessFactor = 0.14;
      } else if (nm === 'Ferrari_Yellow') {
        m.pbrMetallicRoughness.baseColorFactor = [0.98, 0.78, 0.04, 1.0];
        m.pbrMetallicRoughness.metallicFactor = 0.35;
        m.pbrMetallicRoughness.roughnessFactor = 0.26;
      }
    },
  });
}

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.mkdirSync(RAW_DIR, { recursive: true });

  const ferrari = await compileFerrari();
  if (process.argv.includes('--only=ferrari')) {
    const file = path.join(OUT_DIR, 'cars-meta.json'), meta = JSON.parse(fs.readFileSync(file, 'utf8'));
    meta.cars = meta.cars.map((c) => (c.id === 'ferrari' ? ferrari : c));
    fs.writeFileSync(file, JSON.stringify(meta, null, 2));
    return;
  }

  // 2. Khronos Concept GT (from KhronosGroup/glTF-Sample-Assets, CC BY 4.0)
  // Check orientation: WheelFrontL vs WheelRearL Z sign automatically determines rotation!
  const ccProbe = await loadGLBTree(path.join(RAW_DIR, 'CarConcept.glb'));
  const ccFL = computeBounds(ccProbe.entries.filter((e) => e.pathNames.join('/').includes('WheelFrontL')).map((e) => ({ data: transformPrim(e.data, e.worldMat) })));
  const ccRL = computeBounds(ccProbe.entries.filter((e) => e.pathNames.join('/').includes('WheelRearL')).map((e) => ({ data: transformPrim(e.data, e.worldMat) })));
  const ccYawFix = ccFL.cz >= ccRL.cz ? 0 : Math.PI;
  console.log(`CarConcept frontZ=${ccFL.cz.toFixed(3)}, rearZ=${ccRL.cz.toFixed(3)} -> rotateY=${ccYawFix.toFixed(2)}`);

  const concept = await compileVehicle({
    id: 'concept',
    name: 'Khronos Concept GT',
    glbPath: path.join(RAW_DIR, 'CarConcept.glb'),
    outN3dName: 'car_concept.n3d',
    rotateYRad: ccYawFix,
    targetLength: 4.62,
    quantBits: 12,
    generateLods: false,
    // CarConcept has 14 studio PBR textures (with world using 28 layers, we keep maxTexLayers: 64 -> plenty of room!)
    stripTextures: false,
    classifyPart: (e) => {
      const p = e.pathNames.join('/');
      if (p.includes('WheelFrontL')) return 'wheel_fl';
      if (p.includes('WheelFrontR')) return 'wheel_fr';
      if (p.includes('WheelRearL')) return 'wheel_rl';
      if (p.includes('WheelRearR')) return 'wheel_rr';
      if (e.matName === 'Glass') return 'glass';
      return 'body';
    },
    customizeMaterial: (m) => {
      const nm = m.name || '';
      if (!m.pbrMetallicRoughness) m.pbrMetallicRoughness = {};
      if (nm === 'Glass') {
        m.pbrMetallicRoughness.baseColorFactor = [0.06, 0.12, 0.20, 0.54];
        m.pbrMetallicRoughness.metallicFactor = 0.2;
        m.pbrMetallicRoughness.roughnessFactor = 0.06;
        m.alphaMode = 'BLEND';
        m.doubleSided = true;
      } else if (nm === 'Brakelight') {
        m.pbrMetallicRoughness.baseColorFactor = [1.0, 0.08, 0.05, 1.0];
        m.emissiveFactor = [1.0, 0.08, 0.05];
        m.extensions = { KHR_materials_emissive_strength: { emissiveStrength: 4.8 } };
      } else if (nm === 'Headlight') {
        m.pbrMetallicRoughness.baseColorFactor = [0.96, 0.99, 1.0, 1.0];
        m.emissiveFactor = [0.95, 0.98, 1.0];
        m.extensions = { KHR_materials_emissive_strength: { emissiveStrength: 4.4 } };
      } else if (nm.startsWith('Paint 1')) {
        // Rich electric sapphire-metallic concept paint!
        m.pbrMetallicRoughness.baseColorFactor = [0.08, 0.36, 0.88, 1.0];
        m.pbrMetallicRoughness.metallicFactor = 0.86;
        m.pbrMetallicRoughness.roughnessFactor = 0.16;
      }
    },
  });

  // 3. Kenney Racing Truck (CC0 — adds real variety to open-world traffic!)
  const truck = await compileVehicle({
    id: 'truck',
    name: 'Kenney Sport Truck',
    glbPath: path.join(RAW_DIR, 'truck_red.glb'),
    outN3dName: 'traffic_truck.n3d',
    rotateYRad: 0,
    targetLength: 4.65,
    quantBits: 12,
    generateLods: true,
    classifyPart: () => 'body',
  });

  optimizeAudio();

  const meta = { cars: [ferrari, concept], trafficTruck: truck };
  fs.writeFileSync(path.join(OUT_DIR, 'cars-meta.json'), JSON.stringify(meta, null, 2));
  console.log('\nSaved examples/open-world-racing/assets/cars-meta.json!');
}

main().catch((err) => { console.error(err); process.exit(1); });
