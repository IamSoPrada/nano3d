#!/usr/bin/env node
/**
 * NANO HORIZON — Stage 1 Real Fleet Compiler:
 * Compiles Lamborghini Aventador (`aventador.n3d`) + 5-vehicle CC0 Traffic Fleet
 * (`traffic_fleet.n3d`: Police, Taxi, Luxury SUV, Sports Sedan, Sports Hatchback)
 * via Nano3D's zero-WASM AOT `.n3d` pipeline and updates `assets/cars-meta.json`.
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { computeMissingNormals } from '../../src/converter/parse-gltf.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets');
const RAW_DIR = '/tmp/nano-horizon-raw';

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
  const t = nd.translation || [0, 0, 0], r = nd.rotation || [0, 0, 0, 1], s = nd.scale || [1, 1, 1];
  const [x, y, z, w] = r;
  const x2 = x+x, y2 = y+y, z2 = z+z;
  const xx = x*x2, xy = x*y2, xz = x*z2, yy = y*y2, yz = y*z2, zz = z*z2, wx = w*x2, wy = w*y2, wz = w*z2;
  return new Float32Array([
    (1-(yy+zz))*s[0], (xy+wz)*s[0], (xz-wy)*s[0], 0,
    (xy-wz)*s[1], (1-(xx+zz))*s[1], (yz+wx)*s[1], 0,
    (xz+wy)*s[2], (yz-wx)*s[2], (1-(xx+yy))*s[2], 0,
    t[0], t[1], t[2], 1,
  ]);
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
  const det = m[0]*(m[5]*m[10]-m[6]*m[9]) - m[4]*(m[1]*m[10]-m[2]*m[9]) + m[8]*(m[1]*m[6]-m[2]*m[5]);
  for (let i = 0; i < vc; i++) {
    const o = i * 3;
    const x = prim.positions[o], y = prim.positions[o+1], z = prim.positions[o+2];
    positions[o]   = m[0]*x + m[4]*y + m[8]*z  + m[12];
    positions[o+1] = m[1]*x + m[5]*y + m[9]*z  + m[13];
    positions[o+2] = m[2]*x + m[6]*y + m[10]*z + m[14];
    const nx = prim.normals[o], ny = prim.normals[o+1], nz = prim.normals[o+2];
    let tnx = m[0]*nx + m[4]*ny + m[8]*nz, tny = m[1]*nx + m[5]*ny + m[9]*nz, tnz = m[2]*nx + m[6]*ny + m[10]*nz;
    const nl = Math.hypot(tnx, tny, tnz) || 1;
    normals[o] = tnx/nl; normals[o+1] = tny/nl; normals[o+2] = tnz/nl;
  }
  const indices = new Uint32Array(prim.indices);
  if (det < 0) {
    for (let i = 0; i < indices.length; i += 3) { const t = indices[i+1]; indices[i+1] = indices[i+2]; indices[i+2] = t; }
  }
  return { positions, normals, uvs: new Float32Array(prim.uvs), indices };
}
function computeBounds(list) {
  let minX=Infinity, minY=Infinity, minZ=Infinity, maxX=-Infinity, maxY=-Infinity, maxZ=-Infinity;
  for (const it of list) {
    const p = it.data.positions;
    for (let i = 0; i < p.length; i += 3) {
      if (p[i]<minX) minX=p[i]; if (p[i]>maxX) maxX=p[i];
      if (p[i+1]<minY) minY=p[i+1]; if (p[i+1]>maxY) maxY=p[i+1];
      if (p[i+2]<minZ) minZ=p[i+2]; if (p[i+2]>maxZ) maxZ=p[i+2];
    }
  }
  return { minX, minY, minZ, maxX, maxY, maxZ, cx:(minX+maxX)*0.5, cy:(minY+maxY)*0.5, cz:(minZ+maxZ)*0.5 };
}
function shiftPrims(list, dx, dy, dz) {
  return list.map((it) => {
    const pos = new Float32Array(it.data.positions);
    for (let i = 0; i < pos.length; i += 3) { pos[i]+=dx; pos[i+1]+=dy; pos[i+2]+=dz; }
    return { matIdx: it.matIdx, data: { ...it.data, positions: pos } };
  });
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
    const positions = new Float32Array(vTot * 3), normals = new Float32Array(vTot * 3), uvs = new Float32Array(vTot * 2), indices = new Uint32Array(iTot);
    let vo = 0, io = 0;
    for (const p of list) {
      const vc = p.positions.length / 3;
      positions.set(p.positions, vo * 3); normals.set(p.normals, vo * 3); uvs.set(p.uvs, vo * 2);
      for (let k = 0; k < p.indices.length; k++) indices[io + k] = p.indices[k] + vo;
      vo += vc; io += p.indices.length;
    }
    out.push({ materialIdx: matIdx, data: { positions, normals, uvs, indices } });
  }
  return out;
}

function loadGLBTree(filePath) {
  const raw = fs.readFileSync(filePath);
  const jLen = raw.readUInt32LE(12);
  const gltf = JSON.parse(raw.subarray(20, 20 + jLen).toString('utf8'));
  const binOff = 20 + jLen;
  const binLen = raw.readUInt32LE(binOff);
  const binBuf = raw.subarray(binOff + 8, binOff + 8 + binLen);
  const baseDir = path.dirname(filePath);

  const decodedMeshes = (gltf.meshes || []).map((m) =>
    (m.primitives || []).map((pr) => {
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
      return { data: { positions, normals, uvs, indices }, matIdx: pr.material ?? 0 };
    }),
  );

  const images = (gltf.images || []).map((img) => {
    if (img.bufferView !== undefined) {
      const bv = gltf.bufferViews[img.bufferView];
      return { bytes: Buffer.from(binBuf.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength)), mimeType: img.mimeType || 'image/png' };
    }
    if (img.uri) {
      const extPath = path.resolve(baseDir, img.uri);
      if (fs.existsSync(extPath)) return { bytes: fs.readFileSync(extPath), mimeType: 'image/png' };
    }
    return null;
  });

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
          nodeName: nd.name || '', pathNames, worldMat,
          matIdx: pr.matIdx, matName: gltf.materials?.[pr.matIdx]?.name || '', data: pr.data,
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
  const bufferViews = [], accessors = [];
  const pushBuf = (typedOrBuf, target) => {
    const raw = Buffer.isBuffer(typedOrBuf) ? typedOrBuf : Buffer.from(typedOrBuf.buffer, typedOrBuf.byteOffset, typedOrBuf.byteLength);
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
    asset: { version: '2.0', generator: 'Nano3D Real Fleet Compiler' },
    extensionsUsed: ['KHR_materials_emissive_strength'],
    scene: 0, scenes: [{ nodes: gltfNodes.map((_, i) => i) }],
    nodes: gltfNodes, meshes: gltfMeshes, materials,
    textures: gltfTextures.length ? gltfTextures : undefined,
    images: gltfImages.length ? gltfImages : undefined,
    accessors, bufferViews, buffers: [{ byteLength: binOffset }],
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
  fs.writeFileSync(outPath, out);
  return out.length;
}

// ============================================================================
// 1. Lamborghini Aventador (MIT repo moizahmad418/aventador-3d-configurator)
// ============================================================================
function compileAventador() {
  console.log('\n=== Compiling Lamborghini Aventador ===');
  const glbPath = path.join(RAW_DIR, 'aventador.glb');
  const { gltf, images, entries } = loadGLBTree(glbPath);

  // Automatically detect exact forward vector from RL -> FL (works whether model faces +Z, -Z, +X, or -X!)
  const probeFL = computeBounds(entries.filter((e) => e.nodeName === 'Obj_Tyre_FL').map((e) => ({ data: transformPrim(e.data, e.worldMat) })));
  const probeRL = computeBounds(entries.filter((e) => e.nodeName === 'Obj_Tyre_RL').map((e) => ({ data: transformPrim(e.data, e.worldMat) })));
  const fwdAng = Math.atan2(probeFL.cx - probeRL.cx, probeFL.cz - probeRL.cz);
  const yawFix = -fwdAng;
  console.log(`  Probe FL=(${probeFL.cx.toFixed(2)},${probeFL.cz.toFixed(2)}) RL=(${probeRL.cx.toFixed(2)},${probeRL.cz.toFixed(2)}) -> rotateY=${(yawFix*180/Math.PI).toFixed(1)} deg`);

  const preRot = mat4RotY(yawFix);
  const nonShadow = entries.filter((e) => e.matName !== 'Mt_Shadow_Plane' && !/^Obj_Rim_T0B_/i.test(e.nodeName));
  const transformed = nonShadow.map((e) => ({ ...e, data: transformPrim(e.data, mat4Mul(preRot, e.worldMat)) }));
  const rawB = computeBounds(transformed);
  const sc = 4.78 / ((rawB.maxZ - rawB.minZ) || 1);
  const normMat = mat4ScaleTrans(sc, sc, sc, -rawB.cx * sc, -rawB.minY * sc, -rawB.cz * sc);

  const buckets = { body: [], glass: [], wheel_fl: [], wheel_fr: [], wheel_rl: [], wheel_rr: [] };
  for (const e of transformed) {
    const nm = e.nodeName;
    let part = 'body';
    // Match Rim_T0A, Tyre & DiscRotor for every corner (leave stationary Caliper & WheelHub on body!)
    if (/(Rim_T0A|Tyre|DiscRotor)_FL$/i.test(nm)) part = 'wheel_fl';
    else if (/(Rim_T0A|Tyre|DiscRotor)_FR$/i.test(nm)) part = 'wheel_fr';
    else if (/(Rim_T0A|Tyre|DiscRotor)_RL$/i.test(nm)) part = 'wheel_rl';
    else if (/(Rim_T0A|Tyre|DiscRotor)_RR$/i.test(nm)) part = 'wheel_rr';
    else if (e.matName === 'Mt_Glass_Translucent' || e.matName === 'Mt_WindScreens') part = 'glass';
    buckets[part].push({ matIdx: e.matIdx, data: transformPrim(e.data, normMat) });
  }

  const wheelMeta = {};
  for (const wk of ['wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr']) {
    const wb = computeBounds(buckets[wk]);
    wheelMeta[wk] = { x: +wb.cx.toFixed(4), y: +wb.cy.toFixed(4), z: +wb.cz.toFixed(4), radius: +((wb.maxY - wb.minY) * 0.5).toFixed(4) };
    buckets[wk] = shiftPrims(buckets[wk], -wb.cx, -wb.cy, -wb.cz);
  }

  // Materials: iconic Lamborghini Giallo Orion metallic gold-yellow + glowing HDR headlights & Y-taillights!
  const usedMatSet = new Set();
  for (const list of Object.values(buckets)) for (const it of list) usedMatSet.add(it.matIdx);
  const oldToNewMat = new Map(), materials = [], usedImgSet = new Set();
  for (const oldIdx of [...usedMatSet].sort((a, b) => a - b)) {
    const m = JSON.parse(JSON.stringify(gltf.materials?.[oldIdx] || {}));
    delete m.extensions;
    delete m.emissiveTexture;
    const nm = m.name || '';
    if (!m.pbrMetallicRoughness) m.pbrMetallicRoughness = {};
    if (nm === 'Mt_Body' || nm === 'Mt_MirrorCover') {
      // Iconic Lamborghini Giallo Orion (vivid metallic gold-amber!)
      m.pbrMetallicRoughness.baseColorFactor = [0.98, 0.72, 0.05, 1.0];
      m.pbrMetallicRoughness.metallicFactor = 0.78;
      m.pbrMetallicRoughness.roughnessFactor = 0.15;
    } else if (nm === 'Mt_Light_Emissive') {
      m.pbrMetallicRoughness.baseColorFactor = [0.96, 0.99, 1.0, 1.0];
      m.emissiveFactor = [0.96, 0.99, 1.0];
      m.extensions = { KHR_materials_emissive_strength: { emissiveStrength: 4.5 } };
    } else if (nm === 'Mt_Reflector_BL' || nm === 'Mt_Reflector_TL' || nm === 'Mt_Reflector_RL') {
      // Iconic Lamborghini Y-shaped glowing crimson LED tail cluster!
      m.pbrMetallicRoughness.baseColorFactor = [1.0, 0.08, 0.04, 1.0];
      m.emissiveFactor = [1.0, 0.08, 0.04];
      m.extensions = { KHR_materials_emissive_strength: { emissiveStrength: 5.2 } };
    } else if (nm === 'Mt_BrakeCaliper') {
      m.pbrMetallicRoughness.baseColorFactor = [0.98, 0.32, 0.04, 1.0];
      m.pbrMetallicRoughness.metallicFactor = 0.5;
      m.pbrMetallicRoughness.roughnessFactor = 0.25;
    } else if (nm === 'Mt_AlloyWheels') {
      m.pbrMetallicRoughness.baseColorFactor = [0.16, 0.17, 0.20, 1.0];
      m.pbrMetallicRoughness.metallicFactor = 0.92;
      m.pbrMetallicRoughness.roughnessFactor = 0.22;
    } else if (nm === 'Mt_Glass_Translucent' || nm === 'Mt_WindScreens') {
      m.pbrMetallicRoughness.baseColorFactor = [0.05, 0.08, 0.14, 0.62];
      m.pbrMetallicRoughness.metallicFactor = 0.25;
      m.pbrMetallicRoughness.roughnessFactor = 0.05;
      m.alphaMode = 'BLEND';
      m.doubleSided = true;
    }
    for (const ti of [m.pbrMetallicRoughness?.baseColorTexture, m.pbrMetallicRoughness?.metallicRoughnessTexture, m.normalTexture, m.occlusionTexture]) {
      if (!ti) continue;
      const srcImg = gltf.textures?.[ti.index]?.source;
      if (srcImg === undefined || !images[srcImg]) continue;
      usedImgSet.add(srcImg);
      ti._srcImg = srcImg;
    }
    oldToNewMat.set(oldIdx, materials.length);
    materials.push(m);
  }
  const oldToNewImg = new Map(), outImages = [];
  for (const oldImg of [...usedImgSet].sort((a, b) => a - b)) {
    oldToNewImg.set(oldImg, outImages.length);
    outImages.push(images[oldImg]);
  }
  for (const m of materials) {
    for (const ti of [m.pbrMetallicRoughness?.baseColorTexture, m.pbrMetallicRoughness?.metallicRoughnessTexture, m.normalTexture, m.occlusionTexture]) {
      if (ti && ti._srcImg !== undefined) { ti.index = oldToNewImg.get(ti._srcImg); delete ti._srcImg; delete ti.extensions; }
    }
  }

  const meshes = [];
  for (const [partName, list] of Object.entries(buckets)) {
    if (!list.length) continue;
    meshes.push({ name: `aventador_${partName}`, prims: mergePrimsByMaterial(list.map((it) => ({ matIdx: oldToNewMat.get(it.matIdx), data: it.data }))) });
  }
  const tmpGlb = path.join(RAW_DIR, 'aventador_clean.glb');
  const outN3d = path.join(OUT_DIR, 'aventador.n3d');
  const srcBytes = fs.statSync(glbPath).size;
  writeCleanGLB(tmpGlb, { meshes, materials, images: outImages });
  const report = convertFile(tmpGlb, outN3d, { texSize: 512, quantBits: 12, lods: false, auditPsnr: true });
  const totalTris = Math.round(meshes.reduce((a, m) => a + m.prims.reduce((b, p) => b + p.data.indices.length / 3, 0), 0));
  console.log(`  Compiled Lamborghini Aventador: ${totalTris.toLocaleString()} tris | ${materials.length} mats | ${report.textures.length} AVIF layers`);
  console.log(`  Source GLB: ${(srcBytes/1024).toFixed(1)} KB -> aventador.n3d: ${report.total_kb} KB (${(srcBytes/report.total_bytes).toFixed(2)}x smaller!)`);
  console.log(`  Wheels:`, wheelMeta);

  return {
    id: 'aventador', name: 'Lamborghini Aventador', n3d: './assets/aventador.n3d',
    sourceGlbKb: +(srcBytes / 1024).toFixed(1), compiledN3dKb: report.total_kb,
    triangles: totalTris, texLayers: report.textures.length, wheels: wheelMeta, hasGlass: true,
  };
}

// ============================================================================
// 2. Real CC0 5-Vehicle City Traffic Fleet (`traffic_fleet.n3d`: 1 shared colormap!)
// ============================================================================
function compileTrafficFleet() {
  console.log('\n=== Compiling 5-Vehicle CC0 Real Traffic Fleet ===');
  const spec = [
    { file: 'police.glb',           name: 'traffic_police',    len: 4.65 },
    { file: 'taxi.glb',             name: 'traffic_taxi',      len: 4.55 },
    { file: 'suv-luxury.glb',       name: 'traffic_suv',       len: 4.85 },
    { file: 'sedan-sports.glb',     name: 'traffic_sedan',     len: 4.55 },
    { file: 'hatchback-sports.glb', name: 'traffic_hatchback', len: 4.25 },
  ];
  const colormapPath = path.join(RAW_DIR, 'traffic', 'Textures', 'colormap.png');
  const colormapBytes = fs.readFileSync(colormapPath);
  const meshes = [];
  let srcTotal = 0;

  for (const s of spec) {
    const fp = path.join(RAW_DIR, 'traffic', s.file);
    srcTotal += fs.statSync(fp).size;
    const { entries } = loadGLBTree(fp);
    // Check orientation via wheel-front-left vs wheel-back-left Z
    const fl = computeBounds(entries.filter((e) => e.nodeName.includes('front')).map((e) => ({ data: transformPrim(e.data, e.worldMat) })));
    const bl = computeBounds(entries.filter((e) => e.nodeName.includes('back')).map((e) => ({ data: transformPrim(e.data, e.worldMat) })));
    const yawFix = fl.cz >= bl.cz ? 0 : Math.PI;
    const preRot = mat4RotY(yawFix);
    const tr = entries.map((e) => ({ matIdx: 0, data: transformPrim(e.data, mat4Mul(preRot, e.worldMat)) }));
    const b = computeBounds(tr);
    const sc = s.len / ((b.maxZ - b.minZ) || 1);
    const nm = mat4ScaleTrans(sc, sc, sc, -b.cx * sc, -b.minY * sc, -b.cz * sc);
    const norm = tr.map((it) => ({ matIdx: 0, data: transformPrim(it.data, nm) }));
    meshes.push({ name: s.name, prims: mergePrimsByMaterial(norm) });
  }

  const materials = [{
    name: 'kenney_traffic_colormap',
    pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], baseColorTexture: { index: 0 }, metallicFactor: 0.32, roughnessFactor: 0.34 },
  }];
  const tmpGlb = path.join(RAW_DIR, 'traffic_fleet_clean.glb');
  const outN3d = path.join(OUT_DIR, 'traffic_fleet.n3d');
  writeCleanGLB(tmpGlb, { meshes, materials, images: [{ bytes: colormapBytes, mimeType: 'image/png' }] });
  const report = convertFile(tmpGlb, outN3d, { texSize: 512, quantBits: 12, lods: true, auditPsnr: true });
  console.log(`  Compiled 5 CC0 Traffic Vehicles (${(srcTotal/1024).toFixed(1)} KB GLBs -> ${report.total_kb} KB traffic_fleet.n3d, 3-level QEM LODs, 1 AVIF layer!)`);
  return { n3d: './assets/traffic_fleet.n3d', compiledN3dKb: report.total_kb, names: spec.map((s) => s.name) };
}

function main() {
  const aventador = compileAventador();
  const metaPath = path.join(OUT_DIR, 'cars-meta.json');
  const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
  meta.cars = meta.cars.filter((c) => c.id !== 'aventador');
  // Put Ferrari 458 -> Lamborghini Aventador -> Khronos Concept GT!
  meta.cars.splice(1, 0, aventador);
  if (!process.argv.includes('--only-aventador')) {
    meta.trafficFleet = compileTrafficFleet();
  }
  fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2));
  console.log('\nUpdated assets/cars-meta.json cleanly!');
}

main();
