/**
 * Production glTF 2.0 / GLB parser for Nano3D AOT converter.
 * Extracts meshes, PBR materials, embedded/external images, skins, animations, and scene nodes.
 */
import fs from 'node:fs';
import path from 'node:path';

const GLB_MAGIC = 0x46546c67; // "glTF"
const CHUNK_JSON = 0x4e4f534a; // "JSON"
const CHUNK_BIN = 0x004e4942; // "BIN\0"

const COMP_BYTES = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const TYPE_COUNT = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };

function readComponent(dv, offset, compType, normalized) {
  switch (compType) {
    case 5120: { const v = dv.getInt8(offset); return normalized ? Math.max(-1, v / 127) : v; }
    case 5121: { const v = dv.getUint8(offset); return normalized ? v / 255 : v; }
    case 5122: { const v = dv.getInt16(offset, true); return normalized ? Math.max(-1, v / 32767) : v; }
    case 5123: { const v = dv.getUint16(offset, true); return normalized ? v / 65535 : v; }
    case 5125: return dv.getUint32(offset, true);
    case 5126: return dv.getFloat32(offset, true);
    default: throw new Error(`Unsupported glTF componentType: ${compType}`);
  }
}

function readAccessor(gltf, buffers, accIdx) {
  const acc = gltf.accessors[accIdx];
  const count = acc.count;
  const numComp = TYPE_COUNT[acc.type];
  const compType = acc.componentType;
  const compSize = COMP_BYTES[compType];
  const normalized = !!acc.normalized;
  const isInt = compType !== 5126 && !normalized;
  const out = isInt ? new Int32Array(count * numComp) : new Float32Array(count * numComp);

  if (acc.bufferView !== undefined) {
    const bv = gltf.bufferViews[acc.bufferView];
    const buf = buffers[bv.buffer];
    const baseOff = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const stride = bv.byteStride || numComp * compSize;
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    for (let i = 0; i < count; i++) {
      const rowOff = baseOff + i * stride;
      for (let c = 0; c < numComp; c++) {
        out[i * numComp + c] = readComponent(dv, rowOff + c * compSize, compType, normalized);
      }
    }
  }

  if (acc.sparse) {
    const sp = acc.sparse;
    const idxBv = gltf.bufferViews[sp.indices.bufferView];
    const idxBuf = buffers[idxBv.buffer];
    const idxDv = new DataView(idxBuf.buffer, idxBuf.byteOffset, idxBuf.byteLength);
    const idxOff = (idxBv.byteOffset || 0) + (sp.indices.byteOffset || 0);
    const idxSize = COMP_BYTES[sp.indices.componentType];

    const valBv = gltf.bufferViews[sp.values.bufferView];
    const valBuf = buffers[valBv.buffer];
    const valDv = new DataView(valBuf.buffer, valBuf.byteOffset, valBuf.byteLength);
    const valOff = (valBv.byteOffset || 0) + (sp.values.byteOffset || 0);

    for (let s = 0; s < sp.count; s++) {
      const idx = readComponent(idxDv, idxOff + s * idxSize, sp.indices.componentType, false);
      for (let c = 0; c < numComp; c++) {
        out[idx * numComp + c] = readComponent(valDv, valOff + (s * numComp + c) * compSize, compType, normalized);
      }
    }
  }

  return out;
}

export function computeMissingNormals(positions, indices) {
  const vCount = positions.length / 3;
  const normals = new Float32Array(vCount * 3);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    const e1x = positions[b] - positions[a], e1y = positions[b + 1] - positions[a + 1], e1z = positions[b + 2] - positions[a + 2];
    const e2x = positions[c] - positions[a], e2y = positions[c + 1] - positions[a + 1], e2z = positions[c + 2] - positions[a + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
    normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
    normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
  }
  for (let i = 0; i < vCount; i++) {
    const o = i * 3;
    const len = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (len > 1e-8) {
      normals[o] /= len; normals[o + 1] /= len; normals[o + 2] /= len;
    } else {
      normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0;
    }
  }
  return normals;
}

export function computeTangents(positions, normals, uvs, indices) {
  const vCount = positions.length / 3;
  const tan1 = new Float32Array(vCount * 3);
  const tan2 = new Float32Array(vCount * 3);

  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
    const p0 = i0 * 3, p1 = i1 * 3, p2 = i2 * 3;
    const t0 = i0 * 2, t1 = i1 * 2, t2 = i2 * 2;

    const x1 = positions[p1] - positions[p0], y1 = positions[p1 + 1] - positions[p0 + 1], z1 = positions[p1 + 2] - positions[p0 + 2];
    const x2 = positions[p2] - positions[p0], y2 = positions[p2 + 1] - positions[p0 + 1], z2 = positions[p2 + 2] - positions[p0 + 2];
    const s1 = uvs[t1] - uvs[t0], w1 = uvs[t1 + 1] - uvs[t0 + 1];
    const s2 = uvs[t2] - uvs[t0], w2 = uvs[t2 + 1] - uvs[t0 + 1];
    const det = s1 * w2 - s2 * w1;
    if (Math.abs(det) < 1e-10) continue;
    const r = 1.0 / det;
    const sx = (w2 * x1 - w1 * x2) * r, sy = (w2 * y1 - w1 * y2) * r, sz = (w2 * z1 - w1 * z2) * r;
    const tx = (s1 * x2 - s2 * x1) * r, ty = (s1 * y2 - s2 * y1) * r, tz = (s1 * z2 - s2 * z1) * r;

    for (const idx of [p0, p1, p2]) {
      tan1[idx] += sx; tan1[idx + 1] += sy; tan1[idx + 2] += sz;
      tan2[idx] += tx; tan2[idx + 1] += ty; tan2[idx + 2] += tz;
    }
  }

  const out = new Float32Array(vCount * 4);
  for (let i = 0; i < vCount; i++) {
    const o3 = i * 3, o4 = i * 4;
    const nx = normals[o3], ny = normals[o3 + 1], nz = normals[o3 + 2];
    let tx = tan1[o3], ty = tan1[o3 + 1], tz = tan1[o3 + 2];
    // Gram-Schmidt orthogonalize
    const dot = nx * tx + ny * ty + nz * tz;
    tx -= nx * dot; ty -= ny * dot; tz -= nz * dot;
    let len = Math.hypot(tx, ty, tz);
    if (len < 1e-6) {
      // Fallback orthonormal basis
      if (Math.abs(ny) < 0.999) {
        tx = nz; ty = 0; tz = -nx;
      } else {
        tx = 1; ty = 0; tz = 0;
      }
      len = Math.hypot(tx, ty, tz) || 1;
    }
    tx /= len; ty /= len; tz /= len;
    const cx = ny * tz - nz * ty, cy = nz * tx - nx * tz, cz = nx * ty - ny * tx;
    const handed = (cx * tan2[o3] + cy * tan2[o3 + 1] + cz * tan2[o3 + 2]) < 0 ? -1 : 1;
    out[o4] = tx; out[o4 + 1] = ty; out[o4 + 2] = tz; out[o4 + 3] = handed;
  }
  return out;
}

function decomposeMatrix(m) {
  const pos = [m[12], m[13], m[14]];
  const sx = Math.hypot(m[0], m[1], m[2]) || 1;
  const sy = Math.hypot(m[4], m[5], m[6]) || 1;
  const sz = Math.hypot(m[8], m[9], m[10]) || 1;
  const r00 = m[0] / sx, r01 = m[4] / sy, r02 = m[8] / sz;
  const r10 = m[1] / sx, r11 = m[5] / sy, r12 = m[9] / sz;
  const r20 = m[2] / sx, r21 = m[6] / sy, r22 = m[10] / sz;
  const trace = r00 + r11 + r22;
  let qx, qy, qz, qw;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    qw = 0.25 / s; qx = (r21 - r12) * s; qy = (r02 - r20) * s; qz = (r10 - r01) * s;
  } else if (r00 > r11 && r00 > r22) {
    const s = 2.0 * Math.sqrt(1.0 + r00 - r11 - r22);
    qw = (r21 - r12) / s; qx = 0.25 * s; qy = (r01 + r10) / s; qz = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = 2.0 * Math.sqrt(1.0 + r11 - r00 - r22);
    qw = (r02 - r20) / s; qx = (r01 + r10) / s; qy = 0.25 * s; qz = (r12 + r21) / s;
  } else {
    const s = 2.0 * Math.sqrt(1.0 + r22 - r00 - r11);
    qw = (r10 - r01) / s; qx = (r02 + r20) / s; qy = (r12 + r21) / s; qz = 0.25 * s;
  }
  return { pos, rot: [qx, qy, qz, qw], scale: [sx, sy, sz] };
}

export function parseGLTF(filePath) {
  const dir = path.dirname(filePath);
  const raw = fs.readFileSync(filePath);
  let gltf;
  const buffers = [];

  if (raw.length >= 12 && raw.readUInt32LE(0) === GLB_MAGIC) {
    let off = 12;
    let binChunk = null;
    while (off + 8 <= raw.length) {
      const len = raw.readUInt32LE(off);
      const type = raw.readUInt32LE(off + 4);
      off += 8;
      const slice = raw.subarray(off, off + len);
      if (type === CHUNK_JSON) gltf = JSON.parse(slice.toString('utf8'));
      else if (type === CHUNK_BIN) binChunk = slice;
      off += len;
    }
    if (!gltf) throw new Error('Invalid GLB: missing JSON chunk');
    for (let i = 0; i < (gltf.buffers || []).length; i++) {
      const b = gltf.buffers[i];
      if (!b.uri && i === 0 && binChunk) buffers.push(binChunk);
      else if (b.uri?.startsWith('data:')) buffers.push(Buffer.from(b.uri.split(',')[1], 'base64'));
      else if (b.uri) buffers.push(fs.readFileSync(path.join(dir, decodeURIComponent(b.uri))));
    }
  } else {
    gltf = JSON.parse(raw.toString('utf8'));
    for (const b of gltf.buffers || []) {
      if (b.uri?.startsWith('data:')) buffers.push(Buffer.from(b.uri.split(',')[1], 'base64'));
      else if (b.uri) buffers.push(fs.readFileSync(path.join(dir, decodeURIComponent(b.uri))));
    }
  }

  // Extract raw image buffers
  const images = (gltf.images || []).map((img, idx) => {
    let bytes = null;
    let mimeType = img.mimeType || 'image/png';
    if (img.bufferView !== undefined) {
      const bv = gltf.bufferViews[img.bufferView];
      const buf = buffers[bv.buffer];
      bytes = Buffer.from(buf.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength));
    } else if (img.uri?.startsWith('data:')) {
      const [hdr, b64] = img.uri.split(',');
      mimeType = hdr.match(/data:([^;]+)/)?.[1] || mimeType;
      bytes = Buffer.from(b64, 'base64');
    } else if (img.uri) {
      const imgPath = path.join(dir, decodeURIComponent(img.uri));
      bytes = fs.readFileSync(imgPath);
      const ext = path.extname(imgPath).toLowerCase();
      if (ext === '.jpg' || ext === '.jpeg') mimeType = 'image/jpeg';
      else if (ext === '.webp') mimeType = 'image/webp';
      else if (ext === '.avif') mimeType = 'image/avif';
    }
    return { index: idx, name: img.name || `img_${idx}`, mimeType, bytes };
  });

  const texToImage = (texInfo) => {
    if (!texInfo) return -1;
    const t = gltf.textures?.[texInfo.index];
    return t?.source ?? -1;
  };

  // Materials
  const materials = (gltf.materials && gltf.materials.length > 0 ? gltf.materials : [{}]).map((m, idx) => {
    const pbr = m.pbrMetallicRoughness || {};
    const alphaMap = { OPAQUE: 0, MASK: 1, BLEND: 2 };
    const emStrength = m.extensions?.KHR_materials_emissive_strength?.emissiveStrength ?? 1.0;
    const rawEm = m.emissiveFactor || [0, 0, 0];
    return {
      name: m.name || `mat_${idx}`,
      baseColor: pbr.baseColorFactor ? [...pbr.baseColorFactor] : [1, 1, 1, 1],
      metallic: pbr.metallicFactor ?? 1.0,
      roughness: pbr.roughnessFactor ?? 1.0,
      emissive: [rawEm[0] * emStrength, rawEm[1] * emStrength, rawEm[2] * emStrength],
      normalScale: m.normalTexture?.scale ?? 1.0,
      alphaMode: alphaMap[m.alphaMode || 'OPAQUE'] ?? 0,
      alphaCutoff: m.alphaCutoff ?? 0.5,
      doubleSided: !!m.doubleSided,
      albedoImg: texToImage(pbr.baseColorTexture),
      normalImg: texToImage(m.normalTexture),
      mrImg: texToImage(pbr.metallicRoughnessTexture),
      occImg: texToImage(m.occlusionTexture),
    };
  });

  // Nodes & parent map
  const gltfNodes = gltf.nodes || [];
  const nodeParent = new Int16Array(gltfNodes.length).fill(-1);
  for (let i = 0; i < gltfNodes.length; i++) {
    for (const ch of gltfNodes[i].children || []) nodeParent[ch] = i;
  }

  // Skins
  const skins = (gltf.skins || []).map((sk, idx) => {
    const joints = sk.joints || [];
    const jointToIdx = new Map(joints.map((nodeId, j) => [nodeId, j]));
    const parents = new Int16Array(joints.length).fill(-1);
    const restPos = new Float32Array(joints.length * 3);
    const restRot = new Float32Array(joints.length * 4);
    const restScale = new Float32Array(joints.length * 3);
    for (let j = 0; j < joints.length; j++) {
      const nid = joints[j];
      const pNode = nodeParent[nid];
      parents[j] = jointToIdx.has(pNode) ? jointToIdx.get(pNode) : -1;
      const nd = gltfNodes[nid] || {};
      let trs;
      if (nd.matrix) trs = decomposeMatrix(nd.matrix);
      else trs = { pos: nd.translation || [0, 0, 0], rot: nd.rotation || [0, 0, 0, 1], scale: nd.scale || [1, 1, 1] };
      restPos.set(trs.pos, j * 3);
      restRot.set(trs.rot, j * 4);
      restScale.set(trs.scale, j * 3);
    }
    let invBindMatrices;
    if (sk.inverseBindMatrices !== undefined) {
      invBindMatrices = new Float32Array(readAccessor(gltf, buffers, sk.inverseBindMatrices));
    } else {
      invBindMatrices = new Float32Array(joints.length * 16);
      for (let j = 0; j < joints.length; j++) {
        invBindMatrices[j * 16] = invBindMatrices[j * 16 + 5] = invBindMatrices[j * 16 + 10] = invBindMatrices[j * 16 + 15] = 1;
      }
    }
    return { name: sk.name || `skin_${idx}`, jointNodes: joints, jointToIdx, parents, invBindMatrices, restPos, restRot, restScale };
  });

  // Animations (mapped to skin joint indices when targeting a joint node)
  const animations = (gltf.animations || []).map((an, idx) => {
    let duration = 0;
    const channels = [];
    for (const ch of an.channels || []) {
      const targetNode = ch.target?.node;
      const pathName = ch.target?.path;
      const pathId = pathName === 'translation' ? 0 : pathName === 'rotation' ? 1 : pathName === 'scale' ? 2 : -1;
      if (targetNode === undefined || pathId < 0) continue;
      let jointIdx = -1;
      for (const sk of skins) {
        if (sk.jointToIdx.has(targetNode)) { jointIdx = sk.jointToIdx.get(targetNode); break; }
      }
      if (jointIdx < 0) continue;
      const samp = an.samplers[ch.sampler];
      const times = new Float32Array(readAccessor(gltf, buffers, samp.input));
      const values = new Float32Array(readAccessor(gltf, buffers, samp.output));
      if (times.length) duration = Math.max(duration, times[times.length - 1]);
      channels.push({ jointIdx, path: pathId, times, values });
    }
    return { name: an.name || `anim_${idx}`, duration, channels };
  });

  // Meshes (merge multi-primitive meshes cleanly while preserving per-primitive material indices!)
  const meshes = (gltf.meshes || []).map((m, mIdx) => {
    const posChunks = [], nrmChunks = [], uvChunks = [], tanChunks = [], jntChunks = [], wgtChunks = [];
    const subPrims = [];
    let vertBase = 0;
    let isSkinned = false;

    for (const prim of m.primitives || []) {
      if (prim.mode !== undefined && prim.mode !== 4) continue; // TRIANGLES only
      const pos = new Float32Array(readAccessor(gltf, buffers, prim.attributes.POSITION));
      const vCount = pos.length / 3;
      let indices;
      if (prim.indices !== undefined) {
        indices = Uint32Array.from(readAccessor(gltf, buffers, prim.indices));
      } else {
        indices = new Uint32Array(vCount);
        for (let i = 0; i < vCount; i++) indices[i] = i;
      }

      const nrm = prim.attributes.NORMAL !== undefined
        ? new Float32Array(readAccessor(gltf, buffers, prim.attributes.NORMAL))
        : computeMissingNormals(pos, indices);

      const uv = prim.attributes.TEXCOORD_0 !== undefined
        ? new Float32Array(readAccessor(gltf, buffers, prim.attributes.TEXCOORD_0))
        : new Float32Array(vCount * 2);

      const tan = prim.attributes.TANGENT !== undefined
        ? new Float32Array(readAccessor(gltf, buffers, prim.attributes.TANGENT))
        : computeTangents(pos, nrm, uv, indices);

      let jnt = null, wgt = null;
      if (prim.attributes.JOINTS_0 !== undefined && prim.attributes.WEIGHTS_0 !== undefined) {
        isSkinned = true;
        jnt = Uint8Array.from(readAccessor(gltf, buffers, prim.attributes.JOINTS_0));
        wgt = new Float32Array(readAccessor(gltf, buffers, prim.attributes.WEIGHTS_0));
      } else {
        jnt = new Uint8Array(vCount * 4);
        wgt = new Float32Array(vCount * 4);
        for (let i = 0; i < vCount; i++) wgt[i * 4] = 1.0;
      }

      const shiftedIdx = new Uint32Array(indices.length);
      for (let i = 0; i < indices.length; i++) shiftedIdx[i] = indices[i] + vertBase;

      posChunks.push(pos); nrmChunks.push(nrm); uvChunks.push(uv); tanChunks.push(tan);
      jntChunks.push(jnt); wgtChunks.push(wgt);
      subPrims.push({ materialIdx: prim.material ?? 0, indices: shiftedIdx });
      vertBase += vCount;
    }

    const concatF32 = (arrs, total) => {
      const out = new Float32Array(total);
      let off = 0;
      for (const a of arrs) { out.set(a, off); off += a.length; }
      return out;
    };
    const concatU8 = (arrs, total) => {
      const out = new Uint8Array(total);
      let off = 0;
      for (const a of arrs) { out.set(a, off); off += a.length; }
      return out;
    };

    const totalTris = subPrims.reduce((s, p) => s + p.indices.length / 3, 0);
    const indices = new Uint32Array(totalTris * 3);
    const triMaterials = new Uint16Array(totalTris);
    let triOff = 0;
    for (const p of subPrims) {
      indices.set(p.indices, triOff * 3);
      const tc = p.indices.length / 3;
      triMaterials.fill(p.materialIdx, triOff, triOff + tc);
      triOff += tc;
    }

    // Find skin linked to this mesh via any node
    let skinIdx = -1;
    for (const nd of gltfNodes) {
      if (nd.mesh === mIdx && nd.skin !== undefined) { skinIdx = nd.skin; break; }
    }

    return {
      name: m.name || `mesh_${mIdx}`,
      positions: concatF32(posChunks, vertBase * 3),
      normals: concatF32(nrmChunks, vertBase * 3),
      uvs: concatF32(uvChunks, vertBase * 2),
      tangents: concatF32(tanChunks, vertBase * 4),
      joints: isSkinned ? concatU8(jntChunks, vertBase * 4) : null,
      weights: isSkinned ? concatF32(wgtChunks, vertBase * 4) : null,
      indices,
      triMaterials,
      isSkinned,
      skinIdx,
    };
  });

  // Scene nodes (only mesh-bearing or hierarchy nodes)
  const nodes = gltfNodes.map((nd, idx) => {
    let trs;
    if (nd.matrix) trs = decomposeMatrix(nd.matrix);
    else trs = { pos: nd.translation || [0, 0, 0], rot: nd.rotation || [0, 0, 0, 1], scale: nd.scale || [1, 1, 1] };
    return {
      name: nd.name || `node_${idx}`,
      meshIdx: nd.mesh ?? -1,
      skinIdx: nd.skin ?? -1,
      parentIdx: nodeParent[idx],
      pos: trs.pos,
      rot: trs.rot,
      scale: trs.scale,
    };
  });

  return { meshes, materials, images, skins, animations, nodes };
}
