/**
 * Production glTF 2.0 / GLB parser for Nano3D AOT converter.
 * Extracts meshes, PBR materials, embedded/external images, skins, animations, and scene nodes.
 */
import fs from 'node:fs';
import path from 'node:path';

const GLB_MAGIC = 0x46546c67; // "glTF"
const CHUNK_JSON = 0x4e4f534a; // "JSON"
const CHUNK_BIN = 0x004e4942; // "BIN\0"
const SUPPORTED_EXTENSIONS = new Set(['KHR_materials_emissive_strength']);

const COMP_BYTES = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const TYPE_COUNT = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };

function isIdentityTRS(trs) {
  return (
    Math.abs(trs.pos[0]) < 1e-6 && Math.abs(trs.pos[1]) < 1e-6 && Math.abs(trs.pos[2]) < 1e-6 &&
    Math.abs(trs.rot[0]) < 1e-6 && Math.abs(trs.rot[1]) < 1e-6 && Math.abs(trs.rot[2]) < 1e-6 &&
    Math.abs(Math.abs(trs.rot[3]) - 1) < 1e-6 &&
    Math.abs(trs.scale[0] - 1) < 1e-6 && Math.abs(trs.scale[1] - 1) < 1e-6 && Math.abs(trs.scale[2] - 1) < 1e-6
  );
}

function getNodeTRS(nd) {
  if (!nd) return { pos: [0, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] };
  if (nd.matrix) return decomposeMatrix(nd.matrix);
  return {
    pos: nd.translation ? [...nd.translation] : [0, 0, 0],
    rot: nd.rotation ? [...nd.rotation] : [0, 0, 0, 1],
    scale: nd.scale ? [...nd.scale] : [1, 1, 1],
  };
}

function resampleAnimationTrack(rawTimes, rawValues, stride, interpolation) {
  const n = rawTimes.length;
  if (n === 0) return { times: rawTimes, values: new Float32Array(0) };
  const interp = interpolation || 'LINEAR';

  if (interp === 'CUBICSPLINE') {
    const expected = n * stride * 3;
    if (rawValues.length !== expected) {
      throw new Error(`Invalid CUBICSPLINE animation output length: expected ${expected}, got ${rawValues.length}`);
    }
    const SUB = 4;
    const outT = [];
    const outV = [];
    const pushQuat = (q0, q1, q2, q3) => {
      const len = Math.hypot(q0, q1, q2, q3) || 1;
      outV.push(q0 / len, q1 / len, q2 / len, q3 / len);
    };
    for (let k = 0; k < n - 1; k++) {
      const t0 = rawTimes[k], t1 = rawTimes[k + 1], dt = t1 - t0;
      const v0Off = (k * 3 + 1) * stride;
      const b0Off = (k * 3 + 2) * stride;
      const a1Off = ((k + 1) * 3 + 0) * stride;
      const v1Off = ((k + 1) * 3 + 1) * stride;
      const steps = dt > 1e-6 ? SUB : 1;
      for (let step = 0; step < steps; step++) {
        const s = step / steps;
        const s2 = s * s, s3 = s2 * s;
        const h00 = 2 * s3 - 3 * s2 + 1;
        const h10 = s3 - 2 * s2 + s;
        const h01 = -2 * s3 + 3 * s2;
        const h11 = s3 - s2;
        outT.push(t0 + dt * s);
        if (stride === 4) {
          pushQuat(
            h00 * rawValues[v0Off] + h10 * dt * rawValues[b0Off] + h01 * rawValues[v1Off] + h11 * dt * rawValues[a1Off],
            h00 * rawValues[v0Off + 1] + h10 * dt * rawValues[b0Off + 1] + h01 * rawValues[v1Off + 1] + h11 * dt * rawValues[a1Off + 1],
            h00 * rawValues[v0Off + 2] + h10 * dt * rawValues[b0Off + 2] + h01 * rawValues[v1Off + 2] + h11 * dt * rawValues[a1Off + 2],
            h00 * rawValues[v0Off + 3] + h10 * dt * rawValues[b0Off + 3] + h01 * rawValues[v1Off + 3] + h11 * dt * rawValues[a1Off + 3],
          );
        } else {
          for (let c = 0; c < stride; c++) {
            outV.push(
              h00 * rawValues[v0Off + c] + h10 * dt * rawValues[b0Off + c] +
              h01 * rawValues[v1Off + c] + h11 * dt * rawValues[a1Off + c],
            );
          }
        }
      }
    }
    // Emit final keyframe value
    const lastVOff = ((n - 1) * 3 + 1) * stride;
    outT.push(rawTimes[n - 1]);
    if (stride === 4) {
      pushQuat(rawValues[lastVOff], rawValues[lastVOff + 1], rawValues[lastVOff + 2], rawValues[lastVOff + 3]);
    } else {
      for (let c = 0; c < stride; c++) outV.push(rawValues[lastVOff + c]);
    }
    return { times: new Float32Array(outT), values: new Float32Array(outV) };
  }

  const expected = n * stride;
  if (rawValues.length !== expected) {
    throw new Error(`Invalid ${interp} animation output length: expected ${expected}, got ${rawValues.length}`);
  }

  if (interp === 'STEP' && n > 1) {
    const outT = [];
    const outV = [];
    for (let k = 0; k < n - 1; k++) {
      const t0 = rawTimes[k], t1 = rawTimes[k + 1];
      outT.push(t0);
      for (let c = 0; c < stride; c++) outV.push(rawValues[k * stride + c]);
      if (t1 - t0 > 1e-4) {
        outT.push(t1 - 1e-4);
        for (let c = 0; c < stride; c++) outV.push(rawValues[k * stride + c]);
      }
    }
    outT.push(rawTimes[n - 1]);
    for (let c = 0; c < stride; c++) outV.push(rawValues[(n - 1) * stride + c]);
    return { times: new Float32Array(outT), values: new Float32Array(outV) };
  }

  return { times: rawTimes, values: rawValues };
}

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
    // glTF 2.0 / MikkTSpace: +V points down in texture space while OpenGL normal-map +G points up (-V),
    // so bitangent = cross(N, T) * w must align with -tan2 (-dP/dv).
    const handed = (cx * tan2[o3] + cy * tan2[o3 + 1] + cz * tan2[o3 + 2]) < 0 ? 1 : -1;
    out[o4] = tx; out[o4 + 1] = ty; out[o4 + 2] = tz; out[o4 + 3] = handed;
  }
  return out;
}

function decomposeMatrix(m) {
  const pos = [m[12], m[13], m[14]];
  let sx = Math.hypot(m[0], m[1], m[2]) || 1;
  const sy = Math.hypot(m[4], m[5], m[6]) || 1;
  const sz = Math.hypot(m[8], m[9], m[10]) || 1;
  const det = m[0] * (m[5] * m[10] - m[6] * m[9])
    - m[4] * (m[1] * m[10] - m[2] * m[9])
    + m[8] * (m[1] * m[6] - m[2] * m[5]);
  if (det < 0) sx = -sx;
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
  const qLen = Math.hypot(qx, qy, qz, qw) || 1;
  return { pos, rot: [qx / qLen, qy / qLen, qz / qLen, qw / qLen], scale: [sx, sy, sz] };
}

export function parseGLTF(filePath, opts = {}) {
  const dir = path.dirname(filePath);
  const raw = fs.readFileSync(filePath);
  const warnings = [];
  const warn = (msg) => {
    warnings.push(msg);
    if (!opts.quiet) console.warn(`[nano3d-convert] WARNING: ${msg}`);
  };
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

  // Enforce glTF 2.0 spec §2.10: fail loudly on unsupported required extensions (e.g. Draco, Meshopt, KTX2)
  const unsupportedReq = (gltf.extensionsRequired || []).filter((e) => !SUPPORTED_EXTENSIONS.has(e));
  if (unsupportedReq.length > 0) {
    throw new Error(
      `Unsupported required glTF extension(s): ${unsupportedReq.join(', ')}. ` +
      `Decompress/convert the asset (e.g. via gltf-transform copy) before compiling to .n3d.`
    );
  }
  const unsupportedUsed = (gltf.extensionsUsed || []).filter((e) => !SUPPORTED_EXTENSIONS.has(e));
  if (unsupportedUsed.length > 0) {
    warn(`Optional glTF extension(s) ignored by .n3d v1: ${unsupportedUsed.join(', ')}`);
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
    const matName = m.name || `mat_${idx}`;
    const pbr = m.pbrMetallicRoughness || {};
    const alphaMap = { OPAQUE: 0, MASK: 1, BLEND: 2 };
    const emStrength = m.extensions?.KHR_materials_emissive_strength?.emissiveStrength ?? 1.0;
    const rawEm = m.emissiveFactor || [0, 0, 0];
    let emissiveImg = texToImage(m.emissiveTexture);
    let emissive = [rawEm[0] * emStrength, rawEm[1] * emStrength, rawEm[2] * emStrength];
    if (m.emissiveTexture) {
      const badUv = m.emissiveTexture.texCoord && m.emissiveTexture.texCoord !== 0;
      const validImg = !badUv && emissiveImg >= 0 && !!images[emissiveImg]?.bytes;
      if (!validImg) {
        warn(
          badUv
            ? `Material "${matName}" uses emissiveTexture with TEXCOORD_${m.emissiveTexture.texCoord} (unsupported in .n3d v1); zeroing emissiveFactor.`
            : `Material "${matName}" references missing/unreadable emissiveTexture; zeroing emissiveFactor to prevent solid glow.`
        );
        emissiveImg = -1;
        emissive = [0, 0, 0];
      }
    }
    return {
      name: matName,
      baseColor: pbr.baseColorFactor ? [...pbr.baseColorFactor] : [1, 1, 1, 1],
      metallic: pbr.metallicFactor ?? 1.0,
      roughness: pbr.roughnessFactor ?? 1.0,
      emissive,
      normalScale: m.normalTexture?.scale ?? 1.0,
      occStrength: m.occlusionTexture?.strength ?? 1.0,
      alphaMode: alphaMap[m.alphaMode || 'OPAQUE'] ?? 0,
      alphaCutoff: m.alphaCutoff ?? 0.5,
      doubleSided: !!m.doubleSided,
      albedoImg: texToImage(pbr.baseColorTexture),
      normalImg: texToImage(m.normalTexture),
      mrImg: texToImage(pbr.metallicRoughnessTexture),
      occImg: texToImage(m.occlusionTexture),
      emissiveImg,
    };
  });

  // Nodes & parent map
  const gltfNodes = gltf.nodes || [];
  const nodeParent = new Int16Array(gltfNodes.length).fill(-1);
  for (let i = 0; i < gltfNodes.length; i++) {
    for (const ch of gltfNodes[i].children || []) nodeParent[ch] = i;
  }

  // Track which nodes are targeted by animation channels (so animated Armature/root ancestors are preserved!)
  const animatedNodes = new Set();
  for (const an of gltf.animations || []) {
    for (const ch of an.channels || []) {
      if (ch.target?.node !== undefined) animatedNodes.add(ch.target.node);
    }
  }

  // Skins: include non-joint ancestor transforms (e.g. Blender/Mixamo Armature scale=0.01) & topological parent-first order!
  const skins = (gltf.skins || []).map((sk, idx) => {
    const skinName = sk.name || `skin_${idx}`;
    const rawJoints = sk.joints || [];
    const rawJointSet = new Set(rawJoints);

    // Walk up from every root joint to find ancestor chain (e.g. Armature node with 0.01 scale or rotation)
    const ancestorSet = new Set();
    for (const nid of rawJoints) {
      const chain = [];
      let p = nodeParent[nid];
      while (p >= 0 && !rawJointSet.has(p)) {
        chain.push(p);
        p = nodeParent[p];
      }
      if (chain.length > 0) {
        const needsChain = chain.some((a) => animatedNodes.has(a) || !isIdentityTRS(getNodeTRS(gltfNodes[a])));
        if (needsChain) {
          for (const a of chain) ancestorSet.add(a);
        }
      }
    }

    // Topological sort so EVERY parent joint strictly precedes its children (parents[j] < j)
    const allNodeSet = new Set([...ancestorSet, ...rawJoints]);
    const visited = new Set();
    const orderedNodes = [];
    const visit = (nid) => {
      if (visited.has(nid)) return;
      visited.add(nid);
      const p = nodeParent[nid];
      if (p >= 0 && allNodeSet.has(p)) visit(p);
      orderedNodes.push(nid);
    };
    for (const nid of ancestorSet) visit(nid);
    for (const nid of rawJoints) visit(nid);

    if (orderedNodes.length > 256) {
      throw new Error(
        `Skin "${skinName}" has ${orderedNodes.length} joints (including ancestors); .n3d v1 supports up to 256 joints per skin.`
      );
    }

    const jointToIdx = new Map(orderedNodes.map((nid, j) => [nid, j]));
    const oldJointToNew = new Int32Array(rawJoints.length);
    for (let oldJ = 0; oldJ < rawJoints.length; oldJ++) {
      oldJointToNew[oldJ] = jointToIdx.get(rawJoints[oldJ]);
    }

    const parents = new Int16Array(orderedNodes.length).fill(-1);
    const restPos = new Float32Array(orderedNodes.length * 3);
    const restRot = new Float32Array(orderedNodes.length * 4);
    const restScale = new Float32Array(orderedNodes.length * 3);
    for (let j = 0; j < orderedNodes.length; j++) {
      const nid = orderedNodes[j];
      const pNode = nodeParent[nid];
      parents[j] = jointToIdx.has(pNode) ? jointToIdx.get(pNode) : -1;
      const trs = getNodeTRS(gltfNodes[nid]);
      restPos.set(trs.pos, j * 3);
      restRot.set(trs.rot, j * 4);
      restScale.set(trs.scale, j * 3);
    }

    const invBindMatrices = new Float32Array(orderedNodes.length * 16);
    for (let j = 0; j < orderedNodes.length; j++) {
      invBindMatrices[j * 16] = invBindMatrices[j * 16 + 5] = invBindMatrices[j * 16 + 10] = invBindMatrices[j * 16 + 15] = 1;
    }
    if (sk.inverseBindMatrices !== undefined) {
      const rawIbm = new Float32Array(readAccessor(gltf, buffers, sk.inverseBindMatrices));
      for (let oldJ = 0; oldJ < rawJoints.length; oldJ++) {
        const newJ = oldJointToNew[oldJ];
        invBindMatrices.set(rawIbm.subarray(oldJ * 16, oldJ * 16 + 16), newJ * 16);
      }
    }

    return {
      name: skinName,
      jointNodes: orderedNodes,
      jointToIdx,
      oldJointToNew,
      parents,
      invBindMatrices,
      restPos,
      restRot,
      restScale,
    };
  });

  // Animations (multi-skin joint channels + rigid non-skinned node channels + CUBICSPLINE & STEP resampling!)
  const animations = (gltf.animations || []).map((an, idx) => {
    const animName = an.name || `anim_${idx}`;
    let duration = 0;
    const channels = [];
    for (const ch of an.channels || []) {
      const targetNode = ch.target?.node;
      const pathName = ch.target?.path;
      if (pathName === 'weights') {
        warn(`Animation "${animName}" targets morph weights on node ${targetNode}, which is not supported in .n3d v1.`);
        continue;
      }
      const pathId = pathName === 'translation' ? 0 : pathName === 'rotation' ? 1 : pathName === 'scale' ? 2 : -1;
      if (targetNode === undefined || targetNode < 0 || targetNode >= gltfNodes.length || pathId < 0) continue;

      const samp = an.samplers[ch.sampler];
      const rawTimes = new Float32Array(readAccessor(gltf, buffers, samp.input));
      const rawValues = new Float32Array(readAccessor(gltf, buffers, samp.output));
      const stride = pathId === 1 ? 4 : 3;
      const { times, values } = resampleAnimationTrack(rawTimes, rawValues, stride, samp.interpolation);
      if (times.length) duration = Math.max(duration, times[times.length - 1]);

      let matchedSkin = false;
      for (let s = 0; s < skins.length; s++) {
        if (skins[s].jointToIdx.has(targetNode)) {
          channels.push({ skinIdx: s, jointIdx: skins[s].jointToIdx.get(targetNode), path: pathId, times, values });
          matchedSkin = true;
        }
      }
      // Also emit rigid node channel (skinIdx = -1) when targeting a non-joint scene node (doors, wheels, props)
      if (!matchedSkin) {
        channels.push({ skinIdx: -1, jointIdx: targetNode, path: pathId, times, values });
      }
    }
    return { name: animName, duration, channels };
  });

  // Meshes (merge multi-primitive meshes cleanly while preserving per-primitive material indices!)
  const meshes = (gltf.meshes || []).map((m, mIdx) => {
    const meshName = m.name || `mesh_${mIdx}`;
    const posChunks = [], nrmChunks = [], uvChunks = [], tanChunks = [], jntChunks = [], wgtChunks = [];
    const subPrims = [];
    let vertBase = 0;
    let isSkinned = false;

    // Find skin linked to this mesh via any node so we remap JOINTS_0 through topologically sorted indices!
    let skinIdx = -1;
    for (const nd of gltfNodes) {
      if (nd.mesh === mIdx && nd.skin !== undefined) { skinIdx = nd.skin; break; }
    }
    const skin = skinIdx >= 0 ? skins[skinIdx] : null;

    for (const prim of m.primitives || []) {
      if (prim.extensions?.KHR_draco_mesh_compression) {
        throw new Error(`Mesh "${meshName}" uses KHR_draco_mesh_compression, which is not supported. Decompress before converting.`);
      }
      if (prim.mode !== undefined && prim.mode !== 4) {
        warn(`Mesh "${meshName}" contains non-triangle primitive (mode=${prim.mode}), skipped.`);
        continue; // TRIANGLES only
      }
      if (prim.attributes?.POSITION === undefined) {
        throw new Error(`Mesh "${meshName}" primitive is missing POSITION attribute.`);
      }
      if (prim.attributes.COLOR_0 !== undefined) {
        warn(`Mesh "${meshName}" has vertex colors (COLOR_0), which are not stored in .n3d v1.`);
      }
      if (prim.attributes.TEXCOORD_1 !== undefined) {
        warn(`Mesh "${meshName}" has secondary UVs (TEXCOORD_1), which are ignored in .n3d v1.`);
      }
      if (prim.targets?.length > 0) {
        warn(`Mesh "${meshName}" has morph targets (${prim.targets.length}), which are not supported in .n3d v1.`);
      }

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
        const rawJnt = readAccessor(gltf, buffers, prim.attributes.JOINTS_0);
        wgt = new Float32Array(readAccessor(gltf, buffers, prim.attributes.WEIGHTS_0));
        jnt = new Uint8Array(vCount * 4);
        for (let i = 0; i < vCount * 4; i++) {
          if (wgt[i] === 0) { jnt[i] = 0; continue; }
          const rj = rawJnt[i];
          let mj = rj;
          if (skin) {
            if (rj < 0 || rj >= skin.oldJointToNew.length) {
              throw new RangeError(`Mesh "${meshName}" references out-of-range joint index ${rj} (skin has ${skin.oldJointToNew.length} joints).`);
            }
            mj = skin.oldJointToNew[rj];
          }
          if (mj < 0 || mj > 255) {
            throw new RangeError(`Mesh "${meshName}" references joint index ${rj} (mapped ${mj}) > 255; .n3d v1 supports up to 256 joints per skin.`);
          }
          jnt[i] = mj;
        }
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

    return {
      name: meshName,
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
    const trs = getNodeTRS(nd);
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

  return { meshes, materials, images, skins, animations, nodes, warnings };
}
