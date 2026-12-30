/**
 * Production Wavefront OBJ + MTL parser for Nano3D AOT converter.
 * Supports v/vt/vn, negative indices, polygons (fan triangulation), multi-material groups, and MTL maps.
 */
import fs from 'node:fs';
import path from 'node:path';
import { computeMissingNormals, computeTangents } from './parse-gltf.mjs';

function parseMTL(mtlPath, images, imgCache, warn) {
  if (!fs.existsSync(mtlPath)) {
    warn(`MTL file not found: ${mtlPath}`);
    return new Map();
  }
  const dir = path.dirname(mtlPath);
  const lines = fs.readFileSync(mtlPath, 'utf8').split(/\r?\n/);
  const mats = new Map();
  let cur = null;

  const loadImg = (rel, mapName) => {
    const trimmed = rel.trim();
    const full = path.resolve(dir, trimmed);
    if (!fs.existsSync(full)) {
      warn(`MTL ${mapName} texture "${trimmed}" not found at ${full}`);
      return -1;
    }
    if (imgCache.has(full)) return imgCache.get(full);
    const ext = path.extname(full).toLowerCase();
    const mimeType = ext === '.jpg' || ext === '.jpeg' ? 'image/jpeg'
      : ext === '.webp' ? 'image/webp'
      : ext === '.avif' ? 'image/avif'
      : 'image/png';
    const idx = images.length;
    images.push({ index: idx, name: path.basename(full), mimeType, bytes: fs.readFileSync(full) });
    imgCache.set(full, idx);
    return idx;
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = line.split(/\s+/);
    const cmd = parts[0];
    if (cmd === 'newmtl') {
      cur = {
        name: parts.slice(1).join(' '),
        baseColor: [1, 1, 1, 1],
        metallic: 0.0,
        roughness: 0.65,
        emissive: [0, 0, 0],
        normalScale: 1.0,
        alphaMode: 0,
        alphaCutoff: 0.5,
        doubleSided: false,
        albedoImg: -1,
        normalImg: -1,
        mrImg: -1,
        occImg: -1,
        emissiveImg: -1,
        _hasKe: false,
        _missingMapKe: false,
      };
      mats.set(cur.name, cur);
    } else if (!cur) continue;
    else if (cmd === 'Kd') cur.baseColor = [Number(parts[1]), Number(parts[2]), Number(parts[3]), cur.baseColor[3]];
    else if (cmd === 'Ke') { cur.emissive = [Number(parts[1]), Number(parts[2]), Number(parts[3])]; cur._hasKe = true; }
    else if (cmd === 'd') { cur.baseColor[3] = Number(parts[1]); if (cur.baseColor[3] < 0.99) cur.alphaMode = 2; }
    else if (cmd === 'Pr') cur.roughness = Number(parts[1]);
    else if (cmd === 'Pm') cur.metallic = Number(parts[1]);
    else if (cmd === 'Ns') cur.roughness = Math.max(0.04, Math.min(1, Math.sqrt(2 / (Number(parts[1]) + 2))));
    else if (cmd === 'map_Kd') cur.albedoImg = loadImg(parts.slice(1).join(' '), 'map_Kd');
    else if (cmd === 'map_Ke') {
      cur.emissiveImg = loadImg(parts.slice(1).join(' '), 'map_Ke');
      if (cur.emissiveImg < 0) cur._missingMapKe = true;
    }
    else if (cmd === 'map_Bump' || cmd === 'bump' || cmd === 'norm') cur.normalImg = loadImg(parts[parts.length - 1], cmd);
    else if (cmd === 'map_Pm' || cmd === 'map_Pr') cur.mrImg = loadImg(parts[parts.length - 1], cmd);
  }

  for (const m of mats.values()) {
    if (m._missingMapKe) {
      m.emissive = [0, 0, 0];
    } else if (m.emissiveImg >= 0 && !m._hasKe) {
      m.emissive = [1, 1, 1];
    }
    delete m._hasKe;
    delete m._missingMapKe;
  }
  return mats;
}

export function parseOBJ(filePath, options = {}) {
  const warnings = [];
  const warn = (msg) => {
    warnings.push(msg);
    if (options.onWarn) options.onWarn(msg);
    else if (!options.silent) console.warn(`[nano3d-convert] WARN: ${msg}`);
  };
  const dir = path.dirname(filePath);
  const lines = fs.readFileSync(filePath, 'utf8').split(/\r?\n/);

  const rawPos = [];
  const rawUv = [];
  const rawNrm = [];

  const images = [];
  const imgCache = new Map();
  const matDefs = new Map();
  const materials = [];
  const matNameToIdx = new Map();

  const ensureMat = (name) => {
    const key = name || 'default';
    if (matNameToIdx.has(key)) return matNameToIdx.get(key);
    const idx = materials.length;
    materials.push(matDefs.get(key) || {
      name: key, baseColor: [0.85, 0.85, 0.85, 1], metallic: 0.0, roughness: 0.6,
      emissive: [0, 0, 0], normalScale: 1.0, alphaMode: 0, alphaCutoff: 0.5, doubleSided: false,
      albedoImg: -1, normalImg: -1, mrImg: -1, occImg: -1, emissiveImg: -1,
    });
    matNameToIdx.set(key, idx);
    return idx;
  };

  const outPos = [];
  const outUv = [];
  const outNrm = [];
  const outIdx = [];
  const outTriMat = [];
  const cornerMap = new Map();
  let curMatIdx = 0;
  let hasNrm = false;

  const resolveIndex = (str, len) => {
    if (!str) return -1;
    const v = parseInt(str, 10);
    return v < 0 ? len + v : v - 1;
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = line.split(/\s+/);
    const cmd = parts[0];

    if (cmd === 'mtllib') {
      const parsed = parseMTL(path.resolve(dir, parts.slice(1).join(' ')), images, imgCache, warn);
      for (const [k, v] of parsed) matDefs.set(k, v);
    } else if (cmd === 'usemtl') {
      curMatIdx = ensureMat(parts.slice(1).join(' '));
    } else if (cmd === 'v') {
      rawPos.push(Number(parts[1]), Number(parts[2]), Number(parts[3]));
    } else if (cmd === 'vt') {
      rawUv.push(Number(parts[1]), 1.0 - Number(parts[2])); // flip V to glTF/WebGPU top-left convention
    } else if (cmd === 'vn') {
      hasNrm = true;
      rawNrm.push(Number(parts[1]), Number(parts[2]), Number(parts[3]));
    } else if (cmd === 'f') {
      if (materials.length === 0) curMatIdx = ensureMat('default');
      const poly = [];
      for (let k = 1; k < parts.length; k++) {
        const [vs, ts, ns] = parts[k].split('/');
        const vi = resolveIndex(vs, rawPos.length / 3);
        const ti = resolveIndex(ts, rawUv.length / 2);
        const ni = resolveIndex(ns, rawNrm.length / 3);
        const key = `${vi}/${ti}/${ni}`;
        let cid = cornerMap.get(key);
        if (cid === undefined) {
          cid = outPos.length / 3;
          cornerMap.set(key, cid);
          outPos.push(rawPos[vi * 3] || 0, rawPos[vi * 3 + 1] || 0, rawPos[vi * 3 + 2] || 0);
          outUv.push(ti >= 0 ? rawUv[ti * 2] : 0, ti >= 0 ? rawUv[ti * 2 + 1] : 0);
          outNrm.push(ni >= 0 ? rawNrm[ni * 3] : 0, ni >= 0 ? rawNrm[ni * 3 + 1] : 1, ni >= 0 ? rawNrm[ni * 3 + 2] : 0);
        }
        poly.push(cid);
      }
      for (let k = 1; k + 1 < poly.length; k++) {
        outIdx.push(poly[0], poly[k], poly[k + 1]);
        outTriMat.push(curMatIdx);
      }
    }
  }

  const positions = new Float32Array(outPos);
  const uvs = new Float32Array(outUv);
  const indices = new Uint32Array(outIdx);
  const normals = hasNrm ? new Float32Array(outNrm) : computeMissingNormals(positions, indices);
  const tangents = computeTangents(positions, normals, uvs, indices);

  return {
    meshes: [{
      name: path.basename(filePath, path.extname(filePath)),
      positions,
      normals,
      uvs,
      tangents,
      joints: null,
      weights: null,
      indices,
      triMaterials: new Uint16Array(outTriMat),
      isSkinned: false,
      skinIdx: -1,
    }],
    materials: materials.length ? materials : [ensureMat('default') && materials[0]],
    images,
    skins: [],
    animations: [],
    nodes: [{ name: 'root', meshIdx: 0, skinIdx: -1, parentIdx: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] }],
    warnings,
  };
}
