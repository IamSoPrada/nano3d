/**
 * Zero-WASM .n3d v1 binary decoder for browser & Node.js.
 * Uses native browser DecompressionStream('gzip') (0 KB bundle overhead) and returns
 * flat TypedArrays ready for direct upload into WebGPU Mega-Buffers + createImageBitmap(AVIF).
 */

class BinReader {
  constructor(buf) {
    this._u = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    this._d = new DataView(this._u.buffer, this._u.byteOffset, this._u.byteLength);
    this._o = 0;
  }
  _a4() { this._o = (this._o + 3) & ~3; }
  _u8() { return this._u[this._o++]; }
  _i8() { return this._d.getInt8(this._o++); }
  _u16() { const v = this._d.getUint16(this._o, true); this._o += 2; return v; }
  _i16() { const v = this._d.getInt16(this._o, true); this._o += 2; return v; }
  _u32() { const v = this._d.getUint32(this._o, true); this._o += 4; return v; }
  _f32() { const v = this._d.getFloat32(this._o, true); this._o += 4; return v; }
  _sl(n) { const s = this._u.subarray(this._o, this._o + n); this._o += n; return s; }
  _ty(Ctor, count) {
    const bytes = count * Ctor.BYTES_PER_ELEMENT;
    const base = this._u.byteOffset + this._o;
    let arr;
    if ((base % Ctor.BYTES_PER_ELEMENT) === 0) {
      arr = new Ctor(this._u.buffer, base, count);
    } else {
      const copy = new Uint8Array(bytes);
      copy.set(this._u.subarray(this._o, this._o + bytes));
      arr = new Ctor(copy.buffer);
    }
    this._o += bytes;
    return arr;
  }
}

async function gunzipNative(bytes) {
  if (typeof DecompressionStream !== 'undefined') {
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([bytes]).stream().pipeThrough(ds);
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const { gunzipSync } = await import('node:zlib');
  return new Uint8Array(gunzipSync(bytes));
}

const MIME_BY_CODEC = ['image/avif', 'image/webp', 'image/png'];

export async function decodeN3D(arrayBuffer) {
  const top = new BinReader(arrayBuffer);
  const magic = top._u32();
  if (magic !== 0x3144334e) throw new Error(`Bad .n3d: ${magic}`);
  const flags = top._u32(), bodyCompLen = top._u32(), texCount = top._u32();
  const bodyComp = top._sl(bodyCompLen);
  const texEntries = [];
  for (let i = 0; i < texCount; i++) {
    const width = top._u16(), height = top._u16(), codec = top._u8(), usage = top._u8(), tFlags = top._u16();
    const offset = top._u32(), length = top._u32(); top._u32();
    texEntries.push({
      width, height, codec, usage, flags: tFlags, hasAlpha: !!(tFlags & 2),
      mimeType: MIME_BY_CODEC[codec] || 'image/avif',
      bytes: top._u.subarray(offset, offset + length),
    });
  }

  const rawBody = (flags & 1) ? await gunzipNative(bodyComp) : bodyComp;
  const r = new BinReader(rawBody);
  const td = new TextDecoder();

  const meshCount = r._u32(), materialCount = r._u32(), skinCount = r._u32(), animCount = r._u32();
  const nodeCount = r._u32(), totalClusters = r._u32(), totalPhys = r._u32(), totalCorners = r._u32();

  const materials = [];
  for (let i = 0; i < materialCount; i++) {
    const baseColor = [r._f32(), r._f32(), r._f32(), r._f32()];
    const emissive = [r._f32(), r._f32(), r._f32()];
    const metallic = r._f32(), roughness = r._f32(), normalScale = r._f32(), alphaCutoff = r._f32();
    const albedoTex = r._i16(), normalTex = r._i16(), ormTex = r._i16(), mFlags = r._u16();
    materials.push({
      baseColor, emissive, metallic, roughness, normalScale, alphaCutoff,
      albedoTex, normalTex, ormTex,
      alphaMode: mFlags & 3, doubleSided: !!(mFlags & 4),
    });
  }

  const meshes = [];
  for (let m = 0; m < meshCount; m++) {
    const bboxMin = [r._f32(), r._f32(), r._f32()], bboxMax = [r._f32(), r._f32(), r._f32()];
    const uvMin = [r._f32(), r._f32()], uvMax = [r._f32(), r._f32()];
    const physCount = r._u32(), cornerCount = r._u32(), triCount = r._u32(), clusterCount = r._u32();
    const quantBits = r._u8(), predictor = r._u8(), mFlags = r._u8(), skinIdx = r._i8();
    const name = td.decode(r._sl(r._u16())); r._a4();

    const dx = r._ty(Int16Array, physCount), dy = r._ty(Int16Array, physCount), dz = r._ty(Int16Array, physCount);
    let pFlags = null, refOff = null;
    if (predictor === 1) { pFlags = r._sl(physCount); r._a4(); refOff = r._ty(Uint32Array, r._u32()); }

    const qx = new Int32Array(physCount), qy = new Int32Array(physCount), qz = new Int32Array(physCount);
    let refCursor = 0;
    for (let i = 0; i < physCount; i++) {
      if (predictor === 1 && pFlags[i] === 1) {
        const a = i - refOff[refCursor++], b = i - refOff[refCursor++], c = i - refOff[refCursor++];
        qx[i] = qx[a] + qx[b] - qx[c] + dx[i];
        qy[i] = qy[a] + qy[b] - qy[c] + dy[i];
        qz[i] = qz[a] + qz[b] - qz[c] + dz[i];
      } else {
        const p = i > 0 ? i - 1 : -1;
        qx[i] = (p >= 0 ? qx[p] : 0) + dx[i];
        qy[i] = (p >= 0 ? qy[p] : 0) + dy[i];
        qz[i] = (p >= 0 ? qz[p] : 0) + dz[i];
      }
    }

    const qInv = 1 / ((1 << quantBits) - 1);
    const ex = Math.max(1e-6, bboxMax[0] - bboxMin[0]);
    const ey = Math.max(1e-6, bboxMax[1] - bboxMin[1]);
    const ez = Math.max(1e-6, bboxMax[2] - bboxMin[2]);
    const physPositions = new Float32Array(physCount * 4);
    for (let i = 0; i < physCount; i++) {
      const o = i * 4;
      physPositions[o] = bboxMin[0] + qx[i] * qInv * ex;
      physPositions[o + 1] = bboxMin[1] + qy[i] * qInv * ey;
      physPositions[o + 2] = bboxMin[2] + qz[i] * qInv * ez;
    }

    const isSkinned = !!(mFlags & 1);
    const physSkinPacked = new Uint32Array(physCount * 2);
    if (isSkinned) {
      const j = r._sl(physCount * 4), w = r._sl(physCount * 4);
      for (let i = 0; i < physCount; i++) {
        const k = i * 4;
        physSkinPacked[i * 2] = j[k] | (j[k + 1] << 8) | (j[k + 2] << 16) | (j[k + 3] << 24);
        physSkinPacked[i * 2 + 1] = w[k] | (w[k + 1] << 8) | (w[k + 2] << 16) | (w[k + 3] << 24);
      }
    } else {
      for (let i = 0; i < physCount; i++) physSkinPacked[i * 2 + 1] = 255;
    }
    r._a4();

    const physIdxDelta = r._ty(Int32Array, cornerCount);
    const octNx = r._ty(Int8Array, cornerCount), octNy = r._ty(Int8Array, cornerCount), tanByte = r._sl(cornerCount);
    r._a4();
    const uvDeltaU = r._ty(Int16Array, cornerCount), uvDeltaV = r._ty(Int16Array, cornerCount);
    r._a4();

    const cornersU32 = new Uint32Array(cornerCount * 4);
    const cornersF32 = new Float32Array(cornersU32.buffer);
    const uvEx = Math.max(1e-6, uvMax[0] - uvMin[0]), uvEy = Math.max(1e-6, uvMax[1] - uvMin[1]);
    let curP = 0, curU = 0, curV = 0;
    for (let i = 0; i < cornerCount; i++) {
      curP += physIdxDelta[i]; curU += uvDeltaU[i]; curV += uvDeltaV[i];
      const o = i * 4;
      cornersU32[o] = curP >>> 0;
      cornersU32[o + 1] = (octNx[i] & 0xff) | ((octNy[i] & 0xff) << 8) | ((tanByte[i] & 0xff) << 16);
      cornersF32[o + 2] = uvMin[0] + (curU / 4095) * uvEx;
      cornersF32[o + 3] = uvMin[1] + (curV / 4095) * uvEy;
    }

    const clusters = [];
    for (let c = 0; c < clusterCount; c++) {
      const cTriCount = r._u16(), materialIdx = r._u16();
      const aabbMin = [r._f32(), r._f32(), r._f32()], aabbMax = [r._f32(), r._f32(), r._f32()];
      const coneAxis = [r._i8(), r._i8(), r._i8()], coneCutoff = r._i8(), activeBoneCount = r._u8();
      const lodLevel = r._u8(), lodErrU16 = r._u16();
      const activeBones = [];
      for (let b = 0; b < activeBoneCount; b++) {
        const boneIdx = r._u16(); r._u16();
        activeBones.push({ boneIdx, min: [r._f32(), r._f32(), r._f32()], max: [r._f32(), r._f32(), r._f32()] });
      }
      const hwmEnc = r._ty(Int32Array, cTriCount * 3);
      const indices = new Uint32Array(cTriCount * 3);
      let hwm = 0;
      for (let k = 0; k < hwmEnc.length; k++) {
        const idx = hwm - hwmEnc[k];
        indices[k] = idx >>> 0;
        if (idx >= hwm) hwm = idx + 1;
      }
      clusters.push({ triCount: cTriCount, materialIdx, lodLevel, lodErrFrac: lodErrU16 / 65535, aabbMin, aabbMax, coneAxis, coneCutoff, activeBones, indices });
    }

    meshes.push({
      name, bboxMin, bboxMax, physCount, cornerCount, triCount,
      isSkinned, skinIdx, physPositions, physSkinPacked, cornersU32, clusters,
    });
  }

  const skins = [];
  for (let s = 0; s < skinCount; s++) {
    const jc = r._u16(); r._u16();
    const parents = new Int16Array(r._ty(Int16Array, jc)); r._a4();
    const invBindMatrices = new Float32Array(r._ty(Float32Array, jc * 16));
    const restPos = new Float32Array(r._ty(Float32Array, jc * 3));
    const restRot = new Float32Array(r._ty(Float32Array, jc * 4));
    const restScale = new Float32Array(r._ty(Float32Array, jc * 3));
    skins.push({ jointCount: jc, parents, invBindMatrices, restPos, restRot, restScale });
  }

  const animations = [];
  for (let a = 0; a < animCount; a++) {
    const nl = r._u16(), cc = r._u16(), duration = r._f32();
    const name = td.decode(r._sl(nl)); r._a4();
    const channels = [];
    for (let c = 0; c < cc; c++) {
      const jointIdx = r._u16(), pathId = r._u8(); r._u8();
      const kc = r._u32(), stride = pathId === 1 ? 4 : 3;
      channels.push({
        jointIdx, path: pathId,
        times: new Float32Array(r._ty(Float32Array, kc)),
        values: new Float32Array(r._ty(Float32Array, kc * stride)),
      });
    }
    animations.push({ name, duration, channels });
  }

  const nodes = [];
  for (let n = 0; n < nodeCount; n++) {
    const meshIdx = r._i16(), skinIdx = r._i16(), parentIdx = r._i16(); r._u16();
    nodes.push({
      meshIdx, skinIdx, parentIdx,
      pos: [r._f32(), r._f32(), r._f32()],
      rot: [r._f32(), r._f32(), r._f32(), r._f32()],
      scale: [r._f32(), r._f32(), r._f32()],
    });
  }

  return {
    header: { meshCount, materialCount, skinCount, animCount, nodeCount, totalClusters, totalPhys, totalCorners },
    materials, meshes, skins, animations, nodes, textures: texEntries,
  };
}
