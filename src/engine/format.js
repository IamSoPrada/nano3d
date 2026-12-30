/**
 * Zero-WASM .n3d v1 binary decoder for browser & Node.js.
 * Uses native browser DecompressionStream('gzip') (0 KB bundle overhead) and returns
 * flat TypedArrays ready for direct upload into WebGPU Mega-Buffers + createImageBitmap(AVIF).
 */

const MIME_BY_CODEC = ['image/avif', 'image/webp', 'image/png'];

export async function decodeN3D(arrayBuffer) {
  let u, d, o;
  const setB = (b) => {
    u = b instanceof Uint8Array ? b : new Uint8Array(b);
    d = new DataView(u.buffer, u.byteOffset, u.byteLength);
    o = 0;
  };
  const a4 = () => { o = (o + 3) & ~3; };
  const u8 = () => u[o++];
  const i8 = () => d.getInt8(o++);
  const u16 = () => { const v = d.getUint16(o, true); o += 2; return v; };
  const i16 = () => { const v = d.getInt16(o, true); o += 2; return v; };
  const u32 = () => { const v = d.getUint32(o, true); o += 4; return v; };
  const f32 = () => { const v = d.getFloat32(o, true); o += 4; return v; };
  const fv = (n) => Array.from({ length: n }, f32);
  const sl = (n) => u.subarray(o, (o += n));
  const ty = (C, n) => {
    const b = C.BYTES_PER_ELEMENT, s = sl(n * b);
    return (s.byteOffset % b) ? new C(s.slice().buffer) : new C(s.buffer, s.byteOffset, n);
  };

  setB(arrayBuffer);
  if (u32() !== 0x3144334e) throw Error('Bad .n3d');
  const flags = u32(), bodyCompLen = u32(), texCount = u32();
  const bodyComp = sl(bodyCompLen), topU = u;
  const textures = [];
  for (let i = 0; i < texCount; i++) {
    const width = u16(), height = u16(), codec = u8(), usage = u8(), tFlags = u16();
    const offset = u32(), length = u32(); u32();
    textures.push({
      width, height, codec, usage, flags: tFlags, hasAlpha: !!(tFlags & 2),
      mimeType: MIME_BY_CODEC[codec] || MIME_BY_CODEC[0],
      bytes: topU.subarray(offset, offset + length),
    });
  }

  setB((flags & 1)
    ? await new Response(new Blob([bodyComp]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
    : bodyComp);
  const td = new TextDecoder();

  const [meshCount, materialCount, skinCount, animCount, nodeCount, totalClusters, totalPhys, totalCorners] =
    Array.from({ length: 8 }, u32);

  const materials = [];
  for (let i = 0; i < materialCount; i++) {
    const baseColor = fv(4), emissive = fv(3);
    const [metallic, roughness, normalScale, alphaCutoff] = fv(4);
    const albedoTex = i16(), normalTex = i16(), ormTex = i16(), mFlags = u16(), emRaw = mFlags >>> 3;
    materials.push({
      baseColor, emissive, metallic, roughness, normalScale, alphaCutoff,
      albedoTex, normalTex, ormTex, emissiveTex: emRaw > 0 ? emRaw - 1 : -1,
      alphaMode: mFlags & 3, doubleSided: !!(mFlags & 4),
    });
  }

  const meshes = [];
  for (let m = 0; m < meshCount; m++) {
    const bboxMin = fv(3), bboxMax = fv(3), uvMin = fv(2), uvMax = fv(2);
    const physCount = u32(), cornerCount = u32(), triCount = u32(), clusterCount = u32();
    const quantBits = u8(), predictor = u8(), mFlags = u8(), skinIdx = i8();
    const name = td.decode(sl(u16())); a4();

    const d3 = [ty(Int16Array, physCount), ty(Int16Array, physCount), ty(Int16Array, physCount)];
    let pFlags = null, refOff = null;
    if (predictor === 1) { pFlags = sl(physCount); a4(); refOff = ty(Uint32Array, u32()); }

    const q3 = [new Int32Array(physCount), new Int32Array(physCount), new Int32Array(physCount)];
    let rc = 0;
    for (let i = 0; i < physCount; i++) {
      if (pFlags?.[i] === 1) {
        const a = i - refOff[rc++], b = i - refOff[rc++], c = i - refOff[rc++];
        for (let k = 0; k < 3; k++) q3[k][i] = q3[k][a] + q3[k][b] - q3[k][c] + d3[k][i];
      } else {
        for (let k = 0; k < 3; k++) q3[k][i] = (i ? q3[k][i - 1] : 0) + d3[k][i];
      }
    }

    const qInv = 1 / ((1 << quantBits) - 1), physPositions = new Float32Array(physCount * 4);
    for (let k = 0; k < 3; k++) {
      const mn = bboxMin[k], sc = Math.max(1e-6, bboxMax[k] - mn) * qInv, qk = q3[k];
      for (let i = 0; i < physCount; i++) physPositions[i * 4 + k] = mn + qk[i] * sc;
    }

    const isSkinned = !!(mFlags & 1), physSkinPacked = new Uint32Array(physCount * 2);
    if (isSkinned) for (let k = 0; k < 2; k++) for (let i = 0; i < physCount; i++) physSkinPacked[i * 2 + k] = u32();
    else for (let i = 0; i < physCount; i++) physSkinPacked[i * 2 + 1] = 255;
    a4();

    const physIdxDelta = ty(Int32Array, cornerCount);
    const octNx = ty(Int8Array, cornerCount), octNy = ty(Int8Array, cornerCount), tanByte = sl(cornerCount);
    a4();
    const uvDeltaU = ty(Int16Array, cornerCount), uvDeltaV = ty(Int16Array, cornerCount);
    a4();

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
      const cTriCount = u16(), materialIdx = u16();
      const aabbMin = fv(3), aabbMax = fv(3);
      const coneAxis = [i8(), i8(), i8()], coneCutoff = i8(), activeBoneCount = u8();
      const lodLevel = u8(), lodErrU16 = u16();
      const activeBones = [];
      for (let b = 0; b < activeBoneCount; b++) {
        const boneIdx = u16(); u16();
        activeBones.push({ boneIdx, min: fv(3), max: fv(3) });
      }
      const hwmEnc = ty(Int32Array, cTriCount * 3);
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
    const jc = u16(); u16();
    const parents = ty(Int16Array, jc).slice(); a4();
    skins.push({
      skinIndex: s,
      jointCount: jc,
      parents,
      invBindMatrices: ty(Float32Array, jc * 16).slice(),
      restPos: ty(Float32Array, jc * 3).slice(),
      restRot: ty(Float32Array, jc * 4).slice(),
      restScale: ty(Float32Array, jc * 3).slice(),
    });
  }

  const animations = [];
  for (let a = 0; a < animCount; a++) {
    const nl = u16(), cc = u16(), duration = f32();
    const name = td.decode(sl(nl)); a4();
    const channels = [];
    for (let c = 0; c < cc; c++) {
      const jointIdx = u16(), pathId = u8(), skinIdx = i8();
      const kc = u32(), stride = pathId === 1 ? 4 : 3;
      channels.push({
        skinIdx,
        jointIdx,
        path: pathId,
        times: ty(Float32Array, kc).slice(),
        values: ty(Float32Array, kc * stride).slice(),
      });
    }
    animations.push({ name, duration, channels, _legacySkin: false });
  }
  // Converters before v1.1.1 tagged every channel with skin 0 and v1.1.1-1.1.2 wrote real indices, both without flag 8.
  // If all channels say skin 0, a clip is shared with the skins that have the same skeleton. A joint outside skin 0 or a
  // repeated joint + path proves the old format: those clips drive all skins. Result: one boolean per skin.
  if (!(flags & 8) && skinCount > 1 && animations.every((a) => a.channels.every((c) => c.skinIdx === 0))) {
    const s0 = skins[0];
    const old = animations.some((a) => a.channels.some((c) => c.jointIdx >= s0.jointCount)
      || new Set(a.channels.map((c) => c.jointIdx * 4 + c.path)).size < a.channels.length);
    const near = (a, b) => a.every((v, i) => Math.abs(v - b[i]) < 1e-4);
    const shared = skins.map((s) => old || (s.jointCount === s0.jointCount
      && ['parents', 'restPos', 'restRot', 'restScale'].every((k) => near(s[k], s0[k]))));
    if (shared.some((v, i) => i && v)) for (const a of animations) a._legacySkin = shared;
  }

  const nodes = [];
  for (let n = 0; n < nodeCount; n++) {
    const meshIdx = i16(), skinIdx = i16(), parentIdx = i16(); u16();
    nodes.push({ meshIdx, skinIdx, parentIdx, pos: fv(3), rot: fv(4), scale: fv(3) });
  }

  return {
    header: { flags, meshCount, materialCount, skinCount, animCount, nodeCount, totalClusters, totalPhys, totalCorners },
    materials, meshes, skins, animations, nodes, textures,
  };
}
