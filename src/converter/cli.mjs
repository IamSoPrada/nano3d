#!/usr/bin/env node
/**
 * Nano3D Production AOT Model Converter CLI: glTF / GLB / OBJ -> .n3d v1
 *
 * Usage:
 *   node src/converter/cli.mjs input.glb -o output.n3d [--tex-size 512] [--q 12] [--audit]
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { parseGLTF } from './parse-gltf.mjs';
import { parseOBJ } from './parse-obj.mjs';
import { compileMesh } from './geom-pack.mjs';
import { compileSceneTextures } from './tex-pack.mjs';

class BinWriter {
  constructor(initial = 65536) {
    this.buf = Buffer.allocUnsafe(initial);
    this.off = 0;
  }
  ensure(n) {
    if (this.off + n <= this.buf.length) return;
    let next = this.buf.length * 2;
    while (next < this.off + n) next *= 2;
    const grown = Buffer.allocUnsafe(next);
    this.buf.copy(grown, 0, 0, this.off);
    this.buf = grown;
  }
  align4() {
    const pad = (4 - (this.off & 3)) & 3;
    if (pad) { this.ensure(pad); this.buf.fill(0, this.off, this.off + pad); this.off += pad; }
  }
  u8(v) { this.ensure(1); this.buf.writeUInt8(v & 0xff, this.off); this.off += 1; }
  i8(v) { this.ensure(1); this.buf.writeInt8(v, this.off); this.off += 1; }
  u16(v) { this.ensure(2); this.buf.writeUInt16LE(v & 0xffff, this.off); this.off += 2; }
  i16(v) { this.ensure(2); this.buf.writeInt16LE(v, this.off); this.off += 2; }
  u32(v) { this.ensure(4); this.buf.writeUInt32LE(v >>> 0, this.off); this.off += 4; }
  i32(v) { this.ensure(4); this.buf.writeInt32LE(v | 0, this.off); this.off += 4; }
  f32(v) { this.ensure(4); this.buf.writeFloatLE(v, this.off); this.off += 4; }
  bytes(arr) {
    const b = Buffer.isBuffer(arr) ? arr : Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength);
    this.ensure(b.length);
    b.copy(this.buf, this.off);
    this.off += b.length;
  }
  finish() { return this.buf.subarray(0, this.off); }
}

export function packN3D(scene, options = {}) {
  const { textures, materials } = compileSceneTextures(scene, options);
  const compiledMeshes = scene.meshes.map((m) =>
    compileMesh(m, m.skinIdx >= 0 ? scene.skins[m.skinIdx] : null, { ...options, materials })
  );
  return serializeN3D({
    compiledMeshes,
    materials,
    textures,
    skins: scene.skins,
    animations: scene.animations,
    nodes: scene.nodes,
    warnings: scene.warnings || [],
  });
}

export function serializeN3D({
  compiledMeshes,
  materials,
  textures,
  skins = [],
  animations = [],
  nodes = [],
  warnings = [],
  explicitSkinIdx = true,
}) {
  const body = new BinWriter();
  const totalClusters = compiledMeshes.reduce((s, m) => s + m.clusters.length, 0);
  const totalPhys = compiledMeshes.reduce((s, m) => s + m.physCount, 0);
  const totalCorners = compiledMeshes.reduce((s, m) => s + m.cornerCount, 0);

  // 1. Body Header (32 bytes)
  body.u32(compiledMeshes.length);
  body.u32(materials.length);
  body.u32(skins.length);
  body.u32(animations.length);
  body.u32(nodes.length);
  body.u32(totalClusters);
  body.u32(totalPhys);
  body.u32(totalCorners);

  // 2. Materials (52 bytes each)
  for (const m of materials) {
    for (let i = 0; i < 4; i++) body.f32(m.baseColor[i]);
    for (let i = 0; i < 3; i++) body.f32(m.emissive[i]);
    body.f32(m.metallic);
    body.f32(m.roughness);
    body.f32(m.normalScale);
    body.f32(m.alphaCutoff);
    body.i16(m.albedoTex);
    body.i16(m.normalTex);
    body.i16(m.ormTex);
    const emBits = (m.emissiveTex ?? -1) >= 0 && m.emissiveTex < 8190 ? ((m.emissiveTex + 1) << 3) : 0;
    body.u16((m.alphaMode & 3) | (m.doubleSided ? 4 : 0) | emBits);
  }

  // 3. Meshes
  for (const m of compiledMeshes) {
    for (let i = 0; i < 3; i++) body.f32(m.bboxMin[i]);
    for (let i = 0; i < 3; i++) body.f32(m.bboxMax[i]);
    for (let i = 0; i < 2; i++) body.f32(m.uvMin[i]);
    for (let i = 0; i < 2; i++) body.f32(m.uvMax[i]);
    body.u32(m.physCount);
    body.u32(m.cornerCount);
    body.u32(m.triCount);
    body.u32(m.clusters.length);
    body.u8(m.quantBits);
    body.u8(m.predictor);
    body.u8(m.isSkinned ? 1 : 0);
    body.i8(m.skinIdx);

    const nameBytes = Buffer.from(m.name, 'utf8');
    body.u16(nameBytes.length);
    body.bytes(nameBytes);
    body.align4();

    // Planar physical position streams
    body.bytes(m.posStreams.dx);
    body.bytes(m.posStreams.dy);
    body.bytes(m.posStreams.dz);
    if (m.predictor === 1) {
      body.bytes(m.posStreams.flags);
      body.align4();
      body.u32(m.posStreams.refOff.length);
      body.bytes(m.posStreams.refOff);
    }

    // Skinned weights/joints (planar per bone slot for gzip)
    if (m.isSkinned) {
      body.bytes(m.physJoints);
      body.bytes(m.physWeights);
    }
    body.align4();

    // Corner streams
    body.bytes(m.physIdxDelta);
    body.bytes(m.octNx);
    body.bytes(m.octNy);
    body.bytes(m.tanByte);
    body.align4();
    body.bytes(m.uvDeltaU);
    body.bytes(m.uvDeltaV);
    body.align4();

    // Clusters + Active-Bone AABBs + HWM indices
    for (const cl of m.clusters) {
      body.u16(cl.triCount);
      body.u16(cl.materialIdx);
      for (let i = 0; i < 3; i++) body.f32(cl.aabbMin[i]);
      for (let i = 0; i < 3; i++) body.f32(cl.aabbMax[i]);
      body.i8(cl.coneAxis[0]); body.i8(cl.coneAxis[1]); body.i8(cl.coneAxis[2]);
      body.i8(cl.coneCutoff);
      body.u8(cl.activeBones.length);
      body.u8(cl.lodLevel || 0);
      body.u16(Math.min(65535, Math.round((cl.lodErrFrac || 0) * 65535)));
      for (const bb of cl.activeBones) {
        body.u16(bb.boneIdx); body.u16(0);
        for (let i = 0; i < 3; i++) body.f32(bb.min[i]);
        for (let i = 0; i < 3; i++) body.f32(bb.max[i]);
      }
      body.bytes(cl.hwmIndices);
    }
  }

  // 4. Skins
  for (const sk of skins) {
    body.u16(sk.parents.length);
    body.u16(0);
    body.bytes(sk.parents);
    body.align4();
    body.bytes(sk.invBindMatrices);
    body.bytes(sk.restPos);
    body.bytes(sk.restRot);
    body.bytes(sk.restScale);
  }

  // 5. Animations
  for (const an of animations) {
    const nb = Buffer.from(an.name, 'utf8');
    body.u16(nb.length);
    body.u16(an.channels.length);
    body.f32(an.duration);
    body.bytes(nb);
    body.align4();
    for (const ch of an.channels) {
      body.u16(ch.jointIdx);
      body.u8(ch.path);
      body.i8(ch.skinIdx ?? 0);
      body.u32(ch.times.length);
      body.bytes(ch.times);
      body.bytes(ch.values);
    }
  }

  // 6. Scene Nodes
  for (const nd of nodes) {
    body.i16(nd.meshIdx);
    body.i16(nd.skinIdx);
    body.i16(nd.parentIdx);
    body.u16(0);
    for (let i = 0; i < 3; i++) body.f32(nd.pos[i]);
    for (let i = 0; i < 4; i++) body.f32(nd.rot[i]);
    for (let i = 0; i < 3; i++) body.f32(nd.scale[i]);
  }

  const rawBody = body.finish();
  const gzBody = zlib.gzipSync(rawBody, { level: 9 });

  const texBlobOf = (t) => t.blob || t.bytes;
  // Outer .n3d v1 container
  const out = new BinWriter(16 + gzBody.length + textures.length * 20 + textures.reduce((s, t) => s + texBlobOf(t).length, 0));
  out.u32(0x3144334e); // "N3D1"
  const flags = 1 | (skins.length ? 2 : 0) | (animations.length ? 4 : 0) | (explicitSkinIdx ? 8 : 0);
  out.u32(flags);
  out.u32(gzBody.length);
  out.u32(textures.length);
  out.bytes(gzBody);

  // Texture table (20 bytes/entry): flags bit0=yuv444, bit1=hasAlpha
  let blobOffset = 16 + gzBody.length + textures.length * 20;
  for (const t of textures) {
    const bl = texBlobOf(t);
    const tFlags = t.flags !== undefined ? t.flags : ((t.yuv === '444' ? 1 : 0) | (t.hasAlpha ? 2 : 0));
    out.u16(t.width);
    out.u16(t.height);
    out.u8(t.codec);
    out.u8(t.usage);
    out.u16(tFlags);
    out.u32(blobOffset);
    out.u32(bl.length);
    out.u32(0);
    blobOffset += bl.length;
  }
  for (const t of textures) out.bytes(texBlobOf(t));

  const finalBuf = out.finish();
  const totalTris = compiledMeshes.reduce((s, m) => s + m.triCount, 0);
  const texBytes = textures.reduce((s, t) => s + texBlobOf(t).length, 0);

  return {
    buffer: finalBuf,
    report: {
      total_bytes: finalBuf.length,
      total_kb: +(finalBuf.length / 1024).toFixed(2),
      body_raw_kb: +(rawBody.length / 1024).toFixed(2),
      body_gzip_kb: +(gzBody.length / 1024).toFixed(2),
      textures_kb: +(texBytes / 1024).toFixed(2),
      geom_bytes_per_tri: +(gzBody.length / Math.max(1, totalTris)).toFixed(2),
      meshes: compiledMeshes.map((m) => ({
        name: m.name,
        tris: m.triCount,
        lodTris: m.lodTriCounts,
        clusters: m.clusters.length,
        physVerts: m.physCount,
        corners: m.cornerCount,
        predictor: m.predictor === 1 ? 'parallelogram' : '1d-delta',
        skinned: m.isSkinned,
        fidelity: m.fidelity,
      })),
      textures: textures.map((t, i) => ({
        id: i,
        size: `${t.width}x${t.height}`,
        codec: ['avif', 'webp', 'png'][t.codec],
        usage: ['albedo', 'normalXY', 'orm'][t.usage],
        yuv: t.yuv || ((t.flags & 1) ? '444' : '420'),
        kb: +(texBlobOf(t).length / 1024).toFixed(2),
        psnr_db: t.psnr ?? null,
      })),
      warnings,
    },
  };
}

export function convertFile(inputPath, outputPath, options = {}) {
  const ext = path.extname(inputPath).toLowerCase();
  const inputBytes = fs.statSync(inputPath).size;
  if (options.quantBits !== undefined && (!Number.isInteger(options.quantBits) || options.quantBits < 8 || options.quantBits > 14)) {
    throw new RangeError(`Invalid --q ${options.quantBits}: must be an integer between 8 and 14.`);
  }
  let scene;
  if (ext === '.glb' || ext === '.gltf') scene = parseGLTF(inputPath, options);
  else if (ext === '.obj') scene = parseOBJ(inputPath, options);
  else throw new Error(`Unsupported 3D model format: ${ext} (supported: .glb, .gltf, .obj)`);

  const { buffer, report } = packN3D(scene, options);
  fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true });
  fs.writeFileSync(outputPath, buffer);
  report.input_kb = +(inputBytes / 1024).toFixed(2);
  report.compression_ratio = +(inputBytes / Math.max(1, buffer.length)).toFixed(2);
  return report;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  if (args.length < 1 || args.includes('--help')) {
    console.log('Usage: nano3d-convert <input.glb|gltf|obj> -o <output.n3d> [--tex-size 512] [--q 8..14] [--quality 40] [--audit]');
    process.exit(0);
  }
  const inputPath = args[0];
  let outputPath = inputPath.replace(/\.[^.]+$/, '.n3d');
  const options = { texSize: 512, quantBits: 12, auditPsnr: false };
  for (let i = 1; i < args.length; i++) {
    if (args[i] === '-o' && args[i + 1]) outputPath = args[++i];
    else if (args[i] === '--tex-size' && args[i + 1]) options.texSize = Number(args[++i]);
    else if (args[i] === '--q' && args[i + 1]) options.quantBits = Number(args[++i]);
    else if (args[i] === '--quality' && args[i + 1]) options.quality = Number(args[++i]);
    else if (args[i] === '--no-lod') options.lods = false;
    else if (args[i] === '--audit') options.auditPsnr = true;
  }
  const t0 = performance.now();
  const report = convertFile(inputPath, outputPath, options);
  const dt = (performance.now() - t0).toFixed(0);
  console.log(`Converted ${path.basename(inputPath)} -> ${path.basename(outputPath)} in ${dt} ms`);
  console.log(`  Size: ${report.input_kb} KB -> ${report.total_kb} KB (${report.compression_ratio}x smaller) | Geom: ${report.geom_bytes_per_tri} B/tri | Tex: ${report.textures_kb} KB`);
  for (const m of report.meshes) {
    console.log(`  Mesh "${m.name}": ${m.tris} tris, ${m.clusters} clusters, pred=${m.predictor}, Haus=${m.fidelity.hausdorff_pct_diag}%, P99_Nrm=${m.fidelity.p99_normal_deg}deg, Cracks=${m.fidelity.max_seam_crack_pct_diag}%`);
  }
}
