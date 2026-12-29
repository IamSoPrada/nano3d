/**
 * Production PBR Texture Optimizer & Browser-Native AVIF Encoder for Nano3D (.n3d v1).
 *
 * - Normalizes textures into clean power-of-2 WebGPU texture_2d_array dimensions (e.g. 512x512).
 * - Automatically detects sharp chroma decals/UI vs smooth materials -> picks YUV 4:4:4 vs 4:2:0.
 * - Normal maps: zeroes out redundant Z channel (B=128) for higher AVIF compression; WGSL reconstructs exact N_z.
 * - ORM packing: merges glTF Occlusion (R) + Roughness (G) + Metallic (B) into one single texture.
 * - Uses system `avifenc` (libavif/aom) with optional PSNR verification via `ffmpeg`, falling back to `cwebp` or PNG.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

function findBin(name) {
  for (const dir of ['/opt/homebrew/bin', '/usr/local/bin', '/usr/bin']) {
    const p = path.join(dir, name);
    if (fs.existsSync(p)) return p;
  }
  try {
    return execFileSync('which', [name], { encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
}

const AVIFENC = findBin('avifenc');
const AVIFDEC = findBin('avifdec');
const FFMPEG = findBin('ffmpeg');
const CWEBP = findBin('cwebp');

function decodeImageToRawRGBA(imageBytes, targetSize) {
  if (!FFMPEG) throw new Error('ffmpeg is required by nano3d-convert to decode/resize source textures');
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'n3d-tex-'));
  try {
    const inFile = path.join(tmpDir, 'in.bin');
    fs.writeFileSync(inFile, imageBytes);
    const vf = targetSize ? `scale=${targetSize}:${targetSize}:flags=lanczos` : 'null';
    const raw = execFileSync(FFMPEG, [
      '-v', 'error', '-i', inFile,
      '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-',
    ], { maxBuffer: 64 * 1024 * 1024 });

    let w = targetSize, h = targetSize;
    if (!targetSize) {
      const side = Math.round(Math.sqrt(raw.length / 4));
      w = side; h = side;
    }
    return { rgba: new Uint8Array(raw), width: w, height: h };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function encodeRawRGBAToPNG(rgba, width, height, outPngPath, keepAlpha = false) {
  execFileSync(FFMPEG, [
    '-v', 'error', '-y',
    '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${width}x${height}`, '-i', '-',
    '-pix_fmt', keepAlpha ? 'rgba' : 'rgb24', outPngPath,
  ], { input: Buffer.from(rgba) });
}

function computeChromaEdgeScore(rgba, width, height) {
  // Detect crisp colored decals/text (high chroma gradient) -> triggers YUV 4:4:4 instead of 4:2:0!
  let highGrad = 0;
  let total = 0;
  for (let y = 0; y < height - 1; y += 2) {
    for (let x = 0; x < width - 1; x += 2) {
      const i = (y * width + x) * 4;
      const j = (y * width + x + 1) * 4;
      const co1 = rgba[i] - rgba[i + 2];
      const co2 = rgba[j] - rgba[j + 2];
      const cg1 = rgba[i + 1] - ((rgba[i] + rgba[i + 2]) >> 1);
      const cg2 = rgba[j + 1] - ((rgba[j] + rgba[j + 2]) >> 1);
      if (Math.abs(co1 - co2) > 42 || Math.abs(cg1 - cg2) > 42) highGrad++;
      total++;
    }
  }
  return highGrad / Math.max(1, total);
}

function computePSNR(refRgba, decRgba, channels = 3) {
  const pixels = Math.min(refRgba.length, decRgba.length) / 4;
  let sse = 0;
  for (let p = 0; p < pixels; p++) {
    const o = p * 4;
    for (let c = 0; c < channels; c++) {
      const d = refRgba[o + c] - decRgba[o + c];
      sse += d * d;
    }
  }
  const mse = sse / Math.max(1, pixels * channels);
  if (mse < 1e-6) return 99.0;
  return +(10 * Math.log10((255 * 255) / mse)).toFixed(2);
}

/**
 * Encodes an RGBA texture buffer into AVIF (codec=0), WebP (codec=1), or PNG (codec=2).
 * usage: 0 = Albedo (sRGB), 1 = NormalXY (B=128 constant), 2 = ORM (linear).
 */
export function encodePBRTexture(rgba, width, height, usage, options = {}) {
  const preserveAlpha = !!options.preserveAlpha && usage === 0;
  const prep = new Uint8Array(rgba.length);
  if (usage === 1) {
    // Normal map: pack exact X,Y and set B=128 constant (WGSL computes Nz = sqrt(1 - x^2 - y^2))
    for (let i = 0; i < rgba.length; i += 4) {
      prep[i] = rgba[i];
      prep[i + 1] = rgba[i + 1];
      prep[i + 2] = 128;
      prep[i + 3] = 255;
    }
  } else {
    prep.set(rgba);
    if (!preserveAlpha) {
      for (let i = 3; i < prep.length; i += 4) prep[i] = 255;
    }
  }

  // Decide YUV subsampling: Normal/ORM/Alpha always 4:4:4; Albedo 4:4:4 when sharp colored decals detected
  const chromaScore = usage === 0 ? computeChromaEdgeScore(prep, width, height) : 1.0;
  let yuv = (usage !== 0 || preserveAlpha || chromaScore > 0.008) ? '444' : '420';
  const quality = options.quality ?? (usage === 0 ? (yuv === '444' ? 44 : 40) : usage === 1 ? 46 : 48);
  const speed = options.speed ?? 6;
  const auditPsnr = !!options.auditPsnr;

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'n3d-enc-'));
  try {
    const pngPath = path.join(tmpDir, 'src.png');
    encodeRawRGBAToPNG(prep, width, height, pngPath, preserveAlpha);

    let blob = null;
    let codec = 2; // PNG fallback
    let psnr = 99.0;

    if (AVIFENC) {
      const avifPath = path.join(tmpDir, 'out.avif');
      let q = quality;
      for (let attempt = 0; attempt < (auditPsnr ? 4 : 1); attempt++) {
        const avifArgs = [
          '-s', String(speed),
          '-q', String(q),
          '--yuv', yuv,
          '--ignore-exif', '--ignore-xmp',
        ];
        if (preserveAlpha) avifArgs.push('--qalpha', String(Math.min(80, q + 18)));
        avifArgs.push(pngPath, avifPath);
        execFileSync(AVIFENC, avifArgs, { stdio: 'ignore' });
        blob = fs.readFileSync(avifPath);
        codec = 0;
        if (auditPsnr && FFMPEG) {
          let dec;
          if (AVIFDEC) {
            const decPng = path.join(tmpDir, 'dec.png');
            execFileSync(AVIFDEC, ['--ignore-icc', avifPath, decPng], { stdio: 'ignore' });
            dec = decodeImageToRawRGBA(fs.readFileSync(decPng), width).rgba;
          } else {
            dec = decodeImageToRawRGBA(blob, width).rgba;
          }
          psnr = computePSNR(prep, dec, usage === 1 ? 2 : (preserveAlpha ? 4 : 3));
          if (psnr >= 31.0 || (yuv === '444' && q >= 72)) break;
          if (yuv === '420' && psnr < 31.0) {
            yuv = '444';
            q = Math.max(q, 44);
          } else {
            q = Math.min(72, q + 12);
          }
        }
      }
    } else if (CWEBP) {
      const webpPath = path.join(tmpDir, 'out.webp');
      execFileSync(CWEBP, ['-q', '78', '-quiet', pngPath, '-o', webpPath]);
      blob = fs.readFileSync(webpPath);
      codec = 1;
      if (auditPsnr && FFMPEG) {
        const dec = decodeImageToRawRGBA(blob, width).rgba;
        psnr = computePSNR(prep, dec, usage === 1 ? 2 : (preserveAlpha ? 4 : 3));
      }
    } else {
      blob = fs.readFileSync(pngPath);
      codec = 2;
    }

    return { width, height, codec, usage, yuv, hasAlpha: preserveAlpha, blob, psnr };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

/**
 * Optimizes and deduplicates all PBR textures referenced by scene materials.
 */
export function compileSceneTextures(scene, options = {}) {
  const targetSize = options.texSize ?? 512;
  const decodedCache = new Map();
  const getDecoded = (imgIdx) => {
    if (imgIdx < 0 || !scene.images[imgIdx]?.bytes) return null;
    if (!decodedCache.has(imgIdx)) {
      decodedCache.set(imgIdx, decodeImageToRawRGBA(scene.images[imgIdx].bytes, targetSize));
    }
    return decodedCache.get(imgIdx);
  };

  const textures = []; // { width, height, codec, usage, yuv, blob, psnr }
  const dedup = new Map();

  const addTex = (key, rgba, width, height, usage, preserveAlpha = false) => {
    if (dedup.has(key)) return dedup.get(key);
    const enc = encodePBRTexture(rgba, width, height, usage, { ...options, preserveAlpha });
    const id = textures.length;
    textures.push(enc);
    dedup.set(key, id);
    return id;
  };

  const compiledMaterials = scene.materials.map((m) => {
    let albedoTex = -1, normalTex = -1, ormTex = -1, emissiveTex = -1;
    const needsAlpha = m.alphaMode === 1 || m.alphaMode === 2;

    if (m.albedoImg >= 0) {
      const d = getDecoded(m.albedoImg);
      if (d) albedoTex = addTex(`alb_${m.albedoImg}_${needsAlpha ? 'a' : 'o'}`, d.rgba, d.width, d.height, 0, needsAlpha);
    }
    if (m.normalImg >= 0) {
      const d = getDecoded(m.normalImg);
      if (d) normalTex = addTex(`nrm_${m.normalImg}`, d.rgba, d.width, d.height, 1);
    }
    if ((m.emissiveImg ?? -1) >= 0) {
      const d = getDecoded(m.emissiveImg);
      if (d) emissiveTex = addTex(`em_${m.emissiveImg}`, d.rgba, d.width, d.height, 0, false);
    }
    if (m.mrImg >= 0 || m.occImg >= 0) {
      const occStr = m.occStrength ?? 1.0;
      const key = `orm_${m.occImg}_${occStr.toFixed(3)}_${m.mrImg}`;
      if (dedup.has(key)) {
        ormTex = dedup.get(key);
      } else {
        const mr = getDecoded(m.mrImg);
        const occ = getDecoded(m.occImg);
        const ref = mr || occ;
        if (ref) {
          const merged = new Uint8Array(ref.width * ref.height * 4);
          for (let i = 0; i < merged.length; i += 4) {
            // glTF 2.0 spec: R channel of metallicRoughnessTexture MUST be ignored when occlusionTexture is absent!
            const rawOcc = occ ? occ.rgba[i] : 255;
            merged[i] = occStr >= 0.999 ? rawOcc : Math.round(255 * (1 - occStr) + rawOcc * occStr); // R: Occlusion
            merged[i + 1] = mr ? mr.rgba[i + 1] : 255;                                               // G: Roughness
            merged[i + 2] = mr ? mr.rgba[i + 2] : 0;                                                 // B: Metallic
            merged[i + 3] = 255;
          }
          ormTex = addTex(key, merged, ref.width, ref.height, 2);
        }
      }
    }

    return {
      name: m.name,
      baseColor: m.baseColor,
      emissive: m.emissive,
      metallic: m.metallic,
      roughness: m.roughness,
      normalScale: m.normalScale,
      alphaCutoff: m.alphaCutoff,
      alphaMode: m.alphaMode,
      doubleSided: m.doubleSided,
      albedoTex,
      normalTex,
      ormTex,
      emissiveTex,
    };
  });

  return { textures, materials: compiledMaterials };
}
