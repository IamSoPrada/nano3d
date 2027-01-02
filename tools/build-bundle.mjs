#!/usr/bin/env node
/**
 * Production bundler for Nano3D Core + Modern Game Pack using esbuild + safe WGSL identifier & whitespace minifier.
 * Produces:
 *   - dist/nano3d.min.js         (Core micro-kernel, 0 B WASM)
 *   - dist/nano3d-modern.min.js  (Core + all 10 runtime Modern Pack modules)
 *   - dist/bundle-stats.json     (Exact measured sizes vs installed Three.js WebGL & WebGPU)
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';
import { isMain } from '../src/converter/cli-entry.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST_DIR = path.join(ROOT, 'dist');

/** KB gzip. Above this size the build and the tests print a warning. Nothing fails. */
export const SIZE_WARN_KB = { core: 32, modern: 94 };

/** Returns one message per bundle that is above its warning size. */
export function sizeWarnings(sizes, limits = SIZE_WARN_KB) {
  return Object.entries(limits)
    .map(([name, limit]) => ({ name, limit, kb: sizes[name].gzip_bytes / 1024 }))
    .filter(({ kb, limit }) => kb > limit)
    .map(({ name, limit, kb }) => `${name} bundle is ${kb.toFixed(2)} KB gzip, above its warning size of ${limit} KB`);
}

const WGSL_RESERVED = new Set([
  'struct', 'fn', 'var', 'let', 'const', 'return', 'if', 'else', 'for', 'while', 'loop', 'break', 'continue',
  'switch', 'case', 'default', 'discard', 'true', 'false', 'enable', 'requires', 'override', 'alias', 'active', 'filter', 'target', 'meta',
  'bool', 'i32', 'u32', 'f32', 'f16', 'vec2f', 'vec3f', 'vec4f', 'vec2h', 'vec3h', 'vec4h', 'vec2u', 'vec3u', 'vec4u', 'vec2i', 'vec3i', 'vec4i',
  'vec2', 'vec3', 'vec4', 'mat2x2f', 'mat3x3f', 'mat4x4f', 'mat2x2h', 'mat3x3h', 'mat4x4h', 'mat2x2', 'mat3x3', 'mat4x4', 'array', 'atomic', 'ptr',
  'sampler', 'sampler_comparison', 'texture_2d', 'texture_2d_array', 'texture_3d', 'texture_depth_2d', 'texture_depth_2d_array',
  'texture_storage_2d', 'texture_storage_3d', 'texture_cube', 'texture_cube_array', 'uniform', 'storage', 'workgroup', 'private', 'function',
  'read', 'write', 'read_write', 'r32float', 'r32uint', 'r8unorm', 'rg16float', 'rgba8unorm', 'rgba16float', 'bgra8unorm', 'rg11b10ufloat', 'depth16unorm',
  'group', 'binding', 'compute', 'workgroup_size', 'vertex', 'fragment', 'builtin', 'location', 'interpolate', 'subgroups',
  'position', 'global_invocation_id', 'local_invocation_id', 'local_invocation_index', 'workgroup_id', 'num_workgroups', 'subgroup_invocation_id', 'subgroup_size',
  'vertex_index', 'instance_index', 'front_facing', 'frag_depth', 'sample_index', 'sample_mask', 'flat', 'linear', 'perspective',
  'abs', 'acos', 'acosh', 'all', 'any', 'asin', 'asinh', 'atan', 'atan2', 'atanh', 'atomicAdd', 'atomicAnd',
  'atomicCompareExchangeWeak', 'atomicExchange', 'atomicLoad', 'atomicMax', 'atomicMin', 'atomicOr', 'atomicStore', 'atomicSub', 'atomicXor',
  'bitcast', 'ceil', 'clamp', 'cos', 'cosh', 'countLeadingZeros', 'countOneBits', 'countTrailingZeros', 'cross',
  'degrees', 'determinant', 'distance', 'dot', 'dpdx', 'dpdxCoarse', 'dpdxFine', 'dpdy', 'dpdyCoarse', 'dpdyFine',
  'exp', 'exp2', 'extractBits', 'faceForward', 'firstLeadingBit', 'firstTrailingBit', 'floor', 'fma', 'fract',
  'frexp', 'fwidth', 'insertBits', 'inverseSqrt', 'ldexp', 'length', 'log', 'log2', 'max', 'min', 'mix', 'modf',
  'normalize', 'pack2x16float', 'pack4x8snorm', 'pack4x8unorm', 'pow', 'quantizeToF16', 'radians', 'reflect', 'refract',
  'reverseBits', 'round', 'saturate', 'select', 'sign', 'sin', 'sinh', 'smoothstep', 'sqrt', 'step', 'storageBarrier',
  'subgroupAdd', 'subgroupAll', 'subgroupAny', 'subgroupBallot', 'subgroupBroadcastFirst', 'subgroupExclusiveAdd', 'subgroupMax', 'subgroupMin',
  'tan', 'tanh', 'textureDimensions', 'textureGather', 'textureLoad', 'textureNumLayers', 'textureNumLevels',
  'textureSample', 'textureSampleBias', 'textureSampleCompare', 'textureSampleCompareLevel', 'textureSampleGrad',
  'textureSampleLevel', 'textureStore', 'transpose', 'trunc', 'unpack2x16float', 'unpack4x8snorm', 'unpack4x8unorm', 'workgroupBarrier',
]);
const SWIZZLE_RE = /^(?:[xyzw]{1,4}|[rgba]{1,4})$/;

function minifyWgslIdentifiers(src) {
  const clean = src.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
  const entryPoints = new Set();
  for (const m of clean.matchAll(/@(?:compute|vertex|fragment)(?:\s*@\w+(?:\([^)]*\))?)*\s*fn\s+([A-Za-z_]\w*)/g)) {
    entryPoints.add(m[1]);
  }

  const candidates = new Set();
  const addCand = (id) => {
    if (!id || id.length <= 2 || WGSL_RESERVED.has(id) || entryPoints.has(id) || SWIZZLE_RE.test(id)) return;
    candidates.add(id);
  };

  for (const m of clean.matchAll(/\bstruct\s+([A-Za-z_]\w*)\s*\{([^}]*)\}/g)) {
    addCand(m[1]);
    for (const f of m[2].matchAll(/(?:@\w+(?:\([^)]*\))?\s*)*([A-Za-z_]\w*)\s*:/g)) addCand(f[1]);
  }
  for (const m of clean.matchAll(/@binding\([^)]*\)\s*var(?:<[^>]*>)?\s+([A-Za-z_]\w*)/g)) addCand(m[1]);
  for (const m of clean.matchAll(/\bfn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)/g)) {
    if (!entryPoints.has(m[1])) addCand(m[1]);
    for (const p of m[2].matchAll(/(?:@\w+(?:\([^)]*\))?\s*)*([A-Za-z_]\w*)\s*:/g)) addCand(p[1]);
  }
  for (const m of clean.matchAll(/\b(?:let|var|const)(?:<[^>]*>)?\s+([A-Za-z_]\w*)\s*[=:]/g)) addCand(m[1]);

  if (!candidates.size) return clean;

  // Gather all existing tokens in shader so generated short names never collide with any untouched identifier
  const allTokens = new Set();
  const freq = new Map();
  for (const m of clean.matchAll(/\b[A-Za-z_]\w*\b/g)) {
    const tok = m[0];
    if (candidates.has(tok)) freq.set(tok, (freq.get(tok) || 0) + 1);
    else allTokens.add(tok);
  }

  const sorted = [...freq.entries()]
    .sort((a, b) => b[1] * (b[0].length - 1) - a[1] * (a[0].length - 1) || a[0].localeCompare(b[0]))
    .map(([k]) => k);

  // Single-letter (44 safe slots) + <letter><digit> (520 slots) + _<letter><digit>: 0% chance of hitting WGSL reserved words!
  const ALPHA = 'cdefhijklmnopqsutvABCDEFGHIJKLMNOPQRSTUVWXYZ';
  const DIGITS = '0123456789';
  const usedShort = new Set(allTokens);
  let genIdx = 0;
  const nextShort = () => {
    while (true) {
      const n = genIdx++;
      let s;
      if (n < ALPHA.length) s = ALPHA[n];
      else if (n - ALPHA.length < ALPHA.length * DIGITS.length) {
        const k = n - ALPHA.length;
        s = ALPHA[Math.floor(k / DIGITS.length)] + DIGITS[k % DIGITS.length];
      } else {
        const k = n - ALPHA.length - ALPHA.length * DIGITS.length;
        s = '_' + ALPHA[Math.floor(k / DIGITS.length) % ALPHA.length] + DIGITS[k % DIGITS.length];
      }
      if (!WGSL_RESERVED.has(s) && !entryPoints.has(s) && !SWIZZLE_RE.test(s) && !usedShort.has(s)) {
        usedShort.add(s);
        return s;
      }
    }
  };

  const renameMap = new Map();
  for (const id of sorted) renameMap.set(id, nextShort());
  return clean.replace(/\b[A-Za-z_]\w*\b/g, (tok) => renameMap.get(tok) || tok);
}

function squeezeWgslStr(body, minifyIds = true) {
  const base = minifyIds ? minifyWgslIdentifiers(body) : body.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
  return base
    .replace(/\s+/g, ' ')
    .replace(/ ?([{}();,\[\]]) ?/g, '$1')
    .replace(/ ?(->|<<|>>|<=|>=|==|!=|&&|\|\||[=+\-*\/<>!&|^~:]) ?/g, '$1')
    .replace(/0xffffffffu/g, '~0u')
    .replace(/vec([234][fiu])\(0\.0\)/g, 'vec$1()')
    .replace(/vec([234]f)\(1\.0\)/g, 'vec$1(1)')
    .replace(/(?<![a-zA-Z0-9_.])0\.(\d+)/g, '.$1')
    .replace(/(\d+)\.0(?![0-9a-zA-Z_])/g, '$1.')
    .trim();
}

function squeezeWgslPlugin() {
  return {
    name: 'squeeze-wgsl',
    setup(build) {
      build.onLoad({ filter: /\.(js|mjs)$/ }, async (args) => {
        if (!args.path.includes(path.join(ROOT, 'src'))) return null;
        if (args.path.endsWith('shaders.wgsl.js')) {
          const mod = await import(`${args.path}?t=${Date.now()}`);
          const out = Object.entries(mod)
            .map(([k, v]) => `export const ${k}=${JSON.stringify(squeezeWgslStr(v, !k.startsWith('WGSL_')))};`)
            .join('\n');
          return { contents: out, loader: 'js' };
        }
        let code = fs.readFileSync(args.path, 'utf8');
        if (!code.includes('/* wgsl */')) return null;
        const hasInterp = /\/\* wgsl \*\/\s*`[^`]*\$\{/.test(code);
        code = code.replace(/\/\* wgsl \*\/\s*`([\s\S]*?)`/g, (_, b) => '`' + squeezeWgslStr(b, !hasInterp) + '`');
        return { contents: code, loader: 'js' };
      });
    },
  };
}

/** Private names that code outside a bundle reads, so they keep their spelling. */
const SHARED_NAMES = ['bg', 'meshInfos', 'pMipGen', 'lightsDirty', 'emittersDirty', 'writeParams', 'makePanner', 'buffers'];
/** Games read these too. Kept only in the Modern Pack, which games with their own plugins use. */
const GAME_NAMES = ['matCnt', 'matData', 'matDirty', 'matF32', 'frameF32', 'mesh'];

async function bundleFile(entryPoint, outFile = null, keepNames = SHARED_NAMES) {
  const res = await esbuild.build({
    entryPoints: [entryPoint],
    bundle: true,
    format: 'esm',
    target: 'es2022',
    minify: true,
    mangleProps: /^_/,
    reserveProps: new RegExp(`^_(${keepNames.join('|')})$`),
    legalComments: 'none',
    write: !!outFile,
    outfile: outFile || undefined,
    plugins: [squeezeWgslPlugin()],
    external: ['node:zlib'],
  });
  const buf = outFile ? fs.readFileSync(outFile) : res.outputFiles[0].contents;
  const gz = zlib.gzipSync(buf, { level: 9 });
  const br = zlib.brotliCompressSync(buf, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } });
  return {
    minified_bytes: buf.length,
    minified_kb: +(buf.length / 1024).toFixed(2),
    gzip_bytes: gz.length,
    gzip_kb: +(gz.length / 1024).toFixed(2),
    brotli_bytes: br.length,
    brotli_kb: +(br.length / 1024).toFixed(2),
  };
}

export async function buildBundle() {
  fs.mkdirSync(DIST_DIR, { recursive: true });
  const core = await bundleFile(path.join(ROOT, 'src', 'engine', 'index.js'), path.join(DIST_DIR, 'nano3d.min.js'));
  const modern = await bundleFile(path.join(ROOT, 'src', 'modules', 'index.js'), path.join(DIST_DIR, 'nano3d-modern.min.js'), [...SHARED_NAMES, ...GAME_NAMES]);
  const inspector = await bundleFile(path.join(ROOT, 'src', 'modules', 'inspector.js'), path.join(DIST_DIR, 'nano3d-inspector.min.js'));

  // Measure individual standalone module sizes (pure incremental cost)
  const moduleSizes = {};
  for (const mod of ['csm.js', 'transparent.js', 'particles.js', 'postfx.js', 'physics.js', 'audio.js', 'gpu-compress.js', 'impostor.js', 'gi.js', 'quality.js', 'taa.js', 'clustered-lights.js', 'ssr.js', 'volumetrics.js', 'environment.js', 'inspector.js']) {
    const res = await esbuild.build({
      entryPoints: [path.join(ROOT, 'src', 'modules', mod)],
      bundle: false, minify: true, mangleProps: /^_/, legalComments: 'none', write: false,
      plugins: [squeezeWgslPlugin()],
    });
    const b = res.outputFiles[0].contents;
    moduleSizes[mod.replace('.js', '')] = {
      gzip_kb: +(zlib.gzipSync(b, { level: 9 }).length / 1024).toFixed(2),
      brotli_kb: +(zlib.brotliCompressSync(b, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } }).length / 1024).toFixed(2),
    };
  }

  // Measure real installed Three.js (WebGL & WebGPU) + GLTFLoader
  let threeStats = null;
  const threeEntry = path.join(ROOT, 'node_modules', 'three', 'build', 'three.module.js');
  const threeWebgpu = path.join(ROOT, 'node_modules', 'three', 'build', 'three.webgpu.js');
  const gltfLoader = path.join(ROOT, 'node_modules', 'three', 'examples', 'jsm', 'loaders', 'GLTFLoader.js');
  if (fs.existsSync(threeEntry)) {
    const measureThree = async (ep) => {
      const res = await esbuild.build({ entryPoints: [ep], bundle: true, format: 'esm', minify: true, write: false });
      const b = res.outputFiles[0].contents;
      return { min: b.length, gz: zlib.gzipSync(b, { level: 9 }).length };
    };
    const gl = await measureThree(threeEntry);
    const gpu = fs.existsSync(threeWebgpu) ? await measureThree(threeWebgpu) : null;
    let loaderGz = 0;
    if (fs.existsSync(gltfLoader)) {
      const lRes = await esbuild.build({ entryPoints: [gltfLoader], bundle: false, minify: true, write: false });
      loaderGz = zlib.gzipSync(lRes.outputFiles[0].contents, { level: 9 }).length;
    }
    threeStats = {
      three_webgl_min_kb: +(gl.min / 1024).toFixed(2),
      three_webgl_gzip_kb: +(gl.gz / 1024).toFixed(2),
      three_webgl_plus_gltf_gzip_kb: +((gl.gz + loaderGz) / 1024).toFixed(2),
      three_webgpu_min_kb: gpu ? +(gpu.min / 1024).toFixed(2) : null,
      three_webgpu_gzip_kb: gpu ? +(gpu.gz / 1024).toFixed(2) : null,
      three_webgpu_plus_gltf_gzip_kb: gpu ? +((gpu.gz + loaderGz) / 1024).toFixed(2) : null,
      ratio_core_vs_three_webgl_gzip: +(gl.gz / core.gzip_bytes).toFixed(2),
      ratio_core_vs_three_webgpu_plus_gltf_gzip: gpu ? +((gpu.gz + loaderGz) / core.gzip_bytes).toFixed(2) : null,
      ratio_modern_vs_three_webgpu_plus_gltf_gzip: gpu ? +((gpu.gz + loaderGz) / modern.gzip_bytes).toFixed(2) : null,
    };
  }

  const stats = {
    ...core,
    wasm_bytes: 0,
    modern_pack: modern,
    inspector_devtools: inspector,
    modules_kb: moduleSizes,
    threejs_measured: threeStats,
  };

  fs.writeFileSync(path.join(DIST_DIR, 'bundle-stats.json'), JSON.stringify(stats, null, 2));
  return stats;
}

if (isMain(import.meta.url)) {
  const stats = await buildBundle();
  console.log('Nano3D Core + Modern Game Pack Built:', JSON.stringify(stats, null, 2));
  for (const w of sizeWarnings({ core: stats, modern: stats.modern_pack })) console.warn(`WARNING: ${w}`);
}
