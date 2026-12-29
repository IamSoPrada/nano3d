#!/usr/bin/env node
/**
 * Production bundler for Nano3D Core + Modern Game Pack using esbuild + WGSL squeezer.
 * Produces:
 *   - dist/nano3d.min.js         (Core micro-kernel, strict <=22 KB gzip / <=20 KB brotli, 0 B WASM)
 *   - dist/nano3d-modern.min.js  (Core + CSM + OIT Transparent + 100k GPU Particles + PostFX + Physics + Audio)
 *   - dist/bundle-stats.json     (Exact measured sizes vs installed Three.js WebGL & WebGPU!)
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST_DIR = path.join(ROOT, 'dist');

function squeezeWgslStr(body) {
  return body
    .replace(/\/\/[^\n]*/g, '')
    .replace(/\/\*[\s\S]*?\*\//g, '')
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
            .map(([k, v]) => `export const ${k}=${JSON.stringify(squeezeWgslStr(v))};`)
            .join('\n');
          return { contents: out, loader: 'js' };
        }
        let code = fs.readFileSync(args.path, 'utf8');
        if (!code.includes('/* wgsl */')) return null;
        code = code.replace(/\/\* wgsl \*\/\s*`([\s\S]*?)`/g, (_, b) => '`' + squeezeWgslStr(b) + '`');
        return { contents: code, loader: 'js' };
      });
    },
  };
}

async function bundleFile(entryPoint, outFile = null) {
  const res = await esbuild.build({
    entryPoints: [entryPoint],
    bundle: true,
    format: 'esm',
    target: 'es2022',
    minify: true,
    mangleProps: /^_/,
    reserveProps: /^_(bg|meshInfos|pMipGen|lightsDirty|emittersDirty|writeParams|makePanner|buffers)$/,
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
  const modern = await bundleFile(path.join(ROOT, 'src', 'modules', 'index.js'), path.join(DIST_DIR, 'nano3d-modern.min.js'));
  const inspector = await bundleFile(path.join(ROOT, 'src', 'modules', 'inspector.js'), path.join(DIST_DIR, 'nano3d-inspector.min.js'));

  // Measure individual standalone module sizes (pure incremental cost)
  const moduleSizes = {};
  for (const mod of ['csm.js', 'transparent.js', 'particles.js', 'postfx.js', 'physics.js', 'audio.js', 'gpu-compress.js', 'impostor.js', 'gi.js', 'quality.js', 'inspector.js']) {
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
    under_20kb_brotli: core.brotli_bytes <= 20 * 1024,
    under_22kb_gzip: core.gzip_bytes <= 22 * 1024,
    modern_pack: modern,
    inspector_devtools: inspector,
    modules_kb: moduleSizes,
    threejs_measured: threeStats,
  };

  fs.writeFileSync(path.join(DIST_DIR, 'bundle-stats.json'), JSON.stringify(stats, null, 2));
  return stats;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const stats = await buildBundle();
  console.log('Nano3D Core + Modern Game Pack Built:', JSON.stringify(stats, null, 2));
  if (!stats.under_22kb_gzip || !stats.under_20kb_brotli) {
    console.error(`FAIL: Core size ${stats.gzip_kb} KB gz / ${stats.brotli_kb} KB br exceeded ceiling!`);
    process.exit(1);
  }
}
