#!/usr/bin/env node
/**
 * Zero-dependency HTTP dev server for Nano3D playground & benchmark.
 * Serves ES modules, .n3d, .glb, .avif, .woff2, and node_modules/three cleanly.
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { isMain } from '../src/converter/cli-entry.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PORT = Number(process.env.PORT || 4173);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.n3d': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.obj': 'text/plain; charset=utf-8',
  '.avif': 'image/avif',
  '.webp': 'image/webp',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
  '.svg': 'image/svg+xml',
  '.wgsl': 'text/plain; charset=utf-8',
  '.ogg': 'audio/ogg',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
};

export function startServer(port = PORT, opts = {}) {
  const defaultRoute = opts.defaultRoute || '/demo/index.html';
  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/') {
      res.writeHead(302, { Location: defaultRoute });
      res.end();
      return;
    }
    if (urlPath === '/demo' || urlPath === '/demo/') {
      res.writeHead(302, { Location: '/demo/index.html' });
      res.end();
      return;
    }
    if (urlPath === '/racing' || urlPath === '/racing/') {
      res.writeHead(302, { Location: '/examples/open-world-racing/index.html' });
      res.end();
      return;
    }
    const rel = path.normalize(urlPath).replace(/^(\.\.[/\\])+/, '');
    const full = path.join(ROOT, rel);

    if (!full.startsWith(ROOT) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end(`Not found: ${urlPath}`);
      return;
    }

    const ext = path.extname(full).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME[ext] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    });
    fs.createReadStream(full).pipe(res);
  });

  return new Promise((resolve) => {
    server.listen(port, '127.0.0.1', () => {
      resolve(server);
    });
  });
}

if (isMain(import.meta.url)) {
  const racingMode = process.argv.includes('--racing');
  const defaultRoute = racingMode ? '/examples/open-world-racing/index.html' : '/demo/index.html';
  const server = await startServer(PORT, { defaultRoute });
  console.log(`Nano3D Dev Server running at http://127.0.0.1:${PORT}/ (${racingMode ? 'Nano Horizon Open-World Racing' : 'Benchmark Demo'})`);
  console.log(`  Benchmark Demo:    http://127.0.0.1:${PORT}/demo`);
  console.log(`  Open-World Racing: http://127.0.0.1:${PORT}/racing`);
  process.on('SIGINT', () => { server.close(); process.exit(0); });
}
