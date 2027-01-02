/**
 * Cross-platform Chrome / Chromium locator and WebGPU launch flags for macOS, Linux (CI SwiftShader), and Windows.
 */
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';

export function findChrome() {
  if (process.env.CHROME_PATH && fs.existsSync(process.env.CHROME_PATH)) {
    return process.env.CHROME_PATH;
  }

  const candidates = process.platform === 'darwin'
    ? [
        '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
        '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary',
        '/Applications/Chromium.app/Contents/MacOS/Chromium',
      ]
    : process.platform === 'win32'
      ? [
          'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
          'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
        ]
      : [
          '/usr/bin/google-chrome',
          '/usr/bin/google-chrome-stable',
          '/usr/bin/chromium',
          '/usr/bin/chromium-browser',
        ];

  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }

  for (const bin of ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser']) {
    try {
      const resolved = execFileSync(process.platform === 'win32' ? 'where' : 'which', [bin], { encoding: 'utf8', stdio: ['pipe', 'pipe', 'ignore'] }).trim().split(/\r?\n/)[0];
      if (resolved && fs.existsSync(resolved)) return resolved;
    } catch {}
  }

  return null;
}

export function getChromeWebGPUArgs(userDataDir, url, windowSize = '1280,820') {
  const args = [
    '--headless=new',
    '--no-first-run',
    '--no-default-browser-check',
    `--user-data-dir=${userDataDir}`,
    '--remote-debugging-port=0',
    `--window-size=${windowSize}`,
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
  ];

  if (process.platform === 'darwin') {
    args.push('--use-gl=angle', '--use-angle=metal', '--enable-features=Vulkan,WebGPU');
  } else if (process.platform === 'linux') {
    args.push('--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage', '--disable-gpu-sandbox', '--enable-features=Vulkan');
    if (process.env.NANO3D_HW_GPU !== '1') {
      args.push(
        '--use-gl=angle',
        '--use-angle=swiftshader',
        '--use-vulkan=swiftshader',
        '--enable-unsafe-swiftshader',
        '--disable-vulkan-surface',
        '--disable-dawn-features=disallow_unsafe_apis,adapter_blocklist',
      );
    }
  } else {
    args.push('--enable-features=Vulkan,WebGPU');
  }

  args.push(url);
  return args;
}
