import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

/**
 * True when the module at `metaUrl` is the script Node was started with.
 * Both sides are resolved through symlinks: npm and npx start commands via `node_modules/.bin/<name>`.
 */
export function isMain(metaUrl) {
  try {
    return !!process.argv[1] && fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(metaUrl));
  } catch {
    return false;
  }
}
