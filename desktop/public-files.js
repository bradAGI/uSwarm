// Which files of the project the desktop window may load. This mirrors the
// allowlist in serve.py: the page gets the app and nothing else on disk.
import path from 'node:path';

export const PUBLIC_FILES = ['index.html', 'manifest.json', 'icon.svg', 'sw.js', 'sidecar.png'];
export const PUBLIC_DIRS = ['lib/', 'vendor/'];

// The file under `root` that `url` names, or null when it is not public.
export function resolvePublicFile(root, url) {
  const requested = path.posix.normalize(decodeURIComponent(new URL(url).pathname)).replace(/^\/+/, '') || 'index.html';
  const isPublic = PUBLIC_FILES.includes(requested)
    || (PUBLIC_DIRS.some(dir => requested.startsWith(dir)) && !requested.endsWith('/'));
  return isPublic ? path.join(root, requested) : null;
}
