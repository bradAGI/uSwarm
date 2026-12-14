// Hugging Face as a BEP-19 HTTP web-seed beside BitTorrent peers: the web-seed URL of a torrent,
// and the localhost 302 redirector that strips a multi-file torrent's root folder from Range
// requests before sending them to the Hub.
import { createServer } from 'node:http';

import { HUB_URL } from '../../models/hf-hub.js';
import { isRepoId } from '../../models/hf-snapshot.js';
import { HEX_40 } from './magnet-links.js';

function encodePathSegments(relPath) {
  return String(relPath || '')
    .replace(/\\/g, '/')
    .split('/')
    .filter(Boolean)
    .map(seg => encodeURIComponent(seg))
    .join('/');
}

// Computes the direct Hugging Face HTTP web-seed URL (BEP-19) for a BitTorrent torrent.
// - Single-file torrents: points straight to `<hubUrl>/<repo>/resolve/<rev>/<file>` (no proxy).
// - Multi-file torrents with a leading `<torrent.name>/` folder: routes through our localhost 302
//   redirector that strips `<torrent.name>/` and redirects HTTP Range requests straight to HF CDN.
export function hfWebSeedUrl({ hubUrl = HUB_URL, repo, revision = 'main', files = [], torrentName = '', proxyOrigin = null }) {
  if (!repo || !isRepoId(repo)) return null;
  const base = String(hubUrl || HUB_URL).replace(/\/$/, '');
  const rev = revision && HEX_40.test(revision) ? revision.toLowerCase() : 'main';
  if (files.length === 1) {
    const rel = String(files[0].path || files[0].name || '').replace(/\\/g, '/');
    const stripped = torrentName && rel.startsWith(`${torrentName}/`) ? rel.slice(torrentName.length + 1) : rel;
    return `${base}/${repo}/resolve/${encodeURIComponent(rev)}/${encodePathSegments(stripped)}`;
  }
  const hasRootPrefix = Boolean(
    torrentName
    && files.length > 0
    && files.every(f => String(f.path || '').replace(/\\/g, '/').startsWith(`${torrentName}/`))
  );
  if (!hasRootPrefix) {
    return `${base}/${repo}/resolve/${encodeURIComponent(rev)}/`;
  }
  if (!proxyOrigin) return null;
  const [owner, name] = repo.split('/');
  return `${proxyOrigin}/hf/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/${encodeURIComponent(rev)}/strip/${encodeURIComponent(torrentName)}/`;
}

export class WebSeedProxy {
  #hubUrl;
  #server = null;
  #origin = null;

  constructor({ hubUrl }) {
    this.#hubUrl = hubUrl;
  }

  async ensure() {
    if (this.#origin) return this.#origin;
    const hub = this.#hubUrl;
    const server = createServer((req, res) => {
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405).end();
        return;
      }
      // Route: /hf/<owner>/<name>/<rev>/strip/<prefix>/<filePath...>
      const rawPath = (req.url || '').split('?')[0];
      const parts = rawPath.split('/').filter(Boolean);
      if (parts.length < 7 || parts[0] !== 'hf' || parts[4] !== 'strip') {
        res.writeHead(404).end();
        return;
      }
      const owner = decodeURIComponent(parts[1]);
      const name = decodeURIComponent(parts[2]);
      const rev = decodeURIComponent(parts[3]);
      const stripPrefix = decodeURIComponent(parts[5]);
      const repo = `${owner}/${name}`;
      if (!isRepoId(repo) || (rev !== 'main' && !HEX_40.test(rev))) {
        res.writeHead(400).end();
        return;
      }
      let fileParts = parts.slice(6).map(p => decodeURIComponent(p));
      if (fileParts[0] === stripPrefix) fileParts = fileParts.slice(1);
      if (!fileParts.length || fileParts.some(p => p === '.' || p === '..' || p.includes('\\'))) {
        res.writeHead(400).end();
        return;
      }
      const location = `${hub}/${repo}/resolve/${encodeURIComponent(rev)}/${fileParts.map(encodeURIComponent).join('/')}`;
      res.writeHead(302, { Location: location, 'Cache-Control': 'no-store' });
      res.end();
    });
    await new Promise(/** @param {(value?: void) => void} resolvePromise */ (resolvePromise, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', () => {
        server.off('error', reject);
        resolvePromise();
      });
    });
    server.unref?.();
    this.#server = server;
    const { port } = server.address();
    this.#origin = `http://127.0.0.1:${port}`;
    return this.#origin;
  }

  async close() {
    if (this.#server) {
      const srv = this.#server;
      this.#server = null;
      this.#origin = null;
      await new Promise(/** @param {(value?: void) => void} resolvePromise */ resolvePromise => srv.close(() => resolvePromise()));
    }
  }
}
