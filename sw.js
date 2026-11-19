const CACHE = 'sidecar-v10';

// Everything the app needs to start and run inference offline. The WebTorrent
// URL must match the one index.html imports.
const PRECACHE = [
  'index.html',
  'manifest.json',
  'icon.svg',
  'lib/beacon.js',
  'lib/capacity.js',
  'lib/chunk-stores.js',
  'lib/credits.js',
  'lib/html.js',
  'lib/identity.js',
  'lib/infer-queue.js',
  'lib/model-file-worker.js',
  'lib/model-swarm.js',
  'lib/model-torrent.js',
  'lib/network.js',
  'lib/peer-wire.js',
  'lib/protocol.js',
  'lib/sha1.js',
  'lib/suggested-models.js',
  'vendor/wllama/index.js',
  'vendor/wllama/wasm/wllama.wasm',
  'https://cdn.jsdelivr.net/npm/webtorrent@3.0.21/dist/webtorrent.min.js',
];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(PRECACHE)));
  self.skipWaiting();
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', e => {
  // The Cache API only stores GET responses
  if (e.request.method !== 'GET') return;

  const url = new URL(e.request.url);
  const sameOrigin = url.origin === self.location.origin;
  if (!sameOrigin && !PRECACHE.includes(e.request.url)) return;
  if (sameOrigin && (url.pathname.startsWith('/api/') || url.pathname.startsWith('/v1/'))) return;

  // Network-first, falling back to the cache when offline
  e.respondWith(
    fetch(e.request).then(resp => {
      if (resp.ok) {
        const clone = resp.clone();
        caches.open(CACHE).then(c => c.put(e.request, clone));
      }
      return resp;
    }).catch(async networkError => (await caches.match(e.request)) ?? Promise.reject(networkError))
  );
});
