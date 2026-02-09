const CACHE = 'sidecar-v3';
const PRECACHE = [
  'index.html',
  'manifest.json',
  'icon.svg',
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
  const url = new URL(e.request.url);

  // Only cache same-origin requests — let CDN resources (wllama, webtorrent) pass through
  if (url.origin !== self.location.origin) return;

  // Don't cache API routes
  if (url.pathname.startsWith('/api/') || url.pathname.startsWith('/v1/')) return;

  // Network-first for local assets, fall back to cache when offline
  e.respondWith(
    fetch(e.request).then(resp => {
      const clone = resp.clone();
      caches.open(CACHE).then(c => c.put(e.request, clone));
      return resp;
    }).catch(() => caches.match(e.request))
  );
});
