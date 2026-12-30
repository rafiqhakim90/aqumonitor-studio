// Lets the page use every CPU core (GitHub Pages cannot send these two headers itself), and keeps the
// large model and libraries after the first visit. build.py replaces the version when they change.
const CACHE = "studio-VERSION";
const LARGE = /\/(vendor|model)\//;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const key of await caches.keys()) if (key.startsWith("studio-") && key !== CACHE) await caches.delete(key);
  await self.clients.claim();
})()));

self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET" || new URL(e.request.url).origin !== self.location.origin) return;
  e.respondWith((async () => {
    const large = LARGE.test(e.request.url);
    const cache = large ? await caches.open(CACHE) : null;
    let res = await cache?.match(e.request.url);
    if (!res) {
      res = await fetch(e.request);
      if (large && res.status === 200) {
        // Stored in the background. A full disk only means that the next visit downloads it again.
        const copy = res.clone();
        e.waitUntil(cache.put(e.request.url, copy).catch(() => {}));
      }
    }
    if (!res.body) return res;
    const headers = new Headers(res.headers);
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    headers.set("Cross-Origin-Embedder-Policy", "require-corp");
    headers.set("Cross-Origin-Resource-Policy", "same-origin");
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
  })());
});
