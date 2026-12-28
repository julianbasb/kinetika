// Kinétika — Habilita Cross-Origin Isolation (COOP/COEP) en GitHub Pages para desbloquear
// SharedArrayBuffer y WebAssembly multi-hilo en navegadores compatibles (Chrome/Android/Edge/Firefox).
// En iOS/Safari no se activa para evitar bloqueos conocidos de Web Workers multi-hilo en ORT.

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.cache === "only-if-cached" && req.mode !== "same-origin") return;

  const isSameOrigin = new URL(req.url).origin === self.location.origin;
  if (!isSameOrigin) return;

  event.respondWith(
    fetch(req)
      .then((res) => {
        if (!res || res.status === 0 || res.type === "opaque") return res;
        const headers = new Headers(res.headers);
        headers.set("Cross-Origin-Embedder-Policy", "credentialless");
        headers.set("Cross-Origin-Opener-Policy", "same-origin");
        headers.set("Cross-Origin-Resource-Policy", "cross-origin");
        return new Response(res.body, {
          status: res.status,
          statusText: res.statusText,
          headers,
        });
      })
      .catch(() => fetch(req))
  );
});
