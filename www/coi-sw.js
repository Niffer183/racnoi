/* Rác Nổi – service worker thêm tiêu đề COOP/COEP cho trang (GitHub Pages không tự đặt được).
   Nhờ đó trang được "cách ly" (crossOriginIsolated) và AI chạy WebAssembly nhiều luồng nhanh hơn.
   COEP dạng "credentialless" để vẫn tải được phông chữ Google. */
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  const r = e.request;
  if (r.cache === "only-if-cached" && r.mode !== "same-origin") return;
  if (new URL(r.url).origin !== self.location.origin) return; // tài nguyên bên ngoài: để trình duyệt tự xử lý
  e.respondWith(
    fetch(r).then((res) => {
      if (res.status === 0) return res;
      const h = new Headers(res.headers);
      h.set("Cross-Origin-Embedder-Policy", "credentialless");
      h.set("Cross-Origin-Opener-Policy", "same-origin");
      h.set("Cross-Origin-Resource-Policy", "same-origin");
      return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
    })
  );
});
