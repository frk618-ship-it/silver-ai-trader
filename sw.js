// 已取消可安裝的 App 版。這個檔案只負責清理：
// 曾經開過 App 版的瀏覽器會在下次造訪時更新到這一版，移除快取並解除註冊，之後就和一般網頁一樣。
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) await caches.delete(k);
    await self.registration.unregister();
    for (const c of await self.clients.matchAll({ type: "window" })) c.navigate(c.url);
  })());
});
