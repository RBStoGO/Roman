const SHELL="roman-v11",DATA="roman-data-v1";
const ASSETS=["./","index.html","manifest.webmanifest","icon-192.png","icon-512.png"];
self.addEventListener("install",e=>{e.waitUntil(caches.open(SHELL).then(c=>c.addAll(ASSETS)))});
self.addEventListener("message",e=>{if(e.data&&e.data.type==="SKIP_WAITING")self.skipWaiting()});
self.addEventListener("activate",e=>{e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(n=>n!==SHELL&&n!==DATA).map(n=>caches.delete(n)))).then(()=>self.clients.claim()))});
self.addEventListener("fetch",e=>{
  const r=e.request;if(r.method!=="GET")return;
  const u=new URL(r.url);if(u.origin!==location.origin)return;
  // Roman's data: always fresh from the network, last good copy kept for offline viewing
  if(u.pathname.endsWith("/state.json")){
    const key=u.origin+u.pathname;
    e.respondWith(fetch(r).then(res=>{if(res&&res.ok){const c=res.clone();caches.open(DATA).then(x=>x.put(key,c))}return res}).catch(()=>caches.match(key)));
    return}
  // app shell: network first, cached copy when offline. config/releases also work offline.
  e.respondWith(fetch(r).then(res=>{if(res&&res.ok){const c=res.clone();caches.open(SHELL).then(x=>x.put(r,c))}return res}).catch(()=>caches.match(r,{ignoreSearch:true})));
});
