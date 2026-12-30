// Do not take over an in-progress separation when a new version is published.
const PREFIX='fission-local-'+self.registration.scope
const CACHE=PREFIX+'-v7995490154a8ee'
const ASSETS=['./','./index.html','./app.webmanifest','./app.js','./worker.js','./style.css',
  './mark.svg','./icon-180.png','./icon-192.png','./icon-512.png',
  ...['audio','backup','download','dsp','encoder','gpu','jobs','separator','shaders','storage','weights'].map(x=>'./'+x+'.js')]
self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(ASSETS.map(p=>new Request(p,{cache:'reload'}))))))
self.addEventListener('activate',e=>e.waitUntil((async()=>{
  for(const key of await caches.keys())if(key.startsWith(PREFIX+'-v')&&key!==CACHE)await caches.delete(key)
  await self.clients.claim()
})()))
self.addEventListener('fetch',e=>{
  if(e.request.method!=='GET'||!e.request.url.startsWith(self.registration.scope))return
  e.respondWith((async()=>{
    const c=await caches.open(CACHE)
    return (await c.match(e.request,{ignoreSearch:true}))||fetch(e.request)
  })())
})
