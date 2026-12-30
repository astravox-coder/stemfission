// OPFS operations run in a dedicated worker. Close and flush data before committing metadata.
export const ROOT = 'fission-large-v1'
export const dir = (where, name) => where.getDirectoryHandle(name, {create:true})
export const exists = async (where,name) => {
  try { return (await (await where.getFileHandle(name)).getFile()).size }
  catch(e) { if(e.name==='NotFoundError') return -1; throw e }
}
export const remove = async (where,name) => {
  try { await where.removeEntry(name,{recursive:true}) }
  catch(e){ if(e.name!=='NotFoundError') throw e }
}
export async function access(where,name,create=false) {
  return (await where.getFileHandle(name,{create})).createSyncAccessHandle()
}
export function writeAt(handle,bytes,at=0) {
  const src=new Uint8Array(bytes.buffer,bytes.byteOffset,bytes.byteLength)
  for(let pos=0;pos<src.length;){
    const n=handle.write(src.subarray(pos,pos+4194304),{at:at+pos})
    if(!(n>0)) throw Error('No se pudo escribir en el almacenamiento local. Usa la app fuera del modo privado y comprueba el espacio libre.')
    pos+=n
  }
}
export function readAt(handle,bytes,at=0) {
  const dst=new Uint8Array(bytes.buffer,bytes.byteOffset,bytes.byteLength)
  for(let pos=0;pos<dst.length;){
    const n=handle.read(dst.subarray(pos,pos+4194304),{at:at+pos})
    if(!(n>0)) throw Error('No se ha podido leer un bloque del almacenamiento local.')
    pos+=n
  }
}
export async function put(where,name,bytes) {
  const h=await access(where,name,true)
  try { h.truncate(0); writeAt(h,bytes); h.flush() } finally { h.close() }
}
export async function read(where,name,Type=Uint8Array) {
  const h=await access(where,name)
  try {
    const out=new Type(h.getSize()/Type.BYTES_PER_ELEMENT)
    readAt(h,out)
    return out
  } finally { h.close() }
}
export async function hash(bytes) {
  const buf=await crypto.subtle.digest('SHA-256',bytes)
  return [...new Uint8Array(buf)].map(x=>x.toString(16).padStart(2,'0')).join('')
}
// Two alternating manifests. A torn write leaves the preceding generation usable.
export async function restore(where) {
  const copies=[]
  for (const name of ['state0','state1']) {
    if(await exists(where,name)<0) continue
    try {
      const {data,digest}=JSON.parse(new TextDecoder().decode(await read(where,name)))
      if(await hash(new TextEncoder().encode(data))===digest) copies.push(JSON.parse(data))
    } catch(e) { if(!(e instanceof SyntaxError)) throw e }
  }
  return copies.sort((a,b)=>b.seq-a.seq)[0]
}
export async function commit(where,state) {
  const seq=(state.seq||0)+1
  const encode=str=>new TextEncoder().encode(str)
  const data=JSON.stringify({...state,seq})
  await put(where,'state'+(seq%2),encode(JSON.stringify({data,digest:await hash(encode(data))})))
  state.seq=seq
}
export function cancelled() { return new DOMException('En pausa','AbortError') }
