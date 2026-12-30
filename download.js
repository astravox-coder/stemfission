import {models,BLOCK} from './weights.js'
import {exists,read,put,hash,remove,access,readAt} from './storage.js'

export const base='https://huggingface.co/facebook/stem-fission/resolve/main/'
export const names=Object.keys(models)
export const total=names.reduce((s,k)=>s+models[k].size,0)
const key=(k,i)=>models[k].sha.slice(0,12)+'-'+i
const length=(k,i)=>Math.min(BLOCK,models[k].size-i*BLOCK)
export async function installed(dir,verify=false,tick=()=>{}) {
  let bytes=0
  const ready={}
  for(const k of names) {
    let n=0
    const m=models[k]
    for(let i=0;i<m.parts.length;i++){
      const id=key(k,i), size=length(k,i)
      if(await exists(dir,id)!==size || await exists(dir,id+'.ok')!==1) continue
      if(verify && await hash(await read(dir,id))!==m.parts[i]) {
        await remove(dir,id+'.ok')
        continue
      }
      n+=size; bytes+=size
      if(verify) tick(bytes,k)
    }
    ready[k]=n===m.size
  }
  return {bytes,ready,total}
}
async function remote(m,start,end,signal) {
  const r=await fetch(base+m.filename,{headers:{Range:'bytes='+start+'-'+end},cache:'no-store',credentials:'omit',signal})
  const range=r.headers.get('Content-Range')
  // Some WebKit versions don't expose wildcard CORS response headers.
  // The pinned digest still authenticates each exact range.
  if(r.status!==206 || (range&&range!=='bytes '+start+'-'+end+'/'+m.size)) {
    await r.body?.cancel()
    throw Error('El servidor no devolvió el bloque esperado (HTTP '+r.status+'). Puedes importar el archivo .pt desde Archivos.')
  }
  return new Uint8Array(await r.arrayBuffer())
}
export async function install(dir,files,signal,tick) {
  let {bytes}=await installed(dir)
  let matched=0
  for(const k of names){
    const m=models[k]
    const local=files?.find(f=>f.size===m.size)
    if(files && !local) continue
    matched++
    for(let i=0;i<m.parts.length;i++){
      signal.throwIfAborted()
      const id=key(k,i), size=length(k,i)
      if(await exists(dir,id)===size && await exists(dir,id+'.ok')===1) continue
      await remove(dir,id+'.ok')
      const start=i*BLOCK
      for(let attempt=0;attempt<3;attempt++){
        try{
          tick(bytes,k,attempt)
          const b=local?new Uint8Array(await local.slice(start,start+size).arrayBuffer()):await remote(m,start,start+size-1,signal)
          if(b.byteLength!==size || await hash(b)!==m.parts[i]) throw Error('Bloque incorrecto en '+m.filename+'. Comprueba la versión del archivo.')
          await put(dir,id,b)
          await put(dir,id+'.ok',new Uint8Array([1]))
          break
        } catch(e) {
          if(local || signal.aborted || attempt===2 || e.name==='QuotaExceededError') throw e
          await new Promise(r=>setTimeout(r,800*(attempt+1)))
        }
      }
      bytes+=size
      tick(bytes,k,0)
    }
  }
  if(!matched) throw Error('Selecciona los archivos .pt originales de v1-Large.')
}
// Sequential reads use a single open shard regardless of model size.
export class Weights {
  constructor(dir,k){this.dir=dir; this.k=k; this.index=models[k].weights}
  close(){this.h?.close();this.h=null;this.i=-1}
  async tensor(name,target){
    const info=this.index[name]
    if(!info) throw Error('Tensor desconocido '+name)
    const [at,...shape]=info
    const data=target||new Float32Array(shape.reduce((a,b)=>a*b,1))
    if(data.byteLength!==4*shape.reduce((a,b)=>a*b,1))throw Error('Tamaño de tensor incorrecto.')
    let offset=0
    while(offset<data.byteLength){
      const i=Math.floor((at+offset)/BLOCK), start=(at+offset)%BLOCK
      if(i!==this.i){
        this.close()
        this.h=await access(this.dir,key(this.k,i));this.i=i
      }
      const n=Math.min(data.byteLength-offset,BLOCK-start)
      readAt(this.h,new Uint8Array(data.buffer,offset,n),start)
      offset+=n
    }
    return data
  }
}
