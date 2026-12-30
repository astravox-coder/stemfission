import {dir,access,writeAt,commit,restore,remove,hash} from './storage.js'
import {CHUNK,RATE,bounds} from './dsp.js'
import {dimensions} from './audio.js'
import {phase,stepPath,checkpoints,space} from './jobs.js'

const MAGIC='FISSION1', PART=4*1024*1024, MAX_HEADER=16*1024*1024
const encode=s=>new TextEncoder().encode(s)
const decode=b=>new TextDecoder().decode(b)
const bad=()=>Error('Copia incompleta o incompatible. El proyecto original no se ha modificado.')

// File names and lengths are always derived locally, never taken from the archive.
export function plan(s){
  const items=[{name:'mix',size:s.samples*8}]
  const current=phase(s.unit)
  for(let unit=0;unit<s.unit;unit++){
    const {i,sub,pass}=phase(unit)
    let size=2*CHUNK*4
    if(!sub){
      if(current.i!==i)continue
      const {length}=bounds(s.n,i)
      const steps=Math.max(1,Math.floor(Math.ceil(length*24000/RATE)/960))
      size=33*steps*1024*4
    }else if(pass!==2 && unit!==s.unit-1)continue
    items.push({unit,name:stepPath(unit),size})
  }
  return items
}
function validate(h){
  if(!h||typeof h.name!=='string'||h.name.length>1024||
      !Number.isInteger(h.rate)||h.rate<8000||h.rate>192000||
      !Number.isInteger(h.samples)||h.samples<1||h.samples*8>4294967200||
      !Number.isInteger(h.unit)||h.unit<0||typeof h.compact!=='boolean'||
      !Number.isFinite(h.elapsed)||h.elapsed<0)throw bad()
  const dims=dimensions(h.samples,h.rate)
  if(h.unit>dims.count*checkpoints)throw bad()
  return {...dims,id:crypto.randomUUID(),name:h.name,unit:h.unit,compact:h.compact,
    elapsed:h.elapsed,created:Date.now(),done:false,digests:{}}
}
export async function backup(jobs,id,tick){
  const project=await jobs.getDirectoryHandle(id)
  const s=await restore(project)
  if(!s||s.done)throw bad()
  const work=await dir(project,'work')
  const {name,samples,rate,unit,compact,elapsed}=s
  const header={name,samples,rate,unit,compact,elapsed,checks:[]}
  const items=plan(s),files=[]
  const total=items.reduce((n,x)=>n+x.size,0)
  let progress=0
  for(const item of items){
    const where=item.unit===undefined?project:work
    const file=await (await where.getFileHandle(item.name)).getFile()
    if(file.size!==item.size)throw bad()
    if(item.unit===undefined){
      for(let pos=0;pos<item.size;pos+=PART){
        tick((progress+pos)/total)
        header.checks.push(await hash(await file.slice(pos,pos+PART).arrayBuffer()))
      }
    }else{
      const expected=s.digests?.[item.unit]
      if(!expected)throw bad()
      header.checks.push(expected)
    }
    files.push(file)
    progress+=item.size
    tick(progress/total)
  }
  const data=encode(JSON.stringify(header))
  if(data.length>MAX_HEADER)throw bad()
  const prefix=new Uint8Array(76)
  prefix.set(encode(MAGIC))
  new DataView(prefix.buffer).setUint32(8,data.length,true)
  prefix.set(encode(await hash(data)),12)
  // Immutable OPFS snapshots are parts of the Blob. Never concatenate the song in JS RAM.
  return new File([prefix,data,...files],name.replace(/\.[^.]+$/,'')+'.fission',{type:'application/octet-stream'})
}
export async function resumeBackup(jobs,file,tick){
  if(file.size<76)throw bad()
  const prefix=await file.slice(0,76).arrayBuffer()
  const size=new DataView(prefix).getUint32(8,true)
  if(decode(prefix.slice(0,8))!==MAGIC || size>MAX_HEADER||size+76>file.size)throw bad()
  const data=await file.slice(76,76+size).arrayBuffer()
  if(await hash(data)!==decode(prefix.slice(12)))throw bad()
  let h
  try{h=JSON.parse(decode(data))}catch{throw bad()}
  const s=validate(h)
  const items=plan(s)
  let pos=76+size,index=0
  if(!Array.isArray(h.checks)||pos+items.reduce((n,x)=>n+x.size,0)!==file.size)throw bad()
  await space(file.size+4*s.samples*8)
  const project=await dir(jobs,s.id)
  try{
    const work=await dir(project,'work')
    for(const item of items){
      const source=item.unit===undefined
      const target=await access(source?project:work,item.name,true)
      try{
        // A saved feature bank is at most 27 MB; audio is streamed in 4 MiB slices.
        let written=0
        while(written<item.size){
          tick(pos/file.size)
          const n=Math.min(source?PART:item.size,item.size-written)
          const bytes=new Uint8Array(await file.slice(pos,pos+n).arrayBuffer())
          const digest=await hash(bytes)
          if(bytes.length!==n||digest!==h.checks[index++]||!new Float32Array(bytes.buffer).every(Number.isFinite))throw bad()
          writeAt(target,bytes,written)
          if(!source)s.digests[item.unit]=digest
          written+=n;pos+=n
        }
        target.flush()
      }finally{target.close()}
    }
    if(index!==h.checks.length||pos!==file.size)throw bad()
    await commit(project,s)
    tick(1)
    return s
  }catch(e){await remove(jobs,s.id);throw e}
}
