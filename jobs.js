import {dir,access,put,read,writeAt,remove,restore,commit,exists,hash} from './storage.js'
import {dimensions,wavPCM,pcmReader,resultName,render,tracks,label} from './audio.js'
import {RATE,CHUNK,getChunk} from './dsp.js'
import {installed,Weights,total} from './download.js'
import {GPU} from './gpu.js'
import {encode} from './encoder.js'
import {separate} from './separator.js'

export const checkpoints=10
export function phase(unit){
  const i=Math.floor(unit/checkpoints), sub=unit%checkpoints
  const k=Math.floor((sub-1)/3),pass=(sub-1)%3
  return {i,sub,k,pass,name:sub?tracks[k]:'encoder'}
}
export const required=s=>s.samples*8*5+s.count*CHUNK*8*3+150e6
export async function space(min){
  const estimate=await navigator.storage.estimate?.()
  if(estimate?.quota && estimate.quota-estimate.usage<min)throw Error('Espacio local insuficiente. Necesitas unos '+(min/1e9).toFixed(2)+' GB libres adicionales en la app.')
}
export async function list(jobs){
  const result=[]
  for await(const [id,project] of jobs.entries()){
    if(project.kind!=='directory')continue
    const s=await restore(project)
    if(s)result.push(s)
  }
  return result.sort((a,b)=>b.created-a.created)
}

export async function create(jobs,{name,file,info,left,right,compact},tick){
  const {samples,rate}=info
  if(!Number.isSafeInteger(samples)||!samples||samples*8>4294967200)throw Error('Duración fuera del rango WAV.')
  const id=crypto.randomUUID()
  const s={id,name,...dimensions(samples,rate),compact,created:Date.now(),unit:0,elapsed:0,done:false}
  await space(required(s))
  const project=await dir(jobs,id)
  try{
    const h=await access(project,'mix',true)
    try{
      for(let start=0;start<samples;start+=131072){
        tick(start/samples)
        const end=Math.min(start+131072,samples)
        let data
        if(file){
          const b=await file.slice(info.start+start*info.stride,info.start+end*info.stride).arrayBuffer()
          data=wavPCM(new DataView(b),info)
        }else{
          data=new Float32Array((end-start)*2)
          for(let i=start;i<end;i++){
            data[(i-start)*2]=left[i];data[(i-start)*2+1]=(right||left)[i]
          }
        }
        if(data.length!==2*(end-start))throw Error('El audio no se ha leído completo.')
        writeAt(h,data,start*8)
      }
      h.flush()
    }finally{h.close()}
    await commit(project,s)
    return s
  } catch(e){await remove(jobs,id);throw e}
}

export async function checkDevice(tick) {
  const gpu=await GPU.open(tick)
  try{
    if(gpu.device.limits.maxStorageBufferBindingSize<33*800*1024*4)
      throw Error('Este dispositivo no permite los búferes necesarios para v1-Large.')
    const sample=new Float32Array(128*128)
    for(let i=0;i<128;i++) sample[i*129]=1
    const w=gpu.upload(sample)
    const y=gpu.linear(w,{'x.weight':w},'x',128,128,128)
    // Exercise dependent dispatches and a residual path in the same compute
    // pass before asking the user to download a multi-gigabyte checkpoint.
    const zz=gpu.linear(y,{'x.weight':w},'x',128,128,128,y)
    const z=await gpu.read(zz)
    if(!sample.every((v,i)=>v*2===z[i]))throw Error('Falló el cálculo de prueba de WebGPU.')
    gpu.free(y,zz);gpu.destroy(w)
    // With zero queries softmax must average the three values. Test each
    // specialized attention shader and the 0.5 sigmoid gate used by the axes.
    for(const width of [24,64,80]){
      const spectral=width===24
      const a=new Float32Array(3*width*(spectral?2:3))
      for(let i=0;i<3;i++)a.fill(i+1,(i+1)*width*(spectral?2:3)-width,(i+1)*width*(spectral?2:3))
      const kv=gpu.upload(a), out=gpu.temp(3*width)
      const extra=spectral?[gpu.upload(new Float32Array(3*width)),gpu.upload(new Float32Array(9))]:
        width===64?[gpu.upload(new Float32Array(3))]:[]
      gpu.dispatch('attend'+width,[kv,...extra,out],[3,3,1],1,1,1)
      const data=await gpu.read(out,3*width)
      if(!data.every(x=>Math.abs(x-(width===64?1:2))<1e-5))throw Error('Error de precisión WebGPU en la atención de '+width+' canales.')
      gpu.destroy(kv,...extra);gpu.free(out)
    }
    return {max:gpu.device.limits.maxStorageBufferBindingSize}
  }finally{gpu.close()}
}

export function stepPath(unit){
  const {i,sub,k,pass}=phase(unit)
  if(!sub)return 'features-'+(i%2)
  return pass===2?resultName(i,k):'estimate-'+(unit%2)
}
async function loadStep(work,s,unit){
  const data=await read(work,stepPath(unit),Float32Array)
  if(s.digests?.[unit]!==await hash(data))throw Error('No coincide la copia local del paso '+(unit+1)+'.')
  return data
}
async function persist(project,work,s,data,elapsed){
  const name=stepPath(s.unit)
  const digest=await hash(data)
  await put(work,name,data)
  s.digests??={}
  s.digests[s.unit]=digest
  s.unit++
  s.elapsed+=elapsed
  await commit(project,s)
}
export function summary(s){
  const {digests,...state}=s
  return state
}

export async function runJob(jobs,models,id,signal,send,one=false){
  const project=await jobs.getDirectoryHandle(id)
  const s=await restore(project)
  if(!s||s.done)throw Error('Este proyecto no tiene pasos pendientes.')
  if(await exists(project,'mix')!==s.samples*8)throw Error('No se encuentra el original guardado.')
  const work=await dir(project,'work')
  const units=checkpoints*s.count
  const boundary=one?Math.min(units,(Math.floor(s.unit/checkpoints)+1)*checkpoints):units
  const event=(message,f=0,peak=0)=>send({message,f,state:summary(s),peak})
  if(s.unit<units){
    if((await installed(models)).bytes!==total)throw Error('Faltan pesos. Completa la descarga de Large.')
    await space(4*s.samples*8+3*(s.count-Math.floor(s.unit/10))*CHUNK*8+65e6)
    event('Preparando WebGPU…')
    const g=await GPU.open((i,n)=>{signal.throwIfAborted();event('Preparando WebGPU · '+(i+1)+'/'+n)})
    let lastSent=0, mark=performance.now()
    const tick=(msg,f)=>{
      signal.throwIfAborted()
      g.check()
      if(performance.now()-lastSent>180){
        lastSent=performance.now()
        event(msg,f,g.peak)
      }
    }
    const saved=async data=>{
      await g.sync()
      s.peak=Math.max(s.peak||0,g.peak)
      await persist(project,work,s,data,performance.now()-mark)
      event('Punto de recuperación guardado',0,g.peak)
      mark=performance.now()
      signal.throwIfAborted()
    }
    try{
      while(s.unit<boundary){
        signal.throwIfAborted()
        const {i,sub}=phase(s.unit)
        const mix=await access(project,'mix')
        let chunk
        try{chunk=getChunk(s.n,i,pcmReader(mix,s.rate,RATE,s.samples))}finally{mix.close()}
        const {audio,length}=chunk
        let features
        if(sub===0){
          const reader=new Weights(models,'encoder')
          try{
            features=await encode(g,reader,audio,length,(i,n)=>tick('Codificador · capa '+(i+1)+' de '+n,i/n))
            await saved(features)
          }finally{reader.close()}
        } else features=await loadStep(work,s,i*checkpoints)
        while(s.unit<boundary&&s.unit%checkpoints!==0){
          const {name,pass}=phase(s.unit)
          const reader=new Weights(models,name)
          try{
            const initial=pass===0?null:await loadStep(work,s,s.unit-1)
            const note=(msg,f)=>tick(label[name]+' · pasada '+(phase(s.unit).pass+1)+'/3 · '+msg,f)
            await separate(g,reader,audio,length,features,initial,pass,s,note,saved)
          }finally{reader.close()}
        }
      }
    }finally{g.close()}
  }
  if(s.unit<units)return
  signal.throwIfAborted()
  event('Preparando los archivos WAV')
  await render(project,work,s,f=>{
    signal.throwIfAborted()
    event('Exportando WAV · '+Math.round(f*100)+' %',f)
  })
  for(const k of tracks)if(await exists(project,k+'.wav')!==s.samples*8+44)throw Error('WAV incompleto. Vuelve a exportar.')
  s.done=true
  await commit(project,s)
  await commit(project,s)
  await remove(project,'work')
  event('Separación terminada',1)
}
