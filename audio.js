import {RATE,CHUNK,STEP,mixInfo,bounds,blendWeight,resampler,f32} from './dsp.js'
import {access,writeAt,read,readAt} from './storage.js'
export const tracks=['vocals','drums','bass','other']
export const label={encoder:'Codificador',vocals:'Voces',drums:'Batería',bass:'Bajo',other:'Otros'}
const chars=(d,i)=>String.fromCharCode(...new Uint8Array(d.buffer,d.byteOffset+i,4))

export async function wavInfo(file){
  const view=async(at,n)=>new DataView(await file.slice(at,at+n).arrayBuffer())
  const h=await view(0,12)
  if(h.byteLength<12||chars(h,0)!=='RIFF'||chars(h,8)!=='WAVE')return null
  let fmt,data
  for(let at=12;at+8<=file.size && (!fmt||!data);){
    const v=await view(at,48)
    const name=chars(v,0), n=v.getUint32(4,true)
    if(name==='fmt ' && n>=16){
      let format=v.getUint16(8,true)
      if(format===65534&&n>=40)format=v.getUint16(32,true)
      fmt={format,channels:v.getUint16(10,true),rate:v.getUint32(12,true),stride:v.getUint16(20,true),bits:v.getUint16(22,true)}
    }
    if(name==='data')data={start:at+8,bytes:Math.min(n,file.size-at-8)}
    at+=8+n+(n%2)
  }
  if(!fmt||!data)throw Error('WAV incompleto.')
  const {format,channels,rate,stride,bits}=fmt
  if(channels!==1&&channels!==2)throw Error('El WAV debe ser mono o estéreo.')
  if(rate<8000||rate>192000||stride!==channels*bits/8||!(format===1&&[8,16,24,32].includes(bits)||format===3&&[32,64].includes(bits)))return null
  return {...fmt,...data,samples:Math.floor(data.bytes/stride)}
}
export function wavPCM(view,info){
  const {channels,bits,stride,format}=info
  const count=Math.floor(view.byteLength/stride), pcm=f32(count*2)
  function sample(i){
    if(format===3)return bits===32?view.getFloat32(i,true):view.getFloat64(i,true)
    if(bits===8)return (view.getUint8(i)-128)/128
    if(bits===16)return view.getInt16(i,true)/32768
    if(bits===24)return (view.getUint16(i,true)+65536*view.getInt8(i+2))/8388608
    return view.getInt32(i,true)/2147483648
  }
  for(let i=0;i<count;i++){
    pcm[i*2]=sample(i*stride)
    pcm[i*2+1]=channels===1?pcm[i*2]:sample(i*stride+bits/8)
  }
  if(!pcm.every(Number.isFinite))throw Error('El audio contiene valores no válidos.')
  return pcm
}
export function wavHeader(samples,rate){
  const bytes=new Uint8Array(44),d=new DataView(bytes.buffer)
  const put=(i,text)=>bytes.set(new TextEncoder().encode(text),i)
  put(0,'RIFF');d.setUint32(4,samples*8+36,true);put(8,'WAVE');put(12,'fmt ')
  d.setUint32(16,16,true);d.setUint16(20,3,true);d.setUint16(22,2,true)
  d.setUint32(24,rate,true);d.setUint32(28,rate*8,true);d.setUint16(32,8,true)
  d.setUint16(34,32,true);put(36,'data');d.setUint32(40,samples*8,true)
  return bytes
}
export function pcmReader(h,src,dst,nsamples,offset=0){
  const r=resampler(src,dst)
  return (start,count)=>{
    const lo=src===dst?start:Math.max(0,Math.floor(start*src/dst)-r.reach)
    const hi=src===dst?start+count:Math.min(nsamples,Math.ceil((start+count)*src/dst)+r.reach)
    const input=f32((hi-lo)*2)
    readAt(h,input,offset+lo*8)
    return src===dst?input:r.run(input,2,start,count,lo)
  }
}
export function dimensions(samples,rate){
  const n=Math.ceil(samples*RATE/rate)
  return {samples,rate,n,...mixInfo(n)}
}
// Merge only the windows touching the requested interval. In the interior
// of a song at most four 8-second chunks contribute to any one sample.
export function combine(n,start,count,pieces){
  const out=f32(count*2),weights=f32(count)
  const total=mixInfo(n).count
  for(const {id,pcm} of pieces){
    const {start:a,length}=bounds(n,id)
    for(let i=Math.max(a,start);i<Math.min(a+length,start+count);i++){
      const t=i-a,k=i-start,w=blendWeight(t,length,id===0,id===total-1)
      weights[k]+=w
      out[2*k]+=pcm[2*t]*w
      out[2*k+1]+=pcm[2*t+1]*w
    }
  }
  for(let i=0;i<count;i++){
    if(!(weights[i]>0))throw Error('Falta una ventana de audio.')
    out[2*i]/=weights[i];out[2*i+1]/=weights[i]
  }
  return out
}
export const resultName=(i,k)=>'c'+i+'-'+k
export async function render(project,work,state,tick) {
  const {n,pad,rate,samples,count}=state
  const outputs=[]
  let source
  try{
    for(const k of tracks){
      const h=await access(project,k+'.wav',true)
      outputs.push(h)
      h.truncate(0);writeAt(h,wavHeader(samples,rate))
    }
    source=await access(project,'mix')
    const original=pcmReader(source,rate,rate,samples)
    const r=resampler(RATE,rate)
    for(let start=0;start<samples;start+=rate*2){
      tick(start/samples)
      const len=Math.min(rate*2,samples-start)
      const from=Math.max(0,Math.floor(start*RATE/rate)-(rate===RATE?0:r.reach))
      const end=Math.min(n,Math.ceil((start+len)*RATE/rate)+(rate===RATE?0:r.reach))
      const other=original(start,len)
      const sum=f32(len*2)
      for(let k=0;k<3;k++){
        const pieces=[]
        const first=Math.max(0,Math.floor((from+pad-CHUNK)/STEP)+1)
        for(let id=first;id<count && id*STEP-pad<end;id++){
          const pcm=await read(work,resultName(id,k),Float32Array)
          if(pcm.length!==CHUNK*2)throw Error('Resultado de ventana incompleto.')
          pieces.push({id,pcm})
        }
        const mix=combine(n,from,end-from,pieces)
        const stem=rate===RATE?mix:r.run(mix,2,start,len,from)
        writeAt(outputs[k],stem,44+8*start)
        for(let i=0;i<sum.length;i++)sum[i]+=stem[i]
      }
      for(let i=0;i<sum.length;i++)other[i]-=sum[i]
      writeAt(outputs[3],other,44+8*start)
    }
    for(const h of outputs)h.flush()
  } finally {source?.close();for(const h of outputs)h.close()}
}
