// Iterative 256-band separator, v1-Large. Derived from Meta's separator.py.
import {FRAMES,BINS,rotary,spectrum,reconstruction} from './dsp.js'
import {ceil} from './gpu.js'
import {adapters,attentionBlock} from './encoder.js'

export class Grid {
  constructor(g,compact=false,frames=FRAMES,bands=256){
    this.g=g;this.frames=frames;this.bands=bands;this.compact=compact
    // Each strip is at most 48 MiB. Increasing rows in compact mode cuts
    // the number of per-band gathers without shortening a sequence.
    this.strip=compact?192:96
    const STRIP=this.strip
    this.buffers=[]
    for(let t=0;t<frames;t+=STRIP){
      this.buffers.push(g.buffer(Math.min(STRIP,frames-t)*bands*(compact?256:512),'activations'))
    }
  }
  close(){this.g.destroy(...this.buffers)}
  transfer(store,tile,start,frames,b0=0,bands=this.bands,time=false){
    if(start<0||start+frames>this.frames||b0+bands>this.bands)throw Error('Fuera de la matriz de activaciones')
    const STRIP=this.strip
    const name=(store?'store':'load')+(this.compact?'16':'32')
    for(let pos=start;pos<start+frames;){
      const rows=Math.min(STRIP-pos%STRIP,start+frames-pos)
      const part=this.buffers[Math.floor(pos/STRIP)]
      this.g.call(name,store?[tile,part]:[part,tile],rows*bands*128,bands,pos%STRIP,this.bands,
                  b0,(pos-start)*(time?1:bands),frames,+time)
      pos+=rows
    }
  }
  get(start,frames,b0=0,bands=this.bands,time=false){
    const tile=this.g.temp(frames*bands*512)
    this.transfer(false,tile,start,frames,b0,bands,time)
    return tile
  }
}

function conv(g,x,w,key,inFrames,frames,bins,d,out,offset){
  const m=frames*bins
  const p=g.temp(m*9*d)
  g.call('patches',[x,p],m*9*d,bins,d,inFrames,offset)
  const y=g.linear(p,w,key,m,9*d,out)
  g.free(p)
  return y
}

function spectralAttention(g,x,w,frames,keys,queries){
  const m=frames*keys,n=frames*queries,d=192
  const norm=g.norm(x,w,'attention.norm',m,d,1e-6)
  g.free(x)
  const kv=g.linear(norm,w,'attention.key_value',m,d,d*2)
  g.free(norm)
  const attended=g.temp(n*d)
  g.dispatch('attend24',[kv,w['attention.queries'],w['attention.bias'],attended],[queries,keys,8],ceil(queries/32),8,frames)
  g.free(kv)
  const z=g.linear(attended,w,'attention.out',n,d,d)
  g.free(attended)
  const h=g.norm(z,w,'attention.feed_forward_norm',n,d,1e-6)
  const up=g.linear(h,w,'attention.feed_forward_in',n,d,d*4)
  g.free(h)
  const gated=g.temp(n*d*2)
  g.call('silu',[up,gated],n*d/2,d/2,0)
  g.free(up)
  const y=g.linear(gated,w,'attention.feed_forward_out',n,d*2,d,z)
  g.free(gated,z)
  return y
}

// A two-frame halo covers both 3x3 convolutions; no boundary is zeroed inside a chunk.
export function spectral(g,x,w,start,frames,total,encoding){
  const lo=Math.max(0,start-1),hi=Math.min(start+frames+1,total)
  const srcLo=Math.max(0,start-2),srcHi=Math.min(start+frames+2,total)
  const n=hi-lo
  const keys=encoding?BINS:256,queries=encoding?256:BINS
  let a=conv(g,x,w,'conv_in',srcHi-srcLo,n,keys,encoding?8:512,192,lo-srcLo)
  if(encoding){
    const u=g.norm(a,w,'norm_in',n*keys,192,1e-6)
    g.free(a)
    a=u
  }
  const z=spectralAttention(g,a,w,n,keys,queries)
  const y=conv(g,z,w,'conv_out',n,frames,queries,192,encoding?512:16,start-lo)
  g.free(z)
  if(!encoding)return y
  const out=g.norm(y,w,'norm_out',frames*queries,512,1e-6)
  g.free(y)
  return out
}

function add(g,tile,start,frames,bands,res,embedding=null,pass=0){
  g.call('residual',[tile,res,embedding],frames*bands*128,bands,start,res.size/(512*4),embedding?pass+1:0)
}

export async function compress(g,reader,grid,spec,res,pass,tick,tileSize=4){
  const w=await g.group(reader,'encoder.')
  const emb=g.upload(await reader.tensor('pass_embedding'))
  for(let t=0;t<grid.frames;t+=tileSize){
    tick(t/grid.frames)
    const n=Math.min(tileSize,grid.frames-t)
    const lo=Math.max(0,t-2),hi=Math.min(t+n+2,grid.frames)
    const x=g.upload(spec.subarray(lo*BINS*8,hi*BINS*8))
    const y=spectral(g,x,w,t,n,grid.frames,true)
    add(g,y,t,n,grid.bands,res,emb,pass)
    grid.transfer(true,y,t,n)
    g.free(y)
    await g.sync()
    g.destroy(x)
  }
  g.destroy(emb,...Object.values(w))
  g.trim()
}

export async function expand(g,reader,grid,apply,tick,tileSize=4){
  const w=await g.group(reader,'decoder.')
  for(let t=0;t<grid.frames;t+=tileSize){
    tick(t/grid.frames)
    const n=Math.min(tileSize,grid.frames-t)
    const lo=Math.max(0,t-2),hi=Math.min(t+n+2,grid.frames)
    const x=grid.get(lo,hi-lo)
    const y=spectral(g,x,w,t,n,grid.frames,false)
    const masks=await g.read(y,n*BINS*16)
    g.free(x,y)
    apply(masks,t,n)
  }
  g.destroy(...Object.values(w))
  g.trim()
}

export async function axial(g,reader,grid,residuals,tick,scale=1,depth=8){
  const {frames,bands}=grid
  const timeFreq=g.upload(rotary(frames)),bandFreq=g.upload(rotary(bands))
  for(let layer=0;layer<depth;layer++){
    for(const time of [true,false]){
      const w=await g.group(reader,'layers.'+layer+'.'+(time?'time.':'band.'))
      const n=time?bands:frames
      const size=Math.max(1,Math.round((time?4:12)*scale))
      for(let i=0;i<n;i+=size){
        tick(layer,time,i/n)
        const count=Math.min(n-i,size)
        const slice=time?[0,frames,i,count,true]:[i,count,0,bands,false]
        const x=grid.get(...slice)
        const y=attentionBlock(g,x,w,time?timeFreq:bandFreq,count,time?frames:bands)
        g.free(x)
        if(!time)add(g,y,i,count,bands,residuals[layer+1])
        grid.transfer(true,y,...slice)
        g.free(y)
        g.submit()
        // Limit queued work. Also gives the worker time to process pause requests.
        if(Math.floor(i/size)%3===2)await g.sync()
      }
      await g.sync()
      g.destroy(...Object.values(w))
      g.trim()
    }
  }
  g.destroy(timeFreq,bandFreq)
}

// Splitting the pass boundary is lossless up to float32 rounding: the second
// estimate equals the original mixture minus the first after consistency.
export async function separate(g,reader,audio,length,pooled,initial,pass0,config,tick,save){
  const report=(title,f)=>tick(title,f)
  const r=await adapters(g,reader,pooled,ceil(length/441),(i,n)=>report('Condicionamiento',.01*i/n))
  const grid=new Grid(g,config.compact)
  const size=config.compact?2:4
  let estimate=initial
  for(let pass=pass0;pass<3;pass++){
    const spec=spectrum(audio,estimate)
    await compress(g,reader,grid,spec,r[0],pass,p=>report('Análisis espectral',.01+.09*p),size)
    await axial(g,reader,grid,r,(layer,time,f)=>report('Capa '+(layer+1)+' de 8 · '+(time?'tiempo':'bandas'),
      .1+.8*(2*layer+(time?0:1)+f)/16),config.compact?.5:1)
    const rec=reconstruction(audio,spec)
    await expand(g,reader,grid,rec.apply,p=>report('Reconstrucción',.9+.1*p),size)
    estimate=rec.finish()
    await save(estimate,pass)
  }
  grid.close()
  g.destroy(...r)
}
export {add}
