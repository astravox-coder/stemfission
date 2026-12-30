// Audio encoder v1-Large. See LICENSE and LICENSE_PupuM2D.
import {rotary,patches} from './dsp.js'
import {ceil} from './gpu.js'

// Returns a temporary. Caller owns the input.
export function attentionBlock(g,x,w,freq,batch,length,encoder=false) {
  const m=batch*length,heads=encoder?16:8,hd=encoder?80:64,d=heads*hd
  const norm=g.norm(x,w,encoder?'attention_norm':'attention.norm',m,d,encoder?1e-5:1e-24)
  const qkv=g.linear(norm,w,encoder?'qkv':'attention.qkv',m,d,3*d)
  const gate=encoder?null:g.linear(norm,w,'attention.gate',m,d,heads)
  g.free(norm)
  g.call('rotate',[qkv,freq],m*d/2,d/2,hd/2,length)
  const attended=g.temp(m*d)
  g.dispatch('attend'+hd,encoder?[qkv,attended]:[qkv,gate,attended],[length,length,heads],ceil(length/32),heads,batch)
  g.free(qkv)
  if(gate)g.free(gate)
  const z=g.linear(attended,w,encoder?'attention_out':'attention.out',m,d,d,x)
  g.free(attended)
  const h=g.norm(z,w,encoder?'feed_forward_norm':'feed_forward.0',m,d,encoder?1e-5:1e-24)
  let up=g.linear(h,w,encoder?'feed_forward_in':'feed_forward.1',m,d,(encoder?8:4)*d,null,!encoder)
  g.free(h)
  if(encoder){
    const gated=g.temp(m*4*d)
    g.call('silu',[up,gated],m*d,d,1)
    g.free(up)
    up=gated
  }
  const out=g.linear(up,w,encoder?'feed_forward_out':'feed_forward.3',m,4*d,d,z)
  g.free(up,z)
  if(encoder)return out
  const y=g.norm(out,w,'norm',m,d)
  g.free(out)
  return y
}

export async function encode(g,reader,audio,length,tick=()=>{}){
  const patch=patches(audio,length)
  const tokens=patch.length/64
  const steps=tokens/8
  const freqs=g.upload(rotary(tokens,true))
  const image=g.upload(patch)
  const front=await g.group(reader,'',key=>!key.startsWith('blocks.'))
  const p=g.linear(image,front,'patch_embedding',tokens,64,1280)
  let x=g.norm(p,front,'patch_norm',tokens,1280,1e-5)
  g.free(p)
  const size=steps*1024
  const features=g.buffer(size*33)
  g.call('pool',[x,features],size,0)
  await g.sync()
  g.destroy(image)
  for(let layer=0;layer<32;layer++){
    tick(layer,32)
    const w=await g.group(reader,'blocks.'+layer+'.')
    let y=attentionBlock(g,x,w,freqs,1,tokens,true)
    g.free(x)
    if(layer===31){
      x=g.norm(y,front,'norm',tokens,1280,1e-5)
      g.free(y)
    }else x=y
    g.call('pool',[x,features],size,layer+1)
    await g.sync()
    g.destroy(...Object.values(w))
  }
  const pooled=await g.read(features)
  g.free(x)
  g.destroy(features,freqs,...Object.values(front))
  g.trim()
  if(!pooled.every(Number.isFinite))throw Error('El codificador produjo valores no válidos')
  return pooled
}

export async function adapters(g,reader,pooled,frames,tick=()=>{}) {
  const steps=pooled.length/(33*1024)
  const source=g.upload(pooled)
  const length=frames*1024
  const features=g.buffer(33*length)
  const w={'norm.weight':g.upload(new Float32Array(1024).fill(1)),'norm.bias':g.upload(new Float32Array(1024))}
  for(let layer=0;layer<33;layer++){
    const f=g.temp(length)
    g.call('interpolate',[source,f],length,steps,layer)
    const y=g.norm(f,w,'norm',frames,1024,1e-5)
    g.copy(y,features,length,0,layer*length)
    g.free(f,y)
  }
  await g.sync()
  g.destroy(source,...Object.values(w))
  const residuals=[]
  for(let i=0;i<9;i++){
    tick(i,9)
    const a=await g.group(reader,'adapters.'+i+'.')
    const mix=g.temp(length)
    g.call('featureMix',[features,a.layer_weight,a.layer_bias,mix],length)
    const x=g.linear(mix,a,'proj_in',frames,1024,512,null,true)
    const z=g.linear(x,a,'proj_out',frames,512,512)
    const out=g.buffer(frames*512)
    g.call('depthwise',[z,a['conv.weight'],a['conv.bias'],out],frames*512)
    residuals.push(out)
    g.free(mix,x,z)
    await g.sync()
    g.destroy(...Object.values(a))
  }
  g.destroy(features)
  g.trim()
  return residuals
}
