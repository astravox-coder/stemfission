// Port of the v1-Large front end and iterative reconstruction (see LICENSE).
// Stereo PCM is interleaved. Spectra use frame, frequency, source, channel, real/imag.
export const RATE=44100, CHUNK=8*RATE, STEP=2*RATE, FRAMES=801, BINS=1025
export const f32=n=>new Float32Array(n)
export const reflect=(i,n)=>i<0?-i:i>=n?2*n-2-i:i
export const mixInfo=n=>{
  const pad=n>2*(CHUNK-STEP)?CHUNK-STEP:0
  return {pad,count:Math.ceil((n+pad)/STEP)}
}
export function bounds(n,idx) {
  const {pad}=mixInfo(n)
  const start=idx*STEP-pad
  return {start,length:Math.min(CHUNK,n+pad-start)}
}
// Read only a bounded part of the mix, applying reflection before the encoder.
export function getChunk(n,idx,read) {
  const {start,length}=bounds(n,idx)
  const a=Math.max(0,Math.min(start,reflect(start+length-1,n)))
  const b=Math.min(n,Math.max(start+length,reflect(start,n)+1))
  const pcm=read(a,b-a), out=f32(2*CHUNK)
  for(let i=0;i<length;i++){
    const j=(reflect(i+start,n)-a)*2
    out[2*i]=pcm[j];out[2*i+1]=pcm[j+1]
  }
  if(length>CHUNK/2) for(let i=length;i<CHUNK;i++){
    const j=2*reflect(i,length)
    out[i*2]=out[j];out[i*2+1]=out[j+1]
  }
  return {audio:out,length,start}
}
export function blendWeight(i,n,first,last) {
  const fade=CHUNK/10
  return !first && i<fade?i/(fade-1):!last && i>=n-fade?(n-1-i)/(fade-1):1
}

function bessel(x){
  let v=1, term=1
  for(let i=1;i<=30;i++){term*=x*x/(4*i*i);v+=term}
  return v
}
// Sinc interpolation with the same lowpass widths and roll-off as the reference.
export function resampler(src,dst,mel=false){
  const width=mel?6:64, cutoff=Math.min(1,dst/src)*(mel?.99:.95)
  const reach=Math.ceil(width/cutoff), weights=new Map(), denom=bessel(14.77)
  function taps(phase){
    if(weights.has(phase)) return weights.get(phase)
    const w=new Float64Array(reach*2+1)
    for(let i=-reach;i<=reach;i++){
      const t=(i-phase/dst)*cutoff
      if(Math.abs(t)>width)continue
      const win=mel?Math.cos(Math.PI*.5*t/width)**2:bessel(14.77*Math.sqrt(1-(t/width)**2))/denom
      w[i+reach]=cutoff*win*(t===0?1:Math.sin(t*Math.PI)/(t*Math.PI))
    }
    if(weights.size<4096)weights.set(phase,w)
    return w
  }
  return {reach,run(input,channels=2,start=0,count=Math.ceil(input.length/channels*dst/src),base=0){
    if(src===dst) return input.slice((start-base)*channels,(start-base+count)*channels)
    const result=f32(count*channels)
    for(let i=0;i<count;i++){
      const pos=(start+i)*src, c=Math.floor(pos/dst)-base-reach
      const w=taps(pos%dst)
      const lo=Math.max(0,-c), hi=Math.min(w.length,input.length/channels-c)
      for(let ch=0;ch<channels;ch++){
        let sum=0
        for(let j=lo;j<hi;j++)sum+=input[(c+j)*channels+ch]*w[j]
        result[i*channels+ch]=sum
      }
    }
    return result
  }}
}

class Fourier {
  constructor(n){
    this.n=n
    this.re=new Float64Array(n);this.im=new Float64Array(n)
    this.cos=new Float64Array(n);this.sin=new Float64Array(n)
    this.w=new Float64Array(n);this.rev=new Uint32Array(n)
    for(let i=0;i<n;i++){
      this.cos[i]=Math.cos(Math.PI*2*i/n);this.sin[i]=Math.sin(Math.PI*2*i/n)
      this.w[i]=.5-.5*this.cos[i]
      this.rev[i]=(this.rev[i>>1]>>1)+((i&1)?n/2:0)
    }
  }
  run(inverse=false){
    const {n,re,im,cos,sin,rev}=this
    for(let i=0;i<n;i++){
      const j=rev[i]
      if(i<j){
        const a=re[i],b=im[i]
        re[i]=re[j];im[i]=im[j];re[j]=a;im[j]=b
      }
    }
    for(let h=1;h<n;h*=2){
      const stride=n/(2*h)
      for(let g=0;g<n;g+=2*h)for(let i=g,k=0;i<g+h;i++,k+=stride){
        const j=i+h,c=cos[k],s=inverse?sin[k]:-sin[k]
        const a=re[j]*c-im[j]*s,b=re[j]*s+im[j]*c
        re[j]=re[i]-a;im[j]=im[i]-b;re[i]+=a;im[i]+=b
      }
    }
  }
  window(audio,base,stride,ch){
    for(let i=0;i<this.n;i++)this.re[i]=this.w[i]*audio[reflect(i+base,audio.length/stride)*stride+ch]
    this.im.fill(0);this.run()
  }
}
function melFilters(){
  const slope=Math.log(6.4)/27, max=15+Math.log(12)/slope
  const hz=Array.from({length:130},(_,i)=>{
    const mel=max*i/129
    return mel<15?mel*200/3:1000*Math.exp(slope*(mel-15))
  })
  return Array.from({length:128},(_,m)=>{
    const a=hz[m],b=hz[m+1],c=hz[m+2], list=[]
    for(let i=0;i<=512;i++){
      const freq=24000*i/1024
      if(freq>a&&freq<c)list.push([i,Math.min((freq-a)/(b-a),(c-freq)/(c-b))*2/(c-a)])
    }
    return list
  })
}
export function patches(audio,length){
  const mono=f32(length)
  for(let i=0;i<length;i++)mono[i]=(audio[2*i]+audio[2*i+1])*.5
  let x=resampler(RATE,24000,true).run(mono,1)
  if(x.length<960){const z=f32(960);z.set(x);x=z}
  const fft=new Fourier(1024), filters=melFilters(),mag=f32(513)
  const steps=Math.floor(x.length/960), result=f32(steps*8*64)
  for(let t=0;t<steps*4;t++){
    fft.window(x,t*240-392,1,0)
    for(let b=0;b<=512;b++)mag[b]=Math.sqrt(fft.re[b]**2+fft.im[b]**2+1e-9)
    for(let m=0;m<128;m++){
      let sum=0
      for(const [i,w] of filters[m])sum+=mag[i]*w
      const index=((t>>2)*8+(m>>4))*64+(t%4)*16+m%16
      result[index]=(Math.log(Math.max(1e-5,sum))+4.089994845986366)/2.0242277159094813
    }
  }
  return result
}
export function rotary(length,encoder=false){
  const d=encoder?80:64, result=f32(length*d)
  for(let i=0;i<length;i++)for(let j=0;j<d/2;j++){
    const axis=j<20?(length===8?-1:2*Math.floor(i/8)/(length/8-1)-1):2*(i%8)/7-1
    const a=encoder?axis*Math.PI*112**((j%20)/19):i*10000**(-2*j/64)
    result[i*d+2*j]=Math.cos(a);result[i*d+2*j+1]=Math.sin(a)
  }
  return result
}
export function spectrum(input,estimate){
  const fft=new Fourier(2048), other=f32(input.length)
  for(let i=0;i<input.length;i++)other[i]=estimate?input[i]-estimate[i]:input[i]*.5
  const spec=f32(FRAMES*BINS*8)
  for(let t=0;t<FRAMES;t++)for(let c=0;c<4;c++){
    fft.window(c<2&&estimate?estimate:other,t*441-1024,2,c%2)
    for(let k=0,o=(t*BINS)*8+c*2;k<BINS;k++,o+=8){
      spec[o]=fft.re[k];spec[o+1]=fft.im[k]
    }
  }
  return spec
}
export function reconstruction(input,spec){
  const fft=new Fourier(2048), weights=new Float64Array(CHUNK), sum=new Float64Array(CHUNK*2)
  function apply(masks,start,frames){
    for(let t=start;t<start+frames;t++){
      const offset=t*441-1024
      for(let i=Math.max(0,-offset);i<Math.min(CHUNK-offset,2048);i++)weights[offset+i]+=fft.w[i]**2
      for(let ch=0;ch<2;ch++){
        // Consistency projection: output0 + (mix - output0 - output1) / 2.
        for(let k=0;k<BINS;k++){
          let r=0,im=0
          for(let src=0;src<2;src++){
            const j=src*2+ch,p=((t-start)*BINS+k)*16+j,s=(t*BINS+k)*8+j*2
            const a=masks[p]-masks[p+4],b=masks[p+8]-masks[p+12]
            r+=a*spec[s]-b*spec[s+1]; im+=b*spec[s]+a*spec[s+1]
          }
          fft.re[k]=r;fft.im[k]=im
          if(k>0&&k<1024){fft.re[2048-k]=r;fft.im[2048-k]=-im}
        }
        fft.run(true)
        for(let i=Math.max(0,-offset);i<Math.min(CHUNK-offset,2048);i++)sum[(offset+i)*2+ch]+=fft.re[i]*fft.w[i]
      }
    }
  }
  function finish(){
    const out=f32(input.length)
    for(let i=0;i<out.length;i++){
      out[i]=.5*(input[i]+sum[i]/(2048*weights[i>>1]))
      if(!Number.isFinite(out[i])) throw Error('Se detectó un resultado no finito. El último paso no se ha guardado.')
    }
    return out
  }
  return {apply,finish}
}
