import {kernels} from './shaders.js'

export const ceil=Math.ceil
export const bits=x=>new Uint32Array(new Float32Array([x]).buffer)[0]
const capacity=1024

export class GPU {
  static async open(tick=()=>{}) {
    const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
    if(!adapter) throw Error('WebGPU no está disponible en el trabajador. Actualiza iPadOS y usa Safari en HTTPS.')
    const device=await adapter.requestDevice()
    const g=new GPU(device)
    try{
      let i=0
      for(const [name,code] of Object.entries(kernels)){
        tick(i++,Object.keys(kernels).length)
        const module=device.createShaderModule({label:name,code})
        try{
          g.pipelines[name]=await device.createComputePipelineAsync({label:name,layout:'auto',compute:{module,entryPoint:'main'}})
        } catch(e){
          const messages=(await module.getCompilationInfo?.())?.messages||[]
          throw Error(name+': '+(messages[0]?.message||e.message))
        }
      }
      g.check()
      return g
    }catch(e){g.close();throw e}
  }
  constructor(device){
    this.device=device
    this.q=device.queue
    this.pipelines={}
    this.pool=[];this.live=new Set()
    this.usage=0;this.peak=0
    this.records=new Uint32Array(64*capacity)
    this.params=device.createBuffer({size:this.records.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST})
    this.index=0
    this.empty=this.upload(new Float32Array(4))
    device.onuncapturederror=e=>{this.error??=e.error.message||'Fallo de WebGPU'}
    device.lost.then(info=>{this.error??='Se perdió la GPU. '+info.message})
  }
  check(){if(this.error) throw Error(this.error)}
  buffer(n,label='',mappedAtCreation=false){
    this.check()
    const size=n*4
    if(!Number.isSafeInteger(size) || size<=0 || size>this.device.limits.maxStorageBufferBindingSize) throw Error('Bloque GPU inválido: '+size)
    const b=this.device.createBuffer({label,size,mappedAtCreation,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST})
    this.usage+=size;this.peak=Math.max(this.peak,this.usage)
    return b
  }
  upload(a,label){
    const b=this.buffer(a.length,label)
    this.q.writeBuffer(b,0,a)
    return b
  }
  destroy(...buffers){
    for(const b of buffers)if(b){this.usage-=b.size;b.destroy()}
  }
  // Reuse occurs only between ordered GPU commands. CPU writes use separate buffers.
  temp(n){
    let match=-1
    for(let i=0;i<this.pool.length;i++){
      const b=this.pool[i]
      if(b.size>=n*4 && (match<0||b.size<this.pool[match].size))match=i
    }
    const b=match<0?this.buffer(n,'temporary'):this.pool.splice(match,1)[0]
    this.live.add(b)
    return b
  }
  free(...buffers){
    for(const b of buffers){
      if(!this.live.delete(b))throw Error('Buffer temporal no válido')
      this.pool.push(b)
    }
  }
  trim(){
    if(this.index) throw Error('Comandos sin enviar')
    this.destroy(...this.pool);this.pool=[]
  }
  dispatch(name,bind,args,nx,ny=1,nz=1){
    this.check()
    if(this.index>=capacity)this.submit()
    const pipeline=this.pipelines[name]
    if(!this.enc)this.enc=this.device.createCommandEncoder()
    const offset=this.index++*256
    this.records.set(args,offset/4)
    const entries=[{binding:0,resource:{buffer:this.params,offset,size:64}}]
    bind.forEach((buffer,i)=>entries.push({binding:i+1,resource:{buffer:buffer||this.empty}}))
    const group=this.device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries})
    // Dispatches are separate usage scopes in WebGPU. Keep a single compute
    // encoder open until a copy or submit, including between dependent kernels.
    const pass=this.pass??=this.enc.beginComputePass()
    pass.setPipeline(pipeline);pass.setBindGroup(0,group)
    pass.dispatchWorkgroups(nx,ny,nz)
  }
  call(name,bind,n,...args){
    this.dispatch(name,bind,[n,...args],ceil(n/128))
  }
  endPass(){
    if(this.pass){this.pass.end();this.pass=null}
  }
  copy(a,b,n,from=0,to=0){
    this.endPass()
    if(!this.enc)this.enc=this.device.createCommandEncoder()
    this.enc.copyBufferToBuffer(a,from*4,b,to*4,n*4)
  }
  submit(){
    if(!this.enc)return
    this.endPass()
    if(this.index)this.q.writeBuffer(this.params,0,this.records.buffer,0,this.index*256)
    this.q.submit([this.enc.finish()])
    this.enc=null;this.index=0
    this.check()
  }
  async sync(){
    this.submit()
    await this.q.onSubmittedWorkDone()
    this.check()
  }
  async read(b,n=b.size/4,offset=0){
    const size=n*4
    const staging=this.device.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
    try{
      this.copy(b,staging,n,offset);this.submit()
      await staging.mapAsync(GPUMapMode.READ)
      this.check()
      return new Float32Array(staging.getMappedRange().slice(0))
    }finally{staging.destroy()}
  }
  close(){this.device.destroy()}
  linear(x,w,key,m,k,n,skip=null,gelu=false){
    const a=w[key+'.weight'],bias=w[key+'.bias']
    if(!a || a.size!==n*k*4 || k%4 || n%4)throw Error('Dimensiones de '+key+' incorrectas')
    const y=this.temp(m*n)
    this.dispatch('linear',[x,a,bias,skip,y],[m,n,k/4,+!!bias,+!!skip,+gelu],ceil(n/64),ceil(m/64))
    return y
  }
  norm(x,w,key,m,d,eps=1e-24){
    const weight=w[key+'.weight'], bias=w[key+'.bias']
    if(!weight || weight.size!==d*4) throw Error('Norma incorrecta '+key)
    const y=this.temp(m*d)
    this.dispatch('norm',[x,weight,bias,y],[d,+!!bias,bits(eps)],m)
    return y
  }
  async group(reader,prefix,select=()=>true) {
    const w={}
    try{
      for(const name of Object.keys(reader.index)){
        if(!name.startsWith(prefix)||!select(name))continue
        // Fill the mapped upload allocation directly from OPFS. This avoids an
        // extra 52 MB JS array and a second copy for each large projection.
        const n=reader.index[name].slice(1).reduce((a,b)=>a*b,1)
        const b=this.buffer(n,name,true)
        w[name.slice(prefix.length)]=b
        try{
          const mapped=new Float32Array(b.getMappedRange())
          const data=await reader.tensor(name,mapped)
          if(data!==mapped)mapped.set(data)
        } finally {b.unmap()}
      }
      return w
    } catch(e){this.destroy(...Object.values(w));throw e}
  }
}
