import {backup,resumeBackup} from './backup.js'
import {ROOT,dir,remove,put,read} from './storage.js'
import {installed,install,total} from './download.js'
import {checkDevice,create,list,runJob,space,summary} from './jobs.js'
const send=(type,data={})=>postMessage({type,...data})
let controller
async function action({cmd,id,files,input},signal){
  const root=await dir(await navigator.storage.getDirectory(),ROOT)
  const models=await dir(root,'models'), jobs=await dir(root,'jobs')
  const progress=(fraction,message)=>{signal.throwIfAborted();send('progress',{fraction,message})}
  switch(cmd){
    case 'inspect':break
    case 'check': {
      await put(root,'test',new Uint8Array([7,8,9]))
      if((await read(root,'test'))[2]!==9)throw Error('No se pudo verificar el almacenamiento privado.')
      await remove(root,'test')
      const result=await checkDevice((i,n)=>progress(i/n,'Comprobando WebGPU · '+(i+1)+'/'+n))
      send('tested',result)
      break
    }
    case 'download':
      if(!files)await space(total-(await installed(models)).bytes+32e6)
      await install(models,files,signal,(n,k,a)=>progress(n/total,(a?'Reintentando':'Verificando')+' '+k+' · '+(n/1e9).toFixed(2).replace('.',',')+' / 4,14 GB'))
      break
    case 'verify':{
      const {bytes}=await installed(models,true,(n,k)=>progress(n/total,'Verificando '+k))
      send('notice',{message:bytes===total?'Todos los pesos coinciden con los oficiales.':'Faltan bloques. Continúa la descarga para repararlos.'})
      break
    }
    case 'backup':{
      const file=await backup(jobs,id,f=>progress(f,'Preparando la copia del proyecto'))
      send('backup',{file})
      break
    }
    case 'recover':{
      const s=await resumeBackup(jobs,input,f=>progress(f,'Verificando y recuperando la copia'))
      send('selected',{id:s.id})
      send('notice',{message:'Copia recuperada como proyecto independiente.'})
      break
    }
    case 'import':{
      const s=await create(jobs,input,f=>progress(f,'Guardando el audio en este dispositivo'))
      send('selected',{id:s.id})
      break
    }
    case 'delete': await remove(jobs,id);break
    case 'clear': await remove(root,'models');break
    case 'start':case 'one':
      await runJob(jobs,models,id,signal,e=>send('step',e),cmd==='one')
      break
    default:throw Error('Acción desconocida.')
  }
}
async function status(){
  const root=await dir(await navigator.storage.getDirectory(),ROOT)
  const model=await installed(await dir(root,'models'))
  const jobs=(await list(await dir(root,'jobs'))).map(summary)
  send('status',{jobs,model,gpu:!!navigator.gpu})
}
onmessage=async({data})=>{
  if(data.cmd==='pause'){controller?.abort();return}
  if(controller)return
  controller=new AbortController()
  try{
    const run=async lock=>{
      if(!lock)throw Error('Ya hay otra ventana procesando. Vuelve a ella o ciérrala.')
      try{await action(data,controller.signal)}
      finally{await status()}
    }
    if(navigator.locks)await navigator.locks.request(ROOT,{ifAvailable:true},run)
    else await run(true)
  }catch(e){
    if(controller.signal.aborted||e.name==='AbortError')send('paused')
    else send('failure',{message:e.name==='QuotaExceededError'?'Se agotó el espacio de la app. Libera espacio y reanuda.':e.message||String(e)})
  }finally{controller=null;send('idle')}
}
