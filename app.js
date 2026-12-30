import {tracks,label,wavInfo} from './audio.js'
import {base,total} from './download.js'
import {models as modelsForUI} from './weights.js'
import {ROOT} from './storage.js'

const $=id=>document.getElementById(id)
const text=(id,value)=>$(id).textContent=value
const hide=(id,b=true)=>$(id).hidden=b
const fmt=n=>n.toLocaleString('es-ES',{minimumFractionDigits:2,maximumFractionDigits:2})
const fileSize=n=>fmt(n/1e9)+' GB'
const duration=sec=>Math.floor(sec/60)+':'+String(Math.floor(sec)%60).padStart(2,'0')
const time=ms=>ms<60000?Math.ceil(ms/1000)+' s':(ms>=3600000?Math.floor(ms/3600000)+' h ':'')+Math.floor(ms/60000%60)+' min'
const percent=f=>Math.floor(f*1000)/10+' %'
const node=(type,content,cls)=>{
  const n=document.createElement(type)
  if(content)n.textContent=content
  if(cls)n.className=cls
  return n
}
let worker, busy='',wake,ready=false,available=false,checked=false,jobs=[],id,model
let urls=[],token=0
const stored=(key,value)=>{
  try{if(value==null)return localStorage.getItem(ROOT+key);localStorage.setItem(ROOT+key,value)}catch{}
}
id=stored('-selected')
const job=()=>jobs.find(s=>s.id===id)
function notice(message,error=false){
  $('notice').classList.toggle('error',error)
  text('notice',message);hide('notice',!message)
  if(message&&$('notice').getBoundingClientRect().bottom<0)$('notice').scrollIntoView({block:'center'})
}
function wave(){
  const c=$('wave'),w=c.clientWidth,h=c.clientHeight,r=Math.min(2,devicePixelRatio)
  if(!w||!h)return
  c.width=w*r;c.height=h*r
  const ctx=c.getContext('2d')
  ctx.scale(r,r)
  const bands=['#6944f3','#577ff4','#05aa9e','#fa814a']
  ctx.globalCompositeOperation='source-over'
  for(let k=3;k>=0;k--){
    const mid=h*(.51+.045*(k-1.5))
    const step=4.5
    ctx.strokeStyle=bands[k];ctx.lineCap='round';ctx.lineWidth=2.6
    for(let i=0;i<w/step;i++){
      const u=i*step/w,x=u*w
      const a=Math.exp(-(((u-.305-k*.136)*8.8)**2))
      const b=Math.exp(-(((u-.27-k*.14)*19)**2))
      const v=.13*Math.sin(u*90+k*21)+.07*Math.cos(u*149+k*10)+.14*Math.sin(i*9.11+k)+.66
      const y=mid+Math.sin(8*u+1.6*k)*h*.018
      const volume=(a*.33+b*.14+.055*Math.sin(u*Math.PI))*h*v
      ctx.globalAlpha=(.24+.76*a)*Math.sin(Math.PI*u)**.65
      ctx.beginPath();ctx.moveTo(x,y-volume);ctx.lineTo(x,y+volume*.94);ctx.stroke()
    }
  }
}
new ResizeObserver(wave).observe($('wave'))
function memory(){
  text('mode',$('compact').checked?'Guarda las activaciones entre capas en FP16. Conserva los pesos en FP32 y las tres pasadas de Highest.':'Usa FP32 también entre capas. Necesita unos 210 MB más de memoria para las activaciones.')
}
$('compact').checked=stored('-compact')!=='false'
$('compact').onchange=()=>{stored('-compact',String($('compact').checked));memory()}
memory()
function release(){
  for(const url of urls)URL.revokeObjectURL(url)
  urls=[]
}
async function showTracks(s){
  const serial=++token
  release()
  $('tracks').replaceChildren()
  $('tracks').classList.toggle('ready',!!s?.done)
  const palette=['#6944f3','#577ff4','#05aa9e','#f38145']
  let project
  if(s?.done){
    const root=await (await navigator.storage.getDirectory()).getDirectoryHandle(ROOT)
    project=await (await root.getDirectoryHandle('jobs')).getDirectoryHandle(s.id)
  }
  for(const k of tracks){
    if(serial!==token)return
    const el=node('div',null,'track')
    el.style.setProperty('--color',palette[tracks.indexOf(k)])
    el.append(node('i'),node('b',label[k]))
    if(project){
      const file=await (await project.getFileHandle(k+'.wav')).getFile()
      if(serial!==token)return
      const blob=file.slice(0,file.size,'audio/wav')
      const url=URL.createObjectURL(blob)
      urls.push(url)
      const audio=node('audio')
      audio.controls=true;audio.preload='none';audio.src=url
      audio.setAttribute('aria-label','Escuchar '+label[k])
      audio.onplay=()=>document.querySelectorAll('audio').forEach(a=>{if(a!==audio)a.pause()})
      const link=node('a','Guardar WAV')
      link.href=url
      link.download=s.name.replace(/\.[^.]+$/,'')+'-'+k+'.wav'
      el.append(audio,link)
      if(ios&&navigator.canShare){
        const shareFile=new File([blob],link.download,{type:'audio/wav'})
        if(navigator.canShare({files:[shareFile]})){
          const share=node('button','Compartir','link')
          share.onclick=async()=>{
            try{await navigator.share({files:[shareFile]})}
            catch(e){if(e.name!=='AbortError')notice('Usa «Guardar WAV» para exportar esta pista.',true)}
          }
          el.append(share)
        }
      }
    }
    $('tracks').append(el)
  }
}
function displayStep(s,f=0,msg=''){
  const total=s.count*10, n=Math.floor(s.unit/10)
  const fraction=Math.min(1,(s.unit+f)/total)
  const done=s.done
  text('position',done?'4 WAV estéreo · 32 bits flotantes':'Ventana '+Math.min(n+1,s.count)+' de '+s.count)
  text('percent',percent(fraction))
  $('jobBar').value=fraction
  text('phase',msg||(done?'Archivos listos para guardar':s.unit===total?'Falta exportar':s.unit?'Último paso guardado · '+s.unit+' de '+total:'Listo para comenzar'))
  hide('peak',!s.peak)
  if(s.peak)text('peak','Máximo de búferes WebGPU · '+Math.ceil(s.peak/1e6)+' MB (excluye el sistema y Safari)')
  text('eta',done?'Tiempo de cálculo · '+time(s.elapsed):n?'Tiempo activo · '+time(s.elapsed)+' · Restante estimado ≈ '+time(s.elapsed/Math.max(1,s.unit)*(total-s.unit)):'La estimación aparecerá tras la primera ventana.')
}
function show(){
  const s=job()
  hide('empty',!!s);hide('project',!s);hide('options',!!s)
  hide('history',!jobs.length)
  if(s){
    text('status',s.done?'Completado':s.unit?'En pausa':'Audio guardado')
    text('filename',s.name)
    text('meta',duration(s.samples/s.rate)+' · '+s.rate.toLocaleString('es-ES')+' Hz · '+(s.compact?'Memoria reducida':'FP32 completo'))
    displayStep(s)
    hide('actions',s.done);hide('backup',s.done)
    hide('one',s.unit>=s.count*10||s.count===1)
    text('start',s.unit===s.count*10?'Exportar WAV':s.unit?'Continuar':'Separar pistas')
    $('one').disabled=!ready||!available
    $('start').disabled=s.unit<s.count*10&&(!ready||!available)
    text('hint',s.done?'Guarda una copia en Archivos antes de borrar el proyecto.':s.unit===s.count*10?'Vuelve a generar los cuatro WAV desde las ventanas guardadas.':!ready?'Completa la descarga del modelo para empezar.':!available?'WebGPU requiere Safari con iPadOS 26 o posterior.':'Mantén la app visible. La prueba de una ventana se guarda y cuenta para el resultado final.')
  }
  showTracks(s).catch(e=>notice(e.message,true))
  $('projects').replaceChildren()
  for(const j of jobs){
    const el=node('div',null,'entry'+(j.id===id?' active':''))
    const button=node('button',null,'item')
    button.append(node('b',j.name),node('small',duration(j.samples/j.rate)+' · '+(j.done?'Completado':j.unit+' / '+j.count*10+' pasos guardados')))
    button.onclick=()=>select(j.id)
    const del=node('button','Borrar','link danger')
    del.onclick=()=>{
      if(confirm('¿Borrar «'+j.name+'», su avance y las pistas locales?'))run('delete',{id:j.id})
    }
    el.append(button,del)
    $('projects').append(el)
  }
}
function select(value){id=value;stored('-selected',value);show()}
function modelView(bytes){
  $('modelBar').value=bytes/total
  text('modelInfo',fileSize(bytes)+' de 4,14 GB')
  text('modelStatus',ready?'Instalado':bytes?'Parcial':'Sin instalar')
  $('modelStatus').classList.toggle('done',ready)
  $('download').querySelector('span').textContent=bytes?'Continuar descarga':'Descargar modelo'
  hide('download',ready)
  $('verify').disabled=!bytes
  $('clear').disabled=!bytes
}
async function storage(){
  try{
    const e=await navigator.storage.estimate()
    text('storage',e.quota?fileSize(Math.max(0,e.quota-e.usage)):'Sin estimación')
    const yes=await navigator.storage.persisted?.()
    text('persist',yes?'Persistentes':'Sujetos a limpieza')
    hide('protect',yes||!navigator.storage.persist)
  }catch{text('storage','Sin estimación')}
}
async function protect(){
  try{await navigator.storage.persist?.()}catch{}
  await storage()
}
async function power(){
  if(busy&&!wake&&document.visibilityState==='visible'){
    try{
      const lock=await navigator.wakeLock?.request('screen')
      if(!busy){await lock?.release();return}
      wake=lock
      lock?.addEventListener('release',()=>{if(wake===lock)wake=null})
    }catch{}
  }
}
document.addEventListener('visibilitychange',power)
function active(cmd){
  busy=cmd
  hide('busy',!cmd||cmd==='inspect')
  document.body.classList.toggle('working',!!cmd)
  $('pause').disabled=false
  hide('pause',!['start','one','download','verify','import','check','backup','recover'].includes(cmd))
  text('pause',['import','verify','check','backup','recover'].includes(cmd)?'Cancelar':'Pausar')
  if(cmd){power();text('message','Preparando…');$('workBar').removeAttribute('value')}
  else{wake?.release();wake=null;storage()}
}
function attach(){
  worker=new Worker('./worker.js',{type:'module'})
  worker.onerror=e=>{
    notice('No se pudo iniciar el motor local. '+(e.message||'Abre la página por HTTPS en Safari actualizado.'),true)
    worker.terminate();worker=null;active('')
  }
  worker.onmessage=({data:d})=>{
    switch(d.type){
      case 'progress':
        text('message',d.message);$('workBar').value=d.fraction
        if(busy==='download')modelView(Math.round(d.fraction*total))
        break
      case 'step':
        text('status',d.state.done?'Completado':'Procesando')
        text('message',d.message)
        $('workBar').value=d.f
        displayStep({...d.state,peak:Math.max(d.state.peak||0,d.peak||0)},d.f,d.message)
        break
      case 'status':
        jobs=d.jobs;model=d.model;ready=model.bytes===total;available=d.gpu
        if(!job()&&id!=='')id=jobs[0]?.id
        text('gpu',available?(checked?'Verificado':'Disponible'):'No disponible')
        modelView(model.bytes);show()
        if(!available&&busy==='inspect')notice('WebGPU no está disponible en el trabajador. Usa Safari actualizado en iPadOS 26 o posterior.',true)
        break
      case 'tested':
        checked=true
        notice('WebGPU y el almacenamiento local pasaron la prueba básica. Prueba una ventana para medir el modelo completo.')
        break
      case 'backup':{
        const a=$('saveBackup')
        a.href=URL.createObjectURL(d.file)
        a.download=d.file.name
        text('archiveInfo',d.file.name+' · '+Math.ceil(d.file.size/1e6)+' MB')
        $('archive').showModal()
        break
      }
      case 'selected':id=d.id;stored('-selected',d.id);break
      case 'notice':notice(d.message);break
      case 'failure':notice(d.message,true);break
      case 'paused':notice('Operación detenida. Se conserva el progreso confirmado.');break
      case 'idle':active('');break
    }
  }
}
function run(cmd,data={},transfer=[]){
  if(busy)return
  notice('')
  if(!navigator.storage?.getDirectory){
    notice('Se requiere almacenamiento OPFS. Usa Safari por HTTPS fuera del modo privado.',true)
    text('gpu',navigator.gpu?'Sin comprobar':'No disponible')
    text('modelInfo','No se puede usar el almacenamiento local.')
    text('modelStatus','No disponible')
    for(const name of ['pick','download','test','local','clear','verify','recover'])$(name).disabled=true
    return
  }
  try{
    if(!worker)attach()
    active(cmd)
    worker.postMessage({cmd,...data},transfer)
  }catch(e){active('');notice(e.message,true)}
}
async function importAudio(file){
  if(!file||busy||!navigator.storage?.getDirectory)return
  if(file.name.toLowerCase().endsWith('.fission'))return run('recover',{input:file})
  active('decode')
  text('message','Abriendo el archivo…')
  notice('')
  try{
    const input={name:file.name,compact:$('compact').checked}
    const transfer=[]
    const info=await wavInfo(file)
    if(info){input.file=file;input.info=info}
    else{
      if(file.size>250e6)throw Error('Para archivos grandes usa un WAV PCM. Así se lee por partes.')
      const context=new OfflineAudioContext(2,1,44100)
      const decoded=await context.decodeAudioData(await file.arrayBuffer())
      if(decoded.numberOfChannels>2)throw Error('Elige audio mono o estéreo.')
      input.info={rate:decoded.sampleRate,samples:decoded.length}
      input.left=decoded.getChannelData(0).slice()
      transfer.push(input.left.buffer)
      if(decoded.numberOfChannels===2){input.right=decoded.getChannelData(1).slice();transfer.push(input.right.buffer)}
    }
    active('')
    run('import',{input},transfer)
  }catch(e){active('');notice('No se pudo abrir el archivo. '+e.message,true)}
}
$('backup').onclick=()=>run('backup',{id})
$('recover').onclick=()=>$('backupInput').click()
$('backupInput').onchange=e=>{const file=e.target.files[0];e.target.value='';if(file)run('recover',{input:file})}
$('archive').onclose=()=>{const a=$('saveBackup');URL.revokeObjectURL(a.href);a.removeAttribute('href')}
$('download').onclick=()=>{protect();run('download')}
$('test').onclick=()=>{protect();run('check')}
$('protect').onclick=async()=>{await protect();notice('Safari decide si concede persistencia. Si sigue pendiente, usa la app desde la pantalla de inicio.')}
$('verify').onclick=()=>run('verify')
$('clear').onclick=()=>{if(confirm('¿Borrar los pesos locales? Se conservarán los proyectos.'))run('clear')}
$('local').onclick=()=>$('files').click()
$('files').onchange=e=>{if(e.target.files.length)run('download',{files:[...e.target.files]});e.target.value=''}
$('audio').onchange=e=>{importAudio(e.target.files[0]);e.target.value=''}
$('pick').onclick=()=>$('audio').click()
$('new').onclick=$('add').onclick=()=>select('')
$('start').onclick=()=>run('start',{id})
$('one').onclick=()=>run('one',{id})
$('pause').onclick=()=>{worker?.postMessage({cmd:'pause'});$('pause').disabled=true;text('message','Cerrando el paso…')}
$('guide').onclick=$('help').onclick=()=>$('modal').showModal()
$('empty').ondragover=e=>{e.preventDefault();$('empty').classList.add('drag')}
$('empty').ondragleave=()=>$('empty').classList.remove('drag')
$('empty').ondrop=e=>{e.preventDefault();$('empty').classList.remove('drag');importAudio(e.dataTransfer.files[0])}
for(const [k,m] of Object.entries(modelsForUI)){
  const a=node('a',label[k]+' ↗')
  a.href=base+m.filename+'?download=true';a.target='_blank';a.rel='noopener'
  $('links').append(a)
}
const ios=/iPad|iPhone|iPod/.test(navigator.userAgent)||(navigator.platform==='MacIntel'&&navigator.maxTouchPoints>1)
hide('install',!ios||navigator.standalone||matchMedia('(display-mode: standalone)').matches)
text('version','0.3')
text('offline','Pendiente')
if('serviceWorker' in navigator){
  navigator.serviceWorker.register('./sw.js',{scope:'./'}).then(()=>navigator.serviceWorker.ready).then(()=>text('offline','Preparada')).catch(()=>text('offline','Solo en línea'))
}else text('offline','Sin soporte')
show();run('inspect')
