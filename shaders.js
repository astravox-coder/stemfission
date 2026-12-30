// All computation and reductions use float32. Dimensions are runtime uniforms.
// Input/weight matrices are row-major. Bindings prefixed '+' are writable.
export const kernels={}
function kernel(name,bindings,code){
  const vars=bindings.split(' ').map((str,i)=>{
    const [key,type='f32']=str.replace('+','').split(':')
    return '@group(0) @binding('+(i+1)+') var<storage, '+(str[0]=='+'?'read_write':'read')+'> '+key+': array<'+type+'>;'
  })
  kernels[name]=`
  struct Params { a:vec4u, b:vec4u, c:vec4u, d:vec4u }
  @group(0) @binding(0) var<uniform> p:Params;
  ${vars.join('\n')}
  ${code}`
}

// 64 x 64 x 16 tiles. 256 threads multiply 4x4 subtiles using vec4 dots.
kernel('linear','x:vec4f w:vec4f bias:vec4f skip:vec4f +y:vec4f',`
var<workgroup> aa:array<vec4f,256>;
var<workgroup> bb:array<vec4f,256>;
fn gelu(x0:vec4f)->vec4f {
  let a=abs(x0)*0.7071067811865476;
  let t=1.0/(1.0+0.3275911*a);
  let erf=1.0-(((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t)*exp(-a*a);
  return 0.5*x0*(1.0+sign(x0)*erf);
}
fn finish(v:vec4f,i:u32,j:u32)->vec4f {
  var r=v;
  if(p.a.w!=0u){r+=bias[j];}
  if(p.b.x!=0u){r+=skip[i];}
  if(p.b.y!=0u){r=gelu(r);}
  return r;
}
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_id) t:vec3u,
        @builtin(local_invocation_index) id:u32) {
  let m=p.a.x; let n=p.a.y; let k=p.a.z;
  let r0=wg.y*64u; let c0=wg.x*64u;
  let row=r0+t.y*4u; let col=c0+t.x*4u;
  var v0=vec4f(0); var v1=vec4f(0); var v2=vec4f(0); var v3=vec4f(0);
  for(var j=0u;j<k;j+=4u){
    let kk=j+id%4u; let lane=id/4u;
    var ax=vec4f(0); var bx=vec4f(0);
    if(kk<k && r0+lane<m){ax=x[(r0+lane)*k+kk];}
    if(kk<k && c0+lane<n){bx=w[(c0+lane)*k+kk];}
    aa[id]=ax; bb[id]=bx;
    workgroupBarrier();
    for(var l=0u;l<4u;l++){
      let a=t.y*16u+l; let b=t.x*16u+l;
      let t0=aa[a];let t1=aa[a+4u];let t2=aa[a+8u];let t3=aa[a+12u];
      let u0=bb[b];let u1=bb[b+4u];let u2=bb[b+8u];let u3=bb[b+12u];
      v0+=vec4f(dot(t0,u0),dot(t0,u1),dot(t0,u2),dot(t0,u3));
      v1+=vec4f(dot(t1,u0),dot(t1,u1),dot(t1,u2),dot(t1,u3));
      v2+=vec4f(dot(t2,u0),dot(t2,u1),dot(t2,u2),dot(t2,u3));
      v3+=vec4f(dot(t3,u0),dot(t3,u1),dot(t3,u2),dot(t3,u3));
    }
    workgroupBarrier();
  }
  if(col>=n){return;}
  let j=col/4u;let stride=n/4u;let i=row*stride+j;
  if(row<m){y[i]=finish(v0,i,j);}
  if(row+1u<m){y[i+stride]=finish(v1,i+stride,j);}
  if(row+2u<m){y[i+stride*2u]=finish(v2,i+stride*2u,j);}
  if(row+3u<m){y[i+stride*3u]=finish(v3,i+stride*3u,j);}
}`)

kernel('norm','x w bias +y',`
var<workgroup> partial:array<f32,64>;
fn reduce(v:f32,l:u32)->f32{
  partial[l]=v;workgroupBarrier();
  for(var s=32u;s>0u;s/=2u){
    if(l<s){partial[l]+=partial[l+s];}
    workgroupBarrier();
  }
  let r=partial[0];workgroupBarrier();return r;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
  let d=p.a.x;let offset=g.x*d;
  var mean=0.0;
  if(p.a.y!=0u){
    var sum=0.0;
    for(var i=l;i<d;i+=64u){sum+=x[offset+i];}
    mean=reduce(sum,l)/f32(d);
  }
  var squares=0.0;
  for(var i=l;i<d;i+=64u){let a=x[offset+i]-mean;squares+=a*a;}
  let inv=inverseSqrt(reduce(squares,l)/f32(d)+bitcast<f32>(p.a.z));
  for(var i=l;i<d;i+=64u){
    var a=(x[offset+i]-mean)*inv*w[i];
    if(p.a.y!=0u){a+=bias[i];}
    y[offset+i]=a;
  }
}`)

kernel('silu','x:vec4f +y:vec4f',`
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;if(i>=p.a.x){return;}
 let d=p.a.y; let base=(i/d)*d*2u+i%d;
 let a=x[base];let b=x[base+d];
 let gate=select(b,a,p.a.z==1u);
 y[i]=(gate/(1.0+exp(-gate)))*select(a,b,p.a.z==1u);
}`)

kernel('rotate','+x:vec2f freqs:vec2f',`
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;if(i>=p.a.x){return;}
 let d=p.a.y; let j=(i/d)*3u*d+i%d;
 let f=freqs[((i/d)%p.a.w)*p.a.z+(i%p.a.z)];
 let a=x[j]; let b=x[j+d];
 x[j]=vec2f(a.x*f.x-a.y*f.y,a.x*f.y+a.y*f.x);
 x[j+d]=vec2f(b.x*f.x-b.y*f.y,b.x*f.y+b.y*f.x);
}`)

// Exact online softmax. The 32 adjacent queries of a threadgroup share the same
// key/value addresses. Never allocate an N x N score matrix. Different head
// widths are specialized at build time to avoid dynamically indexed private arrays.
for(const width of [24,64,80]){
  const spectral=width===24, gated=width===64
  const vecs=width/4
  const repeat=fn=>Array.from({length:vecs},(_,i)=>fn(i)).join('\n')
  kernel('attend'+width,'kv:vec4f '+(spectral?'query:vec4f bias ':gated?'gate ':'')+'+y:vec4f',`
  @compute @workgroup_size(32)
  fn main(@builtin(global_invocation_id) g:vec3u){
    let q=g.x;let h=g.y;let batch=g.z;
    let nq=p.a.x;let nk=p.a.y;let heads=p.a.z;let d=${vecs}u;
    if(q>=nq){return;}
    let token=batch*nq+q;
    let outBase=(token*heads+h)*d;
    let qBase=${spectral?'(h*nq+q)*d':'(token*3u*heads+h)*d'};
    ${repeat(i=>'let q'+i+'='+(spectral?'query':'kv')+'[qBase+'+i+'u];var a'+i+'=vec4f(0);')}
    var high=-1e30;var den=0.0;
    for(var j=0u;j<nk;j++){
      let kBase=${spectral?'((batch*nk+j)*heads+h)*2u*d':'((batch*nk+j)*3u*heads+heads+h)*d'};
      let vBase=kBase+${spectral?'d':'heads*d'};
      var score=0.0;
      ${repeat(i=>'score+=dot(q'+i+',kv[kBase+'+i+'u]);')}
      score*=${1/Math.sqrt(width)};
      ${spectral?'score+=bias[(h*nq+q)*nk+j];':''}
      let ratio=exp(-abs(score-high));
      let a=select(1.0,ratio,score>high);
      let b=select(ratio,1.0,score>high);
      high=max(high,score);den=den*a+b;
      ${repeat(i=>'a'+i+'=a'+i+'*a+kv[vBase+'+i+'u]*b;')}
    }
    let scale=${gated?'(1.0/(1.0+exp(-gate[token*heads+h])))':'1.0'}/den;
    ${repeat(i=>'y[outBase+'+i+'u]=a'+i+'*scale;')}
  }`)
}

// 3x3 im2col in PyTorch order [in, row, column]. Input contains a one-frame halo.
kernel('patches','x +y',`
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;if(i>=p.a.x){return;}
 let n=p.a.y;let d=p.a.z;let pixel=i/(d*9u);
 let t=i32(pixel/n)+i32(i%9u/3u)-1+i32(p.b.x);
 let f=i32(pixel%n)+i32(i%3u)-1;
 var v=0.0;
 if(t>=0 && t<i32(p.a.w) && f>=0 && f<i32(n)){
    v=x[(u32(t)*n+u32(f))*d+(i/9u)%d];
 }
 y[i]=v;
}`)

kernel('pool','x +features',`
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;if(i>=p.a.x){return;}
 var v=0.0;
 for(var j=0u;j<10u;j++){v+=x[i*10u+j];}
 features[p.a.y*p.a.x+i]=v*0.1;
}`)
// Each row of 1024 interpolated features has its own unweighted LayerNorm.
kernel('interpolate','features +y',`
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
 let i=g.x; if(i>=p.a.x){return;}
 let t=i/1024u;let j=i%1024u;let steps=p.a.y;
 let pos=clamp((f32(t)*240.0-479.5)/960.0,0.0,f32(steps-1u));
 let a=u32(pos);let b=min(a+1u,steps-1u);
 let base=steps*1024u*p.a.z;
 y[i]=mix(features[base+a*1024u+j],features[base+b*1024u+j],pos-f32(a));
}`)
kernel('featureMix','x w bias +y',`
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;if(i>=p.a.x){return;}
 var v=bias[i%1024u];
 for(var l=0u;l<33u;l++){v+=x[l*p.a.x+i]*w[l*1024u+i%1024u];}
 y[i]=v;
}`)
kernel('depthwise','x w bias +y',`
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;let c=i%512u;if(i>=p.a.x){return;}
 var sum=bias[c]+x[i]*w[c*3u+1u];
 if(i>=512u){sum+=x[i-512u]*w[c*3u];}
 if(i+512u<p.a.x){sum+=x[i+512u]*w[c*3u+2u];}
 y[i]=sum;
}`)
kernel('residual','+x:vec4f res:vec4f embedding:vec4f',`
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;if(i>=p.a.x){return;}
 let t=i/(128u*p.a.y)+p.a.z;let d=i%128u;
 var v=x[i];
 if(p.b.x!=0u){v+=embedding[(p.b.x-1u)*128u+d];}
 if(t<p.a.w){v+=res[t*128u+d];}
 x[i]=v;
}`)

// The activation grid lives in bounded strips. Gather/scatter entire time
// sequences or entire frames. No axial attention context is ever truncated.
for(const packed of [false,true])for(const scatter of [false,true]){
 const dtype=packed?'vec2u':'vec4f'
 kernel((scatter?'store':'load')+(packed?'16':'32'),scatter?'tile:vec4f +grid:'+dtype:'grid:'+dtype+' +tile:vec4f',`
 @compute @workgroup_size(128)
 fn main(@builtin(global_invocation_id) g:vec3u){
   let i=g.x;if(i>=p.a.x){return;}
   let t=(i/128u)/p.a.y;let b=(i/128u)%p.a.y;
   let gc=((p.a.z+t)*p.a.w+p.b.x+b)*128u+i%128u;
   let order=select(t*p.a.y+b,b*p.b.z+t,p.b.w!=0u);
   let tc=(p.b.y+order)*128u+i%128u;
   ${scatter?packed?'let v=tile[tc];grid[gc]=vec2u(pack2x16float(v.xy),pack2x16float(v.zw));':'grid[gc]=tile[tc];'
      :packed?'let v=grid[gc];tile[tc]=vec4f(unpack2x16float(v.x),unpack2x16float(v.y));':'tile[tc]=grid[gc];'}
 }`)
}
