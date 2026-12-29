/**
 * Nano3D Unified Core WGSL Shader Module (WebGPU 1.0, 0 optional extensions required):
 * - GPU Mipmap Gen, Two-Level Instance->Cluster Culling + Exact Full-Active-Bone Convex AABB
 * - Non-Uniform & Negative Scale Safe Backface Cone Culling, Winding Flip & Cofactor Normal Matrix
 * - Conservative Two-Phase Reverse-Z Hi-Z Occlusion + Bounded Indirect Queues + Alpha-Mask Cutout
 * - Multi-Cascade Shadow Support (1 or 3 CSM layers, Zenith-safe) + 8-tap Vogel PCF
 * - Visibility Buffer + Fullscreen Analytic-Derivative GGX PBR + Emissive Map + IEC sRGB / HDR Resolve
 */

export const SHADER_CORE = /* wgsl */ `
struct FU{vp:mat4x4f,pvp:mat4x4f,ivp:mat4x4f,csm:array<mat4x4f,3>,cs:vec4f,fp:array<vec4f,6>,ct:vec4f,sp:vec4f,sd:vec4f,sc:vec4f,cnt:vec4u,hz:vec4u}
struct PV{x:f32,y:f32,z:f32,j:u32,w:u32}
struct CM{a0:vec4f,a1:vec4f,co:vec4u,ex:vec4u}
struct BB{mn:vec4f,mx:vec4f}
struct MM{ls:vec4u,lc:vec4u,lr:vec4f,cf:vec4f}
struct ID{m:mat4x4f,i:vec4u}
struct MD{bc:vec4f,er:vec4f,pp:vec4f,tl:vec4i}
struct PL{pr:vec4f,ci:vec4f}
struct MB{it:array<MD,128>}
struct LB{it:array<PL,64>}
struct WB{mn:vec3f,mx:vec3f}
struct VO{@builtin(position)p:vec4f,@location(0)@interpolate(flat)v:u32}
struct VM{@builtin(position)p:vec4f,@location(0)@interpolate(flat)v:u32,@location(1)u:vec2f,@location(2)@interpolate(flat)m:u32}
struct PR{w:vec4f,u:vec2f,m:u32,t:u32,ok:bool}

@group(0)@binding(0)var<uniform>f:FU;
@group(0)@binding(0)var sD:texture_depth_2d;
@group(0)@binding(0)var sH:texture_2d<f32>;
@group(0)@binding(1)var dH:texture_storage_2d<r32float,write>;
@group(0)@binding(1)var dC:texture_storage_2d<rgba8unorm,write>;

@group(0)@binding(1)var<storage,read>mp:array<PV>;
@group(0)@binding(2)var<storage,read>mc:array<vec4u>;
@group(0)@binding(3)var<storage,read>mi:array<u32>;
@group(0)@binding(4)var<storage,read>cls:array<CM>;
@group(0)@binding(5)var<storage,read>ins:array<ID>;
@group(0)@binding(6)var<storage,read>bm:array<mat4x4f>;
@group(0)@binding(7)var<storage,read>dq:array<vec2u>;
@group(0)@binding(8)var<uniform>mt:MB;
@group(0)@binding(9)var<uniform>lt:LB;

@group(0)@binding(1)var<storage,read>cq:array<vec2u>;
@group(0)@binding(2)var<storage,read>ms:array<MM>;
@group(0)@binding(3)var<storage,read>bb:array<BB>;
@group(0)@binding(7)var<storage,read_write>vq:array<vec2u>;
@group(0)@binding(8)var<storage,read_write>ca:array<atomic<u32>>;
@group(0)@binding(9)var<storage,read_write>wq:array<vec2u>;
@group(0)@binding(10)var<storage,read_write>da:array<u32>;
@group(0)@binding(11)var hz:texture_2d<f32>;

@group(1)@binding(0)var<uniform>cp:vec4u;
@group(1)@binding(0)var vt:texture_2d<u32>;
@group(1)@binding(1)var ta:texture_2d_array<f32>;
@group(1)@binding(2)var ts:sampler;
@group(1)@binding(3)var st:texture_depth_2d_array;
@group(1)@binding(4)var ss:sampler_comparison;

fn s8(v:u32)->f32{let b=i32(v&255u);return f32(select(b,b-256,b>=128))/127.0;}
fn md(m:mat4x4f)->f32{return dot(m[0].xyz,cross(m[1].xyz,m[2].xyz));}
fn sm(p:PV,so:u32)->mat4x4f{
  if(so==~0u){return mat4x4f(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1);}
  var m=mat4x4f();
  for(var k=0u;k<4u;k++){
    let w=f32((p.w>>(k*8u))&255u)/255.0;
    if(w>0.0){m+=bm[so+((p.j>>(k*8u))&255u)]*w;}
  }
  return m;
}
fn tg(u:vec2f,l:i32,x:vec2f,y:vec2f)->vec4f{return textureSampleGrad(ta,ts,u,l,x,y);}

@compute @workgroup_size(64)
fn ic(@builtin(global_invocation_id) g:vec3u){
  let id=g.x;if(id>=f.cnt.x){return;}
  let it=ins[id];if((it.i.w&1u)==0u){return;}
  let m=ms[it.i.x];
  let wc=(it.m*vec4f(m.cf.xyz,1.0)).xyz;
  let s=max(length(it.m[0].xyz),max(length(it.m[1].xyz),length(it.m[2].xyz)));
  let d=length(f.ct.xyz-wc);
  if(m.ls.w!=~0u&&it.i.y==~0u&&d>=m.lr.z*s){atomicAdd(&ca[23],1u);return;}
  let th=max(0.5,f32((f.hz.y>>8u)&255u)*0.1);
  let px=(f.sp.y*0.866)/max(d-m.lr.w*s,0.25);
  var l=0u;
  if(m.lc.w>1u&&m.lr.x*s*px<th){l=1u;}
  if(m.lc.w>2u&&m.lr.y*s*px<th){l=2u;}
  atomicAdd(&ca[20u+l],1u);
  let cs=m.ls[l];let cc=m.lc[l];
  let b=atomicAdd(&ca[15],cc);
  for(var c=0u;c<cc;c++){let q=b+c;if(q<f.hz.w){wq[q]=vec2u(id,cs+c);}}
}
@compute @workgroup_size(1)
fn p1(){
  let n=min(atomicLoad(&ca[15]),f.hz.w);atomicStore(&ca[15],n);
  let gr=(n+63u)/64u;
  da[0]=gr;da[1]=1u;da[2]=1u;da[6]=gr;da[7]=1u;da[8]=1u;
}
@compute @workgroup_size(1)
fn p2(){
  let n=min(atomicLoad(&ca[19]),f.hz.w);atomicStore(&ca[19],n);
  da[3]=(n+63u)/64u;da[4]=1u;da[5]=1u;
}

fn xb(m:mat4x4f,mn:vec3f,mx:vec3f)->WB{
  let c=(mn+mx)*0.5;let e=(mx-mn)*0.5;
  let wc=(m*vec4f(c,1.0)).xyz;
  let we=abs(m[0].xyz)*e.x+abs(m[1].xyz)*e.y+abs(m[2].xyz)*e.z;
  return WB(wc-we,wc+we);
}
fn cb(it:ID,cl:CM)->WB{
  let so=it.i.y;let bc=cl.co.w;
  if(so==~0u||bc==0u){return xb(it.m,cl.a0.xyz,cl.a1.xyz);}
  var mn=vec3f(1e20);var mx=vec3f(-1e20);
  for(var i=0u;i<bc;i++){
    let b=bb[cl.co.z+i];
    let w=xb(it.m*bm[so+bitcast<u32>(b.mn.w)],b.mn.xyz,b.mx.xyz);
    mn=min(mn,w.mn);mx=max(mx,w.mx);
  }
  return WB(mn,mx);
}
fn ft(w:WB)->bool{
  for(var i=0u;i<6u;i++){
    let pl=f.fp[i];
    let p=vec3f(select(w.mn.x,w.mx.x,pl.x>=0.0),select(w.mn.y,w.mx.y,pl.y>=0.0),select(w.mn.z,w.mx.z,pl.z>=0.0));
    if(dot(pl.xyz,p)+pl.w<0.0){return false;}
  }
  return true;
}
fn bc(it:ID,cl:CM,w:WB)->bool{
  if(it.i.y!=~0u||cl.ex.y!=0u){return false;}
  let l0=dot(it.m[0].xyz,it.m[0].xyz);let l1=dot(it.m[1].xyz,it.m[1].xyz);let l2=dot(it.m[2].xyz,it.m[2].xyz);
  if(md(it.m)<=0.0||max(l0,max(l1,l2))>min(l0,min(l1,l2))*1.02){return false;}
  let pk=cl.co.y;let r=i32((pk>>24u)&255u);let cs=select(r,r-256,r>=128);
  if(cs>=127){return false;}
  let wa=normalize((it.m*vec4f(s8(pk),s8(pk>>8u),s8(pk>>16u),0.0)).xyz);
  let c=(w.mn+w.mx)*0.5;let rd=length(w.mx-c);let tc=f.ct.xyz-c;let d=length(tc);
  if(d<=rd*1.05){return false;}
  return dot(tc,wa)<-(f32(cs)/127.0*d+rd);
}
fn bx(w:WB,c:u32)->vec3f{return vec3f(select(w.mn.x,w.mx.x,(c&1u)!=0u),select(w.mn.y,w.mx.y,(c&2u)!=0u),select(w.mn.z,w.mx.z,(c&4u)!=0u));}
fn ho(w:WB,vp:mat4x4f)->bool{
  let hw=f32(f.cnt.z);let hh=f32(f.cnt.w);if(hw<2.0||hh<2.0){return false;}
  var mn=vec2f(1.0);var mx=vec2f(0.0);var mz=0.0;
  for(var c=0u;c<8u;c++){
    let cl=vp*vec4f(bx(w,c),1.0);
    if(cl.w<=0.05||cl.z>=cl.w){return false;}
    let n=cl.xyz/cl.w;let u=vec2f(n.x*0.5+0.5,0.5-n.y*0.5);
    mn=min(mn,u);mx=max(mx,u);mz=max(mz,n.z);
  }
  mn=clamp(mn,vec2f(0.0),vec2f(1.0));mx=clamp(mx,vec2f(0.0),vec2f(1.0));
  let mip=clamp(i32(ceil(log2(max(1.0,max((mx.x-mn.x)*hw,(mx.y-mn.y)*hh))))),0,i32(f.hz.x)-1);
  let d0=vec2i(textureDimensions(hz,mip));
  let q0=clamp(vec2i(floor(mn*vec2f(d0))),vec2i(0),d0-vec2i(1));
  let q1=clamp(vec2i(floor(mx*vec2f(d0))),vec2i(0),d0-vec2i(1));
  let d=min(min(textureLoad(hz,q0,mip).r,textureLoad(hz,vec2i(q1.x,q0.y),mip).r),min(textureLoad(hz,vec2i(q0.x,q1.y),mip).r,textureLoad(hz,q1,mip).r));
  return mz+0.0001<d;
}
fn qa(k:u32,cap:u32)->u32{let s=atomicAdd(&ca[k],1u);if(s>=cap){atomicMin(&ca[k],cap);}return s;}

@compute @workgroup_size(64)
fn c1(@builtin(global_invocation_id) g:vec3u){
  let i=g.x;if(i>=atomicLoad(&ca[15])){return;}
  let pr=cq[i];let it=ins[pr.x];let cl=cls[pr.y];let am=cl.ex.y;
  if(am==2u){return;}
  let w=cb(it,cl);
  if(!ft(w)||bc(it,cl,w)){atomicAdd(&ca[25],1u);return;}
  let cap=f.hz.z-65536u;
  if(am==1u){let l=qa(29u,16384u);if(l<16384u){vq[f.hz.z-16384u+l]=pr;}return;}
  if(ho(w,f.pvp)){let l=qa(19u,f.hz.w);if(l<f.hz.w){vq[f.hz.z+l]=pr;}atomicAdd(&ca[24],1u);return;}
  let l=qa(1u,cap);if(l<cap){vq[l]=pr;}
}
@compute @workgroup_size(64)
fn c2(@builtin(global_invocation_id) g:vec3u){
  let i=g.x;if(i>=atomicLoad(&ca[19])){return;}
  let pr=vq[f.hz.z+i];let w=cb(ins[pr.x],cls[pr.y]);
  if(!ho(w,f.vp)){let l=qa(5u,49152u);if(l<49152u){vq[f.hz.z-65536u+l]=pr;}atomicAdd(&ca[26],1u);}
}
@compute @workgroup_size(64)
fn sc(@builtin(global_invocation_id) g:vec3u){
  let i=g.x;if(i>=atomicLoad(&ca[15])){return;}
  let pr=cq[i];let it=ins[pr.x];if((it.i.w&2u)==0u){return;}
  let cl=cls[pr.y];if(cl.ex.y==2u){return;}
  let w=cb(it,cl);let vp=f.csm[cp.x];
  var mn=vec3f(1e9);var mx=vec3f(-1e9);
  for(var c=0u;c<8u;c++){let lp=(vp*vec4f(bx(w,c),1.0)).xyz;mn=min(mn,lp);mx=max(mx,lp);}
  if(mx.x<-1.0||mn.x>1.0||mx.y<-1.0||mn.y>1.0||mx.z<0.0||mn.z>1.0){return;}
  let l=qa(cp.y,cp.w);if(l<cp.w){vq[cp.z+l]=pr;}
}

@compute @workgroup_size(8,8)
fn hc(@builtin(global_invocation_id) g:vec3u){
  let dd=textureDimensions(dH);if(g.x>=dd.x||g.y>=dd.y){return;}
  let ds=textureDimensions(sD);let q0=(g.xy*ds)/dd;
  let q1=min(ds,max(q0+vec2u(1u),((g.xy+vec2u(1u))*ds+dd-vec2u(1u))/dd));
  var d=1.0;
  for(var y=q0.y;y<q1.y;y++){for(var x=q0.x;x<q1.x;x++){d=min(d,textureLoad(sD,vec2u(x,y),0));}}
  textureStore(dH,g.xy,vec4f(d));
}
@compute @workgroup_size(8,8)
fn hr(@builtin(global_invocation_id) g:vec3u){
  let dd=textureDimensions(dH);if(g.x>=dd.x||g.y>=dd.y){return;}
  let ds=textureDimensions(sH);let p=g.xy*2u;
  let q1=min(ds,select(p+vec2u(2u),ds,g.xy+vec2u(1u)==dd));
  var d=1.0;
  for(var y=p.y;y<q1.y;y++){for(var x=p.x;x<q1.x;x++){d=min(d,textureLoad(sH,vec2u(x,y),0).r);}}
  textureStore(dH,g.xy,vec4f(d));
}
@compute @workgroup_size(8,8)
fn mg(@builtin(global_invocation_id) g:vec3u){
  let dd=textureDimensions(dC);if(g.x>=dd.x||g.y>=dd.y){return;}
  let ds=textureDimensions(sH);let p=g.xy*2u;let q=min(p+vec2u(1u),ds-vec2u(1u));
  textureStore(dC,g.xy,(textureLoad(sH,p,0)+textureLoad(sH,vec2u(q.x,p.y),0)+textureLoad(sH,vec2u(p.x,q.y),0)+textureLoad(sH,q,0))*0.25);
}

fn pl(sl:u32,vi:u32)->PR{
  let pr=dq[sl];let it=ins[pr.x];let cl=cls[pr.y];let tl=vi/3u;
  if(tl>=bitcast<u32>(cl.a0.w)){return PR(vec4f(0.0),vec2f(0.0),0u,0u,false);}
  let k=vi-tl*3u;let c=mc[mi[cl.co.x+tl*3u+select(k,3u-k,md(it.m)<0.0&&k>0u)]];
  let q=mp[c.x];let wp=it.m*(sm(q,it.i.y)*vec4f(q.x,q.y,q.z,1.0));
  return PR(wp,bitcast<vec2f>(c.zw),select(it.i.z,bitcast<u32>(cl.a1.w),it.i.z==~0u),tl,true);
}
@vertex fn vv(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->VO{
  let sl=cp.z+ii;let p=pl(sl,vi);
  if(!p.ok){return VO(vec4f(0.0),~0u);}
  return VO(f.vp*p.w,(sl<<7u)|p.t);
}
@fragment fn vf(i:VO)->@location(0)u32{return i.v;}
@vertex fn mv(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->VM{
  let sl=cp.z+ii;let p=pl(sl,vi);
  if(!p.ok){return VM(vec4f(0.0),~0u,vec2f(0.0),0u);}
  return VM(f.vp*p.w,(sl<<7u)|p.t,p.u,p.m);
}
@fragment fn mf(i:VM)->@location(0)u32{
  let dx=dpdx(i.u);let dy=dpdy(i.u);let m=mt.it[min(i.m,127u)];var a=m.bc.a;
  if(m.tl.x>=0){a*=tg(i.u,m.tl.x,dx,dy).a;}
  if(a<m.pp.z){discard;}
  return i.v;
}
@vertex fn shv(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->@builtin(position)vec4f{
  let p=pl(cp.z+ii,vi);if(!p.ok){return vec4f(0.0);}
  return f.csm[cp.x]*p.w;
}

@vertex fn rv(@builtin(vertex_index) vi:u32)->@builtin(position)vec4f{
  return vec4f(f32(i32(vi&1u)*4-1),f32(i32(vi>>1u)*4-1),0.0,1.0);
}
fn s2l(c:vec3f)->vec3f{return pow(max(c,vec3f(0.0)),vec3f(2.2));}
fn dn(pk:u32)->vec3f{
  var x=s8(pk);var y=s8(pk>>8u);let z=1.0-abs(x)-abs(y);
  if(z<0.0){let ox=(1.0-abs(y))*select(-1.0,1.0,x>=0.0);y=(1.0-abs(x))*select(-1.0,1.0,y>=0.0);x=ox;}
  return normalize(vec3f(x,y,z));
}
fn dt0(n:vec3f,pk:u32)->vec4f{
  let tb=(pk>>16u)&255u;let a0=(f32(tb&127u)/127.0)*6.283185;let sh=select(1.0,-1.0,(tb&128u)!=0u);
  let s=select(-1.0,1.0,n.z>=0.0);let a=-1.0/(s+n.z);let b=n.x*n.y*a;
  return vec4f(normalize(vec3f(1.0+s*n.x*n.x*a,s*b,-s*n.x)*cos(a0)+vec3f(b,s+n.y*n.y*a,-n.y)*sin(a0)),sh);
}
fn sky(d:vec3f)->vec3f{
  let s=normalize(f.sd.xyz);let k=clamp(f.sd.w*0.28,0.08,1.0);
  let h=mix(vec3f(0.06,0.1,0.2),mix(vec3f(0.36,0.52,0.72),f.sc.rgb*0.85,clamp((1.0-s.y*2.1)*k,0.0,1.0)),k);
  let c=select(mix(vec3f(0.05),h,clamp(d.y*5.0+1.0,0.0,1.0)),mix(h,vec3f(0.08,0.2,0.46)*k,pow(max(d.y,0.0),0.55)),d.y>=0.0);
  let g=max(dot(d,s),0.0);
  return c+f.sc.rgb*(pow(g,18.0)*0.42+pow(g,384.0)*5.5)*k;
}
fn gx(N:vec3f,V:vec3f,L:vec3f,al:vec3f,ro:f32,me:f32)->vec3f{
  let nl=max(dot(N,L),0.0);if(nl<=0.0){return vec3f(0.0);}
  let H=normalize(V+L);let nv=max(dot(N,V),0.001);let nh=max(dot(N,H),0.0);
  let F0=mix(vec3f(0.04),al,me);let F=F0+(1.0-F0)*pow(1.0-max(dot(H,V),0.0),5.0);
  let a=max(0.045,ro*ro);let a2=a*a;let d=nh*nh*(a2-1.0)+1.0;
  let D=a2/(3.141593*d*d+1e-6);let k=(ro+1.0)*(ro+1.0)*0.125;
  let G=(nv/(nv*(1.0-k)+k))*(nl/(nl*(1.0-k)+k));
  return ((vec3f(1.0)-F)*(1.0-me)*al*0.31831+(D*G*F)/max(4.0*nv*nl,0.001))*nl;
}
fn sl0(wp:vec3f,N:vec3f,L:vec3f,ly:i32,px:vec2f)->f32{
  let s0=1.0-max(dot(N,L),0.0);let bi=max(0.0012,(0.0032+f32(ly)*0.0018)*s0);
  let lp=f.csm[ly]*vec4f(wp+N*(0.035+f32(ly)*0.045),1.0);
  let uv=vec2f(lp.x*0.5+0.5,0.5-lp.y*0.5);let z=lp.z-bi;
  if(uv.x<0.0||uv.x>1.0||uv.y<0.0||uv.y>1.0||z<0.0||z>1.0){return 1.0;}
  let rd=(1.65+f32(ly)*0.45)/f32(textureDimensions(st).x);
  let rt=fract(sin(dot(px,vec2f(12.9898,78.233)))*43758.5)*6.283185;
  var s=0.0;
  for(var i=0;i<8;i++){
    let r=sqrt((f32(i)+0.5)/8.0)*rd;let th=f32(i)*2.399963+rt;
    s+=textureSampleCompareLevel(st,ss,uv+vec2f(cos(th),sin(th))*r,ly,z);
  }
  return s*0.125;
}
fn ac(x:vec3f)->vec3f{
  let a=clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),vec3f(0.0),vec3f(1.0));
  return select(1.055*pow(a,vec3f(1.0/2.4))-0.055,a*12.92,a<=vec3f(0.0031308));
}
fn hc0(id:u32)->vec3f{
  var h=id*747796405u+2891336453u;h=((h>>((h>>28u)+4u))^h)*277803737u;h=(h>>22u)^h;
  return vec3f(f32(h&255u),f32((h>>8u)&255u),f32((h>>16u)&255u))/255.0;
}
fn pu(l1:f32,l2:f32,w0:f32,w1:f32,w2:f32,u0:vec2f,u1:vec2f,u2:vec2f)->vec2f{
  let l0=1.0-l1-l2;return (u0*l0*w0+u1*l1*w1+u2*l2*w2)/max(1e-8,l0*w0+l1*w1+l2*w2);
}

@fragment fn rf(@builtin(position) fc:vec4f)->@location(0)vec4f{
  let vis=textureLoad(vt,vec2u(fc.xy),0).r;
  let fl=f.hz.y;let dbg=fl&15u;let hdr=(fl&16u)!=0u;
  let np=vec2f(fc.x*f.sp.z*2.0-1.0,1.0-fc.y*f.sp.w*2.0);
  if(vis==~0u){
    let wN=f.ivp*vec4f(np,1.0,1.0);let wF=f.ivp*vec4f(np,0.001,1.0);
    let s=sky(normalize(wF.xyz/wF.w-wN.xyz/wN.w));
    return vec4f(select(ac(s),s,hdr),1.0);
  }
  let pr=dq[vis>>7u];let it=ins[pr.x];let cl=cls[pr.y];let bi=cl.co.x+(vis&127u)*3u;
  let m0=it.m[0].xyz;let m1=it.m[1].xyz;let m2=it.m[2].xyz;
  let cf0=cross(m1,m2);let det=dot(m0,cf0);let sg=select(1.0,-1.0,det<0.0);
  let nm=mat3x3f(cf0*sg,cross(m2,m0)*sg,cross(m0,m1)*sg);
  let s1=select(1u,2u,det<0.0);
  let c0=mc[mi[bi]];let c1=mc[mi[bi+s1]];let c2=mc[mi[bi+(3u-s1)]];
  let q0=mp[c0.x];let q1=mp[c1.x];let q2=mp[c2.x];let so=it.i.y;
  let M0=sm(q0,so);let M1=sm(q1,so);let M2=sm(q2,so);
  let w0=(it.m*(M0*vec4f(q0.x,q0.y,q0.z,1.0))).xyz;
  let w1=(it.m*(M1*vec4f(q1.x,q1.y,q1.z,1.0))).xyz;
  let w2=(it.m*(M2*vec4f(q2.x,q2.y,q2.z,1.0))).xyz;
  let k0=f.vp*vec4f(w0,1.0);let k1=f.vp*vec4f(w1,1.0);let k2=f.vp*vec4f(w2,1.0);
  let i0=1.0/k0.w;let i1=1.0/k1.w;let i2=1.0/k2.w;
  let n0=k0.xy*i0;let e0=k1.xy*i1-n0;let e1=k2.xy*i2-n0;
  let dt=e0.x*e1.y-e0.y*e1.x;let id=select(0.0,1.0/dt,abs(dt)>1e-12);
  let d=np-n0;let l1=(d.x*e1.y-d.y*e1.x)*id;let l2=(e0.x*d.y-e0.y*d.x)*id;let l0=1.0-l1-l2;
  let ws=max(1e-8,l0*i0+l1*i1+l2*i2);let b0=l0*i0/ws;let b1=l1*i1/ws;let b2=l2*i2/ws;
  let u0=bitcast<vec2f>(c0.zw);let u1=bitcast<vec2f>(c1.zw);let u2=bitcast<vec2f>(c2.zw);
  let uv=u0*b0+u1*b1+u2*b2;let kz=id*2.0*f.sp.z;let kw=id*2.0*f.sp.w;
  let ux=pu(l1+e1.y*kz,l2-e0.y*kz,i0,i1,i2,u0,u1,u2)-uv;
  let uy=pu(l1+e1.x*kw,l2-e0.x*kw,i0,i1,i2,u0,u1,u2)-uv;
  let wp=w0*b0+w1*b1+w2*b2;
  let vn0=dn(c0.y);let vn1=dn(c1.y);let vn2=dn(c2.y);
  var N=normalize(nm*((M0*vec4f(vn0,0.0)).xyz*b0+(M1*vec4f(vn1,0.0)).xyz*b1+(M2*vec4f(vn2,0.0)).xyz*b2));
  let t0=dt0(vn0,c0.y);let t1=dt0(vn1,c1.y);let t2=dt0(vn2,c2.y);
  var T=normalize((it.m*vec4f((M0*vec4f(t0.xyz,0.0)).xyz*b0+(M1*vec4f(t1.xyz,0.0)).xyz*b1+(M2*vec4f(t2.xyz,0.0)).xyz*b2,0.0)).xyz);
  T=normalize(T-N*dot(N,T));let B=cross(N,T)*(t0.w*sg);
  let mat=mt.it[min(select(it.i.z,bitcast<u32>(cl.a1.w),it.i.z==~0u),127u)];
  var al=mat.bc.rgb;
  if(mat.tl.x>=0){al*=s2l(tg(uv,mat.tl.x,ux,uy).rgb);}
  if(mat.tl.y>=0){
    let nr=tg(uv,mat.tl.y,ux,uy);
    let ns=(select(nr.xy,vec2f(nr.a,nr.g),(fl&32u)!=0u)*2.0-1.0)*mat.pp.y;
    N=normalize(T*ns.x+B*ns.y+N*sqrt(max(0.0,1.0-dot(ns,ns))));
  }
  var ao=1.0;var ro=mat.er.w;var me=mat.pp.x;
  if(mat.tl.z>=0){let o=tg(uv,mat.tl.z,ux,uy);ao=o.r;ro=clamp(ro*o.g,0.04,1.0);me=clamp(me*o.b,0.0,1.0);}
  var em=mat.er.rgb;let et=(mat.tl.w>>3)-1;
  if(et>=0){em*=s2l(tg(uv,et,ux,uy).rgb);}
  let vd=length(f.ct.xyz-wp);
  var ly=0;if(f.cs.w>1.5){ly=select(select(2,1,vd<f.cs.y),0,vd<f.cs.x);}
  if(dbg==1u){return vec4f(hc0(pr.y*19u+pr.x*7u),1.0);}
  if(dbg==2u){return vec4f(N*0.5+0.5,1.0);}
  if(dbg==3u){return vec4f(mix(al,array<vec3f,3>(vec3f(1,.35,.2),vec3f(.2,.9,.3),vec3f(.2,.5,1))[ly],0.45),1.0);}
  if(dbg==4u){return vec4f(mix(al,array<vec3f,3>(vec3f(.14,.9,.38),vec3f(.98,.8,.14),vec3f(.98,.32,.12))[min(cl.ex.z,2u)],0.62),1.0);}
  let V=(f.ct.xyz-wp)/max(vd,1e-4);let L=normalize(f.sd.xyz);
  var col=gx(N,V,L,al,ro,me)*f.sc.rgb*f.sd.w*sl0(wp,N,L,ly,fc.xy);
  let pc=min(f.cnt.y,64u);
  for(var li=0u;li<pc;li++){
    let pl0=lt.it[li];let tl=pl0.pr.xyz-wp;let d2=dot(tl,tl);let r=pl0.pr.w;
    if(d2<r*r){let ds=sqrt(d2);col+=gx(N,V,tl/max(ds,1e-4),al,ro,me)*pl0.ci.rgb*pl0.ci.w*pow(clamp(1.0-ds/r,0.0,1.0),2.0)/(d2+0.15);}
  }
  let sf=mix(vec3f(0.11,0.12,0.14),vec3f(0.32,0.42,0.58),N.y*0.5+0.5);
  let F0=mix(vec3f(0.04),al,me);
  let Fa=F0+(max(vec3f(1.0-ro),F0)-F0)*pow(1.0-max(dot(N,V),0.0),5.0);
  col+=((vec3f(1.0)-Fa)*(1.0-me)*al*sf+Fa*mix(sky(reflect(-V,N)),sf,ro*ro)*(1.0-ro*0.55))*ao*f.sc.w+em;
  let fg=clamp((vd-135.0)/400.0,0.0,0.85);
  col=mix(col,sky(-V),fg*fg);
  return vec4f(select(ac(col),col,hdr),1.0);
}
`;
