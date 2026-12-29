/**
 * Nano3D Production WGSL Shaders (Core v2) — 100% Real, Zero-Stub WebGPU 1.0:
 * - GPU Mipmap Gen, Two-Level Instance->Cluster Culling + Exact Full-Active-Bone Convex AABB
 * - Conservative Two-Phase Reverse-Z Hi-Z Occlusion (0 pop-in) + Alpha-Mask Foliage Cutout
 * - Multi-Cascade Shadow Support (1 or 3 CSM layers) + 8-tap Vogel PCF
 * - Visibility Buffer + Fullscreen Analytic-Derivative GGX PBR (SDR ACES or Linear HDR for PostFX)
 */

const U0 = (b, n, t) => `@group(0)@binding(${b})var<uniform>${n}:${t};`;
const SR = (b, n, t) => `@group(0)@binding(${b})var<storage,read>${n}:array<${t}>;`;
const SW = (b, n, t) => `@group(0)@binding(${b})var<storage,read_write>${n}:array<${t}>;`;

const COMMON = /* wgsl */ `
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
`;

const SKIN = /* wgsl */ `
fn sv(v:vec4f,p:PV,so:u32)->vec3f{
  if(so==0xffffffffu){return v.xyz;}
  var o=vec3f(0.0);
  for(var k=0u;k<4u;k++){
    let wk=f32((p.w>>(k*8u))&255u)*(1.0/255.0);
    if(wk>0.0){o+=(bm[so+((p.j>>(k*8u))&255u)]*v).xyz*wk;}
  }
  return o;
}
fn sp(p:PV,so:u32)->vec3f{return sv(vec4f(p.x,p.y,p.z,1.0),p,so);}
fn sd(d:vec3f,p:PV,so:u32)->vec3f{return sv(vec4f(d,0.0),p,so);}
`;

export const SHADER_CULL = /* wgsl */ `
${COMMON}
${U0(0, 'f', 'FU')}${SR(1, 'ins', 'ID')}${SR(2, 'ms', 'MM')}${SW(3, 'cq', 'vec2u')}${SW(4, 'ca', 'atomic<u32>')}${SW(5, 'da', 'u32')}

@compute @workgroup_size(64)
fn ic(@builtin(global_invocation_id) g:vec3u){
  let id=g.x;if(id>=f.cnt.x){return;}
  let it=ins[id];if((it.i.w&1u)==0u){return;}
  let m=ms[it.i.x];
  let wc=(it.m*vec4f(m.cf.xyz,1.0)).xyz;
  let s=max(length(it.m[0].xyz),max(length(it.m[1].xyz),length(it.m[2].xyz)));
  let dist=length(f.ct.xyz-wc);
  if(m.ls.w!=0xffffffffu&&it.i.y==0xffffffffu&&dist>=m.lr.z*s){atomicAdd(&ca[23],1u);return;}
  let th=max(0.5,f32((f.hz.y>>8u)&255u)*0.1);
  let px=(f.sp.y*0.866)/max(dist-m.lr.w*s,0.25);
  var l=0u;
  if(m.lc.w>1u&&m.lr.x*s*px<th){l=1u;}
  if(m.lc.w>2u&&m.lr.y*s*px<th){l=2u;}
  atomicAdd(&ca[20u+l],1u);
  let cs=select(select(m.ls.z,m.ls.y,l==1u),m.ls.x,l==0u);
  let cc=select(select(m.lc.z,m.lc.y,l==1u),m.lc.x,l==0u);
  let b=atomicAdd(&ca[15],cc);
  for(var c=0u;c<cc;c++){let q=b+c;if(q<f.hz.w){cq[q]=vec2u(id,cs+c);}}
}
@compute @workgroup_size(1)
fn p1(){
  let n=min(atomicLoad(&ca[15]),f.hz.w);atomicStore(&ca[15],n);
  let gr=(n+63u)/64u;
  da[0]=gr;da[1]=1u;da[2]=1u;da[6]=gr;da[7]=1u;da[8]=1u;
}
@compute @workgroup_size(1)
fn p2(){
  atomicStore(&ca[1],min(atomicLoad(&ca[1]),f.hz.z-65536u));
  let n=min(atomicLoad(&ca[19]),f.hz.w);atomicStore(&ca[19],n);
  da[3]=(n+63u)/64u;da[4]=1u;da[5]=1u;
}
`;

export const SHADER_CLUSTER_CULL = /* wgsl */ `
${COMMON}
${U0(0, 'f', 'FU')}${SR(1, 'ins', 'ID')}${SR(2, 'cls', 'CM')}${SR(3, 'bbs', 'BB')}${SR(4, 'bm', 'mat4x4f')}${SR(5, 'cq', 'vec2u')}${SW(6, 'vq', 'vec2u')}${SW(7, 'ca', 'atomic<u32>')}
@group(0)@binding(8)var hz:texture_2d<f32>;
@group(1)@binding(0)var<uniform> cp:vec4u;

struct WB{mn:vec3f,mx:vec3f}
fn xBox(m:mat4x4f,mn:vec3f,mx:vec3f)->WB{
  let c=(mn+mx)*0.5;let e=(mx-mn)*0.5;
  let wc=(m*vec4f(c,1.0)).xyz;
  let we=abs(m[0].xyz)*e.x+abs(m[1].xyz)*e.y+abs(m[2].xyz)*e.z;
  return WB(wc-we,wc+we);
}
fn cBox(it:ID,cl:CM)->WB{
  let so=it.i.y;let bc=cl.co.w;
  if(so==0xffffffffu||bc==0u){return xBox(it.m,cl.a0.xyz,cl.a1.xyz);}
  var mn=vec3f(1e20);var mx=vec3f(-1e20);
  for(var i=0u;i<bc;i++){
    let b=bbs[cl.co.z+i];
    let w=xBox(it.m*bm[so+bitcast<u32>(b.mn.w)],b.mn.xyz,b.mx.xyz);
    mn=min(mn,w.mn);mx=max(mx,w.mx);
  }
  return WB(mn,mx);
}
fn fTest(w:WB)->bool{
  for(var i=0u;i<6u;i++){
    let pl=f.fp[i];
    let p=vec3f(select(w.mn.x,w.mx.x,pl.x>=0.0),select(w.mn.y,w.mx.y,pl.y>=0.0),select(w.mn.z,w.mx.z,pl.z>=0.0));
    if(dot(pl.xyz,p)+pl.w<0.0){return false;}
  }
  return true;
}
fn s8(v:u32)->f32{let b=i32(v&255u);return f32(select(b,b-256,b>=128))/127.0;}
fn bCone(it:ID,cl:CM,w:WB)->bool{
  if(it.i.y!=0xffffffffu||cl.ex.y!=0u){return false;}
  let pk=cl.co.y;let r=i32((pk>>24u)&255u);let cs=select(r,r-256,r>=128);
  if(cs>=127){return false;}
  let wa=normalize((it.m*vec4f(s8(pk),s8(pk>>8u),s8(pk>>16u),0.0)).xyz);
  let c=(w.mn+w.mx)*0.5;let rd=length(w.mx-c);let tc=f.ct.xyz-c;let d=length(tc);
  if(d<=rd*1.05){return false;}
  return dot(tc,wa)<-(f32(cs)/127.0*d+rd);
}
fn bC(w:WB,c:u32)->vec3f{return vec3f(select(w.mn.x,w.mx.x,(c&1u)!=0u),select(w.mn.y,w.mx.y,(c&2u)!=0u),select(w.mn.z,w.mx.z,(c&4u)!=0u));}
fn hOcc(w:WB,vp:mat4x4f)->bool{
  let hw=f32(f.cnt.z);let hh=f32(f.cnt.w);if(hw<2.0||hh<2.0){return false;}
  var mn=vec2f(1.0);var mx=vec2f(0.0);var mz=0.0;
  for(var c=0u;c<8u;c++){
    let cl=vp*vec4f(bC(w,c),1.0);
    if(cl.w<=0.05||cl.z>=cl.w){return false;}
    let n=cl.xyz/cl.w;let u=vec2f(n.x*0.5+0.5,0.5-n.y*0.5);
    mn=min(mn,u);mx=max(mx,u);mz=max(mz,n.z);
  }
  mn=clamp(mn,vec2f(0.0),vec2f(1.0));mx=clamp(mx,vec2f(0.0),vec2f(1.0));
  let mip=clamp(i32(ceil(log2(max(1.0,max((mx.x-mn.x)*hw,(mx.y-mn.y)*hh))))),0,i32(f.hz.x)-1);
  let md=vec2i(textureDimensions(hz,mip));
  let p0=clamp(vec2i(floor(mn*vec2f(md))),vec2i(0),md-vec2i(1));
  let p1=clamp(vec2i(floor(mx*vec2f(md))),vec2i(0),md-vec2i(1));
  let d=min(min(textureLoad(hz,p0,mip).r,textureLoad(hz,vec2i(p1.x,p0.y),mip).r),min(textureLoad(hz,vec2i(p0.x,p1.y),mip).r,textureLoad(hz,p1,mip).r));
  return mz+0.0001<d;
}

@compute @workgroup_size(64)
fn c1(@builtin(global_invocation_id) g:vec3u){
  let i=g.x;if(i>=atomicLoad(&ca[15])){return;}
  let pr=cq[i];let it=ins[pr.x];let cl=cls[pr.y];let am=cl.ex.y;
  if(am==2u){return;}
  let w=cBox(it,cl);
  if(!fTest(w)||bCone(it,cl,w)){atomicAdd(&ca[25],1u);return;}
  let p2=f.hz.z-65536u;
  if(am==1u){let ml=atomicAdd(&ca[29],1u);if(ml<16384u){vq[f.hz.z-16384u+ml]=pr;}return;}
  if(hOcc(w,f.pvp)){let os=atomicAdd(&ca[19],1u);if(os<f.hz.w){vq[f.hz.z+os]=pr;}atomicAdd(&ca[24],1u);return;}
  let vs=atomicAdd(&ca[1],1u);if(vs<p2){vq[vs]=pr;}
}
@compute @workgroup_size(64)
fn c2(@builtin(global_invocation_id) g:vec3u){
  let i=g.x;if(i>=atomicLoad(&ca[19])){return;}
  let pr=vq[f.hz.z+i];let w=cBox(ins[pr.x],cls[pr.y]);
  if(!hOcc(w,f.vp)){let l=atomicAdd(&ca[5],1u);if(l<49152u){vq[f.hz.z-65536u+l]=pr;}atomicAdd(&ca[26],1u);}
}
@compute @workgroup_size(64)
fn sc(@builtin(global_invocation_id) g:vec3u){
  let i=g.x;if(i>=atomicLoad(&ca[15])){return;}
  let pr=cq[i];let it=ins[pr.x];if((it.i.w&2u)==0u){return;}
  let cl=cls[pr.y];if(cl.ex.y==2u){return;}
  let w=cBox(it,cl);let vp=f.csm[cp.x];
  var mn=vec3f(1e9);var mx=vec3f(-1e9);
  for(var c=0u;c<8u;c++){let lp=(vp*vec4f(bC(w,c),1.0)).xyz;mn=min(mn,lp);mx=max(mx,lp);}
  if(mx.x<-1.0||mn.x>1.0||mx.y<-1.0||mn.y>1.0||mx.z<0.0||mn.z>1.0){return;}
  let l=atomicAdd(&ca[cp.y],1u);if(l<cp.w){vq[cp.z+l]=pr;}
}
`;

export const SHADER_UTILS = /* wgsl */ `
@group(0)@binding(0)var srcD:texture_depth_2d;
@group(0)@binding(1)var dstH:texture_storage_2d<r32float,write>;
@group(0)@binding(0)var srcH:texture_2d<f32>;
@group(0)@binding(1)var dstC:texture_storage_2d<rgba8unorm,write>;

@compute @workgroup_size(8,8)
fn hc(@builtin(global_invocation_id) g:vec3u){
  let dd=textureDimensions(dstH);if(g.x>=dd.x||g.y>=dd.y){return;}
  let sd=textureDimensions(srcD);
  let x0=(g.x*sd.x)/dd.x;let y0=(g.y*sd.y)/dd.y;
  let x1=min(sd.x,max(x0+1u,((g.x+1u)*sd.x+dd.x-1u)/dd.x));
  let y1=min(sd.y,max(y0+1u,((g.y+1u)*sd.y+dd.y-1u)/dd.y));
  var d=1.0;
  for(var y=y0;y<y1;y++){for(var x=x0;x<x1;x++){d=min(d,textureLoad(srcD,vec2u(x,y),0));}}
  textureStore(dstH,g.xy,vec4f(d,0.0,0.0,1.0));
}
@compute @workgroup_size(8,8)
fn hr(@builtin(global_invocation_id) g:vec3u){
  let dd=textureDimensions(dstH);if(g.x>=dd.x||g.y>=dd.y){return;}
  let sd=textureDimensions(srcH);let p=g.xy*2u;
  let x1=min(sd.x,select(p.x+2u,sd.x,g.x+1u==dd.x));
  let y1=min(sd.y,select(p.y+2u,sd.y,g.y+1u==dd.y));
  var d=1.0;
  for(var y=p.y;y<y1;y++){for(var x=p.x;x<x1;x++){d=min(d,textureLoad(srcH,vec2u(x,y),0).r);}}
  textureStore(dstH,g.xy,vec4f(d,0.0,0.0,1.0));
}
@compute @workgroup_size(8,8)
fn mg(@builtin(global_invocation_id) g:vec3u){
  let dd=textureDimensions(dstC);if(g.x>=dd.x||g.y>=dd.y){return;}
  let sd=textureDimensions(srcH);let p=g.xy*2u;let q=min(p+vec2u(1u),sd-vec2u(1u));
  textureStore(dstC,g.xy,(textureLoad(srcH,p,0)+textureLoad(srcH,vec2u(q.x,p.y),0)+textureLoad(srcH,vec2u(p.x,q.y),0)+textureLoad(srcH,q,0))*0.25);
}
`;

export const SHADER_VIS_AND_SHADOW = /* wgsl */ `
${COMMON}
${U0(0, 'f', 'FU')}${SR(1, 'mp', 'PV')}${SR(2, 'mc', 'vec4u')}${SR(3, 'mi', 'u32')}${SR(4, 'cls', 'CM')}${SR(5, 'ins', 'ID')}${SR(6, 'bm', 'mat4x4f')}${SR(7, 'dq', 'vec2u')}
@group(1)@binding(0)var<uniform> mm:MB;
@group(1)@binding(1)var mt:texture_2d_array<f32>;
@group(1)@binding(2)var ms:sampler;
@group(1)@binding(3)var<uniform> sc:vec4u;
${SKIN}

struct VO{@builtin(position)p:vec4f,@location(0)@interpolate(flat)v:u32}
struct VM{@builtin(position)p:vec4f,@location(0)@interpolate(flat)v:u32,@location(1)u:vec2f,@location(2)@interpolate(flat)m:u32}
struct PR{w:vec4f,u:vec2f,m:u32,t:u32,ok:bool}

fn pull(sl:u32,vi:u32)->PR{
  let pr=dq[sl];let it=ins[pr.x];let cl=cls[pr.y];let tl=vi/3u;
  if(tl>=bitcast<u32>(cl.a0.w)){return PR(vec4f(0.0),vec2f(0.0),0u,0u,false);}
  let c=mc[mi[cl.co.x+vi]];
  let wp=it.m*vec4f(sp(mp[c.x],it.i.y),1.0);
  let mid=select(it.i.z,bitcast<u32>(cl.a1.w),it.i.z==0xffffffffu);
  return PR(wp,vec2f(bitcast<f32>(c.z),bitcast<f32>(c.w)),mid,tl,true);
}
@vertex fn vv(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->VO{
  let sl=sc.z+ii;let p=pull(sl,vi);
  if(!p.ok){return VO(vec4f(0.0),0xffffffffu);}
  return VO(f.vp*p.w,(sl<<7u)|p.t);
}
@fragment fn vf(i:VO)->@location(0)u32{return i.v;}
@vertex fn mv(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->VM{
  let sl=sc.z+ii;let p=pull(sl,vi);
  if(!p.ok){return VM(vec4f(0.0),0xffffffffu,vec2f(0.0),0u);}
  return VM(f.vp*p.w,(sl<<7u)|p.t,p.u,p.m);
}
@fragment fn mf(i:VM)->@location(0)u32{
  let dx=dpdx(i.u);let dy=dpdy(i.u);let m=mm.it[min(i.m,127u)];
  var a=m.bc.a;if(m.tl.x>=0){a*=textureSampleGrad(mt,ms,i.u,m.tl.x,dx,dy).a;}
  if(a<m.pp.z){discard;}
  return i.v;
}
@vertex fn shv(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->@builtin(position)vec4f{
  let p=pull(sc.z+ii,vi);if(!p.ok){return vec4f(0.0);}
  return f.csm[sc.x]*p.w;
}
`;

export const SHADER_RESOLVE = /* wgsl */ `
${COMMON}
${U0(0, 'f', 'FU')}${U0(1, 'mats', 'MB')}${U0(2, 'lts', 'LB')}${SR(3, 'mp', 'PV')}${SR(4, 'mc', 'vec4u')}${SR(5, 'mi', 'u32')}${SR(6, 'cls', 'CM')}${SR(7, 'ins', 'ID')}${SR(8, 'bm', 'mat4x4f')}${SR(9, 'vq', 'vec2u')}
@group(1)@binding(0)var vt:texture_2d<u32>;
@group(1)@binding(1)var ta:texture_2d_array<f32>;
@group(1)@binding(2)var ts:sampler;
@group(1)@binding(3)var st:texture_depth_2d_array;
@group(1)@binding(4)var ss:sampler_comparison;
${SKIN}

@vertex fn rv(@builtin(vertex_index) vi:u32)->@builtin(position)vec4f{
  return vec4f(f32(i32(vi&1u)*4-1),f32(i32(vi>>1u)*4-1),0.0,1.0);
}
fn s2l(c:vec3f)->vec3f{return pow(max(c,vec3f(0.0)),vec3f(2.2));}
fn decN(pk:u32)->vec3f{
  let rx=i32(pk&255u);let ry=i32((pk>>8u)&255u);
  var x=f32(select(rx,rx-256,rx>=128))/127.0;var y=f32(select(ry,ry-256,ry>=128))/127.0;
  let z=1.0-abs(x)-abs(y);
  if(z<0.0){let ox=(1.0-abs(y))*select(-1.0,1.0,x>=0.0);let oy=(1.0-abs(x))*select(-1.0,1.0,y>=0.0);x=ox;y=oy;}
  return normalize(vec3f(x,y,z));
}
fn decT(n:vec3f,pk:u32)->vec4f{
  let tb=(pk>>16u)&255u;let ang=(f32(tb&127u)/127.0)*6.2831853;let sh=select(1.0,-1.0,(tb&128u)!=0u);
  let s=select(-1.0,1.0,n.z>=0.0);let a=-1.0/(s+n.z);let b=n.x*n.y*a;
  return vec4f(normalize(vec3f(1.0+s*n.x*n.x*a,s*b,-s*n.x)*cos(ang)+vec3f(b,s+n.y*n.y*a,-n.y)*sin(ang)),sh);
}
fn sky(d:vec3f)->vec3f{
  let s=normalize(f.sd.xyz);let k=clamp(f.sd.w*0.28,0.08,1.0);
  let h=mix(vec3f(0.06,0.10,0.20),mix(vec3f(0.36,0.52,0.72),f.sc.rgb*0.85,clamp((1.0-s.y*2.1)*k,0.0,1.0)),k);
  let c=select(mix(vec3f(0.05),h,clamp(d.y*5.0+1.0,0.0,1.0)),mix(h,vec3f(0.08,0.20,0.46)*k,pow(max(d.y,0.0),0.55)),d.y>=0.0);
  let g=max(dot(d,s),0.0);
  return c+f.sc.rgb*(pow(g,18.0)*0.42+pow(g,384.0)*5.5)*k;
}
fn ggx(N:vec3f,V:vec3f,L:vec3f,al:vec3f,ro:f32,me:f32)->vec3f{
  let nl=max(dot(N,L),0.0);if(nl<=0.0){return vec3f(0.0);}
  let H=normalize(V+L);let nv=max(dot(N,V),0.001);let nh=max(dot(N,H),0.0);
  let F0=mix(vec3f(0.04),al,me);let F=F0+(1.0-F0)*pow(1.0-max(dot(H,V),0.0),5.0);
  let a=max(0.045,ro*ro);let a2=a*a;let dn=nh*nh*(a2-1.0)+1.0;
  let D=a2/(3.14159265*dn*dn+1e-6);let k=(ro+1.0)*(ro+1.0)*0.125;
  let G=(nv/(nv*(1.0-k)+k))*(nl/(nl*(1.0-k)+k));
  return ((vec3f(1.0)-F)*(1.0-me)*al*0.31830988+(D*G*F)/max(4.0*nv*nl,0.001))*nl;
}
fn shL(wp:vec3f,N:vec3f,L:vec3f,ly:i32,px:vec2f)->f32{
  let sl=1.0-max(dot(N,L),0.0);let bi=max(0.0012,(0.0032+f32(ly)*0.0018)*sl);
  let lp=f.csm[ly]*vec4f(wp+N*(0.035+f32(ly)*0.045),1.0);
  let uv=vec2f(lp.x*0.5+0.5,0.5-lp.y*0.5);let z=lp.z-bi;
  if(uv.x<0.0||uv.x>1.0||uv.y<0.0||uv.y>1.0||z<0.0||z>1.0){return 1.0;}
  let rd=(1.65+f32(ly)*0.45)/vec2f(textureDimensions(st)).x;
  let rt=fract(sin(dot(px,vec2f(12.9898,78.233)))*43758.5453)*6.2831853;
  var s=0.0;
  for(var i=0;i<8;i++){
    let r=sqrt((f32(i)+0.5)/8.0)*rd;let th=f32(i)*2.3999632+rt;
    s+=textureSampleCompareLevel(st,ss,uv+vec2f(cos(th),sin(th))*r,ly,z);
  }
  return s*0.125;
}
fn aces(x:vec3f)->vec3f{return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),vec3f(0.0),vec3f(1.0));}
fn hCol(id:u32)->vec3f{
  var h=id*747796405u+2891336453u;h=((h>>((h>>28u)+4u))^h)*277803737u;h=(h>>22u)^h;
  return vec3f(f32(h&255u),f32((h>>8u)&255u),f32((h>>16u)&255u))/255.0;
}
fn pUV(l1:f32,l2:f32,w0:f32,w1:f32,w2:f32,u0:vec2f,u1:vec2f,u2:vec2f)->vec2f{
  let l0=1.0-l1-l2;return (u0*l0*w0+u1*l1*w1+u2*l2*w2)/max(1e-8,l0*w0+l1*w1+l2*w2);
}

@fragment fn rf(@builtin(position) fc:vec4f)->@location(0)vec4f{
  let vis=textureLoad(vt,vec2u(fc.xy),0).r;
  let fl=f.hz.y;let dbg=fl&15u;let hdr=(fl&16u)!=0u;
  let np=vec2f(fc.x*f.sp.z*2.0-1.0,1.0-fc.y*f.sp.w*2.0);
  if(vis==0xffffffffu){
    let wN=f.ivp*vec4f(np,1.0,1.0);let wF=f.ivp*vec4f(np,0.001,1.0);
    let s=sky(normalize(wF.xyz/wF.w-wN.xyz/wN.w));
    return vec4f(select(aces(s),s,hdr),1.0);
  }
  let pr=vq[vis>>7u];let it=ins[pr.x];let cl=cls[pr.y];let bi=cl.co.x+(vis&127u)*3u;
  let c0=mc[mi[bi]];let c1=mc[mi[bi+1u]];let c2=mc[mi[bi+2u]];
  let p0=mp[c0.x];let p1=mp[c1.x];let p2=mp[c2.x];let so=it.i.y;
  let w0=(it.m*vec4f(sp(p0,so),1.0)).xyz;let w1=(it.m*vec4f(sp(p1,so),1.0)).xyz;let w2=(it.m*vec4f(sp(p2,so),1.0)).xyz;
  let cl0=f.vp*vec4f(w0,1.0);let cl1=f.vp*vec4f(w1,1.0);let cl2=f.vp*vec4f(w2,1.0);
  let i0=1.0/cl0.w;let i1=1.0/cl1.w;let i2=1.0/cl2.w;
  let n0=cl0.xy*i0;let e0=cl1.xy*i1-n0;let e1=cl2.xy*i2-n0;
  let dt=e0.x*e1.y-e0.y*e1.x;let id=select(0.0,1.0/dt,abs(dt)>1e-12);
  let d=np-n0;let l1=(d.x*e1.y-d.y*e1.x)*id;let l2=(e0.x*d.y-e0.y*d.x)*id;let l0=1.0-l1-l2;
  let ws=max(1e-8,l0*i0+l1*i1+l2*i2);let b0=l0*i0/ws;let b1=l1*i1/ws;let b2=l2*i2/ws;
  let u0=vec2f(bitcast<f32>(c0.z),bitcast<f32>(c0.w));let u1=vec2f(bitcast<f32>(c1.z),bitcast<f32>(c1.w));let u2=vec2f(bitcast<f32>(c2.z),bitcast<f32>(c2.w));
  let uv=u0*b0+u1*b1+u2*b2;
  let ux=pUV(l1+e1.y*id*2.0*f.sp.z,l2-e0.y*id*2.0*f.sp.z,i0,i1,i2,u0,u1,u2)-uv;
  let uy=pUV(l1+e1.x*id*2.0*f.sp.w,l2-e0.x*id*2.0*f.sp.w,i0,i1,i2,u0,u1,u2)-uv;
  let wp=w0*b0+w1*b1+w2*b2;
  let vn0=decN(c0.y);let vn1=decN(c1.y);let vn2=decN(c2.y);
  var N=normalize((it.m*vec4f(sd(vn0,p0,so)*b0+sd(vn1,p1,so)*b1+sd(vn2,p2,so)*b2,0.0)).xyz);
  let t0=decT(vn0,c0.y);let t1=decT(vn1,c1.y);let t2=decT(vn2,c2.y);
  var T=normalize((it.m*vec4f(sd(t0.xyz,p0,so)*b0+sd(t1.xyz,p1,so)*b1+sd(t2.xyz,p2,so)*b2,0.0)).xyz);
  T=normalize(T-N*dot(N,T));let B=cross(N,T)*t0.w;
  let mat=mats.it[min(select(it.i.z,bitcast<u32>(cl.a1.w),it.i.z==0xffffffffu),127u)];
  var al=mat.bc.rgb;
  if(mat.tl.x>=0){al*=s2l(textureSampleGrad(ta,ts,uv,mat.tl.x,ux,uy).rgb);}
  if(mat.tl.y>=0){
    let nr=textureSampleGrad(ta,ts,uv,mat.tl.y,ux,uy);
    let ns=(select(nr.xy,vec2f(nr.a,nr.g),(fl&32u)!=0u)*2.0-1.0)*mat.pp.y;
    N=normalize(T*ns.x+B*ns.y+N*sqrt(max(0.0,1.0-dot(ns,ns))));
  }
  var ao=1.0;var ro=mat.er.w;var me=mat.pp.x;
  if(mat.tl.z>=0){let o=textureSampleGrad(ta,ts,uv,mat.tl.z,ux,uy);ao=o.r;ro=clamp(ro*o.g,0.04,1.0);me=clamp(me*o.b,0.0,1.0);}
  let vd=length(f.ct.xyz-wp);
  var ly=0;if(f.cs.w>1.5){ly=select(select(2,1,vd<f.cs.y),0,vd<f.cs.x);}
  if(dbg==1u){return vec4f(hCol(pr.y*19u+pr.x*7u),1.0);}
  if(dbg==2u){return vec4f(N*0.5+0.5,1.0);}
  if(dbg==3u){return vec4f(mix(al,select(select(vec3f(0.2,0.5,1.0),vec3f(0.2,0.9,0.3),ly==1),vec3f(1.0,0.35,0.2),ly==0),0.45),1.0);}
  if(dbg==4u){let ll=cl.ex.z;return vec4f(mix(al,select(select(vec3f(0.98,0.32,0.12),vec3f(0.98,0.80,0.14),ll==1u),vec3f(0.14,0.90,0.38),ll==0u),0.62),1.0);}
  let V=(f.ct.xyz-wp)/max(vd,1e-4);let sD=normalize(f.sd.xyz);
  var col=ggx(N,V,sD,al,ro,me)*f.sc.rgb*f.sd.w*shL(wp,N,sD,ly,fc.xy);
  let pc=min(f.cnt.y,64u);
  for(var li=0u;li<pc;li++){
    let pl=lts.it[li];let tl=pl.pr.xyz-wp;let d2=dot(tl,tl);let r=pl.pr.w;
    if(d2<r*r){let ds=sqrt(d2);col+=ggx(N,V,tl/max(ds,1e-4),al,ro,me)*pl.ci.rgb*pl.ci.w*pow(clamp(1.0-ds/r,0.0,1.0),2.0)/(d2+0.15);}
  }
  let sDiff=mix(vec3f(0.11,0.12,0.14),vec3f(0.32,0.42,0.58),N.y*0.5+0.5);
  let F0=mix(vec3f(0.04),al,me);
  let Fa=F0+(max(vec3f(1.0-ro),F0)-F0)*pow(1.0-max(dot(N,V),0.0),5.0);
  col+=((vec3f(1.0)-Fa)*(1.0-me)*al*sDiff+Fa*mix(sky(reflect(-V,N)),sDiff,ro*ro)*(1.0-ro*0.55))*ao*f.sc.w+mat.er.rgb;
  let fg=clamp((vd-135.0)/400.0,0.0,0.85);
  col=mix(col,sky(-V),fg*fg);
  return vec4f(select(aces(col),col,hdr),1.0);
}
`;
