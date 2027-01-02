/**
 * Nano3D Module: Weighted Blended Order-Independent Transparency (McGuire & Bavoil OIT).
 *
 * Renders ALL alphaMode === 2 (glass, energy shields, water, holograms) over the Visibility Buffer's
 * Reverse-Z depth in 1 single drawIndirect + 1 OIT composite pass — ZERO CPU sorting!
 *
 * A transparent material with clearcoat > 0 also mirrors the environment (EnvironmentPlugin probes, otherwise the sky).
 */
import { WGSL_ENV_CUBE } from '../engine/shaders.wgsl.js';

const SHADER_OIT_CULL = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct ClusterMeta { aabbMinTri: vec4f, aabbMaxMat: vec4f, coneAndOff: vec4u, extra: vec4u }
struct InstanceData { model: mat4x4f, info: vec4u }

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(3) var<storage, read> candQueue: array<vec2u>;
@group(0) @binding(4) var<storage, read> coreCtrl: array<u32>;
@group(0) @binding(5) var<storage, read_write> transQueue: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> transArgs: array<atomic<u32>>;

@compute @workgroup_size(64)
fn trans_cull_cs(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= coreCtrl[15]) { return; }
  let pair = candQueue[idx];
  let cl = clusters[pair.y];
  if (cl.extra.y != 2u) { return; }
  let inst = instances[pair.x];
  let c = (cl.aabbMinTri.xyz + cl.aabbMaxMat.xyz) * 0.5;
  let e = (cl.aabbMaxMat.xyz - cl.aabbMinTri.xyz) * 0.5;
  let wc = (inst.model * vec4f(c, 1.0)).xyz;
  let we = abs(inst.model[0].xyz) * e.x + abs(inst.model[1].xyz) * e.y + abs(inst.model[2].xyz) * e.z;
  let bMin = wc - we; let bMax = wc + we;
  for (var i = 0u; i < 6u; i++) {
    let pl = frame.frustumPlanes[i];
    let p = vec3f(select(bMin.x, bMax.x, pl.x >= 0.0), select(bMin.y, bMax.y, pl.y >= 0.0), select(bMin.z, bMax.z, pl.z >= 0.0));
    if (dot(pl.xyz, p) + pl.w < 0.0) { return; }
  }
  let cap = arrayLength(&transQueue);
  let slot = atomicAdd(&transArgs[1], 1u);
  if (slot < cap) { transQueue[slot] = pair; } else { atomicMin(&transArgs[1], cap); }
}
`;

const SHADER_OIT_DRAW = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct PhysVert { x: f32, y: f32, z: f32, joints: u32, weights: u32 }
struct ClusterMeta { aabbMinTri: vec4f, aabbMaxMat: vec4f, coneAndOff: vec4u, extra: vec4u }
struct InstanceData { model: mat4x4f, info: vec4u }
struct MaterialData { baseColor: vec4f, emissiveRough: vec4f, pbrParams: vec4f, texLayers: vec4i }
struct MaterialBlock { items: array<MaterialData, 256> }

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> megaPhys: array<PhysVert>;
@group(0) @binding(2) var<storage, read> megaCorner: array<vec4u>;
@group(0) @binding(3) var<storage, read> megaIndices: array<u32>;
@group(0) @binding(4) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(5) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(6) var<storage, read> boneMats: array<mat4x4f>;
@group(0) @binding(7) var<storage, read> transQueue: array<vec2u>;

@group(1) @binding(0) var<uniform> materials: MaterialBlock;
@group(1) @binding(1) var texArray: texture_2d_array<f32>;
@group(1) @binding(2) var texSampler: sampler;
@group(1) @binding(3) var envSampler: sampler;
@group(1) @binding(4) var envCube: texture_cube_array<f32>;
@group(1) @binding(5) var<uniform> envP: array<vec4f, 108>;
${WGSL_ENV_CUBE}
struct TransOut {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
  @location(3) @interpolate(flat) matIdx: u32,
}

fn decodeOct(packed: u32) -> vec3f {
  let rx = i32(packed & 255u); let ry = i32((packed >> 8u) & 255u);
  var x = f32(select(rx, rx - 256, rx >= 128)) / 127.0;
  var y = f32(select(ry, ry - 256, ry >= 128)) / 127.0;
  let z = 1.0 - abs(x) - abs(y);
  if (z < 0.0) {
    let ox = (1.0 - abs(y)) * select(-1.0, 1.0, x >= 0.0);
    let oy = (1.0 - abs(x)) * select(-1.0, 1.0, y >= 0.0);
    x = ox; y = oy;
  }
  return normalize(vec3f(x, y, z));
}

fn skinVec(v: vec4f, pv: PhysVert, skinOff: u32) -> vec3f {
  if (skinOff == 0xffffffffu) { return v.xyz; }
  var out = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let wk = f32((pv.weights >> (k * 8u)) & 255u) * (1.0 / 255.0);
    if (wk > 0.0) { out += (boneMats[skinOff + ((pv.joints >> (k * 8u)) & 255u)] * v).xyz * wk; }
  }
  return out;
}

@vertex
fn oit_vs(@builtin(vertex_index) vIdx: u32, @builtin(instance_index) slot: u32) -> TransOut {
  let pair = transQueue[slot];
  let inst = instances[pair.x];
  let cl = clusters[pair.y];
  if (vIdx / 3u >= bitcast<u32>(cl.aabbMinTri.w)) {
    return TransOut(vec4f(0.0), vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec2f(0.0), 0u);
  }
  let c = megaCorner[megaIndices[cl.coneAndOff.x + vIdx]];
  let pv = megaPhys[c.x];
  let skinOff = inst.info.y;
  let wp = (inst.model * vec4f(skinVec(vec4f(pv.x, pv.y, pv.z, 1.0), pv, skinOff), 1.0)).xyz;
  let m0 = inst.model[0].xyz; let m1 = inst.model[1].xyz; let m2 = inst.model[2].xyz;
  let cf0 = cross(m1, m2); let sg = select(1.0, -1.0, dot(m0, cf0) < 0.0);
  let wn = normalize(mat3x3f(cf0 * sg, cross(m2, m0) * sg, cross(m0, m1) * sg) * skinVec(vec4f(decodeOct(c.y), 0.0), pv, skinOff));
  let matIdx = select(inst.info.z, bitcast<u32>(cl.aabbMaxMat.w), inst.info.z == 0xffffffffu);
  var clipPos = frame.viewProj * vec4f(wp, 1.0);
  clipPos.z = min(clipPos.w, clipPos.z + 3e-5 * clipPos.w);
  return TransOut(clipPos, wp, wn, vec2f(bitcast<f32>(c.z), bitcast<f32>(c.w)), matIdx);
}

struct OitFragOut {
  @location(0) accum: vec4f,
  @location(1) reveal: f32,
}

@fragment
fn oit_fs(inp: TransOut) -> OitFragOut {
  let duvDx = dpdx(inp.uv);
  let duvDy = dpdy(inp.uv);
  let mat = materials.items[min(inp.matIdx, 255u)];
  var col = mat.baseColor.rgb;
  var alpha = mat.baseColor.a;
  if (mat.texLayers.x >= 0) {
    let ts = textureSampleGrad(texArray, texSampler, inp.uv, mat.texLayers.x, duvDx, duvDy);
    col *= pow(max(ts.rgb, vec3f(0.0)), vec3f(2.2));
    alpha *= ts.a;
  }
  var em = mat.emissiveRough.rgb;
  let emTex = (mat.texLayers.w >> 3) - 1;
  if (emTex >= 0) {
    em *= pow(max(textureSampleGrad(texArray, texSampler, inp.uv, emTex, duvDx, duvDy).rgb, vec3f(0.0)), vec3f(2.2));
  }
  let N = normalize(inp.normal);
  let V = normalize(frame.camPosTime.xyz - inp.worldPos);
  let L = normalize(frame.sunDirInt.xyz);
  let fresnel = pow(1.0 - abs(dot(N, V)), 3.0);
  let spec = pow(max(dot(N, normalize(V + L)), 0.0), 48.0) * 1.4;
  // Energy-shield / glass Fresnel rim + HDR emissive radiance
  let lit = col * (0.35 + 0.65 * max(dot(N, L), 0.0)) + em * (0.65 + fresnel * 1.4) + vec3f(spec);
  var a = clamp(alpha + fresnel * 0.42, 0.02, 0.96);
  var premul = lit * a;
  let coat = clamp(mat.pbrParams.w, 0.0, 1.0);
  if (coat > 0.01) {
    // A pane has two surfaces, so it reflects about 8% head-on. The reflection covers what is behind it, alpha or not
    let Nf = select(-N, N, dot(N, V) >= 0.0);
    let F = coat * (0.08 + 0.92 * pow(1.0 - clamp(dot(Nf, V), 0.0, 1.0), 5.0));
    a = alpha;
    premul = (col * (0.35 + 0.65 * max(dot(N, L), 0.0)) * a + em + vec3f(spec * a)) * (1.0 - F)
      + evalEnvSpecular(inp.worldPos, reflect(-V, Nf), 0.0) * F;
    a = 1.0 - (1.0 - a) * (1.0 - F);
  }

  // McGuire-Bavoil depth weight adapted for Reverse-Z linear view distance
  let dist = length(frame.camPosTime.xyz - inp.worldPos);
  let w = clamp(a * max(0.01, 3000.0 / (1.0 + dist * dist * 0.02)), 0.01, 3000.0);
  return OitFragOut(vec4f(premul * w, a * w), a);
}
`;

const SHADER_OIT_COMPOSITE = /* wgsl */ `
@group(0) @binding(0) var accumTex: texture_2d<f32>;
@group(0) @binding(1) var revealTex: texture_2d<f32>;

@vertex
fn comp_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1), 0.0, 1.0);
}

@fragment
fn comp_fs(@builtin(position) fragCoord: vec4f) -> @location(0) vec4f {
  let p = vec2u(fragCoord.xy);
  let reveal = textureLoad(revealTex, p, 0).r;
  if (reveal > 0.999) { discard; }
  let accum = textureLoad(accumTex, p, 0);
  let avg = accum.rgb / max(accum.a, 1e-4);
  return vec4f(avg, 1.0 - reveal);
}

@fragment
fn comp_sdr_fs(@builtin(position) fragCoord: vec4f) -> @location(0) vec4f {
  let p = vec2u(fragCoord.xy);
  let reveal = textureLoad(revealTex, p, 0).r;
  if (reveal > 0.999) { discard; }
  let accum = textureLoad(accumTex, p, 0);
  let x = accum.rgb / max(accum.a, 1e-4);
  let a = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  let srgb = select(1.055 * pow(a, vec3f(1.0 / 2.4)) - 0.055, a * 12.92, a <= vec3f(0.0031308));
  return vec4f(srgb, 1.0 - reveal);
}
`;

export class TransparentPlugin {
  constructor(opts = {}) {
    this.maxClusters = opts.maxClusters ?? 32768;
    this._reset = new Uint32Array([384, 0, 0, 0]);
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage;
    this.transQueue = d.createBuffer({ size: this.maxClusters * 8, usage: U.STORAGE });
    this.transArgs = d.createBuffer({ size: 16, usage: U.STORAGE | U.INDIRECT | U.COPY_DST });

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };
    const [mCull, mDraw, mComp] = await Promise.all([
      mkMod('oitCull', SHADER_OIT_CULL),
      mkMod('oitDraw', SHADER_OIT_DRAW),
      mkMod('oitComp', SHADER_OIT_COMPOSITE),
    ]);

    const colorFmt = this.r.hdrMode ? 'rgba16float' : this.r.format;
    this._targetFmt = colorFmt;

    [this.pCull, this.pDraw, this.pCompSdr, this.pCompHdr] = await Promise.all([
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mCull, entryPoint: 'trans_cull_cs' } }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mDraw, entryPoint: 'oit_vs' },
        fragment: {
          module: mDraw, entryPoint: 'oit_fs',
          targets: [
            { format: 'rgba16float', blend: { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } } },
            { format: 'r8unorm', blend: { color: { srcFactor: 'zero', dstFactor: 'one-minus-src' }, alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src' } } },
          ],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater' },
      }),
      this._mkCompPipe(d, mComp, this.r.format, 'comp_sdr_fs'),
      this._mkCompPipe(d, mComp, 'rgba16float', 'comp_fs'),
    ]);

    this.onTextureArrayRebuilt();
    this.onMegaRebuilt();
    if (this.r.renderW) this.onResize(this.r.renderW, this.r.renderH);
  }

  onTextureArrayRebuilt() {
    if (!this.pDraw) return;
    this.bgDrawMat = this.r._bg(this.pDraw, 1, [
      [0, this.r.matUbo],
      [1, this.r.texArray.createView({ dimension: '2d-array' })],
      [2, this.r.texSampler],
      [3, this.r.envSampler],
      [4, this.r.envTex.createView({ dimension: 'cube-array' })],
      [5, this.r.envUbo],
    ]);
  }

  onEnvironmentRebuilt() {
    this.onTextureArrayRebuilt();
  }

  _mkCompPipe(d, mod, format, entryPoint = 'comp_fs') {
    return d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'comp_vs' },
      fragment: {
        module: mod, entryPoint,
        targets: [{
          format,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
            alpha: { srcFactor: 'zero', dstFactor: 'one' }, // Keeps the receiver albedo GI reads from HDR alpha
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });
  }

  onMegaRebuilt() {
    const r = this.r;
    if (!this.pCull || !r.megaPhysBuf) return;
    this.bgCull = r._bg(this.pCull, 0, [
      [0, r.frameUbo], [1, r.instanceBuf], [2, r.clusterBuf], [3, r.candQueueBuf],
      [4, r.ctrlArgs], [5, this.transQueue], [6, this.transArgs],
    ]);
    this.bgDrawGeo = r._bg(this.pDraw, 0, [
      [0, r.frameUbo], [1, r.megaPhysBuf], [2, r.megaCornerBuf], [3, r.megaIndexBuf],
      [4, r.clusterBuf], [5, r.instanceBuf], [6, r.boneBuf], [7, this.transQueue],
    ]);
  }

  onResize(rw, rh) {
    this.accumTex?.destroy();
    this.revealTex?.destroy();
    const d = this.r.device;
    const u = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    this.accumTex = d.createTexture({ size: [rw, rh], format: 'rgba16float', usage: u });
    this.revealTex = d.createTexture({ size: [rw, rh], format: 'r8unorm', usage: u });
    this._accumView = this.accumTex.createView();
    this._revealView = this.revealTex.createView();
    this._depthView = this.r.depthTex?.createView() || null;
    const views = [[0, this._accumView], [1, this._revealView]];
    this.bgCompSdr = this.r._bg(this.pCompSdr, 0, views);
    this.bgCompHdr = this.r._bg(this.pCompHdr, 0, views);
  }

  onBeforeRender() {
    this.r.device.queue.writeBuffer(this.transArgs, 0, this._reset);
  }

  onBeforeBlend(enc, _targetView, depthTex) {
    if (!this.accumTex || !this.bgCull) return;
    if (!this._depthView) this._depthView = depthTex.createView();
    // 1. Collect visible alphaMode==2 clusters on GPU
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pCull);
    cp.setBindGroup(0, this.bgCull);
    cp.dispatchWorkgroupsIndirect(this.r.dispArgs, 0);
    cp.end();

    // 2. Render OIT accum + reveal targets testing against VisBuffer Reverse-Z depth
    const rp = enc.beginRenderPass({
      colorAttachments: [
        { view: this._accumView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
        { view: this._revealView, clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: 'clear', storeOp: 'store' },
      ],
      depthStencilAttachment: { view: this._depthView, depthReadOnly: true },
    });
    rp.setPipeline(this.pDraw);
    rp.setBindGroup(0, this.bgDrawGeo);
    rp.setBindGroup(1, this.bgDrawMat);
    rp.drawIndirect(this.transArgs, 0);
    rp.end();

  }

  onAfterOpaque(enc, targetView) {
    if (!this.accumTex || !this.bgCull) return;
    // 3. Composite OIT into HDR/Swapchain target
    const pComp = this.r.hdrMode ? this.pCompHdr : this.pCompSdr;
    const bgComp = this.r.hdrMode ? this.bgCompHdr : this.bgCompSdr;
    const comp = enc.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this.r.depthView, depthReadOnly: true },
    });
    comp.setPipeline(pComp);
    comp.setBindGroup(0, bgComp);
    comp.draw(3);
    comp.end();
  }

  dispose() {
    this.accumTex?.destroy(); this.revealTex?.destroy();
    this.transQueue?.destroy(); this.transArgs?.destroy();
  }
}
