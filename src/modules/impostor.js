/**
 * Nano3D Module: GPU-Baked 8x8 Hemi-Octahedral 3D Impostors (ImpostorPlugin).
 *
 * - Automatically bakes any static mesh directly from Nano3D's GPU Mega-Buffer into an 8x8 (64-angle)
 *   Hemi-Octahedral Albedo+Alpha & Object-Space Normal+Emissive atlas in ~2 ms on GPU (0 KB extra in .n3d!).
 * - Renders tens of thousands of distant objects in ONE single GPU-culled `drawIndirect` (2 tris/object)
 *   with exact object-aligned billboards, 3-angle octahedral blending, full 3D Sun+IBL+HDR Emissive lighting,
 *   Reverse-Z depth occlusion, and seamless handoff from Cluster-LOD 2!
 */
import { mat4LookAt, mat4OrthoWebGPU, mat4Mul } from '../engine/math.js';
import { WGSL_LIGHTING } from '../engine/shaders.wgsl.js';

const SHADER_IMP_BAKE = /* wgsl */ `
struct BakeUniforms {
  viewProj: mat4x4f,
  clusterInfo: vec4u, // x=lod0Start, y=dxt5nm, z=0, w=0
}
struct PhysVert { x: f32, y: f32, z: f32, joints: u32, weights: u32 }
struct ClusterMeta { aabbMinTri: vec4f, aabbMaxMat: vec4f, coneAndOff: vec4u, extra: vec4u }
struct MaterialData { baseColor: vec4f, emissiveRough: vec4f, pbrParams: vec4f, texLayers: vec4i }
struct MaterialBlock { items: array<MaterialData, 128> }

@group(0) @binding(0) var<uniform> bake: BakeUniforms;
@group(0) @binding(1) var<storage, read> megaPhys: array<PhysVert>;
@group(0) @binding(2) var<storage, read> megaCorner: array<vec4u>;
@group(0) @binding(3) var<storage, read> megaIndices: array<u32>;
@group(0) @binding(4) var<storage, read> clusters: array<ClusterMeta>;
@group(1) @binding(0) var<uniform> materials: MaterialBlock;
@group(1) @binding(1) var texArray: texture_2d_array<f32>;
@group(1) @binding(2) var texSampler: sampler;

struct BakeOut {
  @builtin(position) pos: vec4f,
  @location(0) normal: vec3f,
  @location(1) uv: vec2f,
  @location(2) @interpolate(flat) matIdx: u32,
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

@vertex
fn bake_vs(@builtin(vertex_index) vIdx: u32, @builtin(instance_index) clLocal: u32) -> BakeOut {
  let cl = clusters[bake.clusterInfo.x + clLocal];
  if (vIdx / 3u >= bitcast<u32>(cl.aabbMinTri.w)) {
    return BakeOut(vec4f(0.0), vec3f(0.0, 1.0, 0.0), vec2f(0.0), 0u);
  }
  let c = megaCorner[megaIndices[cl.coneAndOff.x + vIdx]];
  let pv = megaPhys[c.x];
  let n = decodeOct(c.y);
  return BakeOut(
    bake.viewProj * vec4f(pv.x, pv.y, pv.z, 1.0),
    n,
    vec2f(bitcast<f32>(c.z), bitcast<f32>(c.w)),
    bitcast<u32>(cl.aabbMaxMat.w),
  );
}

struct BakeFrag {
  @location(0) albedoAlpha: vec4f,
  @location(1) normalEm: vec4f,
}

@fragment
fn bake_fs(inp: BakeOut) -> BakeFrag {
  let duvDx = dpdx(inp.uv);
  let duvDy = dpdy(inp.uv);
  let mat = materials.items[min(inp.matIdx, 127u)];
  var col = mat.baseColor.rgb;
  var alpha = mat.baseColor.a;
  if (mat.texLayers.x >= 0) {
    let ts = textureSampleGrad(texArray, texSampler, inp.uv, mat.texLayers.x, duvDx, duvDy);
    col *= pow(max(ts.rgb, vec3f(0.0)), vec3f(2.2));
    alpha *= ts.a;
  }
  let aMode = mat.texLayers.w & 3;
  if (aMode == 1 && alpha < mat.pbrParams.z) { discard; }

  var em = mat.emissiveRough.rgb;
  let emTex = (mat.texLayers.w >> 3) - 1;
  if (emTex >= 0) {
    em *= pow(max(textureSampleGrad(texArray, texSampler, inp.uv, emTex, duvDx, duvDy).rgb, vec3f(0.0)), vec3f(2.2));
  }
  let emMax = max(em.r, max(em.g, em.b));
  let emStrength = clamp(emMax * 0.25, 0.0, 1.0);
  if (emMax > 0.15) {
    // Blend linear emissive hue into linear albedo before encoding sRGB into rgba8unorm atlas
    col = clamp(mix(col, clamp(em / max(emMax, 1e-4), vec3f(0.0), vec3f(1.0)), 0.72), vec3f(0.0), vec3f(1.0));
  }
  let colSrgb = pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  let n = normalize(inp.normal) * 0.5 + 0.5;
  return BakeFrag(vec4f(colSrgb, 1.0), vec4f(n, emStrength));
}
`;

const SHADER_IMP_CULL = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct MeshMeta { lodStarts: vec4u, lodCounts: vec4u, lodErrRad: vec4f, centerFlags: vec4f }
struct InstanceData { model: mat4x4f, info: vec4u }

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var<storage, read> meshes: array<MeshMeta>;
@group(0) @binding(3) var<storage, read_write> impQueue: array<u32>;
@group(0) @binding(4) var<storage, read_write> impArgs: array<atomic<u32>>;

@compute @workgroup_size(64)
fn imp_cull_cs(@builtin(global_invocation_id) gid: vec3u) {
  let instId = gid.x;
  if (instId >= frame.counts.x) { return; }
  let inst = instances[instId];
  if ((inst.info.w & 1u) == 0u || inst.info.y != 0xffffffffu) { return; }
  let mm = meshes[inst.info.x];
  if (mm.lodStarts.w == 0xffffffffu) { return; }

  let wc = (inst.model * vec4f(mm.centerFlags.xyz, 1.0)).xyz;
  let instScale = max(length(inst.model[0].xyz), max(length(inst.model[1].xyz), length(inst.model[2].xyz)));
  let rad = mm.lodErrRad.w * instScale;
  let dist = length(frame.camPosTime.xyz - wc);
  let lensScale = clamp(length(vec3f(frame.viewProj[0].y, frame.viewProj[1].y, frame.viewProj[2].y)) / 2.42, 1.0, 1.42);
  if (dist < mm.lodErrRad.z * instScale * lensScale) { return; }

  for (var i = 0u; i < 6u; i++) {
    let pl = frame.frustumPlanes[i];
    if (dot(pl.xyz, wc) + pl.w < -rad) { return; }
  }
  let cap = arrayLength(&impQueue);
  let slot = atomicAdd(&impArgs[1], 1u);
  if (slot < cap) { impQueue[slot] = instId; } else { atomicMin(&impArgs[1], cap); }
}
`;

const IMP_SHARED_HEAD = `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct PointLight { posRadius: vec4f, colorInt: vec4f }
struct LightBuffer { items: array<PointLight, 64> }
@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(1) @binding(3) var shadowArray: texture_depth_2d_array;
@group(1) @binding(4) var shadowSampler: sampler_comparison;
@group(1) @binding(5) var<storage, read> clusterData: array<vec4f>;
@group(1) @binding(6) var<uniform> lights: LightBuffer;
@group(1) @binding(7) var envCube: texture_cube_array<f32>;
@group(1) @binding(8) var envSampler: sampler;
@group(1) @binding(9) var<uniform> envP: array<vec4f, 108>;
@group(1) @binding(10) var shTexR: texture_3d<f32>;
@group(1) @binding(11) var shTexG: texture_3d<f32>;
@group(1) @binding(12) var shTexB: texture_3d<f32>;
@group(1) @binding(13) var spotShadowArray: texture_depth_2d_array;
` + WGSL_LIGHTING;

const SHADER_IMP_DRAW = IMP_SHARED_HEAD + /* wgsl */ `
struct MeshMeta { lodStarts: vec4u, lodCounts: vec4u, lodErrRad: vec4f, centerFlags: vec4f }
struct InstanceData { model: mat4x4f, info: vec4u }

@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var<storage, read> meshes: array<MeshMeta>;
@group(0) @binding(3) var<storage, read> impQueue: array<u32>;
@group(0) @binding(4) var<uniform> gridParam: vec4f;

@group(1) @binding(0) var albedoAtlas: texture_2d_array<f32>;
@group(1) @binding(1) var normalAtlas: texture_2d_array<f32>;
@group(1) @binding(2) var linSamp: sampler;

struct ImpOut {
  @builtin(position) pos: vec4f,
  @location(0) localUV: vec2f,
  @location(1) worldPos: vec3f,
  @location(2) @interpolate(flat) cell01: vec4f, // xy=cell0, zw=cell1
  @location(3) @interpolate(flat) cell2W: vec4f, // xy=cell2, z=w0, w=w1
  @location(4) @interpolate(flat) instAndSlot: vec2u,
}

fn hemiOctEncode(dIn: vec3f) -> vec2f {
  var d = dIn;
  d.y = max(d.y, 0.001);
  d = normalize(d);
  let l1 = abs(d.x) + abs(d.y) + abs(d.z);
  let x = d.x / l1;
  let z = d.z / l1;
  return clamp(vec2f((x + z) * 0.5 + 0.5, (x - z) * 0.5 + 0.5), vec2f(0.0), vec2f(1.0));
}

@vertex
fn imp_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) slotIdx: u32) -> ImpOut {
  let instId = impQueue[slotIdx];
  let inst = instances[instId];
  let mm = meshes[inst.info.x];
  let wc = (inst.model * vec4f(mm.centerFlags.xyz, 1.0)).xyz;
  let r0 = normalize(inst.model[0].xyz);
  let r1 = normalize(inst.model[1].xyz);
  let r2 = normalize(inst.model[2].xyz);
  let worldToCam = normalize(frame.camPosTime.xyz - wc);

  // Transform view direction into object-local space so billboard aligns 1:1 with baked camera frame!
  let lv = normalize(vec3f(dot(worldToCam, r0), dot(worldToCam, r1), dot(worldToCam, r2)));
  let lUpRef = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(lv.y) > 0.98);
  let lRight = normalize(cross(lUpRef, lv));
  let lUp = cross(lv, lRight);

  let wRight = (inst.model * vec4f(lRight * mm.lodErrRad.w, 0.0)).xyz;
  let wUp = (inst.model * vec4f(lUp * mm.lodErrRad.w, 0.0)).xyz;

  var c = vec2f(0.0);
  switch (vi) {
    case 0u: { c = vec2f(-1.0, -1.0); }
    case 1u: { c = vec2f( 1.0, -1.0); }
    case 2u: { c = vec2f( 1.0,  1.0); }
    case 3u: { c = vec2f(-1.0, -1.0); }
    case 4u: { c = vec2f( 1.0,  1.0); }
    default: { c = vec2f(-1.0,  1.0); }
  }

  let wp = wc + wRight * c.x + wUp * c.y;
  let localUV = vec2f(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);

  // Compute enclosing triangle of 3 octahedral cells & exact barycentric weights
  let gMax = gridParam.x - 1.0;
  let oct = hemiOctEncode(lv) * gMax;
  let f = floor(min(oct, vec2f(gMax - 0.001)));
  let fr = oct - f;
  let upper = fr.x > fr.y;
  let c0 = f;
  let c1 = f + vec2f(1.0, 1.0);
  let c2 = f + select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), upper);
  let w0 = 1.0 - max(fr.x, fr.y);
  let w1 = min(fr.x, fr.y);
  return ImpOut(frame.viewProj * vec4f(wp, 1.0), localUV, wp, vec4f(c0, c1), vec4f(c2, w0, w1), vec2u(instId, mm.lodStarts.w));
}

fn acesFilm(x: vec3f) -> vec3f {
  let a = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(a, vec3f(1.0 / 2.4)) - 0.055, a * 12.92, a <= vec3f(0.0031308));
}

struct ImpMRT {
  @location(0) color: vec4f,
  @location(1) normal: vec4f,
}

fn evalImpostorPixel(inp: ImpOut) -> vec4f {
  let invG = gridParam.y;
  let padUV = clamp(inp.localUV, vec2f(0.01), vec2f(0.99));
  let uv0 = (inp.cell01.xy + padUV) * invG;
  let uv1 = (inp.cell01.zw + padUV) * invG;
  let uv2 = (inp.cell2W.xy + padUV) * invG;
  let layer = i32(inp.instAndSlot.y);

  let w0 = inp.cell2W.z;
  let w1 = inp.cell2W.w;
  let w2 = max(0.0, 1.0 - w0 - w1);

  let a0 = textureSampleLevel(albedoAtlas, linSamp, uv0, layer, 0.0);
  let a1 = textureSampleLevel(albedoAtlas, linSamp, uv1, layer, 0.0);
  let a2 = textureSampleLevel(albedoAtlas, linSamp, uv2, layer, 0.0);
  let n0 = textureSampleLevel(normalAtlas, linSamp, uv0, layer, 0.0);
  let n1 = textureSampleLevel(normalAtlas, linSamp, uv1, layer, 0.0);
  let n2 = textureSampleLevel(normalAtlas, linSamp, uv2, layer, 0.0);

  let alpha = a0.a * w0 + a1.a * w1 + a2.a * w2;
  if (alpha < 0.45) { discard; }

  let wSum = max(1e-4, a0.a * w0 + a1.a * w1 + a2.a * w2);
  let albSrgb = (a0.rgb * a0.a * w0 + a1.rgb * a1.a * w1 + a2.rgb * a2.a * w2) / wSum;
  let albLin = pow(max(albSrgb, vec3f(0.0)), vec3f(2.2));
  let nMix = (n0 * a0.a * w0 + n1 * a1.a * w1 + n2 * a2.a * w2) / wSum;
  let objN = normalize(nMix.xyz * 2.0 - 1.0);
  let emBoost = nMix.a * 4.0;

  let flags = frame.hizInfo.y;
  let dbg = flags & 15u;
  let hdrLinear = (flags & 16u) != 0u;

  let inst = instances[inp.instAndSlot.x];
  let m0 = inst.model[0].xyz; let m1 = inst.model[1].xyz; let m2 = inst.model[2].xyz;
  let cf0 = cross(m1, m2); let sg = select(1.0, -1.0, dot(m0, cf0) < 0.0);
  let N = normalize(mat3x3f(cf0 * sg, cross(m2, m0) * sg, cross(m0, m1) * sg) * objN);
  if (dbg == 4u) {
    // LOD Heatmap: Electric Magenta for GPU Octahedral Impostors!
    return vec4f(mix(albLin, vec3f(0.95, 0.16, 0.92), 0.72), 1.0);
  }
  if (dbg == 2u) { return vec4f(N * 0.5 + 0.5, 1.0); }

  let toCam = frame.camPosTime.xyz - inp.worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = normalize(frame.sunDirInt.xyz);
  var col: vec3f;
  if (envP[0].x > 0.5) {
    let sh = sampleCsmShadow(inp.worldPos, N, L, dist, inp.pos.xy, 3);
    col = (evalGgxBrdf(N, V, L, albLin, 0.85, 0.0) + evalFoliageTransmission(N, V, L, albLin)) * frame.sunColorAmb.rgb * frame.sunDirInt.w * sh;
    col += evalDirectLocalLights(inp.worldPos, N, V, albLin, 0.85, 0.0, 1.0, inp.pos.xy, 8u);
    col += evalUnifiedIbl(inp.worldPos, N, V, albLin, 0.85, 0.0, 1.0, 0.0, 0.0).rgb + albLin * emBoost;
  } else {
    let ndl = max(dot(N, L), 0.0);
    let skyDiff = mix(vec3f(0.11, 0.12, 0.14), vec3f(0.32, 0.42, 0.58), N.y * 0.5 + 0.5);
    col = albLin * (frame.sunColorAmb.rgb * frame.sunDirInt.w * ndl * 0.31831 + skyDiff * frame.sunColorAmb.w) + albLin * emBoost;
  }
  let fogAmt = select(clamp((dist - 135.0) / 400.0, 0.0, 0.85), 0.0, (flags & 64u) != 0u);
  if (fogAmt > 0.001) { col = mix(col, evalEnvSkyDir(-V), fogAmt * fogAmt); }
  // HDR alpha: diffuse albedo luminance after fog, read by the GI pass. The atlas holds no metallic value: impostors
  // shade metal as a diffuse surface, and their alpha matches that
  return select(vec4f(acesFilm(col), 1.0), vec4f(col, dot(albLin, vec3f(0.2126, 0.7152, 0.0722)) * (1.0 - fogAmt * fogAmt)), hdrLinear);
}

@fragment
fn imp_fs(inp: ImpOut) -> @location(0) vec4f {
  return evalImpostorPixel(inp);
}

@fragment
fn imp_mrt_fs(inp: ImpOut) -> ImpMRT {
  return ImpMRT(evalImpostorPixel(inp), vec4f(128.0 / 255.0, 128.0 / 255.0, 1.0, 0.0));
}
`;

function hemiOctDecode(u, v) {
  const ox = u * 2 - 1, oz = v * 2 - 1;
  const x = (ox + oz) * 0.5, z = (ox - oz) * 0.5;
  const y = Math.max(0.002, 1 - Math.abs(x) - Math.abs(z));
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

export class ImpostorPlugin {
  constructor(opts = {}) {
    this.grid = opts.grid ?? 8;
    this.atlasSize = opts.atlasSize ?? 1024;
    this.maxSlots = opts.maxSlots ?? 8;
    this.maxInstances = opts.maxInstances ?? 131072;
    this._slotCursor = 0;
    this._freeSlots = [];
    this._meshSlots = new Map();
    this._resetArgs = new Uint32Array([6, 0, 0, 0]);
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage, T = GPUTextureUsage;

    this.impQueue = d.createBuffer({ size: this.maxInstances * 4, usage: U.STORAGE });
    this.impArgs = d.createBuffer({ size: 16, usage: U.STORAGE | U.INDIRECT | U.COPY_DST });
    this.gridUbo = d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    d.queue.writeBuffer(this.gridUbo, 0, new Float32Array([this.grid, 1 / this.grid, 0, 0]));
    this.bakeUbo = d.createBuffer({ size: 80, usage: U.UNIFORM | U.COPY_DST });

    const uAtlas = T.RENDER_ATTACHMENT | T.TEXTURE_BINDING;
    this.albedoAtlas = d.createTexture({ size: [this.atlasSize, this.atlasSize, this.maxSlots], format: 'rgba8unorm', usage: uAtlas });
    this.normalAtlas = d.createTexture({ size: [this.atlasSize, this.atlasSize, this.maxSlots], format: 'rgba8unorm', usage: uAtlas });
    this._bakeDepth = d.createTexture({ size: [this.atlasSize, this.atlasSize], format: 'depth32float', usage: T.RENDER_ATTACHMENT });
    this.linSamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };
    const [mBake, mCull, mDraw] = await Promise.all([
      mkMod('impBake', SHADER_IMP_BAKE),
      mkMod('impCull', SHADER_IMP_CULL),
      mkMod('impDraw', SHADER_IMP_DRAW),
    ]);

    const mkDraw = (format, mrt = false) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mDraw, entryPoint: 'imp_vs' },
      fragment: {
        module: mDraw,
        entryPoint: mrt ? 'imp_mrt_fs' : 'imp_fs',
        targets: mrt ? [{ format }, { format: 'rgba8unorm' }] : [{ format }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    });

    [this.pBake, this.pCull, this.pDrawSdr, this.pDrawHdr, this.pDrawHdrNrm] = await Promise.all([
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mBake, entryPoint: 'bake_vs' },
        fragment: { module: mBake, entryPoint: 'bake_fs', targets: [{ format: 'rgba8unorm' }, { format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mCull, entryPoint: 'imp_cull_cs' } }),
      mkDraw(this.r.format),
      mkDraw('rgba16float'),
      mkDraw('rgba16float', true),
    ]);

    this._rebuildDrawTexBindGroups();
    this.onTextureArrayRebuilt();
    this.onMegaRebuilt();
  }

  _rebuildDrawTexBindGroups() {
    const r = this.r;
    if (!this.pDrawHdr || !r?.shadowTex) return;
    const atlasEntries = [
      [0, this.albedoAtlas.createView({ dimension: '2d-array' })],
      [1, this.normalAtlas.createView({ dimension: '2d-array' })],
      [2, this.linSamp],
      [3, r.shadowTex.createView({ dimension: '2d-array' })],
      [4, r.shadowSampler],
      [5, r.clusterLightBuf],
      [6, r.lightUbo],
      [7, r.envTex.createView({ dimension: 'cube-array' })],
      [8, r.envSampler],
      [9, r.envUbo],
      [10, r.shTexR.createView({ dimension: '3d' })],
      [11, r.shTexG.createView({ dimension: '3d' })],
      [12, r.shTexB.createView({ dimension: '3d' })],
      [13, r.spotShadowTex.createView({ dimension: '2d-array' })],
    ];
    this.bgDrawTexSdr = r._bg(this.pDrawSdr, 1, atlasEntries);
    this.bgDrawTexHdr = r._bg(this.pDrawHdr, 1, atlasEntries);
    this.bgDrawTexHdrNrm = r._bg(this.pDrawHdrNrm, 1, atlasEntries);
  }

  onShadowRebuilt() {
    this._rebuildDrawTexBindGroups();
  }

  onClusterLightsRebuilt() {
    this._rebuildDrawTexBindGroups();
  }

  onEnvironmentRebuilt() {
    this._rebuildDrawTexBindGroups();
  }

  onTextureArrayRebuilt() {
    if (!this.pBake) return;
    this.bgBakeMat = this.r._bg(this.pBake, 1, [
      [0, this.r.matUbo],
      [1, this.r.texArray.createView({ dimension: '2d-array' })],
      [2, this.r.texSampler],
    ]);
  }

  onMegaRebuilt() {
    const r = this.r;
    if (!this.pCull || !r.megaPhysBuf) return;
    this.bgCull = r._bg(this.pCull, 0, [
      [0, r.frameUbo], [1, r.instanceBuf], [2, r.meshMetaBuf], [3, this.impQueue], [4, this.impArgs],
    ]);
    const drawGeo = [[0, r.frameUbo], [1, r.instanceBuf], [2, r.meshMetaBuf], [3, this.impQueue], [4, this.gridUbo]];
    this.bgDrawGeoSdr = r._bg(this.pDrawSdr, 0, drawGeo);
    this.bgDrawGeoHdr = r._bg(this.pDrawHdr, 0, drawGeo);
    this.bgDrawGeoHdrNrm = r._bg(this.pDrawHdrNrm, 0, drawGeo);
    this.bgBakeGeo = r._bg(this.pBake, 0, [
      [0, this.bakeUbo], [1, r.megaPhysBuf], [2, r.megaCornerBuf], [3, r.megaIndexBuf], [4, r.clusterBuf],
    ]);
  }

  /**
   * Automatically bakes an 8x8 (64-angle) Hemi-Octahedral 3D Impostor atlas for `meshId` on GPU (~2 ms!)
   * and registers its distance handoff threshold with the core GPU cull pipeline.
   */
  bakeMesh(meshId, opts = {}) {
    const info = this.r._meshInfos[meshId];
    if (!info || info.isSkinned) return -1;
    let slot;
    if (this._meshSlots.has(meshId)) {
      slot = this._meshSlots.get(meshId);
    } else if (this._freeSlots.length > 0) {
      slot = this._freeSlots.pop();
    } else {
      if (this._slotCursor >= this.maxSlots) throw new Error(`Max impostor slots (${this.maxSlots}) exceeded`);
      slot = this._slotCursor++;
    }
    this._meshSlots.set(meshId, slot);
    const switchDist = opts.switchDist ?? Math.max(45, info.radius * 18);

    // Ensure Mega-Buffer & Materials are uploaded to GPU before baking!
    this.r.flushMegaBuffers();
    const d = this.r.device;

    const G = this.grid;
    const cellPx = this.atlasSize / G;
    const [cx, cy, cz] = info.center;
    const rad = info.radius;
    const view = new Float32Array(16), proj = new Float32Array(16), vp = new Float32Array(16);
    mat4OrthoWebGPU(proj, -rad, rad, -rad, rad, 0.01, rad * 4.0);

    // Pre-write all 64 cell matrices into one uniform buffer array or bake cell-by-cell cleanly
    const cellUboBytes = 256; // WebGPU dynamic uniform alignment
    const allCells = new ArrayBuffer(G * G * cellUboBytes);
    for (let gy = 0; gy < G; gy++) {
      for (let gx = 0; gx < G; gx++) {
        const [dx, dy, dz] = hemiOctDecode(gx / (G - 1), gy / (G - 1));
        const upZ = Math.abs(dy) > 0.98 ? 1 : 0;
        const upY = 1 - upZ;
        mat4LookAt(view, cx + dx * rad * 2, cy + dy * rad * 2, cz + dz * rad * 2, cx, cy, cz, 0, upY, upZ);
        mat4Mul(vp, 0, proj, 0, view, 0);
        const off = (gy * G + gx) * cellUboBytes;
        new Float32Array(allCells, off, 16).set(vp);
        new Uint32Array(allCells, off + 64, 4).set([info.lod0Start, this.r.dxt5nm ? 1 : 0, 0, 0]);
      }
    }
    const cellBuf = d.createBuffer({ size: allCells.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(cellBuf, 0, allCells);

    const enc = d.createCommandEncoder();
    const albView = this.albedoAtlas.createView({ dimension: '2d', baseArrayLayer: slot, arrayLayerCount: 1 });
    const nrmView = this.normalAtlas.createView({ dimension: '2d', baseArrayLayer: slot, arrayLayerCount: 1 });
    const depView = this._bakeDepth.createView();

    for (let gy = 0; gy < G; gy++) {
      for (let gx = 0; gx < G; gx++) {
        const first = gx === 0 && gy === 0;
        const off = (gy * G + gx) * cellUboBytes;
        enc.copyBufferToBuffer(cellBuf, off, this.bakeUbo, 0, 80);
        const rp = enc.beginRenderPass({
          colorAttachments: [
            { view: albView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: first ? 'clear' : 'load', storeOp: 'store' },
            { view: nrmView, clearValue: { r: 0.5, g: 0.5, b: 1, a: 0 }, loadOp: first ? 'clear' : 'load', storeOp: 'store' },
          ],
          depthStencilAttachment: { view: depView, depthClearValue: 1.0, depthLoadOp: first ? 'clear' : 'load', depthStoreOp: 'store' },
        });
        rp.setViewport(gx * cellPx, gy * cellPx, cellPx, cellPx, 0, 1);
        rp.setScissorRect(gx * cellPx, gy * cellPx, cellPx, cellPx);
        rp.setPipeline(this.pBake);
        rp.setBindGroup(0, this.bgBakeGeo);
        rp.setBindGroup(1, this.bgBakeMat);
        rp.draw(384, info.lod0Count, 0, 0);
        rp.end();
      }
    }
    d.queue.submit([enc.finish()]);
    cellBuf.destroy();

    this.r.setMeshImpostor(meshId, slot, switchDist);
    return slot;
  }

  freeMesh(meshId) {
    const slot = this._meshSlots.get(meshId);
    if (slot === undefined) return false;
    this._meshSlots.delete(meshId);
    this._freeSlots.push(slot);
    this.r?.setMeshImpostor(meshId, 0xffffffff, 1e9);
    return true;
  }

  onMeshUnloaded(meshId) {
    this.freeMesh(meshId);
  }

  onResize() {
    this._depthView = this.r?.depthTex?.createView() || null;
  }

  onBeforeRender() {
    if (this._meshSlots.size === 0) return;
    this.r.device.queue.writeBuffer(this.impArgs, 0, this._resetArgs);
  }

  onAfterOpaque(enc, targetView, depthTex, scene) {
    if (this._meshSlots.size === 0 || !this.bgCull || scene.count === 0) return;
    if (!this._depthView || this._boundDepth !== depthTex) {
      this._depthView = depthTex.createView();
      this._boundDepth = depthTex;
    }
    // 1. GPU cull all distant impostor instances in 1 compute pass
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pCull);
    cp.setBindGroup(0, this.bgCull);
    cp.dispatchWorkgroups(Math.ceil(scene.count / 64), 1, 1);
    cp.end();

    // 2. Render all visible Octahedral 3D Impostors in 1 single drawIndirect over Reverse-Z depth!
    const hdr = this.r.hdrMode;
    const useNrm = hdr && this.r.normalMode && this.r.normalTex;
    if (useNrm && this._boundNrm !== this.r.normalTex) {
      this._nrmView = this.r.normalTex.createView();
      this._boundNrm = this.r.normalTex;
    }
    const rp = enc.beginRenderPass({
      colorAttachments: useNrm
        ? [{ view: targetView, loadOp: 'load', storeOp: 'store' }, { view: this._nrmView, loadOp: 'load', storeOp: 'store' }]
        : [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this._depthView, depthLoadOp: 'load', depthStoreOp: 'store' },
    });
    rp.setPipeline(useNrm ? this.pDrawHdrNrm : (hdr ? this.pDrawHdr : this.pDrawSdr));
    rp.setBindGroup(0, useNrm ? this.bgDrawGeoHdrNrm : (hdr ? this.bgDrawGeoHdr : this.bgDrawGeoSdr));
    rp.setBindGroup(1, useNrm ? this.bgDrawTexHdrNrm : (hdr ? this.bgDrawTexHdr : this.bgDrawTexSdr));
    rp.drawIndirect(this.impArgs, 0);
    rp.end();
  }

  dispose() {
    this.impQueue?.destroy(); this.impArgs?.destroy(); this.gridUbo?.destroy(); this.bakeUbo?.destroy();
    this.albedoAtlas?.destroy(); this.normalAtlas?.destroy(); this._bakeDepth?.destroy();
  }
}
