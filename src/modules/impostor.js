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
struct MaterialBlock { items: array<MaterialData, 256> }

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
  @location(2) height: f32,
}

@fragment
fn bake_fs(inp: BakeOut) -> BakeFrag {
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
  // Height above the view plane through the mesh center, -1..1 radius (the view volume is 4 radii deep)
  return BakeFrag(vec4f(colSrgb, 1.0), vec4f(n, emStrength), 1.5 - 2.0 * inp.pos.z);
}
`;

// Averages 2x2 texels: the bake is drawn at twice the size, then shrunk into mip 0 and the smaller mips
const SHADER_IMP_MIP = /* wgsl */ `
@group(0) @binding(0) var src0: texture_2d<f32>;
@group(0) @binding(1) var src1: texture_2d<f32>;
@group(0) @binding(2) var src2: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
struct MipOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex
fn mip_vs(@builtin(vertex_index) i: u32) -> MipOut {
  let c = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return MipOut(vec4f(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, 0.0, 1.0), c);
}
struct MipFrag { @location(0) a: vec4f, @location(1) b: vec4f, @location(2) c: f32 }
@fragment
fn mip_fs(inp: MipOut) -> MipFrag {
  return MipFrag(
    textureSampleLevel(src0, linSamp, inp.uv, 0.0),
    textureSampleLevel(src1, linSamp, inp.uv, 0.0),
    textureSampleLevel(src2, linSamp, inp.uv, 0.0).r,
  );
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
@group(1) @binding(14) var heightAtlas: texture_2d_array<f32>;

struct ImpOut {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  // Where the camera ray meets baked view k at height h: (rayK.xy + rayK.zw * h) / rayDepth[k], exact under perspective
  @location(1) ray0: vec4f,
  @location(2) ray1: vec4f,
  @location(3) ray2: vec4f,
  @location(4) rayDepth: vec3f,
  @location(5) @interpolate(flat) view0: vec4f, // xy=cell in its layer, z=layer, w=blend weight
  @location(6) @interpolate(flat) view1: vec4f,
  @location(7) @interpolate(flat) view2: vec4f,
  @location(8) @interpolate(flat) instId: u32,
  @location(9) @interpolate(flat) perLayerLod: vec2f, // x=cells per layer side, y=atlas mip level
}

// Slot word: bits 0-7 first atlas layer, 8-15 detail (layers per side), 16-23 cell half-width as a fraction of the radius

fn hemiOctEncode(dIn: vec3f) -> vec2f {
  var d = dIn;
  d.y = max(d.y, 0.001);
  d = normalize(d);
  let l1 = abs(d.x) + abs(d.y) + abs(d.z);
  let x = d.x / l1;
  let z = d.z / l1;
  return clamp(vec2f((x + z) * 0.5 + 0.5, (x - z) * 0.5 + 0.5), vec2f(0.0), vec2f(1.0));
}

struct ViewRay { ray: vec4f, depth: f32 }

// p and cam are relative to the mesh center in radii, in object space
fn viewRay(cell: vec2f, p: vec3f, cam: vec3f, width: f32) -> ViewRay {
  // Same camera frame as in the bake
  let o = cell / (gridParam.x - 1.0) * 2.0 - 1.0;
  let xz = vec2f(o.x + o.y, o.x - o.y) * 0.5;
  let n = normalize(vec3f(xz.x, max(0.002, 1.0 - abs(xz.x) - abs(xz.y)), xz.y));
  let right = normalize(cross(select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(n.y) > 0.98), n));
  let toUv = mat2x3f(right * 0.5 / width, cross(n, right) * -0.5);
  let d = p - cam;
  return ViewRay(vec4f((cam * dot(p, n) - p * dot(cam, n)) * toUv, d * toUv), dot(d, n));
}

fn viewCell(cell: vec2f, slot: u32, perLayer: f32, w: f32) -> vec4f {
  let page = floor(cell / perLayer);
  return vec4f(cell - page * perLayer, f32(slot & 255u) + page.y * f32((slot >> 8u) & 255u) + page.x, w);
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

  let width = f32((mm.lodStarts.w >> 16u) & 255u) / 255.0;
  let wRight = (inst.model * vec4f(lRight * mm.lodErrRad.w * width, 0.0)).xyz;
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

  // Compute enclosing triangle of 3 octahedral cells & exact barycentric weights
  let gMax = gridParam.x - 1.0;
  let oct = hemiOctEncode(lv) * gMax;
  let f = floor(min(oct, vec2f(gMax - 0.001)));
  let fr = oct - f;
  let upper = fr.x > fr.y;
  let c0 = f;
  let c1 = f + vec2f(1.0, 1.0);
  let c2 = f + select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), upper);
  // Seen from the ground, one view has almost no weight. Weights fade to exact zero, so its texture reads are skipped
  var w = max(vec3f(1.0 - max(fr.x, fr.y), min(fr.x, fr.y), abs(fr.x - fr.y)) - 0.05, vec3f(0.0));
  w /= w.x + w.y + w.z;
  let scale = vec3f(length(inst.model[0].xyz), length(inst.model[1].xyz), length(inst.model[2].xyz));
  let camRel = frame.camPosTime.xyz - wc;
  let cam = vec3f(dot(camRel, r0), dot(camRel, r1), dot(camRel, r2)) / (scale * mm.lodErrRad.w);
  let p = lRight * c.x * width + lUp * c.y;
  let v0 = viewRay(c0, p, cam, width);
  let v1 = viewRay(c1, p, cam, width);
  let v2 = viewRay(c2, p, cam, width);

  let slot = mm.lodStarts.w;
  let perLayer = ceil(gridParam.x / f32((slot >> 8u) & 255u));
  // Texels of one view against the pixels it covers on screen
  let lens = length(vec3f(frame.viewProj[0].y, frame.viewProj[1].y, frame.viewProj[2].y));
  let px = mm.lodErrRad.w * scale.y * lens / length(camRel) * frame.screenParams.y;
  let lod = log2(f32(textureDimensions(albedoAtlas).x) / perLayer / px);
  return ImpOut(
    frame.viewProj * vec4f(wp, 1.0), wp, v0.ray, v1.ray, v2.ray, vec3f(v0.depth, v1.depth, v2.depth),
    viewCell(c0, slot, perLayer, w.x), viewCell(c1, slot, perLayer, w.y), viewCell(c2, slot, perLayer, w.z),
    instId, vec2f(perLayer, lod),
  );
}

fn acesFilm(x: vec3f) -> vec3f {
  let a = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(a, vec3f(1.0 / 2.4)) - 0.055, a * 12.92, a <= vec3f(0.0031308));
}

struct ImpTexel { alb: vec4f, uv: vec2f }

// Reads one baked view at the point where the camera ray meets the mesh, so the three blended views line up
fn sampleView(view: vec4f, ray: vec4f, depth: f32, perLayerLod: vec2f) -> ImpTexel {
  if (view.w == 0.0) { return ImpTexel(vec4f(0.0), vec2f(0.0)); }
  let mid = view.xy + 0.5;
  let layer = u32(view.z);
  let flatUv = (mid + clamp(ray.xy / depth, vec2f(-0.49), vec2f(0.49))) / perLayerLod.x;
  let h = textureSampleLevel(heightAtlas, linSamp, flatUv, layer, perLayerLod.y).r * 2.0 - 1.0;
  let uv = (mid + clamp((ray.xy + ray.zw * h) / depth, vec2f(-0.49), vec2f(0.49))) / perLayerLod.x;
  return ImpTexel(textureSampleLevel(albedoAtlas, linSamp, uv, layer, perLayerLod.y) * view.w, uv);
}

fn sampleNormal(view: vec4f, uv: vec2f, lod: f32) -> vec4f {
  if (view.w == 0.0) { return vec4f(0.0); }
  return textureSampleLevel(normalAtlas, linSamp, uv, u32(view.z), lod) * view.w;
}

struct ImpMRT {
  @location(0) color: vec4f,
  @location(1) normal: vec4f,
}

fn evalImpostorPixel(inp: ImpOut) -> vec4f {
  let t0 = sampleView(inp.view0, inp.ray0, inp.rayDepth.x, inp.perLayerLod);
  let t1 = sampleView(inp.view1, inp.ray1, inp.rayDepth.y, inp.perLayerLod);
  let t2 = sampleView(inp.view2, inp.ray2, inp.rayDepth.z, inp.perLayerLod);

  // The atlas is empty (all zero) around the mesh, so filtered texels are already weighted by their coverage
  let albMix = t0.alb + t1.alb + t2.alb;
  if (albMix.a < 0.45) { discard; }
  let albSrgb = albMix.rgb / albMix.a;
  let albLin = pow(max(albSrgb, vec3f(0.0)), vec3f(2.2));
  let lod = inp.perLayerLod.y;
  let nMix = (sampleNormal(inp.view0, t0.uv, lod) + sampleNormal(inp.view1, t1.uv, lod) + sampleNormal(inp.view2, t2.uv, lod)) / albMix.a;
  let objN = normalize(nMix.xyz * 2.0 - 1.0);
  let emBoost = nMix.a * 4.0;

  let flags = frame.hizInfo.y;
  let dbg = flags & 15u;
  let hdrLinear = (flags & 16u) != 0u;

  let inst = instances[inp.instId];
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
  if (hdrLinear) {
    return vec4f(col, dot(albLin, vec3f(0.2126, 0.7152, 0.0722)) * (1.0 - fogAmt * fogAmt));
  }
  return vec4f(acesFilm(col), 1.0);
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

const MIPS = 4; // an 8x8 atlas of 1024 px still has 16 px per view in the last mip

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
    const atlas = { size: [this.atlasSize, this.atlasSize, this.maxSlots], mipLevelCount: MIPS, format: 'rgba8unorm', usage: uAtlas };
    this.albedoAtlas = d.createTexture(atlas);
    this.normalAtlas = d.createTexture(atlas);
    this.heightAtlas = d.createTexture({ ...atlas, format: 'r8unorm' });
    this.linSamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };
    const [mBake, mMip, mCull, mDraw] = await Promise.all([
      mkMod('impBake', SHADER_IMP_BAKE),
      mkMod('impMip', SHADER_IMP_MIP),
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

    const bakeTargets = [{ format: 'rgba8unorm' }, { format: 'rgba8unorm' }, { format: 'r8unorm' }];
    [this.pBake, this.pMip, this.pCull, this.pDrawSdr, this.pDrawHdr, this.pDrawHdrNrm] = await Promise.all([
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mBake, entryPoint: 'bake_vs' },
        fragment: { module: mBake, entryPoint: 'bake_fs', targets: bakeTargets },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mMip, entryPoint: 'mip_vs' },
        fragment: { module: mMip, entryPoint: 'mip_fs', targets: bakeTargets },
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
      [14, this.heightAtlas.createView({ dimension: '2d-array' })],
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

  /** Finds `n` neighbouring free atlas layers. */
  _allocLayers(n) {
    const used = [...this._meshSlots.values()];
    for (let at = 0; at + n <= this.maxSlots; at++) {
      if (used.every((u) => at + n <= u.slot || at >= u.slot + u.detail ** 2)) return at;
    }
    throw new Error(`Max impostor slots (${this.maxSlots}) exceeded`);
  }

  /**
   * Automatically bakes an 8x8 (64-angle) Hemi-Octahedral 3D Impostor atlas for `meshId` on GPU
   * and registers its distance handoff threshold with the core GPU cull pipeline.
   * `detail: 2` gives every view twice the pixels per side and takes 4 atlas slots instead of 1.
   */
  bakeMesh(meshId, opts = {}) {
    const info = this.r._meshInfos[meshId];
    if (!info || info.isSkinned) return -1;
    let { slot, detail } = this._meshSlots.get(meshId) ?? {};
    const wanted = opts.detail ?? detail ?? 1;
    if (detail !== wanted) {
      if (detail) this.freeMesh(meshId);
      detail = wanted;
      slot = this._allocLayers(detail * detail);
      this._meshSlots.set(meshId, { slot, detail });
    }
    const switchDist = opts.switchDist ?? Math.max(45, info.radius * 18);

    // Ensure Mega-Buffer & Materials are uploaded to GPU before baking!
    this.r.flushMegaBuffers();
    const d = this.r.device;

    const G = this.grid;
    const perLayer = Math.ceil(G / detail);
    const cellPx = (this.atlasSize * 2) / perLayer;
    const [cx, cy, cz] = info.center;
    const rad = info.radius;
    // Views turn around the vertical axis, so a tall mesh fits a narrower cell. The two steepest view rings use a tilted
    // right vector (up to 0.2 of the height), and the margin keeps neighbouring views apart in the smaller mips
    const pos = info._mesh.physPositions;
    let halfW = 0;
    for (let i = 0; i < pos.length; i += 4) {
      const x = pos[i] - cx, y = pos[i + 1] - cy, z = pos[i + 2] - cz;
      halfW = Math.max(halfW, Math.hypot(x, z), Math.abs(x) + Math.abs(y) * 0.2);
    }
    const width = Math.min(255, Math.ceil((halfW / rad) * 1.07 * 255)) || 255;
    const radW = (rad * width) / 255;
    const view = new Float32Array(16), proj = new Float32Array(16), vp = new Float32Array(16);
    mat4OrthoWebGPU(proj, -radW, radW, -rad, rad, 0.01, rad * 4.0);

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
    const big = { size: [this.atlasSize * 2, this.atlasSize * 2], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING };
    const temp = ['rgba8unorm', 'rgba8unorm', 'r8unorm', 'depth32float'].map((format) => d.createTexture({ ...big, format }));
    const tempViews = temp.map((t) => t.createView());
    const pass = (views, loadOp, depth) => enc.beginRenderPass({
      colorAttachments: views.map((view, i) => ({ view, clearValue: i < 2 ? [0, 0, 0, 0] : [0.5, 0, 0, 0], loadOp, storeOp: 'store' })),
      depthStencilAttachment: depth && { view: depth, depthClearValue: 1.0, depthLoadOp: loadOp, depthStoreOp: 'store' },
    });

    for (let layer = 0; layer < detail * detail; layer++) {
      const px = (layer % detail) * perLayer, py = Math.floor(layer / detail) * perLayer;
      let loadOp = 'clear';
      for (let gy = py; gy < Math.min(G, py + perLayer); gy++) {
        for (let gx = px; gx < Math.min(G, px + perLayer); gx++) {
          enc.copyBufferToBuffer(cellBuf, (gy * G + gx) * cellUboBytes, this.bakeUbo, 0, 80);
          const rp = pass(tempViews.slice(0, 3), loadOp, tempViews[3]);
          loadOp = 'load';
          rp.setViewport((gx - px) * cellPx, (gy - py) * cellPx, cellPx, cellPx, 0, 1);
          rp.setPipeline(this.pBake);
          rp.setBindGroup(0, this.bgBakeGeo);
          rp.setBindGroup(1, this.bgBakeMat);
          rp.draw(384, info.lod0Count, 0, 0);
          rp.end();
        }
      }
      let from = tempViews.slice(0, 3);
      for (let m = 0; m < MIPS; m++) {
        const to = [this.albedoAtlas, this.normalAtlas, this.heightAtlas].map((t) => t.createView({
          dimension: '2d', baseArrayLayer: slot + layer, arrayLayerCount: 1, baseMipLevel: m, mipLevelCount: 1,
        }));
        const rp = pass(to, 'clear');
        rp.setPipeline(this.pMip);
        rp.setBindGroup(0, this.r._bg(this.pMip, 0, [...from, this.linSamp]));
        rp.draw(3);
        rp.end();
        from = to;
      }
    }
    d.queue.submit([enc.finish()]);
    cellBuf.destroy();
    for (const t of temp) t.destroy();

    this.r.setMeshImpostor(meshId, slot | (detail << 8) | (width << 16), switchDist);
    return slot;
  }

  freeMesh(meshId) {
    if (!this._meshSlots.delete(meshId)) return false;
    this.r?.setMeshImpostor(meshId, 0xffffffff, 1e9);
    return true;
  }

  onMeshUnloaded(meshId) {
    this.freeMesh(meshId);
  }

  onBeforeRender() {
    if (this._meshSlots.size === 0) return;
    this.r.device.queue.writeBuffer(this.impArgs, 0, this._resetArgs);
  }

  onBeforeOpaque(enc, scene) {
    if (this._meshSlots.size === 0 || !this.bgCull || scene.count === 0) return;
    // 1. GPU cull all distant impostor instances in 1 compute pass
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pCull);
    cp.setBindGroup(0, this.bgCull);
    cp.dispatchWorkgroups(Math.ceil(scene.count / 64), 1, 1);
    cp.end();
  }

  onOpaque(enc, targetView, _depthTex, scene) {
    if (this._meshSlots.size === 0 || !this.bgCull || scene.count === 0) return;
    // 2. Render all visible Octahedral 3D Impostors in 1 single drawIndirect over Reverse-Z depth!
    const hdr = this.r.hdrMode;
    const useNrm = hdr && this.r.normalMode && this.r.normalTex;
    const rp = enc.beginRenderPass({
      colorAttachments: useNrm
        ? [{ view: targetView, loadOp: 'load', storeOp: 'store' }, { view: this.r.normalView, loadOp: 'load', storeOp: 'store' }]
        : [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this.r.depthView, depthLoadOp: 'load', depthStoreOp: 'store' },
    });
    rp.setPipeline(useNrm ? this.pDrawHdrNrm : (hdr ? this.pDrawHdr : this.pDrawSdr));
    rp.setBindGroup(0, useNrm ? this.bgDrawGeoHdrNrm : (hdr ? this.bgDrawGeoHdr : this.bgDrawGeoSdr));
    rp.setBindGroup(1, useNrm ? this.bgDrawTexHdrNrm : (hdr ? this.bgDrawTexHdr : this.bgDrawTexSdr));
    rp.drawIndirect(this.impArgs, 0);
    rp.end();
  }

  dispose() {
    this.impQueue?.destroy(); this.impArgs?.destroy(); this.gridUbo?.destroy(); this.bakeUbo?.destroy();
    this.albedoAtlas?.destroy(); this.normalAtlas?.destroy(); this.heightAtlas?.destroy();
  }
}
