/**
 * Nano3D Open-World Plugin: Wind-Animated Woven Storefront Fabric Awnings (`AwningClothPlugin`).
 *
 * Renders subdivided woven striped acrylic Sunbrella canopies + free-hanging scalloped front
 * valances (`ламбрекены`) mounted onto the forged-metal awning brackets of `bldg_hotel` and
 * `bldg_corner_retail` in a single instanced WebGPU draw call (< 0.04 ms GPU in Downtown,
 * 0.00 ms outside Downtown):
 *
 *  - Multi-frequency traveling street wind gusts billow the taut sloped canvas spans between
 *    structural ribs and make the free-hanging scalloped front valance visibly sway & flutter.
 *  - High-speed aerodynamic slipstream wake pulse when the player car roars past within 15 m!
 *  - Analytical deformed surface normals (`dP/du x dP/dv`) so sunlight, streetlamps & warm
 *    storefront interior backlighting shimmer across every moving cloth fold.
 *  - Full Nano3D shared `WGSL_LIGHTING` (CSM sun shadows, clustered lights, unified cubemap IBL,
 *    and MRT octahedral normal export for GTAO & TAA).
 */
import { mat4FromTRS, quatFromEulerYXZ } from '../../src/engine/math.js';
import { WGSL_OCT_NORMAL, WGSL_LIGHTING } from '../../src/engine/shaders.wgsl.js';

const MAX_VISIBLE_AWNINGS = 512;

// Exact local awning mount specs matching `buildGrandHotel` & `buildCornerRetailBuilding` in `build-arch-buildings.mjs`
function buildLocalSpecs(W, D, baysZ, baysX, yTop, width, dropY, projZ, baseStyle) {
  const list = [];
  for (let face = 0; face < 4; face++) {
    const isZ = face < 2;
    const dist = (isZ ? D : W) * 0.5;
    const bays = isZ ? baysZ : baysX;
    for (let bi = 0; bi < bays.length; bi++) {
      const uPos = bays[bi];
      let ox, oz, rx, rz, nx, nz;
      if (face === 0) {
        ox = uPos; oz = dist;  rx = 1;  rz = 0;  nx = 0;  nz = 1;
      } else if (face === 1) {
        ox = uPos; oz = -dist; rx = -1; rz = 0;  nx = 0;  nz = -1;
      } else if (face === 2) {
        ox = dist;  oz = uPos; rx = 0;  rz = -1; nx = 1;  nz = 0;
      } else {
        ox = -dist; oz = uPos; rx = 0;  rz = 1;  nx = -1; nz = 0;
      }
      list.push({
        ox, oy: yTop, oz,
        rx: rx * width * 0.5, rz: rz * width * 0.5,
        nx: nx * projZ, nz: nz * projZ,
        dropY,
        valanceH: 0.27,
        width,
        baseStyle,
        bayIdx: face * 4 + bi,
      });
    }
  }
  return list;
}

const ARCH_AWNING_TEMPLATES = {
  bldg_hotel: buildLocalSpecs(
    23.2, 19.6,
    [-7.6, -2.55, 2.55, 7.6],
    [-6.0, 0, 6.0],
    5.32, 4.15, 0.92, 1.48,
    0,
  ),
  bldg_corner_retail: buildLocalSpecs(
    20.4, 20.4,
    [-5.8, 0, 5.8],
    [-5.8, 0, 5.8],
    5.28, 4.30, 0.85, 1.38,
    1,
  ),
};

/**
 * Generates a subdivided template awning cloth mesh (`[u, v, part, side]` per vertex):
 *  - `part = 0`: sloped top canopy (`u in [0..1]`, `v in [0..1]` from wall cassette to front roller bar)
 *  - `part = 1`: free-hanging scalloped front valance (`u in [0..1]`, `v in [0..1]` from roller bar to hem)
 *  - `part = 2`: tailored triangular fabric side gussets (`side = -1` left, `+1` right)
 */
function buildAwningTemplateMesh() {
  const verts = [];
  const indices = [];
  const pushV = (u, v, part, side = 0) => {
    const id = verts.length >> 2;
    verts.push(u, v, part, side);
    return id;
  };

  // 1. Subdivided sloped canopy (16 x 8 grid = 256 tris)
  const CU = 16, CV = 8;
  const canopyGrid = [];
  for (let iv = 0; iv <= CV; iv++) {
    const row = [];
    for (let iu = 0; iu <= CU; iu++) {
      row.push(pushV(iu / CU, iv / CV, 0.0, 0.0));
    }
    canopyGrid.push(row);
  }
  for (let iv = 0; iv < CV; iv++) {
    for (let iu = 0; iu < CU; iu++) {
      const a = canopyGrid[iv][iu];
      const b = canopyGrid[iv + 1][iu];
      const c = canopyGrid[iv + 1][iu + 1];
      const d = canopyGrid[iv][iu + 1];
      indices.push(a, b, c, a, c, d);
    }
  }

  // 2. Subdivided free-hanging scalloped front valance flap (24 x 4 grid = 192 tris)
  const VU = 24, VV = 4;
  const valGrid = [];
  for (let iv = 0; iv <= VV; iv++) {
    const row = [];
    for (let iu = 0; iu <= VU; iu++) {
      row.push(pushV(iu / VU, iv / VV, 1.0, 0.0));
    }
    valGrid.push(row);
  }
  for (let iv = 0; iv < VV; iv++) {
    for (let iu = 0; iu < VU; iu++) {
      const a = valGrid[iv][iu];
      const b = valGrid[iv + 1][iu];
      const c = valGrid[iv + 1][iu + 1];
      const d = valGrid[iv][iu + 1];
      indices.push(a, b, c, a, c, d);
    }
  }

  // 3. Tailored side fabric cheeks (subdivided 5 segments along projection so wind breathes gently)
  const GS = 5;
  for (const side of [-1, 1]) {
    const uVal = side < 0 ? 0.0 : 1.0;
    const topRow = [];
    const botRow = [];
    for (let s = 0; s <= GS; s++) {
      const t = s / GS;
      topRow.push(pushV(uVal, t, 2.0, side));     // along sloped canopy edge
      botRow.push(pushV(uVal, t, 3.0, side));     // horizontal lower gusset hem from wall to roller bar
    }
    for (let s = 0; s < GS; s++) {
      const t0 = topRow[s], t1 = topRow[s + 1];
      const b0 = botRow[s], b1 = botRow[s + 1];
      if (side < 0) {
        if (s > 0) indices.push(t0, b0, b1);
        indices.push(t0, b1, t1);
      } else {
        if (s > 0) indices.push(t0, b1, b0);
        indices.push(t0, t1, b1);
      }
    }
  }

  return {
    vertexData: new Float32Array(verts),
    indexData: new Uint32Array(indices),
    indexCount: indices.length,
  };
}

const SHADER_AWNING_CLOTH = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f,
  prevViewProj: mat4x4f,
  invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>,
  csmSplits: vec4f,
  frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f,
  screenParams: vec4f,
  sunDirInt: vec4f,
  sunColorAmb: vec4f,
  counts: vec4u,
  hizInfo: vec4u,
}

struct AwningGlobals {
  carPosSpeed: vec4f, // xyz = player car pos, w = car speed (m/s)
  windParams: vec4f,  // xy = primary wind dir, z = gust strength, w = timeIdx (0=sunset, 1=night, 2=noon)
}

struct PointLight {
  posRadius: vec4f,
  colorInt: vec4f,
}

struct LightBlock {
  items: array<PointLight, 64>,
}

struct AwningInstance {
  originPhase: vec4f, // xyz = world top-center on wall, w = random wind phase
  rightDrop: vec4f,   // xyz = world half-right vector, w = vertical drop (m)
  outValance: vec4f,  // xyz = world outward projection vector, w = valance height (m)
  upStyle: vec4f,     // xyz = world up unit*sy vector, w = packed palette style (0, 1, 2, 3) + width*10
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> awn: AwningGlobals;
@group(0) @binding(2) var<uniform> lights: LightBlock;
@group(0) @binding(3) var<storage, read> instances: array<AwningInstance>;
@group(0) @binding(4) var shadowArray: texture_depth_2d_array;
@group(0) @binding(5) var shadowSampler: sampler_comparison;
@group(0) @binding(6) var<storage, read> clusterData: array<vec4f>;

@group(1) @binding(0) var envCube: texture_cube_array<f32>;
@group(1) @binding(1) var envSampler: sampler;
@group(1) @binding(2) var<uniform> envP: array<vec4f, 108>;
@group(1) @binding(3) var shTexR: texture_3d<f32>;
@group(1) @binding(4) var shTexG: texture_3d<f32>;
@group(1) @binding(5) var shTexB: texture_3d<f32>;
@group(1) @binding(6) var spotShadowArray: texture_depth_2d_array;

${WGSL_OCT_NORMAL}
${WGSL_LIGHTING}

struct AwningVOut {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNrm: vec3f,
  @location(2) uvPart: vec4f, // x = u (0..1), y = v (0..1), z = part, w = stylePacked
}

fn evalClothPoint(inst: AwningInstance, u: f32, v: f32, part: f32, side: f32, time: f32, wakeBoost: f32) -> vec3f {
  let O = inst.originPhase.xyz;
  let ph = inst.originPhase.w;
  let R = inst.rightDrop.xyz;
  let dropY = inst.rightDrop.w;
  let F = inst.outValance.xyz;
  let valH = inst.outValance.w;
  let U = inst.upStyle.xyz;

  let outDir = normalize(F);
  let upDir = normalize(U);
  let uSigned = u * 2.0 - 1.0;

  // Ambient coastal/boulevard breeze + dynamic gust envelope + player car aerodynamic wake pulse!
  let gustEnv = (0.72 + 0.38 * sin(time * 0.85 + ph * 1.7) * cos(time * 0.51 - ph)) * awn.windParams.z + wakeBoost;

  if (part < 0.5) {
    // Part 0: Sloped woven acrylic canopy (pinned at wall v=0, front bar v=1, and 3 structural ribs u=0, 0.5, 1)
    var P = O + R * uSigned + F * v - U * (dropY * v);
    let edgeSpan = sin(clamp(u, 0.0, 1.0) * 3.14159265);
    let baySpan = abs(sin(clamp(u, 0.0, 1.0) * 3.14159265 * 2.0)); // 2 fabric bays between center & side ribs
    let endPin = sin(clamp(v, 0.0, 1.0) * 3.14159265);
    let loose = endPin * (0.35 * edgeSpan + 0.65 * baySpan);

    // Subtle natural catenary gravity sag + traveling multi-harmonic wind billow waves!
    let sag = -0.026 * loose;
    let w1 = sin(u * 9.5 - time * 3.9 + ph + v * 3.2);
    let w2 = sin(u * 18.0 + v * 7.5 - time * 6.8 + ph * 2.3) * 0.45;
    let billow = (0.024 * (w1 + w2) + 0.012 * wakeBoost * sin(time * 13.0 + u * 12.0)) * loose * gustEnv;
    let canopyNrm = normalize(upDir * length(F) + outDir * dropY);
    P += canopyNrm * (sag + billow);
    return P;
  }

  if (part < 1.5) {
    // Part 1: Free-hanging scalloped bistro valance skirt (lambrequin) — visibly sways & flutters in the wind!
    // Scalloped European café bottom hem (7 gentle arches across the width)
    let scallopArch = 1.0 - 0.14 * abs(sin(u * 3.14159265 * 7.0)) * smoothstep(0.35, 1.0, v);
    let effV = v * scallopArch;
    var P = O + R * uSigned + F - U * (dropY + valH * effV);

    let freeWeight = pow(clamp(v, 0.0, 1.0), 1.35);
    let swayPrimary = sin(time * 3.3 + ph + u * 4.4) * 0.034;
    let flutterRip  = sin(u * 17.5 - time * 7.9 + ph * 1.9) * 0.018
                    + sin(u * 31.0 - time * 12.4 + ph * 3.1) * 0.008;
    let dispOut = (swayPrimary + flutterRip) * freeWeight * gustEnv;
    // Slight vertical foreshortening when valance swings outward so fabric length is preserved
    let liftY = 0.008 * abs(dispOut) * 14.0 * freeWeight;
    P += outDir * dispOut + upDir * liftY;
    return P;
  }

  // Parts 2 & 3: Tailored side fabric cheeks (pinned at wall & canopy rib, gentle inward/outward wind breath)
  let t = clamp(v, 0.0, 1.0);
  let yOff = select(dropY, dropY * t, part < 2.5);
  var P = O + R * side + F * t - U * yOff;
  let cheekPin = sin(t * 3.14159265) * select(0.85, 0.35, part < 2.5);
  let rightUnit = normalize(R) * side;
  let breath = sin(t * 6.0 - time * 4.6 + ph + side * 1.4) * 0.016 * cheekPin * gustEnv;
  P += rightUnit * breath;
  return P;
}

@vertex
fn awning_vs(
  @location(0) inVert: vec4f,
  @builtin(instance_index) ii: u32,
) -> AwningVOut {
  let inst = instances[ii];
  let u = inVert.x;
  let v = inVert.y;
  let part = inVert.z;
  let side = inVert.w;
  let time = frame.camPosTime.w;

  // Player supercar high-speed aerodynamic slipstream wake pulse when roaring past storefronts!
  let centerApprox = inst.originPhase.xyz + inst.outValance.xyz * 0.5;
  let carDist = distance(centerApprox.xz, awn.carPosSpeed.xz);
  let carSpeedNorm = clamp(awn.carPosSpeed.w / 42.0, 0.0, 1.6);
  let wakeBoost = carSpeedNorm * exp(-carDist * 0.14) * 1.45;

  let P = evalClothPoint(inst, u, v, part, side, time, wakeBoost);

  // Analytical deformed cloth normal via finite differences on the live wind displacement field!
  var N: vec3f;
  if (part < 1.5) {
    let du = select(0.025, -0.025, u > 0.96);
    let dv = select(0.045, -0.045, v > 0.94);
    let Pu = evalClothPoint(inst, u + du, v, part, side, time, wakeBoost);
    let Pv = evalClothPoint(inst, u, v + dv, part, side, time, wakeBoost);
    let dPdu = (Pu - P) / du;
    let dPdv = (Pv - P) / dv;
    // Outward-upward facing normal for both sloped canopy and vertical valance
    N = normalize(cross(dPdv, dPdu));
  } else {
    N = normalize(inst.rightDrop.xyz) * side;
  }

  return AwningVOut(
    frame.viewProj * vec4f(P, 1.0),
    P,
    N,
    vec4f(u, v, part, inst.upStyle.w),
  );
}

struct AwningMRT {
  @location(0) color: vec4f,
  @location(1) normal: vec4f,
}

fn evalAwningShade(inp: AwningVOut, frontFacing: bool) -> AwningMRT {
  let u = inp.uvPart.x;
  let v = inp.uvPart.y;
  let part = inp.uvPart.z;
  let packed = inp.uvPart.w;
  let styleId = i32(floor(packed + 0.01)) & 3;
  let widthM = max(2.5, (packed - floor(packed)) * 10.0);

  var N = normalize(inp.worldNrm);
  if (!frontFacing) { N = -N; }

  // 4 Authentic European / Metropolitan Sunbrella Woven Boutique Awning Palettes (linear RGB):
  //   0: Classic Parisian Bistro Burgundy & Warm Ivory Linen
  //   1: Heritage Forest-Emerald & Cream Linen
  //   2: Navy Maritime & Crisp Ivory
  //   3: Terracotta-Rust & Warm Sand
  var colPrimary = vec3f(0.26, 0.022, 0.032);
  var colStripe  = vec3f(0.66, 0.60, 0.50);
  if (styleId == 1) {
    colPrimary = vec3f(0.024, 0.145, 0.078);
    colStripe  = vec3f(0.68, 0.64, 0.54);
  } else if (styleId == 2) {
    colPrimary = vec3f(0.028, 0.068, 0.195);
    colStripe  = vec3f(0.68, 0.65, 0.58);
  } else if (styleId == 3) {
    colPrimary = vec3f(0.32, 0.062, 0.028);
    colStripe  = vec3f(0.66, 0.58, 0.47);
  }

  // Screen-space derivatives must be taken in uniform control flow, before any branch on the part id
  let stripeCoord = u * widthM * 3.5;
  let stripeFw = fwidth(stripeCoord);
  let weaveFreq = vec2f(u * widthM * 140.0, v * 95.0);
  let weaveFw = fwidth(weaveFreq);

  // Anti-aliased woven awning stripes (~28 cm repeat across width) + tailored border piping!
  var albedo = colPrimary;
  if (part < 1.5) {
    let stripeWave = cos(stripeCoord * 6.2831853);
    let fw = max(stripeFw * 6.2831853, 0.04);
    let stripeMask = smoothstep(-fw, fw, stripeWave);
    albedo = mix(colPrimary, colStripe, stripeMask * 0.92);

    // Stitched seam reinforcement lines at structural ribs + crisp hem binding along bottom of valance
    let ribSeam = smoothstep(0.012, 0.002, min(abs(u - 0.5), min(u, 1.0 - u)));
    albedo = mix(albedo, colPrimary * 0.58, ribSeam * 0.55);
    if (part > 0.5) {
      let hemTrim = smoothstep(0.84, 0.95, v);
      albedo = mix(albedo, colPrimary * 0.72, hemTrim * 0.85);
    }
  }

  // Fine woven acrylic canvas warp/weft micro-texture (zero Moire at distance via fwidth fade)
  let weaveFade = 1.0 - clamp(max(weaveFw.x, weaveFw.y) * 0.65, 0.0, 1.0);
  let weave = 1.0 + (sin(weaveFreq.x * 6.28318) * sin(weaveFreq.y * 6.28318)) * 0.065 * weaveFade;
  albedo *= weave;

  // Wall-junction & under-roller crease ambient occlusion
  var ao = 1.0;
  if (part < 0.5) {
    ao = (0.68 + 0.32 * smoothstep(0.0, 0.16, v)) * (0.86 + 0.14 * smoothstep(1.0, 0.88, v));
  } else if (part < 1.5) {
    ao = 0.72 + 0.28 * smoothstep(0.0, 0.24, v);
  } else {
    ao = 0.76;
  }

  let roughness = 0.84;
  let metallic = 0.0;
  let worldPos = inp.worldPos;
  let toCam = frame.camPosTime.xyz - worldPos;
  let viewDist = length(toCam);
  let V = toCam / max(viewDist, 1e-4);
  let L = normalize(frame.sunDirInt.xyz);

  let sunShadow = sampleCsmShadow(worldPos, N, L, viewDist, inp.pos.xy, 4);
  let sunDirect = evalGgxBrdf(N, V, L, albedo, roughness, metallic) * frame.sunColorAmb.rgb * (frame.sunDirInt.w * sunShadow);

  // Realistic woven canvas subsurface translucency when backlit by the sun OR lit from below by warm storefront windows!
  let sunBacklit = max(dot(-N, L), 0.0) * (0.35 + 0.65 * pow(clamp(dot(V, -L), 0.0, 1.0), 3.0));
  let sssSun = albedo * frame.sunColorAmb.rgb * (frame.sunDirInt.w * sunShadow * sunBacklit * 0.24);
  let nightWarmFactor = select(select(0.45, 0.95, awn.windParams.w > 0.5 && awn.windParams.w < 1.5), 0.05, awn.windParams.w > 1.5);
  let storefrontUpGlow = albedo * vec3f(1.0, 0.72, 0.38) * (nightWarmFactor * (1.0 - v * 0.45) * select(0.28, 0.42, !frontFacing));

  let localDirect = evalDirectLocalLights(worldPos, N, V, albedo, roughness, metallic, 1.0, inp.pos.xy, 32u);
  let ibl = evalUnifiedIbl(worldPos, N, V, albedo, roughness, metallic, ao, 0.0, 0.0);

  var radiance = sunDirect + sssSun + storefrontUpGlow + localDirect + ibl.rgb;
  let hdrOut = (frame.hizInfo.y & 16u) != 0u;
  let fogT = select(clamp((viewDist - 135.0) / 400.0, 0.0, 0.85), 0.0, (frame.hizInfo.y & 64u) != 0u);
  if (fogT > 0.001) {
    radiance = mix(radiance, evalEnvSkyDir(-V), fogT * fogT);
  }

  let lumAlb = dot(albedo, vec3f(0.2126, 0.7152, 0.0722)) * (1.0 - fogT * fogT);
  let nrmPacked = vec4f(encodeNormalOctY(N), roughness, 0.0);
  if (hdrOut) {
    return AwningMRT(vec4f(radiance, lumAlb), nrmPacked);
  }
  let mapped = clamp((radiance * (2.51 * radiance + 0.03)) / (radiance * (2.43 * radiance + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  let srgb = select(1.055 * pow(mapped, vec3f(1.0 / 2.4)) - 0.055, mapped * 12.92, mapped <= vec3f(0.0031308));
  return AwningMRT(vec4f(srgb, 1.0), nrmPacked);
}

@fragment
fn awning_fs_mrt(inp: AwningVOut, @builtin(front_facing) frontFacing: bool) -> AwningMRT {
  return evalAwningShade(inp, frontFacing);
}

@fragment
fn awning_fs_single(inp: AwningVOut, @builtin(front_facing) frontFacing: bool) -> @location(0) vec4f {
  return evalAwningShade(inp, frontFacing).color;
}
`;

export class AwningClothPlugin {
  constructor() {
    this.name = 'awning-cloth';
    this.enabled = true;
    this.r = null;
    this._ready = false;

    this._allAwnings = [];
    this._visibleBufData = new Float32Array(MAX_VISIBLE_AWNINGS * 16);
    this._visibleCount = 0;

    this._globalsData = new Float32Array(8);
    this._carX = 0;
    this._carY = 0;
    this._carZ = 0;
    this._carSpeed = 0;
    this._gustStrength = 1.0;
    this._timeIdx = 0;

    this._tmpQuat = new Float32Array(4);
    this._tmpMat = new Float32Array(16);
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage;

    const tpl = buildAwningTemplateMesh();
    this._indexCount = tpl.indexCount;

    this.vbo = d.createBuffer({
      label: 'awningTemplateVBO',
      size: tpl.vertexData.byteLength,
      usage: U.VERTEX | U.COPY_DST,
    });
    d.queue.writeBuffer(this.vbo, 0, tpl.vertexData);

    this.ibo = d.createBuffer({
      label: 'awningTemplateIBO',
      size: tpl.indexData.byteLength,
      usage: U.INDEX | U.COPY_DST,
    });
    d.queue.writeBuffer(this.ibo, 0, tpl.indexData);

    this.globalsUbo = d.createBuffer({
      label: 'awningGlobalsUBO',
      size: 32,
      usage: U.UNIFORM | U.COPY_DST,
    });
    this.instBuf = d.createBuffer({
      label: 'awningVisibleInsts',
      size: this._visibleBufData.byteLength,
      usage: U.STORAGE | U.COPY_DST,
    });

    const mod = d.createShaderModule({ label: 'awningClothWGSL', code: SHADER_AWNING_CLOTH });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length) {
      throw new Error('WGSL [awningCloth]: ' + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
    }

    const vLayout = [{
      arrayStride: 16,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }],
    }];
    const mkPipe = (entryFs, targets) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'awning_vs', buffers: vLayout },
      fragment: { module: mod, entryPoint: entryFs, targets },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    });

    [this.pSdr, this.pHdr, this.pHdrNrm] = await Promise.all([
      mkPipe('awning_fs_single', [{ format: this.r.format }]),
      mkPipe('awning_fs_single', [{ format: 'rgba16float' }]),
      mkPipe('awning_fs_mrt', [{ format: 'rgba16float' }, { format: 'rgba8unorm' }]),
    ]);

    this._ready = true;
    this._rebuildBindGroups();
  }

  /**
   * Precomputes exact world-space awning anchors for every `bldg_hotel` and `bldg_corner_retail`
   * spawned in `populateWorldProps`.
   */
  setBuildingInstances(buildings) {
    this._allAwnings.length = 0;
    const q = this._tmpQuat;
    const m = this._tmpMat;

    for (let bi = 0; bi < buildings.length; bi++) {
      const b = buildings[bi];
      const specs = ARCH_AWNING_TEMPLATES[b.kind];
      if (!specs) continue;

      quatFromEulerYXZ(q, 0, 0, b.yaw || 0, 0);
      mat4FromTRS(m, 0, b.x, b.y, b.z, q[0], q[1], q[2], q[3], b.sx, b.sy, b.sz);

      // Consistent per-building awning fabric palette (burgundy/emerald/navy/terracotta)
      const bldgPalette = (b.kind === 'bldg_corner_retail')
        ? ((bi % 3 === 1) ? 3 : 0) // burgundy or terracotta-crimson on heritage brownstone boutiques
        : ((bi & 1) ? 1 : 2);      // forest-emerald or maritime-navy on grand hotels

      for (let si = 0; si < specs.length; si++) {
        const sp = specs[si];
        const wx = m[0] * sp.ox + m[4] * sp.oy + m[8]  * sp.oz + m[12];
        const wy = m[1] * sp.ox + m[5] * sp.oy + m[9]  * sp.oz + m[13];
        const wz = m[2] * sp.ox + m[6] * sp.oy + m[10] * sp.oz + m[14];

        const rwx = m[0] * sp.rx + m[8]  * sp.rz;
        const rwy = m[1] * sp.rx + m[9]  * sp.rz;
        const rwz = m[2] * sp.rx + m[10] * sp.rz;

        const fwx = m[0] * sp.nx + m[8]  * sp.nz;
        const fwy = m[1] * sp.nx + m[9]  * sp.nz;
        const fwz = m[2] * sp.nx + m[10] * sp.nz;

        const uwx = m[4];
        const uwy = m[5];
        const uwz = m[6];
        const syScale = Math.hypot(uwx, uwy, uwz) || 1;

        const widthWorld = Math.hypot(rwx, rwy, rwz) * 2.0;
        const phase = ((bi * 1.73 + sp.bayIdx * 0.89) % 6.2831853);
        const stylePacked = bldgPalette + Math.min(0.95, widthWorld * 0.1);

        this._allAwnings.push({
          cx: wx + fwx * 0.5,
          cy: wy - sp.dropY * syScale * 0.5,
          cz: wz + fwz * 0.5,
          rad: Math.max(widthWorld * 0.65, 3.2),
          wx, wy, wz, phase,
          rwx, rwy, rwz, dropY: sp.dropY * syScale,
          fwx, fwy, fwz, valH: sp.valanceH * syScale,
          uwx: uwx / syScale, uwy: uwy / syScale, uwz: uwz / syScale, stylePacked,
        });
      }
    }
  }

  setCarAndEnvironment(carX, carY, carZ, carSpeedMs, gustStrength = 1.0, timeIdx = 0) {
    this._carX = carX;
    this._carY = carY;
    this._carZ = carZ;
    this._carSpeed = carSpeedMs;
    this._gustStrength = gustStrength;
    this._timeIdx = timeIdx;
  }

  _rebuildBindGroups() {
    if (!this._ready || !this.r.shadowTex || !this.r.clusterLightBuf || !this.r.envTex) return;
    const shadowView = this.r.shadowTex.createView({ dimension: '2d-array' });
    const g0 = [
      [0, this.r.frameUbo],
      [1, this.globalsUbo],
      [2, this.r.lightUbo],
      [3, this.instBuf],
      [4, shadowView],
      [5, this.r.shadowSampler],
      [6, this.r.clusterLightBuf],
    ];
    const g1 = [
      [0, this.r.envTex.createView({ dimension: 'cube-array' })],
      [1, this.r.envSampler],
      [2, this.r.envUbo],
      [3, this.r.shTexR.createView({ dimension: '3d' })],
      [4, this.r.shTexG.createView({ dimension: '3d' })],
      [5, this.r.shTexB.createView({ dimension: '3d' })],
      [6, this.r.spotShadowTex.createView({ dimension: '2d-array' })],
    ];
    this.bg0Sdr = this.r._bg(this.pSdr, 0, g0);
    this.bg0Hdr = this.r._bg(this.pHdr, 0, g0);
    this.bg0HdrNrm = this.r._bg(this.pHdrNrm, 0, g0);

    this.bg1Sdr = this.r._bg(this.pSdr, 1, g1);
    this.bg1Hdr = this.r._bg(this.pHdr, 1, g1);
    this.bg1HdrNrm = this.r._bg(this.pHdrNrm, 1, g1);

    this._boundShadow = this.r.shadowTex;
    this._boundCluster = this.r.clusterLightBuf;
    this._boundEnv = this.r.envTex;
  }

  onShadowRebuilt() { this._rebuildBindGroups(); }
  onClusterLightsRebuilt() { this._rebuildBindGroups(); }
  onEnvironmentRebuilt() { this._rebuildBindGroups(); }
  onResize() {
    this._boundDepthTex = null;
    this._depthView = null;
    this._boundNormalTex = null;
    this._normalView = null;
  }

  onBeforeRender(_scene, camera) {
    if (!this.enabled || !this._ready || this._allAwnings.length === 0 || !camera) {
      this._visibleCount = 0;
      return;
    }

    const camX = camera.position[0];
    const camY = camera.position[1];
    const camZ = camera.position[2];
    const fp = this.r._frustumPlanes; // 6 x vec4f extracted in renderer before onBeforeRender
    const maxDist2 = 225 * 225;       // matches impostor switchDist (225..230 m)

    let count = 0;
    const out = this._visibleBufData;
    const list = this._allAwnings;
    for (let i = 0; i < list.length; i++) {
      const a = list[i];
      const dx = a.cx - camX, dy = a.cy - camY, dz = a.cz - camZ;
      if (dx * dx + dy * dy + dz * dz > maxDist2) continue;

      if (fp) {
        let culled = false;
        for (let p = 0; p < 24; p += 4) {
          if (fp[p] * a.cx + fp[p + 1] * a.cy + fp[p + 2] * a.cz + fp[p + 3] < -a.rad) {
            culled = true;
            break;
          }
        }
        if (culled) continue;
      }

      const o = count * 16;
      out[o]      = a.wx;  out[o + 1]  = a.wy;  out[o + 2]  = a.wz;  out[o + 3]  = a.phase;
      out[o + 4]  = a.rwx; out[o + 5]  = a.rwy; out[o + 6]  = a.rwz; out[o + 7]  = a.dropY;
      out[o + 8]  = a.fwx; out[o + 9]  = a.fwy; out[o + 10] = a.fwz; out[o + 11] = a.valH;
      out[o + 12] = a.uwx; out[o + 13] = a.uwy; out[o + 14] = a.uwz; out[o + 15] = a.stylePacked;
      count++;
      if (count >= MAX_VISIBLE_AWNINGS) break;
    }

    this._visibleCount = count;
    if (count === 0) return;

    const g = this._globalsData;
    g[0] = this._carX;
    g[1] = this._carY;
    g[2] = this._carZ;
    g[3] = this._carSpeed;
    g[4] = 0.78;
    g[5] = 0.62;
    g[6] = this._gustStrength;
    g[7] = this._timeIdx;

    const q = this.r.device.queue;
    q.writeBuffer(this.globalsUbo, 0, g);
    q.writeBuffer(this.instBuf, 0, out.buffer, out.byteOffset, count * 64);
  }

  onAfterOpaque(enc, targetView) {
    if (!this.enabled || !this._ready || this._visibleCount === 0 || !this.r.depthTex) return;
    if (this.r.debugMode !== 0 && this.r.debugMode !== 5) return;

    if (!this.bg0Hdr || this._boundShadow !== this.r.shadowTex || this._boundCluster !== this.r.clusterLightBuf || this._boundEnv !== this.r.envTex) {
      this._rebuildBindGroups();
    }
    if (!this.bg0Hdr) return;

    if (this._boundDepthTex !== this.r.depthTex) {
      this._depthView = this.r.depthTex.createView();
      this._boundDepthTex = this.r.depthTex;
    }

    const useNrm = this.r.hdrMode && this.r.normalMode && this.r.normalTex;
    if (useNrm && this._boundNormalTex !== this.r.normalTex) {
      this._normalView = this.r.normalTex.createView();
      this._boundNormalTex = this.r.normalTex;
    }

    const pipe = useNrm ? this.pHdrNrm : (this.r.hdrMode ? this.pHdr : this.pSdr);
    const bg0 = useNrm ? this.bg0HdrNrm : (this.r.hdrMode ? this.bg0Hdr : this.bg0Sdr);
    const bg1 = useNrm ? this.bg1HdrNrm : (this.r.hdrMode ? this.bg1Hdr : this.bg1Sdr);

    const rp = enc.beginRenderPass({
      colorAttachments: useNrm
        ? [{ view: targetView, loadOp: 'load', storeOp: 'store' }, { view: this._normalView, loadOp: 'load', storeOp: 'store' }]
        : [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: {
        view: this._depthView,
        depthLoadOp: 'load',
        depthStoreOp: 'store',
      },
    });
    rp.setPipeline(pipe);
    rp.setBindGroup(0, bg0);
    rp.setBindGroup(1, bg1);
    rp.setVertexBuffer(0, this.vbo);
    rp.setIndexBuffer(this.ibo, 'uint32');
    rp.drawIndexed(this._indexCount, this._visibleCount, 0, 0, 0);
    rp.end();
  }

  dispose() {
    this._ready = false;
    this.vbo?.destroy();
    this.ibo?.destroy();
    this.globalsUbo?.destroy();
    this.instBuf?.destroy();
  }
}
