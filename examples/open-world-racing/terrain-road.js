/**
 * Nano3D Open-World Plugin: AAA Seamless 6-Layer Splat Multi-Biome Terrain
 * + Wet-Puddle Photographed Highway Asphalt + 3D Curbs & Gravel Shoulders (`TerrainRoadPlugin`).
 *
 * Hooks into `onAfterOpaque` with Reverse-Z `depthWriteEnabled: true` BEFORE `GrassFieldPlugin`
 * and `SkyAtmospherePlugin`, writing crisp HDR `rgba16float` radiance + exact depth for GTAO,
 * Contact Shadows, Shoreline Ocean Depth, and Aerial Perspective Fog!
 *
 * Key Triple-A Graphics Techniques:
 * - 256x256 (131k-tri) sculpted island terrain with ZERO jagged biome staircase seams
 * - 6 real photographed Poly Haven CC0 PBR sets (`concrete`, `sand`, `grass`, `mud`, `cliff`, `gravel`)
 *   + dedicated 1024x1024 `asphalt_track` PBR with tar cracks, oil-lane polish & FIA curbs
 * - 16x Anisotropic Filtering + full GPU mipmap chains (razor-sharp highway all the way to horizon!)
 * - Stochastic dual-scale anti-tiling + world-space macro soil/moisture modulation
 * - Slope-driven triplanar cliff rock projection (zero stretched vertical hillsides!)
 * - Automatic glossy wet shoreline beach sand near `y = 0..1.4m`
 * - World-space glossy rain puddles (`roughness -> 0.035`) with Fresnel Sunset/Night/Noon sky,
 *   cloud, blazing sun & neon-arch/taillight reflections + asphalt stone micro-glint!
 * - Full 3-Cascade Vogel-Disk PCF CSM Shadows + 64 Dynamic Point Lights!
 */
import {
  WORLD_HALF, ROAD_SEGMENTS, queryRoad, getTerrainHeight, smoothstep,
} from './world-data.mjs';
import { SKY_PRESETS } from './sky-atmosphere.js';
import { WGSL_CLUSTER_LIGHTS, WGSL_OCT_NORMAL } from '../../src/engine/shaders.wgsl.js';

// ============================================================================
// WGSL GPU Mipmap Generator (for 512^2 terrain array & 1024^2 asphalt array)
// ============================================================================
const SHADER_SURF_MIP = /* wgsl */ `
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8)
fn mip_cs(@builtin(global_invocation_id) gid: vec3u) {
  let d = textureDimensions(dstTex);
  if (gid.x >= d.x || gid.y >= d.y) { return; }
  let p = vec2i(gid.xy) * 2;
  let c = (
    textureLoad(srcTex, p, 0) +
    textureLoad(srcTex, p + vec2i(1, 0), 0) +
    textureLoad(srcTex, p + vec2i(0, 1), 0) +
    textureLoad(srcTex, p + vec2i(1, 1), 0)
  ) * 0.25;
  textureStore(dstTex, vec2i(gid.xy), c);
}
`;

// Shared WGSL PBR, 3-Cascade CSM Shadow & Dynamic Sunset/Night/Noon IBL helpers
const WGSL_SHARED_PBR = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct PointLight { posRadius: vec4f, colorInt: vec4f }
struct LightBlock { items: array<PointLight, 64> }
struct SurfSkyParams {
  zenithCol: vec4f,   // rgb, w=nightFactor
  horizonCol: vec4f,  // rgb, w=puddleStrength
  sunGlowCol: vec4f,  // rgb, w=wetnessBoost
  cloudCol: vec4f,    // rgb, w=fastMode (0=Ultra, 1=High Optimization)
}

fn srgbToLin(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(2.2)); }

fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(127.1, 311.7));
  q += dot(q, q + 34.5);
  return fract(q.x * q.y);
}
fn vnoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2f(1.0, 0.0)), u.x),
    mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}
fn fbm3(p: vec2f) -> f32 {
  var v = 0.0;
  var a = 0.52;
  var q = p;
  let rot = mat2x2f(0.80, -0.60, 0.60, 0.80);
  for (var i = 0; i < 3; i++) {
    v += a * vnoise(q);
    q = rot * q * 2.05 + vec2f(17.3, 9.7);
    a *= 0.48;
  }
  return v;
}

// Physical Sky/Cloud Environment Reflection matching SkyAtmospherePlugin!
fn evalEnvSky(rd: vec3f, sunDir: vec3f, time: f32) -> vec3f {
  let up = clamp(rd.y, 0.0, 1.0);
  let sunDot = max(dot(rd, sunDir), 0.0);
  let hPow = pow(1.0 - up, 3.0);
  var col = mix(surfSky.zenithCol.rgb, surfSky.horizonCol.rgb, pow(1.0 - up, 1.35) * 0.55 + hPow * 0.60);
  col += surfSky.sunGlowCol.rgb * (pow(sunDot, 6.0) * 0.65 + pow(sunDot, 64.0) * 2.4);
  if (rd.y > 0.02) {
    let cUV = rd.xz / (rd.y + 0.16) * 0.65 + vec2f(time * 0.011, time * 0.005);
    let cl = smoothstep(0.46, 0.78, fbm3(cUV)) * smoothstep(0.02, 0.22, rd.y);
    col = mix(col, surfSky.cloudCol.rgb + surfSky.sunGlowCol.rgb * 0.35, cl * 0.62);
  }
  if (rd.y < 0.0) {
    col = mix(col, surfSky.horizonCol.rgb * 0.35, clamp(-rd.y * 5.0, 0.0, 1.0));
  }
  return col;
}

fn ggxBRDF(N: vec3f, V: vec3f, L: vec3f, albedo: vec3f, rough: f32, metal: f32) -> vec3f {
  let NdotL = max(dot(N, L), 0.0);
  if (NdotL <= 0.0) { return vec3f(0.0); }
  let H = normalize(V + L);
  let NdotV = max(dot(N, V), 0.001);
  let NdotH = max(dot(N, H), 0.0);
  let HdotV = max(dot(H, V), 0.0);
  let F0 = mix(vec3f(0.04), albedo, metal);
  let F = F0 + (1.0 - F0) * pow(1.0 - HdotV, 5.0);
  let a = max(0.032, rough * rough);
  let a2 = a * a;
  let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159265 * denom * denom + 1e-6);
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
  return ((vec3f(1.0) - F) * (1.0 - metal) * albedo * 0.31830988 + (D * G * F) / max(4.0 * NdotV * NdotL, 0.001)) * NdotL;
}

${WGSL_OCT_NORMAL}
${WGSL_CLUSTER_LIGHTS}

struct SurfMRT {
  @location(0) color: vec4f,
  @location(1) normal: vec4f,
}

fn sampleShadowCSM(worldPos: vec3f, N: vec3f, L: vec3f, viewDist: f32, pix: vec2f) -> f32 {
  var layer = 0;
  if (frame.csmSplits.w > 1.5) {
    layer = select(select(2, 1, viewDist < frame.csmSplits.y), 0, viewDist < frame.csmSplits.x);
  }
  let slope = 1.0 - max(dot(N, L), 0.0);
  let bias = max(0.0012, (0.0030 + f32(layer) * 0.0018) * slope);
  let normalOff = 0.035 + f32(layer) * 0.045;
  let lp = frame.csmViewProj[layer] * vec4f(worldPos + N * normalOff, 1.0);
  let uv = vec2f(lp.x * 0.5 + 0.5, 0.5 - lp.y * 0.5);
  let z = lp.z - bias;
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || z < 0.0 || z > 1.0) { return 1.0; }
  let dim = vec2f(textureDimensions(shadowTex));
  let radius = (1.55 + f32(layer) * 0.45) / dim.x;
  let rot = fract(sin(dot(pix, vec2f(12.9898, 78.233))) * 43758.5453) * 6.2831853;
  let fastFlags = i32(round(surfSky.cloudCol.w));
  let taps = select(8, 3, (fastFlags & 1) != 0);
  let invTaps = 1.0 / f32(taps);
  var s = 0.0;
  for (var i = 0; i < taps; i++) {
    let r = sqrt((f32(i) + 0.5) * invTaps) * radius;
    let th = f32(i) * 2.3999632 + rot;
    s += textureSampleCompareLevel(shadowTex, shadowSampler, uv + vec2f(cos(th), sin(th)) * r, layer, z);
  }
  return s * invTaps;
}

fn shadeSurface(worldPos: vec3f, N: vec3f, albedo: vec3f, rough: f32, metal: f32, ao: f32, emissive: vec3f, pix: vec2f, reflWeight: f32) -> SurfMRT {
  let toCam = frame.camPosTime.xyz - worldPos;
  let viewDist = length(toCam);
  let V = toCam / max(viewDist, 1e-4);
  let sunDir = normalize(frame.sunDirInt.xyz);
  let time = frame.camPosTime.w;
  let shadow = sampleShadowCSM(worldPos, N, sunDir, viewDist, pix);

  var color = ggxBRDF(N, V, sunDir, albedo, rough, metal) * frame.sunColorAmb.rgb * frame.sunDirInt.w * shadow;

  let fastFlags = i32(round(surfSky.cloudCol.w));
  let fastMode = (fastFlags & 1) != 0;
  let ssrActive = select(0.0, 1.0, (fastFlags & 2) != 0);
  if (clusterData[0].w > 0.5) {
    let span = clusterFroxelSpan(pix, worldPos);
    for (var s = 0u; s < span.x; s++) {
      let ls = sampleClusterLight(clusterUnpackIndex(span.y, s), worldPos);
      if (ls.valid) {
        color += min(ggxBRDF(N, V, ls.dir, albedo, rough, metal) * ls.radiance, vec3f(24.0));
      }
    }
  } else {
    var maxLights = 64u;
    if (fastMode) {
      maxLights = select(4u, 16u, surfSky.zenithCol.w > 0.35 && viewDist < 110.0);
    }
    let pCnt = min(frame.counts.y, maxLights);
    for (var li = 0u; li < pCnt; li++) {
      let pl = lights.items[li];
      if (pl.colorInt.w <= 0.01) { continue; }
      let toL = pl.posRadius.xyz - worldPos;
      let d2 = dot(toL, toL);
      let r = pl.posRadius.w;
      if (d2 < r * r) {
        let dist = sqrt(d2);
        let att = pow(clamp(1.0 - dist / r, 0.0, 1.0), 2.0) / (d2 + 0.15);
        color += ggxBRDF(N, V, toL / max(dist, 1e-4), albedo, rough, metal) * pl.colorInt.rgb * pl.colorInt.w * att;
      }
    }
  }

  let R = reflect(-V, N);
  let skyDiff = mix(surfSky.horizonCol.rgb * 0.18 + vec3f(0.05), surfSky.zenithCol.rgb * 0.45 + surfSky.horizonCol.rgb * 0.38, N.y * 0.5 + 0.5);
  // Suppress analytical sky reflection where SSRPlugin composites screen-space + sky reflections so sky never adds twice
  let ssrSuppress = 1.0 - clamp(reflWeight * 1.35, 0.0, 1.0) * ssrActive;
  var skySpec = skyDiff;
  if (ssrSuppress > 0.08 && (!fastMode || rough < 0.56)) {
    skySpec = mix(evalEnvSky(R, sunDir, time), skyDiff, rough * rough);
  }
  let F0 = mix(vec3f(0.04), albedo, metal);
  let Famb = F0 + (max(vec3f(1.0 - rough), F0) - F0) * pow(1.0 - max(dot(N, V), 0.0), 5.0);
  let amb = ((vec3f(1.0) - Famb) * (1.0 - metal) * albedo * skyDiff + Famb * skySpec * (1.0 - rough * 0.52) * ssrSuppress) * ao * frame.sunColorAmb.w;
  color += amb + emissive;

  let hdrLinear = (frame.hizInfo.y & 16u) != 0u;
  let ldr = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  let diffuse = dot(albedo, vec3f(0.2126, 0.7152, 0.0722)) * (1.0 - metal);
  let colOut = vec4f(select(ldr, color, hdrLinear), select(1.0, diffuse, hdrLinear));
  return SurfMRT(colOut, vec4f(encodeNormalOctY(N), rough, reflWeight));
}
`;

// ============================================================================
// 1. AAA 6-Layer Seamless Multi-Biome Splat Terrain Shader
//    Layers in terrainTexArray (18 layers = 6 sets x [alb, nor, arm]):
//      0..2  : concrete_pavement_02 (Downtown urban blocks & plaza)
//      3..5  : coast_sand_03        (Golden beach sand + wet tide shoreline)
//      6..8  : aerial_grass_rock    (Alpine valley meadow grass)
//      9..11 : brown_mud_leaves_01  (Forest floor earth, moss & fallen needles)
//      12..14: cliff_side           (Canyon terracotta & steep slope triplanar rock)
//      15..17: gravel_road          (Crushed roadside gravel collar)
// ============================================================================
const SHADER_TERRAIN = /* wgsl */ `
@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> lights: LightBlock;
@group(0) @binding(2) var<uniform> surfSky: SurfSkyParams;
@group(0) @binding(3) var shadowTex: texture_depth_2d_array;
@group(0) @binding(4) var shadowSampler: sampler_comparison;
@group(0) @binding(5) var terrainArr: texture_2d_array<f32>;
@group(0) @binding(6) var anisoSamp: sampler;
@group(0) @binding(7) var<storage, read> clusterData: array<vec4f>;

${WGSL_SHARED_PBR}

struct TVIn {
  @location(0) pos: vec3f,
  @location(1) nrm: vec3f,
  @location(2) splat: vec4f, // x=urban, y=sand, z=grass, w=canyon
  @location(3) extra: vec2f, // x=gravelCollar, y=forestMud
}
struct TVOut {
  @builtin(position) clipPos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) normal: vec3f,
  @location(2) splat: vec4f,
  @location(3) extra: vec2f,
}

@vertex
fn terrain_vs(inp: TVIn) -> TVOut {
  return TVOut(frame.viewProj * vec4f(inp.pos, 1.0), inp.pos, inp.nrm, inp.splat, inp.extra);
}

struct PBRSample { alb: vec3f, nrm: vec3f, arm: vec3f }

fn sampleLayerGrad(uv: vec2f, dx: vec2f, dy: vec2f, baseIdx: i32) -> PBRSample {
  let a = srgbToLin(textureSampleGrad(terrainArr, anisoSamp, uv, baseIdx, dx, dy).rgb);
  let nRaw = textureSampleGrad(terrainArr, anisoSamp, uv, baseIdx + 1, dx, dy).rgb * 2.0 - 1.0;
  let m = textureSampleGrad(terrainArr, anisoSamp, uv, baseIdx + 2, dx, dy).rgb;
  return PBRSample(a, nRaw, m);
}

// Dual-scale anti-tiling sample: eliminates repeating carpet look across 1.36 km island!
fn sampleAntiTile(xz: vec2f, dxzX: vec2f, dxzY: vec2f, scaleA: f32, baseIdx: i32, mVal: f32, fastSingle: bool) -> PBRSample {
  let uvA = xz * scaleA;
  let sA = sampleLayerGrad(uvA, dxzX * scaleA, dxzY * scaleA, baseIdx);
  if (fastSingle) { return sA; }
  let rot = mat2x2f(0.7986, -0.6018, 0.6018, 0.7986);
  let scaleB = scaleA * 0.37;
  let uvB = (rot * xz) * scaleB + vec2f(0.37, 0.61);
  let sB = sampleLayerGrad(uvB, (rot * dxzX) * scaleB, (rot * dxzY) * scaleB, baseIdx);
  let blend = clamp(mVal * 0.42 + 0.14, 0.10, 0.50);
  return PBRSample(
    mix(sA.alb, sB.alb, blend),
    normalize(mix(sA.nrm, sB.nrm, blend * 0.65)),
    mix(sA.arm, sB.arm, blend)
  );
}

// Slope-aware triplanar projection for steep cliff faces (skips near-zero axes to save 3-6 anisotropic fetches/px!)
fn sampleTriplanarCliff(wp: vec3f, dwpX: vec3f, dwpY: vec3f, N: vec3f, scale: f32) -> PBRSample {
  var w = pow(abs(N), vec3f(4.0));
  w /= max(w.x + w.y + w.z, 1e-4);
  var alb = vec3f(0.0);
  var nrm = vec3f(0.0);
  var arm = vec3f(0.0);
  if (w.x > 0.04) {
    let sx = sampleLayerGrad(wp.zy * scale, dwpX.zy * scale, dwpY.zy * scale, 12);
    alb += sx.alb * w.x; nrm += sx.nrm * w.x; arm += sx.arm * w.x;
  }
  if (w.y > 0.04) {
    let sy = sampleLayerGrad(wp.xz * scale, dwpX.xz * scale, dwpY.xz * scale, 12);
    alb += sy.alb * w.y; nrm += sy.nrm * w.y; arm += sy.arm * w.y;
  }
  if (w.z > 0.04) {
    let sz = sampleLayerGrad(wp.xy * scale, dwpX.xy * scale, dwpY.xy * scale, 12);
    alb += sz.alb * w.z; nrm += sz.nrm * w.z; arm += sz.arm * w.z;
  }
  return PBRSample(alb, normalize(nrm + vec3f(0.0, 0.0, 1e-5)), arm);
}

fn evalTerrainPixel(inp: TVOut) -> SurfMRT {
  let wp = inp.worldPos;
  let dwpX = dpdx(wp);
  let dwpY = dpdy(wp);
  let geoN = normalize(inp.normal);
  let dbg = frame.hizInfo.y & 15u;

  // World-space macro organic breakup (eliminates uniform repetition on grass, sand & canyon!)
  let macro1 = fbm3(wp.xz * 0.018);
  let macro2 = fbm3(wp.xz * 0.075 + vec2f(31.4, -19.2));

  // Compute organic noise-perturbed smooth biome weights (ZERO sawtooth seams!)
  let noisePerturb = (macro2 - 0.5) * 0.32;
  var wUrban  = inp.splat.x;
  var wSand   = max(0.0, inp.splat.y + noisePerturb * select(0.0, 1.0, inp.splat.y > 0.02 && inp.splat.x < 0.5));
  var wGrass  = max(0.0, inp.splat.z - noisePerturb * select(0.0, 0.8, inp.splat.z > 0.02 && inp.splat.x < 0.5));
  var wCanyon = max(0.0, inp.splat.w + noisePerturb * select(0.0, 0.9, inp.splat.w > 0.02 && inp.splat.x < 0.5));

  // Forest-floor organic mud/fallen-needles blended subtly as natural patches into meadows!
  let mudNoise = smoothstep(0.46, 0.78, macro1 * 0.65 + macro2 * 0.35);
  var wMud = wGrass * clamp(inp.extra.y * 0.24 + mudNoise * 0.28 - 0.12, 0.0, 0.34);
  wGrass = max(0.0, wGrass - wMud);

  // Steep-slope cliff exposure (auto-exposes jagged rock strata on slopes > 22 deg!)
  let slopeAmt = smoothstep(0.10, 0.34, 1.0 - geoN.y);
  let wSlopeRock = slopeAmt * (1.0 - wUrban * 0.92);
  wCanyon = max(wCanyon, wSlopeRock);

  // Crushed roadside gravel collar smoothly framing every non-downtown highway!
  let wGravel = inp.extra.x * (1.0 - wUrban * 0.95);

  // Normalize weights cleanly
  let baseSum = max(1e-4, wUrban + wSand + wGrass + wMud + wCanyon);
  wUrban /= baseSum; wSand /= baseSum; wGrass /= baseSum; wMud /= baseSum; wCanyon /= baseSum;
  let invG = 1.0 - wGravel;
  wUrban *= invG; wSand *= invG; wGrass *= invG; wMud *= invG; wCanyon *= invG;

  // Sample ONLY active biome layers via explicit gradients (100% WGSL uniform-control-flow valid!)
  let fastTerrain = (i32(round(surfSky.cloudCol.w)) & 1) != 0;
  let camD = length(frame.camPosTime.xyz - wp);
  let singleDist = fastTerrain && camD > 42.0;
  var alb = vec3f(0.0);
  var tNrm = vec3f(0.0, 0.0, 0.001);
  var arm = vec3f(0.0);

  if (wUrban > 0.005) {
    let s = sampleLayerGrad(wp.xz * 0.22, dwpX.xz * 0.22, dwpY.xz * 0.22, 0);
    let stain = 0.88 + macro2 * 0.22;
    alb += s.alb * stain * wUrban;
    tNrm += s.nrm * wUrban;
    arm += s.arm * wUrban;
  }
  if (wSand > 0.005) {
    let s = sampleAntiTile(wp.xz, dwpX.xz, dwpY.xz, 0.19, 3, macro1, singleDist || (fastTerrain && wSand < 0.22));
    alb += s.alb * wSand;
    tNrm += s.nrm * wSand;
    arm += s.arm * wSand;
  }
  if (wGrass > 0.005) {
    let s = sampleAntiTile(wp.xz, dwpX.xz, dwpY.xz, 0.17, 6, macro1, singleDist || (fastTerrain && wGrass < 0.22));
    let grassTint = mix(vec3f(0.68, 0.94, 0.56), vec3f(0.92, 1.02, 0.68), macro1);
    alb += s.alb * grassTint * wGrass;
    tNrm += s.nrm * wGrass;
    arm += s.arm * wGrass;
  }
  if (wMud > 0.005) {
    let s = sampleAntiTile(wp.xz, dwpX.xz, dwpY.xz, 0.22, 9, macro2, fastTerrain);
    alb += s.alb * wMud;
    tNrm += s.nrm * wMud;
    arm += s.arm * wMud;
  }
  if (wCanyon > 0.005) {
    var s: PBRSample;
    if (slopeAmt > 0.08 && (!fastTerrain || camD < 78.0)) {
      s = sampleTriplanarCliff(wp, dwpX, dwpY, geoN, 0.16);
    } else {
      s = sampleAntiTile(wp.xz, dwpX.xz, dwpY.xz, 0.18, 12, macro1, singleDist || (fastTerrain && wCanyon < 0.25));
    }
    let strataTint = mix(vec3f(0.92, 0.86, 0.82), vec3f(1.12, 0.94, 0.84), sin(wp.y * 0.65 + macro1 * 3.0) * 0.5 + 0.5);
    alb += s.alb * strataTint * wCanyon;
    tNrm += s.nrm * wCanyon;
    arm += s.arm * wCanyon;
  }
  if (wGravel > 0.005) {
    let s = sampleLayerGrad(wp.xz * 0.26, dwpX.xz * 0.26, dwpY.xz * 0.26, 15);
    alb += s.alb * wGravel;
    tNrm += s.nrm * wGravel;
    arm += s.arm * wGravel;
  }

  // Construct world-space tangent frame from smooth terrain normal
  let T = normalize(vec3f(1.0, 0.0, 0.0) - geoN * geoN.x);
  let B = normalize(cross(geoN, T));
  let tn = normalize(vec3f(tNrm.xy * 1.15, max(0.25, tNrm.z)));
  var N = normalize(T * tn.x + B * tn.y + geoN * tn.z);

  var ao = clamp(arm.r, 0.25, 1.0);
  var rough = clamp(arm.g, 0.18, 0.98);
  var metal = clamp(arm.b * 0.15, 0.0, 0.12);

  // Automatic Physically-Based Wet Shoreline Tide Band (y in [-0.5 .. +1.45m] on beaches/rocks!)
  let waveWet = smoothstep(1.45 + macro2 * 0.35, 0.12, wp.y) * (1.0 - wUrban * 0.85);
  if (waveWet > 0.01) {
    // Water-saturated sand/rock darkens deeply (internal light trapping!) & becomes glossy wet!
    alb *= mix(1.0, 0.44, waveWet);
    rough = mix(rough, 0.12, waveWet * 0.92);
    N = normalize(mix(N, geoN, waveWet * 0.45));
  }

  // Subtle damp rain sheen on downtown concrete pavers driven by weather puddleWetness
  var reflWeight = 0.0;
  if (wUrban > 0.5) {
    let urbPuddle = smoothstep(0.60, 0.77, fbm3(wp.xz * 0.095)) * surfSky.sunGlowCol.w * 0.72;
    alb *= mix(1.0, 0.60, urbPuddle);
    rough = mix(rough, 0.09, urbPuddle);
    N = normalize(mix(N, vec3f(0.0, 1.0, 0.0), urbPuddle * 0.85));
    let V = normalize(frame.camPosTime.xyz - wp);
    let fr = 0.025 + 0.975 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    reflWeight = clamp(urbPuddle * fr * 0.75, 0.0, 0.78);
  }

  if (dbg == 2u) { return SurfMRT(vec4f(N * 0.5 + 0.5, 1.0), vec4f(encodeNormalOctY(N), rough, reflWeight)); }
  return shadeSurface(wp, N, alb, rough, metal, ao, vec3f(0.0), inp.clipPos.xy, reflWeight);
}

@fragment
fn terrain_fs(inp: TVOut) -> @location(0) vec4f {
  return evalTerrainPixel(inp).color;
}

@fragment
fn terrain_mrt_fs(inp: TVOut) -> SurfMRT {
  return evalTerrainPixel(inp);
}
`;

// ============================================================================
// 2. AAA Wet-Puddle Photographed Highway Asphalt + 3D Curbs + Gravel Shoulders + Studs Shader
//    kind: 0 = Highway Asphalt (1024^2 + glossy rain puddles + aggregate glint!)
//          1 = Urban Sidewalk Concrete (`concrete_pavement_02`)
//          2 = Sloped Crushed Gravel Shoulder Skirt (`gravel_road`)
//          3 = Glowing Cat's-Eye Highway Studs (HDR emissive amber!)
// ============================================================================
const SHADER_ROAD = /* wgsl */ `
@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> lights: LightBlock;
@group(0) @binding(2) var<uniform> surfSky: SurfSkyParams;
@group(0) @binding(3) var shadowTex: texture_depth_2d_array;
@group(0) @binding(4) var shadowSampler: sampler_comparison;
@group(0) @binding(5) var asphaltArr: texture_2d_array<f32>; // 0=alb, 1=nor, 2=arm (1024x1024!)
@group(0) @binding(6) var terrainArr: texture_2d_array<f32>; // 0..2 concrete, 15..17 gravel
@group(0) @binding(7) var anisoSamp: sampler;
@group(0) @binding(8) var<storage, read> clusterData: array<vec4f>;
@group(0) @binding(9) var detailArr: texture_2d_array<f32>;

${WGSL_SHARED_PBR}

struct RVIn {
  @location(0) pos: vec3f,
  @location(1) nrm: vec3f,
  @location(2) tan: vec3f,
  @location(3) uvKind: vec3f, // x=u, y=v, z=kind (0=asphalt, 1=sidewalk, 2=gravel, 3=stud)
}
struct RVOut {
  @builtin(position) clipPos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) normal: vec3f,
  @location(2) tangent: vec3f,
  @location(3) uvKind: vec3f,
}

@vertex
fn road_vs(inp: RVIn) -> RVOut {
  return RVOut(frame.viewProj * vec4f(inp.pos, 1.0), inp.pos, inp.nrm, inp.tan, inp.uvKind);
}

fn evalRoadPixel(inp: RVOut) -> SurfMRT {
  let wp = inp.worldPos;
  let geoN = normalize(inp.normal);
  let T = normalize(inp.tangent - geoN * dot(geoN, inp.tangent));
  let B = normalize(cross(geoN, T));
  let uv = inp.uvKind.xy;
  let duvX = dpdx(uv);
  let duvY = dpdy(uv);
  let dxzX = dpdx(wp.xz);
  let dxzY = dpdy(wp.xz);
  let kind = i32(round(inp.uvKind.z));
  let dbg = frame.hizInfo.y & 15u;

  if (kind == 3) {
    let col = vec3f(0.95, 0.72, 0.36);
    let em = vec3f(1.45, 0.98, 0.42);
    return shadeSurface(wp, geoN, col, 0.16, 0.2, 1.0, em, inp.clipPos.xy, 0.0);
  }

  if (kind == 1 || kind == 2) {
    let baseIdx = select(15, 0, kind == 1);
    let sUV = select(wp.xz * 0.28, uv, kind == 1);
    let sDx = select(dxzX * 0.28, duvX, kind == 1);
    let sDy = select(dxzY * 0.28, duvY, kind == 1);
    var alb = srgbToLin(textureSampleGrad(terrainArr, anisoSamp, sUV, baseIdx, sDx, sDy).rgb);
    let nRaw = textureSampleGrad(terrainArr, anisoSamp, sUV, baseIdx + 1, sDx, sDy).rgb * 2.0 - 1.0;
    let arm = textureSampleGrad(terrainArr, anisoSamp, sUV, baseIdx + 2, sDx, sDy).rgb;
    var N = normalize(T * nRaw.x * 1.1 + B * nRaw.y * 1.1 + geoN * max(0.3, nRaw.z));
    var rough = clamp(arm.g, 0.25, 0.96);
    var reflW = 0.0;
    if (kind == 1 && surfSky.horizonCol.w > 0.01) {
      let sideWet = surfSky.horizonCol.w * (0.45 + 0.55 * smoothstep(0.35, 0.72, fbm3(wp.xz * 0.11)));
      alb *= mix(1.0, 0.65, sideWet);
      rough = mix(rough, 0.24, sideWet);
      N = normalize(mix(N, geoN, sideWet * 0.55));
      let V = normalize(frame.camPosTime.xyz - wp);
      let fr = 0.025 + 0.975 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
      reflW = clamp(sideWet * fr * 0.45, 0.0, 0.55);
    }
    if (dbg == 2u) { return SurfMRT(vec4f(N * 0.5 + 0.5, 1.0), vec4f(encodeNormalOctY(N), rough, reflW)); }
    return shadeSurface(wp, N, alb, rough, 0.04, clamp(arm.r, 0.3, 1.0), vec3f(0.0), inp.clipPos.xy, reflW);
  }

  // KIND 0: AAA 1024x1024 Photographed Highway Asphalt + Shared Weather Wetness (Film ~0.26 / Puddle ~0.07)
  var alb = srgbToLin(textureSampleGrad(asphaltArr, anisoSamp, uv, 0, duvX, duvY).rgb);
  let nRaw = textureSampleGrad(asphaltArr, anisoSamp, uv, 1, duvX, duvY).rgb * 2.0 - 1.0;
  let arm = textureSampleGrad(asphaltArr, anisoSamp, uv, 2, duvX, duvY).rgb;

  let toCam = frame.camPosTime.xyz - wp;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);

  let paintMask = smoothstep(0.14, 0.30, max(alb.r, alb.g));
  let curb = 1.0 - smoothstep(0.058, 0.068, uv.x) * smoothstep(0.942, 0.932, uv.x);
  var ao = clamp(arm.r, 0.25, 1.0);
  var rough = clamp(arm.g, 0.34, 0.88);
  var metal = clamp(arm.b * 0.18, 0.0, 0.12);
  var N = normalize(T * nRaw.x * 1.05 + B * nRaw.y * 1.05 + geoN * max(0.40, nRaw.z));

  let fastRoad = (i32(round(surfSky.cloudCol.w)) & 1) != 0;
  let scanNear = select(48.0, 34.0, fastRoad);
  let scanFar = select(68.0, 50.0, fastRoad);
  let scanW = (1.0 - curb) * (1.0 - smoothstep(scanNear, scanFar, dist));
  let macroWear = fbm3(wp.xz * 0.042);
  if (scanW > 0.001) {
    // Dual-scale 35-deg rotated scanned asphalt: each 2.5 cm world cell picks ONE copy (3 fetches instead of 6, scattered seam)
    let ci = vec2i(floor(wp.xz * 40.0));
    var cellH = (u32(ci.x) * 0x9E3779B1u) ^ (u32(ci.y) * 0x85EBCA77u);
    cellH = (cellH ^ (cellH >> 15u)) * 0x2C1B3C6Du;
    let cellMix = vnoise(wp.xz * 0.23) * 0.65 + vnoise(wp.xz * 0.49 + vec2f(11.3, 5.7)) * 0.35;
    let two = smoothstep(0.42, 0.58, cellMix) > f32((cellH ^ (cellH >> 12u)) & 0xFFFFu) / 65536.0;
    let rm = mat2x2f(0.819, 0.574, -0.574, 0.819);
    let sq = select(wp.xz / 3.0, rm * wp.xz / 4.1 + vec2f(0.37, 0.11), two);
    let sdx = select(dxzX / 3.0, rm * dxzX / 4.1, two);
    let sdy = select(dxzY / 3.0, rm * dxzY / 4.1, two);
    let sAlb = srgbToLin(textureSampleGrad(detailArr, anisoSamp, sq, 0, sdx, sdy).rgb);
    let sArm = textureSampleGrad(detailArr, anisoSamp, sq, 2, sdx, sdy).rgb;
    let sn = textureSampleGrad(detailArr, anisoSamp, sq, 1, sdx, sdy).rgb * 2.0 - 1.0;
    let sN = normalize(geoN * sn.z + select(vec3f(sn.x, 0.0, -sn.y), vec3f(0.819, 0.0, -0.574) * sn.x - vec3f(0.574, 0.0, 0.819) * sn.y, two) * 1.35);

    // Polished tyre tracks, darker rectangular repair patches, and aggregate-chipped thermoplastic lane paint
    let lane = abs(fract(uv.x * 4.0) - 0.5);
    let tyre = 1.0 - smoothstep(0.03, 0.12, abs(lane - 0.20));
    let wearN = macroWear * 0.58 + vnoise(wp.xz * 0.22 + vec2f(3.7, 3.7)) * 0.42;
    let cell = floor(vec2f(uv.x * 4.0, uv.y * 0.9));
    let ch = fract(sin(dot(cell, vec2f(127.1, 311.7))) * 43758.5453);
    let cf = fract(vec2f(uv.x * 4.0, uv.y * 0.9));
    let edge = min(min(cf.x, 1.0 - cf.x), min(cf.y, 1.0 - cf.y));
    let fixP = step(0.86, ch) * smoothstep(0.05, 0.065, edge);
    let road = sAlb * mix(0.60, 0.82, wearN) * (1.0 - 0.16 * tyre) * (1.0 - 0.42 * fixP);
    let keep = paintMask * clamp(smoothstep(0.30, 0.62, sArm.r + 0.25 * wearN) * 1.05 - 0.35 * tyre * smoothstep(0.45, 0.70, wearN), 0.0, 1.0);
    let dirtyPaint = min(alb, vec3f(0.62)) * mix(0.72, 1.0, sArm.r);

    alb = mix(alb, mix(road, dirtyPaint, keep), scanW);
    ao = mix(ao, clamp(sArm.r * 1.12, 0.25, 1.0), scanW);
    rough = mix(rough, clamp(mix(sArm.g, 0.58, keep * 0.7) - 0.10 * tyre, 0.34, 0.92), scanW);
    metal *= 1.0 - scanW;
    N = normalize(mix(N, normalize(mix(sN, geoN, keep * 0.45)), scanW));
  }

  alb *= 0.88 + macroWear * 0.24;

  // Exclude raised outer FIA red-white curbs (u < 0.064 || u > 0.936)
  let roadInterior = smoothstep(0.062, 0.115, uv.x) * smoothstep(0.938, 0.885, uv.x);

  // Weather-driven wetness with organic dry/damp patches & raised thermoplastic paint drainage so lane markings stay legible!
  let filmGlobal = clamp(surfSky.horizonCol.w, 0.0, 1.0);
  let puddleGlobal = clamp(surfSky.sunGlowCol.w, 0.0, 1.0);

  let patchNoise = smoothstep(0.16, 0.56, fbm3(wp.xz * 0.036 + vec2f(-11.4, 6.2)));
  let wet = filmGlobal * (0.34 + 0.66 * patchNoise) * roadInterior;

  let pn = vnoise(wp.xz * 0.21) * 0.60 + vnoise(wp.xz * 0.68 + vec2f(7.0, 3.0)) * 0.28 + vnoise(wp.xz * 2.1) * 0.12;
  let puddleThresh = mix(0.68, 0.53, puddleGlobal);
  let puddle = smoothstep(puddleThresh, puddleThresh + 0.10, pn) * puddleGlobal * roadInterior * (1.0 - paintMask * 0.90);
  let film = wet * (1.0 - puddle);

  if (wet > 0.005 || puddle > 0.005) {
    let grit = vec2f(vnoise(wp.xz * 18.0), vnoise(wp.xz * 18.0 + vec2f(31.0, 13.0))) - vec2f(0.5);
    let nearGrit = smoothstep(60.0, 8.0, dist);
    let t = frame.camPosTime.w;
    let r1 = vnoise(wp.xz * 4.5 + vec2f(t * 0.55, t * 0.28)) - 0.5;
    let r2 = vnoise(wp.xz * 7.2 - vec2f(t * 0.36, t * 0.68)) - 0.5;
    let puddleN = normalize(geoN + vec3f(r1 * 0.014, 0.0, r2 * 0.014));
    let filmN = normalize(mix(N, geoN, film * 0.72) + vec3f(grit.x, 0.0, grit.y) * film * 0.085 * nearGrit);
    N = normalize(mix(filmN, puddleN, puddle * 0.95));

    // Porous asphalt darkens when wet, while painted lane markings retain crisp contrast!
    alb *= mix(1.0, mix(0.56, 0.88, paintMask), film);
    alb *= mix(1.0, 0.42, puddle);
    rough = mix(mix(rough, 0.26, film), 0.07, puddle);
  } else {
    let fineVar = vnoise(wp.xz * 16.0) - 0.5;
    rough = clamp(rough + fineVar * 0.08, 0.28, 0.92);
  }

  let nv = max(dot(N, V), 0.0);
  let fresnel = 0.025 + 0.975 * pow(1.0 - nv, 5.0);
  let reflWeight = clamp(puddle * min(fresnel * 1.26, 0.92) + film * fresnel * 0.60, 0.0, 0.92);

  if (dbg == 2u) { return SurfMRT(vec4f(N * 0.5 + 0.5, 1.0), vec4f(encodeNormalOctY(N), rough, reflWeight)); }
  return shadeSurface(wp, N, alb, rough, metal, ao, vec3f(0.0), inp.clipPos.xy, reflWeight);
}

@fragment
fn road_fs(inp: RVOut) -> @location(0) vec4f {
  return evalRoadPixel(inp).color;
}

@fragment
fn road_mrt_fs(inp: RVOut) -> SurfMRT {
  return evalRoadPixel(inp);
}
`;

// ============================================================================
// CPU Geometry Builders (256x256 Smooth Splat Terrain + 3D Crowned Highway)
// ============================================================================
function buildSmoothSplatTerrainGeo() {
  const N = 224; // 50,176 quads = 100,352 crisp sculpted triangles!
  const span = WORLD_HALF * 2;
  const step = span / N;
  const st = N + 1;
  const count = st * st;

  const hGrid = new Float32Array(count);
  for (let iz = 0; iz <= N; iz++) {
    const z = -WORLD_HALF + (iz / N) * span;
    for (let ix = 0; ix <= N; ix++) {
      const x = -WORLD_HALF + (ix / N) * span;
      let y = getTerrainHeight(x, z);
      // Depress roadbed cleanly beneath ALL road segments & Central Arena so curved hills/canyons NEVER poke through asphalt!
      const r = queryRoad(x, z);
      if (r.dist < r.halfWidth + 3.4) {
        const cut = 1.0 - smoothstep(r.halfWidth - 0.2, r.halfWidth + 3.2, r.dist);
        y = Math.min(y, r.roadY - 0.36) * cut + y * (1.0 - cut);
      }
      const rad = Math.hypot(x, z);
      if (rad < 52) {
        const pCut = 1.0 - smoothstep(48, 52, rad);
        y = Math.min(y, 3.02) * pCut + y * (1.0 - pCut);
      }
      hGrid[iz * st + ix] = y;
    }
  }

  // Vertex stride: 12 floats (pos3 + nrm3 + splat4 + extra2 = 48 bytes)
  const verts = new Float32Array(count * 12);
  for (let iz = 0; iz <= N; iz++) {
    const z = -WORLD_HALF + (iz / N) * span;
    for (let ix = 0; ix <= N; ix++) {
      const x = -WORLD_HALF + (ix / N) * span;
      const k = iz * st + ix;
      const y = hGrid[k];

      const hL = hGrid[iz * st + Math.max(0, ix - 1)];
      const hR = hGrid[iz * st + Math.min(N, ix + 1)];
      const hD = hGrid[Math.max(0, iz - 1) * st + ix];
      const hU = hGrid[Math.min(N, iz + 1) * st + ix];
      let nx = hL - hR, ny = 2 * step, nz = hD - hU;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;

      // SMOOTH CONTINUOUS MULTI-BIOME SPLAT WEIGHTS (ZERO hard 10m sawtooth boundaries!)
      const rad = Math.hypot(x, z);
      const urbanPlaza = 1.0 - smoothstep(66, 94, rad);
      const urbanCity = smoothstep(118, 152, z) * (1.0 - smoothstep(262, 305, Math.abs(x))) * smoothstep(1.1, 1.8, y);
      const wUrban = Math.min(1, Math.max(urbanPlaza, urbanCity));

      // Golden Coastal Sand: smoothly rises near sea level and along Eastern Oceanfront Promenade!
      const beachElev = 1.0 - smoothstep(1.5, 4.6, y);
      const eastCoast = smoothstep(275, 345, x) * (1.0 - smoothstep(-230, -145, z)) * (1.0 - smoothstep(4.2, 8.2, y));
      const wSand = Math.min(1, Math.max(beachElev, eastCoast)) * (1 - wUrban);

      // Sunset Red Canyon & High Alpine Peaks
      const westCanyon = smoothstep(-155, -245, x) * (1.0 - smoothstep(115, 195, z));
      const highPeak = smoothstep(16.5, 24.5, y);
      const wCanyon = Math.min(1, Math.max(westCanyon, highPeak)) * (1 - wUrban) * (1 - wSand * 0.7);

      // Alpine Meadow Grass fills remaining non-urban, non-sand, non-canyon terrain seamlessly!
      const wGrass = Math.max(0, 1.0 - Math.min(1.0, wUrban + wSand + wCanyon));

      // Sleek narrow roadside crushed gravel verge hugging every non-downtown highway!
      const r = queryRoad(x, z);
      const gravelCollar = (1.0 - smoothstep(r.halfWidth + 0.15, r.halfWidth + 1.55, r.dist)) * (1 - wUrban);

      // Alpine Forest Floor Mud/Needles weight increases on shaded hills & northern pine forests
      const forestMud = smoothstep(-10, -180, z) * 0.65 + smoothstep(6.0, 16.0, y) * 0.35;

      const o = k * 12;
      verts[o] = x; verts[o + 1] = y; verts[o + 2] = z;
      verts[o + 3] = nx; verts[o + 4] = ny; verts[o + 5] = nz;
      verts[o + 6] = wUrban; verts[o + 7] = wSand; verts[o + 8] = wGrass; verts[o + 9] = wCanyon;
      verts[o + 10] = gravelCollar; verts[o + 11] = forestMud;
    }
  }

  const indices = new Uint32Array(N * N * 6);
  let io = 0;
  for (let iz = 0; iz < N; iz++) {
    for (let ix = 0; ix < N; ix++) {
      const a = iz * st + ix, b = a + 1, c = a + st, d = c + 1;
      indices[io++] = a; indices[io++] = c; indices[io++] = d;
      indices[io++] = a; indices[io++] = d; indices[io++] = b;
    }
  }
  return { verts, indices };
}

function buildAAARoadNetworkGeo() {
  // Stride: 12 floats (pos3 + nrm3 + tan3 + uvKind3 = 48 bytes)
  const vArr = [];
  const iArr = [];
  const pushV = (px, py, pz, nx, ny, nz, tx, ty, tz, u, v, kind) => {
    const id = vArr.length / 12;
    vArr.push(px, py, pz, nx, ny, nz, tx, ty, tz, u, v, kind);
    return id;
  };
  const addQuad = (a, b, c, d) => { iArr.push(a, b, c, a, c, d); };
  const addStudBox = (cx, cy, cz, sx, sy, sz) => {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const faces = [
      [[-hx, hy, hz],[ hx, hy, hz],[ hx, hy,-hz],[-hx, hy,-hz], 0, 1, 0],
      [[-hx,-hy, hz],[ hx,-hy, hz],[ hx, hy, hz],[-hx, hy, hz], 0, 0, 1],
      [[ hx,-hy,-hz],[-hx,-hy,-hz],[-hx, hy,-hz],[ hx, hy,-hz], 0, 0,-1],
      [[ hx,-hy, hz],[ hx,-hy,-hz],[ hx, hy,-hz],[ hx, hy, hz], 1, 0, 0],
      [[-hx,-hy,-hz],[-hx,-hy, hz],[-hx, hy, hz],[-hx, hy,-hz],-1, 0, 0],
    ];
    for (const [p0, p1, p2, p3, nx, ny, nz] of faces) {
      const a = pushV(cx+p0[0], cy+p0[1], cz+p0[2], nx, ny, nz, 1, 0, 0, 0, 0, 3);
      const b = pushV(cx+p1[0], cy+p1[1], cz+p1[2], nx, ny, nz, 1, 0, 0, 1, 0, 3);
      const c = pushV(cx+p2[0], cy+p2[1], cz+p2[2], nx, ny, nz, 1, 0, 0, 1, 1, 3);
      const d = pushV(cx+p3[0], cy+p3[1], cz+p3[2], nx, ny, nz, 1, 0, 0, 0, 1, 3);
      addQuad(a, b, c, d);
    }
  };

  for (const seg of ROAD_SEGMENTS) {
    const pts = seg.pts, hw = seg.halfWidth, n = pts.length;
    const isSecondary = !seg.closed;
    // Trim cross-road start/end by 1 point & drop 2.5cm below main_loop/roundabout so junctions NEVER z-fight or show bars!
    const iStart = isSecondary ? 1 : 0;
    const count = seg.closed ? n + 1 : Math.max(2, n - 1);
    const yLayerOff = isSecondary ? -0.025 : 0.0;

    // 1. Crowned Highway Asphalt Ribbon (+4cm center drainage camber, elevated cleanly above depressed roadbed!)
    const cols = [
      { off: -hw,        dy: 0.06 + yLayerOff, u: 0.0 },
      { off: -hw * 0.88, dy: 0.08 + yLayerOff, u: 0.06 },
      { off:  0.0,       dy: 0.115 + yLayerOff, u: 0.5 },
      { off:  hw * 0.88, dy: 0.08 + yLayerOff, u: 0.94 },
      { off:  hw,        dy: 0.06 + yLayerOff, u: 1.0 },
    ];
    const roadBase = vArr.length / 12;
    const ringCount = count - iStart;
    for (let i = iStart; i < count; i++) {
      const p = pts[i % n];
      const s = i === n
        ? (pts[n - 1].s + Math.hypot(pts[0].x - pts[n - 1].x, pts[0].z - pts[n - 1].z))
        : p.s;
      const vCoord = s * 0.072;
      for (const c of cols) {
        pushV(
          p.x + p.nx * c.off, p.y + c.dy, p.z + p.nz * c.off,
          0, 1, 0, p.nx, 0, p.nz, c.u, vCoord, 0,
        );
      }
    }
    const stride = cols.length;
    for (let i = 0; i < ringCount - 1; i++) {
      const r0 = roadBase + i * stride;
      const r1 = roadBase + (i + 1) * stride;
      for (let c = 0; c < stride - 1; c++) {
        addQuad(r0 + c, r0 + c + 1, r1 + c + 1, r1 + c);
      }
    }

    // 1b. Glowing Cat's-Eye Highway Studs (added AFTER road rings so vertex ring stride stays 100% contiguous!)
    if (seg.id === 'main_loop') {
      for (let i = 0; i < n; i += 2) {
        const p = pts[i];
        const yS = p.y + 0.13;
        addStudBox(p.x, yS, p.z, 0.20, 0.04, 0.28);
        addStudBox(p.x - p.nx * (hw - 0.72), yS - 0.02, p.z - p.nz * (hw - 0.72), 0.16, 0.04, 0.24);
        addStudBox(p.x + p.nx * (hw - 0.72), yS - 0.02, p.z + p.nz * (hw - 0.72), 0.16, 0.04, 0.24);
      }
    }

    // 2. Narrow 1.25m Sloped Gravel Shoulder Apron Skirts (ONLY on non-urban segments & skipping junction overlaps!)
    if (!isSecondary) {
      for (const side of [-1, 1]) {
        for (let i = 0; i < n; i++) {
          const a = pts[i], b = pts[(i + 1) % n];
          // Skip gravel skirts inside Downtown (which has concrete sidewalks) & cross-road junctions!
          const midX = (a.x + b.x) * 0.5, midZ = (a.z + b.z) * 0.5;
          if (seg.id === 'main_loop' && midZ > 142 && Math.abs(midX) < 278) continue;
          const nearCross =
            (Math.abs(midX) < 16 && midZ > 245) ||
            (Math.abs(midX - 42) < 18 && midZ < -320) ||
            (midX < -335 && Math.abs(midZ - 15) < 18) ||
            (midX > 355 && Math.abs(midZ + 45) < 18) ||
            (seg.id === 'roundabout' && (Math.abs(midX) < 12 || Math.abs(midZ) < 12));
          if (nearCross) continue;

          const rIn = hw, rOut = hw + 0.95;
          const axIn = a.x + a.nx * rIn * side, azIn = a.z + a.nz * rIn * side;
          const axOut = a.x + a.nx * rOut * side, azOut = a.z + a.nz * rOut * side;
          const bxIn = b.x + b.nx * rIn * side, bzIn = b.z + b.nz * rIn * side;
          const bxOut = b.x + b.nx * rOut * side, bzOut = b.z + b.nz * rOut * side;
          const ayOut = Math.min(a.y - 0.14, getTerrainHeight(axOut, azOut) - 0.08);
          const byOut = Math.min(b.y - 0.14, getTerrainHeight(bxOut, bzOut) - 0.08);
          const v0 = pushV(axIn,  a.y + 0.055, azIn,  0, 1, 0, a.nx, 0, a.nz, 0, 0, 2);
          const v1 = pushV(axOut, ayOut,       azOut, 0, 1, 0, a.nx, 0, a.nz, 1, 0, 2);
          const v2 = pushV(bxOut, byOut,       bzOut, 0, 1, 0, b.nx, 0, b.nz, 1, 1, 2);
          const v3 = pushV(bxIn,  b.y + 0.055, bzIn,  0, 1, 0, b.nx, 0, b.nz, 0, 1, 2);
          if (side > 0) addQuad(v0, v1, v2, v3);
          else          addQuad(v0, v3, v2, v1);
        }
      }
    }

    // 3. Raised 3D Beveled Concrete Sidewalks with Vertical Curb Faces in Downtown Boulevard (skipping cross_ns_s junction!)
    if (seg.id === 'main_loop') {
      for (const side of [-1, 1]) {
        for (let i = 0; i < n; i++) {
          const a = pts[i], b = pts[(i + 1) % n];
          if (a.z < 142 || Math.abs(a.x) > 278) continue;
          // Keep South Cross Avenue entry onto Downtown Boulevard 100% open on inner side (-1)!
          if (side === -1 && Math.abs((a.x + b.x) * 0.5) < 13 && (a.z + b.z) * 0.5 > 250) continue;
          const r0 = hw + 0.02, r1 = hw + 0.18, r2 = hw + 3.1;
          const yBotA = a.y + 0.03, yTopA = a.y + 0.19;
          const yBotB = b.y + 0.03, yTopB = b.y + 0.19;
          const vA = a.s * 0.22, vB = b.s * 0.22;

          // Beveled vertical curb riser
          const c0 = pushV(a.x + a.nx * r0 * side, yBotA, a.z + a.nz * r0 * side, -a.nx*side, 0.2, -a.nz*side, a.tx, 0, a.tz, 0, vA, 1);
          const c1 = pushV(a.x + a.nx * r1 * side, yTopA, a.z + a.nz * r1 * side, -a.nx*side, 0.8, -a.nz*side, a.tx, 0, a.tz, 0.1, vA, 1);
          const c2 = pushV(b.x + b.nx * r1 * side, yTopB, b.z + b.nz * r1 * side, -b.nx*side, 0.8, -b.nz*side, b.tx, 0, b.tz, 0.1, vB, 1);
          const c3 = pushV(b.x + b.nx * r0 * side, yBotB, b.z + b.nz * r0 * side, -b.nx*side, 0.2, -b.nz*side, b.tx, 0, b.tz, 0, vB, 1);
          // Flat paved concrete sidewalk deck
          const d0 = pushV(a.x + a.nx * r1 * side, yTopA, a.z + a.nz * r1 * side, 0, 1, 0, a.nx, 0, a.nz, 0.0, vA, 1);
          const d1 = pushV(a.x + a.nx * r2 * side, yTopA, a.z + a.nz * r2 * side, 0, 1, 0, a.nx, 0, a.nz, 0.7, vA, 1);
          const d2 = pushV(b.x + b.nx * r2 * side, yTopB, b.z + b.nz * r2 * side, 0, 1, 0, b.nx, 0, b.nz, 0.7, vB, 1);
          const d3 = pushV(b.x + b.nx * r1 * side, yTopB, b.z + b.nz * r1 * side, 0, 1, 0, b.nx, 0, b.nz, 0.0, vB, 1);
          if (side > 0) { addQuad(c0, c1, c2, c3); addQuad(d0, d1, d2, d3); }
          else          { addQuad(c0, c3, c2, c1); addQuad(d0, d3, d2, d1); }
        }
      }
    }
  }

  // 4. Central Stunt Plaza Paved Asphalt Arena Disc
  const cIdx = pushV(0, 3.24, 0, 0, 1, 0, 1, 0, 0, 0.5, 0.5, 0);
  const rStart = vArr.length / 12;
  for (let i = 0; i <= 48; i++) {
    const a = (i / 48) * Math.PI * 2;
    pushV(Math.cos(a) * 49.5, 3.24, Math.sin(a) * 49.5, 0, 1, 0, 1, 0, 0, 0.5 + Math.cos(a) * 0.38, 0.5 + Math.sin(a) * 0.38, 0);
  }
  for (let i = 0; i < 48; i++) iArr.push(cIdx, rStart + i + 1, rStart + i);

  return { verts: new Float32Array(vArr), indices: new Uint32Array(iArr) };
}

// ============================================================================
// Plugin Class (`TerrainRoadPlugin`)
// ============================================================================
export class TerrainRoadPlugin {
  constructor(preset = 'sunset') {
    this.enabled = true;
    this.puddlesEnabled = true;
    this.filmWetness = 0.90;
    this.puddleWetness = 1.0;
    this.ssrActive = false;
    this.fastMode = false;
    this._preset = preset;
    this._skyF32 = new Float32Array(16);
    this._dirty = true;
    this._boundShadow = null;
    this.setPreset(preset);
  }

  _syncSkyFlags() {
    this._skyF32[7] = this.puddlesEnabled ? this.filmWetness : 0.0;
    this._skyF32[11] = this.puddlesEnabled ? this.puddleWetness : 0.0;
    this._skyF32[15] = (this.fastMode ? 1 : 0) | (this.ssrActive ? 2 : 0);
    this._dirty = true;
  }

  setPreset(name) {
    this._preset = name;
    const p = SKY_PRESETS[name] || SKY_PRESETS.sunset;
    this._skyF32.set(p.zenith, 0);
    this._skyF32.set(p.horizon, 4);
    this._skyF32.set(p.sunGlow, 8);
    this._skyF32.set(p.cloud, 12);
    this._syncSkyFlags();
  }

  setWetness(filmWetness, puddleWetness = filmWetness, ssrActive = this.ssrActive) {
    const fw = Math.max(0, Math.min(1, filmWetness));
    const pw = Math.max(0, Math.min(1, puddleWetness));
    const sa = !!ssrActive;
    if (Math.abs(fw - this.filmWetness) < 1e-4 && Math.abs(pw - this.puddleWetness) < 1e-4 && sa === this.ssrActive) return;
    this.filmWetness = fw;
    this.puddleWetness = pw;
    this.ssrActive = sa;
    this._syncSkyFlags();
  }

  setFastMode(v) {
    this.fastMode = !!v;
    this._syncSkyFlags();
  }

  setPuddlesEnabled(v) {
    this.puddlesEnabled = !!v;
    this._syncSkyFlags();
  }

  async _loadTextureArray(urls, size) {
    const d = this.r.device;
    const mips = Math.floor(Math.log2(size)) + 1;
    const tex = d.createTexture({
      size: [size, size, urls.length],
      mipLevelCount: mips,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const bitmaps = await Promise.all(urls.map(async (u) => {
      const resp = await fetch(u);
      if (!resp.ok) throw new Error(`Failed loading surface texture: ${u}`);
      const blob = await resp.blob();
      return createImageBitmap(blob, { resizeWidth: size, resizeHeight: size, resizeQuality: 'high' });
    }));
    for (let i = 0; i < bitmaps.length; i++) {
      d.queue.copyExternalImageToTexture({ source: bitmaps[i] }, { texture: tex, origin: [0, 0, i] }, [size, size]);
      bitmaps[i].close();
    }
    // Generate full GPU mipmap chain for all layers in one command encoder!
    const enc = d.createCommandEncoder();
    for (let layer = 0; layer < urls.length; layer++) {
      let w = size, h = size;
      for (let mip = 1; mip < mips; mip++) {
        w = Math.max(1, w >> 1); h = Math.max(1, h >> 1);
        const bg = this.r._bg(this._pMip, 0, [
          [0, tex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: mip - 1, mipLevelCount: 1 })],
          [1, tex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: mip, mipLevelCount: 1 })],
        ]);
        const cp = enc.beginComputePass();
        cp.setPipeline(this._pMip);
        cp.setBindGroup(0, bg);
        cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
        cp.end();
      }
    }
    d.queue.submit([enc.finish()]);
    return tex;
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage;

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ${errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | ')}`);
      return m;
    };

    const [mMip, mTerr, mRoad] = await Promise.all([
      mkMod('surfMip', SHADER_SURF_MIP),
      mkMod('aaaTerrain', SHADER_TERRAIN),
      mkMod('aaaRoad', SHADER_ROAD),
    ]);
    this._pMip = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: mMip, entryPoint: 'mip_cs' } });

    // 16x Anisotropic Filtering -> razor-sharp highway tarmac, lane markings & ground all the way to horizon!
    this.anisoSamp = d.createSampler({
      addressModeU: 'repeat', addressModeV: 'repeat',
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
      maxAnisotropy: 16,
    });
    this.skyUbo = d.createBuffer({ size: 64, usage: U.UNIFORM | U.COPY_DST });

    // Load all 24 real photographed Poly Haven AVIF PBR maps in parallel!
    const base = './assets/surfaces';
    const [asphaltTex, detailTex, terrainTex] = await Promise.all([
      this._loadTextureArray([`${base}/asphalt_alb.avif`, `${base}/asphalt_nor.avif`, `${base}/asphalt_arm.avif`], 1024),
      this._loadTextureArray([`${base}/scan_alb.avif`, `${base}/scan_nor.avif`, `${base}/scan_arm.avif`], 1024),
      this._loadTextureArray([
        `${base}/concrete_alb.avif`, `${base}/concrete_nor.avif`, `${base}/concrete_arm.avif`,
        `${base}/sand_alb.avif`,     `${base}/sand_nor.avif`,     `${base}/sand_arm.avif`,
        `${base}/grass_alb.avif`,    `${base}/grass_nor.avif`,    `${base}/grass_arm.avif`,
        `${base}/mud_alb.avif`,      `${base}/mud_nor.avif`,      `${base}/mud_arm.avif`,
        `${base}/cliff_alb.avif`,    `${base}/cliff_nor.avif`,    `${base}/cliff_arm.avif`,
        `${base}/gravel_alb.avif`,   `${base}/gravel_nor.avif`,   `${base}/gravel_arm.avif`,
      ], 512),
    ]);
    this.asphaltTex = asphaltTex;
    this.detailTex = detailTex;
    this.terrainTex = terrainTex;

    // Upload 224x224 smooth splat terrain & crowned 3D highway geometry
    const tGeo = buildSmoothSplatTerrainGeo();
    this.tVBuf = d.createBuffer({ size: tGeo.verts.byteLength, usage: U.VERTEX | U.COPY_DST });
    this.tIBuf = d.createBuffer({ size: tGeo.indices.byteLength, usage: U.INDEX | U.COPY_DST });
    d.queue.writeBuffer(this.tVBuf, 0, tGeo.verts);
    d.queue.writeBuffer(this.tIBuf, 0, tGeo.indices);
    this.tIdxCount = tGeo.indices.length;

    const rGeo = buildAAARoadNetworkGeo();
    this.rVBuf = d.createBuffer({ size: rGeo.verts.byteLength, usage: U.VERTEX | U.COPY_DST });
    this.rIBuf = d.createBuffer({ size: rGeo.indices.byteLength, usage: U.INDEX | U.COPY_DST });
    d.queue.writeBuffer(this.rVBuf, 0, rGeo.verts);
    d.queue.writeBuffer(this.rIBuf, 0, rGeo.indices);
    this.rIdxCount = rGeo.indices.length;

    const mkTerrainPipe = (format, mrt = false) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: mTerr, entryPoint: 'terrain_vs',
        buffers: [{
          arrayStride: 48,
          attributes: [
            { shaderLocation: 0, offset: 0,  format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x4' },
            { shaderLocation: 3, offset: 40, format: 'float32x2' },
          ],
        }],
      },
      fragment: {
        module: mTerr,
        entryPoint: mrt ? 'terrain_mrt_fs' : 'terrain_fs',
        targets: mrt ? [{ format }, { format: 'rgba8unorm' }] : [{ format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    });

    const mkRoadPipe = (format, mrt = false) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: mRoad, entryPoint: 'road_vs',
        buffers: [{
          arrayStride: 48,
          attributes: [
            { shaderLocation: 0, offset: 0,  format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x3' },
            { shaderLocation: 3, offset: 36, format: 'float32x3' },
          ],
        }],
      },
      fragment: {
        module: mRoad,
        entryPoint: mrt ? 'road_mrt_fs' : 'road_fs',
        targets: mrt ? [{ format }, { format: 'rgba8unorm' }] : [{ format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    });

    [this.pTerrSdr, this.pTerrHdr, this.pTerrHdrNrm, this.pRoadSdr, this.pRoadHdr, this.pRoadHdrNrm] = await Promise.all([
      mkTerrainPipe(this.r.format), mkTerrainPipe('rgba16float'), mkTerrainPipe('rgba16float', true),
      mkRoadPipe(this.r.format),    mkRoadPipe('rgba16float'),    mkRoadPipe('rgba16float', true),
    ]);
    this._rebuildBindGroups();
  }

  _rebuildBindGroups() {
    if (!this.pTerrHdr || !this.r.shadowTex || !this.r.clusterLightBuf) return;
    this._boundShadow = this.r.shadowTex;
    this._boundCluster = this.r.clusterLightBuf;
    const shView = this.r.shadowTex.createView({ dimension: '2d-array' });
    const tView = this.terrainTex.createView({ dimension: '2d-array' });
    const aView = this.asphaltTex.createView({ dimension: '2d-array' });
    const dView = this.detailTex.createView({ dimension: '2d-array' });

    const tEntries = [
      [0, this.r.frameUbo], [1, this.r.lightUbo], [2, this.skyUbo],
      [3, shView], [4, this.r.shadowSampler], [5, tView], [6, this.anisoSamp],
      [7, this.r.clusterLightBuf],
    ];
    this.bgTerrSdr = this.r._bg(this.pTerrSdr, 0, tEntries);
    this.bgTerrHdr = this.r._bg(this.pTerrHdr, 0, tEntries);
    this.bgTerrHdrNrm = this.r._bg(this.pTerrHdrNrm, 0, tEntries);

    const rEntries = [
      [0, this.r.frameUbo], [1, this.r.lightUbo], [2, this.skyUbo],
      [3, shView], [4, this.r.shadowSampler], [5, aView], [6, tView], [7, this.anisoSamp],
      [8, this.r.clusterLightBuf], [9, dView],
    ];
    this.bgRoadSdr = this.r._bg(this.pRoadSdr, 0, rEntries);
    this.bgRoadHdr = this.r._bg(this.pRoadHdr, 0, rEntries);
    this.bgRoadHdrNrm = this.r._bg(this.pRoadHdrNrm, 0, rEntries);
  }

  onClusterLightsRebuilt() {
    this._rebuildBindGroups();
  }

  onResize() {
    this._depthView = this.r.depthTex?.createView() || null;
    this._normalView = this.r.normalTex?.createView() || null;
    this._rebuildBindGroups();
  }

  onBeforeRender() {
    if (this._dirty && this.skyUbo) {
      this.r.device.queue.writeBuffer(this.skyUbo, 0, this._skyF32);
      this._dirty = false;
    }
    if (this._boundShadow !== this.r.shadowTex || this._boundCluster !== this.r.clusterLightBuf) {
      this._rebuildBindGroups();
    }
  }

  onAfterOpaque(enc, targetView) {
    if (!this.enabled || !this.bgTerrHdr || !this.r.depthTex) return;
    if (this.r.debugMode === 1 || this.r.debugMode === 3 || this.r.debugMode === 4) return;
    if (!this._depthView || this._boundDepth !== this.r.depthTex) {
      this._depthView = this.r.depthTex.createView();
      this._boundDepth = this.r.depthTex;
    }
    const hdr = this.r.hdrMode;
    const useNrm = hdr && this.r.normalMode && this.r.normalTex;
    if (useNrm && (!this._normalView || this._boundNormal !== this.r.normalTex)) {
      this._normalView = this.r.normalTex.createView();
      this._boundNormal = this.r.normalTex;
    }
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
    // 1. Seamless 6-Layer Multi-Biome Splat Terrain
    rp.setPipeline(useNrm ? this.pTerrHdrNrm : (hdr ? this.pTerrHdr : this.pTerrSdr));
    rp.setBindGroup(0, useNrm ? this.bgTerrHdrNrm : (hdr ? this.bgTerrHdr : this.bgTerrSdr));
    rp.setVertexBuffer(0, this.tVBuf);
    rp.setIndexBuffer(this.tIBuf, 'uint32');
    rp.drawIndexed(this.tIdxCount);

    // 2. Crowned 1024^2 Weather-Wet Highway Asphalt, Sidewalks, Sloped Gravel Shoulders & Studs
    rp.setPipeline(useNrm ? this.pRoadHdrNrm : (hdr ? this.pRoadHdr : this.pRoadSdr));
    rp.setBindGroup(0, useNrm ? this.bgRoadHdrNrm : (hdr ? this.bgRoadHdr : this.bgRoadSdr));
    rp.setVertexBuffer(0, this.rVBuf);
    rp.setIndexBuffer(this.rIBuf, 'uint32');
    rp.drawIndexed(this.rIdxCount);
    rp.end();
  }

  dispose() {
    this.tVBuf?.destroy(); this.tIBuf?.destroy();
    this.rVBuf?.destroy(); this.rIBuf?.destroy();
    this.asphaltTex?.destroy(); this.detailTex?.destroy(); this.terrainTex?.destroy();
    this.skyUbo?.destroy();
  }
}
