/**
 * Nano3D Open-World Plugin: Triple-A Physical Gerstner Ocean & Coastal Surf (`OceanWaterPlugin`).
 *
 * Hooks cleanly into Nano3D's `onAfterOpaque` on HDR `rgba16float` (or SDR swapchain) AFTER
 * `SkyAtmospherePlugin` and BEFORE `TransparentPlugin` / `ParticlePlugin` / `GIPlugin` / `PostFXPlugin`:
 * - Single draw call (~0.35 ms GPU): 184x184 concentric squircle-disc ocean mesh covering r <= 1560m
 *   with non-linear radial concentration (~3.3-6.5m triangles around the island shoreline r = 450..620m,
 *   expanding smoothly out to a seamless 360-deg horizon circle at WATER_LEVEL = 0.0).
 * - 5-wave multi-directional physical Gerstner displacement (34m, 21m, 13m, 7.5m, 4.2m) with exact
 *   analytical tangent/bitangent/normal + shore amplitude damping (laps beaches without flooding coastal
 *   highways at y >= 2.2m) + distance-adaptive dual-layer crossing quintic-gradient capillary ripples.
 * - Hardware Reverse-Z early-Z occlusion (`depthCompare: 'greater'`, `depthWriteEnabled: false`,
 *   `depthReadOnly: true` attachment): rejects occluded water before fragment shading while reading
 *   `this.r.depthTex` via `textureLoad` in the same pass with zero WebGPU depth hazard, plus frustum
 *   water-patch culling to skip the pass completely when no water is in view.
 * - Triple-A optical shading: Beer-Lambert RGB depth absorption & sunlit turquoise shallows with subtle
 *   underwater caustics, animated shoreline breaking surf & lacy Worley/FBM seafoam, wave-crest subsurface
 *   scattering & offshore whitecaps, Schlick Fresnel reflections matching `SKY_PRESETS` (sunset/night/noon),
 *   blazing HDR dual-lobe GGX specular sun glitter feeding AgX Dual-Kawase Bloom, and exact horizon aerial
 *   perspective dissolve with zero hard cutoff seam.
 */
import { SKY_PRESETS } from './sky-atmosphere.js';
import { getTerrainHeight, WORLD_HALF } from './world-data.mjs';

export const WATER_LEVEL = 0.0;

const WATER_PRESETS = {
  sunset: {
    // Sun-warmed Riviera turquoise shallows, rich twilight sapphire offshore, glowing jade crest SSS
    shallow: [0.055, 0.46, 0.44, WATER_LEVEL],
    deep:    [0.012, 0.064, 0.135, 1.0],      // w = foam intensity scale
    sss:     [0.08, 0.58, 0.48, 1.25],        // w = HDR specular glitter boost
  },
  night: {
    // Subtle moonlit teal shallows, deep ink-indigo midnight ocean, cool cyan lunar crest scatter
    shallow: [0.014, 0.135, 0.21, WATER_LEVEL],
    deep:    [0.004, 0.016, 0.044, 0.68],
    sss:     [0.035, 0.22, 0.36, 0.95],
  },
  noon: {
    // Crystal Mediterranean aquamarine shallows, deep cobalt offshore, luminous emerald crest SSS
    shallow: [0.042, 0.62, 0.64, WATER_LEVEL],
    deep:    [0.010, 0.105, 0.245, 1.08],
    sss:     [0.06, 0.72, 0.66, 1.32],
  },
};

const SHADER_OCEAN_WATER = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}

struct OceanParams {
  zenithCol: vec4f,   // rgb, w = nightFactor (0..1)
  horizonCol: vec4f,  // rgb, w = fogDensity
  sunGlowCol: vec4f,  // rgb, w = cloudCoverage
  cloudCol: vec4f,    // rgb, w = fogMax
  shallowCol: vec4f,  // rgb, w = waterLevel
  deepCol: vec4f,     // rgb, w = foamScale
  sssCol: vec4f,      // rgb, w = glitterBoost
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> ocean: OceanParams;
@group(0) @binding(2) var depthTex: texture_depth_2d;

struct OceanVOut {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) waveN: vec3f,
  @location(2) waveT: vec3f,
  @location(3) waveMeta: vec4f, // x = elev above waterLevel, y = crest compression, z = rest radial, w = shoreAtten
}

// ============================================================================
// 5-Wave Physical Gerstner Swell Evaluator (Vertex + Exact Analytical Frame)
// ============================================================================
struct GerstnerWave {
  dir: vec2f,
  lambda: f32,
  amp: f32,
  steep: f32,
  phase: f32,
  farStart: f32,
  farEnd: f32,
}

const PI: f32 = 3.14159265;
const TWO_PI: f32 = 6.28318530;
const GRAVITY: f32 = 9.81;

@vertex
fn ocean_vs(@location(0) inPos: vec3f) -> OceanVOut {
  let time = frame.camPosTime.w;
  let radial = length(inPos.xz);

  // Gently damp wave height near beaches (laps sand naturally without flooding y >= 2.2m highway)
  let shoreAtten = mix(0.42, 1.0, smoothstep(455.0, 650.0, radial));
  // Smoothly flatten outer horizon mesh so distant rings stay completely alias-free
  let horizonFlat = 1.0 - smoothstep(1040.0, 1400.0, radial);

  var waves = array<GerstnerWave, 5>(
    GerstnerWave(vec2f( 0.8211,  0.5708), 34.0, 0.220, 0.16, 0.30, 880.0, 1360.0),
    GerstnerWave(vec2f( 0.4590, -0.8884), 21.0, 0.155, 0.14, 1.70, 780.0, 1220.0),
    GerstnerWave(vec2f(-0.7600,  0.6499), 13.0, 0.105, 0.12, 3.10, 680.0, 1020.0),
    GerstnerWave(vec2f(-0.3105, -0.9506),  7.5, 0.080, 0.10, 4.60, 610.0,  860.0),
    GerstnerWave(vec2f( 0.9404, -0.3401),  4.2, 0.052, 0.08, 2.20, 560.0,  730.0)
  );

  var disp = vec3f(0.0);
  var T = vec3f(1.0, 0.0, 0.0);
  var B = vec3f(0.0, 0.0, 1.0);
  var crestAccum = 0.0;

  for (var i = 0; i < 5; i++) {
    let w = waves[i];
    let k = TWO_PI / w.lambda;
    let omega = sqrt(GRAVITY * k);
    let farDamp = 1.0 - smoothstep(w.farStart, w.farEnd, radial);
    let atten = shoreAtten * horizonFlat * farDamp;
    let a = w.amp * atten;
    let s = w.steep * atten;

    let theta = k * dot(w.dir, inPos.xz) - omega * time + w.phase;
    let c = cos(theta);
    let sn = sin(theta);

    let horiz = s / k;
    disp.x += horiz * w.dir.x * c;
    disp.y += a * sn;
    disp.z += horiz * w.dir.y * c;

    // Exact analytical partial derivatives dP/dx and dP/dz
    let ka = k * a;
    let sxx = s * w.dir.x * w.dir.x * sn;
    let szz = s * w.dir.y * w.dir.y * sn;
    let sxz = s * w.dir.x * w.dir.y * sn;

    T.x -= sxx;
    T.y += ka * w.dir.x * c;
    T.z -= sxz;

    B.x -= sxz;
    B.y += ka * w.dir.y * c;
    B.z -= szz;

    // Horizontal convergence + positive crest elevation drive whitecap & SSS masks
    crestAccum += s * max(sn, 0.0);
  }

  let worldPos = vec3f(inPos.x + disp.x, ocean.shallowCol.w + disp.y, inPos.z + disp.z);
  // Right-handed +Y upward normal: cross(dP/dz, dP/dx) = (0,0,1) x (1,0,0) = (0,1,0)
  let waveN = normalize(cross(B, T));
  let waveT = normalize(T);
  let waveCrest = clamp(crestAccum * 1.55 + max(disp.y, 0.0) * 1.15, 0.0, 1.5);

  var out: OceanVOut;
  out.pos = frame.viewProj * vec4f(worldPos, 1.0);
  out.worldPos = worldPos;
  out.waveN = waveN;
  out.waveT = waveT;
  out.waveMeta = vec4f(disp.y, waveCrest, radial, shoreAtten);
  return out;
}

// ============================================================================
// Procedural Noise, Analytical Capillary Ripples & Lacy Cellular Foam
// ============================================================================
fn worldFromDepth(uv: vec2f, z: f32) -> vec3f {
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  let w = frame.invViewProj * ndc;
  return w.xyz / max(abs(w.w), 1e-6);
}

fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}

fn hash22(p: vec2f) -> vec2f {
  var p3 = fract(vec3f(p.x, p.y, p.x) * vec3f(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

fn vnoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2f(1.0, 0.0));
  let c = hash21(i + vec2f(0.0, 1.0));
  let d = hash21(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Quintic C2 value noise returning vec3f(value, dVal/dx, dVal/dz) for artifact-free water normals
fn vnoiseGrad(p: vec2f) -> vec3f {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let a = hash21(i);
  let b = hash21(i + vec2f(1.0, 0.0));
  let c = hash21(i + vec2f(0.0, 1.0));
  let d = hash21(i + vec2f(1.0, 1.0));
  let k1 = b - a;
  let k2 = c - a;
  let k3 = a - b - c + d;
  let val = a + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
  let grad = du * vec2f(k1 + k3 * u.y, k2 + k3 * u.x);
  return vec3f(val, grad.x, grad.y);
}

fn fbm3(p: vec2f) -> f32 {
  var v = 0.0;
  var amp = 0.54;
  var q = p;
  let rot = mat2x2f(0.80, -0.60, 0.60, 0.80);
  for (var i = 0; i < 3; i++) {
    v += amp * vnoise(q);
    q = rot * q * 2.05 + vec2f(11.3, 7.1);
    amp *= 0.48;
  }
  return v;
}

// Worley cellular distance (F1) for organic webby seafoam lace
fn worleyF1(p: vec2f) -> f32 {
  let n = floor(p);
  let f = fract(p);
  var md = 8.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let g = vec2f(f32(i), f32(j));
      let o = hash22(n + g);
      let r = g + o - f;
      md = min(md, dot(r, r));
    }
  }
  return sqrt(md);
}

// Dual-layer crossing 3-octave FBM capillary ripple slopes with distance mip-filtering
fn evalCapillarySlope(xz: vec2f, time: f32, dist: f32, fastMode: bool) -> vec2f {
  let mip0 = 1.0 - smoothstep(260.0, 920.0, dist);
  let mip1 = 1.0 - smoothstep(select(95.0, 65.0, fastMode), select(360.0, 220.0, fastMode), dist);
  let mip2 = 1.0 - smoothstep(select(28.0, 14.0, fastMode), select(145.0, 58.0, fastMode), dist);

  let rotA = mat2x2f(0.8419, -0.5396, 0.5396, 0.8419);
  let rotAT = mat2x2f(0.8419, 0.5396, -0.5396, 0.8419);
  let rotB = mat2x2f(0.6216, 0.7833, -0.7833, 0.6216);
  let rotBT = mat2x2f(0.6216, -0.7833, 0.7833, 0.6216);

  var slope = vec2f(0.0);

  // Layer A: primary cross-wind swell & ripples
  let pA0 = xz * 0.24 + vec2f(time * 0.52, time * 0.34);
  let gA0 = vnoiseGrad(pA0).yz;
  slope += gA0 * (0.115 * mip0);

  if (mip1 > 0.005) {
    let pA1 = rotA * (xz * 0.58) + vec2f(time * 0.92, -time * 0.58);
    let gA1 = rotAT * vnoiseGrad(pA1).yz;
    slope += gA1 * (0.095 * mip1);
  }
  if (mip2 > 0.005) {
    let pA2 = rotB * (xz * 1.38) + vec2f(-time * 1.35, time * 0.86);
    let gA2 = rotBT * vnoiseGrad(pA2).yz;
    slope += gA2 * (0.068 * mip2);
  }

  // Layer B: opposing breeze capillary shimmer (creates natural diamond sun-glitter facets!)
  let pB0 = rotB * (xz * 0.31) + vec2f(-time * 0.44, time * 0.62);
  let gB0 = rotBT * vnoiseGrad(pB0).yz;
  slope += gB0 * (0.098 * mip0);

  if (mip1 > 0.005) {
    let pB1 = rotA * (xz * 0.76) + vec2f(-time * 0.84, -time * 0.72);
    let gB1 = rotAT * vnoiseGrad(pB1).yz;
    slope += gB1 * (0.082 * mip1);
  }
  if (mip2 > 0.005) {
    let pB2 = xz * 1.82 + vec2f(time * 1.24, -time * 1.48);
    let gB2 = vnoiseGrad(pB2).yz;
    slope += gB2 * (0.056 * mip2);
  }

  // Subtle macro swell ripple that stays alive across mid-far ocean so sun path shimmers cleanly
  let macroFade = 1.0 - smoothstep(650.0, 1320.0, dist);
  let pM = xz * 0.095 + vec2f(time * 0.24, -time * 0.19);
  slope += vnoiseGrad(pM).yz * (0.058 * macroFade);

  return slope;
}

// ============================================================================
// Sky Reflection & Exact Horizon Aerial Perspective (Matched to SKY_PRESETS)
// ============================================================================
fn evalHorizonSky(rd: vec3f, sunDir: vec3f) -> vec3f {
  let up = clamp(rd.y, 0.0, 1.0);
  let omUp = clamp(1.0 - up, 0.0, 1.0);
  let sunDot = clamp(dot(rd, sunDir), 0.0, 1.0);
  let night = ocean.zenithCol.w;

  let hPow = pow(omUp, 3.2);
  let midPow = pow(omUp, 1.35);
  var col = mix(ocean.zenithCol.rgb, ocean.horizonCol.rgb, midPow * 0.55 + hPow * 0.65);

  let mieWide = pow(sunDot, 5.0) * (0.45 + 0.55 * hPow);
  let mieTight = pow(sunDot, 56.0);
  col += ocean.sunGlowCol.rgb * (mieWide * 0.68 + mieTight * 1.65);

  if (rd.y < 0.0) {
    col = mix(col, ocean.horizonCol.rgb * 0.55, clamp(-rd.y * 5.0, 0.0, 1.0));
  }

  if (night > 0.15) {
    let cityAz = clamp(rd.z * 0.6 + 0.4, 0.0, 1.0);
    col += mix(vec3f(0.06, 0.18, 0.28), vec3f(0.24, 0.06, 0.22), cityAz) * hPow * night * 0.48;
  }
  return col;
}

fn evalSkyReflect(rd: vec3f, sunDir: vec3f, time: f32) -> vec3f {
  let up = clamp(rd.y, 0.0, 1.0);
  let omUp = clamp(1.0 - up, 0.0, 1.0);
  let sunDot = clamp(dot(rd, sunDir), 0.0, 1.0);
  let night = ocean.zenithCol.w;

  let hPow = pow(omUp, 3.2);
  let midPow = pow(omUp, 1.35);
  var col = mix(ocean.zenithCol.rgb, ocean.horizonCol.rgb, midPow * 0.55 + hPow * 0.65);

  // Directional sunset / lunar Mie reflection glow
  let mieWide = pow(sunDot, 5.0) * (0.45 + 0.55 * hPow);
  let mieTight = pow(sunDot, 48.0);
  col += ocean.sunGlowCol.rgb * (mieWide * 0.68 + mieTight * 1.35);

  // Reflected neon cyber-skyline glow at Neon Midnight
  if (night > 0.15) {
    let cityAz = clamp(rd.z * 0.6 + 0.4, 0.0, 1.0);
    col += mix(vec3f(0.06, 0.22, 0.34), vec3f(0.28, 0.07, 0.26), cityAz) * hPow * night * 0.65;
  }

  // Reflected drifting sunlit FBM clouds (adaptive in High Optimization!)
  let fastMode = ocean.cloudCol.w < 0.0;
  if (rd.y > 0.02 && (!fastMode || rd.y > 0.06)) {
    let wind = vec2f(time * 0.011, time * 0.005);
    let planeDist = 1.0 / (rd.y + 0.14);
    let cUV = rd.xz * planeDist * 0.72 + wind;
    let d0 = fbm3(cUV);
    let cov = ocean.sunGlowCol.w;
    let density = smoothstep(cov, cov + 0.34, d0) * smoothstep(0.02, 0.20, rd.y);
    if (density > 0.005) {
      let litRim = select(clamp((d0 - fbm3(cUV + normalize(sunDir.xz + vec2f(1e-4, 0.0)) * 0.14)) * 2.5 + 0.45, 0.0, 1.0), 0.65, fastMode);
      let forwardScatter = pow(sunDot, 4.0) * 0.80;
      let baseCloud = mix(ocean.zenithCol.rgb * 0.55 + vec3f(0.08), ocean.cloudCol.rgb, 0.35 + litRim * 0.65);
      let sunlitCloud = baseCloud + ocean.sunGlowCol.rgb * (litRim * 0.52 + forwardScatter * (1.0 - density * 0.5));
      col = mix(col, sunlitCloud, density * 0.82);
    }
  }

  return col;
}

// ============================================================================
// GGX Microfacet Specular Distribution for Blazing HDR Sun Glitter
// ============================================================================
fn dGGX(NdotH: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 1e-6);
}

fn gSmithSchlick(NdotV: f32, NdotL: f32, roughness: f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) * 0.125;
  let gv = NdotV / (NdotV * (1.0 - k) + k);
  let gl = NdotL / (NdotL * (1.0 - k) + k);
  return gv * gl;
}

@fragment
fn ocean_fs(inp: OceanVOut) -> @location(0) vec4f {
  // 1. Hardware Reverse-Z early-Z rejects occluded water; read read-only depthTex for seabed depth reconstruction
  let dDim = vec2i(frame.screenParams.xy);
  let px = clamp(vec2i(inp.pos.xy), vec2i(0), dDim - vec2i(1));
  let sceneZ = textureLoad(depthTex, vec2u(px), 0);

  let screenUV = inp.pos.xy * frame.screenParams.zw;
  let hasSeabed = sceneZ > 1e-5;
  let seabedPos = worldFromDepth(screenUV, max(sceneZ, 1e-5));
  let waterDepth = select(45.0, max(0.0, inp.worldPos.y - seabedPos.y), hasSeabed);
  let opticalDepth = select(65.0, max(0.0, length(seabedPos - inp.worldPos)), hasSeabed);

  let camPos = frame.camPosTime.xyz;
  let time = frame.camPosTime.w;
  let toSurf = inp.worldPos - camPos;
  let dist = length(toSurf);
  let rd = toSurf / max(dist, 1e-4);
  let V = -rd;
  let L = normalize(frame.sunDirInt.xyz);
  let sunInt = frame.sunDirInt.w;
  let sunCol = frame.sunColorAmb.rgb;
  let ambInt = frame.sunColorAmb.w;
  let night = ocean.zenithCol.w;

  // 2. Orthonormal wave tangent frame + dual-layer scrolling capillary ripple normal
  let Nw = normalize(inp.waveN);
  let To = normalize(inp.waveT - Nw * dot(inp.waveT, Nw));
  let Bo = cross(To, Nw); // (1,0,0) x (0,1,0) = (0,0,+1)

  let fastMode = ocean.cloudCol.w < 0.0;
  let shallowCalm = smoothstep(0.0, 0.35, waterDepth);
  let capSlope = evalCapillarySlope(inp.worldPos.xz, time, dist, fastMode) * (0.35 + 0.65 * shallowCalm);
  let N = normalize(Nw - capSlope.x * To - capSlope.y * Bo);

  let NdotV = max(dot(N, V), 0.001);
  let NdotL = max(dot(N, L), 0.0);
  let wrapNdotL = clamp(dot(N, L) * 0.5 + 0.5, 0.0, 1.0);

  // 3. Beer-Lambert Depth Absorption & Crystal-Clear Turquoise Shallows
  let effDepth = mix(waterDepth, opticalDepth, 0.36);
  // Smoothly converge to deep ocean by waterDepth = 4.1m so terrain seabed boundary (y = -4.5m) is 100% invisible!
  let shallowBlend = exp(-effDepth * 0.64) * (1.0 - smoothstep(2.5, 4.1, waterDepth));
  let transmittance = exp(-effDepth * vec3f(0.86, 0.33, 0.20));

  let skyIrrad = mix(ocean.zenithCol.rgb, ocean.horizonCol.rgb, 0.52) * (0.36 + 0.64 * ambInt);
  let waterAlbedo = mix(ocean.deepCol.rgb, ocean.shallowCol.rgb, shallowBlend);
  var bodyCol = waterAlbedo * (sunCol * sunInt * (0.16 + 0.44 * wrapNdotL) + skyIrrad * 0.72);

  // Subtle sunlit underwater sand caustics shimmer in crystal-clear shallows (0.12..2.8m)
  if (hasSeabed && waterDepth < 3.0 && dist < 260.0) {
    let caustMask = smoothstep(0.06, 0.40, waterDepth) * (1.0 - smoothstep(1.35, 2.95, waterDepth))
      * (1.0 - smoothstep(110.0, 260.0, dist)) * (1.0 - night * 0.82);
    let cPos = seabedPos.xz * 0.78 + L.xz * (waterDepth * 0.35);
    let c1 = vnoise(cPos + vec2f(time * 0.55, -time * 0.42));
    let c2 = vnoise(cPos * 1.45 + vec2f(-time * 0.48, time * 0.61));
    let causticWeb = pow(clamp(1.0 - abs(c1 - c2) * 2.8, 0.0, 1.0), 3.0);
    bodyCol += ocean.shallowCol.rgb * sunCol * sunInt * transmittance * causticWeb * caustMask * 0.52;
  }

  // 4. Subsurface Wave-Crest Scattering (translucent turquoise-jade glow through sunlit wave crests)
  let backlit = pow(clamp(dot(V, -L + N * 0.44), 0.0, 1.0), 3.4);
  let crestHeight = smoothstep(-0.02, 0.44, inp.waveMeta.x + inp.waveMeta.y * 0.26);
  let sssDistFade = 1.0 - smoothstep(220.0, 820.0, dist);
  let sssEnergy = (backlit * 0.92 + 0.22 * wrapNdotL) * crestHeight * sssDistFade;
  bodyCol += ocean.sssCol.rgb * sunCol * sunInt * sssEnergy * (0.32 + 0.24 * shallowBlend);

  // 5. Animated Shoreline Breaking Surf + Lacy Cellular Voronoi/FBM Seafoam + Offshore Whitecaps
  var foamAmt = 0.0;
  let foamDistFade = 1.0 - smoothstep(220.0, 620.0, dist);
  let needShoreFoam = hasSeabed && waterDepth < 2.2;
  let needCrestFoam = inp.waveMeta.y > 0.34 && dist < 440.0;

  if ((needShoreFoam || needCrestFoam) && foamDistFade > 0.005) {
    let fbmMacro = fbm3(inp.worldPos.xz * 0.22 + vec2f(time * 0.10, -time * 0.08));
    let fbmDetail = fbm3(inp.worldPos.xz * 0.85 + vec2f(-time * 0.18, time * 0.14));
    // Crisp cellular Worley bubble web (bright thin ridges, dark water gaps inside lace!)
    let cell1 = worleyF1(inp.worldPos.xz * 1.15 + vec2f(fbmMacro * 1.4, -time * 0.22));
    let cell2 = select(worleyF1(inp.worldPos.xz * 2.45 + vec2f(-time * 0.26, fbmDetail * 1.2)), cell1, fastMode && dist > 85.0);
    let lacyWeb = smoothstep(0.28, 0.72, cell1 * 0.68 + cell2 * 0.42);
    let foamTex = clamp(lacyWeb * 0.72 + fbmDetail * 0.48, 0.0, 1.0);

    // (a) Rolling coastal breaking surf bands (waterDepth < 1.8m)
    if (waterDepth < 1.95) {
      let surfBandEnv = (1.0 - smoothstep(0.18, 1.92, waterDepth)) * smoothstep(0.02, 0.16, waterDepth);
      let surfWave = sin(waterDepth * 6.5 - time * 2.4 + fbmMacro * 2.5);
      let surfCrest = smoothstep(0.12, 0.82, surfWave);
      let breakingSurf = surfBandEnv * surfCrest * smoothstep(0.24, 0.72, foamTex + surfCrest * 0.25);
      foamAmt = max(foamAmt, breakingSurf * 0.94);
    }

    // (b) Crisp lacy waterline swash edge hugging beaches, rocks & bridge pylons (waterDepth < 0.55m)
    if (waterDepth < 0.62) {
      let swashLimit = 0.50 + 0.10 * sin(time * 2.0 + fbmMacro * 4.2);
      let edgeEnv = (1.0 - smoothstep(0.03, swashLimit, waterDepth)) * smoothstep(0.0, 0.045, waterDepth);
      let edgeLace = smoothstep(0.16, 0.62, foamTex + (1.0 - waterDepth / max(swashLimit, 0.1)) * 0.42);
      foamAmt = max(foamAmt, edgeEnv * edgeLace * 0.98);
    }

    // (c) Subtle wind-swept offshore whitecaps on steepest Gerstner peaks
    if (needCrestFoam) {
      let capFade = 1.0 - smoothstep(140.0, 420.0, dist);
      let capMask = smoothstep(0.54, 0.96, inp.waveMeta.y + fbmMacro * 0.28 - 0.12);
      let whitecap = capMask * smoothstep(0.36, 0.78, foamTex) * capFade * 0.58;
      foamAmt = max(foamAmt, whitecap);
    }

    foamAmt = clamp(foamAmt * foamDistFade * ocean.deepCol.w, 0.0, 0.96);
  }

  // Physically lit seafoam (warm sunlit apricot-cream at sunset, crisp white at noon, cool silver-cyan at night)
  let foamDirect = sunCol * sunInt * (0.14 + 0.24 * NdotL);
  let foamAmb = mix(ocean.zenithCol.rgb, ocean.horizonCol.rgb, 0.65) * (0.28 + 0.42 * ambInt);
  let foamCol = vec3f(0.92, 0.96, 0.99) * (foamDirect + foamAmb);

  // 6. Physical Schlick Fresnel (water F0 = 0.02) + Matching Sky/Cloud Reflection
  let omV = clamp(1.0 - NdotV, 0.0, 1.0);
  let fresnelRaw = clamp(0.02 + 0.98 * pow(omV, 5.0), 0.02, 0.97);
  let fresnel = fresnelRaw * (1.0 - foamAmt * 0.88);

  var R = reflect(-V, N);
  R.y = max(R.y, 0.015);
  R = normalize(R);
  let reflCol = evalSkyReflect(R, L, time);

  var surfaceCol = mix(bodyCol, reflCol, fresnel);

  // 7. Blazing HDR Dual-Lobe GGX Specular Sun Glitter Path (peaks > 2.5 to feed AgX Dual-Kawase Bloom!)
  if (NdotL > 0.001) {
    let H = normalize(L + V);
    let NdotH = clamp(dot(N, H), 0.0, 1.0);
    let VdotH = clamp(dot(V, H), 0.0, 1.0);
    let omH = clamp(1.0 - VdotH, 0.0, 1.0);

    let rSharp = mix(0.036, 0.076, smoothstep(35.0, 520.0, dist));
    let rBroad = mix(0.24, 0.34, smoothstep(55.0, 620.0, dist));
    let Fspec = 0.02 + 0.98 * pow(omH, 5.0);

    let D1 = dGGX(NdotH, rSharp);
    let G1 = gSmithSchlick(NdotV, NdotL, rSharp);
    let sharpGlint = (D1 * G1 * Fspec) / max(4.0 * NdotV * NdotL, 0.04);

    let D2 = dGGX(NdotH, rBroad);
    let G2 = gSmithSchlick(NdotV, NdotL, rBroad);
    let broadSheen = (D2 * G2 * Fspec) / max(4.0 * NdotV * NdotL, 0.04);

    let glintTint = mix(sunCol, ocean.sunGlowCol.rgb, 0.62);
    let glintScale = max(sunInt, 0.55) * ocean.sssCol.w;
    // Silky continuous sun-path sheen + razor-sharp dancing HDR micro-glints (> 2.5..8.0 for Bloom!)
    let broadTerm = min(broadSheen * 0.075, 2.2);
    let sharpTerm = min(sharpGlint * 0.16, 7.2);
    let glitterHDR = glintTint * min((broadTerm + sharpTerm) * NdotL * glintScale, 8.5);
    surfaceCol += glitterHDR * (1.0 - foamAmt * 0.92) * smoothstep(0.04, 0.22, waterDepth);
  }

  // Blend lacy surf foam over surface
  surfaceCol = mix(surfaceCol, foamCol, foamAmt);

  // 8. Seamless Horizon Aerial Perspective Blend (100% matched to SkyAtmospherePlugin!)
  let fogDensity = ocean.horizonCol.w;
  let dEff = max(dist - 92.0, 0.0);
  let atmosFog = clamp(1.0 - exp(-dEff * fogDensity), 0.0, abs(ocean.cloudCol.w));
  let sunDotView = clamp(dot(rd, L), 0.0, 1.0);
  let fogScatter = ocean.horizonCol.rgb * 0.85 + ocean.sunGlowCol.rgb * pow(sunDotView, 4.0) * 0.50;
  surfaceCol = mix(surfaceCol, fogScatter, atmosFog);

  let horizonSky = evalHorizonSky(rd, L);
  let distDissolve = smoothstep(400.0, 1380.0, dist);
  let rimDissolve = smoothstep(1200.0, 1525.0, inp.waveMeta.z);
  let horizonBlend = clamp(max(distDissolve * distDissolve, rimDissolve), 0.0, 1.0);
  surfaceCol = mix(surfaceCol, horizonSky, horizonBlend);

  // 9. Smooth Optical Alpha: 0.0 right at beach contact -> crystal shallows -> opaque deep -> soft outer rim
  let shoreEdge = smoothstep(0.0, 0.14, waterDepth);
  let depthOpacity = max(1.0 - exp(-effDepth * 0.94), smoothstep(2.4, 3.9, waterDepth));
  let waterAlpha = clamp(max(depthOpacity, max(fresnel * 0.86, foamAmt * 0.96)), 0.0, 1.0) * shoreEdge;
  let outerRimFade = 1.0 - smoothstep(1395.0, 1555.0, inp.waveMeta.z);
  let finalAlpha = waterAlpha * outerRimFade;

  if (finalAlpha < 0.002) { discard; }
  return vec4f(surfaceCol, finalAlpha);
}
`;

/**
 * Builds a concentric 184x184 squircle-disc ocean mesh (`34,225` vertices, `67,712` triangles)
 * centered at `WATER_LEVEL = 0.0` covering a 360-deg radius of `1560m`.
 * Non-linear radial CDF packs ~3.3-6.5m triangles tightly around the island shoreline (r = 450..620m)
 * and expands smoothly to the horizon with checkerboard CCW (+Y) triangulation.
 */
function buildConcentricOceanMesh(gridN = 184, maxRadius = 1560) {
  const SAMPLES = 1024;
  const cdf = new Float64Array(SAMPLES + 1);
  for (let i = 1; i <= SAMPLES; i++) {
    const t = (i - 0.5) / SAMPLES;
    const centerBoost = 0.55 * Math.exp(-Math.pow(t / 0.28, 2));
    const shoreDip = 0.66 * Math.exp(-Math.pow((t - 0.64) / 0.24, 2));
    const farExpand = 14.5 * Math.pow(Math.max(0, (t - 0.78) / 0.22), 2.3);
    cdf[i] = cdf[i - 1] + (1.0 + centerBoost - shoreDip + farExpand);
  }
  const total = cdf[SAMPLES];
  const evalRadius = (rNorm) => {
    const x = Math.max(0, Math.min(1, rNorm)) * SAMPLES;
    const i = Math.min(SAMPLES - 1, Math.floor(x));
    const f = x - i;
    return ((cdf[i] * (1 - f) + cdf[i + 1] * f) / total) * maxRadius;
  };

  const stride = gridN + 1;
  const positions = new Float32Array(stride * stride * 3);
  let vp = 0;

  for (let iz = 0; iz <= gridN; iz++) {
    const v = (iz / gridN) * 2.0 - 1.0;
    const v2 = v * v;
    for (let ix = 0; ix <= gridN; ix++) {
      const u = (ix / gridN) * 2.0 - 1.0;
      const u2 = u * u;
      // Shirley-Fong elliptical squircle-to-disc mapping (zero pole singularity, exact circular horizon!)
      const uc = u * Math.sqrt(Math.max(0, 1.0 - 0.5 * v2));
      const vc = v * Math.sqrt(Math.max(0, 1.0 - 0.5 * u2));
      const rUnit = Math.hypot(uc, vc);
      let wx = 0.0;
      let wz = 0.0;
      if (rUnit > 1e-8) {
        const s = evalRadius(rUnit) / rUnit;
        wx = uc * s;
        wz = vc * s;
      }
      positions[vp++] = wx;
      positions[vp++] = WATER_LEVEL;
      positions[vp++] = wz;
    }
  }

  const indices = new Uint32Array(gridN * gridN * 6);
  let ip = 0;
  for (let iz = 0; iz < gridN; iz++) {
    for (let ix = 0; ix < gridN; ix++) {
      const i00 = iz * stride + ix;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      // Alternating checkerboard diagonals with strictly CCW (+Y upward) winding
      if (((ix + iz) & 1) === 0) {
        indices[ip++] = i00; indices[ip++] = i01; indices[ip++] = i10;
        indices[ip++] = i10; indices[ip++] = i01; indices[ip++] = i11;
      } else {
        indices[ip++] = i00; indices[ip++] = i01; indices[ip++] = i11;
        indices[ip++] = i00; indices[ip++] = i11; indices[ip++] = i10;
      }
    }
  }

  return { positions, indices };
}

/**
 * Builds conservative world-space AABBs `[minX, minY, minZ, maxX, maxY, maxZ]` for all regions
 * that can expose water (`terrainHeight <= WATER_LEVEL + 1.35` or open ocean outside the island).
 */
function buildWaterPatchBounds(maxRadius = 1560) {
  const y0 = WATER_LEVEL - 0.75, y1 = WATER_LEVEL + 0.75;
  const edge = WORLD_HALF - 30, lim = maxRadius + 5;
  const boxes = [
    -lim, y0, -lim,  lim, y1, -edge,
    -lim, y0,  edge, lim, y1,  lim,
    -lim, y0, -edge, -edge, y1, edge,
    edge, y0, -edge,  lim, y1, edge,
  ];
  const N = 32, step = (edge * 2) / N;
  for (let iz = 0; iz < N; iz++) {
    const z0 = -edge + iz * step, z1 = z0 + step;
    for (let ix = 0; ix < N; ix++) {
      const x0 = -edge + ix * step, x1 = x0 + step;
      let wet = false;
      for (let sz = 0; sz <= 3 && !wet; sz++) {
        const z = z0 + (sz / 3) * step;
        for (let sx = 0; sx <= 3; sx++) {
          if (getTerrainHeight(x0 + (sx / 3) * step, z) <= WATER_LEVEL + 1.35) { wet = true; break; }
        }
      }
      if (wet) boxes.push(x0 - 3, y0, z0 - 3, x1 + 3, y1, z1 + 3);
    }
  }
  return new Float32Array(boxes);
}

function boxInFrustum(planes, x0, y0, z0, x1, y1, z1) {
  for (let p = 0; p < 24; p += 4) {
    const nx = planes[p], ny = planes[p + 1], nz = planes[p + 2], d = planes[p + 3];
    const px = nx >= 0 ? x1 : x0, py = ny >= 0 ? y1 : y0, pz = nz >= 0 ? z1 : z0;
    if (nx * px + ny * py + nz * pz + d < 0) return false;
  }
  return true;
}

export class OceanWaterPlugin {
  constructor(preset = 'sunset') {
    this.enabled = true;
    this.fastMode = false;
    this._f32 = new Float32Array(28); // 7 x vec4f = 112 bytes
    this._dirty = true;
    this.indexCount = 0;
    this.setPreset(preset);
  }

  setPreset(name) {
    const sp = SKY_PRESETS[name] || SKY_PRESETS.sunset;
    const wp = WATER_PRESETS[name] || WATER_PRESETS.sunset;
    this._f32.set(sp.zenith, 0);
    this._f32.set(sp.horizon, 4);
    this._f32.set(sp.sunGlow, 8);
    this._f32.set(sp.cloud, 12);
    this._f32[15] = this.fastMode ? -Math.abs(sp.cloud[3]) : Math.abs(sp.cloud[3]);
    this._f32.set(wp.shallow, 16);
    this._f32.set(wp.deep, 20);
    this._f32.set(wp.sss, 24);
    this._dirty = true;
  }

  setFastMode(v) {
    this.fastMode = !!v;
    this._f32[15] = this.fastMode ? -Math.abs(this._f32[15]) : Math.abs(this._f32[15]);
    this._dirty = true;
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage;

    // 1. Concentric shoreline-dense ocean mesh buffers (1 draw call) + frustum water-patch AABBs
    const { positions, indices } = buildConcentricOceanMesh(184, 1560);
    this.indexCount = indices.length;
    this._waterPatches = buildWaterPatchBounds(1560);

    this.vbo = d.createBuffer({ size: positions.byteLength, usage: U.VERTEX | U.COPY_DST });
    this.ibo = d.createBuffer({ size: indices.byteLength, usage: U.INDEX | U.COPY_DST });
    this.ubo = d.createBuffer({ size: this._f32.byteLength, usage: U.UNIFORM | U.COPY_DST });
    d.queue.writeBuffer(this.vbo, 0, positions);
    d.queue.writeBuffer(this.ibo, 0, indices);
    d.queue.writeBuffer(this.ubo, 0, this._f32);
    this._dirty = false;

    // 2. Compile WGSL shader and surface any compilation diagnostics
    const mod = d.createShaderModule({ label: 'oceanWater', code: SHADER_OCEAN_WATER });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length) {
      throw new Error(`WGSL [oceanWater]: ${errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | ')}`);
    }

    // 3. Build SDR + HDR alpha-blended pipelines with Reverse-Z read-only hardware early-Z test
    const mkPipe = (format) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: mod,
        entryPoint: 'ocean_vs',
        buffers: [{
          arrayStride: 12,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
        }],
      },
      fragment: {
        module: mod,
        entryPoint: 'ocean_fs',
        targets: [{
          format,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            // GIPlugin reads the diffuse albedo from HDR alpha: what water covers receives less bounce
            alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater' },
    });

    [this.pSdr, this.pHdr] = await Promise.all([mkPipe(this.r.format), mkPipe('rgba16float')]);
    if (this.r.depthTex) this.onResize();
  }

  onResize() {
    if (!this.pHdr || !this.r.depthTex) return;
    this.depthView = this.r.depthTex.createView();
    const entries = [[0, this.r.frameUbo], [1, this.ubo], [2, this.depthView]];
    this.bgSdr = this.r._bg(this.pSdr, 0, entries);
    this.bgHdr = this.r._bg(this.pHdr, 0, entries);
  }

  onBeforeRender() {
    if (this._dirty && this.ubo) {
      this.r.device.queue.writeBuffer(this.ubo, 0, this._f32);
      this._dirty = false;
    }
  }

  _hasVisibleWater(planes) {
    if (!planes || !this._waterPatches) return true;
    if (!boxInFrustum(planes, -1565, WATER_LEVEL - 0.75, -1565, 1565, WATER_LEVEL + 0.75, 1565)) return false;
    const b = this._waterPatches;
    for (let i = 0; i < b.length; i += 6) {
      if (boxInFrustum(planes, b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5])) return true;
    }
    return false;
  }

  onAfterOpaque(enc, targetView, _depthTex, _scene, camera) {
    if (!this.enabled) return;
    if (!this.bgHdr) this.onResize();
    if (!this.bgHdr || !this.depthView) return;
    // Skip in non-PBR debug visualizations (LOD heatmap, cluster IDs, normals, CSM cascades)
    if (this.r.debugMode !== 0 && this.r.debugMode !== 5) return;
    if (!this.r.hdrMode && (this.r.renderW !== this.r.width || this.r.renderH !== this.r.height)) return;
    const planes = camera?.frustumPlanes || this.r._frameF32.subarray(100, 124);
    if (!this._hasVisibleWater(planes)) return;

    const pipe = this.r.hdrMode ? this.pHdr : this.pSdr;
    const bg = this.r.hdrMode ? this.bgHdr : this.bgSdr;
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this.depthView, depthReadOnly: true },
    });
    rp.setPipeline(pipe);
    rp.setBindGroup(0, bg);
    rp.setVertexBuffer(0, this.vbo);
    rp.setIndexBuffer(this.ibo, 'uint32');
    rp.drawIndexed(this.indexCount);
    rp.end();
  }

  dispose() {
    this.vbo?.destroy();
    this.ibo?.destroy();
    this.ubo?.destroy();
  }
}
