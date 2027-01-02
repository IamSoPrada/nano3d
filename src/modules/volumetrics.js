/**
 * Nano3D Module: Quarter-Resolution Volumetric Fog, CSM Sun Shafts, Analytic Lamp Halos & 3D Clouds (`@iamsopradayou/nano3d/volumetrics`).
 *
 * - One-shot 96^3 tileable 3D Worley-FBM volume texture baked on GPU at `init()`.
 * - Quarter-resolution (`[renderW >> 2, renderH >> 2]`) ray-marched compute pass (`vol_cs`):
 *   - 16-step exponential height fog with 3-cascade CSM sun-shaft visibility (`frame.csmViewProj`),
 *     dual-lobe Henyey-Greenstein Mie phase, and directional player headlight scattering.
 *   - Closed-form Cauchy-Lorentz analytic airlight halos for nearby streetlamps & spotlights (0 ray steps).
 *   - 24-step + 3-sun-tap volumetric 3D cloud deck (`420-980 m`) on sky rays (`z == 0`), with powder-sugar
 *     silver linings and frame-jittered IGN offsets temporally denoised by `TAAPlugin`.
 * - Depth-aware bilateral 2x2 upsample & premultiplied hardware composite (`col * T + inscatter`, `alpha * T`)
 *   applied before OIT transparency/particles and before TAA (`replacesCoreFog = true`).
 */

const SHADER_VOL_NOISE = /* wgsl */ `
@group(0) @binding(0) var outNoise: texture_storage_3d<rgba8unorm, write>;

fn hash33(p: vec3f) -> vec3f {
  var q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yxz + 33.33);
  return fract((q.xxy + q.yxx) * q.zyx);
}

fn wrapCell(p: vec3f, n: f32) -> vec3f {
  return p - floor(p / n) * n;
}

fn worley3(p: vec3f, n: f32) -> f32 {
  let q = p * n;
  let i = floor(q);
  let f = fract(q);
  var m = 1.0;
  for (var x = -1.0; x < 2.0; x += 1.0) {
    for (var y = -1.0; y < 2.0; y += 1.0) {
      for (var z = -1.0; z < 2.0; z += 1.0) {
        let c = vec3f(x, y, z);
        let d = c + hash33(wrapCell(i + c, n) + 3.0) - f;
        m = min(m, dot(d, d));
      }
    }
  }
  return 1.0 - sqrt(m);
}

fn valNoise3(p: vec3f, n: f32) -> f32 {
  let q = p * n;
  let i = floor(q);
  let f = fract(q);
  let u = f * f * (3.0 - 2.0 * f);
  var r = 0.0;
  for (var k = 0; k < 8; k++) {
    let c = vec3f(f32(k & 1), f32((k >> 1) & 1), f32(k >> 2));
    let w = mix(vec3f(1.0) - u, u, c);
    r += hash33(wrapCell(i + c, n) + 11.0).x * w.x * w.y * w.z;
  }
  return r;
}

@compute @workgroup_size(4, 4, 4)
fn noise_cs(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid >= vec3u(96u))) { return; }
  let p = (vec3f(gid) + 0.5) / 96.0;
  let v = valNoise3(p, 4.0) * 0.5 + valNoise3(p, 8.0) * 0.3 + valNoise3(p, 16.0) * 0.2;
  let w = worley3(p, 4.0) * 0.6 + worley3(p, 8.0) * 0.27 + worley3(p, 16.0) * 0.13;
  let w2 = worley3(p, 8.0) * 0.55 + worley3(p, 16.0) * 0.3 + worley3(p, 32.0) * 0.15;
  textureStore(outNoise, gid, vec4f(clamp(w * 0.72 + v * 0.42, 0.0, 1.0), w2, v, 1.0));
}
`;

const SHADER_VOL_MARCH = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct VolParams {
  dims: vec4f,       // x=rw, y=rh, z=volW, w=volH
  fogCfg: vec4f,     // x=fogDensity, y=fogBaseY, z=fogHeightFalloff, w=sunShaftStrength
  cloudCfg: vec4f,   // x=cloudCoverage, y=cloudBottom, z=cloudTop, w=minFogTransmittance
  stepCfg: vec4f,    // x=fogSteps, y=cloudSteps, z=cloudShadowSteps, w=frameIdx
  skyZenith: vec4f,  // rgb, w=haloStrength
  skyHorizon: vec4f, // rgb, w=headlightStrength
  headPose: vec4f,   // xyz=carPos, w=carYaw
  cnts: vec4u,       // x=haloCount, y=0, z=0, w=0
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> vol: VolParams;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var<storage, read> haloLights: array<vec4f>;
@group(0) @binding(4) var shadowTex: texture_depth_2d_array;
@group(0) @binding(5) var shadowSamp: sampler_comparison;
@group(0) @binding(6) var noise3D: texture_3d<f32>;
@group(0) @binding(7) var repSamp: sampler;
@group(0) @binding(8) var outVol: texture_storage_2d<rgba16float, write>;

fn unproj(uv: vec2f, z: f32) -> vec4f {
  return frame.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
}

fn worldFromDepth(uv: vec2f, z: f32) -> vec3f {
  let ndcX = uv.x * 2.0 - 1.0;
  let ndcY = 1.0 - uv.y * 2.0;
  let xyz = frame.invViewProj[0].xyz * ndcX + frame.invViewProj[1].xyz * ndcY + frame.invViewProj[2].xyz * z + frame.invViewProj[3].xyz;
  let w = frame.invViewProj[2].w * z + frame.invViewProj[3].w;
  return xyz / max(abs(w), 1e-6);
}

fn camRayDir(uv: vec2f) -> vec3f {
  return normalize(worldFromDepth(uv, 0.5) - frame.camPosTime.xyz);
}

fn ignNoise(p: vec2f, frameIdx: f32) -> f32 {
  let q = p + 5.588238 * f32(u32(frameIdx) & 63u);
  return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715))));
}

fn hgPhase(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (12.56637 * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5));
}

fn spotDownFactor(v: vec3f) -> f32 {
  return smoothstep(0.30, 0.86, normalize(v).y);
}

fn evalHeadlightBeam(p: vec3f) -> vec3f {
  if (vol.skyHorizon.w <= 0.01) { return vec3f(0.0); }
  let dWorld = p - vol.headPose.xyz;
  let sy = sin(vol.headPose.w);
  let cy = cos(vol.headPose.w);
  let localP = vec3f(dWorld.x * cy - dWorld.z * sy, dWorld.y, dWorld.x * sy + dWorld.z * cy);
  var e = 0.0;
  for (var s = -1.0; s < 2.0; s += 2.0) {
    let d = localP - vec3f(s * 0.68, 0.72, 2.0);
    if (d.z <= 0.05) { continue; }
    let r2 = dot(d, d);
    let dir = d / sqrt(r2 + 1e-4);
    let h = dir.x / max(dir.z, 0.01);
    let v = dir.y / max(dir.z, 0.01) + 0.045;
    let beam = exp(-h * h * 9.0) * (exp(-v * v * 260.0) + 0.16 * exp(-v * v * 24.0));
    e += (beam / (r2 * 0.12 + 2.0)) * smoothstep(110.0, 52.0, sqrt(r2));
  }
  return vec3f(1.0, 0.95, 0.86) * (e * vol.skyHorizon.w * 0.10);
}

fn sampleSunVisibility(p: vec3f, viewDepth: f32) -> f32 {
  if (frame.csmSplits.w < 1.5 || viewDepth > frame.csmSplits.z * 0.97) {
    return 1.0;
  }
  let layer = select(select(2, 1, viewDepth < frame.csmSplits.y), 0, viewDepth < frame.csmSplits.x);
  let q = frame.csmViewProj[layer] * vec4f(p, 1.0);
  let uv = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || q.z < 0.0 || q.z > 1.0) {
    return 1.0;
  }
  return textureSampleCompareLevel(shadowTex, shadowSamp, uv, layer, q.z - 0.0012);
}

fn evalCloudDensity(p: vec3f, fine: bool) -> f32 {
  let h0 = vol.cloudCfg.y;
  let h1 = vol.cloudCfg.z;
  let h = (p.y - h0) / max(h1 - h0, 1.0);
  if (h <= 0.0 || h >= 1.0) { return 0.0; }
  let wind = vec3f(frame.camPosTime.w * 4.0, 0.0, frame.camPosTime.w * 1.5);
  let q = p + wind;
  let b = textureSampleLevel(noise3D, repSamp, q * vec3f(0.00036, 0.00052, 0.00036), 0.0);
  let w = textureSampleLevel(noise3D, repSamp, vec3f(q.xz * 0.000085, 0.37).xzy, 0.0).x;
  let cov = clamp(vol.cloudCfg.x + (w - 0.5) * 0.9, 0.0, 1.0);
  let prof = smoothstep(0.0, 0.12, h) * smoothstep(1.0, 0.35, h);
  var d = clamp((b.x * 0.75 + b.y * 0.25) * prof - (1.0 - cov), 0.0, 1.0) / max(cov, 0.05);
  if (fine && d > 0.0) {
    let e = textureSampleLevel(noise3D, repSamp, q * 0.0027, 0.0).y;
    d = clamp(d - (1.0 - e) * 0.20, 0.0, 1.0);
  }
  return d;
}

@compute @workgroup_size(8, 8)
fn vol_cs(@builtin(global_invocation_id) gid: vec3u) {
  let vDim = vec2u(vol.dims.zw);
  if (gid.x >= vDim.x || gid.y >= vDim.y) { return; }

  let rDim = vec2u(vol.dims.xy);
  let fp = min(gid.xy * 4u + vec2u(2u), rDim - vec2u(1u));
  let uv = (vec2f(fp) + 0.5) / vol.dims.xy;
  let z = textureLoad(depthTex, fp, 0);

  let ro = frame.camPosTime.xyz;
  let rd = camRayDir(uv);
  let sunDir = normalize(frame.sunDirInt.xyz);
  let sunRad = frame.sunColorAmb.rgb * frame.sunDirInt.w;
  let jit = ignNoise(vec2f(gid.xy), vol.stepCfg.w);

  var dist = 1400.0;
  if (z > 0.0) {
    dist = length(worldFromDepth(uv, z) - ro);
  }

  var cloudL = vec3f(0.0);
  var cloudT = 1.0;
  let mu = dot(rd, sunDir);

  // 1. Volumetric 3D Cloud Deck (420-980 m, 24 march steps + 3 sun-shadow taps on sky pixels)
  let h0 = vol.cloudCfg.y;
  let h1 = vol.cloudCfg.z;
  let nCloud = vol.stepCfg.y;
  let nShadow = i32(vol.stepCfg.z);
  if (z <= 0.0 && rd.y > 0.012 && vol.cloudCfg.x > 0.01 && nCloud >= 1.0) {
    let t0 = max(0.0, (h0 - ro.y) / rd.y);
    let t1 = min(max(t0 + 1.0, (h1 - ro.y) / rd.y), t0 + 5200.0);
    let st = (t1 - t0) / nCloud;
    let ph = mix(hgPhase(mu, 0.78), hgPhase(mu, -0.20), 0.45) * 3.2 + 0.05;
    let amb = vol.skyZenith.rgb * 0.55 + vol.skyHorizon.rgb * 0.32 + vec3f(0.01);
    var cl = vec3f(0.0);
    var ct = 1.0;
    var td = 0.0;
    var tw = 0.0;

    for (var i = 0.0; i < 40.0; i += 1.0) {
      if (i >= nCloud) { break; }
      let t = t0 + (i + jit) * st;
      let p = ro + rd * t;
      let d = evalCloudDensity(p, true);
      if (d > 0.0) {
        var od = 0.0;
        for (var k = 0; k < 5; k++) {
          if (k >= nShadow) { break; }
          let fk = f32(k);
          od += evalCloudDensity(p + sunDir * (16.0 + 38.0 * fk * (1.0 + 0.35 * fk)), k < 1) * (34.0 + 26.0 * fk);
        }
        let ext = d * 0.030;
        let sh = exp(-od * 0.030) * 0.85 + exp(-od * 0.006) * 0.17;
        let pw = 1.0 - exp(-od * 0.05 - d * 2.5);
        let hFrac = clamp((p.y - h0) / max(h1 - h0, 1.0), 0.0, 1.0);
        let scatter = sunRad * sh * ph * mix(1.0, pw, 0.5) * 2.1 + amb * (0.35 + 0.75 * hFrac);
        let a = 1.0 - exp(-ext * st);
        cl += ct * a * scatter;
        td += ct * a * t;
        tw += ct * a;
        ct *= 1.0 - a;
        if (ct < 0.015) { break; }
      }
    }
    let farFade = exp(-max(td / max(tw, 1e-4) - 1200.0, 0.0) * 0.00016) * smoothstep(0.012, 0.075, rd.y);
    cloudL = cl * farFade;
    cloudT = mix(1.0, ct, farFade);
  }

  // 2. Exponential Height Fog + CSM Shadowed Sun Shafts (16 steps) + Headlight Scatter
  let fogDens0 = vol.fogCfg.x;
  var fogL = vec3f(0.0);
  var fogT = 1.0;
  let nFog = vol.stepCfg.x;
  let camFwd = camRayDir(vec2f(0.5, 0.5));

  if (fogDens0 > 1e-5 && nFog >= 1.0) {
    let mt = min(dist, 260.0);
    let invNFog = 1.0 / nFog;
    let ph = hgPhase(mu, 0.72) * 0.90 + hgPhase(mu, 0.15) * 0.35;
    let ambFog = (vol.skyHorizon.rgb * 0.34 + vol.skyZenith.rgb * 0.22) * frame.sunColorAmb.w;
    let sunScat = sunRad * (ph * vol.fogCfg.w);
    let doShafts = vol.fogCfg.w > 0.001 && frame.sunDirInt.w > 0.01;
    let doHead = vol.skyHorizon.w > 0.01;
    var pt = 0.0;
    for (var i = 0.0; i < 32.0; i += 1.0) {
      if (i >= nFog) { break; }
      let u1 = (i + jit) * invNFog;
      let u2 = (i + 1.0) * invNFog;
      let t = mt * u1 * sqrt(u1);
      let t2 = mt * u2 * sqrt(u2);
      let segDt = t2 - pt;
      pt = t2;
      let p = ro + rd * t;
      let hFall = exp(-max(p.y - vol.fogCfg.y, 0.0) * vol.fogCfg.z);
      let nSample = textureSampleLevel(noise3D, repSamp, (p + vec3f(frame.camPosTime.w, 0.0, 0.0)) * vec3f(0.011, 0.020, 0.011), 0.0).x;
      let dens = fogDens0 * hFall * (0.65 + 0.70 * nSample);
      let a = 1.0 - exp(-dens * segDt);
      var sTerm = ambFog;
      if (doShafts) {
        let vDepth = dot(p - ro, camFwd);
        sTerm += sunScat * sampleSunVisibility(p, vDepth);
      }
      if (doHead) { sTerm += evalHeadlightBeam(p); }
      fogL += fogT * a * sTerm;
      fogT *= 1.0 - a;
      if (fogT < vol.cloudCfg.w * 0.85) { break; }
    }
    // Preserve distant skyline silhouettes (e.g. Vista overview) so far contrast never washes out
    let minT = vol.cloudCfg.w;
    if (fogT < minT) {
      let scale = (1.0 - minT) / max(1.0 - fogT, 1e-4);
      fogL *= scale;
      fogT = minT;
    }
  }

  // 3. Closed-Form Analytic Streetlamp & Spotlight Airlight Halos (0 ray steps!)
  let haloCnt = vol.cnts.x;
  let haloK = vol.skyZenith.w * fogDens0;
  if (haloCnt > 0u && haloK > 1e-6) {
    let e = min(dist, 260.0);
    for (var i = 0u; i < haloCnt; i++) {
      let pCone = haloLights[i * 2u];
      let lRad = haloLights[i * 2u + 1u];
      let q = pCone.xyz - ro;
      let b = dot(q, rd);
      let c = max(dot(q, q) - b * b, 0.025);
      let h = sqrt(c);
      let integral = (atan((e - b) / h) - atan(-b / h)) / h;
      if (integral > 0.0) {
        let tc = clamp(b, 0.0, e);
        let pc = ro + rd * tc;
        var cone = 1.0;
        if (pCone.w > 0.5) {
          cone = 0.10 + 0.90 * spotDownFactor(pCone.xyz - pc + vec3f(0.0, 0.35, 0.0));
        }
        fogL += lRad.rgb * (integral * cone * haloK * 0.055 * exp(-length(q) * fogDens0 * 0.85));
      }
    }
  }

  textureStore(outVol, gid.xy, vec4f(cloudL * fogT + fogL, clamp(cloudT * fogT, 0.0, 1.0)));
}
`;

const SHADER_VOL_UPSAMPLE = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct VolParams {
  dims: vec4f,       // x=rw, y=rh, z=volW, w=volH
  fogCfg: vec4f,
  cloudCfg: vec4f,
  stepCfg: vec4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  headPose: vec4f,
  cnts: vec4u,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> vol: VolParams;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var volTex: texture_2d<f32>;

struct VOut {
  @builtin(position) pos: vec4f,
}

@vertex
fn vol_vs(@builtin(vertex_index) vi: u32) -> VOut {
  let xy = vec2f(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1));
  return VOut(vec4f(xy, 0.0, 1.0));
}

fn loadDepthClamped(ip: vec2i) -> f32 {
  let rMax = vec2i(vol.dims.xy) - vec2i(1);
  return textureLoad(depthTex, clamp(ip, vec2i(0), rMax), 0);
}

fn linearDepthAtCenter(z: f32) -> f32 {
  return 1.0 / max(frame.invViewProj[2].w * max(z, 1e-6) + frame.invViewProj[3].w, 1e-7);
}

@fragment
fn vol_up_fs(inp: VOut) -> @location(0) vec4f {
  let ip = vec2i(inp.pos.xy);
  let z = loadDepthClamped(ip);
  let w0 = linearDepthAtCenter(z);

  let vMax = vec2i(vol.dims.zw) - vec2i(1);
  let coord = (inp.pos.xy - vec2f(2.0)) * 0.25;
  let base = vec2i(floor(coord));
  let frac = fract(coord);

  var accum = H4(0.0);
  var wSum = H(1e-4);
  for (var dy = 0; dy < 2; dy++) {
    for (var dx = 0; dx < 2; dx++) {
      let q = clamp(base + vec2i(dx, dy), vec2i(0), vMax);
      let zq = loadDepthClamped(q * 4 + vec2i(2));
      let wq = linearDepthAtCenter(zq);
      let bil = mix(1.0 - frac.x, frac.x, f32(dx)) * mix(1.0 - frac.y, frac.y, f32(dy)) + 0.001;
      let sameSky = select(0.0004, 1.0, (z <= 0.0) == (zq <= 0.0));
      let w = H((bil * sameSky) / (0.02 + abs(w0 - wq) / max(w0, 0.1)));
      accum += H4(textureLoad(volTex, q, 0)) * w;
      wSum += w;
    }
  }
  let vl = accum / wSum;
  // Premultiplied blend: dst.rgb = dst.rgb * vl.a + vl.rgb; dst.a = dst.a * vl.a
  return vec4f(vec3f(max(vl.rgb, H3(0.0))), f32(clamp(H(1.0) - vl.a, H(0.0), H(1.0))));
}
`;

export class VolumetricsPlugin {
  constructor(opts = {}) {
    this.enabled = opts.enabled !== false;
    this.requiresHDR = true;
    this.replacesCoreFog = true;

    this.fogDensity = opts.fogDensity ?? 0.0020;
    this.fogBaseY = opts.fogBaseY ?? 2.0;
    this.fogHeightFalloff = opts.fogHeightFalloff ?? 0.065;
    this.sunShaftStrength = opts.sunShaftStrength ?? 1.55;
    this.minFogTransmittance = opts.minFogTransmittance ?? 0.36;

    this.cloudCoverage = opts.cloudCoverage ?? 0.44;
    this.cloudBottom = opts.cloudBottom ?? 420.0;
    this.cloudTop = opts.cloudTop ?? 980.0;

    this.fogSteps = opts.fogSteps ?? 16;
    this.cloudSteps = opts.cloudSteps ?? 24;
    this.cloudShadowSteps = opts.cloudShadowSteps ?? 3;

    this.haloStrength = opts.haloStrength ?? 1.0;
    this.maxHaloLights = Math.max(4, Math.min(128, opts.maxHaloLights ?? 32)) | 0;
    this.activeHaloLights = this.maxHaloLights;

    this.headlightStrength = opts.headlightStrength ?? 0.0;
    this.headlightPos = new Float32Array([0, -100, 0]);
    this.headlightYaw = 0.0;

    this.skyZenith = new Float32Array(opts.skyZenith || [0.14, 0.24, 0.52]);
    this.skyHorizon = new Float32Array(opts.skyHorizon || [1.05, 0.56, 0.30]);

    this.noiseTex = null;
    this.volTex = null;
    this.haloData = new Float32Array(this.maxHaloLights * 8);

    this._frameIdx = 0;
    this._uboBuf = new ArrayBuffer(128);
    this._uboF32 = new Float32Array(this._uboBuf);
    this._uboU32 = new Uint32Array(this._uboBuf);
    this._candIdx = [];
    this._candDist2 = [];
    this._marchBg = null;
    this._upBg = null;
  }

  setSkyColors(zenith, horizon) {
    if (zenith) this.skyZenith.set(zenith.subarray ? zenith.subarray(0, 3) : zenith.slice(0, 3));
    if (horizon) this.skyHorizon.set(horizon.subarray ? horizon.subarray(0, 3) : horizon.slice(0, 3));
  }

  setHeadlightPose(x, y, z, yaw, strength) {
    this.headlightPos[0] = x;
    this.headlightPos[1] = y;
    this.headlightPos[2] = z;
    this.headlightYaw = yaw;
    if (strength !== undefined) this.headlightStrength = strength;
  }

  setFastMode(fast) {
    // Budget 16 fog + 24+3 cloud steps in balanced (`fast = true`), richer 24 fog + 36+4 in ultra (`fast = false`)
    this.fogSteps = fast ? 16 : 24;
    this.cloudSteps = fast ? 24 : 36;
    this.cloudShadowSteps = fast ? 3 : 4;
  }

  packHaloLights(lights, camPos) {
    if (!lights?.length || !camPos) return 0;
    const cx = camPos[0], cy = camPos[1], cz = camPos[2];
    const cands = this._candIdx;
    const dists = this._candDist2;
    cands.length = 0;
    dists.length = 0;

    for (let i = 0; i < lights.length; i++) {
      const l = lights[i];
      if (!l || !(l.intensity > 40) || !(l.radius >= 24)) continue;
      // Only downward streetlamps and tall beacons produce atmospheric airlight halos
      const isDownLamp = l.dir && l.dir[1] < -0.7 && (l.outerCos ?? -1) > 0.1;
      if (!isDownLamp && l.intensity < 180) continue;
      const dx = l.position[0] - cx, dy = l.position[1] - cy, dz = l.position[2] - cz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > 265 * 265) continue;
      cands.push(i);
      dists.push(d2);
    }

    if (cands.length === 0) return 0;
    const cap = Math.min(cands.length, this.maxHaloLights, this.activeHaloLights ?? this.maxHaloLights);
    // Partial selection sort for top `cap` nearest lamps (zero array allocations per frame!)
    for (let k = 0; k < cap; k++) {
      let best = k;
      let bestD = dists[k];
      for (let j = k + 1; j < cands.length; j++) {
        if (dists[j] < bestD) {
          bestD = dists[j];
          best = j;
        }
      }
      if (best !== k) {
        const ti = cands[k]; cands[k] = cands[best]; cands[best] = ti;
        const td = dists[k]; dists[k] = dists[best]; dists[best] = td;
      }
      const l = lights[cands[k]];
      const o = k * 8;
      const isDown = l.dir && l.dir[1] < -0.7 && (l.outerCos ?? -1) > 0.1 ? 1.0 : 0.0;
      this.haloData[o] = l.position[0];
      this.haloData[o + 1] = l.position[1];
      this.haloData[o + 2] = l.position[2];
      this.haloData[o + 3] = isDown;
      this.haloData[o + 4] = l.color[0] * l.intensity;
      this.haloData[o + 5] = l.color[1] * l.intensity;
      this.haloData[o + 6] = l.color[2] * l.intensity;
      this.haloData[o + 7] = 1.0;
    }
    return cap;
  }

  async init(engine) {
    this.engine = engine;
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage, T = GPUTextureUsage;

    this.volUbo = d.createBuffer({ size: 128, usage: U.UNIFORM | U.COPY_DST });
    this.haloBuf = d.createBuffer({ size: this.maxHaloLights * 32, usage: U.STORAGE | U.COPY_DST });
    this.repSamp = d.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    });

    this.noiseTex = d.createTexture({
      size: [96, 96, 96],
      dimension: '3d',
      format: 'rgba8unorm',
      usage: T.STORAGE_BINDING | T.TEXTURE_BINDING,
    });
    this._noiseView = this.noiseTex.createView({ dimension: '3d' });

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };

    const [mNoise, mMarch, mUp] = await Promise.all([
      mkMod('volNoise', SHADER_VOL_NOISE),
      mkMod('volMarch', SHADER_VOL_MARCH),
      mkMod('volUpsample', this.r.f16Header() + SHADER_VOL_UPSAMPLE),
    ]);

    [this.pNoise, this.pMarch, this.pUp] = await Promise.all([
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mNoise, entryPoint: 'noise_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mMarch, entryPoint: 'vol_cs' } }),
      d.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mUp, entryPoint: 'vol_vs' },
        fragment: {
          module: mUp,
          entryPoint: 'vol_up_fs',
          targets: [{
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
      }),
    ]);

    // Bake 96^3 tileable 3D Worley-FBM noise volume once at init
    const enc = d.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pNoise);
    cp.setBindGroup(0, this.r._bg(this.pNoise, 0, [[0, this._noiseView]]));
    cp.dispatchWorkgroups(24, 24, 24);
    cp.end();
    d.queue.submit([enc.finish()]);

    if (this.r.allocW && this.r.allocH) {
      this.onResize(this.r.allocW, this.r.allocH);
    }
  }

  onShadowRebuilt() {
    this._marchBg = null;
  }

  onResize(allocW, allocH) {
    this.volTex?.destroy();
    const maxVolW = Math.max(2, allocW >> 2);
    const maxVolH = Math.max(2, allocH >> 2);
    this.volTex = this.r.device.createTexture({
      size: [maxVolW, maxVolH],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this._volView = this.volTex.createView();
    this._marchBg = null;
    this._upBg = null;
  }

  _getMarchBg() {
    const r = this.r;
    if (this._marchBg && this._lastDepth === r.depthTex && this._lastShadow === r.shadowTex) {
      return this._marchBg;
    }
    this._lastDepth = r.depthTex;
    this._lastShadow = r.shadowTex;
    this._marchBg = r._bg(this.pMarch, 0, [
      [0, r.frameUbo],
      [1, this.volUbo],
      [2, r.depthTex.createView()],
      [3, this.haloBuf],
      [4, r.shadowTex.createView({ dimension: '2d-array' })],
      [5, r.shadowSampler],
      [6, this._noiseView],
      [7, this.repSamp],
      [8, this._volView],
    ]);
    return this._marchBg;
  }

  _getUpBg() {
    const r = this.r;
    if (this._upBg && this._lastUpDepth === r.depthTex) {
      return this._upBg;
    }
    this._lastUpDepth = r.depthTex;
    this._upBg = r._bg(this.pUp, 0, [
      [0, r.frameUbo],
      [1, this.volUbo],
      [2, r.depthTex.createView()],
      [3, this._volView],
    ]);
    return this._upBg;
  }

  onBeforeBlend(enc, _targetView, _depthTex, _scene, camera) {
    this._draw = false;
    const r = this.r;
    if (!this.enabled || !this.volTex || !r.hdrMode) return;
    if (r.debugMode !== 0) return;

    this._frameIdx = (this._frameIdx + 1) >>> 0;
    const rw = r.renderW || 2, rh = r.renderH || 2;
    const volW = Math.max(2, rw >> 2), volH = Math.max(2, rh >> 2);
    const q = r.device.queue;

    const haloCnt = this.haloStrength > 0.001 ? this.packHaloLights(r.lights, camera.position) : 0;
    if (haloCnt > 0) {
      q.writeBuffer(this.haloBuf, 0, this.haloData, 0, haloCnt * 8);
    }

    const f = this._uboF32, u = this._uboU32;
    f[0] = rw; f[1] = rh; f[2] = volW; f[3] = volH;
    f[4] = this.fogDensity; f[5] = this.fogBaseY; f[6] = this.fogHeightFalloff; f[7] = this.sunShaftStrength;
    f[8] = this.cloudCoverage; f[9] = this.cloudBottom; f[10] = this.cloudTop; f[11] = this.minFogTransmittance;
    f[12] = this.fogSteps; f[13] = this.cloudSteps; f[14] = this.cloudShadowSteps; f[15] = this._frameIdx;
    f[16] = this.skyZenith[0]; f[17] = this.skyZenith[1]; f[18] = this.skyZenith[2]; f[19] = this.haloStrength;
    f[20] = this.skyHorizon[0]; f[21] = this.skyHorizon[1]; f[22] = this.skyHorizon[2]; f[23] = this.headlightStrength;
    f[24] = this.headlightPos[0]; f[25] = this.headlightPos[1]; f[26] = this.headlightPos[2]; f[27] = this.headlightYaw;
    u[28] = haloCnt; u[29] = 0; u[30] = 0; u[31] = 0;
    q.writeBuffer(this.volUbo, 0, this._uboBuf);

    // 1. Quarter-resolution volumetric fog + sun shafts + lamp halos + 3D clouds
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pMarch);
    cp.setBindGroup(0, this._getMarchBg());
    cp.dispatchWorkgroups(Math.ceil(volW / 8), Math.ceil(volH / 8), 1);
    cp.end();
    this._draw = true;
  }

  onAfterOpaque(enc, targetView) {
    if (!this._draw) return;
    const rw = this.r.renderW || 2, rh = this.r.renderH || 2;
    // 2. Depth-aware bilateral upsample & premultiplied composite onto HDR target before transparency & TAA
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this.r.depthView, depthReadOnly: true },
    });
    rp.setViewport(0, 0, rw, rh, 0, 1);
    rp.setScissorRect(0, 0, rw, rh);
    rp.setPipeline(this.pUp);
    rp.setBindGroup(0, this._getUpBg());
    rp.draw(3);
    rp.end();
  }

  dispose() {
    this.noiseTex?.destroy();
    this.volTex?.destroy();
    this.volUbo?.destroy();
    this.haloBuf?.destroy();
  }
}
