/**
 * Nano3D Module: Real-Time Screen-Space Visibility-Bitmask Multi-Bounce Global Illumination (GIPlugin).
 *
 * Implements Therrien & Lehtinen Visibility-Bitmask SSGI + Temporal Multi-Bounce Radiance Feedback
 * + Edge-Preserving 2-Pass À-Trous Spatial Denoiser — 0 KB WASM, 0 extra G-Buffers!
 * - Real colored light bounce from glowing HDR crystals, plasma particles, OIT energy shields, & sunlit walls.
 * - Uses 32-bit hemisphere horizon bitmask per slice (eliminates double-counting & haloing!).
 * - Supports live `dbg == 5` ("GI Only") debug mode via single-pass `one / src-alpha` blend trick.
 */

const SHADER_GI_TRACE = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct GIParams {
  cfg: vec4f,      // x=radiusWorld, y=intensity, z=multiBounce, w=temporalAlpha
  extra: vec4f,    // x=frameIdx, y=enabled, z=maxBounceLum, w=fastMode
  dims: vec4f,     // x=giW, y=giH, z=prevGiW, w=prevGiH
  prevVP: mat4x4f, // unjittered previous viewProj (immune to TAA Halton jitter)
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> gi: GIParams;
@group(0) @binding(2) var hdrTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@group(0) @binding(4) var prevGiTex: texture_2d<f32>;
@group(0) @binding(5) var linSamp: sampler;
@group(0) @binding(6) var outGi: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var envCube: texture_cube_array<f32>;
@group(0) @binding(8) var envSampler: sampler;
@group(0) @binding(9) var<uniform> envP: array<vec4f, 108>;

fn worldFromDepth(uv: vec2f, z: f32) -> vec3f {
  let ndcX = uv.x * 2.0 - 1.0;
  let ndcY = 1.0 - uv.y * 2.0;
  let xyz = frame.invViewProj[0].xyz * ndcX + frame.invViewProj[1].xyz * ndcY + frame.invViewProj[2].xyz * z + frame.invViewProj[3].xyz;
  let w = frame.invViewProj[2].w * z + frame.invViewProj[3].w;
  return xyz / max(abs(w), 1e-6);
}

fn loadZ(p: vec2i, dim: vec2i) -> f32 {
  return textureLoad(depthTex, vec2u(clamp(p, vec2i(0), dim - vec2i(1))), 0);
}

fn reconstructNormal(fullP: vec2i, dDim: vec2i, uvC: vec2f, posC: vec3f, zC: f32) -> vec3f {
  let inv = 1.0 / vec2f(dDim);
  let zL = loadZ(fullP - vec2i(1, 0), dDim);
  let zR = loadZ(fullP + vec2i(1, 0), dDim);
  let zU = loadZ(fullP - vec2i(0, 1), dDim);
  let zD = loadZ(fullP + vec2i(0, 1), dDim);
  let useL = abs(zL - zC) < abs(zR - zC);
  let useU = abs(zU - zC) < abs(zD - zC);
  let pX0 = worldFromDepth(uvC + vec2f(select(inv.x, -inv.x, useL), 0.0), select(zR, zL, useL));
  let pY0 = worldFromDepth(uvC + vec2f(0.0, select(inv.y, -inv.y, useU)), select(zD, zU, useU));
  let pX = select(pX0 - posC, posC - pX0, useL);
  let pY = select(pY0 - posC, posC - pY0, useU);
  let dScale = f32(dDim.y);
  let cr = cross(pY * dScale, pX * dScale);
  let len = length(cr);
  return select(vec3f(0.0, 1.0, 0.0), cr / len, len > 1e-6);
}

fn bitRangeMask(b0: u32, b1: u32) -> u32 {
  let lo = min(b0, 31u);
  let hi = min(b1, 31u);
  if (hi < lo) { return 0u; }
  let cnt = hi - lo + 1u;
  if (cnt >= 32u) { return 0xffffffffu; }
  return ((1u << cnt) - 1u) << lo;
}

fn toVpUv(uv: vec2f, actDim: vec2f, texDim: vec2f) -> vec2f {
  return clamp(uv * (actDim / texDim), vec2f(0.5) / texDim, (actDim - 0.5) / texDim);
}

@compute @workgroup_size(8, 8)
fn gi_trace_cs(@builtin(global_invocation_id) gid: vec3u) {
  let outDim = vec2u(gi.dims.xy);
  if (gid.x >= outDim.x || gid.y >= outDim.y) { return; }
  if (gi.extra.y < 0.5) {
    textureStore(outGi, vec2u(gid.xy), vec4f(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let fastMode = gi.extra.w > 0.5;
  let dDim = vec2i(frame.screenParams.xy);
  let scaleStep = select(2, 4, fastMode);
  let fullP = clamp(vec2i(gid.xy) * scaleStep + vec2i(scaleStep >> 1), vec2i(0), dDim - vec2i(1));
  let zC = loadZ(fullP, dDim);
  if (zC <= 1e-5) {
    textureStore(outGi, vec2u(gid.xy), vec4f(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let invFull = 1.0 / vec2f(dDim);
  let uvC = (vec2f(fullP) + 0.5) * invFull;
  let posC = worldFromDepth(uvC, zC);
  let camVec = frame.camPosTime.xyz - posC;
  let camDist = length(camVec);
  let V = camVec / max(camDist, 1e-4);
  let N = reconstructNormal(fullP, dDim, uvC, posC, zC);

  // Spatio-temporal interleaved gradient noise rotates 4 horizon slices cleanly every frame!
  let fMod = gi.extra.x % 16.0;
  let jitterPx = vec2f(gid.xy) + vec2f(fMod * 5.588238, fMod * 7.13191);
  let ign = fract(52.9829189 * fract(dot(jitterPx, vec2f(0.06711056, 0.00583715))));
  let baseAngle = ign * 3.14159265;
  let stepJitter = fract(ign * 17.31);

  let radiusW = gi.cfg.x;
  let maxPxRad = clamp((radiusW / max(camDist, 1.0)) * f32(dDim.y) * 0.65, 16.0, f32(dDim.y) * 0.28);
  let maxLum = gi.extra.z;
  let mbGain = gi.cfg.z;

  let numSlices = select(4, 2, fastMode);
  let numSteps = select(6, 3, fastMode);
  let sliceStepAng = select(0.78539816, 1.57079633, fastMode);
  let invSteps = 1.0 / f32(numSteps);

  var accum = vec3f(0.0);
  // High-Opt: 3 slices x 2 sides x 4 steps (quarter-res = 8x faster!); Ultra: 4x2x6 (half-res)
  for (var s = 0; s < numSlices; s++) {
    let ang = baseAngle + f32(s) * sliceStepAng;
    let dir2D = vec2f(cos(ang), sin(ang));

    for (var side = 0; side < 2; side++) {
      let sgn = select(-1.0, 1.0, side == 0);
      let rayDir = dir2D * sgn;
      var bitmask = 0u;

      for (var st = 1; st <= numSteps; st++) {
        // Exponential step spacing covers both 0.5m contact bounce & 14m room/courtyard bounce!
        let frac = (f32(st) - 0.35 + stepJitter * 0.6) * invSteps;
        let offPx = rayDir * (maxPxRad * frac * frac + 2.5);
        let sp = fullP + vec2i(round(offPx));
        if (sp.x < 1 || sp.y < 1 || sp.x >= dDim.x - 1 || sp.y >= dDim.y - 1) { break; }

        let sz = loadZ(sp, dDim);
        if (sz <= 1e-5) { continue; }
        let spUV = (vec2f(sp) + 0.5) * invFull;
        let posS = worldFromDepth(spUV, sz);
        let delta = posS - posC;
        let dist2 = dot(delta, delta);
        let dist = sqrt(max(dist2, 1e-5));
        if (dist > radiusW * 1.45 || dist < 0.08) { continue; }

        let L = delta / dist;
        let cosFront = dot(N, L);
        if (cosFront <= 0.03) { continue; }

        // Visibility-bitmask span using geometric surface thickness to prevent false back-occlusion
        let thick = clamp(dist * 0.26, 0.35, 3.2);
        let posBack = posS - V * thick;
        let Lback = normalize(posBack - posC);
        let cosBack = dot(N, Lback);

        // Map elevation angle [0..pi/2] onto 32 horizon bits (0=horizon, 31=zenith)
        let hFront = clamp(asin(clamp(cosFront, 0.0, 1.0)) * (2.0 / 3.14159265), 0.0, 0.999);
        let hBack = clamp(asin(clamp(max(cosBack, 0.0), 0.0, 1.0)) * (2.0 / 3.14159265), 0.0, hFront);
        let bLo = u32(hBack * 31.0);
        let bHi = max(bLo, u32(hFront * 31.0));
        let span = bitRangeMask(bLo, bHi);
        let newlyLit = span & (~bitmask);
        bitmask |= span;

        let newBits = countOneBits(newlyLit);
        if (newBits == 0u) { continue; }

        // Sample HDR direct + emissive radiance + previous frame GI (real multi-bounce!)
        let hdrAlloc = vec2f(textureDimensions(hdrTex));
        var rad = textureSampleLevel(hdrTex, linSamp, toVpUv(spUV, vec2f(dDim), hdrAlloc), 0.0).rgb;
        if (gi.extra.x > 1.5 && mbGain > 0.01) {
          let prevAlloc = vec2f(textureDimensions(prevGiTex));
          rad += textureSampleLevel(prevGiTex, linSamp, toVpUv(spUV, gi.dims.zw, prevAlloc), 0.0).rgb * mbGain;
        }
        // Soft firefly clamp preserves vivid hue while eliminating single-pixel spark noise
        let lum = max(rad.r, max(rad.g, rad.b));
        if (lum > maxLum) { rad *= maxLum / lum; }

        let falloff = clamp(1.0 - dist / (radiusW * 1.45), 0.0, 1.0);
        let weight = (f32(newBits) * (1.0 / 32.0)) * cosFront * falloff * falloff;
        accum += rad * weight;
      }
    }
  }

  // Normalize across azimuthal rays (pi hemisphere factor) & modulate reflected light by receiver surface albedo!
  var curGi = accum * (3.14159265 / (f32(numSlices) * 2.0));
  if ((frame.hizInfo.y & 15u) != 5u) {
    // Alpha holds the receiver's diffuse albedo luminance, so shadowed and lit surfaces reflect the same share of
    // the bounce. The hue is the lit color divided by the light color: sky plus as much sun as the brightness implies.
    let lumW = vec3f(0.2126, 0.7152, 0.0722);
    let direct = textureLoad(hdrTex, vec2u(fullP), 0);
    var sky = mix(vec3f(0.11, 0.12, 0.14), vec3f(0.32, 0.42, 0.58), N.y * 0.5 + 0.5) * max(frame.sunColorAmb.w, 0.01);
    if (envP[0].x > 0.5) {
      let irrMip = max(envP[2].x - 1.0, 0.0);
      sky = max(textureSampleLevel(envCube, envSampler, N, 0, irrMip).rgb, vec3f(0.005));
    }
    let sun = frame.sunColorAmb.rgb * (frame.sunDirInt.w * 0.31831 * max(dot(N, normalize(frame.sunDirInt.xyz)), 0.0));
    let received = dot(direct.rgb, lumW) / max(direct.a, 0.001);
    let light = sky + sun * clamp((received - dot(sky, lumW)) / max(dot(sun, lumW), 0.0001), 0.0, 1.0);
    let hue = (direct.rgb + 0.0001) / light;
    // Brighter than sky and sun allow: emission or a lamp, whose color says nothing about the surface
    let known = min(dot(light, lumW) / max(received, 0.0001), 1.0);
    let tint = mix(vec3f(1.0), hue / dot(hue, lumW), known);
    curGi *= min(direct.a * tint, vec3f(0.95));
  }

  // Temporal reprojection with unjittered prevVP + Reverse-Z depth validation (turns 8 rays into ~40+ noise-free rays!)
  if (gi.extra.x > 0.5 && gi.cfg.w > 0.01) {
    let prevClip = gi.prevVP * vec4f(posC, 1.0);
    if (prevClip.w > 0.1) {
      let pNdc = prevClip.xyz / prevClip.w;
      let pUV = vec2f(pNdc.x * 0.5 + 0.5, 0.5 - pNdc.y * 0.5);
      if (pUV.x > 0.005 && pUV.x < 0.995 && pUV.y > 0.005 && pUV.y < 0.995) {
        let prevAlloc = vec2f(textureDimensions(prevGiTex));
        let prev = textureSampleLevel(prevGiTex, linSamp, toVpUv(pUV, gi.dims.zw, prevAlloc), 0.0);
        let zDiff = abs(prev.a - zC) / max(zC, 1e-4);
        if (prev.a > 1e-5 && zDiff < 0.06) {
          curGi = mix(curGi, prev.rgb, gi.cfg.w);
        }
      }
    }
  }

  textureStore(outGi, vec2u(gid.xy), vec4f(curGi, zC));
}
`;

const SHADER_GI_DENOISE = /* wgsl */ `
struct DenoiseCfg { stepSize: u32, giW: u32, giH: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: DenoiseCfg;
@group(0) @binding(1) var srcGi: texture_2d<f32>;
@group(0) @binding(2) var dstGi: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn gi_denoise_cs(@builtin(global_invocation_id) gid: vec3u) {
  let dim = vec2i(i32(cfg.giW), i32(cfg.giH));
  if (i32(gid.x) >= dim.x || i32(gid.y) >= dim.y) { return; }
  let c = textureLoad(srcGi, vec2i(gid.xy), 0);
  if (c.a <= 1e-5) {
    textureStore(dstGi, vec2u(gid.xy), vec4f(0.0));
    return;
  }

  // 3x3 edge-preserving À-Trous spatial kernel (depth-aware + luminance-aware!)
  let kW = array<H, 3>(H(0.25), H(0.5), H(0.25));
  let st = i32(cfg.stepSize);
  var sum = H3(c.rgb) * H(0.25);
  var wSum = H(0.25);
  let cLum = dot(H3(c.rgb), H3(0.299, 0.587, 0.114));

  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let p = clamp(vec2i(gid.xy) + vec2i(dx * st, dy * st), vec2i(0), dim - vec2i(1));
      let s = textureLoad(srcGi, p, 0);
      if (s.a <= 1e-5) { continue; }
      let zRel = abs(s.a - c.a) / max(c.a, 1e-4);
      let sRgb = H3(s.rgb);
      let sLum = dot(sRgb, H3(0.299, 0.587, 0.114));
      let w = kW[dx + 1] * kW[dy + 1] * H(exp(-zRel * 22.0 - f32(abs(sLum - cLum)) * 0.45));
      sum += sRgb * w;
      wSum += w;
    }
  }
  textureStore(dstGi, vec2u(gid.xy), vec4f(vec3f(sum / max(wSum, H(1e-4))), c.a));
}
`;

const SHADER_GI_APPLY = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}
struct GIParams { cfg: vec4f, extra: vec4f, dims: vec4f, prevVP: mat4x4f }

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> gi: GIParams;
@group(0) @binding(2) var giTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<uniform> envP: array<vec4f, 108>;

@vertex
fn gi_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1), 0.0, 1.0);
}

@fragment
fn gi_fs(@builtin(position) fragCoord: vec4f) -> @location(0) vec4f {
  let dbg = frame.hizInfo.y & 15u;
  // Blend state is (src=one, dst=src-alpha): returning (rgb, 1.0) adds GI; returning (rgb, 0.0) replaces for GI-Only debug!
  if (gi.extra.y < 0.5 || (dbg != 0u && dbg != 5u)) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }
  let dim = frame.screenParams.xy;
  let px = min(vec2u(fragCoord.xy), vec2u(dim) - vec2u(1u));
  let z = textureLoad(depthTex, px, 0);
  if (z <= 1e-5) {
    return select(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(0.02, 0.03, 0.06, 0.0), dbg == 5u);
  }
  let uv = fragCoord.xy * frame.screenParams.zw;
  let giAlloc = vec2f(textureDimensions(giTex));
  let giUv = clamp(uv * (gi.dims.xy / giAlloc), vec2f(0.5) / giAlloc, (gi.dims.xy - 0.5) / giAlloc);
  var bounce = textureSampleLevel(giTex, linSamp, giUv, 0.0).rgb * gi.cfg.y;
  // Stage 3: attenuate screen-space GI inside baked 3D SH light-grid blocks so far bounce is not double-counted
  if (envP[2].y > 0.5) {
    let wClip = frame.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    let worldPos = wClip.xyz / max(abs(wClip.w), 1e-6);
    let remXZ = envP[6].xz - abs(worldPos.xz - envP[5].xz);
    let remY = envP[6].y - abs(worldPos.y - envP[5].y);
    let gw = smoothstep(0.0, max(envP[5].w, 0.5), min(remXZ.x, remXZ.y)) * smoothstep(0.0, 4.0, remY) * envP[6].w;
    bounce *= mix(1.0, envP[4].w, gw);
  }
  if (dbg == 5u) {
    // Pure GI Indirect Radiance Visualizer (replaces HDR buffer via dstFactor = src-alpha = 0!)
    return vec4f(bounce * 1.85, 0.0);
  }
  return vec4f(bounce, 1.0);
}
`;

export class GIPlugin {
  constructor(opts = {}) {
    this.requiresHDR = true;
    this.enabled = opts.enabled !== false;
    this.radius = opts.radius ?? 10.5;
    this.intensity = opts.intensity ?? 0.95;
    this.multiBounce = opts.multiBounce ?? 0.48;
    this.temporalAlpha = opts.temporalAlpha ?? 0.82;
    this.maxBounceLum = opts.maxBounceLum ?? 4.8;
    this.fastMode = !!opts.fastMode;
    // Fast mode traces on a quarter-res grid: at a native 3200x1800 canvas that is the 800x450 grid the
    // half-res trace uses at 1600x900. Measured on moving frames at ultra: 55-56 dB PSNR to the full trace, 12-15 ms cheaper.
    // QualityPlugin keeps fast mode on in 'high' and 'ultra' while this is true.
    this.fastAtNativeRes = opts.fastAtNativeRes !== false;
    // true: composite before the blended draws. Fog and water then cover the bounce light and the composite shares
    // their render pass, but particles and OIT surfaces no longer bounce light themselves.
    this.beforeBlend = !!opts.beforeBlend;
    this._frame = 0;
    this._uboF32 = new Float32Array(28);
    this._prevGiW = 0;
    this._prevGiH = 0;
    this._lastStepKey = '';
  }

  setFastMode(enabled) {
    this.fastMode = !!enabled;
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage;
    this.giUbo = d.createBuffer({ size: 112, usage: U.UNIFORM | U.COPY_DST });
    this._step1Ubo = d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    this._step2Ubo = d.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    d.queue.writeBuffer(this._step1Ubo, 0, new Uint32Array([1, 0, 0, 0]));
    d.queue.writeBuffer(this._step2Ubo, 0, new Uint32Array([2, 0, 0, 0]));
    this.linSamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    this._ping = 0;

    const mkMod = async (label, code) => {
      const m = d.createShaderModule({ label, code });
      const info = await m.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));
      return m;
    };
    const [mTrace, mDen, mApp] = await Promise.all([
      mkMod('giTrace', SHADER_GI_TRACE),
      mkMod('giDenoise', this.r.f16Header() + SHADER_GI_DENOISE),
      mkMod('giApply', SHADER_GI_APPLY),
    ]);

    const mkApp = (format) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mApp, entryPoint: 'gi_vs' },
      fragment: {
        module: mApp, entryPoint: 'gi_fs',
        targets: [{
          format,
          blend: {
            color: { srcFactor: 'one', dstFactor: 'src-alpha' },
            alpha: { srcFactor: 'zero', dstFactor: 'one' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });

    [this.pTrace, this.pDenoise, this.pApplySdr, this.pApplyHdr] = await Promise.all([
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mTrace, entryPoint: 'gi_trace_cs' } }),
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: mDen, entryPoint: 'gi_denoise_cs' } }),
      mkApp(this.r.format),
      mkApp('rgba16float'),
    ]);

    if (this.r.allocW || this.r.renderW) this.onResize(this.r.allocW || this.r.renderW, this.r.allocH || this.r.renderH);
  }

  onResize(allocW, allocH) {
    this.giRaw?.destroy(); this.giPing?.destroy(); this.giFinal?.destroy(); this.giPrev?.destroy();
    const d = this.r.device;
    const maxGiW = Math.max(2, allocW >> 1);
    const maxGiH = Math.max(2, allocH >> 1);
    const u = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    const mk = () => d.createTexture({ size: [maxGiW, maxGiH], format: 'rgba16float', usage: u });
    this.giRaw = mk();
    this.giPing = mk();
    this.giFinal = mk();
    this.giPrev = mk();
    this._hist = [this.giFinal, this.giPrev];
    this._histViews = [this.giFinal.createView(), this.giPrev.createView()];
    this._ping = 0;
    this._frame = 0;
    this._prevGiW = 0;
    this._prevGiH = 0;
    this._lastStepKey = '';

    this._rebuildBindGroups();
  }

  _rebuildBindGroups() {
    if (!this.pTrace || !this.giRaw || !this.r?.hdrTex || !this.r?.depthTex) return;
    const rawV = this.giRaw.createView();
    const pingV = this.giPing.createView();
    const hdrV = this.r.hdrTex.createView();
    const depthV = this.r.depthView || this.r.depthTex.createView();
    const envV = this.r.envTex.createView({ dimension: 'cube-array' });
    // Ping-pong: write index p (0 or 1), read prev index 1-p (zero texture copies!)
    this._bgTrace = [0, 1].map((p) => this.r._bg(this.pTrace, 0, [
      [0, this.r.frameUbo], [1, this.giUbo], [2, hdrV],
      [3, depthV], [4, this._histViews[1 - p]], [5, this.linSamp], [6, rawV],
      [7, envV], [8, this.r.envSampler], [9, this.r.envUbo],
    ]));
    this.bgTrace = this._bgTrace[0];
    this.bgDen1 = this.r._bg(this.pDenoise, 0, [[0, this._step1Ubo], [1, rawV], [2, pingV]]);
    this._bgDen2 = [0, 1].map((p) => this.r._bg(this.pDenoise, 0, [[0, this._step2Ubo], [1, pingV], [2, this._histViews[p]]]));
    this._bgAppSdr = [0, 1].map((p) => this.r._bg(this.pApplySdr, 0, [
      [0, this.r.frameUbo], [1, this.giUbo], [2, this._histViews[p]], [3, depthV], [4, this.linSamp], [5, this.r.envUbo],
    ]));
    this._bgAppHdr = [0, 1].map((p) => this.r._bg(this.pApplyHdr, 0, [
      [0, this.r.frameUbo], [1, this.giUbo], [2, this._histViews[p]], [3, depthV], [4, this.linSamp], [5, this.r.envUbo],
    ]));
  }

  onEnvironmentRebuilt() {
    this._rebuildBindGroups();
  }

  _syncDims() {
    const shift = this.fastMode ? 2 : 1;
    const rw = this.r.renderW || 2, rh = this.r.renderH || 2;
    this.giW = Math.max(2, rw >> shift);
    this.giH = Math.max(2, rh >> shift);
    const pw = this._prevGiW || this.giW, ph = this._prevGiH || this.giH;
    const f = this._uboF32;
    f[0] = this.radius; f[1] = this.intensity; f[2] = this.multiBounce; f[3] = this.temporalAlpha;
    f[4] = this._frame; f[5] = this.enabled ? 1 : 0; f[6] = this.maxBounceLum; f[7] = this.fastMode ? 1 : 0;
    f[8] = this.giW; f[9] = this.giH; f[10] = pw; f[11] = ph;
    f.set(this.r.prevUnjitViewProj, 12);
    const q = this.r.device.queue;
    q.writeBuffer(this.giUbo, 0, f);
    const sKey = `${this.giW}x${this.giH}`;
    if (this._lastStepKey !== sKey) {
      this._lastStepKey = sKey;
      q.writeBuffer(this._step1Ubo, 0, new Uint32Array([1, this.giW, this.giH, 0]));
      q.writeBuffer(this._step2Ubo, 0, new Uint32Array([2, this.giW, this.giH, 0]));
    }
  }

  onBeforeRender() {}

  onBeforeBlend(enc, targetView) { if (this.beforeBlend) this._render(enc, targetView); }

  onAfterOpaque(enc, targetView) { if (!this.beforeBlend) this._render(enc, targetView); }

  _render(enc, targetView) {
    if (!this.giRaw || !this._bgTrace) return;
    this._syncDims();
    const p = this._ping;
    const gx = Math.ceil(this.giW / 8), gy = Math.ceil(this.giH / 8);

    // 1. Half/Quarter-res 32-bit Visibility-Bitmask SSGI + Temporal Multi-Bounce -> 2-Pass À-Trous Denoise (zero-copy ping-pong!)
    const cp = enc.beginComputePass();
    cp.setPipeline(this.pTrace);
    cp.setBindGroup(0, this._bgTrace[p]);
    cp.dispatchWorkgroups(gx, gy, 1);

    if (this.enabled) {
      cp.setPipeline(this.pDenoise);
      cp.setBindGroup(0, this.bgDen1);
      cp.dispatchWorkgroups(gx, gy, 1);
      cp.setBindGroup(0, this._bgDen2[p]);
      cp.dispatchWorkgroups(gx, gy, 1);
    }
    cp.end();

    if (this.enabled) {
      this._prevGiW = this.giW;
      this._prevGiH = this.giH;
      this._ping = 1 - p;
    }

    // 2. Additive GI composite (depthReadOnly shares the single blended TBDR render pass!)
    const hdr = this.r.hdrMode;
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this.r.depthView, depthReadOnly: true },
    });
    rp.setPipeline(hdr ? this.pApplyHdr : this.pApplySdr);
    rp.setBindGroup(0, hdr ? this._bgAppHdr[p] : this._bgAppSdr[p]);
    rp.draw(3);
    rp.end();

    this._frame++;
  }

  dispose() {
    this.giUbo?.destroy(); this._step1Ubo?.destroy(); this._step2Ubo?.destroy();
    this.giRaw?.destroy(); this.giPing?.destroy(); this.giFinal?.destroy(); this.giPrev?.destroy();
  }
}
