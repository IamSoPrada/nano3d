/**
 * Nano3D Open-World Plugin: Physical Rayleigh/Mie Atmospheric Sky + Volumetric FBM Clouds
 * + Neon Midnight Starfield + Distance Aerial Perspective & Height Fog (`SkyAtmospherePlugin`).
 *
 * Hooks cleanly into Nano3D's `onAfterOpaque` on HDR `rgba16float` BEFORE `GIPlugin` & `PostFXPlugin`:
 * - Zero extra render targets, ~0.22 ms GPU!
 * - Sky pixels (`depth <= 1e-5`): Physical sunset/day/night atmospheric scattering, HDR solar disc
 *   feeding Dual-Kawase Bloom, 5-octave sun-lit FBM clouds with silver linings, and twinkling stars.
 * - Scene pixels (`depth > 1e-5`): Smooth exponential aerial-perspective & height mist with
 *   directional Mie sun-scatter, eliminating harsh flat horizon cutoffs forever!
 */

const WGSL_SKY_EVAL = /* wgsl */ `
struct SkyParams {
  zenithCol: vec4f,   // rgb, w=nightFactor (0..1; +4.0 disables solar/lunar disc & stars for env baking)
  horizonCol: vec4f,  // rgb, w=fogDensity
  sunGlowCol: vec4f,  // rgb, w=cloudCoverage
  cloudCol: vec4f,    // rgb, w=fogMax
}

fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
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

fn fbmClouds(p: vec2f, octaves: i32) -> f32 {
  var v = 0.0;
  var amp = 0.52;
  var freq = p;
  let rot = mat2x2f(0.80, -0.60, 0.60, 0.80);
  for (var i = 0; i < octaves; i++) {
    v += amp * vnoise(freq);
    freq = rot * freq * 2.04 + vec2f(11.3, 7.1);
    amp *= 0.50;
  }
  return v;
}

fn evalSkyColor(sky: SkyParams, rd: vec3f, sunDir: vec3f, sunColor: vec3f, sunInt: f32, time: f32) -> vec3f {
  let up = clamp(rd.y, 0.0, 1.0);
  let sunDot = max(dot(rd, sunDir), 0.0);
  let noDiscStars = sky.zenithCol.w >= 2.0;
  let night = select(sky.zenithCol.w, sky.zenithCol.w - 4.0, noDiscStars);

  // 1. Physical Rayleigh-inspired horizon-to-zenith atmospheric gradient
  let hPow = pow(1.0 - up, 3.2);
  let midPow = pow(1.0 - up, 1.35);
  var col = mix(sky.zenithCol.rgb, sky.horizonCol.rgb, midPow * 0.55 + hPow * 0.65);

  // Warm sunset / lunar directional Mie scattering glow around sun azimuth (kept in environment!)
  let mieWide = pow(sunDot, 5.0) * (0.45 + 0.55 * hPow);
  let mieTight = pow(sunDot, 56.0);
  col += sky.sunGlowCol.rgb * (mieWide * 0.68 + mieTight * select(1.65, 0.85, noDiscStars));

  // Blazing HDR Solar (or Lunar) Disc feeding Dual-Kawase Bloom — excluded from envCube so sun is never counted twice!
  if (!noDiscStars) {
    let discEdge = select(0.9990, 0.9994, night > 0.5);
    let disc = smoothstep(discEdge, discEdge + 0.00055, dot(rd, sunDir));
    col += sky.sunGlowCol.rgb * disc * select(14.0, 4.5, night > 0.5);
  }

  // Lower hemisphere: horizon mist band near eye level + diffuse lit ground albedo below horizon for Layer 0 envCube
  if (rd.y < 0.0) {
    let groundBounce = sky.horizonCol.rgb * 0.24 + sunColor * (sunInt * max(sunDir.y, 0.0) * 0.055);
    let targetLow = select(sky.horizonCol.rgb * 0.55, groundBounce, noDiscStars);
    col = mix(col, targetLow, clamp(-rd.y * 4.5, 0.0, 1.0));
  }

  // 2. Twinkling Night Starfield (excluded from envCube) + subtle Neon City skyline skyglow at Neon Midnight
  if (night > 0.15) {
    if (!noDiscStars && rd.y > 0.03) {
      let starUV = rd.xz / (rd.y + 0.18) * 165.0;
      let cell = floor(starUV);
      let rnd = hash21(cell);
      if (rnd > 0.986) {
        let d = length(fract(starUV) - 0.5);
        let twinkle = 0.65 + 0.35 * sin(time * (2.5 + rnd * 6.0) + rnd * 62.8);
        let star = smoothstep(0.26, 0.04, d) * twinkle * smoothstep(0.03, 0.28, rd.y);
        col += vec3f(0.85, 0.92, 1.0) * star * night * 2.2;
      }
    }
    if (rd.y > -0.15) {
      let cityAz = clamp(rd.z * 0.6 + 0.4, 0.0, 1.0);
      col += mix(vec3f(0.06, 0.18, 0.28), vec3f(0.24, 0.06, 0.22), cityAz) * hPow * night * 0.48;
    }
  }

  // 3. Layered Volumetric-Feel Drifting FBM Clouds with Directional Sunlit Silver Linings!
  //    In Layer 0 envCube (noDiscStars), soft clouds remain present even when VolumetricsPlugin draws 3D clouds on screen
  let cloudsOn = sky.sunGlowCol.w >= 0.0 || noDiscStars;
  if (rd.y > 0.015 && cloudsOn) {
    let fastMode = sky.cloudCol.w < 0.0 || noDiscStars;
    let octs = select(5, 3, fastMode);
    let wind = vec2f(time * 0.011, time * 0.005);
    let planeDist = 1.0 / (rd.y + 0.14);
    let cUV = rd.xz * planeDist * 0.72 + wind;
    let d0 = fbmClouds(cUV, octs);
    let cov = select(sky.sunGlowCol.w, abs(sky.sunGlowCol.w), sky.sunGlowCol.w < 0.0);
    let effCov = select(cov, 0.46, cov > 0.95);
    let density = smoothstep(effCov, effCov + 0.34, d0) * smoothstep(0.015, 0.20, rd.y);
    if (density > 0.005) {
      let sunStep = normalize(sunDir.xz + vec2f(1e-4, 0.0)) * 0.14;
      let dSun = fbmClouds(cUV + sunStep, octs);
      let litRim = clamp((d0 - dSun) * 2.6 + 0.45, 0.0, 1.0);
      let forwardScatter = pow(sunDot, 4.0) * 0.85;
      let baseCloud = mix(sky.zenithCol.rgb * 0.55 + vec3f(0.08), sky.cloudCol.rgb, 0.35 + litRim * 0.65);
      let sunlitCloud = baseCloud + sky.sunGlowCol.rgb * (litRim * 0.55 + forwardScatter * (1.0 - density * 0.5));
      col = mix(col, sunlitCloud, density * 0.86);
    }
  }

  return col;
}
`;

export function getSkyShaderWGSL() {
  return WGSL_SKY_EVAL;
}

const SHADER_SKY_ATMOS = WGSL_SKY_EVAL + /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4f, prevViewProj: mat4x4f, invViewProj: mat4x4f,
  csmViewProj: array<mat4x4f, 3>, csmSplits: vec4f, frustumPlanes: array<vec4f, 6>,
  camPosTime: vec4f, screenParams: vec4f, sunDirInt: vec4f, sunColorAmb: vec4f, counts: vec4u, hizInfo: vec4u,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> sky: SkyParams;
@group(0) @binding(2) var depthTex: texture_depth_2d;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }

@vertex
fn sky_vs(@builtin(vertex_index) vi: u32) -> VOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  let xy = p[vi];
  return VOut(vec4f(xy, 0.0, 1.0), vec2f(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5));
}

fn worldFromDepth(uv: vec2f, z: f32) -> vec3f {
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  let w = frame.invViewProj * ndc;
  return w.xyz / max(abs(w.w), 1e-6);
}

@fragment
fn sky_fs(inp: VOut) -> @location(0) vec4f {
  let dDim = vec2i(frame.screenParams.xy);
  let px = clamp(vec2i(inp.pos.xy), vec2i(0), dDim - vec2i(1));
  let z = textureLoad(depthTex, vec2u(px), 0);

  let camPos = frame.camPosTime.xyz;
  let time = frame.camPosTime.w;
  let sunDir = normalize(frame.sunDirInt.xyz);

  // Sky pixel (Reverse-Z == 0): replace core flat sky with full physical sky + clouds + stars!
  if (z <= 1e-5) {
    let farPos = worldFromDepth(inp.uv, 0.0001);
    let rd = normalize(farPos - camPos);
    let skyCol = evalSkyColor(sky, rd, sunDir, frame.sunColorAmb.rgb, frame.sunDirInt.w, time);
    return vec4f(skyCol, 1.0);
  }

  // Cleanly skip legacy aerial fog when VolumetricsPlugin renders 3D height fog & shafts (horizonCol.w <= 0)
  if (sky.horizonCol.w <= 0.0) { discard; }

  // Fast Reverse-Z early-out for close foreground pixels (< ~42m, zero aerial fog!)
  if (z > 0.0046) { discard; }

  // Scene pixel: compute physical Distance Aerial Perspective + Height Fog!
  let worldPos = worldFromDepth(inp.uv, z);
  let toSurf = worldPos - camPos;
  let dist = length(toSurf);
  let rd = toSurf / max(dist, 1e-4);

  let fogDensity = sky.horizonCol.w;
  let heightAtten = exp(-max(worldPos.y - 2.0, 0.0) * 0.014);
  let dEff = max(dist - 92.0, 0.0);
  let fogAmt = clamp((1.0 - exp(-dEff * fogDensity * (0.48 + 0.52 * heightAtten))), 0.0, abs(sky.cloudCol.w));
  if (fogAmt < 0.003) { discard; }

  let sunDot = max(dot(rd, sunDir), 0.0);
  let scatter = sky.horizonCol.rgb * 0.85 + sky.sunGlowCol.rgb * pow(sunDot, 4.0) * 0.50;
  return vec4f(scatter, fogAmt);
}
`;

export const SKY_PRESETS = {
  sunset: {
    zenith:     [0.14, 0.24, 0.52, 0.0],   // Deep twilight azure
    horizon:    [1.05, 0.56, 0.30, 0.00145], // Golden-coral sunset haze
    sunGlow:    [1.65, 0.82, 0.34, 0.44],  // Blazing golden sun + cloud coverage
    cloud:      [0.98, 0.72, 0.56, 0.78],  // Warm apricot cloud tops + max fog
  },
  night: {
    zenith:     [0.018, 0.028, 0.075, 1.0], // Deep starry indigo night
    horizon:    [0.065, 0.105, 0.22, 0.00165], // Moody cyber-indigo atmospheric mist
    sunGlow:    [0.36, 0.54, 1.15, 0.54],   // Cool lunar rim glow
    cloud:      [0.12, 0.16, 0.28, 0.82],
  },
  noon: {
    zenith:     [0.14, 0.44, 0.92, 0.0],    // Crisp Mediterranean cobalt zenith
    horizon:    [0.68, 0.84, 0.98, 0.00095], // Light atmospheric perspective haze
    sunGlow:    [1.45, 1.38, 1.18, 0.48],   // Bright midday sun
    cloud:      [1.05, 1.04, 1.02, 0.65],
  },
};

export class SkyAtmospherePlugin {
  constructor(preset = 'sunset') {
    this._f32 = new Float32Array(16);
    this._bakeF32 = new Float32Array(16);
    this.fastMode = false;
    this.externalVolumetrics = false;
    this.noDiscStars = false;
    this.baseAmbient = 0.72;
    this.cloudCoverageOverride = -1;
    this._preset = preset;
    this._dirty = true;
    this.setPreset(preset);
  }

  _applyModeFlags() {
    const p = SKY_PRESETS[this._preset] || SKY_PRESETS.sunset;
    const cov = this.cloudCoverageOverride >= 0 ? this.cloudCoverageOverride : p.sunGlow[3];
    this._f32[3] = p.zenith[3] + (this.noDiscStars ? 4.0 : 0.0);
    this._f32[7] = this.externalVolumetrics ? 0.0 : p.horizon[3];
    this._f32[11] = this.externalVolumetrics ? -cov : cov;
    this._f32[15] = this.fastMode ? -Math.abs(p.cloud[3]) : Math.abs(p.cloud[3]);
    this._dirty = true;
  }

  setPreset(name, baseAmbient = null) {
    this._preset = name;
    const p = SKY_PRESETS[name] || SKY_PRESETS.sunset;
    if (baseAmbient != null) this.baseAmbient = Math.max(0.01, baseAmbient);
    this._f32.set(p.zenith, 0);
    this._f32.set(p.horizon, 4);
    this._f32.set(p.sunGlow, 8);
    this._f32.set(p.cloud, 12);
    this._applyModeFlags();
  }

  setCloudCoverage(cov) {
    this.cloudCoverageOverride = cov;
    this._applyModeFlags();
  }

  setNoDiscStars(flag) {
    const next = !!flag;
    if (this.noDiscStars === next) return;
    this.noDiscStars = next;
    this._applyModeFlags();
    if (this.ubo && this.r?.device) {
      this.r.device.queue.writeBuffer(this.ubo, 0, this._f32);
      this._dirty = false;
    }
  }

  getBakeSkyParams() {
    const p = SKY_PRESETS[this._preset] || SKY_PRESETS.sunset;
    const cov = this.cloudCoverageOverride >= 0 ? this.cloudCoverageOverride : p.sunGlow[3];
    this._bakeF32.set(this._f32);
    this._bakeF32[3] = p.zenith[3] + 4.0; // always disable solar/lunar disc & stars in Layer 0
    this._bakeF32[11] = cov;              // always include soft cloud bounce in Layer 0
    return this._bakeF32;
  }

  setFastMode(v) {
    this.fastMode = !!v;
    this._applyModeFlags();
  }

  setExternalVolumetrics(active) {
    const next = !!active;
    if (this.externalVolumetrics === next) return;
    this.externalVolumetrics = next;
    this._applyModeFlags();
  }

  async init(engine) {
    this.r = engine.renderer;
    const d = this.r.device;
    this.ubo = d.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    const mod = d.createShaderModule({ label: 'skyAtmos', code: SHADER_SKY_ATMOS });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length) throw new Error(`WGSL [skyAtmos]: ${errs.map((e) => `L${e.lineNum} ${e.message}`).join(' | ')}`);

    const mkPipe = (format) => d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'sky_vs' },
      fragment: {
        module: mod,
        entryPoint: 'sky_fs',
        targets: [{
          format,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            // GIPlugin reads the diffuse albedo from HDR alpha: what fog covers receives less bounce
            alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });

    [this.pSdr, this.pHdr] = await Promise.all([mkPipe(this.r.format), mkPipe('rgba16float')]);
    if (this.r.depthTex) this.onResize();
  }

  onResize() {
    if (!this.pHdr || !this.r.depthTex) return;
    const entries = [[0, this.r.frameUbo], [1, this.ubo], [2, this.r.depthTex.createView()]];
    this.bgSdr = this.r._bg(this.pSdr, 0, entries);
    this.bgHdr = this.r._bg(this.pHdr, 0, entries);
  }

  onBeforeRender() {
    if (this._dirty && this.ubo) {
      this.r.device.queue.writeBuffer(this.ubo, 0, this._f32);
      this._dirty = false;
    }
  }

  onAfterOpaque(enc, targetView) {
    if (!this.bgHdr) this.onResize();
    if (!this.bgHdr) return;
    // Skip in non-PBR debug visualizations (LOD heatmap, cluster IDs, normals, CSM cascades)
    if (this.r.debugMode !== 0 && this.r.debugMode !== 5) return;
    const pipe = this.r.hdrMode ? this.pHdr : this.pSdr;
    const bg = this.r.hdrMode ? this.bgHdr : this.bgSdr;
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: this.r.depthView, depthReadOnly: true },
    });
    rp.setPipeline(pipe);
    rp.setBindGroup(0, bg);
    rp.draw(3);
    rp.end();
  }

  dispose() {
    this.ubo?.destroy();
  }
}
