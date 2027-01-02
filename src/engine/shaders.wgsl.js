/**
 * Nano3D Unified Core WGSL Shader Module (WebGPU 1.0, 0 optional extensions required):
 * - GPU Mipmap Gen, Two-Level Instance->Cluster Culling + Exact Full-Active-Bone Convex AABB
 * - FOV-Aware Screen-Space QEM LOD Selection + Non-Uniform & Negative Scale Safe Backface Cone Culling
 * - Conservative Two-Phase Reverse-Z Hi-Z Occlusion + Proportional Bounded Indirect Queues
 * - Alpha-Tested Foliage/Grille Cutout in BOTH VisBuffer AND 1..3 Cascade Directional Shadows
 * - Visibility Buffer + Fullscreen Analytic-Derivative GGX PBR + Emissive Map + IEC sRGB / HDR Resolve
 *
 * Readable source identifiers are automatically minified at build time by `tools/build-bundle.mjs`.
 */

export const WGSL_OCT_NORMAL = /* wgsl */ `
fn encodeNormalOctY(nIn: vec3f) -> vec2f {
  let n = normalize(nIn);
  let invL1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
  var p = n.xz * invL1;
  if (n.y < 0.0) {
    p = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  }
  return clamp((p * 127.0 + 128.0) / 255.0, vec2f(0.0), vec2f(1.0));
}

fn decodeNormalOctY(e: vec2f) -> vec3f {
  let f = clamp((e * 255.0 - 128.0) / 127.0, vec2f(-1.0), vec2f(1.0));
  var n = vec3f(f.x, 1.0 - abs(f.x) - abs(f.y), f.y);
  let t = max(-n.y, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.z += select(t, -t, n.z >= 0.0);
  return normalize(n);
}
`;

export const WGSL_CLUSTER_LIGHTS = /* wgsl */ `
struct ClusterLightSample {
  dir: vec3f,
  radiance: vec3f,
  pos: vec3f,
  valid: bool,
}

fn clusterFroxelSpan(fragXY: vec2f, worldPos: vec3f) -> vec2u {
  let g0 = clusterData[0];
  if (g0.w < 0.5) { return vec2u(0u, 0u); }
  let g1 = clusterData[1];
  let camFwd = clusterData[2].xyz;
  let hdr3 = bitcast<vec4u>(clusterData[3]);
  let gx = u32(g0.x);
  let gy = u32(g0.y);
  let gz = u32(g0.z);
  let tx = min(u32(max(fragXY.x, 0.0) * frame.screenParams.z * g0.x), gx - 1u);
  let ty = min(u32(max(fragXY.y, 0.0) * frame.screenParams.w * g0.y), gy - 1u);
  let viewZ = max(dot(worldPos - frame.camPosTime.xyz, camFwd), g1.x);
  if (viewZ > g1.w) { return vec2u(0u, 0u); }
  let sz = u32(clamp(floor(log(viewZ) * g1.y + g1.z), 0.0, f32(gz - 1u)));
  let cid = (sz * gy + ty) * gx + tx;
  let cntWord = bitcast<vec4u>(clusterData[4u + (cid >> 2u)]);
  return vec2u(cntWord[cid & 3u], hdr3.x + cid * hdr3.w);
}

fn clusterUnpackIndex(listBase: u32, slot: u32) -> u32 {
  let v = bitcast<vec4u>(clusterData[listBase + (slot >> 3u)]);
  let w = v[(slot >> 1u) & 3u];
  return (w >> ((slot & 1u) * 16u)) & 0xffffu;
}

fn sampleClusterLight(li: u32, worldPos: vec3f) -> ClusterLightSample {
  let base = bitcast<u32>(clusterData[3].y) + li * 3u;
  let pRad = clusterData[base];
  let toL = pRad.xyz - worldPos;
  let d2 = dot(toL, toL);
  let r = pRad.w;
  if (d2 >= r * r) { return ClusterLightSample(vec3f(0.0), vec3f(0.0), vec3f(0.0), false); }
  let cOff = clusterData[base + 1u];
  let sDir = clusterData[base + 2u];
  let dist = sqrt(d2);
  let Ldir = toL / max(dist, 1e-4);
  let ct = clamp(-dot(Ldir, sDir.xyz) + cOff.w, 0.0, 1.0);
  if (ct <= 0.0) { return ClusterLightSample(vec3f(0.0), vec3f(0.0), vec3f(0.0), false); }
  let cone = ct * ct * (3.0 - 2.0 * ct);
  let w = 1.0 - dist / r;
  let atten = (w * w) * cone / (d2 + sDir.w);
  return ClusterLightSample(Ldir, cOff.xyz * atten, pRad.xyz, true);
}
`;

export const WGSL_ENV_CUBE = /* wgsl */ `
fn evalProceduralSkyFallback(rayDir: vec3f) -> vec3f {
  let sunDir = normalize(frame.sunDirInt.xyz);
  let sunKey = clamp(frame.sunDirInt.w * 0.28, 0.08, 1.0);
  let horizon = mix(vec3f(0.06, 0.1, 0.2), mix(vec3f(0.36, 0.52, 0.72), frame.sunColorAmb.rgb * 0.85, clamp((1.0 - sunDir.y * 2.1) * sunKey, 0.0, 1.0)), sunKey);
  let baseSky = select(mix(vec3f(0.05), horizon, clamp(rayDir.y * 5.0 + 1.0, 0.0, 1.0)), mix(horizon, vec3f(0.08, 0.2, 0.46) * sunKey, pow(max(rayDir.y, 0.0), 0.55)), rayDir.y >= 0.0);
  let sunCos = max(dot(rayDir, sunDir), 0.0);
  return baseSky + frame.sunColorAmb.rgb * (pow(sunCos, 18.0) * 0.42 + pow(sunCos, 384.0) * 5.5) * sunKey;
}

fn envBoxDir(layerIdx: i32, P: vec3f, R: vec3f) -> vec3f {
  let pIdx = max(layerIdx - 1, 0);
  let A = envP[28 + 2 * pIdx];
  let B = envP[29 + 2 * pIdx];
  let ax = vec3f(B.x, 0.0, B.y);
  let sd = vec3f(B.y, 0.0, -B.x);
  let p = P - A.xyz;
  let l = vec3f(dot(p, sd), p.y, dot(p, ax));
  var r = vec3f(dot(R, sd), R.y, dot(R, ax));
  r = select(r, vec3f(1e-4), abs(r) < vec3f(1e-4));
  let t = max((vec3f(A.w, B.w, B.z) - l) / r, (vec3f(-A.w, -1.25, -B.z) - l) / r);
  let k = min(t.x, min(t.y, t.z));
  if (k <= 0.0) { return R; }
  let h = l + r * k;
  return sd * h.x + vec3f(0.0, h.y, 0.0) + ax * h.z;
}

fn envProbeWeight(worldPos: vec3f) -> f32 {
  if (envP[0].y < 0.5) { return 0.0; }
  return 1.0 - smoothstep(14.0, 60.0, distance(worldPos, envP[1].xyz));
}

fn evalEnvSkyDir(rayDir: vec3f) -> vec3f {
  if (envP[0].x < 0.5) { return evalProceduralSkyFallback(rayDir); }
  return textureSampleLevel(envCube, envSampler, rayDir, 0, 0.0).rgb;
}

fn evalEnvSpecular(worldPos: vec3f, R: vec3f, roughness: f32) -> vec3f {
  if (envP[0].x < 0.5) {
    let skyHemi = mix(vec3f(0.11, 0.12, 0.14), vec3f(0.32, 0.42, 0.58), R.y * 0.5 + 0.5);
    return mix(evalProceduralSkyFallback(R), skyHemi, roughness * roughness) * frame.sunColorAmb.w;
  }
  let maxSpecMip = max(envP[2].x - 2.0, 0.0);
  let lod = clamp(sqrt(clamp(roughness, 0.0, 1.0)) * maxSpecMip, 0.0, maxSpecMip);
  var spec = textureSampleLevel(envCube, envSampler, R, 0, lod).rgb;
  let pw = envProbeWeight(worldPos);
  if (pw > 0.001) {
    let la = i32(envP[0].z);
    let lb = i32(envP[0].w);
    let pSpec = mix(
      textureSampleLevel(envCube, envSampler, envBoxDir(la, worldPos, R), la, lod).rgb,
      textureSampleLevel(envCube, envSampler, envBoxDir(lb, worldPos, R), lb, lod).rgb,
      envP[1].w,
    );
    spec = mix(spec, pSpec, pw);
  }
  return spec;
}

fn evalEnvSkyIrradiance(N: vec3f) -> vec3f {
  if (envP[0].x < 0.5) {
    return mix(vec3f(0.11, 0.12, 0.14), vec3f(0.32, 0.42, 0.58), N.y * 0.5 + 0.5) * frame.sunColorAmb.w;
  }
  let irrMip = max(envP[2].x - 1.0, 0.0);
  return textureSampleLevel(envCube, envSampler, N, 0, irrMip).rgb;
}
`;

export const WGSL_LIGHTING = WGSL_CLUSTER_LIGHTS + WGSL_ENV_CUBE + /* wgsl */ `
fn evalGgxBrdf(N: vec3f, V: vec3f, L: vec3f, albedo: vec3f, roughness: f32, metallic: f32) -> vec3f {
  let nDotL = max(dot(N, L), 0.0);
  if (nDotL <= 0.0) { return vec3f(0.0); }
  let H = normalize(V + L);
  let nDotV = max(dot(N, V), 0.001);
  let nDotH = max(dot(N, H), 0.0);
  let F0 = mix(vec3f(0.04), albedo, metallic);
  let F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
  let alpha = max(0.04, roughness * roughness);
  let alpha2 = alpha * alpha;
  let denom = nDotH * nDotH * (alpha2 - 1.0) + 1.0;
  let D = alpha2 / (3.14159265 * denom * denom + 1e-6);
  let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
  let G = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));
  return ((vec3f(1.0) - F) * (1.0 - metallic) * albedo * 0.31830988 + (D * G * F) / max(4.0 * nDotV * nDotL, 0.001)) * nDotL;
}

// Thin-leaf sun transmission: green, sunlit-from-behind needles and leaves glow warm instead of going flat dark.
// Gated by the albedo's green dominance, so bark, grilles and dark cutouts get nothing.
fn evalFoliageTransmission(N: vec3f, V: vec3f, L: vec3f, albedo: vec3f) -> vec3f {
  let leaf = clamp((albedo.g - max(albedo.r, albedo.b)) / max(albedo.g, 1e-3) * 3.0, 0.0, 1.0);
  if (leaf <= 0.0) { return vec3f(0.0); }
  let back = max(dot(-V, L), 0.0);
  let back2 = back * back;
  let thru = max(dot(-N, L), 0.0);
  return albedo * vec3f(1.2, 1.4, 0.55) * (leaf * (back2 * back2 * 1.1 + thru * 0.45) * 0.31830988);
}

fn evalClearcoatSpec(N: vec3f, V: vec3f, L: vec3f) -> f32 {
  let nl = max(dot(N, L), 0.0);
  if (nl <= 0.0) { return 0.0; }
  let vl = V + L;
  let vl2 = dot(vl, vl);
  if (vl2 < 1e-6) { return 0.0; }
  let H = vl * inverseSqrt(vl2);
  let nh = clamp(dot(N, H), 0.0, 1.0);
  let nv = max(dot(N, V), 0.05);
  let a2 = 0.00022;
  let d = nh * nh * (a2 - 1.0) + 1.0;
  let vh1 = clamp(1.0 - clamp(dot(V, H), 0.0, 1.0), 0.0, 1.0);
  let vh2 = vh1 * vh1;
  let fc = 0.04 + 0.96 * vh2 * vh2 * vh1;
  return min((a2 / (3.14159265 * d * d + 1e-7)) * (0.25 / max(nl * nv, 0.025)) * fc * nl, 14.0);
}

fn selectCsmCascade(viewDist: f32) -> i32 {
  if (frame.csmSplits.w > 1.5) {
    return select(select(2, 1, viewDist < frame.csmSplits.y), 0, viewDist < frame.csmSplits.x);
  }
  return 0;
}

// 2.3999632 rad (golden angle) as a rotation: the tap direction turns by it instead of calling sin/cos per tap
const GOLDEN_ROT = mat2x2f(-0.7373688, 0.6754904, -0.6754904, -0.7373688);

fn sampleCsmShadow(worldPos: vec3f, N: vec3f, L: vec3f, viewDist: f32, fragPx: vec2f, taps: i32) -> f32 {
  let layer = selectCsmCascade(viewDist);
  let slope = 1.0 - max(dot(N, L), 0.0);
  let bias = max(0.0012, (0.0031 + f32(layer) * 0.0018) * slope);
  let lightClip = frame.csmViewProj[layer] * vec4f(worldPos + N * (0.035 + f32(layer) * 0.045), 1.0);
  let shadowUv = vec2f(lightClip.x * 0.5 + 0.5, 0.5 - lightClip.y * 0.5);
  let depthRef = lightClip.z - bias;
  if (shadowUv.x < 0.0 || shadowUv.x > 1.0 || shadowUv.y < 0.0 || shadowUv.y > 1.0 || depthRef < 0.0 || depthRef > 1.0) {
    return 1.0;
  }
  let effTaps = select(select(min(taps, 2), min(taps, 4), layer == 1), taps, layer == 0);
  if (effTaps <= 1) {
    return textureSampleCompareLevel(shadowArray, shadowSampler, shadowUv, layer, depthRef);
  }
  let diskRadius = (1.60 + f32(layer) * 0.45) / f32(textureDimensions(shadowArray).x);
  let rotAngle = fract(52.9829189 * fract(dot(fragPx, vec2f(0.06711056, 0.00583715)))) * 6.2831853;
  let invTaps = 1.0 / f32(effTaps);
  var dir = vec2f(cos(rotAngle), sin(rotAngle)) * diskRadius;
  var litSum = 0.0;
  for (var i = 0; i < effTaps; i++) {
    litSum += textureSampleCompareLevel(shadowArray, shadowSampler, shadowUv + dir * sqrt((f32(i) + 0.5) * invTaps), layer, depthRef);
    dir = GOLDEN_ROT * dir;
  }
  return litSum * invTaps;
}

fn sampleSpotShadow(lightPos: vec3f, worldPos: vec3f, N: vec3f, lDir: vec3f, fragPx: vec2f) -> f32 {
  let slotCnt = i32(envP[2].z);
  if (slotCnt <= 0) { return 1.0; }
  for (var s = 0; s < 4; s++) {
    if (s >= slotCnt) { break; }
    let slotMeta = envP[23 + s];
    if (slotMeta.w <= 0.002) { continue; }
    let dp = lightPos - slotMeta.xyz;
    if (dot(dp, dp) > 0.04) { continue; }
    let base = 7 + s * 4;
    let vp = mat4x4f(envP[base], envP[base + 1], envP[base + 2], envP[base + 3]);
    let lc = vp * vec4f(worldPos + N * 0.035 + lDir * 0.045, 1.0);
    if (lc.w <= 0.1) { return 1.0; }
    let ndc = lc.xyz / lc.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let zRef = ndc.z - 0.00012;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || zRef < 0.0 || zRef > 1.0) {
      return 1.0;
    }
    let rad = 1.35 / f32(textureDimensions(spotShadowArray).x);
    let rot = fract(52.9829189 * fract(dot(fragPx, vec2f(0.06711056, 0.00583715)))) * 6.2831853;
    var dir = vec2f(cos(rot), sin(rot)) * rad;
    var vis = 0.0;
    for (var k = 0; k < 4; k++) {
      vis += textureSampleCompareLevel(spotShadowArray, shadowSampler, uv + dir, s, zRef);
      dir = vec2f(-dir.y, dir.x);
    }
    return mix(1.0, vis * 0.25, clamp(slotMeta.w, 0.0, 1.0));
  }
  return 1.0;
}

fn evalDirectLocalLights(
  worldPos: vec3f,
  N: vec3f,
  V: vec3f,
  albedo: vec3f,
  roughness: f32,
  metallic: f32,
  scale: f32,
  fragPx: vec2f,
  maxFallbackLights: u32,
) -> vec3f {
  var sum = vec3f(0.0);
  if (clusterData[0].w > 0.5) {
    let span = clusterFroxelSpan(fragPx, worldPos);
    for (var s = 0u; s < span.x; s++) {
      let ls = sampleClusterLight(clusterUnpackIndex(span.y, s), worldPos);
      if (ls.valid && dot(N, ls.dir) > 0.0) {
        let sh = sampleSpotShadow(ls.pos, worldPos, N, ls.dir, fragPx);
        if (sh > 0.002) {
          sum += min(evalGgxBrdf(N, V, ls.dir, albedo, roughness, metallic) * scale * ls.radiance * sh, vec3f(24.0));
        }
      }
    }
  } else {
    let pCnt = min(frame.counts.y, maxFallbackLights);
    for (var li = 0u; li < pCnt; li++) {
      let pl = lights.items[li];
      if (pl.colorInt.w <= 0.01) { continue; }
      let toLight = pl.posRadius.xyz - worldPos;
      let dist2 = dot(toLight, toLight);
      let rad = pl.posRadius.w;
      if (dist2 < rad * rad) {
        let dist = sqrt(dist2);
        let lDir = toLight / max(dist, 1e-4);
        if (dot(N, lDir) <= 0.0) { continue; }
        let att = pow(clamp(1.0 - dist / rad, 0.0, 1.0), 2.0) / (dist2 + 0.15);
        let sh = sampleSpotShadow(pl.posRadius.xyz, worldPos, N, lDir, fragPx);
        sum += evalGgxBrdf(N, V, lDir, albedo, roughness, metallic) * scale * pl.colorInt.rgb * (pl.colorInt.w * att * sh);
      }
    }
  }
  return sum;
}

fn evalEnvDiffuse(worldPos: vec3f, N: vec3f) -> vec3f {
  if (envP[0].x < 0.5) {
    return mix(vec3f(0.11, 0.12, 0.14), vec3f(0.32, 0.42, 0.58), N.y * 0.5 + 0.5) * frame.sunColorAmb.w;
  }
  let irrMip = max(envP[2].x - 1.0, 0.0);
  var diff = textureSampleLevel(envCube, envSampler, N, 0, irrMip).rgb;
  let pw = envProbeWeight(worldPos);
  if (pw > 0.001) {
    let la = i32(envP[0].z);
    let lb = i32(envP[0].w);
    let pDiff = mix(
      textureSampleLevel(envCube, envSampler, N, la, irrMip).rgb,
      textureSampleLevel(envCube, envSampler, N, lb, irrMip).rgb,
      envP[1].w,
    );
    diff = mix(diff, pDiff, pw);
  }
  if (envP[2].y > 0.5) {
    let remXZ = envP[6].xz - abs(worldPos.xz - envP[5].xz);
    let remY = envP[6].y - abs(worldPos.y - envP[5].y);
    let gw = smoothstep(0.0, max(envP[5].w, 0.5), min(remXZ.x, remXZ.y)) * smoothstep(0.0, 4.0, remY) * envP[6].w;
    if (gw > 0.001) {
      let uvw = clamp(worldPos * envP[3].xyz + envP[4].xyz, vec3f(0.0), vec3f(1.0));
      let shR = textureSampleLevel(shTexR, envSampler, uvw, 0.0);
      let shG = textureSampleLevel(shTexG, envSampler, uvw, 0.0);
      let shB = textureSampleLevel(shTexB, envSampler, uvw, 0.0);
      let basis = vec4f(1.0, N.y, N.z, N.x);
      let shDiff = max(vec3f(dot(shR, basis), dot(shG, basis), dot(shB, basis)), vec3f(0.0));
      diff = mix(diff, shDiff, gw);
    }
  }
  return diff;
}

// Unified single-source-of-truth IBL (returns rgb = ambient radiance, a = exact SSR specular handoff weight).
fn evalUnifiedIbl(
  worldPos: vec3f,
  N: vec3f,
  V: vec3f,
  albedo: vec3f,
  roughness: f32,
  metallic: f32,
  ao: f32,
  clearcoat: f32,
  wetSsrCover: f32,
) -> vec4f {
  let nv = clamp(dot(N, V), 0.0, 1.0);
  let omNv = 1.0 - nv;
  let omNv2 = omNv * omNv;
  let omNv5 = omNv2 * omNv2 * omNv;
  let ccFresnel = clearcoat * (0.08 + 0.92 * omNv2 * omNv2);
  let baseCoatScale = 1.0 - ccFresnel * 0.50;
  let R = reflect(-V, N);
  let F0 = mix(vec3f(0.04), albedo, metallic);

  // Rule 5: Exact legacy fallback when EnvironmentPlugin is not attached
  if (envP[0].x < 0.5) {
    let skyHemi = mix(vec3f(0.11, 0.12, 0.14), vec3f(0.32, 0.42, 0.58), N.y * 0.5 + 0.5);
    let fresnelAmb = F0 + (max(vec3f(1.0 - roughness), F0) - F0) * omNv5;
    let reflSky = evalProceduralSkyFallback(R);
    let iblSpec = fresnelAmb * mix(reflSky, skyHemi, roughness * roughness) * (1.0 - roughness * 0.52) * baseCoatScale + reflSky * (ccFresnel * 0.55);
    let ibl = ((vec3f(1.0) - fresnelAmb) * (1.0 - metallic) * albedo * skyHemi * baseCoatScale + iblSpec) * ao * frame.sunColorAmb.w;
    return vec4f(ibl, max(wetSsrCover, ccFresnel));
  }

  // Rules 1, 3, 4: Ready brightness (no * or / sunColorAmb.w), zero double-counting across SSR / probe / Layer 0!
  let pw = envProbeWeight(worldPos);
  let fresnelAmb = F0 + (max(vec3f(1.0 - roughness), F0) - F0) * omNv5 * (1.0 - clearcoat * pw);
  let envDiff = evalEnvDiffuse(worldPos, N);
  let specAtten = (1.0 - roughness * 0.52) * baseCoatScale;

  let ssrMode = envP[2].w;
  let viewDist = length(frame.camPosTime.xyz - worldPos);
  let ssrDistW = 1.0 - smoothstep(190.0, 255.0, viewDist);
  let hBase = select(0.0, clamp(wetSsrCover, 0.0, 1.0) * ssrDistW, ssrMode >= 0.5);
  // Exclude only the player car's own body (< 3.2m from probe anchor) from SSR so nearby storefront glass reflects the car!
  let selfCarProbe = select(0.0, 1.0 - smoothstep(2.3, 3.4, distance(worldPos, envP[1].xyz)), envP[0].y > 0.5);
  let hCC = select(0.0, (1.0 - selfCarProbe) * ssrDistW, ssrMode > 1.5 && clearcoat > 0.01);

  let diffTerm = (vec3f(1.0) - fresnelAmb) * (1.0 - metallic) * albedo * envDiff * baseCoatScale * ao;
  let baseSpecVec = fresnelAmb * specAtten * ao;
  // Where SSR takes the whole specular, the cube reads would be multiplied by zero
  var specTerm = vec3f(0.0);
  if (hBase < 1.0) { specTerm = baseSpecVec * evalEnvSpecular(worldPos, R, roughness) * (1.0 - hBase); }
  var ssrWeight = hBase * dot(baseSpecVec, vec3f(0.33333334));

  if (clearcoat > 0.01) {
    // clearcoat 0..1 = dielectric car lacquer (F0=0.045); >1.0 = double-glazed Low-E architectural glass (F0 up to 0.28)
    let ccStrength = min(clearcoat, 1.0);
    let ccF0 = mix(0.045, 0.28, clamp(clearcoat - 1.0, 0.0, 1.0));
    let wCC = ccStrength * (ccF0 + (1.0 - ccF0) * omNv5) * ao;
    if (hCC < 1.0) { specTerm += evalEnvSpecular(worldPos, R, 0.0) * (wCC * (1.0 - hCC)); }
    ssrWeight = max(ssrWeight, hCC * wCC);
  }
  return vec4f(diffTerm + specTerm, clamp(ssrWeight, 0.0, 0.95));
}
`;

export const SHADER_CORE = /* wgsl */ `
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
struct PhysVertex { x: f32, y: f32, z: f32, joints: u32, weights: u32 }
struct ClusterMeta { aabbMinTri: vec4f, aabbMaxMat: vec4f, counts: vec4u, extra: vec4u }
struct BoneBound { minBone: vec4f, maxPad: vec4f }
struct MeshMeta { lodStarts: vec4u, lodCounts: vec4u, lodRadii: vec4f, centerFlags: vec4f }
struct InstanceData { model: mat4x4f, info: vec4u }
struct MaterialData { baseColor: vec4f, emissiveRough: vec4f, pbrParams: vec4f, texLayers: vec4i }
struct PointLight { posRadius: vec4f, colorInt: vec4f }
struct MaterialBuffer { items: array<MaterialData, 256> }
struct LightBuffer { items: array<PointLight, 64> }
struct WorldAABB { minPos: vec3f, maxPos: vec3f }
struct VisOut { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) visId: u32 }
struct VisMaskOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) visId: u32,
  @location(1) uv: vec2f,
  @location(2) @interpolate(flat) matId: u32,
}
struct PulledCorner { worldPos: vec4f, uv: vec2f, matId: u32, triLocal: u32, valid: bool }

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(0) var srcDepthTex: texture_depth_2d;
@group(0) @binding(0) var srcTex2D: texture_2d<f32>;
@group(0) @binding(1) var dstHizMip: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var dstHizMip2: texture_storage_2d<r32float, write>;
@group(0) @binding(1) var dstColorMip: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(1) var<storage, read> physVerts: array<PhysVertex>;
@group(0) @binding(2) var<storage, read> corners: array<vec4u>;
@group(0) @binding(3) var<storage, read> indices: array<u32>;
@group(0) @binding(4) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(5) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(6) var<storage, read> boneMats: array<mat4x4f>;
@group(0) @binding(7) var<storage, read> drawQueue: array<vec2u>;
@group(0) @binding(8) var<uniform> materials: MaterialBuffer;
@group(0) @binding(9) var<uniform> lights: LightBuffer;

@group(0) @binding(1) var<storage, read> candQueueRead: array<vec2u>;
@group(0) @binding(2) var<storage, read> meshes: array<MeshMeta>;
@group(0) @binding(3) var<storage, read> boneBounds: array<BoneBound>;
@group(0) @binding(7) var<storage, read_write> visOutQueue: array<vec2u>;
@group(0) @binding(8) var<storage, read_write> ctrlArgs: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> candQueueWrite: array<vec2u>;
@group(0) @binding(10) var<storage, read_write> dispatchArgs: array<u32>;
@group(0) @binding(11) var hizPyramid: texture_2d<f32>;

@group(1) @binding(0) var<uniform> cascadeParam: vec4u;
@group(1) @binding(0) var visBufferTex: texture_2d<u32>;
@group(1) @binding(1) var texArray: texture_2d_array<f32>;
@group(1) @binding(2) var texSampler: sampler;
@group(1) @binding(3) var shadowArray: texture_depth_2d_array;
@group(1) @binding(4) var shadowSampler: sampler_comparison;
@group(1) @binding(5) var<storage, read> clusterData: array<vec4f>;
@group(1) @binding(6) var envCube: texture_cube_array<f32>;
@group(1) @binding(7) var envSampler: sampler;
@group(1) @binding(8) var<uniform> envP: array<vec4f, 108>;
@group(1) @binding(9) var shTexR: texture_3d<f32>;
@group(1) @binding(10) var shTexG: texture_3d<f32>;
@group(1) @binding(11) var shTexB: texture_3d<f32>;
@group(1) @binding(12) var spotShadowArray: texture_depth_2d_array;

${WGSL_OCT_NORMAL}
${WGSL_LIGHTING}

fn unpackSnorm8(val: u32) -> f32 {
  let byteVal = i32(val & 255u);
  return f32(select(byteVal, byteVal - 256, byteVal >= 128)) / 127.0;
}

fn matDeterminant3x3(m: mat4x4f) -> f32 {
  return dot(m[0].xyz, cross(m[1].xyz, m[2].xyz));
}

fn evalSkinMatrix(vert: PhysVertex, skinOffset: u32) -> mat4x4f {
  if (skinOffset == ~0u) {
    return mat4x4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
  }
  var blended = mat4x4f();
  for (var k = 0u; k < 4u; k++) {
    let weight = f32((vert.weights >> (k * 8u)) & 255u) / 255.0;
    if (weight > 0.0) {
      blended += boneMats[skinOffset + ((vert.joints >> (k * 8u)) & 255u)] * weight;
    }
  }
  return blended;
}

fn sampleTexGrad(uv: vec2f, layer: i32, ddx: vec2f, ddy: vec2f) -> vec4f {
  return textureSampleGrad(texArray, texSampler, uv, layer, ddx, ddy);
}

@compute @workgroup_size(64)
fn instance_cull_cs(@builtin(global_invocation_id) gid: vec3u) {
  let instId = gid.x;
  if (instId >= frame.counts.x) { return; }
  let inst = instances[instId];
  if ((inst.info.w & 1u) == 0u) { return; }
  let mesh = meshes[inst.info.x];
  let worldCenter = (inst.model * vec4f(mesh.centerFlags.xyz, 1.0)).xyz;
  let maxScale = max(length(inst.model[0].xyz), max(length(inst.model[1].xyz), length(inst.model[2].xyz)));
  let dist = length(frame.camPosTime.xyz - worldCenter);
  let projFocalY = length(vec3f(frame.viewProj[0].y, frame.viewProj[1].y, frame.viewProj[2].y));
  let lensScale = clamp(projFocalY / 2.42, 1.0, 1.42);
  if (mesh.lodStarts.w != ~0u && inst.info.y == ~0u && dist >= mesh.lodRadii.z * maxScale * lensScale) {
    atomicAdd(&ctrlArgs[23], 1u);
    return;
  }
  let errThresholdPx = max(0.5, f32((frame.hizInfo.y >> 8u) & 255u) * 0.1);
  let pxPerMeter = (frame.screenParams.y * projFocalY * 0.5) / max(dist - mesh.lodRadii.w * maxScale, 0.25);
  var lod = 0u;
  if (mesh.lodCounts.w > 1u && mesh.lodRadii.x * maxScale * pxPerMeter < errThresholdPx) { lod = 1u; }
  if (mesh.lodCounts.w > 2u && mesh.lodRadii.y * maxScale * pxPerMeter < errThresholdPx) { lod = 2u; }
  atomicAdd(&ctrlArgs[20u + lod], 1u);
  let clStart = mesh.lodStarts[lod];
  let clCount = mesh.lodCounts[lod];
  let baseSlot = atomicAdd(&ctrlArgs[15], clCount);
  for (var c = 0u; c < clCount; c++) {
    let slot = baseSlot + c;
    if (slot < frame.hizInfo.w) { candQueueWrite[slot] = vec2u(instId, clStart + c); }
  }
}

@compute @workgroup_size(1)
fn prepare_p1_cs() {
  let count = min(atomicLoad(&ctrlArgs[15]), frame.hizInfo.w);
  atomicStore(&ctrlArgs[15], count);
  let groups = (count + 63u) / 64u;
  dispatchArgs[0] = groups; dispatchArgs[1] = 1u; dispatchArgs[2] = 1u;
  dispatchArgs[6] = groups; dispatchArgs[7] = 1u; dispatchArgs[8] = 1u;
}

@compute @workgroup_size(1)
fn prepare_p2_cs() {
  let count = min(atomicLoad(&ctrlArgs[19]), frame.hizInfo.w);
  atomicStore(&ctrlArgs[19], count);
  dispatchArgs[3] = (count + 63u) / 64u; dispatchArgs[4] = 1u; dispatchArgs[5] = 1u;
}

fn transformAabb(m: mat4x4f, minLocal: vec3f, maxLocal: vec3f) -> WorldAABB {
  let center = (minLocal + maxLocal) * 0.5;
  let extent = (maxLocal - minLocal) * 0.5;
  let worldCenter = (m * vec4f(center, 1.0)).xyz;
  let worldExtent = abs(m[0].xyz) * extent.x + abs(m[1].xyz) * extent.y + abs(m[2].xyz) * extent.z;
  return WorldAABB(worldCenter - worldExtent, worldCenter + worldExtent);
}

fn computeClusterWorldAabb(inst: InstanceData, cl: ClusterMeta) -> WorldAABB {
  let skinOffset = inst.info.y;
  let activeBoneCount = cl.counts.w;
  if (skinOffset == ~0u || activeBoneCount == 0u) {
    return transformAabb(inst.model, cl.aabbMinTri.xyz, cl.aabbMaxMat.xyz);
  }
  var minPos = vec3f(1e20);
  var maxPos = vec3f(-1e20);
  for (var i = 0u; i < activeBoneCount; i++) {
    let bound = boneBounds[cl.counts.z + i];
    let boneWorld = transformAabb(inst.model * boneMats[skinOffset + bitcast<u32>(bound.minBone.w)], bound.minBone.xyz, bound.maxPad.xyz);
    minPos = min(minPos, boneWorld.minPos);
    maxPos = max(maxPos, boneWorld.maxPos);
  }
  return WorldAABB(minPos, maxPos);
}

fn passesFrustum(bounds: WorldAABB) -> bool {
  for (var i = 0u; i < 6u; i++) {
    let plane = frame.frustumPlanes[i];
    let pVert = vec3f(
      select(bounds.minPos.x, bounds.maxPos.x, plane.x >= 0.0),
      select(bounds.minPos.y, bounds.maxPos.y, plane.y >= 0.0),
      select(bounds.minPos.z, bounds.maxPos.z, plane.z >= 0.0),
    );
    if (dot(plane.xyz, pVert) + plane.w < 0.0) { return false; }
  }
  return true;
}

fn isBackfaceConeCulled(inst: InstanceData, cl: ClusterMeta, bounds: WorldAABB) -> bool {
  if (inst.info.y != ~0u || cl.extra.y != 0u) { return false; }
  let len0 = dot(inst.model[0].xyz, inst.model[0].xyz);
  let len1 = dot(inst.model[1].xyz, inst.model[1].xyz);
  let len2 = dot(inst.model[2].xyz, inst.model[2].xyz);
  if (matDeterminant3x3(inst.model) <= 0.0 || max(len0, max(len1, len2)) > min(len0, min(len1, len2)) * 1.02) {
    return false;
  }
  let packedCone = cl.counts.y;
  let rawCutoff = i32((packedCone >> 24u) & 255u);
  let cutoffI8 = select(rawCutoff, rawCutoff - 256, rawCutoff >= 128);
  if (cutoffI8 >= 127) { return false; }
  let worldAxis = normalize((inst.model * vec4f(unpackSnorm8(packedCone), unpackSnorm8(packedCone >> 8u), unpackSnorm8(packedCone >> 16u), 0.0)).xyz);
  let center = (bounds.minPos + bounds.maxPos) * 0.5;
  let radius = length(bounds.maxPos - center);
  let toCam = frame.camPosTime.xyz - center;
  let dist = length(toCam);
  if (dist <= radius * 1.05) { return false; }
  return dot(toCam, worldAxis) < -(f32(cutoffI8) / 127.0 * dist + radius);
}

fn aabbCorner(bounds: WorldAABB, cornerIdx: u32) -> vec3f {
  return vec3f(
    select(bounds.minPos.x, bounds.maxPos.x, (cornerIdx & 1u) != 0u),
    select(bounds.minPos.y, bounds.maxPos.y, (cornerIdx & 2u) != 0u),
    select(bounds.minPos.z, bounds.maxPos.z, (cornerIdx & 4u) != 0u),
  );
}

fn isHizOccluded(bounds: WorldAABB, vp: mat4x4f) -> bool {
  let hizW = f32(frame.counts.z);
  let hizH = f32(frame.counts.w);
  if (hizW < 2.0 || hizH < 2.0) { return false; }
  var uvMin = vec2f(1.0);
  var uvMax = vec2f(0.0);
  var maxReverseZ = 0.0;
  for (var c = 0u; c < 8u; c++) {
    let clip = vp * vec4f(aabbCorner(bounds, c), 1.0);
    if (clip.w <= 0.05 || clip.z >= clip.w) { return false; }
    let ndc = clip.xyz / clip.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    uvMin = min(uvMin, uv);
    uvMax = max(uvMax, uv);
    maxReverseZ = max(maxReverseZ, ndc.z);
  }
  uvMin = clamp(uvMin, vec2f(0.0), vec2f(1.0));
  uvMax = clamp(uvMax, vec2f(0.0), vec2f(1.0));
  let mip = clamp(i32(ceil(log2(max(1.0, max((uvMax.x - uvMin.x) * hizW, (uvMax.y - uvMin.y) * hizH))))), 0, i32(frame.hizInfo.x) - 1);
  let mipDim = vec2i(max(vec2u(1u), frame.counts.zw >> vec2u(u32(mip))));
  let q0 = clamp(vec2i(floor(uvMin * vec2f(mipDim))), vec2i(0), mipDim - vec2i(1));
  let q1 = clamp(vec2i(floor(uvMax * vec2f(mipDim))), vec2i(0), mipDim - vec2i(1));
  let hizDepth = min(
    min(textureLoad(hizPyramid, q0, mip).r, textureLoad(hizPyramid, vec2i(q1.x, q0.y), mip).r),
    min(textureLoad(hizPyramid, vec2i(q0.x, q1.y), mip).r, textureLoad(hizPyramid, q1, mip).r),
  );
  return maxReverseZ + 0.0001 < hizDepth;
}

fn allocBoundedSlot(counterIdx: u32, capacity: u32) -> u32 {
  let slot = atomicAdd(&ctrlArgs[counterIdx], 1u);
  if (slot >= capacity) { atomicMin(&ctrlArgs[counterIdx], capacity); }
  return slot;
}

@compute @workgroup_size(64)
fn cluster_cull_p1_cs(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= atomicLoad(&ctrlArgs[15])) { return; }
  let pair = candQueueRead[idx];
  let inst = instances[pair.x];
  let cl = clusters[pair.y];
  let alphaMode = cl.extra.y;
  if (alphaMode == 2u) { return; }
  let bounds = computeClusterWorldAabb(inst, cl);
  if (!passesFrustum(bounds) || isBackfaceConeCulled(inst, cl, bounds)) {
    atomicAdd(&ctrlArgs[25], 1u);
    return;
  }
  let totalCap = frame.hizInfo.z;
  let maskCap = totalCap >> 3u;
  let p2Cap = totalCap >> 2u;
  let p1Cap = totalCap - maskCap - p2Cap;
  if (alphaMode == 1u) {
    let slot = allocBoundedSlot(29u, maskCap);
    if (slot < maskCap) { visOutQueue[totalCap - maskCap + slot] = pair; }
    return;
  }
  if (isHizOccluded(bounds, frame.prevViewProj)) {
    let slot = allocBoundedSlot(19u, frame.hizInfo.w);
    if (slot < frame.hizInfo.w) { visOutQueue[totalCap + slot] = pair; }
    atomicAdd(&ctrlArgs[24], 1u);
    return;
  }
  let slot = allocBoundedSlot(1u, p1Cap);
  if (slot < p1Cap) { visOutQueue[slot] = pair; }
}

@compute @workgroup_size(64)
fn cluster_cull_p2_cs(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= atomicLoad(&ctrlArgs[19])) { return; }
  let totalCap = frame.hizInfo.z;
  let maskCap = totalCap >> 3u;
  let p2Cap = totalCap >> 2u;
  let p1Cap = totalCap - maskCap - p2Cap;
  let pair = visOutQueue[totalCap + idx];
  let bounds = computeClusterWorldAabb(instances[pair.x], clusters[pair.y]);
  if (!isHizOccluded(bounds, frame.viewProj)) {
    let slot = allocBoundedSlot(5u, p2Cap);
    if (slot < p2Cap) { visOutQueue[p1Cap + slot] = pair; }
    atomicAdd(&ctrlArgs[26], 1u);
  }
}

@compute @workgroup_size(64)
fn shadow_cull_cs(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= atomicLoad(&ctrlArgs[15])) { return; }
  let pair = candQueueRead[idx];
  let inst = instances[pair.x];
  if ((inst.info.w & 2u) == 0u) { return; }
  let cl = clusters[pair.y];
  let alphaMode = cl.extra.y;
  if (alphaMode == 2u) { return; }
  let bounds = computeClusterWorldAabb(inst, cl);
  let lightVP = frame.csmViewProj[cascadeParam.x];
  var lightMin = vec3f(1e9);
  var lightMax = vec3f(-1e9);
  for (var c = 0u; c < 8u; c++) {
    let lp = (lightVP * vec4f(aabbCorner(bounds, c), 1.0)).xyz;
    lightMin = min(lightMin, lp);
    lightMax = max(lightMax, lp);
  }
  if (lightMax.x < -1.0 || lightMin.x > 1.0 || lightMax.y < -1.0 || lightMin.y > 1.0 || lightMax.z < 0.0 || lightMin.z > 1.0) {
    return;
  }
  if (cascadeParam.x > 0u) {
    let ext = lightMax.xy - lightMin.xy;
    if (max(ext.x, ext.y) < 0.0022) { return; }
  }
  if (alphaMode == 1u) {
    let maskCounter = cascadeParam.y >> 16u;
    let slot = allocBoundedSlot(maskCounter, cascadeParam.w);
    if (slot < cascadeParam.w) { visOutQueue[frame.hizInfo.z + cascadeParam.z + slot] = pair; }
  } else {
    let opqCounter = cascadeParam.y & 0xffffu;
    let slot = allocBoundedSlot(opqCounter, cascadeParam.w);
    if (slot < cascadeParam.w) { visOutQueue[cascadeParam.z + slot] = pair; }
  }
}

@compute @workgroup_size(8, 8)
fn hiz_copy_cs(@builtin(global_invocation_id) gid: vec3u) {
  let dstDim = cascadeParam.zw;
  if (gid.x >= dstDim.x || gid.y >= dstDim.y) { return; }
  let srcDim = cascadeParam.xy;
  let q0 = (gid.xy * srcDim) / dstDim;
  let q1 = min(srcDim, max(q0 + vec2u(1u), ((gid.xy + vec2u(1u)) * srcDim + dstDim - vec2u(1u)) / dstDim));
  var minZ = 1.0;
  for (var y = q0.y; y < q1.y; y++) {
    for (var x = q0.x; x < q1.x; x++) { minZ = min(minZ, textureLoad(srcDepthTex, vec2u(x, y), 0)); }
  }
  textureStore(dstHizMip, gid.xy, vec4f(minZ));
}

@compute @workgroup_size(8, 8)
fn hiz_reduce_cs(@builtin(global_invocation_id) gid: vec3u) {
  let dstDim = cascadeParam.zw;
  if (gid.x >= dstDim.x || gid.y >= dstDim.y) { return; }
  let srcDim = cascadeParam.xy;
  let p0 = gid.xy * 2u;
  let p1 = min(srcDim, select(p0 + vec2u(2u), srcDim, gid.xy + vec2u(1u) == dstDim));
  var minZ = 1.0;
  for (var y = p0.y; y < p1.y; y++) {
    for (var x = p0.x; x < p1.x; x++) { minZ = min(minZ, textureLoad(srcTex2D, vec2u(x, y), 0).r); }
  }
  textureStore(dstHizMip, gid.xy, vec4f(minZ));
}

var<workgroup> hizTile: array<f32, 64>;

@compute @workgroup_size(8, 8)
fn hiz_reduce2_cs(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let dstDim = cascadeParam.zw;
  let srcDim = cascadeParam.xy;
  var minZ = 1.0;
  if (gid.x < dstDim.x && gid.y < dstDim.y) {
    let p0 = gid.xy * 2u;
    let p1 = min(srcDim - vec2u(1u), p0 + vec2u(1u));
    minZ = min(
      min(textureLoad(srcTex2D, p0, 0).r, textureLoad(srcTex2D, vec2u(p1.x, p0.y), 0).r),
      min(textureLoad(srcTex2D, vec2u(p0.x, p1.y), 0).r, textureLoad(srcTex2D, p1, 0).r),
    );
    textureStore(dstHizMip, gid.xy, vec4f(minZ));
  }
  hizTile[lid.y * 8u + lid.x] = minZ;
  workgroupBarrier();
  if ((lid.x & 1u) == 0u && (lid.y & 1u) == 0u) {
    let d2 = gid.xy >> vec2u(1u);
    let dim2 = max(vec2u(1u), dstDim >> vec2u(1u));
    if (d2.x < dim2.x && d2.y < dim2.y) {
      let i0 = lid.y * 8u + lid.x;
      let m2 = min(min(hizTile[i0], hizTile[i0 + 1u]), min(hizTile[i0 + 8u], hizTile[i0 + 9u]));
      textureStore(dstHizMip2, d2, vec4f(m2));
    }
  }
}

@compute @workgroup_size(8, 8)
fn mip_gen_cs(@builtin(global_invocation_id) gid: vec3u) {
  let dstDim = textureDimensions(dstColorMip);
  if (gid.x >= dstDim.x || gid.y >= dstDim.y) { return; }
  let srcDim = textureDimensions(srcTex2D);
  let p = gid.xy * 2u;
  let q = min(p + vec2u(1u), srcDim - vec2u(1u));
  let avg = (textureLoad(srcTex2D, p, 0) + textureLoad(srcTex2D, vec2u(q.x, p.y), 0) + textureLoad(srcTex2D, vec2u(p.x, q.y), 0) + textureLoad(srcTex2D, q, 0)) * 0.25;
  textureStore(dstColorMip, gid.xy, avg);
}

fn pullCorner(queueSlot: u32, vertIdx: u32) -> PulledCorner {
  let pair = drawQueue[queueSlot];
  let inst = instances[pair.x];
  let cl = clusters[pair.y];
  let triLocal = vertIdx / 3u;
  if (triLocal >= bitcast<u32>(cl.aabbMinTri.w)) {
    return PulledCorner(vec4f(0.0), vec2f(0.0), 0u, 0u, false);
  }
  let vertInTri = vertIdx - triLocal * 3u;
  let flippedInTri = select(vertInTri, 3u - vertInTri, matDeterminant3x3(inst.model) < 0.0 && vertInTri > 0u);
  let corner = corners[indices[cl.counts.x + triLocal * 3u + flippedInTri]];
  let phys = physVerts[corner.x];
  var localPos = vec3f(phys.x, phys.y, phys.z);
  if (SKINNED && inst.info.y != ~0u) {
    localPos = (evalSkinMatrix(phys, inst.info.y) * vec4f(localPos, 1.0)).xyz;
  }
  let worldPos = inst.model * vec4f(localPos, 1.0);
  let matId = select(inst.info.z, bitcast<u32>(cl.aabbMaxMat.w), inst.info.z == ~0u);
  return PulledCorner(worldPos, bitcast<vec2f>(corner.zw), matId, triLocal, true);
}

@vertex
fn vis_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VisOut {
  let slot = cascadeParam.z + ii;
  let pulled = pullCorner(slot, vi);
  if (!pulled.valid) { return VisOut(vec4f(0.0), ~0u); }
  return VisOut(frame.viewProj * pulled.worldPos, (slot << 7u) | pulled.triLocal);
}

@fragment
fn vis_fs(inp: VisOut) -> @location(0) u32 { return inp.visId; }

@vertex
fn vis_mask_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VisMaskOut {
  let slot = cascadeParam.z + ii;
  let pulled = pullCorner(slot, vi);
  if (!pulled.valid) { return VisMaskOut(vec4f(0.0), ~0u, vec2f(0.0), 0u); }
  return VisMaskOut(frame.viewProj * pulled.worldPos, (slot << 7u) | pulled.triLocal, pulled.uv, pulled.matId);
}

@fragment
fn vis_mask_fs(inp: VisMaskOut) -> @location(0) u32 {
  let ddx = dpdx(inp.uv);
  let ddy = dpdy(inp.uv);
  let mat = materials.items[min(inp.matId, 255u)];
  var alpha = mat.baseColor.a;
  if (mat.texLayers.x >= 0) { alpha *= sampleTexGrad(inp.uv, mat.texLayers.x, ddx, ddy).a; }
  if (alpha < mat.pbrParams.z) { discard; }
  return inp.visId;
}

@vertex
fn shadow_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let pulled = pullCorner(cascadeParam.z + ii, vi);
  if (!pulled.valid) { return vec4f(0.0); }
  return frame.csmViewProj[cascadeParam.x] * pulled.worldPos;
}

@vertex
fn shadow_mask_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VisMaskOut {
  let pulled = pullCorner(cascadeParam.z + ii, vi);
  if (!pulled.valid) { return VisMaskOut(vec4f(0.0), 0u, vec2f(0.0), 0u); }
  return VisMaskOut(frame.csmViewProj[cascadeParam.x] * pulled.worldPos, 0u, pulled.uv, pulled.matId);
}

@fragment
fn shadow_mask_fs(inp: VisMaskOut, @builtin(front_facing) frontFacing: bool) {
  let ddx = dpdx(inp.uv);
  let ddy = dpdy(inp.uv);
  let mat = materials.items[min(inp.matId, 255u)];
  if ((mat.texLayers.w & 4) == 0 && !frontFacing) { discard; }
  var alpha = mat.baseColor.a;
  if (mat.texLayers.x >= 0) { alpha *= sampleTexGrad(inp.uv, mat.texLayers.x, ddx, ddy).a; }
  if (alpha < mat.pbrParams.z) { discard; }
}

@vertex
fn resolve_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1), 0.0, 1.0);
}

fn srgbToLinear(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(2.2)); }

fn decodeOctNormal(packedVal: u32) -> vec3f {
  var x = unpackSnorm8(packedVal);
  var y = unpackSnorm8(packedVal >> 8u);
  let z = 1.0 - abs(x) - abs(y);
  if (z < 0.0) {
    let ox = (1.0 - abs(y)) * select(-1.0, 1.0, x >= 0.0);
    y = (1.0 - abs(x)) * select(-1.0, 1.0, y >= 0.0);
    x = ox;
  }
  return normalize(vec3f(x, y, z));
}

fn decodeTangent(normal: vec3f, packedVal: u32) -> vec4f {
  let tanByte = (packedVal >> 16u) & 255u;
  let angle = (f32(tanByte & 127u) / 127.0) * 6.283185;
  let handedness = select(1.0, -1.0, (tanByte & 128u) != 0u);
  let signZ = select(-1.0, 1.0, normal.z >= 0.0);
  let a = -1.0 / (signZ + normal.z);
  let b = normal.x * normal.y * a;
  let tDir = normalize(vec3f(1.0 + signZ * normal.x * normal.x * a, signZ * b, -signZ * normal.x) * cos(angle) + vec3f(b, signZ + normal.y * normal.y * a, -normal.y) * sin(angle));
  return vec4f(tDir, handedness);
}

fn acesToSrgb(hdr: vec3f) -> vec3f {
  let mapped = clamp((hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(mapped, vec3f(1.0 / 2.4)) - 0.055, mapped * 12.92, mapped <= vec3f(0.0031308));
}

fn debugHashColor(id: u32) -> vec3f {
  var h = id * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  return vec3f(f32(h & 255u), f32((h >> 8u) & 255u), f32((h >> 16u) & 255u)) / 255.0;
}

fn perspInterpUv(lam1: f32, lam2: f32, invW0: f32, invW1: f32, invW2: f32, uv0: vec2f, uv1: vec2f, uv2: vec2f) -> vec2f {
  let lam0 = 1.0 - lam1 - lam2;
  return (uv0 * lam0 * invW0 + uv1 * lam1 * invW1 + uv2 * lam2 * invW2) / max(1e-8, lam0 * invW0 + lam1 * invW1 + lam2 * invW2);
}

// false in scenes without bones: even unused, the skinning code costs up to 2 ms per 3200x1800 frame on Apple M1 Pro
override SKINNED = true;

struct ResolveMRT {
  @location(0) color: vec4f,
  @location(1) normal: vec4f,
}

fn evalSkyOnly(fragCoord: vec4f) -> ResolveMRT {
  let hdrOut = (frame.hizInfo.y & 16u) != 0u;
  let ndcPos = vec2f(fragCoord.x * frame.screenParams.z * 2.0 - 1.0, 1.0 - fragCoord.y * frame.screenParams.w * 2.0);
  let wNear = frame.invViewProj * vec4f(ndcPos, 1.0, 1.0);
  let wFar = frame.invViewProj * vec4f(ndcPos, 0.001, 1.0);
  let skyCol = evalEnvSkyDir(normalize(wFar.xyz / wFar.w - wNear.xyz / wNear.w));
  var outCol = skyCol;
  if (!hdrOut) { outCol = acesToSrgb(skyCol); }
  return ResolveMRT(vec4f(outCol, 1.0), vec4f(128.0 / 255.0, 128.0 / 255.0, 1.0, 0.0));
}

@fragment
fn sky_only_fs(@builtin(position) fragCoord: vec4f) -> @location(0) vec4f {
  return evalSkyOnly(fragCoord).color;
}

@fragment
fn sky_only_mrt_fs(@builtin(position) fragCoord: vec4f) -> ResolveMRT {
  return evalSkyOnly(fragCoord);
}

fn evalResolveCore(fragCoord: vec4f) -> ResolveMRT {
  let visId = textureLoad(visBufferTex, vec2u(fragCoord.xy), 0).r;
  let modeFlags = frame.hizInfo.y;
  let debugMode = modeFlags & 15u;
  let hdrOut = (modeFlags & 16u) != 0u;
  let nrmDefault = vec4f(128.0 / 255.0, 128.0 / 255.0, 1.0, 0.0);
  let ndcPos = vec2f(fragCoord.x * frame.screenParams.z * 2.0 - 1.0, 1.0 - fragCoord.y * frame.screenParams.w * 2.0);
  if (visId == ~0u) {
    let wNear = frame.invViewProj * vec4f(ndcPos, 1.0, 1.0);
    let wFar = frame.invViewProj * vec4f(ndcPos, 0.001, 1.0);
    let skyCol = evalEnvSkyDir(normalize(wFar.xyz / wFar.w - wNear.xyz / wNear.w));
    var outSky = skyCol;
    if (!hdrOut) { outSky = acesToSrgb(skyCol); }
    return ResolveMRT(vec4f(outSky, 1.0), nrmDefault);
  }
  let pair = drawQueue[visId >> 7u];
  let inst = instances[pair.x];
  let cl = clusters[pair.y];
  let mat = materials.items[min(select(inst.info.z, bitcast<u32>(cl.aabbMaxMat.w), inst.info.z == ~0u), 255u)];
  let hasNrm = mat.texLayers.y >= 0;
  let baseIdx = cl.counts.x + (visId & 127u) * 3u;
  let col0 = inst.model[0].xyz;
  let col1 = inst.model[1].xyz;
  let col2 = inst.model[2].xyz;
  let cof0 = cross(col1, col2);
  let det = dot(col0, cof0);
  let detSign = select(1.0, -1.0, det < 0.0);
  let normalMat = mat3x3f(cof0 * detSign, cross(col2, col0) * detSign, cross(col0, col1) * detSign);
  let idx1Off = select(1u, 2u, det < 0.0);
  let c0 = corners[indices[baseIdx]];
  let c1 = corners[indices[baseIdx + idx1Off]];
  let c2 = corners[indices[baseIdx + (3u - idx1Off)]];
  let p0 = physVerts[c0.x];
  let p1 = physVerts[c1.x];
  let p2 = physVerts[c2.x];
  let skinOff = inst.info.y;
  let vn0 = decodeOctNormal(c0.y);
  let vn1 = decodeOctNormal(c1.y);
  let vn2 = decodeOctNormal(c2.y);
  var lp0 = vec3f(p0.x, p0.y, p0.z);
  var lp1 = vec3f(p1.x, p1.y, p1.z);
  var lp2 = vec3f(p2.x, p2.y, p2.z);
  var ln0 = vn0;
  var ln1 = vn1;
  var ln2 = vn2;
  var lt0 = vec3f(0.0);
  var lt1 = vec3f(0.0);
  var lt2 = vec3f(0.0);
  var tanHand = 1.0;
  if (hasNrm) {
    let t0 = decodeTangent(vn0, c0.y);
    lt0 = t0.xyz;
    tanHand = t0.w;
    lt1 = decodeTangent(vn1, c1.y).xyz;
    lt2 = decodeTangent(vn2, c2.y).xyz;
  }
  // Static meshes skip the three bone blends and nine 4x4 products (identity skin gives the same bits)
  if (SKINNED && skinOff != ~0u) {
    let skinM0 = evalSkinMatrix(p0, skinOff);
    let skinM1 = evalSkinMatrix(p1, skinOff);
    let skinM2 = evalSkinMatrix(p2, skinOff);
    lp0 = (skinM0 * vec4f(lp0, 1.0)).xyz;
    lp1 = (skinM1 * vec4f(lp1, 1.0)).xyz;
    lp2 = (skinM2 * vec4f(lp2, 1.0)).xyz;
    ln0 = (skinM0 * vec4f(ln0, 0.0)).xyz;
    ln1 = (skinM1 * vec4f(ln1, 0.0)).xyz;
    ln2 = (skinM2 * vec4f(ln2, 0.0)).xyz;
    if (hasNrm) {
      lt0 = (skinM0 * vec4f(lt0, 0.0)).xyz;
      lt1 = (skinM1 * vec4f(lt1, 0.0)).xyz;
      lt2 = (skinM2 * vec4f(lt2, 0.0)).xyz;
    }
  }
  let w0 = (inst.model * vec4f(lp0, 1.0)).xyz;
  let w1 = (inst.model * vec4f(lp1, 1.0)).xyz;
  let w2 = (inst.model * vec4f(lp2, 1.0)).xyz;
  let clip0 = frame.viewProj * vec4f(w0, 1.0);
  let clip1 = frame.viewProj * vec4f(w1, 1.0);
  let clip2 = frame.viewProj * vec4f(w2, 1.0);
  let invW0 = 1.0 / clip0.w;
  let invW1 = 1.0 / clip1.w;
  let invW2 = 1.0 / clip2.w;
  let ndc0 = clip0.xy * invW0;
  let edge0 = clip1.xy * invW1 - ndc0;
  let edge1 = clip2.xy * invW2 - ndc0;
  let edgeDet = edge0.x * edge1.y - edge0.y * edge1.x;
  let invDet = select(0.0, 1.0 / edgeDet, abs(edgeDet) > 1e-12);
  let delta = ndcPos - ndc0;
  let lam1 = (delta.x * edge1.y - delta.y * edge1.x) * invDet;
  let lam2 = (edge0.x * delta.y - edge0.y * delta.x) * invDet;
  let lam0 = 1.0 - lam1 - lam2;
  let weightSum = max(1e-8, lam0 * invW0 + lam1 * invW1 + lam2 * invW2);
  let bary0 = lam0 * invW0 / weightSum;
  let bary1 = lam1 * invW1 / weightSum;
  let bary2 = lam2 * invW2 / weightSum;
  let uv0 = bitcast<vec2f>(c0.zw);
  let uv1 = bitcast<vec2f>(c1.zw);
  let uv2 = bitcast<vec2f>(c2.zw);
  let uv = uv0 * bary0 + uv1 * bary1 + uv2 * bary2;
  let stepX = invDet * 2.0 * frame.screenParams.z;
  let stepY = invDet * 2.0 * frame.screenParams.w;
  let ddxUv = perspInterpUv(lam1 + edge1.y * stepX, lam2 - edge0.y * stepX, invW0, invW1, invW2, uv0, uv1, uv2) - uv;
  let ddyUv = perspInterpUv(lam1 + edge1.x * stepY, lam2 - edge0.x * stepY, invW0, invW1, invW2, uv0, uv1, uv2) - uv;
  let worldPos = w0 * bary0 + w1 * bary1 + w2 * bary2;
  var N = normalize(normalMat * (ln0 * bary0 + ln1 * bary1 + ln2 * bary2));
  var albedo = mat.baseColor.rgb;
  if (mat.texLayers.x >= 0) { albedo *= srgbToLinear(sampleTexGrad(uv, mat.texLayers.x, ddxUv, ddyUv).rgb); }
  if (hasNrm) {
    var T = normalize((inst.model * vec4f(lt0 * bary0 + lt1 * bary1 + lt2 * bary2, 0.0)).xyz);
    T = normalize(T - N * dot(N, T));
    let B = cross(N, T) * (tanHand * detSign);
    let nTex = sampleTexGrad(uv, mat.texLayers.y, ddxUv, ddyUv);
    let nXY = (select(nTex.xy, vec2f(nTex.a, nTex.g), (modeFlags & 32u) != 0u) * 2.0 - 1.0) * mat.pbrParams.y;
    N = normalize(T * nXY.x + B * nXY.y + N * sqrt(max(0.0, 1.0 - dot(nXY, nXY))));
  }
  var ao = 1.0;
  var roughness = mat.emissiveRough.w;
  var metallic = mat.pbrParams.x;
  if (mat.texLayers.z >= 0) {
    let orm = sampleTexGrad(uv, mat.texLayers.z, ddxUv, ddyUv);
    ao = orm.r;
    roughness = clamp(roughness * orm.g, 0.04, 1.0);
    metallic = clamp(metallic * orm.b, 0.0, 1.0);
  }
  var emissive = mat.emissiveRough.rgb;
  let emissiveLayer = (mat.texLayers.w >> 3) - 1;
  if (emissiveLayer >= 0) { emissive *= srgbToLinear(sampleTexGrad(uv, emissiveLayer, ddxUv, ddyUv).rgb); }
  let viewDist = length(frame.camPosTime.xyz - worldPos);
  let cascadeLayer = selectCsmCascade(viewDist);
  let V = (frame.camPosTime.xyz - worldPos) / max(viewDist, 1e-4);
  let rawClearcoat = clamp(mat.pbrParams.w, 0.0, 2.0);
  let clearcoat = min(rawClearcoat, 1.0);
  let nv = clamp(dot(N, V), 0.0, 1.0);
  let omNv = 1.0 - nv;
  let ccF0Core = mix(0.08, 0.28, clamp(rawClearcoat - 1.0, 0.0, 1.0));
  let ccFresnel = clearcoat * (ccF0Core + (1.0 - ccF0Core) * omNv * omNv * omNv * omNv);
  let baseCoatScale = 1.0 - ccFresnel * 0.50;
  let iblOut = evalUnifiedIbl(worldPos, N, V, albedo, roughness, metallic, ao, rawClearcoat, 0.0);
  let nrmPacked = vec4f(encodeNormalOctY(N), select(roughness, 0.045, clearcoat > 0.05), iblOut.a);
  if (debugMode == 1u) { return ResolveMRT(vec4f(debugHashColor(pair.y * 19u + pair.x * 7u), 1.0), nrmPacked); }
  if (debugMode == 2u) { return ResolveMRT(vec4f(N * 0.5 + 0.5, 1.0), nrmPacked); }
  if (debugMode == 3u) { return ResolveMRT(vec4f(mix(albedo, array<vec3f, 3>(vec3f(1, 0.35, 0.2), vec3f(0.2, 0.9, 0.3), vec3f(0.2, 0.5, 1))[cascadeLayer], 0.45), 1.0), nrmPacked); }
  if (debugMode == 4u) { return ResolveMRT(vec4f(mix(albedo, array<vec3f, 3>(vec3f(0.14, 0.9, 0.38), vec3f(0.98, 0.8, 0.14), vec3f(0.98, 0.32, 0.12))[min(cl.extra.z, 2u)], 0.62), 1.0), nrmPacked); }
  let L = normalize(frame.sunDirInt.xyz);
  var sunBrdf = evalGgxBrdf(N, V, L, albedo, roughness, metallic) * baseCoatScale;
  if (clearcoat > 0.01) { sunBrdf += vec3f(clearcoat * evalClearcoatSpec(N, V, L)); }
  // Alpha-tested double-sided dielectrics (leaves, needles) also pass sunlight through
  if ((mat.texLayers.w & 7) == 5 && metallic < 0.2) { sunBrdf += evalFoliageTransmission(N, V, L, albedo); }
  // Surfaces facing away from the sun get zero sun: skip the 8 shadow taps there
  var radiance = vec3f(0.0);
  if (any(sunBrdf > vec3f(0.0))) {
    radiance = sunBrdf * (frame.sunColorAmb.rgb * frame.sunDirInt.w * sampleCsmShadow(worldPos, N, L, viewDist, fragCoord.xy, 8));
  }
  radiance += evalDirectLocalLights(worldPos, N, V, albedo, roughness, metallic, baseCoatScale, fragCoord.xy, 64u);
  radiance += iblOut.rgb + emissive;
  let fogT = select(clamp((viewDist - 135.0) / 400.0, 0.0, 0.85), 0.0, (modeFlags & 64u) != 0u);
  if (fogT > 0.001) { radiance = mix(radiance, evalEnvSkyDir(-V), fogT * fogT); }
  // HDR alpha: diffuse albedo luminance after fog, read by the GI pass
  if (hdrOut) {
    return ResolveMRT(vec4f(radiance, dot(albedo, vec3f(0.2126, 0.7152, 0.0722)) * (1.0 - metallic) * (1.0 - fogT * fogT)), nrmPacked);
  }
  return ResolveMRT(vec4f(acesToSrgb(radiance), 1.0), nrmPacked);
}

@fragment
fn resolve_fs(@builtin(position) fragCoord: vec4f) -> @location(0) vec4f {
  return evalResolveCore(fragCoord).color;
}

@fragment
fn resolve_mrt_fs(@builtin(position) fragCoord: vec4f) -> ResolveMRT {
  return evalResolveCore(fragCoord);
}
`;
