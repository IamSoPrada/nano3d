/**
 * Nano3D Module: 3D Froxel Clustered Forward+/Deferred Lighting (`@iamsopradayou/nano3d/clustered-lights`).
 *
 * - 16x9x24 logarithmic 3D view-frustum cluster grid (3,456 froxels) supporting 1,000+ dynamic point & cone spotlights.
 * - Single packed storage buffer (`header + per-froxel counts + packed u16 light lists + light records`) fitting inside
 *   WebGPU 1.0's 8-storage-buffer fragment limit alongside Nano3D's 7 visibility-buffer geometry bindings.
 * - Workgroup-cached GPU compute culling (`@workgroup_size(64)`, zero atomics) combining exact view-space sphere-AABB
 *   intersection with Bart Wronski's analytic sphere-cone rejection for downward streetlamps and forward car headlights.
 * - Preserves `renderer.lights` index order (`0..N`) and degrades seamlessly to the 64-light UBO path when disabled.
 */

const SHADER_CLUSTER_CULL = /* wgsl */ `
struct CullUniforms {
  view: mat4x4f,
  projInfo: vec4f,  // x=1/proj[0], y=1/proj[5], z=jitX, w=jitY
  gridInfo: vec4u,  // x=gridX, y=gridY, z=gridZ, w=maxPerCluster
  sliceInfo: vec4f, // x=zNear, y=zFar, z=sliceRatio, w=0
  bufInfo: vec4u,   // x=indexBaseWord, y=lightBaseWord, z=totalLights, w=wordsPerCluster
}

@group(0) @binding(0) var<uniform> cull: CullUniforms;
@group(0) @binding(1) var<storage, read_write> clusterWords: array<u32>;

var<workgroup> wgPosRad: array<vec4f, 64>;
var<workgroup> wgCone: array<vec4f, 64>;
var<workgroup> wgSin: array<f32, 64>;

@compute @workgroup_size(64)
fn cluster_cull_cs(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lid: u32,
) {
  let gx = cull.gridInfo.x;
  let gy = cull.gridInfo.y;
  let gz = cull.gridInfo.z;
  let maxPer = cull.gridInfo.w;
  let numClusters = gx * gy * gz;
  let cid = gid.x;
  let inBounds = cid < numClusters;

  let indexBaseWord = cull.bufInfo.x;
  let lightBaseWord = cull.bufInfo.y;
  let totalLights = cull.bufInfo.z;
  let wordsPerCluster = cull.bufInfo.w;

  var aabbMin = vec3f(0.0);
  var aabbMax = vec3f(0.0);
  var fCenter = vec3f(0.0);
  var fRad = 0.0;

  if (inBounds) {
    let gxy = gx * gy;
    let sz = cid / gxy;
    let rem = cid - sz * gxy;
    let ty = rem / gx;
    let tx = rem - ty * gx;

    let ndcX0 = (f32(tx) / f32(gx)) * 2.0 - 1.0;
    let ndcX1 = (f32(tx + 1u) / f32(gx)) * 2.0 - 1.0;
    let ndcYTop = 1.0 - (f32(ty) / f32(gy)) * 2.0;
    let ndcYBot = 1.0 - (f32(ty + 1u) / f32(gy)) * 2.0;

    let rx0 = (ndcX0 - cull.projInfo.z) * cull.projInfo.x;
    let rx1 = (ndcX1 - cull.projInfo.z) * cull.projInfo.x;
    let ry0 = (ndcYBot - cull.projInfo.w) * cull.projInfo.y;
    let ry1 = (ndcYTop - cull.projInfo.w) * cull.projInfo.y;

    let zNear = cull.sliceInfo.x;
    let ratio = cull.sliceInfo.z;
    let d0 = select(0.0, zNear * pow(ratio, f32(sz)), sz > 0u);
    let d1 = select(cull.sliceInfo.y, zNear * pow(ratio, f32(sz + 1u)), sz + 1u < gz);

    let x0a = rx0 * d0; let x0b = rx0 * d1;
    let x1a = rx1 * d0; let x1b = rx1 * d1;
    let y0a = ry0 * d0; let y0b = ry0 * d1;
    let y1a = ry1 * d0; let y1b = ry1 * d1;

    aabbMin = vec3f(min(min(x0a, x0b), min(x1a, x1b)), min(min(y0a, y0b), min(y1a, y1b)), -d1);
    aabbMax = vec3f(max(max(x0a, x0b), max(x1a, x1b)), max(max(y0a, y0b), max(y1a, y1b)), -d0);
    fCenter = 0.5 * (aabbMin + aabbMax);
    fRad = 0.5 * length(aabbMax - aabbMin);
  }

  var count = 0u;
  var pendingLo = 0u;
  let outWordBase = indexBaseWord + cid * wordsPerCluster;

  for (var batchBase = 0u; batchBase < totalLights; batchBase += 64u) {
    let li = batchBase + lid;
    if (li < totalLights) {
      let wb = lightBaseWord + li * 12u;
      let px = bitcast<f32>(clusterWords[wb]);
      let py = bitcast<f32>(clusterWords[wb + 1u]);
      let pz = bitcast<f32>(clusterWords[wb + 2u]);
      let rad = bitcast<f32>(clusterWords[wb + 3u]);
      let spotOff = bitcast<f32>(clusterWords[wb + 7u]);
      let sdx = bitcast<f32>(clusterWords[wb + 8u]);
      let sdy = bitcast<f32>(clusterWords[wb + 9u]);
      let sdz = bitcast<f32>(clusterWords[wb + 10u]);

      let posView = (cull.view * vec4f(px, py, pz, 1.0)).xyz;
      wgPosRad[lid] = vec4f(posView, rad);

      let sVec = vec3f(sdx, sdy, sdz);
      let sScale = length(sVec);
      var cosOut = -1.0;
      var sinOut = 0.0;
      var dirView = vec3f(0.0, -1.0, 0.0);
      if (sScale > 1e-4) {
        let cVal = clamp(-spotOff / sScale, -1.0, 0.9999);
        if (cVal > 0.0) {
          cosOut = cVal;
          sinOut = sqrt(max(1.0 - cVal * cVal, 0.0));
          dirView = normalize((cull.view * vec4f(sVec / sScale, 0.0)).xyz);
        }
      }
      wgCone[lid] = vec4f(dirView, cosOut);
      wgSin[lid] = sinOut;
    }
    workgroupBarrier();

    if (inBounds && count < maxPer) {
      let batchCount = min(64u, totalLights - batchBase);
      for (var k = 0u; k < batchCount; k++) {
        let pr = wgPosRad[k];
        let closest = clamp(pr.xyz, aabbMin, aabbMax);
        let diff = closest - pr.xyz;
        if (dot(diff, diff) > pr.w * pr.w) { continue; }

        let cn = wgCone[k];
        if (cn.w > 0.0) {
          let dv = fCenter - pr.xyz;
          let vLen2 = dot(dv, dv);
          let v1Len = dot(dv, cn.xyz);
          let distCone = cn.w * sqrt(max(vLen2 - v1Len * v1Len, 0.0)) - v1Len * wgSin[k];
          if (distCone > fRad || v1Len > pr.w + fRad || v1Len < -fRad) { continue; }
        }

        let idx16 = (batchBase + k) & 0xffffu;
        if ((count & 1u) == 0u) {
          pendingLo = idx16;
        } else {
          clusterWords[outWordBase + (count >> 1u)] = pendingLo | (idx16 << 16u);
        }
        count += 1u;
        if (count >= maxPer) { break; }
      }
    }
    workgroupBarrier();
  }

  if (inBounds) {
    if ((count & 1u) == 1u) {
      clusterWords[outWordBase + (count >> 1u)] = pendingLo;
    }
    clusterWords[16u + cid] = count;
  }
}
`;

export class ClusteredLightsPlugin {
  constructor(opts = {}) {
    this.enabled = opts.enabled !== false;
    this.gridX = Math.max(4, opts.gridX ?? 16) | 0;
    this.gridY = Math.max(4, opts.gridY ?? 9) | 0;
    this.gridZ = Math.max(4, opts.gridZ ?? 24) | 0;
    this.maxPerCluster = Math.max(8, ((opts.maxPerCluster ?? 48) + 7) & ~7);
    this.maxLights = Math.max(64, Math.min(16384, opts.maxLights ?? 2048)) | 0;
    this.maxActiveLights = Math.max(16, Math.min(this.maxLights, opts.maxActiveLights ?? this.maxLights)) | 0;
    this.priorityCount = opts.priorityCount ?? 16;
    this.zNear = Math.max(0.05, opts.zNear ?? 0.25);
    this.zFar = Math.max(this.zNear + 10, opts.zFar ?? 420.0);

    this.numClusters = this.gridX * this.gridY * this.gridZ;
    this.vec4PerCluster = this.maxPerCluster >>> 3;
    const countVec4s = Math.ceil(this.numClusters / 4);
    this.indexBaseVec4 = 4 + countVec4s;
    this.lightBaseVec4 = this.indexBaseVec4 + this.numClusters * this.vec4PerCluster;
    this.totalVec4s = this.lightBaseVec4 + this.maxLights * 3;

    this.extraLights = [];
    this.packedLightData = new Float32Array(this.maxLights * 12);
    this.activeLightCount = 0;

    this._hdrBuf = new ArrayBuffer(64);
    this._hdrF32 = new Float32Array(this._hdrBuf);
    this._hdrU32 = new Uint32Array(this._hdrBuf);

    this._cullBuf = new ArrayBuffer(128);
    this._cullF32 = new Float32Array(this._cullBuf);
    this._cullU32 = new Uint32Array(this._cullBuf);

    this._candIdx = [];
    this._candDist2 = [];
  }

  addLight(opts) {
    const item = {
      position: [...(opts.position || [0, 0, 0])],
      color: [...(opts.color || [1, 1, 1])],
      intensity: opts.intensity ?? 10,
      radius: opts.radius ?? 20,
      dir: opts.dir ? [...opts.dir] : null,
      innerCos: opts.innerCos ?? -1,
      outerCos: opts.outerCos ?? -1,
      softBias: opts.softBias ?? 0.15,
    };
    this.extraLights.push(item);
    return item;
  }

  removeLight(item) {
    const idx = this.extraLights.indexOf(item);
    if (idx < 0) return false;
    this.extraLights.splice(idx, 1);
    return true;
  }

  clearExtraLights() {
    this.extraLights.length = 0;
  }

  setEnabled(flag) {
    const next = !!flag;
    if (this.enabled === next) return;
    this.enabled = next;
    if (this.r) {
      this.r.setClusterLightBuffer(next ? this.clusterBuf : null);
    }
  }

  _writeOneLight(out, slot, l) {
    const o = slot * 12;
    const p = l.position, c = l.color, inten = l.intensity;
    out[o] = p[0]; out[o + 1] = p[1]; out[o + 2] = p[2]; out[o + 3] = l.radius;
    out[o + 4] = c[0] * inten; out[o + 5] = c[1] * inten; out[o + 6] = c[2] * inten;

    let spotOffset = 1.0, sdx = 0.0, sdy = 0.0, sdz = 0.0;
    const dir = l.dir;
    const outerCos = l.outerCos ?? -1;
    if (dir && outerCos > -0.999) {
      const len = Math.hypot(dir[0], dir[1], dir[2]);
      if (len > 1e-5) {
        const innerCos = Math.max(outerCos + 1e-3, l.innerCos ?? (outerCos + 0.25));
        const spotScale = 1.0 / (innerCos - outerCos);
        spotOffset = -outerCos * spotScale;
        const k = spotScale / len;
        sdx = dir[0] * k; sdy = dir[1] * k; sdz = dir[2] * k;
      }
    }
    out[o + 7] = spotOffset;
    out[o + 8] = sdx; out[o + 9] = sdy; out[o + 10] = sdz;
    out[o + 11] = l.softBias ?? 0.15;
  }

  packSceneLights(rendererLights, camera, jitX = 0, jitY = 0) {
    const out = this.packedLightData;
    const cap = Math.min(this.maxLights, this.maxActiveLights);
    const v = camera?.view;
    const pr = camera?.proj;
    const invPx = pr && Math.abs(pr[0]) > 1e-5 ? 1.0 / pr[0] : 1.5;
    const invPy = pr && Math.abs(pr[5]) > 1e-5 ? 1.0 / pr[5] : 1.0;
    const normX = 1.0 / Math.hypot(1.0, invPx);
    const normY = 1.0 / Math.hypot(1.0, invPy);
    const zFar = this.zFar;

    const inFrustum = (l) => {
      if (!l || !(l.intensity > 0.005) || !(l.radius > 0.05)) return -1;
      if (!v) return 0;
      const px = l.position[0], py = l.position[1], pz = l.position[2], rad = l.radius;
      const vx = v[0] * px + v[4] * py + v[8] * pz + v[12];
      const vy = v[1] * px + v[5] * py + v[9] * pz + v[13];
      const vz = v[2] * px + v[6] * py + v[10] * pz + v[14];
      const depth = -vz;
      if (depth + rad < 0.0 || depth - rad > zFar) return -1;
      const vxJ = vx + jitX * vz;
      const vyJ = vy + jitY * vz;
      if ((Math.abs(vxJ) - invPx * Math.max(depth, 0.0)) * normX > rad * 1.08) return -1;
      if ((Math.abs(vyJ) - invPy * Math.max(depth, 0.0)) * normY > rad * 1.08) return -1;
      return vx * vx + vy * vy + vz * vz;
    };

    let n = 0;
    const prio = this.priorityCount;
    const rLen = rendererLights ? rendererLights.length : 0;
    const eLen = this.extraLights.length;
    const totalSrc = rLen + eLen;
    const getSrc = (i) => (i < rLen ? rendererLights[i] : this.extraLights[i - rLen]);

    // 1. Pack priority lights first in exact index order (player headlights, taillights, nitro, checkpoints)
    const prioEnd = Math.min(totalSrc, prio);
    for (let i = 0; i < prioEnd && n < cap; i++) {
      const l = getSrc(i);
      if (inFrustum(l) >= 0) {
        this._writeOneLight(out, n++, l);
      }
    }

    // 2. Collect remaining visible lights; sort by distance only if active lights exceed budget `cap`
    const cands = this._candIdx;
    const dists = this._candDist2;
    cands.length = 0;
    dists.length = 0;
    for (let i = prioEnd; i < totalSrc; i++) {
      const l = getSrc(i);
      const d2 = inFrustum(l);
      if (d2 >= 0) {
        cands.push(i);
        dists.push(d2);
      }
    }

    const remCap = cap - n;
    if (cands.length <= remCap) {
      for (let k = 0; k < cands.length; k++) {
        this._writeOneLight(out, n++, getSrc(cands[k]));
      }
    } else {
      const order = Array.from({ length: cands.length }, (_, k) => k);
      order.sort((a, b) => dists[a] - dists[b]);
      for (let k = 0; k < remCap; k++) {
        this._writeOneLight(out, n++, getSrc(cands[order[k]]));
      }
    }

    this.activeLightCount = n;
    return n;
  }

  async init(engine) {
    this.engine = engine;
    this.r = engine.renderer;
    const d = this.r.device;
    const U = GPUBufferUsage;

    this.clusterBuf = d.createBuffer({
      size: this.totalVec4s * 16,
      usage: U.STORAGE | U.COPY_DST,
    });
    this.cullUbo = d.createBuffer({
      size: 128,
      usage: U.UNIFORM | U.COPY_DST,
    });

    const m = d.createShaderModule({ label: 'clusterCull', code: SHADER_CLUSTER_CULL });
    const info = await m.getCompilationInfo();
    const errs = info.messages.filter((x) => x.type === 'error');
    if (errs.length) throw new Error('WGSL [clusterCull]: ' + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | '));

    this.pCull = await d.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: m, entryPoint: 'cluster_cull_cs' },
    });
    this.bgCull = this.r._bg(this.pCull, 0, [
      [0, this.cullUbo],
      [1, this.clusterBuf],
    ]);

    if (this.enabled) {
      this.r.setClusterLightBuffer(this.clusterBuf);
    }
  }

  onBeforeResolve(enc, _scene, camera) {
    if (!this.enabled || !this.pCull || !this.clusterBuf) return;
    const r = this.r;
    const q = r.device.queue;

    const pr = camera.proj;
    const v = camera.view;
    const invPx = Math.abs(pr[0]) > 1e-5 ? 1.0 / pr[0] : 1.5;
    const invPy = Math.abs(pr[5]) > 1e-5 ? 1.0 / pr[5] : 1.0;
    let jx = 0, jy = 0;
    const taa = r.plugins.find((p) => p.onResolveTAA && p.enabled !== false);
    if (taa) {
      jx = taa.curJitNdcX || 0;
      jy = taa.curJitNdcY || 0;
    }

    const activeCount = this.packSceneLights(r.lights, camera, jx, jy);

    const ratio = Math.pow(this.zFar / this.zNear, 1.0 / this.gridZ);
    const logScale = this.gridZ / Math.log(this.zFar / this.zNear);
    const logBias = -Math.log(this.zNear) * logScale;

    const hf = this._hdrF32, hu = this._hdrU32;
    hf[0] = this.gridX; hf[1] = this.gridY; hf[2] = this.gridZ; hf[3] = 1.0;
    hf[4] = this.zNear; hf[5] = logScale; hf[6] = logBias; hf[7] = this.zFar;
    hf[8] = -v[2]; hf[9] = -v[6]; hf[10] = -v[10]; hf[11] = 0.0;
    hu[12] = this.indexBaseVec4;
    hu[13] = this.lightBaseVec4;
    hu[14] = activeCount;
    hu[15] = this.vec4PerCluster;
    q.writeBuffer(this.clusterBuf, 0, this._hdrBuf);

    if (activeCount > 0) {
      q.writeBuffer(this.clusterBuf, this.lightBaseVec4 * 16, this.packedLightData, 0, activeCount * 12);
    }

    const cf = this._cullF32, cu = this._cullU32;
    cf.set(v, 0);
    cf[16] = invPx; cf[17] = invPy; cf[18] = jx; cf[19] = jy;
    cu[20] = this.gridX; cu[21] = this.gridY; cu[22] = this.gridZ; cu[23] = this.maxPerCluster;
    cf[24] = this.zNear; cf[25] = this.zFar; cf[26] = ratio; cf[27] = 0.0;
    cu[28] = this.indexBaseVec4 * 4;
    cu[29] = this.lightBaseVec4 * 4;
    cu[30] = activeCount;
    cu[31] = this.vec4PerCluster * 4;
    q.writeBuffer(this.cullUbo, 0, this._cullBuf);

    const cp = enc.beginComputePass();
    cp.setPipeline(this.pCull);
    cp.setBindGroup(0, this.bgCull);
    cp.dispatchWorkgroups(Math.ceil(this.numClusters / 64), 1, 1);
    cp.end();
  }

  dispose() {
    if (this.r?.clusterLightBuf === this.clusterBuf) {
      this.r.setClusterLightBuffer(null);
    }
    this.clusterBuf?.destroy();
    this.cullUbo?.destroy();
  }
}
