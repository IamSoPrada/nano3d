/**
 * TypeScript definitions for all Nano3D tree-shakeable Modern Game Pack & Phase-2 modules.
 */
import type { Camera, Nano3D, Nano3DPlugin, SceneSoA, Vec3, Vec4 } from './index.js';

export * from './index.js';

export interface CSMOptions {
  mapSize?: number;
  splits?: [number, number, number];
  backPadding?: number;
  cacheFarCascades?: boolean;
  maxCascadesPerFrame?: number;
  teleportDist?: number;
}
export declare class CSMPlugin implements Nano3DPlugin {
  mapSize: number;
  splits: [number, number, number];
  backPadding: number;
  cacheFarCascades: boolean;
  maxCascadesPerFrame: number;
  teleportDist: number;
  activeCascadeMask: number;
  stepIndex: number;
  constructor(opts?: CSMOptions);
  init(engine: Nano3D): Promise<void>;
  invalidate(): void;
}

export interface TransparentOptions {
  maxClusters?: number;
}
export declare class TransparentPlugin implements Nano3DPlugin {
  maxClusters: number;
  constructor(opts?: TransparentOptions);
  init(engine: Nano3D): Promise<void>;
  dispose(): void;
}

export interface ParticleOptions {
  maxParticles?: number;
  floorY?: number | false | null;
  softDistance?: number;
}
export interface ParticleEmitterConfig {
  position?: Vec3;
  radius?: number;
  velocity?: Vec3;
  spread?: number;
  colorStart?: Vec4;
  colorEnd?: Vec4;
  lifeMin?: number;
  lifeMax?: number;
  sizeStart?: number;
  sizeEnd?: number;
  gravity?: number;
  drag?: number;
  spawnProb?: number;
  active?: boolean;
}
export declare class ParticlePlugin implements Nano3DPlugin {
  maxParticles: number;
  floorY: number | false | null;
  softDistance: number;
  emitters: ParticleEmitterConfig[];
  constructor(opts?: ParticleOptions);
  init(engine: Nano3D): Promise<void>;
  addEmitter(cfg: ParticleEmitterConfig): ParticleEmitterConfig;
  removeEmitter(emitter: ParticleEmitterConfig | number): boolean;
  clearEmitters(): void;
  burst(position: Vec3, count?: number, color?: Vec3, speed?: number): void;
  dispose(): void;
}

export interface PostFXOptions {
  gtao?: boolean;
  contactShadows?: boolean;
  bloom?: boolean;
  fxaa?: boolean;
  aoRadius?: number;
  aoPower?: number;
  contactStrength?: number;
  bloomThreshold?: number;
  bloomKnee?: number;
  bloomIntensity?: number;
  exposure?: number;
  tonemap?: 'agx' | 'aces';
  fastMode?: boolean;
}
export declare class PostFXPlugin implements Nano3DPlugin {
  requiresHDR: true;
  gtao: boolean;
  contactShadows: boolean;
  bloom: boolean;
  fxaa: boolean;
  aoRadius: number;
  aoPower: number;
  contactStrength: number;
  bloomThreshold: number;
  bloomKnee: number;
  bloomIntensity: number;
  exposure: number;
  tonemap: 0 | 1;
  fastMode: boolean;
  constructor(opts?: PostFXOptions);
  init(engine: Nano3D): Promise<void>;
  setFastMode(enabled: boolean): void;
  dispose(): void;
}

export interface RaycastHit {
  id: number;
  distance: number;
  point: [number, number, number];
}
export declare class SpatialWorld {
  cellSize: number;
  bodies: Map<number, { id: number; cx: number; cy: number; cz: number; rx: number; ry: number; rz: number; layer: number }>;
  constructor(cellSize?: number);
  upsertAABB(id: number, cx: number, cy: number, cz: number, rx: number, ry: number, rz: number, layer?: number): void;
  remove(id: number): void;
  queryOverlaps(cx: number, cy: number, cz: number, rx: number, ry: number, rz: number, layerMask?: number): number[];
  raycast(ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, maxDist?: number, layerMask?: number): RaycastHit | null;
}

export interface CapsuleOptions {
  position?: Vec3;
  radius?: number;
  height?: number;
  stepHeight?: number;
  gravity?: number;
  jumpSpeed?: number;
  moveSpeed?: number;
  groundHeightFn?: (x: number, z: number) => number;
  layerMask?: number;
}
export declare class CapsuleController {
  world: SpatialWorld;
  position: Float32Array;
  velocity: Float32Array;
  radius: number;
  height: number;
  stepHeight: number;
  gravity: number;
  jumpSpeed: number;
  moveSpeed: number;
  grounded: boolean;
  constructor(world: SpatialWorld, opts?: CapsuleOptions);
  step(dt: number, wishX?: number, wishZ?: number, jumpPressed?: boolean): Float32Array;
}

export declare function syncRigidBodiesToSoA(
  pairs: Array<{ entityId: number; body: { translation(): { x: number; y: number; z: number }; rotation(): { x: number; y: number; z: number; w: number } } }>,
  sceneSoA: SceneSoA,
): void;

export declare class Audio3D {
  ctx: AudioContext | null;
  master: GainNode | null;
  masterGain: GainNode | null;
  muted: boolean;
  unlock(): AudioContext | null;
  setListener(camera: Camera): void;
  loadClip(name: string, url: string): Promise<AudioBuffer>;
  load(name: string, url: string): Promise<AudioBuffer>;
  play(
    name: string,
    position?: Vec3 | null,
    optsOrVol?: number | { volume?: number; loop?: boolean; rate?: number; refDistance?: number; maxDistance?: number },
    rate?: number,
  ): { src: AudioBufferSourceNode; panner: PannerNode | null; gain: GainNode } | null;
  playSynth(kind?: 'laser' | 'impact' | 'step' | 'explosion', position?: Vec3 | null, volume?: number): void;
  dispose(): void;
}

export interface GPUCompressOptions {
  format?: 'auto' | 'bc3' | 'bc1' | 'etc2';
}
export declare class GPUBlockCompressor implements Nano3DPlugin {
  activeFormat: string;
  bytesPerBlock: number;
  constructor(opts?: GPUCompressOptions);
  init(engine: Nano3D): Promise<void>;
  compressBitmapToLayer(bitmap: ImageBitmap, layer: number, usage?: number): void;
  dispose(): void;
}

export interface ImpostorOptions {
  grid?: number;
  atlasSize?: number;
  maxSlots?: number;
  maxInstances?: number;
}
export declare class ImpostorPlugin implements Nano3DPlugin {
  grid: number;
  atlasSize: number;
  maxSlots: number;
  maxInstances: number;
  constructor(opts?: ImpostorOptions);
  init(engine: Nano3D): Promise<void>;
  /** `detail: 2` doubles the pixels per side of every baked view and takes 4 atlas slots instead of 1. */
  bakeMesh(meshId: number, opts?: { switchDist?: number; detail?: number }): number;
  freeMesh(meshId: number): boolean;
  onMeshUnloaded(meshId: number): void;
  dispose(): void;
}

export interface GIOptions {
  enabled?: boolean;
  radius?: number;
  intensity?: number;
  multiBounce?: number;
  temporalAlpha?: number;
  maxBounceLum?: number;
  fastMode?: boolean;
  /** Keep fast mode on under the 'ultra' quality preset. Default true. */
  fastAtNativeRes?: boolean;
  /** Composite before the blended draws. Faster, but particles and OIT surfaces stop bouncing light. Default false. */
  beforeBlend?: boolean;
}
export declare class GIPlugin implements Nano3DPlugin {
  requiresHDR: true;
  enabled: boolean;
  radius: number;
  intensity: number;
  multiBounce: number;
  temporalAlpha: number;
  maxBounceLum: number;
  fastMode: boolean;
  fastAtNativeRes: boolean;
  beforeBlend: boolean;
  constructor(opts?: GIOptions);
  init(engine: Nano3D): Promise<void>;
  setFastMode(enabled: boolean): void;
  dispose(): void;
}

export type QualityPreset = 'auto' | 'performance' | 'balanced' | 'high' | 'ultra';
export interface QualityState {
  preset: QualityPreset;
  resolvedPreset: 'performance' | 'balanced' | 'high' | 'ultra';
  degradeLevel: number;
  isHiDPI: boolean;
  dpr: number;
  fastMode: boolean;
  renderScale: number;
  minScale: number;
  adaptiveDRS: boolean;
  targetFps: number;
  avgFps: number;
}
export interface QualityOptions {
  preset?: QualityPreset;
  adaptiveDRS?: boolean;
  targetFps?: number;
  minPixels?: number;
  fps120Pixels?: number;
  fps120CanvasPixels?: number;
  perfPixels?: number;
  balancedPixels?: number;
  balancedMaxPixels?: number;
  minScale?: number;
  maxScale?: number;
  stepDown?: number;
  stepUp?: number;
  sampleInterval?: number;
  cooldownSec?: number;
  hiDpiThreshold?: number;
  onChange?: (state: QualityState) => void;
}
export declare class QualityPlugin implements Nano3DPlugin {
  preset: QualityPreset;
  resolvedPreset: 'performance' | 'balanced' | 'high' | 'ultra';
  degradeLevel: number;
  adaptiveDRS: boolean;
  targetFps: number;
  minScale: number;
  maxScale: number;
  fastMode: boolean;
  avgFps: number;
  dpr: number;
  isHiDPI: boolean;
  onChange: ((state: QualityState) => void) | null;
  constructor(opts?: QualityOptions);
  init(engine: Nano3D): Promise<void>;
  setPreset(preset: QualityPreset): QualityState;
  setTargetFps(fps: number): QualityState;
  setFastMode(enabled: boolean): void;
  setAdaptiveDRS(enabled: boolean): void;
  getState(): QualityState;
  dispose(): void;
}

export interface TAAOptions {
  enabled?: boolean;
  historyWeight?: number;
  skinnedHistoryWeight?: number;
  teleportDist?: number;
  jitterScale?: number;
  motionBlur?: number;
}
export declare class TAAPlugin implements Nano3DPlugin {
  enabled: boolean;
  requiresHDR: true;
  requiresMotion: true;
  historyWeight: number;
  skinnedHistoryWeight: number;
  teleportDist: number;
  jitterScale: number;
  motionBlur: number;
  meshDepthTex: GPUTexture | null;
  velTex: GPUTexture | null;
  outputTex: GPUTexture | null;
  needsReset: boolean;
  constructor(opts?: TAAOptions);
  init(engine: Nano3D): Promise<void>;
  resetHistory(): void;
  dispose(): void;
}

export interface ClusteredLightEntry {
  position: number[];
  color: number[];
  intensity: number;
  radius: number;
  dir?: number[] | null;
  innerCos?: number;
  outerCos?: number;
  softBias?: number;
}
export interface ClusteredLightsOptions {
  enabled?: boolean;
  gridX?: number;
  gridY?: number;
  gridZ?: number;
  maxPerCluster?: number;
  maxLights?: number;
  maxActiveLights?: number;
  priorityCount?: number;
  zNear?: number;
  zFar?: number;
}
export declare class ClusteredLightsPlugin implements Nano3DPlugin {
  enabled: boolean;
  gridX: number;
  gridY: number;
  gridZ: number;
  maxPerCluster: number;
  maxLights: number;
  maxActiveLights: number;
  priorityCount: number;
  zNear: number;
  zFar: number;
  activeLightCount: number;
  extraLights: ClusteredLightEntry[];
  constructor(opts?: ClusteredLightsOptions);
  init(engine: Nano3D): Promise<void>;
  setEnabled(enabled: boolean): void;
  addLight(opts: Partial<ClusteredLightEntry> & { position: number[] }): ClusteredLightEntry;
  removeLight(item: ClusteredLightEntry): boolean;
  clearExtraLights(): void;
  dispose(): void;
}

export interface SSROptions {
  enabled?: boolean;
  maxSteps?: number;
  stepGrow?: number;
  maxStep?: number;
  maxDist?: number;
  maxRadiance?: number;
  minReflThreshold?: number;
  resolutionScale?: number;
  wetness?: number;
  allowDryClearcoat?: boolean;
  skyZenith?: number[] | Float32Array;
  skyHorizon?: number[] | Float32Array;
  skyGlow?: number[] | Float32Array;
}
export declare class SSRPlugin implements Nano3DPlugin {
  enabled: boolean;
  requiresHDR: true;
  requiresNormals: true;
  maxSteps: number;
  stepGrow: number;
  maxStep: number;
  maxDist: number;
  maxRadiance: number;
  minReflThreshold: number;
  resolutionScale: number;
  wetness: number;
  allowDryClearcoat: boolean;
  lastActive: boolean;
  indirectArgsBuf: GPUBuffer | null;
  constructor(opts?: SSROptions);
  init(engine: Nano3D): Promise<void>;
  setSkyColors(zenith?: ArrayLike<number>, horizon?: ArrayLike<number>, sunGlow?: ArrayLike<number>): void;
  setFastMode(fast: boolean): void;
  dispose(): void;
}

export interface VolumetricsOptions {
  enabled?: boolean;
  fogDensity?: number;
  fogBaseY?: number;
  fogHeightFalloff?: number;
  sunShaftStrength?: number;
  minFogTransmittance?: number;
  cloudCoverage?: number;
  cloudBottom?: number;
  cloudTop?: number;
  fogSteps?: number;
  cloudSteps?: number;
  cloudShadowSteps?: number;
  haloStrength?: number;
  maxHaloLights?: number;
  headlightStrength?: number;
  skyZenith?: number[] | Float32Array;
  skyHorizon?: number[] | Float32Array;
}
export declare class VolumetricsPlugin implements Nano3DPlugin {
  enabled: boolean;
  requiresHDR: true;
  replacesCoreFog: true;
  fogDensity: number;
  fogBaseY: number;
  fogHeightFalloff: number;
  sunShaftStrength: number;
  minFogTransmittance: number;
  cloudCoverage: number;
  cloudBottom: number;
  cloudTop: number;
  fogSteps: number;
  cloudSteps: number;
  cloudShadowSteps: number;
  haloStrength: number;
  maxHaloLights: number;
  activeHaloLights: number;
  headlightStrength: number;
  noiseTex: GPUTexture | null;
  volTex: GPUTexture | null;
  haloData: Float32Array;
  constructor(opts?: VolumetricsOptions);
  init(engine: Nano3D): Promise<void>;
  setSkyColors(zenith?: ArrayLike<number>, horizon?: ArrayLike<number>): void;
  setHeadlightPose(x: number, y: number, z: number, yaw: number, strength?: number): void;
  setFastMode(fast: boolean): void;
  packHaloLights(lights: Array<ClusteredLightEntry | null>, camPos: ArrayLike<number>): number;
  dispose(): void;
}

export interface EnvironmentProbeDef {
  p: Vec3;
  t?: [number, number];
  corridorHalfWidth?: number;
  corridorHalfLength?: number;
  corridorHeight?: number;
}
export interface LightGridOptions {
  minX?: number;
  maxX?: number;
  minZ?: number;
  maxZ?: number;
  stepXZ?: number;
  baseY?: number;
  yLevels?: number[];
  borderFade?: number;
  passes?: number;
  isPointValid?: (x: number, y: number, z: number) => boolean;
}
export interface LightGridStats {
  dims: [number, number, number];
  totalPoints: number;
  validPoints: number;
  invalidPoints: number;
  passes: number;
  pass1Ms: number;
  pass2Ms: number;
  totalMs: number;
  vramBytes: number;
  fullWorldDims: [number, number, number];
  fullWorldPoints: number;
  fullWorldVramMB: number;
  estimatedFullWorldBakeSec: number;
}
export interface EnvironmentOptions {
  enabled?: boolean;
  probeSize?: number;
  probeMips?: number;
  probes?: EnvironmentProbeDef[];
  corridorHalfWidth?: number;
  corridorHalfLength?: number;
  corridorHeight?: number;
  skyShaderWGSL?: string | null;
  skySource?: {
    baseAmbient?: number;
    noDiscStars?: boolean;
    setNoDiscStars?: (flag: boolean) => void;
    getBakeSkyParams?: () => Float32Array;
  } | null;
  getAnchor?: (() => Vec3) | null;
  getDynamicEntityIds?: (() => number[]) | null;
  restoreAfterBake?: (() => void) | null;
  skipDuringBake?: Array<Nano3DPlugin | null | undefined>;
  maxRadiance?: number;
  nearestImmediate?: number;
  giBlockScale?: number;
  spotShadowsMode?: 'ultra' | 'on' | 'off';
  getHeadlightIndices?: (() => number[]) | null;
  getStreetlampIndices?: (() => number[]) | null;
  getVehicleEntityIds?: (() => number[]) | null;
  getPlayerEntityIds?: (() => number[]) | null;
}
export declare class EnvironmentPlugin implements Nano3DPlugin {
  enabled: boolean;
  probeSize: number;
  probeMips: number;
  probeCount: number;
  live: boolean;
  probing: boolean;
  shGridEnabled: boolean;
  shGridStrength: number;
  giBlockScale: number;
  shGridStats: LightGridStats | null;
  spotShadowsMode: 'ultra' | 'on' | 'off';
  spotShadowsActive: boolean;
  lastBakeMs?: number;
  envTex: GPUTexture | null;
  envUbo: GPUBuffer | null;
  shTexR: GPUTexture | null;
  shTexG: GPUTexture | null;
  shTexB: GPUTexture | null;
  spotShadowTex: GPUTexture | null;
  constructor(opts?: EnvironmentOptions);
  init(engine: Nano3D): Promise<void>;
  getVramBytes(): number;
  setProbeSize(size: number): Promise<void>;
  bakeSkyLayer(): void;
  rebakeTimeOfDay(key?: string): void;
  bakeForKey(key: string): void;
  bakeAll(key?: string): Promise<number>;
  notifyWeather(weatherSig: number): void;
  bakeLightGrid(opts?: LightGridOptions): Promise<LightGridStats>;
  setLightGridEnabled(enabled: boolean): void;
  setGiBlockScale(scale: number): void;
  setSpotShadowsMode(mode: 'ultra' | 'on' | 'off'): void;
  invalidateStaticLampCache(): void;
  updateFrame(dt?: number): void;
  dispose(): void;
}

export interface InspectorOptions {
  open?: boolean;
  hotkey?: string;
  sampleEvery?: number;
}
export interface InspectorReport {
  open: boolean;
  hasTimestampQuery: boolean;
  totalProfiledGpuMs: number;
  passTimings: Record<string, number>;
  vram: {
    texturesMB: number;
    texturesUsedMB: number;
    savedTexMB: number;
    geometryMB: number;
    sceneQueuesMB: number;
    framebuffersMB: number;
    totalMB: number;
  };
  selectedEntity: number;
}
export declare class InspectorPlugin implements Nano3DPlugin {
  open: boolean;
  hotkey: string;
  passTimings: Record<string, number>;
  totalProfiledGpuMs: number;
  selectedEntity: number;
  constructor(opts?: InspectorOptions);
  init(engine: Nano3D): Promise<void>;
  toggle(force?: boolean): boolean;
  computeVramBreakdown(): InspectorReport['vram'];
  getReport(): InspectorReport;
  dispose(): void;
}

export interface VisEnrichOptions {
  enabled?: boolean;
  aoStrength?: number;
  giStrength?: number;
  sssStrength?: number;
  specularStrength?: number;
  emissiveBypass?: number;
  splitPos?: number;
}
export declare class VisEnrichPlugin implements Nano3DPlugin {
  name: string;
  requiresHDR: true;
  requiresNormals: true;
  enabled: boolean;
  aoStrength: number;
  giStrength: number;
  sssStrength: number;
  specularStrength: number;
  emissiveBypass: number;
  splitPos: number;
  ready: boolean;
  constructor(opts?: VisEnrichOptions);
  setMaterialMask(matId: number, weight: number): void;
  init(engine: Nano3D): Promise<void>;
  onResize(allocW: number, allocH: number): void;
  dispose(): void;
  destroy(): void;
}

export interface NeuralEnrichOptions {
  enabled?: boolean;
  weightsUrl?: string;
  metaUrl?: string;
  structure?: number;
  tone?: number;
  emissiveBypass?: number;
  splitPos?: number;
}
export declare class NeuralEnrichPlugin implements Nano3DPlugin {
  name: string;
  requiresHDR: true;
  requiresNormals: true;
  enabled: boolean;
  weightsUrl: string;
  metaUrl: string;
  structure: number;
  tone: number;
  emissiveBypass: number;
  splitPos: number;
  hasF16: boolean;
  ready: boolean;
  constructor(opts?: NeuralEnrichOptions);
  setMaterialMask(matId: number, weight: number): void;
  init(engine: Nano3D): Promise<void>;
  onResize(allocW: number, allocH: number): void;
  dispose(): void;
  destroy(): void;
}

export interface NeuralEnrichV2Options {
  enabled?: boolean;
  weightsUrl?: string;
  metaUrl?: string;
  structure?: number;
  tone?: number;
  emissiveBypass?: number;
  splitPos?: number;
}
export declare class NeuralEnrichV2Plugin implements Nano3DPlugin {
  name: string;
  requiresHDR: true;
  requiresNormals: true;
  enabled: boolean;
  weightsUrl: string;
  metaUrl: string;
  structure: number;
  tone: number;
  emissiveBypass: number;
  splitPos: number;
  hasF16: boolean;
  ready: boolean;
  constructor(opts?: NeuralEnrichV2Options);
  setMaterialMask(matId: number, weight: number): void;
  init(engine: Nano3D): Promise<void>;
  onResize(allocW: number, allocH: number): void;
  dispose(): void;
  destroy(): void;
}

/** Shared WGSL for plugins that shade like the engine. `WGSL_LIGHTING` already contains the cluster and cubemap parts. */
export declare const WGSL_OCT_NORMAL: string;
export declare const WGSL_CLUSTER_LIGHTS: string;
export declare const WGSL_ENV_CUBE: string;
export declare const WGSL_LIGHTING: string;

/** Column major matrix from position, quaternion and scale, written to `out` at offset `o`. */
export declare function mat4FromTRS(
  out: Float32Array, o: number, px: number, py: number, pz: number,
  qx: number, qy: number, qz: number, qw: number, sx: number, sy: number, sz: number,
): void;
/** Quaternion from Euler angles in radians, written to `out` at offset `o`. */
export declare function quatFromEulerYXZ(out: Float32Array, o: number, rx: number, ry: number, rz: number): void;
