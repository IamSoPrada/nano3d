/**
 * TypeScript definitions for Nano3D Core (`nano3d`).
 * Zero-WASM WebGPU-first 3D Game Engine.
 */

// Open interface stubs merge cleanly with `@webgpu/types` when installed and keep strict `tsc` green without it.
declare global {
  interface GPUDevice {}
  interface GPUBuffer {}
  interface GPUCanvasContext {}
  interface GPUTexture {}
  interface GPUTextureView {}
  interface GPUCommandEncoder {}
  interface GPUQuerySet {}
  interface GPUDeviceLostInfo {}
}

export type Vec2 = [number, number] | Float32Array;
export type Vec3 = [number, number, number] | Float32Array;
export type Vec4 = [number, number, number, number] | Float32Array;

export interface CameraOptions {
  fov?: number;
  near?: number;
  far?: number;
  aspect?: number;
  position?: Vec3;
  target?: Vec3;
  mode?: 'orbit' | 'fps';
  yaw?: number;
  pitch?: number;
  distance?: number;
  moveSpeed?: number;
}

export interface EngineOptions {
  maxEntities?: number;
  maxBones?: number;
  /** GPU cluster queue capacity (minimum 1024, default 262144). */
  maxClustersPerFrame?: number;
  texSize?: number;
  maxTexLayers?: number;
  renderScale?: number;
  minRenderPixels?: number;
  lodErrorPx?: number;
  shadowRadius?: number;
  maxFps?: number;
  maxCanvasPixels?: number;
  enableInput?: boolean;
  camera?: CameraOptions;
}

export interface DecodedMaterial {
  baseColor: [number, number, number, number];
  emissive: [number, number, number];
  metallic: number;
  roughness: number;
  normalScale: number;
  alphaCutoff: number;
  albedoTex: number;
  normalTex: number;
  ormTex: number;
  emissiveTex: number;
  alphaMode: 0 | 1 | 2;
  doubleSided: boolean;
  clearcoat?: number;
}

export interface DecodedBoneBound {
  boneIdx: number;
  min: [number, number, number];
  max: [number, number, number];
}

export interface DecodedCluster {
  triCount: number;
  materialIdx: number;
  lodLevel: 0 | 1 | 2;
  lodErrFrac: number;
  aabbMin: [number, number, number];
  aabbMax: [number, number, number];
  coneAxis: [number, number, number];
  coneCutoff: number;
  activeBones: DecodedBoneBound[];
  indices: Uint32Array;
}

export interface DecodedMesh {
  name: string;
  bboxMin: [number, number, number];
  bboxMax: [number, number, number];
  physCount: number;
  cornerCount: number;
  triCount: number;
  isSkinned: boolean;
  skinIdx: number;
  physPositions: Float32Array;
  physSkinPacked: Uint32Array;
  cornersU32: Uint32Array;
  clusters: DecodedCluster[];
}

export interface DecodedSkin {
  skinIndex?: number;
  jointCount: number;
  parents: Int16Array;
  invBindMatrices: Float32Array;
  restPos: Float32Array;
  restRot: Float32Array;
  restScale: Float32Array;
}

export interface DecodedAnimChannel {
  skinIdx?: number;
  jointIdx: number;
  path: 0 | 1 | 2;
  times: Float32Array;
  values: Float32Array;
}

export interface DecodedAnimation {
  name: string;
  duration: number;
  channels: DecodedAnimChannel[];
}

export interface DecodedNode {
  meshIdx: number;
  skinIdx: number;
  parentIdx: number;
  pos: [number, number, number];
  rot: [number, number, number, number];
  scale: [number, number, number];
}

export interface DecodedTexture {
  width: number;
  height: number;
  codec: 0 | 1 | 2;
  usage: 0 | 1 | 2;
  flags: number;
  hasAlpha: boolean;
  mimeType: string;
  bytes: Uint8Array;
}

export interface DecodedN3D {
  header: {
    meshCount: number;
    materialCount: number;
    skinCount: number;
    animCount: number;
    nodeCount: number;
    totalClusters: number;
    totalPhys: number;
    totalCorners: number;
  };
  materials: DecodedMaterial[];
  meshes: DecodedMesh[];
  skins: DecodedSkin[];
  animations: DecodedAnimation[];
  nodes: DecodedNode[];
  textures: DecodedTexture[];
}

export interface AssetHandle {
  byteLength: number;
  meshIds: number[];
  meshByName: Record<string, number>;
  materialIds: number[];
  texLayers: number[];
  skins: DecodedSkin[];
  animations: DecodedAnimation[];
  nodes: DecodedNode[];
  meshes: DecodedMesh[];
}

export interface SpotLightOptions {
  dir?: Vec3 | null;
  innerCos?: number;
  outerCos?: number;
  softBias?: number;
}

export interface SpawnOptions {
  position?: Vec3;
  rotation?: Vec4;
  euler?: Vec3;
  scale?: number | Vec3;
  material?: number;
  visible?: boolean;
  castShadow?: boolean;
  noMotionBlur?: boolean;
  skin?: DecodedSkin | null;
  animation?: DecodedAnimation | null;
}

export interface PlayAnimOptions {
  fade?: number;
  startTime?: number;
  speed?: number;
  loop?: boolean;
}

export interface PlayOverlayOptions {
  startTime?: number;
  speed?: number;
  loop?: boolean;
  weight?: number;
}

export interface SpawnNodesOptions {
  position?: Vec3;
  rotation?: Vec4;
  euler?: Vec3;
  scale?: number | Vec3;
}

export interface AssetNodeGroup extends Array<number> {
  readonly rig: SkinnedRig | null;
  readonly rigs: SkinnedRig[];
  readonly rootPosition: Vec3;
  readonly rootRotation: Vec4;
  readonly rootScale: Vec3;
  setPosition(x: number, y: number, z: number): void;
  setRotationQuat(x: number, y: number, z: number, w: number): void;
  setRotationEuler(rx: number, ry: number, rz: number): void;
  setScale(x: number, y?: number, z?: number): void;
}

export interface SkinnedRig {
  entityId: number;
  skin: DecodedSkin | null;
  boneOffset: number;
  anim: DecodedAnimation | null;
  time: number;
  speed: number;
  loop: boolean;
  playing: boolean;
  localPos: Float32Array;
  localRot: Float32Array;
  localScale: Float32Array;
  restPos: Float32Array;
  restRot: Float32Array;
  restScale: Float32Array;
  worldMats?: Float32Array;
  dirty: boolean;
  setRootPosition?(x: number, y: number, z: number): void;
  setRootRotationQuat?(x: number, y: number, z: number, w: number): void;
  setRootRotationEuler?(rx: number, ry: number, rz: number): void;
  setRootScale?(x: number, y?: number, z?: number): void;
}

export interface RendererStats {
  drawCalls: number;
  shadowDrawCalls: number;
  totalClusters: number;
  visibleClusters: number;
  hizOccluded: number;
  frustumCulled: number;
  p2Rescued: number;
  gpuMs: number;
  cpuEncodeMs: number;
  texFormat: string;
  vramTexturesMB: number;
  vramTexturesUsedMB: number;
  vramSavedMB: number;
  vramSavedUsedMB: number;
  texLayersUsed: number;
  texLayersAllocated: number;
  compressMs: number;
  lod0: number;
  lod1: number;
  lod2: number;
  impostors: number;
}

export interface EngineStats extends RendererStats {
  fps: number;
  cpuFrameMs: number;
  entities: number;
  bones: number;
}

export interface Nano3DPlugin {
  requiresHDR?: boolean;
  requiresNormals?: boolean;
  requiresMotion?: boolean;
  replacesCoreFog?: boolean;
  init?(engine: Nano3D): Promise<void> | void;
  onResize?(renderW: number, renderH: number, width: number, height: number): void;
  onMegaRebuilt?(): void;
  onTextureArrayRebuilt?(): void;
  onShadowRebuilt?(): void;
  onClusterLightsRebuilt?(): void;
  onEnvironmentRebuilt?(): void;
  onMeshUnloaded?(meshId: number): void;
  onBeforeRender?(scene: SceneSoA, camera: Camera, elapsedSec: number, dt: number): void;
  updateCascades?(camera: Camera, sx: number, sy: number, sz: number, matrices: Float32Array[], splits: Float32Array): void;
  /** Compute that needs only the mesh depth. Runs before the resolve, so it does not split the opaque pass. */
  onBeforeOpaque?(enc: GPUCommandEncoder, scene: SceneSoA, camera: Camera, dt: number): void;
  /** Opaque draws. Passes over the same attachment views with `loadOp: 'load'` are merged with the resolve into one. */
  onOpaque?(enc: GPUCommandEncoder, targetView: GPUTextureView, depthTex: GPUTexture, scene: SceneSoA, camera: Camera, dt: number): void;
  /** Compute that reads the final depth and normals. Runs after all `onOpaque` and before all `onAfterOpaque`. */
  onBeforeBlend?(enc: GPUCommandEncoder, targetView: GPUTextureView, depthTex: GPUTexture, scene: SceneSoA, camera: Camera, dt: number): void;
  /** With `renderer.hdrMode`, opaque passes write diffuse albedo luminance to alpha and blended passes keep alpha: GIPlugin reads it. */
  onAfterOpaque?(enc: GPUCommandEncoder, targetView: GPUTextureView, depthTex: GPUTexture, scene: SceneSoA, camera: Camera, dt: number): void;
  onPostProcess?(enc: GPUCommandEncoder, hdrTex: GPUTexture, depthTex: GPUTexture, swapView: GPUTextureView, camera: Camera, querySet: GPUQuerySet | null): void;
  dispose?(): void;
}

export declare function decodeN3D(arrayBuffer: ArrayBuffer | Uint8Array): Promise<DecodedN3D>;

export declare class Camera {
  fov: number;
  near: number;
  far: number;
  aspect: number;
  position: Float32Array;
  target: Float32Array;
  up: Float32Array;
  view: Float32Array;
  proj: Float32Array;
  viewProj: Float32Array;
  invViewProj: Float32Array;
  frustumPlanes: Float32Array;
  mode: 'orbit' | 'fps';
  yaw: number;
  pitch: number;
  distance: number;
  moveSpeed: number;
  constructor(opts?: CameraOptions);
  syncOrbitPosition(): void;
  orbit(dx: number, dy: number): void;
  zoom(delta: number): void;
  pan(dx: number, dy: number): void;
  syncFpsTarget(): void;
  moveWASD(input: Input, dt: number): void;
  updateMatrices(): void;
}

export declare class Input {
  canvas: HTMLCanvasElement;
  keys: Set<string>;
  readonly dragging: boolean;
  constructor(canvas: HTMLCanvasElement);
  isDown(code: string): boolean;
  consumeDelta(): { dx: number; dy: number; panX: number; panY: number; wheel: number };
  dispose(): void;
}

export declare class SceneSoA {
  maxEntities: number;
  maxBones: number;
  count: number;
  px: Float32Array;
  py: Float32Array;
  pz: Float32Array;
  rx: Float32Array;
  ry: Float32Array;
  rz: Float32Array;
  rw: Float32Array;
  sx: Float32Array;
  sy: Float32Array;
  sz: Float32Array;
  meshId: Uint32Array;
  matOverride: Uint32Array;
  skinBoneOffset: Uint32Array;
  flags: Uint32Array;
  gpuInstanceBuf: ArrayBuffer;
  boneCursor: number;
  boneMatrices: Float32Array;
  skinnedRigs: SkinnedRig[];
  rigByEntity: Map<number, SkinnedRig>;
  bonesDirty: boolean;
  constructor(maxEntities?: number, maxBones?: number);
  isAlive(id: number): boolean;
  handleAt(slot: number): number;
  spawn(meshId: number, opts?: SpawnOptions): number;
  attachSkin(entityId: number, skin: DecodedSkin, animation?: DecodedAnimation | null): SkinnedRig | null;
  despawn(id: number): boolean;
  playAnimation(rig: SkinnedRig, anim: DecodedAnimation, opts?: PlayAnimOptions): void;
  playOverlay(rig: SkinnedRig, anim: DecodedAnimation | null, jointMask: Set<number> | Uint8Array | null, opts?: PlayOverlayOptions): void;
  onAnimEvent(rig: SkinnedRig, animName: string, normTime: number, cb: (rig: SkinnedRig) => void): void;
  setPosition(id: number | AssetNodeGroup | SkinnedRig, x: number, y: number, z: number): void;
  setRotationQuat(id: number | AssetNodeGroup | SkinnedRig, x: number, y: number, z: number, w: number): void;
  setRotationEuler(id: number | AssetNodeGroup | SkinnedRig, rx: number, ry: number, rz: number): void;
  setScale(id: number | AssetNodeGroup | SkinnedRig, x: number, y?: number, z?: number): void;
  setVisible(id: number | number[], visible: boolean): void;
  setNoMotionBlur(id: number | number[], enabled: boolean): void;
  setBoneRotation(rig: SkinnedRig, jointIdx: number, qx: number, qy: number, qz: number, qw: number): void;
  setBonePosition(rig: SkinnedRig, jointIdx: number, x: number, y: number, z: number): void;
  stepAnimations(dt: number): void;
  evaluateRig(rig: SkinnedRig): void;
  flushTransforms(): { minIdx: number; count: number };
}

export interface RendererEnvironmentState {
  envTex?: GPUTexture | null;
  envUbo?: GPUBuffer | null;
  shTexR?: GPUTexture | null;
  shTexG?: GPUTexture | null;
  shTexB?: GPUTexture | null;
  spotShadowTex?: GPUTexture | null;
}

export declare class WebGPURenderer {
  canvas: HTMLCanvasElement;
  device: GPUDevice;
  context: GPUCanvasContext;
  format: string;
  texSize: number;
  texMips: number;
  maxTexLayers: number;
  renderScale: number;
  lodErrorPx: number;
  debugMode: number;
  hdrMode: boolean;
  normalMode: boolean;
  normalTex: GPUTexture | null;
  /** Views the core passes use. Use these very objects in `onOpaque` and `onAfterOpaque` (`depthReadOnly: true`): passes are merged only when the views are identical. */
  depthView: GPUTextureView;
  normalView: GPUTextureView | null;
  dxt5nm: boolean;
  texFormat: string;
  supportsBC: boolean;
  supportsETC2: boolean;
  supportsF16: boolean;
  supportsRG11B10Render: boolean;
  supportsSubgroups: boolean;
  sunDir: Float32Array;
  sunColor: Float32Array;
  sunIntensity: number;
  ambientIntensity: number;
  shadowRadius: number;
  lights: Array<{ position: number[]; color: number[]; intensity: number; radius: number; dir?: number[] | null; innerCos?: number; outerCos?: number; softBias?: number } | null>;
  plugins: Nano3DPlugin[];
  stats: RendererStats;
  width: number;
  height: number;
  renderW: number;
  renderH: number;
  isDeviceLost: boolean;
  onDeviceLost: ((info: GPUDeviceLostInfo) => void) | null;
  constructor(canvas: HTMLCanvasElement, opts?: EngineOptions);
  init(): Promise<void>;
  /** Returns WGSL header enabling `f16` aliases (`H`, `H2`, `H3`, `H4`) when `shader-f16` is supported, or `f32` aliases otherwise. */
  f16Header(): string;
  attachPlugin(plugin: Nano3DPlugin): void;
  setShadowTextureArray(tex: GPUTexture, cascadeCount: number): void;
  setClusterLightBuffer(buf: GPUBuffer | null): void;
  setEnvironment(state?: RendererEnvironmentState | null): void;
  setEnvironmentProbes(cubeArrayTex: GPUTexture | null, envUbo: GPUBuffer | null): void;
  setTextureArray(tex: GPUTexture, format: string, dxt5nm?: boolean): void;
  setRenderScale(scale: number): void;
  resize(width: number, height: number): void;
  uploadTextureBlob(texEntry: DecodedTexture): Promise<number>;
  addMaterial(mat: DecodedMaterial, texLayerMap: number[]): number;
  setMaterialClearcoat(matId: number, clearcoat: number): void;
  registerMesh(mesh: DecodedMesh, materialIdMap?: number[], reuseId?: number): number;
  unloadAsset(asset: AssetHandle): void;
  setMeshImpostor(meshId: number, slot: number, switchDist: number): void;
  flushMegaBuffers(): void;
  addPointLight(position: Vec3, color?: Vec3, intensity?: number, radius?: number, spot?: SpotLightOptions | null): number;
  removePointLight(index: number): boolean;
  clearPointLights(): void;
  render(scene: SceneSoA, camera: Camera, elapsedSec: number, dt?: number): void;
  dispose(): void;
}

export declare class Nano3D {
  canvas: HTMLCanvasElement;
  scene: SceneSoA;
  camera: Camera;
  input: Input | null;
  renderer: WebGPURenderer;
  assets: AssetHandle[];
  plugins: Nano3DPlugin[];
  maxFps: number;
  maxCanvasPixels: number;
  displayHz: number;
  fps: number;
  lastFrameCpuMs: number;
  constructor(canvas: HTMLCanvasElement, opts?: EngineOptions);
  init(): Promise<this>;
  use<T extends Nano3DPlugin>(plugin: T): Promise<T>;
  resize(cssWidth?: number, cssHeight?: number): void;
  loadAsset(urlOrBuffer: string | ArrayBuffer | Uint8Array): Promise<AssetHandle>;
  unloadAsset(asset: AssetHandle): boolean;
  spawn(meshId: number, opts?: SpawnOptions): number;
  spawnAssetNodes(asset: AssetHandle, rootOffsetOrOpts?: Vec3 | SpawnNodesOptions): AssetNodeGroup;
  addPointLight(position: Vec3, color?: Vec3, intensity?: number, radius?: number, spot?: SpotLightOptions | null): number;
  removePointLight(index: number): boolean;
  clearPointLights(): void;
  onUpdate(fn: (dt: number, elapsedSec: number) => void): () => void;
  onPostAnimate(fn: (dt: number, elapsedSec: number) => void): () => void;
  onDeviceLost(fn: (info: GPUDeviceLostInfo) => void): () => void;
  onDisplayHz(fn: (hz: number) => void): () => void;
  step(dt: number): void;
  start(): void;
  stop(): void;
  getStats(): EngineStats;
  dispose(): void;
}

export declare function createEngine(canvas: HTMLCanvasElement, opts?: EngineOptions): Promise<Nano3D>;
