/**
 * Nano3D Modern Game Pack — barrel export of all tree-shakeable modules.
 */
export * from '../engine/index.js';
export { CSMPlugin } from './csm.js';
export { TransparentPlugin } from './transparent.js';
export { ParticlePlugin } from './particles.js';
export { PostFXPlugin } from './postfx.js';
export { SpatialWorld, CapsuleController, syncRigidBodiesToSoA } from './physics.js';
export { Audio3D } from './audio.js';
export { GPUBlockCompressor } from './gpu-compress.js';
export { ImpostorPlugin } from './impostor.js';
export { GIPlugin } from './gi.js';
export { QualityPlugin } from './quality.js';
export { TAAPlugin } from './taa.js';
export { ClusteredLightsPlugin } from './clustered-lights.js';
export { SSRPlugin } from './ssr.js';
export { VolumetricsPlugin } from './volumetrics.js';
export { EnvironmentPlugin } from './environment.js';
// For games that write their own plugins and shaders
export { WGSL_OCT_NORMAL, WGSL_CLUSTER_LIGHTS, WGSL_ENV_CUBE, WGSL_LIGHTING } from '../engine/shaders.wgsl.js';
export { mat4FromTRS, quatFromEulerYXZ } from '../engine/math.js';
