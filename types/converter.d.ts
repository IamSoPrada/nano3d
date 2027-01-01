/**
 * TypeScript definitions for `@iamsopradayou/nano3d/converter` (Node.js only).
 */
export interface ConvertOptions {
  /** Square size of every texture layer, default 512. */
  texSize?: number;
  /** Position bits, 8 to 14, default 12. */
  quantBits?: number;
  /** Base AVIF quality, 0 to 100. Chosen automatically when omitted. */
  quality?: number;
  /** `false` keeps LOD 0 only. */
  lods?: boolean;
  /** Decode every texture again and raise its quality until PSNR is at least 31 dB. */
  auditPsnr?: boolean;
  /** Receives `.obj` warnings instead of the console. `.glb` and `.gltf` warnings are in `report.warnings`. */
  onWarn?: (message: string) => void;
  [option: string]: unknown;
}

export interface ConvertReport {
  input_kb: number;
  total_kb: number;
  textures_kb: number;
  geom_bytes_per_tri: number;
  compression_ratio: number;
  meshes: Array<{ name: string; tris: number; clusters: number; [key: string]: unknown }>;
  warnings: string[];
  [key: string]: unknown;
}

/** Scene that `parseGLTF` and `parseOBJ` return and `packN3D` takes. */
export interface ParsedScene {
  meshes: any[];
  materials: any[];
  images: any[];
  skins: any[];
  animations: any[];
  nodes: any[];
  warnings: string[];
}

/** Converts `.glb`, `.gltf` or `.obj` and writes the `.n3d` file. */
export declare function convertFile(inputPath: string, outputPath: string, options?: ConvertOptions): ConvertReport;
export declare function packN3D(scene: ParsedScene, options?: ConvertOptions): { buffer: Uint8Array; report: ConvertReport };
/** Low level writer: takes meshes and textures that are already compiled. */
export declare function serializeN3D(parts: { compiledMeshes: any[]; materials: any[]; textures: any[]; [part: string]: unknown }): { buffer: Uint8Array; report: ConvertReport };
export declare function parseGLTF(filePath: string, options?: ConvertOptions): ParsedScene;
export declare function parseOBJ(filePath: string, options?: ConvertOptions): ParsedScene;
export declare function computeMissingNormals(positions: Float32Array, indices: ArrayLike<number>): Float32Array;
/** Unit normal to two signed octahedral bytes and back. */
export declare function encodeOct8(nx: number, ny: number, nz: number): [number, number];
export declare function decodeOct8(qx: number, qy: number): [number, number, number];
