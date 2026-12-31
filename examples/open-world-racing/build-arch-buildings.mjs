#!/usr/bin/env node
/**
 * NANO HORIZON — Photorealistic Multi-Architecture Downtown & Resort Building Pack (`arch_buildings.n3d`).
 *
 * Upgrades Downtown architecture realism:
 * - Uses 9 REAL photographed Poly Haven CC0 1K TILING architectural PBR sets (`diff + nor_gl + arm`):
 *   `rectangular_facade_tiles`, `large_sandstone_blocks_01`, `brick_wall_001`, `brick_wall_005`,
 *   `granite_tile_02`, `herringbone_pavement_02`, `beige_wall_001`, `metal_plate_02`, `oak_wood_planks`!
 * - Uses three 4-Quadrant (`2x2` multi-room) 512x512 interior-mapped window atlases (`GLASS_DARK`,
 *   `LIT_WARM` tungsten suites/boutiques, `LIT_COOL` modern 4200K offices/showrooms) so windows
 *   NEVER repeat as a uniform flat yellow rectangle!
 * - Grounds every Downtown building onto an integrated raised herringbone-paver plaza & polished-granite
 *   curb apron (`y = -0.28..+0.18m`) with corner entrance bollards, recessed lobby vestibules,
 *   3D mullions/balconies, and detailed rooftop HVAC chillers, penthouses & communications masts.
 * - Builds 6 distinct architectural landmarks (`bldg_artdeco`, `bldg_office`, `bldg_hotel`,
 *   `bldg_futuristic`, `bldg_corner_retail`, `bldg_resort`).
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { convertFile } from '../../src/converter/cli.mjs';
import { computeMissingNormals } from '../../src/converter/parse-gltf.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'assets');
const TEX_DIR = '/tmp/nano-arch-tex';

function findFFmpeg() {
  for (const p of ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', '/usr/bin/ffmpeg']) {
    if (fs.existsSync(p)) return p;
  }
  return 'ffmpeg';
}
const FFMPEG = findFFmpeg();
const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));

function decodeImageToRGBA(filePath, size = 512) {
  return new Uint8Array(execFileSync(FFMPEG, [
    '-v', 'error', '-i', filePath,
    '-vf', `scale=${size}:${size}:flags=lanczos`,
    '-f', 'rawvideo', '-pix_fmt', 'rgba', '-',
  ], { maxBuffer: 32 * 1024 * 1024 }));
}

function encodeRGBAToPNG(rgba, w, h) {
  return execFileSync(FFMPEG, [
    '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${w}x${h}`, '-i', '-',
    '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', 'rgb24', '-',
  ], { input: Buffer.from(rgba), maxBuffer: 32 * 1024 * 1024 });
}

function loadPolyHavenTriple(folder, size = 512, tint = null) {
  const dir = path.join(TEX_DIR, folder);
  const diff = decodeImageToRGBA(path.join(dir, 'diff.jpg'), size);
  const nor  = decodeImageToRGBA(path.join(dir, 'nor.jpg'), size);
  const arm  = decodeImageToRGBA(path.join(dir, 'arm.jpg'), size);
  if (tint) {
    for (let i = 0; i < diff.length; i += 4) {
      diff[i]     = clamp255(diff[i]     * tint[0]);
      diff[i + 1] = clamp255(diff[i + 1] * tint[1]);
      diff[i + 2] = clamp255(diff[i + 2] * tint[2]);
    }
  }
  return {
    albedoPng: encodeRGBAToPNG(diff, size, size),
    normalPng: encodeRGBAToPNG(nor, size, size),
    ormPng:    encodeRGBAToPNG(arm, size, size),
  };
}

/**
 * Generates a 512x512 4-Quadrant (`2x2` distinct perspective interior rooms) architectural window atlas!
 * Deep optical room contrast (dark recessed shadows + sharp localized fixtures, shelving, art & blinds)
 * pairs with `emissiveTexture` + Low-E glass `clearcoat` so live SSR car reflections pop like real glass!
 */
function makeMultiRoomWindowAtlas(mode, size = 512) {
  const alb = new Uint8Array(size * size * 4);
  const nor = new Uint8Array(size * size * 4);
  const orm = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const qy = y >= (size >> 1) ? 1 : 0;
    const v = ((y % (size >> 1)) / (size >> 1)); // 0 = ceiling of room bay, 1 = floor of room bay
    for (let x = 0; x < size; x++) {
      const qx = x >= (size >> 1) ? 1 : 0;
      const u = ((x % (size >> 1)) / (size >> 1)); // 0..1 across individual window bay
      const roomVariant = qy * 2 + qx; // 0, 1, 2, 3 = 4 genuinely distinct perspective rooms!
      const o = (y * size + x) * 4;

      const edgeU = Math.min(u, 1 - u);
      const edgeV = Math.min(v, 1 - v);
      const gasket = edgeU < 0.026 || edgeV < 0.026;
      // Deep window-reveal perimeter ambient occlusion shadow cast onto the recessed interior
      const revealAO = Math.min(1.0, edgeU / 0.11) * Math.min(1.0, v / 0.10) * Math.min(1.0, (1 - v) / 0.08);

      // True 1-point perspective room box: ceiling (0..0.24), back wall (u: 0.16..0.84, v: 0.24..0.78), side walls & floor
      const dx = Math.abs(u - 0.5);
      const inCeiling = v < 0.24 && (0.24 - v) > dx * 0.48;
      const inFloor   = v > 0.78 && (v - 0.78) > dx * 0.44;
      const inSideWall = !inCeiling && !inFloor && (u < 0.16 || u > 0.84);

      // Crisp Venetian blind slats at varied drop heights (sharp architectural contrast, never muddy!)
      const blindDrop = [0.14, 0.40, 0.0, 0.26][roomVariant];
      const inBlind = blindDrop > 0 && v < blindDrop;
      const slatPhase = (v * 52.0) % 1.0;
      const blindMask = inBlind ? (slatPhase < 0.58 ? 0.22 : 0.78) : 1.0;

      // Tailored linen side drapery in hotel/bistro rooms (variants 0 & 2)
      const curtainW = [0.13, 0.0, 0.16, 0.0][roomVariant];
      const inCurtain = !inBlind && curtainW > 0 && (u < curtainW || u > 1 - curtainW);
      const curtainPleat = inCurtain ? (0.34 + 0.22 * Math.sin(u * Math.PI * 46)) : 1.0;

      // Architectural lighting & sharp room furnishings per quadrant
      let lightEmit = 0.0;
      let surfAlbedo = inCeiling ? 0.18 : (inFloor ? 0.06 : (inSideWall ? 0.13 : 0.22));

      // Perspective ceiling coffer ribs
      if (inCeiling) {
        const coffer = Math.abs(((u - 0.5) / Math.max(0.08, 0.28 - v) * 2.0) % 1.0);
        if (coffer < 0.12) surfAlbedo *= 0.55;
      }

      if (roomVariant === 0) {
        // Boutique / Hotel Lounge: warm hanging brass pendant globe + backlit vertical display vitrines + dark counter
        const dGlobe = Math.hypot((u - 0.50) * 1.15, v - 0.27);
        const cord = Math.abs(u - 0.50) < 0.008 && v < 0.23;
        if (cord) surfAlbedo = 0.03;
        if (dGlobe < 0.055) lightEmit = 1.0;
        else lightEmit += Math.exp(-dGlobe * 8.5) * 0.42;
        // Twin backlit display shelving niches on back wall
        const inLeftShelf  = u > 0.20 && u < 0.37 && v > 0.32 && v < 0.74;
        const inRightShelf = u > 0.63 && u < 0.80 && v > 0.32 && v < 0.74;
        if (inLeftShelf || inRightShelf) {
          const shelfRow = (v - 0.32) * 9.5;
          const rowFrac = shelfRow % 1.0;
          const itemBlock = Math.sin(u * 68.0 + Math.floor(shelfRow) * 2.1) > 0.15 && rowFrac > 0.32 && rowFrac < 0.86;
          if (rowFrac < 0.11) { surfAlbedo = 0.05; lightEmit += 0.55; } // LED under-shelf strip!
          else if (itemBlock) { surfAlbedo = 0.07; lightEmit *= 0.18; }  // crisp dark display objects/bottles
          else { surfAlbedo = 0.32; lightEmit += 0.28 * (1.0 - rowFrac * 0.5); }
        }
        // Foreground dark boutique reception counter silhouette
        if (v > 0.68 && u > 0.28 && u < 0.74) { surfAlbedo = 0.04; lightEmit *= 0.08; }
      } else if (roomVariant === 1) {
        // Modern Architectural Gallery / Showroom: twin recessed linear LED troffers + 3 lit wall frames
        const troffer = (Math.abs(u - 0.33) < 0.085 || Math.abs(u - 0.67) < 0.085) && v > 0.09 && v < 0.16;
        if (troffer) lightEmit = 0.96;
        else if (inCeiling) lightEmit += 0.16;
        // 3 illuminated gallery frames on dark charcoal back wall
        surfAlbedo = inSideWall ? 0.10 : (inFloor ? 0.05 : 0.12);
        for (const fx of [0.29, 0.50, 0.71]) {
          const inFrame = Math.abs(u - fx) < 0.072 && v > 0.35 && v < 0.63;
          const inBorder = Math.abs(u - fx) < 0.082 && v > 0.335 && v < 0.645;
          if (inFrame) {
            const artTone = 0.45 + 0.35 * Math.sin((u - fx) * 32.0 + v * 14.0);
            surfAlbedo = artTone;
            lightEmit += 0.48 * Math.exp(-((v - 0.36) ** 2) * 18.0);
          } else if (inBorder) {
            surfAlbedo = 0.03;
          }
        }
        if (v > 0.73 && (Math.abs(u - 0.38) < 0.12 || Math.abs(u - 0.68) < 0.09)) {
          surfAlbedo = 0.04; lightEmit *= 0.1;
        }
      } else if (roomVariant === 2) {
        // Classic Bistro / Café: twin warm brass wall sconces + grazing wall-wash cones + dark table silhouettes
        for (const sx of [0.30, 0.70]) {
          const dSconce = Math.hypot((u - sx) * 1.2, v - 0.34);
          if (dSconce < 0.034) lightEmit = 1.0;
          const cone = Math.max(0, 1.0 - Math.abs(u - sx) / (0.04 + Math.abs(v - 0.34) * 0.75));
          lightEmit += cone * Math.exp(-Math.abs(v - 0.38) * 3.8) * 0.52;
        }
        // Dark wood wainscoting below v = 0.60 + café table & bistro chair silhouettes
        if (v > 0.60) {
          surfAlbedo = 0.06;
          lightEmit *= 0.22;
        }
        if (v > 0.64 && (Math.abs(u - 0.34) < 0.13 || Math.abs(u - 0.66) < 0.13)) {
          surfAlbedo = 0.03; lightEmit *= 0.06;
        }
      } else {
        // Studio / Executive Office: crisp ceiling cove strip + dark mullion bookcase grid + glowing dual monitors
        if (v > 0.16 && v < 0.20 && u > 0.18 && u < 0.82) lightEmit = 0.88;
        else lightEmit += Math.exp(-Math.abs(v - 0.18) * 11.0) * 0.26;
        // Bookcase grid on left half of back wall
        if (u > 0.18 && u < 0.48 && v > 0.28 && v < 0.74) {
          const gx = ((u - 0.18) * 16.0) % 1.0;
          const gy = ((v - 0.28) * 11.0) % 1.0;
          if (gx < 0.12 || gy < 0.14) { surfAlbedo = 0.04; lightEmit *= 0.2; }
          else { surfAlbedo = 0.14 + 0.12 * ((Math.floor((u - 0.18) * 16.0) * 7) % 3); }
        }
        // Crisp glowing dual workstation monitors on right desk + dark chair/desk silhouette
        const mon1 = u > 0.56 && u < 0.68 && v > 0.52 && v < 0.63;
        const mon2 = u > 0.69 && u < 0.80 && v > 0.52 && v < 0.63;
        if (mon1 || mon2) { surfAlbedo = 0.65; lightEmit = 0.76; }
        if (v > 0.64 && u > 0.46 && u < 0.84) { surfAlbedo = 0.035; lightEmit = 0.02; }
        if (v > 0.54 && v <= 0.68 && Math.abs(u - 0.64) < 0.055 && !(mon1 || mon2)) {
          // Seated person / chair back silhouette in front of monitor
          surfAlbedo = 0.025; lightEmit = 0.01;
        }
      }

      // Apply blinds, curtains & deep window-reveal vignette
      let lum = (surfAlbedo * 0.52 + lightEmit * 0.86) * revealAO;
      if (inBlind) lum = (0.10 + lightEmit * 0.34) * blindMask * revealAO;
      else if (inCurtain) lum = (0.09 + lightEmit * 0.28) * curtainPleat * revealAO;
      lum = Math.max(0.018, Math.min(1.0, lum));

      let r, g, b, ao = 246, rough = 11, metal = 24;
      if (gasket) {
        r = 14; g = 16; b = 19; rough = 175; metal = 35; ao = 120;
      } else if (mode === 'warm') {
        const roomTint = [
          [255, 196, 122], // 2700K warm boutique tungsten
          [246, 210, 156], // 3000K gallery halogen
          [255, 180, 102], // 2500K candlelit bistro amber
          [238, 212, 168], // 3200K studio warm white
        ][roomVariant];
        // Cooler shadow floor so dark unlit glass areas look like dark neutral smoked float glass, NOT brown cardboard!
        r = 10 + roomTint[0] * lum;
        g = 13 + roomTint[1] * lum;
        b = 18 + roomTint[2] * lum;
      } else if (mode === 'cool') {
        const officeTint = [
          [194, 222, 248],
          [228, 234, 240],
          [238, 226, 206],
          [174, 210, 244],
        ][roomVariant];
        r = 10 + officeTint[0] * lum;
        g = 14 + officeTint[1] * lum;
        b = 20 + officeTint[2] * lum;
      } else {
        // Dark daytime Low-E tinted curtain-wall glass with subtle unlit interior blinds & ceiling slabs
        const unlit = Math.min(1.0, (surfAlbedo * 0.85 + (inBlind ? 0.28 * blindMask : 0.0)) * revealAO);
        const glassTint = [
          [34, 54, 72],
          [38, 56, 68],
          [30, 48, 64],
          [42, 58, 74],
        ][roomVariant];
        r = 8 + glassTint[0] * unlit;
        g = 12 + glassTint[1] * unlit;
        b = 17 + glassTint[2] * unlit;
        metal = 48;
      }

      alb[o] = clamp255(r); alb[o + 1] = clamp255(g); alb[o + 2] = clamp255(b); alb[o + 3] = 255;
      orm[o] = clamp255(ao); orm[o + 1] = clamp255(rough); orm[o + 2] = clamp255(metal); orm[o + 3] = 255;
      // Subtle real float-glass thermal bow (0.6 deg optical wave across each glass pane — ultra-realistic reflections!)
      const nx = Math.sin(u * Math.PI * 2) * 3.5;
      const ny = Math.cos(v * Math.PI * 2) * 3.5;
      nor[o] = clamp255(128 + nx); nor[o + 1] = clamp255(128 + ny); nor[o + 2] = 255; nor[o + 3] = 255;
    }
  }
  return {
    albedoPng: encodeRGBAToPNG(alb, size, size),
    normalPng: encodeRGBAToPNG(nor, size, size),
    ormPng:    encodeRGBAToPNG(orm, size, size),
  };
}

// 15 shared materials in arch_buildings.n3d
const MAT = {
  CERAMIC:  0, // Poly Haven rectangular_facade_tiles (crisp light architectural rainscreen panels)
  STONE:    1, // Poly Haven large_sandstone_blocks_01
  BRICK:    2, // Poly Haven brick_wall_001 (warm red-terracotta hotel brick)
  BROWNSTN: 3, // Poly Haven brick_wall_005 (rich metropolitan brownstone/heritage brick)
  GRANITE:  4, // Poly Haven granite_tile_02 (polished dark charcoal granite plinths & lobby bases)
  PAVER:    5, // Poly Haven herringbone_pavement_02 (integrated building sidewalk forecourt apron!)
  STUCCO:   6, // Poly Haven beige_wall_001
  METAL:    7, // Poly Haven metal_plate_02 (dark anodized bronze/steel mullions, louvers & railings)
  WOOD:     8, // Poly Haven oak_wood_planks (cedar/oak soffits & resort decking)
  GLASS:    9, // 2x2 multi-room dark reflective low-E curtain glass
  LIT_WARM: 10,// 2x2 multi-room warm 2800K residential/hotel/boutique interiors
  LIT_COOL: 11,// 2x2 multi-room crisp 4200K modern office/showroom interiors
  AWNING:   12,// Deep architectural burgundy/forest-stripe storefront awning canvas
  POOL:     13,// Turquoise resort infinity pool water
  LED_WARM: 14,// Warm lobby canopy & crown architectural LED
};

function detHash(a, b, c) {
  let n = Math.imul(a, 374761393) + Math.imul(b, 668265263) + Math.imul(c, 1442695041);
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

class MultiMatArchBuilder {
  constructor() {
    this.buckets = new Map();
  }
  _b(matIdx) {
    let b = this.buckets.get(matIdx);
    if (!b) { b = { pos: [], uv: [], idx: [] }; this.buckets.set(matIdx, b); }
    return b;
  }
  v(matIdx, x, y, z, u, v) {
    const b = this._b(matIdx);
    const id = b.pos.length / 3;
    b.pos.push(x, y, z);
    b.uv.push(u, v);
    return id;
  }
  quad(matIdx, a, b, c, d) {
    this._b(matIdx).idx.push(a, b, c, a, c, d);
  }

  addBox(matIdx, cx, cy, cz, sx, sy, sz, tileM = 3.2) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const inv = 1 / tileM;
    const faces = [
      [[-hx,-hy, hz],[ hx,-hy, hz],[ hx, hy, hz],[-hx, hy, hz], sx * inv, sy * inv],
      [[ hx,-hy,-hz],[-hx,-hy,-hz],[-hx, hy,-hz],[ hx, hy,-hz], sx * inv, sy * inv],
      [[ hx,-hy, hz],[ hx,-hy,-hz],[ hx, hy,-hz],[ hx, hy, hz], sz * inv, sy * inv],
      [[-hx,-hy,-hz],[-hx,-hy, hz],[-hx, hy, hz],[-hx, hy,-hz], sz * inv, sy * inv],
      [[-hx, hy, hz],[ hx, hy, hz],[ hx, hy,-hz],[-hx, hy,-hz], sx * inv, sz * inv],
      [[-hx,-hy,-hz],[ hx,-hy,-hz],[ hx,-hy, hz],[-hx,-hy, hz], sx * inv, sz * inv],
    ];
    for (const [p0, p1, p2, p3, wu, wv] of faces) {
      const a = this.v(matIdx, cx + p0[0], cy + p0[1], cz + p0[2], 0, wv);
      const b = this.v(matIdx, cx + p1[0], cy + p1[1], cz + p1[2], wu, wv);
      const c = this.v(matIdx, cx + p2[0], cy + p2[1], cz + p2[2], wu, 0);
      const d = this.v(matIdx, cx + p3[0], cy + p3[1], cz + p3[2], 0, 0);
      this.quad(matIdx, a, b, c, d);
    }
  }

  /**
   * Grounds every urban building onto a raised herringbone brick-paver sidewalk forecourt
   * with polished dark-granite curbstones, entrance steps & protective steel bollards!
   */
  addSidewalkPlaza(baseW, baseD, apron = 2.35) {
    const pW = baseW + apron * 2;
    const pD = baseD + apron * 2;
    // Deep foundation skirt (-0.32..0.16m) prevents any floating seam on sloped streets
    this.addBox(MAT.GRANITE, 0, -0.08, 0, pW + 0.34, 0.50, pD + 0.34, 2.6);
    this.addBox(MAT.PAVER,   0,  0.18, 0, pW, 0.06, pD, 2.2);
    // Raised granite building plinth base collar around ground floor walls
    this.addBox(MAT.GRANITE, 0,  0.34, 0, baseW + 0.28, 0.32, baseD + 0.28, 2.4);

    // Architectural stainless/dark-steel perimeter bollards at the 4 plaza corners & entrance flanks
    const bx = pW * 0.5 - 0.32, bz = pD * 0.5 - 0.32;
    for (const [px, pz] of [[-bx, bz], [bx, bz], [-bx, -bz], [bx, -bz], [-3.2, bz], [3.2, bz], [-3.2, -bz], [3.2, -bz]]) {
      this.addBox(MAT.METAL,    px, 0.62, pz, 0.15, 0.86, 0.15, 1.0);
      this.addBox(MAT.LED_WARM, px, 1.02, pz, 0.16, 0.05, 0.16, 1.0);
    }
  }

  /**
   * Adds realistic rooftop mechanical HVAC chillers, louvered cooling towers, parapet guardrails & twin antennas.
   */
  addRooftopMechanical(yRoof, spanW, spanD, seed = 1) {
    // Perimeter architectural metal safety guardrail along roof parapet
    const rw = spanW - 0.7, rd = spanD - 0.7;
    this.addBox(MAT.METAL, 0, yRoof + 0.88,  rd * 0.5, rw, 0.07, 0.07, 2.5);
    this.addBox(MAT.METAL, 0, yRoof + 0.88, -rd * 0.5, rw, 0.07, 0.07, 2.5);
    this.addBox(MAT.METAL,  rw * 0.5, yRoof + 0.88, 0, 0.07, 0.07, rd, 2.5);
    this.addBox(MAT.METAL, -rw * 0.5, yRoof + 0.88, 0, 0.07, 0.07, rd, 2.5);

    // Twin HVAC chiller / fan housings + stainless ductwork run
    const hx = (seed & 1) ? 2.4 : -2.2;
    this.addBox(MAT.METAL, hx, yRoof + 0.95, 1.6, 3.2, 1.9, 2.2, 1.8);
    this.addBox(MAT.GRANITE, hx - 0.8, yRoof + 1.94, 1.6, 1.1, 0.12, 1.1, 1.5);
    this.addBox(MAT.GRANITE, hx + 0.8, yRoof + 1.94, 1.6, 1.1, 0.12, 1.1, 1.5);
    this.addBox(MAT.METAL, 0, yRoof + 0.55, -1.8, spanW * 0.48, 0.65, 0.75, 1.8);

    // Cellular / microwave communications mast on roof corner
    this.addBox(MAT.METAL, -rw * 0.32, yRoof + 2.6, -rd * 0.28, 0.14, 5.2, 0.14, 1.5);
    this.addBox(MAT.CERAMIC, -rw * 0.32, yRoof + 4.2, -rd * 0.28 + 0.18, 0.24, 1.35, 0.14, 1.2);
  }

  /**
   * Builds forged dark-bronze/iron awning structural hardware (wall header cassette, front steel roller tube,
   * and twin angled lateral tension struts). The subdivided striped woven canvas canopy & fluttering scalloped
   * valance are rendered dynamically with live wind waves by `AwningClothPlugin` (`awning-cloth.js`)!
   */
  addAwning(_matIdx, face, uPos, yTop, halfFaceDist, width, dropY, projZ) {
    const hw = width * 0.5;
    const toW = (lx, ly, lz) => {
      const out = halfFaceDist + lz;
      if (face === 0) return [uPos + lx, ly,  out];
      if (face === 1) return [uPos - lx, ly, -out];
      if (face === 2) return [ out, ly, uPos - lx];
      return [-out, ly, uPos + lx];
    };
    const boxLocal = (mat, lx, ly, lz, sx, sy, sz, tile = 2.0) => {
      const [wx, wy, wz] = toW(lx, ly, lz);
      if (face === 0 || face === 1) this.addBox(mat, wx, wy, wz, sx, sy, sz, tile);
      else this.addBox(mat, wx, wy, wz, sz, sy, sx, tile);
    };

    // 1. Wall-mounted anodized bronze roller cassette housing
    boxLocal(MAT.METAL, 0, yTop + 0.03, 0.055, width + 0.14, 0.11, 0.12);
    // 2. Front horizontal steel roller bar supporting the canopy & valance
    boxLocal(MAT.METAL, 0, yTop - dropY - 0.015, projZ - 0.025, width + 0.08, 0.048, 0.048);

    // 3. Twin angled forged-iron lateral support struts & wall escutcheon plates
    for (const side of [-1, 1]) {
      const lx = side * (hw - 0.06);
      const yWallAnchor = yTop - dropY - 0.54;
      boxLocal(MAT.METAL, lx, yWallAnchor, 0.03, 0.09, 0.18, 0.06);
      // Stepped angled strut segments from wall anchor out to front roller tube
      const segs = 4;
      for (let s = 0; s < segs; s++) {
        const t0 = s / segs, t1 = (s + 1) / segs, tm = (t0 + t1) * 0.5;
        const sy0 = yWallAnchor + (yTop - dropY - 0.02 - yWallAnchor) * tm;
        const sz0 = 0.04 + (projZ - 0.06) * tm;
        boxLocal(MAT.METAL, lx, sy0, sz0, 0.042, 0.16, (projZ / segs) * 1.08);
      }
    }
  }

  /**
   * Builds a multi-room interior-mapped window bay picking 1 of 4 distinct rooms (`2x2` UV quadrant!)
   * plus 3D extruded jambs, mullions, carved sills & optional Juliet balcony!
   */
  addWindow(face, uPos, yBot, w, h, wallDist, opts = {}) {
    const {
      lit = false, coolLit = false, roomSeed = 0,
      frameMat = MAT.METAL, sillMat = MAT.STONE,
      mullionCols = 2, hasTransom = true, hasSill = true, hasBalcony = false,
    } = opts;
    const hw = w * 0.5;
    const glassMat = !lit ? MAT.GLASS : (coolLit ? MAT.LIT_COOL : MAT.LIT_WARM);

    // Select one of the 4 distinct interior rooms from the 2x2 atlas (`[u0..u1, v0..v1]`)
    const q = Math.abs(roomSeed | 0) & 3;
    const u0 = (q & 1) ? 0.502 : 0.002;
    const u1 = (q & 1) ? 0.998 : 0.498;
    const v0 = (q >> 1) ? 0.502 : 0.002;
    const v1 = (q >> 1) ? 0.998 : 0.498;

    const toW = (lx, ly, lz) => {
      const out = wallDist + lz;
      if (face === 0) return [uPos + lx, ly,  out];
      if (face === 1) return [uPos - lx, ly, -out];
      if (face === 2) return [ out, ly, uPos - lx];
      return [-out, ly, uPos + lx];
    };
    const boxLocal = (mat, lx, ly, lz, sx, sy, sz, tile = 2.6) => {
      const [wx, wy, wz] = toW(lx, ly, lz);
      if (face === 0 || face === 1) this.addBox(mat, wx, wy, wz, sx, sy, sz, tile);
      else this.addBox(mat, wx, wy, wz, sz, sy, sx, tile);
    };

    const isStorefront = h >= 3.8;
    const glassZ = 0.04;
    const kickH = isStorefront ? 0.28 : 0.0;
    const [a0, a1, a2] = toW(-hw, yBot + kickH, glassZ);
    const [b0, b1, b2] = toW( hw, yBot + kickH, glassZ);
    const [c0, c1, c2] = toW( hw, yBot + h, glassZ);
    const [d0, d1, d2] = toW(-hw, yBot + h, glassZ);
    const va = this.v(glassMat, a0, a1, a2, u0, v1);
    const vb = this.v(glassMat, b0, b1, b2, u1, v1);
    const vc = this.v(glassMat, c0, c1, c2, u1, v0);
    const vd = this.v(glassMat, d0, d1, d2, u0, v0);
    this.quad(glassMat, va, vb, vc, vd);

    if (isStorefront) {
      // Dark bronze architectural storefront kickplate & recessed upper soffit bar
      boxLocal(frameMat, 0, yBot + kickH * 0.5, 0.09, w, kickH, 0.16);
    }

    const fT = 0.13, fD = 0.28;
    boxLocal(frameMat, -hw, yBot + h * 0.5, fD * 0.5, fT, h + fT, fD);
    boxLocal(frameMat,  hw, yBot + h * 0.5, fD * 0.5, fT, h + fT, fD);
    boxLocal(frameMat,   0, yBot + h,       fD * 0.5, w + fT, fT, fD);
    boxLocal(frameMat,   0, yBot,           fD * 0.5, w + fT, fT, fD);

    if (mullionCols >= 2) {
      for (let m = 1; m < mullionCols; m++) {
        const lx = -hw + (w * m) / mullionCols;
        boxLocal(frameMat, lx, yBot + h * 0.5, 0.10, 0.058, h, 0.13);
      }
    }
    if (hasTransom) {
      boxLocal(frameMat, 0, yBot + h * 0.72, 0.10, w, 0.065, 0.13);
    }

    if (hasSill) {
      boxLocal(sillMat, 0, yBot - 0.10, 0.22, w + 0.36, 0.16, 0.42, 2.5);
      boxLocal(sillMat, 0, yBot + h + 0.12, 0.18, w + 0.32, 0.20, 0.34, 2.5);
    }

    if (hasBalcony) {
      const bDepth = 0.96, bW = w + 0.58;
      boxLocal(sillMat, 0, yBot - 0.14, bDepth * 0.5, bW, 0.22, bDepth, 2.8);
      boxLocal(frameMat, 0, yBot + 0.92, bDepth - 0.06, bW, 0.07, 0.07);
      boxLocal(frameMat, 0, yBot + 0.48, bDepth - 0.06, bW, 0.05, 0.05);
      boxLocal(frameMat, -bW * 0.48, yBot + 0.46, bDepth - 0.06, 0.07, 0.95, 0.07);
      boxLocal(frameMat,  bW * 0.48, yBot + 0.46, bDepth - 0.06, 0.07, 0.95, 0.07);
      boxLocal(frameMat, -bW * 0.48, yBot + 0.92, bDepth * 0.5, 0.07, 0.07, bDepth);
      boxLocal(frameMat,  bW * 0.48, yBot + 0.92, bDepth * 0.5, 0.07, 0.07, bDepth);
    }
  }

  finish() {
    const prims = [];
    for (const [materialIdx, b] of this.buckets.entries()) {
      if (b.idx.length === 0) continue;
      const positions = new Float32Array(b.pos);
      const uvs = new Float32Array(b.uv);
      const indices = new Uint32Array(b.idx);
      const normals = computeMissingNormals(positions, indices);
      prims.push({ materialIdx, data: { positions, normals, uvs, indices } });
    }
    return prims;
  }
}

// ============================================================================
// 1. Art Deco Limestone & Granite Skyscraper (`bldg_artdeco`, 74m tall)
// ============================================================================
function buildArtDecoSkyscraper() {
  const g = new MultiMatArchBuilder();
  const baseW = 16.4;
  g.addSidewalkPlaza(baseW, baseW, 2.2);

  // Polished Charcoal-Granite & Carved Limestone Lobby Podium (0.2..7.6m)
  g.addBox(MAT.GRANITE, 0, 1.4, 0, baseW + 0.16, 2.4, baseW + 0.16, 2.6);
  g.addBox(MAT.STONE,   0, 4.9, 0, baseW, 5.4, baseW, 3.0);
  g.addBox(MAT.STONE,   0, 7.8, 0, baseW + 0.95, 0.68, baseW + 0.95, 3.0);
  for (let face = 0; face < 4; face++) {
    for (let bi = 0; bi < 3; bi++) {
      const u = [-4.7, 0, 4.7][bi];
      g.addWindow(face, u, 0.72, 3.4, 5.0, baseW * 0.5, {
        lit: true, coolLit: false, roomSeed: face * 7 + bi,
        frameMat: MAT.METAL, sillMat: MAT.GRANITE, mullionCols: 3, hasTransom: true, hasSill: true,
      });
    }
    const s = baseW * 0.5 + 0.18;
    if (face < 2) {
      g.addBox(MAT.GRANITE, -baseW * 0.5, 3.8, face === 0 ? s : -s, 1.35, 7.6, 0.48, 2.6);
      g.addBox(MAT.GRANITE,  baseW * 0.5, 3.8, face === 0 ? s : -s, 1.35, 7.6, 0.48, 2.6);
    }
  }
  for (const sz of [1, -1]) {
    g.addBox(MAT.METAL, 0, 6.15, sz * (baseW * 0.5 + 1.4), 9.4, 0.42, 2.8, 2.5);
    g.addBox(MAT.WOOD,  0, 5.91, sz * (baseW * 0.5 + 1.4), 8.8, 0.08, 2.5, 2.2);
    g.addBox(MAT.LED_WARM, 0, 5.86, sz * (baseW * 0.5 + 2.5), 8.5, 0.06, 0.10, 1.0);
  }

  // Fluted Limestone Shaft with Dark-Bronze Spandrels (7.8..48.8m)
  const midW = 13.8;
  g.addBox(MAT.STONE, 0, 28.2, 0, midW, 41.0, midW, 3.2);
  for (let face = 0; face < 4; face++) {
    for (const px of [-6.5, -3.25, 0, 3.25, 6.5]) {
      const out = midW * 0.5 + 0.24;
      if (face === 0) g.addBox(MAT.STONE, px, 28.2,  out, 0.76, 41.4, 0.48, 3.0);
      if (face === 1) g.addBox(MAT.STONE, px, 28.2, -out, 0.76, 41.4, 0.48, 3.0);
      if (face === 2) g.addBox(MAT.STONE,  out, 28.2, px, 0.48, 41.4, 0.76, 3.0);
      if (face === 3) g.addBox(MAT.STONE, -out, 28.2, px, 0.48, 41.4, 0.76, 3.0);
    }
    for (let fl = 0; fl < 10; fl++) {
      const y = 9.3 + fl * 3.85;
      for (let bi = 0; bi < 4; bi++) {
        const bx = [-4.85, -1.62, 1.62, 4.85][bi];
        const h1 = detHash(face + 1, fl + 3, bi + 11);
        const h2 = detHash(face + 5, fl + 9, bi + 23);
        g.addWindow(face, bx, y, 2.30, 2.72, midW * 0.5, {
          lit: h1 > 0.54, coolLit: h2 > 0.62, roomSeed: face * 13 + fl * 5 + bi,
          frameMat: MAT.METAL, sillMat: MAT.METAL, mullionCols: 2, hasTransom: false, hasSill: true,
        });
      }
    }
  }
  g.addBox(MAT.STONE, 0, 49.0, 0, midW + 0.95, 0.9, midW + 0.95, 3.0);

  // Upper Chrysler Setbacks + Crown & Spire (49..74m)
  const upW = 9.8;
  g.addBox(MAT.STONE, 0, 55.3, 0, upW, 12.6, upW, 3.0);
  for (let face = 0; face < 4; face++) {
    for (let fl = 0; fl < 3; fl++) {
      const y = 50.4 + fl * 3.7;
      for (let bi = 0; bi < 3; bi++) {
        const bx = [-2.8, 0, 2.8][bi];
        g.addWindow(face, bx, y, 2.1, 2.5, upW * 0.5, {
          lit: fl === 2 || detHash(face, fl, bi) > 0.50,
          coolLit: detHash(face + 3, fl, bi + 4) > 0.68,
          roomSeed: fl * 7 + bi + face,
          frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: false, hasSill: false,
        });
      }
    }
  }
  g.addBox(MAT.METAL,    0, 62.7, 0, 7.2, 2.4, 7.2, 2.6);
  g.addBox(MAT.LED_WARM, 0, 61.6, 0, upW + 0.15, 0.24, upW + 0.15, 1.0);
  g.addBox(MAT.METAL,    0, 68.5, 0, 0.52, 11.0, 0.52, 2.5);
  return g.finish();
}

// ============================================================================
// 2. Corporate Glass, Granite & Ceramic-Pier Tower (`bldg_office`, 60m tall)
// ============================================================================
function buildOfficeSkyscraper() {
  const g = new MultiMatArchBuilder();
  const W = 21.6;
  g.addSidewalkPlaza(W, W, 2.4);

  // Double-Height Polished Dark-Granite & Flagship Showroom Atrium (0.2..7.8m)
  g.addBox(MAT.GRANITE, 0, 3.9, 0, W - 1.0, 7.6, W - 1.0, 2.8);
  g.addBox(MAT.CERAMIC, 0, 7.9, 0, W + 0.7, 0.85, W + 0.7, 3.0);
  for (let face = 0; face < 4; face++) {
    for (const u of [-9.4, -4.7, 0, 4.7, 9.4]) {
      const out = W * 0.5;
      if (face === 0) g.addBox(MAT.GRANITE, u, 3.9,  out, 0.92, 7.6, 0.92, 2.6);
      if (face === 1) g.addBox(MAT.GRANITE, u, 3.9, -out, 0.92, 7.6, 0.92, 2.6);
      if (face === 2) g.addBox(MAT.GRANITE,  out, 3.9, u, 0.92, 7.6, 0.92, 2.6);
      if (face === 3) g.addBox(MAT.GRANITE, -out, 3.9, u, 0.92, 7.6, 0.92, 2.6);
    }
    for (let bi = 0; bi < 4; bi++) {
      const u = [-7.05, -2.35, 2.35, 7.05][bi];
      g.addWindow(face, u, 0.45, 3.95, 6.4, (W - 1.0) * 0.5, {
        lit: true, coolLit: false, roomSeed: face * 9 + bi + 2,
        frameMat: MAT.METAL, sillMat: MAT.GRANITE, mullionCols: 3, hasTransom: true, hasSill: false,
      });
    }
  }

  // Curtain-Wall Shaft with Bright Architectural Ceramic Corner Shear Piers & Dark Aluminum Spandrels!
  const tW = 20.6;
  g.addBox(MAT.GRANITE, 0, 30.2, 0, tW, 44.0, tW, 3.2);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    g.addBox(MAT.CERAMIC, sx * (tW * 0.5 - 0.85), 30.2, sz * (tW * 0.5 - 0.85), 2.5, 44.4, 2.5, 2.8);
  }
  for (let face = 0; face < 4; face++) {
    for (let fl = 0; fl < 11; fl++) {
      const y = 9.1 + fl * 3.85;
      const out = tW * 0.5 + 0.16;
      if (face === 0) g.addBox(MAT.METAL, 0, y - 0.28,  out, tW - 3.4, 0.58, 0.30, 2.8);
      if (face === 1) g.addBox(MAT.METAL, 0, y - 0.28, -out, tW - 3.4, 0.58, 0.30, 2.8);
      if (face === 2) g.addBox(MAT.METAL,  out, y - 0.28, 0, 0.30, 0.58, tW - 3.4, 2.8);
      if (face === 3) g.addBox(MAT.METAL, -out, y - 0.28, 0, 0.30, 0.58, tW - 3.4, 2.8);

      for (let bi = 0; bi < 5; bi++) {
        const u = [-6.4, -3.2, 0, 3.2, 6.4][bi];
        const h1 = detHash(face + 11, fl + 7, bi + 3);
        const h2 = detHash(face + 19, fl + 2, bi + 13);
        g.addWindow(face, u, y, 3.00, 3.12, tW * 0.5, {
          lit: h1 > 0.56, coolLit: h2 > 0.42, // corporate HQ favors modern 4200K daylight offices!
          roomSeed: face * 17 + fl * 3 + bi,
          frameMat: MAT.METAL, sillMat: MAT.METAL, mullionCols: 2, hasTransom: false, hasSill: false,
        });
      }
    }
  }

  g.addBox(MAT.CERAMIC,  0, 52.7, 0, tW + 0.65, 1.2, tW + 0.65, 2.8);
  g.addBox(MAT.METAL,    0, 55.3, 0, 14.2, 4.2, 14.2, 2.6);
  g.addBox(MAT.CERAMIC,  0, 57.6, 0, 14.8, 0.5, 14.8, 2.8);
  g.addRooftopMechanical(57.85, 14.0, 14.0, 2);
  return g.finish();
}

// ============================================================================
// 3. Metropolitan Red-Brick & Carved Limestone Grand Hotel (`bldg_hotel`, 38m tall)
// ============================================================================
function buildGrandHotel() {
  const g = new MultiMatArchBuilder();
  const W = 23.2, D = 19.6;
  g.addSidewalkPlaza(W, D, 2.3);

  // Carved Limestone & Granite Boutique Ground Floor (0.2..6.5m) with Sloped Burgundy Cafe Awnings!
  g.addBox(MAT.GRANITE, 0, 1.0, 0, W + 0.16, 1.6, D + 0.16, 2.6);
  g.addBox(MAT.STONE,   0, 4.1, 0, W, 4.8, D, 3.0);
  g.addBox(MAT.STONE,   0, 6.7, 0, W + 0.85, 0.65, D + 0.85, 3.0);
  for (let face = 0; face < 4; face++) {
    const isZ = face < 2;
    const dist = (isZ ? D : W) * 0.5;
    const bays = isZ ? [-7.6, -2.55, 2.55, 7.6] : [-6.0, 0, 6.0];
    for (let bi = 0; bi < bays.length; bi++) {
      const u = bays[bi];
      g.addWindow(face, u, 0.62, 3.65, 4.15, dist, {
        lit: true, coolLit: false, roomSeed: face * 5 + bi + 1,
        frameMat: MAT.METAL, sillMat: MAT.GRANITE, mullionCols: 3, hasTransom: true, hasSill: true,
      });
      g.addAwning(MAT.AWNING, face, u, 5.32, dist, 4.15, 0.92, 1.48);
    }
  }

  // Red-Terracotta Brick Guestroom Tower + Carved Stone Quoins & Wrought-Iron Juliet Balconies!
  const bW = W - 0.6, bD = D - 0.6;
  g.addBox(MAT.BRICK, 0, 19.2, 0, bW, 25.0, bD, 2.4);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    g.addBox(MAT.STONE, sx * (bW * 0.5), 19.2, sz * (bD * 0.5), 1.2, 25.2, 1.2, 2.8);
  }
  for (let face = 0; face < 4; face++) {
    const isZ = face < 2;
    const dist = (isZ ? bD : bW) * 0.5;
    const bays = isZ ? [-7.8, -3.9, 0, 3.9, 7.8] : [-6.0, -2.0, 2.0, 6.0];
    for (let fl = 0; fl < 6; fl++) {
      const y = 8.25 + fl * 3.85;
      for (let bi = 0; bi < bays.length; bi++) {
        const u = bays[bi];
        const h1 = detHash(face + 23, fl + 5, bi + 1);
        g.addWindow(face, u, y, 2.38, 2.58, dist, {
          lit: h1 > 0.48, coolLit: false, roomSeed: face * 11 + fl * 7 + bi,
          frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: true, hasSill: true,
          hasBalcony: (fl % 2 === 1) && (bi % 2 === 0),
        });
      }
    }
  }

  g.addBox(MAT.STONE,   0, 31.9, 0, bW + 1.35, 0.85, bD + 1.35, 2.8);
  g.addBox(MAT.STONE,   0, 32.9, 0, bW + 0.55, 1.15, bD + 0.55, 2.8);
  g.addBox(MAT.CERAMIC, 0, 34.6, 0, bW - 6.2, 3.4, bD - 6.2, 2.8);
  g.addBox(MAT.WOOD,    0, 36.4, 0, bW - 5.2, 0.35, bD - 5.2, 2.4);
  g.addRooftopMechanical(36.55, bW - 6.5, bD - 6.5, 3);
  return g.finish();
}

// ============================================================================
// 4. Bright Ceramic-Travertine & Cedar-Soffit Terraced Tower (`bldg_futuristic`, 49m tall)
//    (Crisp sunlit architectural ceramic rainscreen tiles + warm cedar soffits — fixes dark grey blocks!)
// ============================================================================
function buildModernTerracedTower() {
  const g = new MultiMatArchBuilder();
  const W = 23.0, D = 21.0;
  g.addSidewalkPlaza(W, D, 2.35);

  // Sleek Charcoal-Granite Double-Height Flagship Retail Podium (0.2..7.3m)
  g.addBox(MAT.GRANITE, 0, 3.7, 0, W, 7.2, D, 2.8);
  g.addBox(MAT.CERAMIC, 0, 7.45, 0, W + 0.6, 0.55, D + 0.6, 2.6);
  for (let face = 0; face < 4; face++) {
    const isZ = face < 2;
    const dist = (isZ ? D : W) * 0.5;
    const bays = isZ ? [-7.2, 0, 7.2] : [-6.0, 0, 6.0];
    for (let bi = 0; bi < bays.length; bi++) {
      g.addWindow(face, bays[bi], 0.55, 5.2, 5.5, dist, {
        lit: true, coolLit: false, roomSeed: face * 7 + bi + 3,
        frameMat: MAT.METAL, sillMat: MAT.GRANITE, mullionCols: 4, hasTransom: true, hasSill: false,
      });
    }
  }

  // Bright Ceramic-Tile Core + Alternating Cantilevered Cedar-Soffit Sky Terraces (7.5..46.5m)
  const coreW = 18.8, coreD = 17.2;
  g.addBox(MAT.CERAMIC, 0, 26.8, 0, coreW, 38.8, coreD, 2.6);
  for (let fl = 0; fl < 9; fl++) {
    const ySlab = 7.5 + fl * 4.2;
    const shiftX = (fl % 2 === 0) ? 1.45 : -1.45;
    const shiftZ = (fl % 3 === 0) ? 1.05 : -0.85;
    const slabW = coreW + 4.1, slabD = coreD + 3.7;
    g.addBox(MAT.CERAMIC, shiftX, ySlab + 0.26, shiftZ, slabW, 0.52, slabD, 2.6);
    g.addBox(MAT.WOOD,    shiftX, ySlab - 0.04, shiftZ, slabW - 0.4, 0.08, slabD - 0.4, 2.2);
    g.addBox(MAT.METAL, shiftX, ySlab + 1.24, shiftZ + slabD * 0.5 - 0.06, slabW, 0.08, 0.08, 2.5);
    g.addBox(MAT.METAL, shiftX, ySlab + 1.24, shiftZ - slabD * 0.5 + 0.06, slabW, 0.08, 0.08, 2.5);
    g.addBox(MAT.METAL, shiftX + slabW * 0.5 - 0.06, ySlab + 1.24, shiftZ, 0.08, 0.08, slabD, 2.5);
    g.addBox(MAT.METAL, shiftX - slabW * 0.5 + 0.06, ySlab + 1.24, shiftZ, 0.08, 0.08, slabD, 2.5);

    for (let face = 0; face < 4; face++) {
      const isZ = face < 2;
      const dist = (isZ ? coreD : coreW) * 0.5;
      const bays = isZ ? [-6.0, -2.0, 2.0, 6.0] : [-5.2, 0, 5.2];
      for (let bi = 0; bi < bays.length; bi++) {
        const h1 = detHash(face + 41, fl + 9, bi);
        const h2 = detHash(face + 53, fl + 4, bi + 7);
        g.addWindow(face, bays[bi], ySlab + 0.52, 3.4, 3.36, dist, {
          lit: h1 > 0.52, coolLit: h2 > 0.72, roomSeed: face * 19 + fl * 5 + bi,
          frameMat: MAT.METAL, sillMat: MAT.CERAMIC, mullionCols: 2, hasTransom: false, hasSill: false,
        });
      }
    }
  }
  g.addBox(MAT.CERAMIC,  0, 46.3, 0, coreW + 2.4, 0.9, coreD + 2.4, 2.6);
  g.addBox(MAT.METAL,    0, 47.6, 0, 11.2, 1.9, 10.2, 2.6);
  g.addBox(MAT.LED_WARM, 0, 45.7, 0, coreW + 2.5, 0.18, coreD + 2.5, 1.0);
  g.addRooftopMechanical(48.55, 10.8, 9.8, 4);
  return g.finish();
}

// ============================================================================
// 5. Heritage Brownstone, Limestone & Granite Corner Boutique Building (`bldg_corner_retail`, 30m tall)
//    (Brings classic mid-rise human-scale street wall & corner tower silhouette to intersections!)
// ============================================================================
function buildCornerRetailBuilding() {
  const g = new MultiMatArchBuilder();
  const W = 20.4, D = 20.4;
  g.addSidewalkPlaza(W, D, 2.3);

  // Granite & Carved Limestone Arcade Ground Floor (0.2..6.2m) with Boutique Canopies
  g.addBox(MAT.GRANITE, 0, 3.2, 0, W, 6.2, D, 2.6);
  g.addBox(MAT.STONE,   0, 6.45, 0, W + 0.9, 0.65, D + 0.9, 2.8);
  for (let face = 0; face < 4; face++) {
    for (let bi = 0; bi < 3; bi++) {
      const u = [-5.8, 0, 5.8][bi];
      g.addWindow(face, u, 0.58, 4.1, 4.4, W * 0.5, {
        lit: true, coolLit: false, roomSeed: face * 11 + bi,
        frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 3, hasTransom: true, hasSill: true,
      });
      g.addAwning(MAT.AWNING, face, u, 5.28, W * 0.5, 4.3, 0.85, 1.38);
    }
  }

  // 5-Story Heritage Brownstone Upper Facade (6.5..25.8m) + Prominent Corner Limestone Rotunda Pier!
  const uW = 19.6;
  g.addBox(MAT.BROWNSTN, 0, 16.2, 0, uW, 19.4, uW, 2.3);
  // Sculpted Neo-Classical Corner Tower Pavilion on (+X, +Z) intersection corner!
  g.addBox(MAT.STONE, uW * 0.5 - 1.5, 17.6, uW * 0.5 - 1.5, 4.2, 24.8, 4.2, 2.6);
  g.addBox(MAT.METAL, uW * 0.5 - 1.5, 30.6, uW * 0.5 - 1.5, 3.2, 1.6, 3.2, 2.2);

  for (let face = 0; face < 4; face++) {
    for (let fl = 0; fl < 5; fl++) {
      const y = 7.8 + fl * 3.65;
      for (let bi = 0; bi < 4; bi++) {
        const u = [-6.3, -2.1, 2.1, 6.3][bi];
        // Skip window overlapping the raised corner stone pavilion
        if ((face === 0 && bi === 3) || (face === 2 && bi === 0)) continue;
        const h1 = detHash(face + 61, fl + 3, bi + 5);
        g.addWindow(face, u, y, 2.35, 2.55, uW * 0.5, {
          lit: h1 > 0.46, coolLit: detHash(face + 7, fl, bi) > 0.65,
          roomSeed: face * 13 + fl * 7 + bi,
          frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: true, hasSill: true,
          hasBalcony: fl === 1 || fl === 3,
        });
      }
    }
  }
  // Projecting Carved Stone Cornice + Dark Metal Mansard Penthouse & Rooftop HVAC
  g.addBox(MAT.STONE, 0, 26.2, 0, uW + 1.4, 0.9, uW + 1.4, 2.6);
  g.addBox(MAT.METAL, 0, 28.0, 0, uW - 3.6, 2.8, uW - 3.6, 2.4);
  g.addRooftopMechanical(29.4, uW - 4.2, uW - 4.2, 5);
  return g.finish();
}

// ============================================================================
// 6. Luxury Oceanfront Beach Resort Hotel (`bldg_resort`, 16.5m tall, 34x30m)
// ============================================================================
function buildBeachResort() {
  const g = new MultiMatArchBuilder();
  const W = 34.0, D = 30.0;

  g.addBox(MAT.STONE, 0, 0.35, 0, W, 1.1, D, 3.2);
  g.addBox(MAT.POOL,  0, 0.94, 6.2, 16.5, 0.12, 9.8, 3.0);
  g.addBox(MAT.WOOD, -11.5, 0.94, 6.2, 5.5, 0.10, 10.2, 2.0);
  g.addBox(MAT.WOOD,  11.5, 0.94, 6.2, 5.5, 0.10, 10.2, 2.0);

  const mainH = 14.8;
  g.addBox(MAT.STUCCO, 0, 0.9 + mainH * 0.5, -7.2, 32.0, mainH, 12.6, 3.2);
  g.addBox(MAT.STUCCO, -12.6, 0.9 + 11.2 * 0.5, 5.8, 6.8, 11.2, 14.0, 3.2);
  g.addBox(MAT.STUCCO,  12.6, 0.9 + 11.2 * 0.5, 5.8, 6.8, 11.2, 14.0, 3.2);

  for (let fl = 0; fl < 4; fl++) {
    const y = 1.2 + fl * 3.55;
    if (fl > 0) {
      g.addBox(MAT.STUCCO, 0, y, -0.2, 32.6, 0.34, 2.2, 3.2);
      g.addBox(MAT.WOOD,   0, y - 0.19, -0.2, 32.0, 0.08, 2.0, 2.2);
      g.addBox(MAT.METAL,  0, y + 1.05, 0.85, 32.4, 0.08, 0.08, 2.5);
    }
    for (let bi = 0; bi < 6; bi++) {
      const u = [-12.0, -7.2, -2.4, 2.4, 7.2, 12.0][bi];
      g.addWindow(0, u, y + 0.18, 3.8, 2.95, -0.9, {
        lit: fl === 0 || detHash(71, fl, bi) > 0.44, coolLit: false, roomSeed: fl * 7 + bi,
        frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: false, hasSill: false,
      });
      g.addWindow(1, u, y + 0.18, 3.8, 2.95, 13.5, {
        lit: fl === 0 || detHash(83, fl, bi) > 0.50, coolLit: false, roomSeed: fl * 5 + bi + 2,
        frameMat: MAT.METAL, sillMat: MAT.STONE, mullionCols: 2, hasTransom: false, hasSill: false,
      });
    }
  }
  g.addBox(MAT.WOOD,     0, 15.9, -7.2, 34.0, 0.45, 14.8, 2.4);
  g.addBox(MAT.STUCCO,   0, 16.3, -7.2, 33.6, 0.42, 14.4, 3.2);
  g.addBox(MAT.WOOD, -12.6, 12.3,  5.8,  7.8, 0.35, 15.2, 2.4);
  g.addBox(MAT.WOOD,  12.6, 12.3,  5.8,  7.8, 0.35, 15.2, 2.4);
  g.addBox(MAT.LED_WARM, 0, 15.5,  0.2, 32.0, 0.16, 0.16, 1.0);
  return g.finish();
}

function writeGLB(outPath, { meshes, materials, images }) {
  const binChunks = [];
  let binOffset = 0;
  const bufferViews = [], accessors = [];
  const pushBuf = (typedOrBuf, target) => {
    const raw = Buffer.isBuffer(typedOrBuf) ? typedOrBuf : Buffer.from(typedOrBuf.buffer, typedOrBuf.byteOffset, typedOrBuf.byteLength);
    const pad = (4 - (binOffset & 3)) & 3;
    if (pad) { binChunks.push(Buffer.alloc(pad)); binOffset += pad; }
    const bvIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: raw.length, ...(target ? { target } : {}) });
    binChunks.push(raw); binOffset += raw.length;
    return bvIdx;
  };
  const pushAcc = (typed, compType, type, target, computeMinMax = false) => {
    const bv = pushBuf(typed, target);
    const compCnt = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : type === 'VEC3' ? 3 : 4;
    const count = typed.length / compCnt;
    const acc = { bufferView: bv, componentType: compType, count, type };
    if (computeMinMax) {
      const mn = Array(compCnt).fill(Infinity), mx = Array(compCnt).fill(-Infinity);
      for (let i = 0; i < count; i++) for (let k = 0; k < compCnt; k++) {
        const v = typed[i * compCnt + k];
        if (v < mn[k]) mn[k] = v; if (v > mx[k]) mx[k] = v;
      }
      acc.min = mn; acc.max = mx;
    }
    const idx = accessors.length;
    accessors.push(acc);
    return idx;
  };

  const gltfImages = images.map((png) => ({ bufferView: pushBuf(png), mimeType: 'image/png' }));
  const gltfTextures = gltfImages.map((_, i) => ({ source: i }));
  const gltfMeshes = meshes.map((m) => ({
    name: m.name,
    primitives: m.prims.map((pr) => ({
      attributes: {
        POSITION: pushAcc(pr.data.positions, 5126, 'VEC3', 34962, true),
        NORMAL: pushAcc(pr.data.normals, 5126, 'VEC3', 34962),
        TEXCOORD_0: pushAcc(pr.data.uvs, 5126, 'VEC2', 34962),
      },
      indices: pushAcc(pr.data.indices, 5125, 'SCALAR', 34963),
      material: pr.materialIdx,
    })),
  }));
  const gltfNodes = gltfMeshes.map((m, i) => ({ name: `${m.name}_node`, mesh: i }));
  const gltf = {
    asset: { version: '2.0', generator: 'Nano3D Photoreal Multi-Architecture Builder' },
    extensionsUsed: ['KHR_materials_emissive_strength'],
    scene: 0, scenes: [{ nodes: gltfNodes.map((_, i) => i) }],
    nodes: gltfNodes, meshes: gltfMeshes, materials,
    textures: gltfTextures, images: gltfImages, accessors, bufferViews, buffers: [{ byteLength: binOffset }],
  };
  const jsonBytes = Buffer.from(JSON.stringify(gltf), 'utf8');
  const jsonPad = (4 - (jsonBytes.length & 3)) & 3;
  const jsonChunk = Buffer.concat([jsonBytes, Buffer.alloc(jsonPad, 0x20)]);
  const binPad = (4 - (binOffset & 3)) & 3;
  const binBody = Buffer.concat([...binChunks, Buffer.alloc(binPad)]);
  const totalLen = 12 + 8 + jsonChunk.length + 8 + binBody.length;
  const out = Buffer.allocUnsafe(totalLen);
  out.writeUInt32LE(0x46546c67, 0); out.writeUInt32LE(2, 4); out.writeUInt32LE(totalLen, 8);
  out.writeUInt32LE(jsonChunk.length, 12); out.writeUInt32LE(0x4e4f534a, 16);
  jsonChunk.copy(out, 20);
  const binHdrOff = 20 + jsonChunk.length;
  out.writeUInt32LE(binBody.length, binHdrOff); out.writeUInt32LE(0x004e4942, binHdrOff + 4);
  binBody.copy(out, binHdrOff + 8);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, out);
  return out.length;
}

console.log('Loading 9 REAL photographed Poly Haven CC0 architectural PBR sets + 3 multi-room window atlases...');
const tCeramic  = loadPolyHavenTriple('rectangular_facade_tiles', 512, [1.06, 1.04, 1.00]);
const tStone    = loadPolyHavenTriple('large_sandstone_blocks_01', 512, [1.02, 0.98, 0.92]);
const tBrick    = loadPolyHavenTriple('brick_wall_001', 512, [1.04, 0.94, 0.88]);
const tBrownstn = loadPolyHavenTriple('brick_wall_005', 512, [0.98, 0.92, 0.88]);
const tGranite  = loadPolyHavenTriple('granite_tile_02', 512, [0.68, 0.70, 0.74]);
const tPaver    = loadPolyHavenTriple('herringbone_pavement_02', 512, [0.94, 0.92, 0.90]);
const tStucco   = loadPolyHavenTriple('beige_wall_001', 512, [1.04, 1.01, 0.96]);
const tMetal    = loadPolyHavenTriple('metal_plate_02', 512, [0.36, 0.40, 0.45]);
const tWood     = loadPolyHavenTriple('oak_wood_planks', 512, [0.96, 0.84, 0.72]);

const tGlass    = makeMultiRoomWindowAtlas('dark', 512);
const tLitWarm  = makeMultiRoomWindowAtlas('warm', 512);
const tLitCool  = makeMultiRoomWindowAtlas('cool', 512);

const images = [
  tCeramic.albedoPng,  tCeramic.normalPng,  tCeramic.ormPng,  // 0..2
  tStone.albedoPng,    tStone.normalPng,    tStone.ormPng,    // 3..5
  tBrick.albedoPng,    tBrick.normalPng,    tBrick.ormPng,    // 6..8
  tBrownstn.albedoPng, tBrownstn.normalPng, tBrownstn.ormPng, // 9..11
  tGranite.albedoPng,  tGranite.normalPng,  tGranite.ormPng,  // 12..14
  tPaver.albedoPng,    tPaver.normalPng,    tPaver.ormPng,    // 15..17
  tStucco.albedoPng,   tStucco.normalPng,   tStucco.ormPng,   // 18..20
  tMetal.albedoPng,    tMetal.normalPng,    tMetal.ormPng,    // 21..23
  tWood.albedoPng,     tWood.normalPng,     tWood.ormPng,     // 24..26
  tGlass.albedoPng,    tGlass.normalPng,    tGlass.ormPng,    // 27..29
  tLitWarm.albedoPng,  tLitWarm.normalPng,  tLitWarm.ormPng,  // 30..32
  tLitCool.albedoPng,  tLitCool.normalPng,  tLitCool.ormPng,  // 33..35
];

const mkTex = (name, baseIdx, extra = {}) => ({
  name,
  pbrMetallicRoughness: {
    baseColorFactor: extra.baseColor || [1, 1, 1, 1],
    metallicFactor: extra.metallic ?? 1.0,
    roughnessFactor: extra.roughness ?? 1.0,
    baseColorTexture: { index: baseIdx },
    metallicRoughnessTexture: { index: baseIdx + 2 },
  },
  normalTexture: { index: baseIdx + 1, scale: extra.normalScale ?? 1.0 },
  occlusionTexture: { index: baseIdx + 2 },
  ...(extra.emissive ? {
    emissiveFactor: extra.emissive,
    ...(extra.emissiveTex !== false ? { emissiveTexture: { index: baseIdx } } : {}),
    extensions: { KHR_materials_emissive_strength: { emissiveStrength: extra.emStrength ?? 1.0 } },
  } : {}),
});
const mkFlat = (name, col, met, rgh, em = null, emS = 1.0) => ({
  name,
  pbrMetallicRoughness: { baseColorFactor: col, metallicFactor: met, roughnessFactor: rgh },
  ...(em ? { emissiveFactor: em, extensions: { KHR_materials_emissive_strength: { emissiveStrength: emS } } } : {}),
});

const materials = [
  mkTex('arch_ceramic_tiles',  0,  { metallic: 0.04 }),                                                  // 0
  mkTex('arch_sandstone',      3,  { metallic: 0.0 }),                                                   // 1
  mkTex('arch_red_brick',      6,  { metallic: 0.0 }),                                                   // 2
  mkTex('arch_brownstone',     9,  { metallic: 0.0 }),                                                   // 3
  mkTex('arch_dark_granite',   12, { metallic: 0.08, roughness: 0.55 }),                                 // 4
  mkTex('arch_paver_apron',    15, { metallic: 0.0 }),                                                   // 5
  mkTex('arch_stucco',         18, { metallic: 0.0 }),                                                   // 6
  mkTex('arch_dark_metal',     21, { metallic: 0.86, roughness: 0.60 }),                                 // 7
  mkTex('arch_oak_wood',       24, { metallic: 0.0 }),                                                   // 8
  mkTex('arch_curtain_glass',  27, { metallic: 0.25, roughness: 0.06 }),                                 // 9
  // Textured emissive (`emissiveTexture = baseIdx`) so only interior lamps/vitrines glow while dark glass reflects the car!
  mkTex('arch_interior_warm',  30, { metallic: 0.12, roughness: 0.06, emissive: [1.0, 0.78, 0.46], emStrength: 2.25 }), // 10
  mkTex('arch_interior_cool',  33, { metallic: 0.14, roughness: 0.06, emissive: [0.82, 0.94, 1.00], emStrength: 2.15 }), // 11
  mkFlat('arch_awning_canvas', [0.48, 0.10, 0.12, 1], 0.0, 0.86),                                        // 12
  mkFlat('arch_resort_pool',   [0.08, 0.62, 0.78, 1], 0.12, 0.08, [0.06, 0.45, 0.60], 0.85),             // 13
  mkFlat('arch_warm_led',      [1.0, 0.86, 0.62, 1],  0.1, 0.18, [1.0, 0.78, 0.45], 2.4),                // 14
];

const meshes = [
  { name: 'bldg_artdeco',       prims: buildArtDecoSkyscraper() },
  { name: 'bldg_office',        prims: buildOfficeSkyscraper() },
  { name: 'bldg_hotel',         prims: buildGrandHotel() },
  { name: 'bldg_futuristic',    prims: buildModernTerracedTower() },
  { name: 'bldg_corner_retail', prims: buildCornerRetailBuilding() },
  { name: 'bldg_resort',        prims: buildBeachResort() },
];

for (const m of meshes) {
  const tris = m.prims.reduce((s, p) => s + ((p.data.indices.length / 3) | 0), 0);
  console.log(`  + ${m.name.padEnd(20)} ${String(tris).padStart(6)} crisp CAD tris (${m.prims.length} PBR materials)`);
}

const glbPath = path.join(OUT_DIR, '_arch_buildings_tmp.glb');
const n3dPath = path.join(OUT_DIR, 'arch_buildings.n3d');
const glbBytes = writeGLB(glbPath, { meshes, materials, images });
const glbGz = zlib.gzipSync(fs.readFileSync(glbPath), { level: 9 }).length;
const rep = convertFile(glbPath, n3dPath, { texSize: 512, quantBits: 13, auditPsnr: true });
fs.unlinkSync(glbPath);

console.log(`\nDONE! arch_buildings.n3d: ${(rep.total_bytes / 1024).toFixed(1)} KB (${(glbBytes / rep.total_bytes).toFixed(2)}x smaller than ${(glbBytes / 1048576).toFixed(2)} MB raw GLB / ${(glbGz / rep.total_bytes).toFixed(2)}x vs gz GLB) | ${materials.length} mats | ${rep.textures.length} AVIF maps!`);
