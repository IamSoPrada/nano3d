/**
 * Nano Horizon — Studio Automotive & Architectural Material Calibration (`materials.js`).
 *
 * Addresses every vehicle material by its stable local index inside its `.n3d` asset
 * (`asset.materialIds[localIdx]`), restoring deep clearcoat paint, metallic/chrome rims,
 * matte tyre rubber, tinted glass, and balanced lamp emission across all 4 garage cars
 * and the 5-model city traffic fleet, plus day/night window glass vs interior lighting
 * and natural warm foliage tones.
 */

const BLACK = [0.02, 0.02, 0.022];
const RUBBER = [0.022, 0.022, 0.024];
const CHROME = [0.92, 0.93, 0.95];
const GLASS = [0.012, 0.014, 0.016];

// [baseColor | null, roughness | null, metallic | null, clearcoat, emissiveFactor?, alpha?]
export const VEHICLE_MATERIALS = {
  ferrari: {
    0: [[0.1, 0.02, 0.02], 0.6, 0, 0],
    1: [null, null, null, 0, 0.42],
    2: [RUBBER, 0.7, 0, 0],
    3: [[0.6, 0.61, 0.63], 0.3, 0.95, 0],
    4: [null, null, null, 0, 0.35],
    5: [null, null, null, 0, 0.35],
    6: [[0.03, 0.024, 0.021], 0.62, 0, 0],
    7: [[0.018, 0.018, 0.02], 0.46, 0, 0],
    8: [[1, 1, 1], 1, 0, 0], // Tyre: colour and roughness come from its texture
    9: [GLASS, null, null, 0.45, 1, 0.24], // Clearcoat on glass = mirrors the surroundings
    10: [CHROME, 0.1, 1, 0],
    13: [RUBBER, 0.75, 0, 0],
    14: [[0.56, 0.006, 0.006], 0.36, 0.35, 1],
    16: [[0.8, 0.5, 0.01], 0.4, 0, 0],
    17: [null, null, null, 1, 1, 0.06], // Headlight cover
  },
  aventador: {
    1: [[0.8, 0.42, 0.008], 0.36, 0.25, 1],
    12: [[0.8, 0.42, 0.008], 0.36, 0.25, 1],
    2: [BLACK, 0.52, 0, 0],
    3: [[0.03, 0.03, 0.032], 0.38, 0, 0],
    5: [[0.014, 0.014, 0.015], 0.3, 0, 0],
    6: [BLACK, 0.36, 0, 0],
    7: [[0.13, 0.133, 0.14], 0.34, 0.9, 0],
    8: [null, null, null, 0, 0.35],
    9: [CHROME, 0.12, 1, 0],
    11: [CHROME, 0.12, 1, 0],
    10: [GLASS, null, null, 0.45, 1, 0.42],
    13: [GLASS, null, null, 0.45, 1, 0.42],
    14: [null, null, null, 0, 0.5],
    15: [null, null, null, 0, 0.5],
    16: [null, null, null, 0, 0.5],
    17: [[0.62, 0.16, 0.01], 0.46, 0, 0],
    18: [[0.36, 0.36, 0.37], 0.4, 0.95, 0],
  },
  porsche: {
    0: [[0.8, 0.81, 0.83], 0.2, 1, 0],
    1: [RUBBER, 0.88, 0, 0],
    2: [RUBBER, 0.5, 0, 0],
    3: [null, null, null, 0, 0.3],
    4: [null, null, null, 0, 0.42],
    5: [[0.56, 0.008, 0.008], 0.36, 0.35, 1],
    6: [[0.7, 0.7, 0.67], 0.55, 0, 0],
    7: [GLASS, null, null, 0.45, 1, 0.42],
  },
  bmwm4: {
    0: [[0.62, 0.63, 0.66], 0.24, 1, 0],
    1: [RUBBER, 0.88, 0, 0],
    2: [RUBBER, 0.46, 0, 0],
    3: [[0.62, 0.03, 0.012], 0.46, 0, 0],
    4: [null, null, null, 0, 0.3],
    5: [null, null, null, 0, 0.42],
    6: [[0.008, 0.19, 0.105], 0.34, 0.55, 1],
    7: [GLASS, null, null, 0.45, 1, 0.42],
  },
  fleet: {
    0: [[0.8, 0.46, 0.012], 0.38, 0.1, 1],
    1: [[0.05, 0.058, 0.072], 0.36, 0.45, 1],
    2: [[0.018, 0.13, 0.52], 0.36, 0.45, 1],
    3: [[0.62, 0.64, 0.67], 0.38, 0.3, 1],
    4: [[0.016, 0.018, 0.024], 0.36, 0.2, 1],
    5: [GLASS, 0.05, 0, 1],
    6: [CHROME, 0.12, 1, 0],
    7: [[0.62, 0.63, 0.66], 0.26, 1, 0],
    8: [RUBBER, 0.88, 0, 0],
    9: [RUBBER, 0.5, 0, 0],
    10: [[0.62, 0.03, 0.012], 0.46, 0, 0],
    11: [null, null, null, 0, 0.3],
    12: [null, null, null, 0, 0.42],
    17: [[0.7, 0.7, 0.67], 0.55, 0, 0],
    18: [[0.2, 0.205, 0.215], 0.3, 0.95, 0],
  },
};

const LEAF_SIGNATURE = [
  [0.92, 1.0, 0.86],
  [0.84, 0.94, 0.82],
  [0.86, 0.94, 0.78],
];

/**
 * Normalizes acid-green foliage albedo slots BEFORE impostor atlases are baked,
 * so 3D tree crowns and distant 8x8 octahedral impostors match seamlessly.
 */
export function applyNaturalFoliageTint(renderer) {
  const m = renderer._matF32;
  let changed = 0;
  for (let i = 0; i < renderer._matCnt; i++) {
    const o = i * 16;
    if (LEAF_SIGNATURE.some((c) => Math.abs(m[o] - c[0]) < 0.02 && Math.abs(m[o + 1] - c[1]) < 0.02 && Math.abs(m[o + 2] - c[2]) < 0.02)) {
      m[o] = 1.14;
      m[o + 1] = 0.80;
      m[o + 2] = 0.86;
      changed++;
    }
  }
  if (changed > 0) {
    renderer.device.queue.writeBuffer(renderer.matUbo, 0, renderer._matData);
    renderer._matDirty = false;
  }
  return changed;
}

export function createMaterialDirector(renderer, vehicleAssets, archAsset = null) {
  const m = renderer._matF32;
  const base = m.slice();

  const nearVec3 = (slot, off, target) =>
    Math.abs(base[slot * 16 + off] - target[0]) < 0.025 &&
    Math.abs(base[slot * 16 + off + 1] - target[1]) < 0.025 &&
    Math.abs(base[slot * 16 + off + 2] - target[2]) < 0.025;

  const brightWindowSlots = [];
  const warmWindowSlots = [];
  const darkCurtainGlassSlots = [];
  if (archAsset?.materialIds) {
    // Local slot 9 = arch_curtain_glass, 10 = arch_interior_warm, 11 = arch_interior_cool
    if (archAsset.materialIds[9] != null) darkCurtainGlassSlots.push(archAsset.materialIds[9]);
    if (archAsset.materialIds[10] != null) warmWindowSlots.push(archAsset.materialIds[10]);
    if (archAsset.materialIds[11] != null) warmWindowSlots.push(archAsset.materialIds[11]);
  }
  for (let i = 0; i < renderer._matCnt; i++) {
    if (warmWindowSlots.includes(i) || darkCurtainGlassSlots.includes(i)) continue;
    if (nearVec3(i, 4, [2.4, 1.87, 1.08]) || nearVec3(i, 4, [1.472, 1.054, 0.496])) {
      brightWindowSlots.push(i);
    } else if (nearVec3(i, 4, [0.483, 0.357, 0.189]) || nearVec3(i, 4, [0.399, 0.462, 0.525])) {
      warmWindowSlots.push(i);
    }
  }

  function applyVehicles(timeIdx = 0) {
    let count = 0;
    for (const [carKey, table] of Object.entries(VEHICLE_MATERIALS)) {
      const asset = vehicleAssets[carKey];
      if (!asset) continue;
      for (const [localIdx, spec] of Object.entries(table)) {
        const id = asset.materialIds[localIdx];
        if (id == null) continue;
        const [col, rough, metal, coat, em, alpha] = spec;
        const o = id * 16;
        if (col) {
          m[o] = col[0];
          m[o + 1] = col[1];
          m[o + 2] = col[2];
        }
        if (rough != null) m[o + 7] = rough;
        if (metal != null) m[o + 8] = metal;
        m[o + 11] = coat;
        if (alpha != null) m[o + 3] = alpha;
        if (em != null) {
          const nightBoost = em < 0.36 && timeIdx === 1 ? 1.6 : 1.0;
          m[o + 4] = base[o + 4] * em * nightBoost;
          m[o + 5] = base[o + 5] * em * nightBoost;
          m[o + 6] = base[o + 6] * em * nightBoost;
        }
        count++;
      }
    }
    renderer._matDirty = true;
    return count;
  }

  function applyWorld(timeIdx = 0) {
    applyVehicles(timeIdx);
    // Double-glazed Low-E architectural glass clearcoat (1.75 => F0 ~ 0.23 normal-incidence reflection!)
    // enables live Screen-Space Reflections of the player car, headlights/taillights & streetscape in windows!
    const kBright = [0.36, 0.92, 0.01][timeIdx] ?? 0.36;
    for (let s = 0; s < brightWindowSlots.length; s++) {
      const o = brightWindowSlots[s] * 16;
      m[o] = 0.028;
      m[o + 1] = 0.036;
      m[o + 2] = 0.046;
      m[o + 4] = base[o + 4] * kBright;
      m[o + 5] = base[o + 5] * kBright;
      m[o + 6] = base[o + 6] * kBright;
      m[o + 7] = 0.05;
      m[o + 8] = 0.0;
      m[o + 11] = 1.75;
    }

    for (let s = 0; s < darkCurtainGlassSlots.length; s++) {
      const o = darkCurtainGlassSlots[s] * 16;
      m[o] = base[o] * 0.55;
      m[o + 1] = base[o + 1] * 0.58;
      m[o + 2] = base[o + 2] * 0.62;
      m[o + 7] = 0.045;
      m[o + 8] = 0.12;
      m[o + 11] = 1.85;
    }

    // Sunset (0): recessed warm interiors + strong Low-E exterior car/sky reflection
    // Night (1): glowing interior rooms + crisp exterior car headlight/taillight reflections
    // Noon (2): dark tinted glass dominated by live car & sky reflections
    const kWarm = [0.42, 0.88, 0.02][timeIdx] ?? 0.42;
    const bWarm = [0.44, 0.72, 0.14][timeIdx] ?? 0.44;
    for (let s = 0; s < warmWindowSlots.length; s++) {
      const o = warmWindowSlots[s] * 16;
      m[o] = base[o] * bWarm;
      m[o + 1] = base[o + 1] * bWarm;
      m[o + 2] = base[o + 2] * bWarm;
      m[o + 4] = base[o + 4] * kWarm;
      m[o + 5] = base[o + 5] * kWarm;
      m[o + 6] = base[o + 6] * kWarm;
      m[o + 7] = 0.048;
      m[o + 8] = 0.06;
      m[o + 11] = 1.75;
    }
    renderer._matDirty = true;
  }

  applyWorld(0);
  return { applyVehicles, applyWorld };
}
