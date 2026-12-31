# Third-Party Assets & Attributions

The **Nano3D** engine, SDK, runtime plugins, AOT converter, and tooling (`src/`, `dist/`, `types/`, `tools/`, `spec/`) are governed by the **Nano3D Proprietary Commercial License** (see [LICENSE](./LICENSE)).

The showcase racing demo under [`examples/open-world-racing/`](./examples/open-world-racing/) bundles third-party 3D models, PBR textures, and audio assets under their respective permissive open licenses listed below. The root proprietary license does **not** restrict or supersede the original licenses of these third-party showcase assets.

---

## 1. 3D Vehicle Models (`examples/open-world-racing/assets/`)

| Asset | Model | Author | License |
|---|---|---|---|
| `ferrari_458.n3d` | Ferrari 458 Italia | vicent091036 (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `aventador.n3d` | Lamborghini Aventador | Sketchfab / community model | MIT |
| `porsche_911.n3d` / `traffic_fleet.n3d` | 1975 Porsche 911 (930) Turbo | Karol Miklas (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `bmw_m4.n3d` / `traffic_fleet.n3d` | BMW M4 Competition (G82) | SRT Performance (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `traffic_fleet.n3d` | Tesla Model 3 | Ameer Studio (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `traffic_fleet.n3d` | Mercedes-Benz Maybach S 580 (2022) | Mpgs Studios (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `traffic_fleet.n3d` | Toyota GR Supra | thelightning (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

*Modifications made for real-time WebGPU playback:* converted from glTF/GLB into `.n3d` format with 3-level Half-Edge QEM Cluster-LODs, wheel sub-mesh extraction for independent spinning/steering, and PBR material normalization.

---

## 2. Environment Textures & Botanical Assets (`examples/open-world-racing/assets/`)

| Asset / Pack | Source | License |
|---|---|---|
| Terrain, highway, macro-scanned asphalt (`scan_alb/nor/arm`), concrete, sand, grass, gravel, cliff, rock, and architectural facade PBR sets (`asphalt_track`, `concrete_pavement_02`, `coast_sand_03`, `aerial_grass_rock`, `cliff_side`, `rock_face`, `bark_brown_02`, `concrete_tile_facade`, `large_sandstone_blocks_01`, `brick_wall_001`, `beige_wall_001`, `metal_plate_02`, `oak_wood_planks`, etc.) | [Poly Haven](https://polyhaven.com/) / [ambientCG](https://ambientcg.com/) | [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) |
| Botanical tree geometry & bark/foliage maps (`botanical_trees.n3d`) | `@dgreenheck/ez-tree` & [ambientCG](https://ambientcg.com/) | MIT (`ez-tree`) / [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (textures) |

---

## 3. Audio Assets (`examples/open-world-racing/assets/audio/`)

| Asset | Source | License |
|---|---|---|
| Engine / tire / drift sound loops | [pmndrs/racing-game](https://github.com/pmndrs/racing-game) | MIT |
| UI & impact sound effects | [Kenney](https://kenney.nl/) | [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) |

---

## 4. Development & Benchmark Dependencies (`devDependencies`, not bundled into Nano3D runtime)

- **`esbuild`** (`^0.28.2`) — MIT License (used only during build/bundling).
- **`three`** (`^0.188.0`) — MIT License (used exclusively as a benchmark baseline in `tools/build-bundle.mjs`, `tools/bench-cpu.mjs`, and `demo/`).
