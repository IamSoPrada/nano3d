# Third-Party Assets & Attributions

The **Nano3D** engine, SDK, runtime plugins, AOT converter, and tooling (`src/`, `dist/`, `types/`, `tools/`, `spec/`), and the code of the demos (`demo/`, `examples/`), are released under the **MIT License** (see [LICENSE](./LICENSE)).

The showcase racing demo under [`examples/open-world-racing/`](./examples/open-world-racing/) bundles third-party 3D models, PBR textures, and audio assets under their respective permissive open licenses listed below. The root license does **not** restrict or supersede the original licenses of these third-party showcase assets.

---

## 1. 3D Vehicle Models (`examples/open-world-racing/assets/`)

| Asset | Model | Author | License |
|---|---|---|---|
| `ferrari_458.n3d` | Ferrari 458 Italia | vicent091036 (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `aventador.n3d` | Lamborghini Aventador | Taken from [moizahmad418/aventador-3d-configurator](https://github.com/moizahmad418/aventador-3d-configurator), Copyright (c) 2018 moizahmad418. Its README says the model came from tf3dm.com, the original modeller is not named there | MIT (licence of that repository) |
| `porsche_911.n3d` / `traffic_fleet.n3d` | 1975 Porsche 911 (930) Turbo | Karol Miklas (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `bmw_m4.n3d` / `traffic_fleet.n3d` | BMW M4 Competition (G82) | SRT Performance (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `traffic_fleet.n3d` | Tesla Model 3 | Ameer Studio (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `traffic_fleet.n3d` | Mercedes-Benz Maybach S 580 (2022) | Mpgs Studios (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `traffic_fleet.n3d` | Toyota GR Supra | thelightning (Sketchfab) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

*Modifications made for real-time WebGPU playback:* converted from glTF/GLB into `.n3d` format with 3-level Half-Edge QEM Cluster-LODs, wheel sub-mesh extraction for independent spinning/steering, and PBR material normalization.

---

### Driver Character

| Asset | Model | Author | License |
|---|---|---|---|
| `driver.n3d` | [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) avatar `Male_Adult_20` and Rocketbox motion clips | Microsoft | MIT |

*Modifications:* converted to `.n3d`, textures resized, skin roughness retuned.

```text
MIT License

Copyright (c) 2020 Microsoft

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Environment Textures & Botanical Assets (`examples/open-world-racing/assets/`)

| Asset / Pack | Source | License |
|---|---|---|
| Terrain, highway, macro-scanned asphalt (`scan_alb/nor/arm`), concrete, sand, grass, gravel, cliff, rock, and architectural facade PBR sets (`asphalt_track`, `concrete_pavement_02`, `coast_sand_03`, `aerial_grass_rock`, `cliff_side`, `red_mud_stones`, `forrest_ground_03`, `rock_face`, `bark_brown_02`, `concrete_tile_facade`, `rectangular_facade_tiles`, `granite_tile_02`, `herringbone_pavement_02`, `large_sandstone_blocks_01`, `brick_wall_001`, `brick_wall_005`, `beige_wall_001`, `metal_plate_02`, `oak_wood_planks`, etc.) | [Poly Haven](https://polyhaven.com/) / [ambientCG](https://ambientcg.com/) | [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) |
| Photoscanned urban streetscape & street-furniture 3D models (`urban_props.n3d`: `street_lamp_01`, `planter_box_01`, `shrub_02`, `painted_wooden_bench`, `fire_hydrant`, `metal_trash_can`, `utility_box_01`, `exterior_aircon_unit`, `concrete_road_barrier`) | [Poly Haven](https://polyhaven.com/models) | [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) |
| Botanical tree geometry & bark/foliage maps (`botanical_trees.n3d`) | `@dgreenheck/ez-tree` & [ambientCG](https://ambientcg.com/) | MIT (`ez-tree`) / [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (textures) |

---

## 3. Audio Assets (`examples/open-world-racing/assets/audio/`)

| Asset | Source & Author | License |
|---|---|---|
| `cars/ferrari_idle.ogg`, `cars/ferrari_pop.ogg` | Extracted & phase-looped from [`File:Ferrari 458 Italia with Fi Exhaust - engine and exhaust sound (YouTube bGvBhSWv1dw).opus`](https://commons.wikimedia.org/wiki/File:Ferrari_458_Italia_with_Fi_Exhaust_-_engine_and_exhaust_sound_(YouTube_bGvBhSWv1dw).opus) by **FiExhaust** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `cars/ferrari_mid.ogg`, `cars/ferrari_high.ogg` | Extracted & pitch-stabilized from [`File:Ferrari 458 Speciale with Novitec exhaust - engine and exhaust sound (YouTube qlNhpCLAJR4).opus`](https://commons.wikimedia.org/wiki/File:Ferrari_458_Speciale_with_Novitec_exhaust_-_engine_and_exhaust_sound_(YouTube_qlNhpCLAJR4).opus) by **Supercars67** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `cars/aventador_idle.ogg`, `cars/aventador_pop.ogg` | Extracted & phase-looped from [`File:Lamborghini Aventador SV - engine and exhaust sound (YouTube qll6WBfaXvM).opus`](https://commons.wikimedia.org/wiki/File:Lamborghini_Aventador_SV_-_engine_and_exhaust_sound_(YouTube_qll6WBfaXvM).opus) by **Erwin Lindsen** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `cars/aventador_mid.ogg`, `cars/aventador_high.ogg` | Extracted & pitch-stabilized from [`File:Lamborghini Aventador - engine and exhaust sound (YouTube oMKxhIcSmZs).opus`](https://commons.wikimedia.org/wiki/File:Lamborghini_Aventador_-_engine_and_exhaust_sound_(YouTube_oMKxhIcSmZs).opus) by **Super Cars for you** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `cars/porsche_idle.ogg`, `cars/porsche_pop.ogg` | Extracted & phase-looped from [`File:Porsche 911 Turbo S (991) with Armytrix exhaust - engine and exhaust sound (YouTube dSxwdW02c2M).opus`](https://commons.wikimedia.org/wiki/File:Porsche_911_Turbo_S_(991)_with_Armytrix_exhaust_-_engine_and_exhaust_sound_(YouTube_dSxwdW02c2M).opus) by **ARMYTRIX OFFICIAL SECOND CHANNEL** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `cars/porsche_mid.ogg`, `cars/porsche_high.ogg` | Extracted & pitch-stabilized from [`File:Porsche 911 GT3 RS (991) - engine and exhaust sound (YouTube otznJ2rBoks).opus`](https://commons.wikimedia.org/wiki/File:Porsche_911_GT3_RS_(991)_-_engine_and_exhaust_sound_(YouTube_otznJ2rBoks).opus) by **Automotion Media** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `cars/bmwm4_idle.ogg`, `cars/bmwm4_mid.ogg`, `cars/bmwm4_high.ogg` | Extracted & pitch-stabilized from [`File:BMW M4 Competition - engine and exhaust sound (YouTube cURoZmhp53c).opus`](https://commons.wikimedia.org/wiki/File:BMW_M4_Competition_-_engine_and_exhaust_sound_(YouTube_cURoZmhp53c).opus) by **LA VLOGS** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `cars/bmwm4_pop.ogg` | Extracted from [`File:BMW M4 GTS with Fi Exhaust - engine and exhaust sound (YouTube bigVKnaP69Q).opus`](https://commons.wikimedia.org/wiki/File:BMW_M4_GTS_with_Fi_Exhaust_-_engine_and_exhaust_sound_(YouTube_bigVKnaP69Q).opus) by **FiExhaust** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| Tire / drift / nitro sound loops | [pmndrs/racing-game](https://github.com/pmndrs/racing-game) | MIT |
| Menu and race sounds | Generated by `examples/open-world-racing/ui-sounds.js` | Nano3D, no third-party material |
| Impact sound effects | [Kenney](https://kenney.nl/) | [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) |

---

### Fonts (`examples/open-world-racing/assets/fonts/`, `demo/styles/fonts/`)

| Asset | Source & Author | License |
|---|---|---|
| `sofia-condensed-*.woff2`, `sofia-extra-*.woff2`; lettering on the race gates in `roadside.n3d` | [Sofia Sans](https://github.com/lettersoup/Sofia-Sans), Copyright 2019 The Sofia Sans Project Authors | [SIL Open Font License 1.1](https://scripts.sil.org/OFL), full text in `assets/fonts/OFL.txt` |
| `demo/styles/fonts/google-sans-*.woff2` | [Google Sans](https://github.com/googlefonts/googlesans), Copyright 2025 The Google Sans Project Authors | [SIL Open Font License 1.1](https://scripts.sil.org/OFL), full text in `demo/styles/fonts/OFL-GoogleSans.txt` |
| `demo/styles/fonts/roboto-mono-latin.woff2` | [Roboto Mono](https://github.com/googlefonts/robotomono), Copyright 2015 The Roboto Mono Project Authors | [SIL Open Font License 1.1](https://scripts.sil.org/OFL), full text in `demo/styles/fonts/OFL-RobotoMono.txt` |

---

## 4. Development & Benchmark Dependencies (`devDependencies`, not bundled into Nano3D runtime)

- **`esbuild`** (`^0.28.2`) — MIT License (used only during build/bundling).
- **`three`** (`^0.188.0`) — MIT License (used exclusively as a benchmark baseline in `tools/build-bundle.mjs`, `tools/bench-cpu.mjs`, and `demo/`).
