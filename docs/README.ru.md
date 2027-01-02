# Nano3D — Документация на русском

> **31.77 КБ gzip** ядро · **93.94 КБ gzip** полный AAA-пакет из 15 модулей · **0 байт WASM** · **50 044 объекта на 60 FPS** · **60 / 120 FPS TSR гонка в открытом мире** · **4×–8× меньше VRAM** · **AOT-конвертер `glTF/GLB/OBJ → .n3d`**

[English README](../README.md) · [Полные замеры против Three.js](./BENCHMARKS.md) · [Справочник API](./API.md) · [Гайд по конвертации моделей](./CONVERTER.md) · [Спецификация `.n3d`](../spec/n3d-format.md)

![Живой рендер Nano3D на Apple Metal WebGPU](./images/screenshot-nano3d.png)

## Почему Nano3D быстрее и легче Three.js

1. **Единый GPU Mega-Buffer + Visibility Buffer:** вместо тысяч `draw` вызовов из JS вся сцена рисуется ровно за **2 `drawIndirect`** (плюс 3 каскада CSM теней) при нулевой перерисовке шейдеров (`1.00×` shading overdraw).
2. **0 байт WASM и 4×–8× экономия VRAM:** модели сжимаются в браузерный **AVIF** + **Global-Q12/HWM + gzip**, а на видеокарте наш 5-килобайтный compute-шейдер (`GPUBlockCompressor`) за миллисекунды пережимает текстуры прямо в аппаратный **BC3/DXT5nm** (Desktop) или **ETC2-RGBA8** (Mobile) — без 400-килобайтного Basis/KTX2 WASM.
3. **O(1) масштабирование до 50 000+ объектов:** конвертер автоматически генерирует 3 уровня **Half-Edge QEM Cluster-LOD** (даже для анимированных скин-персонажей, с 0 лишних вершин), а дальние объекты бесшовно подхватывают **8×8 октаэдральные 3D-импостеры** (`ImpostorPlugin`), запекаемые прямо на GPU за ~2 мс.
4. **Живой свет и DevTools из коробки:** `GIPlugin` (32-bit Visibility-Bitmask Multi-Bounce SSGI) даёт цветные отскоки от огня, кристаллов и стен без лайтмап, а `InspectorPlugin` (`F1`) показывает реальное время каждого прохода GPU в миллисекундах, VRAM и живые ползунки настройки с копированием кода.

## Быстрый старт

```bash
npm install @iamsopradayou/nano3d
npx nano3d-convert ./my_model.glb -o ./public/model.n3d --audit
```

```js
import {
  createEngine, GPUBlockCompressor, CSMPlugin, ImpostorPlugin,
  TransparentPlugin, ParticlePlugin, GIPlugin, PostFXPlugin,
  SpatialWorld, CapsuleController, Audio3D,
} from '@iamsopradayou/nano3d/modern';

const engine = await createEngine(document.querySelector('#game'), {
  maxEntities: 65536,
  camera: { mode: 'orbit', target: [0, 2, 0], distance: 22 },
});

await engine.use(new GPUBlockCompressor());
await engine.use(new CSMPlugin({ mapSize: 1536, splits: [20, 72, 220] }));
const impostors = await engine.use(new ImpostorPlugin());
await engine.use(new TransparentPlugin());
const particles = await engine.use(new ParticlePlugin({ maxParticles: 32768 }));
await engine.use(new GIPlugin({ radius: 11.5, intensity: 0.95 }));
await engine.use(new PostFXPlugin({ gtao: true, bloom: true, fxaa: true }));

// Опционально: DevTools GPU-профайлер по F1 (0 Б в проде)
if (import.meta.env?.DEV) {
  const { InspectorPlugin } = await import('@iamsopradayou/nano3d/inspector');
  await engine.use(new InspectorPlugin());
}

const pack = await engine.loadAsset('/model.n3d');
const hero = engine.spawn(pack.meshByName.hero_mech, {
  position: [0, 0, 0],
  skin: pack.skins[0],
  animation: pack.animations[0],
});
engine.start();
```

Подробный справочник всех методов и опций — в [docs/API.md](./API.md), полный разбор всех замеров против Three.js — в [docs/BENCHMARKS.md](./BENCHMARKS.md).

## Нейро-обогащение картинки (аналог DLSS 5, opt-in): `@iamsopradayou/nano3d/neural-enrich`

Опциональный **zero-WASM** WebGPU 1.0 модуль (`56.5 КБ fp16` универсальных весов `presets/neural-enrich/l5-default.{bin,json}` — не входит в `core` / `modern`; при `enabled: false` выполняет 0 GPU-работы). Архитектура: `log1p(HDR)` → `1/4-res Micro-U-Net` + `Global Scene Mood` → `4-tap JBU` → fused `28→20→6` register MLP + peak-channel emissive bypass (фары, стопы, неон и небо остаются нетронутыми).

- На 10 отложенных OOD-кадрах из **4 миров** (*Nano Horizon*, *Khronos Sponza*, *DamagedHelmet/FlightHelmet/Lantern*, *Nano3D demo*) универсальная модель обходит **`Full Classic` (GI + GTAO + Contact)**: **`39.21` vs `38.49 dB`** (**`+0.73 dB`**, `6/10` побед; macro по 4 доменам — **`41.08` vs `39.34 dB`, `+1.74 dB`**).

```js
import { NeuralEnrichPlugin } from '@iamsopradayou/nano3d/neural-enrich';
const neural = await engine.use(new NeuralEnrichPlugin({ enabled: true, structure: 1.0, tone: 1.0 }));
neural.splitPos = 0.5; // живой A/B сплит-скрин; -1 = полный экран
```

Подробная инструкция, все параметры и честные ограничения — в [docs/NEURAL_ENRICH.md](./NEURAL_ENRICH.md).

## Флагманская демо-игра в открытом мире: Nano Horizon (`examples/open-world-racing/`)

Бесшовный остров **1,36 × 1,36 км** на 100% на Nano3D (`0 Б WASM`, все 15 модулей Modern Pack одновременно): **4 студийных суперкара** (`Ferrari 458 Italia`, `Lamborghini Aventador`, `Porsche 911 (930) Turbo`, `BMW M4 Competition` с двухслойным автомобильным лаком clearcoat), **28 машин трафика** с независимо вращающимися и поворачивающими колёсами, **единая система освещения `EnvironmentPlugin`** (слой `0` неба + 40 дорожных кубокарт `64²×6` за `10,25 МБ` VRAM + 2-отскоковая 3D L1-SH сетка квартала + тени от фар игрока и кэшированных фонарей `512²×4`), **tile-culled SSR мокрого асфальта**, **объёмный туман, лучи солнца и 3D-облака**, **`200+` кластерных фонарей и фар**, **16-фазный Halton TSR (`1600×900 → 3200×1800`) + 8-сэмпловый motion blur**:

- **Apple M1 Pro (`3200×1800` Retina):** **`14,07 мс`** (`city_rain`), **`14,23 мс`** (`city_night`), **`13,42 мс`** (`alpine`) в режиме **60 FPS** (проверку прошли `7` из `8` проездов с VSync, `0–2 / 361` поздних кадров, `CPU p99` до `3,5 мс`) и **`6,78 / 7,16 / 6,79 мс` (`140–147 FPS`)** в режиме **120 FPS**. После оптимизаций под TBDR/Apple Silicon (единый blended render pass, lossless-сжатие `hdrTex`, `depth16unorm` CSM, опциональные `shader-f16` / `rg11b10ufloat` / `subgroups`, 2-миповый Hi-Z, батчинг spot-теней) время кадра на `high` (`1600×900 → 3200×1800` TSR, без DRS) составляет **`9,65 мс`** (`city_rain`), **`9,47 мс`** (`city_night`) и **`12,30 мс`** (`alpine`) (`−14%…−28%` по сумме проходов, `37,6–42,4 dB` PSNR), а на нативном `3200×1800` `ultra` — **`23,49 / 23,01 / 30,67 мс`**.

<table>
  <tr>
    <td width="50%"><img src="./images/horizon-sunset-rain.jpg" alt="Nano Horizon — Закат после дождя" /></td>
    <td width="50%"><img src="./images/horizon-neon-night.jpg" alt="Nano Horizon — Дождливая ночь в центре города" /></td>
  </tr>
  <tr>
    <td width="50%"><img src="./images/horizon-spot-shadows.jpg" alt="Nano Horizon — Тени фар и фонарей" /></td>
    <td width="50%"><img src="./images/horizon-offroad-night.jpg" alt="Nano Horizon — BMW M4 на песчаных дюнах ночью" /></td>
  </tr>
</table>

```bash
npm run racing   # Запуск Nano Horizon на http://127.0.0.1:4173/racing
```

## Лицензия

**[MIT](../LICENSE)** © 2026 [Tarasevich Rustem](https://github.com/IamSoPrada).

Движок можно бесплатно использовать, менять и распространять, в том числе в коммерческих проектах. Нужно только сохранить указание авторства и текст лицензии. Сторонние модели, текстуры, звуки и шрифты остаются под своими лицензиями, список в [THIRD_PARTY.md](../THIRD_PARTY.md).
