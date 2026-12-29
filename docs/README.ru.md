# Nano3D — Документация на русском

> **21.98 КБ gzip** ядро · **0 байт WASM** · **50 044 объекта на 60 FPS** · **4×–8× меньше VRAM** · **Real-Time Multi-Bounce GI** · **AOT-конвертер `glTF/GLB/OBJ → .n3d`**

[English README](../README.md) · [Полные замеры против Three.js](./BENCHMARKS.md) · [Справочник API](./API.md) · [Гайд по конвертации моделей](./CONVERTER.md) · [Спецификация `.n3d`](../spec/n3d-format.md)

![Живой рендер Nano3D на Apple Metal WebGPU](./images/screenshot-nano3d.png)

## Почему Nano3D быстрее и легче Three.js

1. **Единый GPU Mega-Buffer + Visibility Buffer:** вместо тысяч `draw` вызовов из JS вся сцена рисуется ровно за **2 `drawIndirect`** (плюс 3 каскада CSM теней) при нулевой перерисовке шейдеров (`1.00×` shading overdraw).
2. **0 байт WASM и 4×–8× экономия VRAM:** модели сжимаются в браузерный **AVIF** + **Global-Q12/HWM + gzip**, а на видеокарте наш 5-килобайтный compute-шейдер (`GPUBlockCompressor`) за миллисекунды пережимает текстуры прямо в аппаратный **BC3/DXT5nm** (Desktop) или **ETC2-RGBA8** (Mobile) — без 400-килобайтного Basis/KTX2 WASM.
3. **O(1) масштабирование до 50 000+ объектов:** конвертер автоматически генерирует 3 уровня **Half-Edge QEM Cluster-LOD** (даже для анимированных скин-персонажей, с 0 лишних вершин), а дальние объекты бесшовно подхватывают **8×8 октаэдральные 3D-импостеры** (`ImpostorPlugin`), запекаемые прямо на GPU за ~2 мс.
4. **Живой свет и DevTools из коробки:** `GIPlugin` (32-bit Visibility-Bitmask Multi-Bounce SSGI) даёт цветные отскоки от огня, кристаллов и стен без лайтмап, а `InspectorPlugin` (`F1`) показывает реальное время каждого прохода GPU в миллисекундах, VRAM и живые ползунки настройки с копированием кода.

## Быстрый старт

```bash
# Требуется активная коммерческая подписка (доступ к приватному релизному репозиторию):
npm install git+https://github.com/IamSoPrada/nano3d-release.git#v1.1.0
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

## Лицензия

**Проприетарная коммерческая лицензия (All Rights Reserved)** © 2026 Tarasevich Rustem.
Доступ к движку, SDK и AOT-конвертеру предоставляется по платной подписке. Полный текст условий — в [LICENSE](../LICENSE).
