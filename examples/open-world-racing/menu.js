/**
 * Nano Horizon — game menu: main screen, garage, settings, pause and race finish.
 *
 * The live 3D scene is the backdrop. This module owns only the DOM: everything that changes the game goes through
 * the `game` object, and the map is drawn from the same road data the world uses.
 * Keys: arrows choose, Enter opens, Escape goes back. Mouse, touch and Tab work on the same buttons.
 */
import { MAIN_LOOP, RACE_CHECKPOINTS, ROAD_SEGMENTS } from './world-data.mjs';

const MAP = (v) => +(340 + v * 0.5).toFixed(1); // World metres to map units
const DISTRICT_LABELS = [
  [285, 153, 'middle', 'Альпийский серпантин'], [420, 265, 'middle', 'Долина Горизонта'], [173, 300, 'start', 'Закатный каньон'],
  [374, 354, 'start', 'Центральная площадь'], [520, 402, 'end', 'Прибрежное шоссе'], [206, 436, 'start', 'Неон-Даунтаун'],
];
const KEYS = [
  ['Ехать, идти', 'W A S D или стрелки', ''], ['Занос', 'Space', 'в машине'], ['Нитро', 'Shift', 'в машине'], ['Бег', 'Shift', 'пешком'],
  ['Сесть или выйти', 'F', ''], ['Вернуть на дорогу', 'R', 'в машине'], ['Вернуться к машине', 'R', 'пешком'], ['Сигнал', 'H', 'в машине'],
  ['Гонка', 'E', 'в машине'], ['Гараж', 'G', 'в машине'], ['Камера', 'C', ''], ['Время суток', 'T', ''], ['Фоторежим', 'P', ''], ['Звук', 'M', ''],
];
const AUTHORS = [
  ['Ferrari 458 Italia', 'vicent091036', 'CC BY 4.0'], ['Lamborghini Aventador', 'moizahmad418', 'MIT'], ['Porsche 911 Turbo', 'Karol Miklas', 'CC BY 4.0'],
  ['BMW M4 Competition', 'SRT Performance', 'CC BY 4.0'], ['Tesla Model 3', 'Ameer Studio', 'CC BY 4.0'], ['Mercedes-Benz Maybach', 'Mpgs Studios', 'CC BY 4.0'],
  ['Toyota GR Supra', 'thelightning', 'CC BY 4.0'], ['Водитель', 'Microsoft Rocketbox', 'MIT'], ['Деревья', 'ez-tree, ambientCG', 'MIT, CC0'],
  ['Материалы и улица', 'Poly Haven, ambientCG', 'CC0'], ['Звук Ferrari', 'FiExhaust, Supercars67', 'CC BY 3.0'],
  ['Звук Lamborghini', 'Erwin Lindsen, Super Cars for you', 'CC BY 3.0'], ['Звук Porsche', 'ARMYTRIX, Automotion Media', 'CC BY 3.0'],
  ['Звук BMW', 'LA VLOGS, FiExhaust', 'CC BY 3.0'], ['Шины, нитро', 'pmndrs, Kenney', 'MIT, CC0'], ['Шрифт', 'Sofia Sans', 'OFL 1.1'],
];
const SPECS = [
  ['Скорость', 'км/ч', (s) => Math.round(s.maxSpeed * 3.6)], ['С нитро', 'км/ч', (s) => Math.round(s.nitroMax * 3.6)],
  ['Сцепление', '', (s) => s.grip], ['Занос', '', (s) => s.driftSnap], ['Обороты', 'об/мин', (s) => s.redlineRpm],
];

const hint = (key, text) => `<span><b>${key}</b> ${text}</span>`;
const back = (text) => `<button type="button" data-do="back"><b>Esc</b> ${text}</button>`;
const items = (label, list) => `<nav class="menu-nav" aria-label="${label}">${
  list.map(([act, text]) => `<button type="button" class="menu-item" data-do="${act}">${text}</button>`).join('')}</nav>`;
const roadPath = ({ pts, closed }) => `M${pts.map((p) => `${MAP(p.x)} ${MAP(p.z)}`).join('L')}${closed ? 'Z' : ''}`;

export function trackKm() {
  let m = 0;
  MAIN_LOOP.forEach((p, i) => { const q = MAIN_LOOP[(i + 1) % MAIN_LOOP.length]; m += Math.hypot(q.x - p.x, q.z - p.z); });
  return (m / 1000).toFixed(1).replace('.', ',');
}

const mapMarkup = () => `<svg class="menu-map" role="img" aria-label="Карта острова с трассой Гран-тур" viewBox="100 130 480 390">
<g fill="none" stroke-linejoin="round" stroke-linecap="round">
<path d="${ROAD_SEGMENTS.slice(1).map(roadPath).join('')}" stroke="#8f897d" stroke-width="5"/>
<path d="${roadPath(ROAD_SEGMENTS[0])}" stroke="#f3efe6" stroke-width="8"/></g>
${RACE_CHECKPOINTS.map((c) => `<circle cx="${MAP(c.x)}" cy="${MAP(c.z)}" r="5" fill="#14110f" stroke="#f3efe6" stroke-width="3"/>`).join('')}
<path data-you d="M0 -14L11 12L0 7L-11 12Z" fill="#ffc21a" stroke="#14110f" stroke-width="3" paint-order="stroke"/>
<g class="menu-map-names" fill="#f3efe6" font-size="15">${DISTRICT_LABELS.map(([x, y, a, t]) => `<text x="${x}" y="${y}" text-anchor="${a}">${t}</text>`).join('')}</g></svg>`;

/**
 * @param {object} opts
 * @param {HTMLElement} opts.root empty element that holds the screens
 * @param {object} opts.game
 * @param {{ make: string, model: string, short: string, spec: object }[]} opts.game.cars
 * @param {() => number} opts.game.carIndex
 * @param {(i: number) => void} opts.game.pickCar
 * @param {() => boolean} opts.game.racing
 * @param {() => { x: number, z: number, yaw: number, district: string, time: string }} opts.game.place
 * @param {[string, { label: string, options: string[], get: () => number, set: (i: number) => void, hidden?: () => boolean }[]][]} opts.game.settings
 * @param {(action: 'play' | 'race' | 'quit' | 'reset' | 'photo') => void} opts.game.run
 * @param {(screen: string | null, previous: string | null) => void} opts.game.onScreen
 */
export function createMenu({ root, game }) {
  const tabs = [...game.settings, ['Управление', []], ['Авторы', []]];
  let parent = 'main'; // Where Garage and Settings return to
  let tab = 0;
  let finish = null;

  const html = {
    main: () => {
      const p = game.place(), car = game.cars[game.carIndex()];
      return `<div class="menu-col"><h1 class="menu-title">Nano <br>Horizon</h1>${
        items('Главное меню', [['play', 'Свободная езда'], ['race', 'Гонка «Гран-тур»'], ['garage', 'Гараж'], ['settings', 'Настройки']])
      }<div class="menu-hints">${hint('↑ ↓', 'выбор')}${hint('Enter', 'начать')}</div></div>
      <div class="menu-place"><strong>${car.make} ${car.model}</strong><span>${p.district}, ${p.time.toLowerCase()}</span></div>`;
    },
    pause: () => {
      const p = game.place();
      return `<div class="menu-col"><h1 class="menu-title">Пауза</h1>${
        items('Меню паузы', [
          ['play', 'Продолжить'], ['reset', 'Вернуть на дорогу'],
          ...(game.racing() ? [['race', 'Начать заново'], ['quit', 'Закончить гонку']] : [['race', 'Гонка «Гран-тур»'], ['garage', 'Гараж']]),
          ['photo', 'Фоторежим'], ['settings', 'Настройки'], ['main', 'Главное меню'],
        ])
      }<div class="menu-hints">${hint('↑ ↓', 'выбор')}${hint('Enter', 'открыть')}${back('продолжить')}</div></div>
      <div class="menu-island">${mapMarkup()}<div class="menu-island-foot"><strong>${p.district}</strong>
      <span>Трасса «Гран-тур»: ${trackKm()} км, ${RACE_CHECKPOINTS.length} чекпоинтов</span></div></div>`;
    },
    garage: () => `<div class="menu-col menu-garage"><h1 class="menu-title menu-title-small" data-car-name></h1><dl class="menu-specs"></dl></div>
      <div class="menu-foot"><div class="menu-cars" role="radiogroup" aria-label="Выбор машины">${
        game.cars.map((c, i) => `<button type="button" role="radio" class="menu-item" data-car="${i}">${c.short}</button>`).join('')
      }</div><div class="menu-hints">${hint('← →', 'выбор')}<button type="button" data-do="play"><b>Enter</b> ехать</button>${back('назад')}</div></div>`,
    settings: () => `<div class="menu-col menu-side"><h1 class="menu-title menu-title-small">Настройки</h1>
      <div class="menu-nav" role="tablist" aria-label="Разделы" aria-orientation="vertical">${
        tabs.map(([label], i) => `<button type="button" role="tab" id="menuTab${i}" aria-controls="menuRows" class="menu-item" data-tab="${i}">${label}</button>`).join('')
      }</div><div class="menu-hints">${hint('← →', 'изменить')}${back('назад')}</div></div>
      <div id="menuRows" class="menu-rows" role="tabpanel"></div>`,
    finish: () => {
      const { time, best, previous, diff } = finish;
      const note = !previous ? '' : best ? `Прошлый ${previous}, быстрее на ${diff} с` : `Рекорд ${previous}, медленнее на ${diff} с`;
      return `<div class="menu-col menu-finish"><div><h1 class="menu-finish-title">Гран-тур, финиш</h1><div class="menu-finish-time">${time}</div>
      <div class="menu-dashes" role="img" aria-label="Пройдены все ${RACE_CHECKPOINTS.length} чекпоинтов">${'<i></i>'.repeat(RACE_CHECKPOINTS.length)}</div>
      <div class="menu-record">${best ? '<strong>Новый рекорд</strong>' : ''}${note ? `<span>${note}</span>` : ''}</div></div>${
        items('После гонки', [['race', 'Ещё раз'], ['play', 'Свободная езда'], ['garage', 'Сменить машину']])
      }<div class="menu-hints">${hint('↑ ↓', 'выбор')}${hint('Enter', 'открыть')}</div></div>`;
    },
  };

  const all = (sel) => [...root.querySelectorAll(sel)];
  const mark = (el) => all('.menu-nav .menu-item').forEach((b) => { b.dataset.on = String(b === el); });

  function syncCars(focus) {
    const at = game.carIndex(), car = game.cars[at];
    root.querySelector('[data-car-name]').innerHTML = `<span>${car.make}</span> <span>${car.model}</span>`;
    root.querySelector('.menu-specs').innerHTML = SPECS.map(([label, unit, get]) => {
      const v = get(car.spec), top = v === Math.max(...game.cars.map((c) => get(c.spec)));
      const text = unit ? String(v) : v.toFixed(2).replace('.', ',');
      return `<div><dt>${label}</dt><dd>${text}</dd><dd>${[unit, top ? 'выше всех' : ''].filter(Boolean).join(', ')}</dd></div>`;
    }).join('');
    all('[data-car]').forEach((b, i) => {
      b.dataset.on = String(i === at); b.setAttribute('aria-checked', String(i === at)); b.tabIndex = i === at ? 0 : -1;
      if (focus && i === at) b.focus();
    });
  }

  /** Marks the current options without rebuilding them, so the focus stays where it is */
  function syncRows() {
    if (menu.screen !== 'settings') return;
    for (const row of all('[data-row]')) {
      const def = tabs[tab][1][row.dataset.row], cur = def.get();
      row.hidden = !!def.hidden?.();
      [...row.querySelectorAll('[role="radio"]')].forEach((b, i, list) => {
        b.setAttribute('aria-checked', String(i === cur));
        b.tabIndex = i === (cur < 0 ? 0 : Math.min(cur, list.length - 1)) ? 0 : -1;
      });
    }
  }

  function openTab(i) {
    tab = i;
    all('[data-tab]').forEach((b, k) => {
      b.dataset.on = String(k === i); b.setAttribute('aria-selected', String(k === i)); b.tabIndex = k === i ? 0 : -1;
    });
    const rows = root.querySelector('#menuRows');
    rows.setAttribute('aria-labelledby', `menuTab${i}`);
    rows.scrollTop = 0;
    const list = (data, cls) => `<ul class="menu-list ${cls}">${data.map((r) => `<li>${r.map((t) => `<span>${t}</span>`).join('')}</li>`).join('')}</ul>`;
    const [label, defs] = tabs[i];
    rows.innerHTML = label === 'Управление' ? list(KEYS, 'menu-keys') : label === 'Авторы' ? list(AUTHORS, 'menu-authors')
      : defs.map((d, k) => `<div class="menu-row" data-row="${k}"><span id="menuRow${k}">${d.label}</span>
        <div role="radiogroup" aria-labelledby="menuRow${k}">${d.options.map((o, n) => `<button type="button" role="radio" data-option="${n}">${o}</button>`).join('')}</div></div>`).join('');
    syncRows();
  }

  function run(act) {
    if (act === 'back') { menu.back(); return; }
    if (act !== 'race') game.sound('select'); // A race has its own start sound
    if (act === 'main' || act === 'garage' || act === 'settings') menu.show(act);
    else { menu.hide(); game.run(act); }
  }

  root.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.do) run(b.dataset.do);
    else if (b.dataset.car) { game.sound('select'); game.pickCar(Number(b.dataset.car)); syncCars(true); }
    else if (b.dataset.tab) { game.sound('move'); openTab(Number(b.dataset.tab)); }
    else if (b.dataset.option) { tabs[tab][1][b.closest('[data-row]').dataset.row].set(Number(b.dataset.option)); game.sound('select'); syncRows(); }
  });
  // The yellow plate follows the focus, and the mouse moves the focus
  root.addEventListener('focusin', (e) => {
    if (!e.target.matches('.menu-nav [data-do]')) return;
    mark(e.target);
    if (e.relatedTarget?.closest('.menu-nav')) game.sound('move'); // Not when a screen opens
  });
  root.addEventListener('pointerover', (e) => {
    const b = e.pointerType === 'mouse' && e.target.closest('.menu-nav [data-do]');
    if (b) b.focus({ preventScroll: true });
  });

  const cycle = (list, el, by) => list[(list.indexOf(el) + by + list.length) % list.length];

  const menu = {
    screen: null,
    get open() { return menu.screen !== null; },
    sync: syncRows,

    /** @param {'main' | 'pause' | 'garage' | 'settings' | 'finish'} name */
    show(name, data) {
      const previous = menu.screen;
      if (name === 'finish' && data) finish = data;
      if (name === 'garage' || name === 'settings') { if (previous !== 'garage' && previous !== 'settings') parent = previous; }
      if (previous === null && name !== 'finish') game.sound('select');
      menu.screen = name;
      game.onScreen(name, previous);
      root.innerHTML = html[name]();
      root.dataset.screen = name;
      root.hidden = false;
      if (name === 'garage') syncCars(true);
      else if (name === 'settings') { openTab(tab); root.querySelector('[data-on="true"]').focus(); }
      else {
        // Coming back from a screen keeps its item selected
        const first = (previous && root.querySelector(`.menu-nav [data-do="${previous}"]`)) || root.querySelector('.menu-nav [data-do]');
        first.focus({ preventScroll: true });
        mark(first);
      }
      if (name === 'pause') {
        const p = game.place();
        root.querySelector('[data-you]').setAttribute('transform', `translate(${MAP(p.x)} ${MAP(p.z)}) rotate(${(180 - p.yaw * 180 / Math.PI).toFixed(1)})`);
      }
    },

    hide() {
      if (!menu.open) return;
      const previous = menu.screen;
      menu.screen = null;
      root.hidden = true;
      root.innerHTML = '';
      game.onScreen(null, previous);
    },

    back() {
      if (menu.screen !== 'main' && menu.screen !== 'finish') game.sound('back');
      if (menu.screen === 'garage' || menu.screen === 'settings') { if (parent) menu.show(parent); else menu.hide(); }
      else if (menu.screen === 'pause') { menu.hide(); game.run('play'); }
    },

    /** Handles a keydown while a screen is open */
    key(e) {
      const el = document.activeElement, code = e.code;
      const dy = code === 'ArrowDown' ? 1 : code === 'ArrowUp' ? -1 : 0, dx = code === 'ArrowRight' ? 1 : code === 'ArrowLeft' ? -1 : 0;
      if (code === 'Escape') { e.preventDefault(); if (!e.repeat) menu.back(); return; }
      if (!dx && !dy) {
        // In the garage Enter drives off with the chosen car
        if (code === 'Enter' && menu.screen === 'garage' && !e.repeat && !el?.dataset?.do) { e.preventDefault(); run('play'); }
        return;
      }
      e.preventDefault();
      if (menu.screen === 'garage') {
        game.sound('select');
        game.pickCar((game.carIndex() + (dx || dy) + game.cars.length) % game.cars.length);
        syncCars(true);
      } else if (menu.screen === 'settings') {
        const row = el?.closest?.('[data-row]');
        if (row) {
          const radios = [...row.querySelectorAll('[role="radio"]')];
          if (dx) { const next = radios[radios.indexOf(el) + dx]; if (next) { next.click(); next.focus(); } return; }
          const rows = all('[data-row]:not([hidden])'), to = rows[rows.indexOf(row) + dy];
          if (to) to.querySelector('[tabindex="0"]').focus();
          else if (dy < 0) root.querySelector(`[data-tab="${tab}"]`).focus();
        } else if (dx > 0) (root.querySelector('[data-row]:not([hidden]) [tabindex="0"]'))?.focus();
        else if (dy) { game.sound('move'); openTab((tab + dy + tabs.length) % tabs.length); root.querySelector(`[data-tab="${tab}"]`).focus(); }
      } else if (dy) {
        const list = all('.menu-nav [data-do]');
        (list.includes(el) ? cycle(list, el, dy) : list[0]).focus({ preventScroll: true });
      }
    },
  };
  return menu;
}
