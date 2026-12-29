/**
 * Zero-allocation Game Input Manager:
 * Keyboard, Mouse LMB Orbit / RMB Pan, Wheel + Trackpad Pinch-to-Zoom, Pointer Lock, & Multi-Touch.
 */
export class Input {
  constructor(canvas) {
    this.canvas = canvas;
    this.keys = new Set();
    this.dragBtn = -1; // -1 none, 0 orbit, 1/2 pan
    this.dx = this.dy = this.panX = this.panY = this.wheel = 0;
    this._pts = new Map();
    this._pinchDist = 0;

    const onDown = (e) => {
      this._pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this._pts.size === 2) {
        const [a, b] = this._pts.values();
        this._pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
        this.dragBtn = -1;
      } else if (e.button === 0 || e.button === 1 || e.button === 2) {
        this.dragBtn = (e.button === 0 && e.shiftKey) ? 2 : e.button;
        try { canvas.setPointerCapture?.(e.pointerId); } catch {}
      }
    };
    const onUp = (e) => {
      this._pts.delete(e.pointerId);
      if (this._pts.size < 2) this._pinchDist = 0;
      if (this._pts.size === 0) this.dragBtn = -1;
      if (canvas.hasPointerCapture?.(e.pointerId)) {
        try { canvas.releasePointerCapture(e.pointerId); } catch {}
      }
    };
    const onMove = (e) => {
      if (document.pointerLockElement === canvas) {
        this.dx += e.movementX; this.dy += e.movementY;
        return;
      }
      const prev = this._pts.get(e.pointerId);
      if (!prev) return;
      const mx = e.clientX - prev.x, my = e.clientY - prev.y;
      prev.x = e.clientX; prev.y = e.clientY;
      if (this._pts.size === 2) {
        const [a, b] = this._pts.values();
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        if (this._pinchDist > 0) this.wheel += (this._pinchDist - dist) * 3.5;
        this._pinchDist = dist;
      } else if (this.dragBtn === 0) {
        this.dx += mx; this.dy += my;
      } else if (this.dragBtn === 1 || this.dragBtn === 2) {
        this.panX += mx; this.panY += my;
      }
    };
    const onWheel = (e) => {
      e.preventDefault();
      // Normalize mouse wheel lines/pages & macOS trackpad pinch-to-zoom (ctrlKey=true)
      const mult = e.deltaMode === 1 ? 24 : e.deltaMode === 2 ? 240 : (e.ctrlKey ? 6.0 : 1.0);
      this.wheel += Math.max(-400, Math.min(400, e.deltaY * mult));
    };

    this._ev = [
      [window, 'keydown', (e) => this.keys.add(e.code)],
      [window, 'keyup', (e) => this.keys.delete(e.code)],
      [window, 'blur', () => { this.keys.clear(); this._pts.clear(); this.dragBtn = -1; }],
      [canvas, 'pointerdown', onDown],
      [window, 'pointerup', onUp],
      [window, 'pointercancel', onUp],
      [window, 'pointermove', onMove],
      [canvas, 'wheel', onWheel, { passive: false }],
      [canvas, 'contextmenu', (e) => e.preventDefault()],
    ];
    for (const [t, k, fn, opt] of this._ev) t.addEventListener(k, fn, opt);
  }

  get dragging() { return this.dragBtn >= 0; }
  isDown(code) { return this.keys.has(code); }
  consumeDelta() {
    const o = { dx: this.dx, dy: this.dy, panX: this.panX, panY: this.panY, wheel: this.wheel };
    this.dx = this.dy = this.panX = this.panY = this.wheel = 0;
    return o;
  }
  dispose() { for (const [t, k, fn] of this._ev) t.removeEventListener(k, fn); }
}
