/**
 * Zero-allocation Game Input Manager:
 * Keyboard, Mouse LMB Orbit / RMB Pan, Wheel + Trackpad Pinch-to-Zoom, Pointer Lock, & Multi-Touch.
 */
export class Input {
  constructor(canvas) {
    this.canvas = canvas;
    this.keys = new Set();
    this._btn = -1;
    this._dx = this._dy = this._px = this._py = this._wh = 0;
    this._pts = new Map();
    this._pd = 0;

    const onDown = (e) => {
      this._pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this._pts.size === 2) {
        const [a, b] = this._pts.values();
        this._pd = Math.hypot(a.x - b.x, a.y - b.y);
        this._btn = -1;
      } else if (e.button >= 0 && e.button <= 2) {
        this._btn = (e.button === 0 && e.shiftKey) ? 2 : e.button;
        try { canvas.setPointerCapture?.(e.pointerId); } catch {}
      }
    };
    const onUp = (e) => {
      this._pts.delete(e.pointerId);
      if (this._pts.size < 2) this._pd = 0;
      if (!this._pts.size) this._btn = -1;
      try { canvas.releasePointerCapture?.(e.pointerId); } catch {}
    };
    const onMove = (e) => {
      if (document.pointerLockElement === canvas) { this._dx += e.movementX; this._dy += e.movementY; return; }
      const prev = this._pts.get(e.pointerId);
      if (!prev) return;
      const mx = e.clientX - prev.x, my = e.clientY - prev.y;
      prev.x = e.clientX; prev.y = e.clientY;
      if (this._pts.size === 2) {
        const [a, b] = this._pts.values(), dist = Math.hypot(a.x - b.x, a.y - b.y);
        if (this._pd > 0) this._wh += (this._pd - dist) * 3.5;
        this._pd = dist;
      } else if (this._btn === 0) { this._dx += mx; this._dy += my; }
      else if (this._btn > 0) { this._px += mx; this._py += my; }
    };
    const onWheel = (e) => {
      e.preventDefault();
      const mult = e.deltaMode === 1 ? 24 : e.deltaMode === 2 ? 240 : (e.ctrlKey ? 6 : 1);
      this._wh += Math.max(-400, Math.min(400, e.deltaY * mult));
    };

    this._ev = [
      [window, 'keydown', (e) => this.keys.add(e.code)],
      [window, 'keyup', (e) => this.keys.delete(e.code)],
      [window, 'blur', () => { this.keys.clear(); this._pts.clear(); this._btn = -1; }],
      [canvas, 'pointerdown', onDown],
      [window, 'pointerup', onUp],
      [window, 'pointercancel', onUp],
      [window, 'pointermove', onMove],
      [canvas, 'wheel', onWheel, { passive: false }],
      [canvas, 'contextmenu', (e) => e.preventDefault()],
    ];
    for (const [t, k, fn, opt] of this._ev) t.addEventListener(k, fn, opt);
  }

  get dragging() { return this._btn >= 0; }
  isDown(code) { return this.keys.has(code); }
  consumeDelta() {
    const o = { dx: this._dx, dy: this._dy, panX: this._px, panY: this._py, wheel: this._wh };
    this._dx = this._dy = this._px = this._py = this._wh = 0;
    return o;
  }
  dispose() { for (const [t, k, fn] of this._ev) t.removeEventListener(k, fn); }
}
