/* ============================================================
   Canvas 标注器
   - 坐标模型：内部以「图像像素坐标」编辑，对外 getBoxes() 输出归一化坐标，
     与 YOLO 标签完全一致，落库/导出零转换。
   - 交互：拖拽绘制 / 点击选中 / 内部拖动移动 / 8 点手柄缩放 /
     滚轮缩放（以光标为锚点）/ 空格或中键平移 / Ctrl+Z 撤销 / Delete 删除。
   ============================================================ */
class Annotator {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.wrap = canvas.parentElement;
    this.opts = opts;

    this.img = null;
    this.imgUrl = '';
    this.boxes = [];              // {classId, x, y, w, h} 图像像素坐标
    this.classes = [];
    this.activeClassId = null;
    this.selected = -1;
    this.state = null;
    this.dirty = false;
    this.history = [];
    this.showLabels = true;

    this.view = { scale: 1, ox: 0, oy: 0 };
    this.fitScale = 1;

    this._bind();
    this._resizeObserver = new ResizeObserver(() => this.draw());
    this._resizeObserver.observe(this.wrap);
    this.draw();
  }

  /* ---------------------------------------------------------- 公共 API */
  load({ url, width, height, boxes = [], classes = [], activeClassId = null }) {
    this.imgW = width;
    this.imgH = height;
    this.boxes = boxes.map((b) => this._fromNormalized(b));
    this.selected = -1;
    this.classes = classes;
    this.activeClassId = activeClassId ?? (classes[0] ? classes[0].id : null);
    this.history = [];
    this.dirty = false;
    this.imgUrl = url;

    const img = new Image();
    img.onload = () => {
      this.img = img;
      this.fit();
      this.draw();
    };
    img.onerror = () => { this.img = null; this.draw(); };
    img.src = url;
    this.fit();
    this.draw();
    this._emit();
  }

  setClasses(classes) {
    this.classes = classes;
    if (this.activeClassId == null || !classes.some((c) => c.id === this.activeClassId)) {
      this.activeClassId = classes[0] ? classes[0].id : null;
    }
    this.draw();
  }

  setActiveClass(id) {
    this.activeClassId = id;
    if (this.selected >= 0 && this.boxes[this.selected]) {
      this._pushHistory();
      this.boxes[this.selected].classId = id;
      this._touch();
    }
    this.draw();
  }

  getBoxes() {
    return this.boxes.map((b) => this._toNormalized(b));
  }

  getSelected() { return this.selected; }

  deleteSelected() {
    if (this.selected < 0) return;
    this._pushHistory();
    this.boxes.splice(this.selected, 1);
    this.selected = -1;
    this._touch();
    this.draw();
  }

  clearAll() {
    if (!this.boxes.length) return;
    this._pushHistory();
    this.boxes = [];
    this.selected = -1;
    this._touch();
    this.draw();
  }

  undo() {
    if (!this.history.length) return;
    this.boxes = this.history.pop();
    this.selected = -1;
    this._touch();
    this.draw();
  }

  markSaved() { this.dirty = false; this._emit(); }

  fit() {
    const cw = this.wrap.clientWidth || 800;
    const ch = this.wrap.clientHeight || 500;
    if (!this.imgW || !this.imgH) { this.view = { scale: 1, ox: 0, oy: 0 }; return; }
    const pad = 14;
    const s = Math.min((cw - pad * 2) / this.imgW, (ch - pad * 2) / this.imgH);
    this.fitScale = s;
    this.view = { scale: s, ox: (cw - this.imgW * s) / 2, oy: (ch - this.imgH * s) / 2 };
    this.draw();
  }

  zoomBy(factor, cx, cy) {
    const cw = this.wrap.clientWidth;
    const ch = this.wrap.clientHeight;
    const px = cx ?? cw / 2;
    const py = cy ?? ch / 2;
    const { scale, ox, oy } = this.view;
    const next = Math.min(this.fitScale * 16, Math.max(this.fitScale * 0.25, scale * factor));
    this.view.ox = px - (px - ox) * (next / scale);
    this.view.oy = py - (py - oy) * (next / scale);
    this.view.scale = next;
    this.draw();
  }

  /* ---------------------------------------------------------- 坐标换算 */
  _screenToImage(sx, sy) {
    const { scale, ox, oy } = this.view;
    return { x: (sx - ox) / scale, y: (sy - oy) / scale };
  }

  _imageToScreen(x, y) {
    const { scale, ox, oy } = this.view;
    return { x: x * scale + ox, y: y * scale + oy };
  }

  _toNormalized(b) {
    return {
      class_id: b.classId,
      xc: +( (b.x + b.w / 2) / this.imgW ).toFixed(6),
      yc: +( (b.y + b.h / 2) / this.imgH ).toFixed(6),
      w: +(b.w / this.imgW).toFixed(6),
      h: +(b.h / this.imgH).toFixed(6),
    };
  }

  _fromNormalized(b) {
    const w = b.w * this.imgW;
    const h = b.h * this.imgH;
    return {
      classId: b.class_id ?? b.classId,
      x: b.xc * this.imgW - w / 2,
      y: b.yc * this.imgH - h / 2,
      w, h,
    };
  }

  _classOf(id) {
    return this.classes.find((c) => c.id === id) || { name: '?', color: '#e5484d' };
  }

  /* ---------------------------------------------------------- 事件绑定 */
  _bind() {
    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => this._down(e));
    c.addEventListener('pointermove', (e) => this._move(e));
    c.addEventListener('pointerup', (e) => this._up(e));
    c.addEventListener('pointercancel', () => { this.state = null; });
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      const r = c.getBoundingClientRect();
      this.zoomBy(e.deltaY < 0 ? 1.12 : 1 / 1.12, e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') this.spaceDown = true;
    });
    window.addEventListener('keyup', (e) => {
      if (e.code === 'Space') this.spaceDown = false;
    });
    this.canvas.tabIndex = 0;
  }

  _pos(e) {
    const r = this.canvas.getBoundingClientRect();
    return { sx: e.clientX - r.left, sy: e.clientY - r.top };
  }

  _down(e) {
    if (!this.img) return;
    const { sx, sy } = this._pos(e);
    const p = this._screenToImage(sx, sy);
    this.canvas.setPointerCapture(e.pointerId);

    if (e.button === 1 || this.spaceDown) {
      this.state = { mode: 'pan', sx, sy, ox: this.view.ox, oy: this.view.oy };
      this.canvas.style.cursor = 'grabbing';
      return;
    }
    if (e.button !== 0) return;

    // 1) 已选中框的手柄
    if (this.selected >= 0) {
      const handle = this._hitHandle(sx, sy);
      if (handle) {
        this._pushHistory();
        const b = this.boxes[this.selected];
        this.state = { mode: 'resize', handle, start: p, orig: { ...b } };
        return;
      }
    }
    // 2) 命中框 → 选中并准备移动
    const idx = this._hitBox(sx, sy);
    if (idx >= 0) {
      this.selected = idx;
      this._pushHistory();
      const b = this.boxes[idx];
      this.state = { mode: 'move', start: p, orig: { ...b } };
      this._emit();
      this.draw();
      return;
    }
    // 3) 空白处 → 新建
    this.selected = -1;
    this.state = { mode: 'create', start: p, cur: p };
    this._emit();
    this.draw();
  }

  _move(e) {
    if (!this.img) return;
    const { sx, sy } = this._pos(e);
    const p = this._screenToImage(sx, sy);

    if (!this.state) {
      // 光标样式提示
      const over = this._hitHandle(sx, sy) ? 'nwse-resize' : (this._hitBox(sx, sy) >= 0 ? 'move' : 'crosshair');
      this.canvas.style.cursor = over;
      return;
    }

    if (this.state.mode === 'pan') {
      this.view.ox = this.state.ox + (sx - this.state.sx);
      this.view.oy = this.state.oy + (sy - this.state.sy);
      this.draw();
      return;
    }
    if (this.state.mode === 'create') {
      this.state.cur = p;
      this.draw();
      return;
    }
    if (this.state.mode === 'move') {
      const b = this.boxes[this.selected];
      const dx = p.x - this.state.start.x;
      const dy = p.y - this.state.start.y;
      b.x = this._clamp(this.state.orig.x + dx, 0, this.imgW - this.state.orig.w);
      b.y = this._clamp(this.state.orig.y + dy, 0, this.imgH - this.state.orig.h);
      this.draw();
      return;
    }
    if (this.state.mode === 'resize') {
      const b = this.boxes[this.selected];
      const o = this.state.orig;
      const hd = this.state.handle;
      let x1 = o.x; let y1 = o.y; let x2 = o.x + o.w; let y2 = o.y + o.h;
      if (hd.includes('w')) x1 = this._clamp(p.x, 0, x2 - 4);
      if (hd.includes('e')) x2 = this._clamp(p.x, x1 + 4, this.imgW);
      if (hd.includes('n')) y1 = this._clamp(p.y, 0, y2 - 4);
      if (hd.includes('s')) y2 = this._clamp(p.y, y1 + 4, this.imgH);
      b.x = x1; b.y = y1; b.w = x2 - x1; b.h = y2 - y1;
      this.draw();
    }
  }

  _up(e) {
    if (!this.state) return;
    const st = this.state;

    if (st.mode === 'create' && st.cur) {
      const x = Math.min(st.start.x, st.cur.x);
      const y = Math.min(st.start.y, st.cur.y);
      const w = Math.abs(st.cur.x - st.start.x);
      const h = Math.abs(st.cur.y - st.start.y);
      const minSide = 4 / this.view.scale;   // 屏幕上至少 4px 才认为是有效框
      if (w >= minSide && h >= minSide && this.activeClassId != null) {
        this._pushHistory();
        this.boxes.push({
          classId: this.activeClassId,
          x: this._clamp(x, 0, this.imgW - w),
          y: this._clamp(y, 0, this.imgH - h),
          w: Math.min(w, this.imgW),
          h: Math.min(h, this.imgH),
        });
        this.selected = this.boxes.length - 1;
        this._touch();
      }
    } else if (st.mode === 'move' || st.mode === 'resize') {
      this._touch();
    }

    this.state = null;
    this.canvas.style.cursor = 'crosshair';
    this.draw();
    this._emit();
  }

  _clamp(v, lo, hi) { return Math.min(Math.max(v, lo), hi); }

  _pushHistory() {
    this.history.push(this.boxes.map((b) => ({ ...b })));
    if (this.history.length > 60) this.history.shift();
  }

  _touch() { this.dirty = true; this._emit(); }

  _emit() {
    if (this.opts.onChange) this.opts.onChange(this.dirty, this.boxes.length, this.selected);
  }

  /* ---------------------------------------------------------- 命中检测 */
  _hitBox(sx, sy) {
    for (let i = this.boxes.length - 1; i >= 0; i--) {
      const b = this.boxes[i];
      const p1 = this._imageToScreen(b.x, b.y);
      const p2 = this._imageToScreen(b.x + b.w, b.y + b.h);
      if (sx >= p1.x - 2 && sx <= p2.x + 2 && sy >= p1.y - 2 && sy <= p2.y + 2) return i;
    }
    return -1;
  }

  _handlePoints(b) {
    const pts = {
      nw: [b.x, b.y], n: [b.x + b.w / 2, b.y], ne: [b.x + b.w, b.y],
      e: [b.x + b.w, b.y + b.h / 2], se: [b.x + b.w, b.y + b.h],
      s: [b.x + b.w / 2, b.y + b.h], sw: [b.x, b.y + b.h], w: [b.x, b.y + b.h / 2],
    };
    const out = {};
    for (const [k, [x, y]] of Object.entries(pts)) out[k] = this._imageToScreen(x, y);
    return out;
  }

  _hitHandle(sx, sy) {
    if (this.selected < 0 || !this.boxes[this.selected]) return null;
    const pts = this._handlePoints(this.boxes[this.selected]);
    const r = 6;
    for (const [k, p] of Object.entries(pts)) {
      if (Math.abs(sx - p.x) <= r && Math.abs(sy - p.y) <= r) return k;
    }
    return null;
  }

  /* ---------------------------------------------------------- 绘制 */
  draw() {
    const dpr = window.devicePixelRatio || 1;
    const cw = this.wrap.clientWidth || 800;
    const ch = this.wrap.clientHeight || 500;
    if (this.canvas.width !== Math.round(cw * dpr) || this.canvas.height !== Math.round(ch * dpr)) {
      this.canvas.width = Math.round(cw * dpr);
      this.canvas.height = Math.round(ch * dpr);
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = '#1d222b';
    ctx.fillRect(0, 0, cw, ch);

    if (this.img) {
      const { scale, ox, oy } = this.view;
      ctx.imageSmoothingEnabled = scale < 1;
      ctx.drawImage(this.img, ox, oy, this.imgW * scale, this.imgH * scale);
      // 图像边框
      ctx.strokeStyle = 'rgba(255,255,255,.14)';
      ctx.lineWidth = 1;
      ctx.strokeRect(ox + .5, oy + .5, this.imgW * scale, this.imgH * scale);
    } else {
      ctx.fillStyle = '#6b7686';
      ctx.font = '13px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('图片加载中…', cw / 2, ch / 2);
    }

    // 已有框
    this.boxes.forEach((b, i) => this._drawBox(ctx, b, i === this.selected));

    // 正在绘制的框
    if (this.state && this.state.mode === 'create' && this.state.cur) {
      const s = this.state.start; const c = this.state.cur;
      const p1 = this._imageToScreen(Math.min(s.x, c.x), Math.min(s.y, c.y));
      const p2 = this._imageToScreen(Math.max(s.x, c.x), Math.max(s.y, c.y));
      const cls = this._classOf(this.activeClassId);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = cls.color;
      ctx.lineWidth = 1.6;
      ctx.strokeRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
      ctx.restore();
    }
  }

  _drawBox(ctx, b, selected) {
    const cls = this._classOf(b.classId);
    const p1 = this._imageToScreen(b.x, b.y);
    const w = b.w * this.view.scale;
    const h = b.h * this.view.scale;

    ctx.fillStyle = this._hexA(cls.color, selected ? 0.26 : 0.13);
    ctx.fillRect(p1.x, p1.y, w, h);

    ctx.strokeStyle = cls.color;
    ctx.lineWidth = selected ? 2.4 : 1.8;
    ctx.strokeRect(p1.x, p1.y, w, h);

    if (this.showLabels) {
      const text = `${cls.name}`;
      ctx.font = '600 11px system-ui, -apple-system, sans-serif';
      const tw = ctx.measureText(text).width + 8;
      const th = 15;
      const ly = p1.y > th ? p1.y - th : p1.y;
      ctx.fillStyle = cls.color;
      ctx.fillRect(p1.x, ly, Math.min(tw, Math.max(w, 24)), th);
      ctx.fillStyle = '#fff';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, p1.x + 4, ly + th / 2 + .5);
    }

    if (selected) {
      const pts = this._handlePoints(b);
      ctx.fillStyle = '#fff';
      ctx.strokeStyle = cls.color;
      ctx.lineWidth = 1.4;
      for (const p of Object.values(pts)) {
        ctx.beginPath();
        ctx.rect(p.x - 3.5, p.y - 3.5, 7, 7);
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  _hexA(hex, a) {
    const m = /^#?([0-9a-f]{6})$/i.exec(hex || '#e5484d');
    if (!m) return `rgba(229,72,77,${a})`;
    const n = parseInt(m[1], 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }

  destroy() {
    if (this._resizeObserver) this._resizeObserver.disconnect();
  }
}
