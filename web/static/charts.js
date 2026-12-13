/* ============================================================
   轻量折线图（Canvas，零依赖）
   用于训练曲线：loss / mAP / precision / recall
   ============================================================ */
const Chart = (() => {
  const PAD = { l: 46, r: 12, t: 12, b: 26 };

  function niceRange(min, max) {
    if (min === max) { min -= 1; max += 1; }
    const span = max - min;
    const step = Math.pow(10, Math.floor(Math.log10(span / 4)));
    const candidates = [1, 2, 2.5, 5, 10].map(s => s * step);
    const stepUse = candidates.find(s => span / s <= 5) || span / 4;
    const lo = Math.floor(min / stepUse) * stepUse;
    const hi = Math.ceil(max / stepUse) * stepUse;
    return { lo, hi, step: stepUse };
  }

  function draw(canvas, series, opts = {}) {
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 600;
    const cssH = opts.height || canvas.clientHeight || 220;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const active = series.filter(s => s.data && s.data.some(v => v !== null && v !== undefined));
    if (!active.length) {
      ctx.fillStyle = '#8b94a3';
      ctx.font = '13px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(opts.emptyText || '暂无数据', cssW / 2, cssH / 2);
      return;
    }

    const len = Math.max(...active.map(s => s.data.length));
    const all = active.flatMap(s => s.data).filter(v => v !== null && v !== undefined && !Number.isNaN(v));
    const { lo, hi, step } = niceRange(Math.min(...all), Math.max(...all));

    const plotW = cssW - PAD.l - PAD.r;
    const plotH = cssH - PAD.t - PAD.b;
    const X = (i) => PAD.l + (len <= 1 ? plotW / 2 : (i / (len - 1)) * plotW);
    const Y = (v) => PAD.t + plotH - ((v - lo) / (hi - lo || 1)) * plotH;

    // 网格 + y 轴刻度
    ctx.strokeStyle = '#e8ecf2';
    ctx.fillStyle = '#8b94a3';
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 1;
    for (let v = lo; v <= hi + step * 0.001; v += step) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(cssW - PAD.r, y); ctx.stroke();
      const label = Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3);
      ctx.fillText(label, PAD.l - 6, y);
    }

    // x 轴
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const tickCount = Math.min(8, len);
    for (let i = 0; i < tickCount; i++) {
      const idx = Math.round((i / Math.max(1, tickCount - 1)) * (len - 1));
      const label = opts.xLabels ? opts.xLabels[idx] : String(idx + 1);
      ctx.fillText(label, X(idx), cssH - PAD.b + 7);
    }

    // 折线
    active.forEach((s) => {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.9;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      let started = false;
      s.data.forEach((v, i) => {
        if (v === null || v === undefined || Number.isNaN(v)) return;
        const x = X(i); const y = Y(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();

      if (opts.dots && s.data.length <= 30) {
        s.data.forEach((v, i) => {
          if (v === null || v === undefined) return;
          ctx.beginPath();
          ctx.arc(X(i), Y(v), 2.4, 0, Math.PI * 2);
          ctx.fillStyle = s.color;
          ctx.fill();
        });
      }
    });
  }

  return { draw };
})();
