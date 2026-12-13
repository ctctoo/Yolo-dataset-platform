/* ============================================================
   API 封装 + 通用 UI 小工具
   ============================================================ */
const API = {
  async request(method, path, body, opts = {}) {
    const init = { method, headers: {} };
    if (body instanceof FormData) {
      init.body = body;
    } else if (body !== undefined && body !== null) {
      init.headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(body);
    }
    const res = await fetch(path, init);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const data = await res.json();
        if (typeof data.detail === 'string') detail = data.detail;
        else if (Array.isArray(data.detail)) detail = data.detail.map(d => `${(d.loc || []).slice(1).join('.')} ${d.msg}`).join('; ');
      } catch (_) { /* 非 JSON 错误体 */ }
      throw new Error(detail);
    }
    if (res.status === 204) return null;
    const text = await res.text();
    return text ? JSON.parse(text) : null;
  },
  get(p) { return this.request('GET', p); },
  post(p, b) { return this.request('POST', p, b); },
  put(p, b) { return this.request('PUT', p, b); },
  patch(p, b) { return this.request('PATCH', p, b); },
  del(p) { return this.request('DELETE', p); },
  form(p, fd) { return this.request('POST', p, fd); },
};

/* ------------------------------------------------------------ DOM 助手 */
function h(tag, props = {}, children = []) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'text') el.textContent = v;
    else if (k in el && k !== 'list' && typeof v !== 'object') el[k] = v;
    else el.setAttribute(k, v);
  }
  const list = Array.isArray(children) ? children : [children];
  for (const c of list.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.appendChild(typeof c === 'string' || typeof c === 'number' ? document.createTextNode(String(c)) : c);
  }
  return el;
}

function $(sel, root = document) { return root.querySelector(sel); }
function $$(sel, root = document) { return Array.from(root.querySelectorAll(sel)); }
function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); return node; }

/* ------------------------------------------------------------ 提示 */
function toast(msg, type = '') {
  const box = $('#toast');
  const item = h('div', { class: `item ${type}`, text: msg });
  box.appendChild(item);
  setTimeout(() => {
    item.style.transition = 'opacity .3s, transform .3s';
    item.style.opacity = '0';
    item.style.transform = 'translateY(6px)';
    setTimeout(() => item.remove(), 320);
  }, type === 'err' ? 5200 : 2800);
}

/* ------------------------------------------------------------ 格式化 */
const fmt = {
  num(n, d = 0) {
    if (n === null || n === undefined || Number.isNaN(n)) return '-';
    return Number(n).toLocaleString('zh-CN', { minimumFractionDigits: d, maximumFractionDigits: d });
  },
  pct(n, d = 1) {
    if (n === null || n === undefined || Number.isNaN(n)) return '-';
    return `${(Number(n) * 100).toFixed(d)}%`;
  },
  bytes(n) {
    if (!n) return '0 B';
    const u = ['B', 'KB', 'MB', 'GB'];
    let i = 0; let v = n;
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return `${v.toFixed(1)} ${u[i]}`;
  },
  time(s) { return s || '-'; },
  /** "2026-12-13 21:57:03" → 当天显示 21:57，跨天显示 12-13 21:57 */
  shortTime(s) {
    if (!s) return '-';
    const today = new Date().toISOString().slice(0, 10);
    const str = String(s);
    return str.startsWith(today) ? str.slice(11, 16) : str.slice(5, 16);
  },
};

/* ------------------------------------------------------------ 弹窗 */
function modal({ title, content, okText = '确定', cancelText = '取消', onOk, onCancel, width }) {
  const mask = h('div', { class: 'modal-mask' });
  let settled = false;
  const finish = (ok) => {
    if (settled) return;
    settled = true;
    mask.remove();
    if (!ok && onCancel) onCancel();
  };
  const box = h('div', { class: 'modal', style: width ? { width } : {} }, [
    h('h3', { text: title }),
    content,
    h('div', { class: 'foot' }, [
      cancelText ? h('button', { class: 'btn ghost', onclick: () => finish(false), text: cancelText }) : null,
      h('button', {
        class: 'btn primary', text: okText,
        onclick: async (e) => {
          if (onOk) {
            const r = await onOk(e, box);
            if (r === false) return;   // 校验失败：保持弹窗打开
          }
          finish(true);
        },
      }),
    ]),
  ]);
  mask.appendChild(box);
  mask.addEventListener('mousedown', (e) => { if (e.target === mask) finish(false); });
  $('#modal-root').appendChild(mask);
  return { close: () => finish(false), box };
}

function confirmDialog(title, message, danger = false) {
  return new Promise((resolve) => {
    modal({
      title,
      content: h('div', { class: 'small', style: { color: 'var(--text-2)' }, text: message }),
      okText: danger ? '删除' : '确定',
      onOk: () => resolve(true),
      onCancel: () => resolve(false),
      cancelText: '取消',
    });
  });
}
