/* ============================================================
   主应用：数据集 → 导入 → 标注 → 划分 → 训练 → 评估 → 导出
   ============================================================ */
const S = {
  info: null,
  datasets: [],
  dataset: null,
  stats: null,
  classes: [],
  view: 'overview',
  jobId: null,
  jobDetailTab: 'log',
  annotator: null,
  imgList: { items: [], page: 1, total: 0, filter: { split: 'all', status: 'all', keyword: '' } },
  currentImage: null,
  models: [],
  modelJobId: null,
  runSource: 'dataset',
  lastRun: null,
  exports: [],
  jobs: [],
  lastJob: null,
  jobSig: '',
  trainModel: null,
  trainBases: null,
  health: null,
  logOffset: null,
  logFollow: true,
  metricsEpoch: -1,
  pollTimer: null,
};

const TABS = [
  { key: 'overview', label: '概览' },
  { key: 'import', label: '数据导入' },
  { key: 'annotate', label: '在线标注' },
  { key: 'split', label: '数据划分' },
  { key: 'train', label: '训练' },
  { key: 'run', label: '模型推理' },
  { key: 'export', label: '导出' },
];

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

/* ================================================================ 启动 */
function parseHash() {
  const m = /#ds=(\d+)(?:&view=(\w+))?(?:&job=(\d+))?(?:&tab=(\w+))?(?:&auto=(\d))?(?:&base=([\w:.%-]+))?(?:&status=(\w+))?/.exec(location.hash || '');
  return m ? {
    ds: Number(m[1]), view: m[2], job: m[3] ? Number(m[3]) : null, tab: m[4], auto: m[5] === '1',
    base: m[6] ? decodeURIComponent(m[6]) : null,
    status: m[7] || null,
  } : null;
}

function syncHash() {
  if (!S.dataset) return;
  let h = `#ds=${S.dataset.id}&view=${S.view}`;
  if (S.view === 'train' && S.jobId) h += `&job=${S.jobId}&tab=${S.jobDetailTab}`;
  if (location.hash !== h) history.replaceState(null, '', h);
}

async function boot() {
  try {
    S.info = await API.get('/api/system/info');
    renderEnv();
  } catch (e) { toast('无法连接后端：' + e.message, 'err'); }
  await loadDatasets();
  const target = parseHash();
  S.reportRequested = /(?:^|[#&])report=1/.test(location.hash || '');
  const initial = (target && S.datasets.find((d) => d.id === target.ds)) || S.datasets[0];
  if (initial) {
    await selectDataset(initial.id);
    if (target) {
      if (target.job) { S.jobId = target.job; S.jobDetailTab = target.tab || 'log'; }
      if (target.base) S.trainModel = target.base;   // 深链接：&base=job:4 预选初始权重
      if (target.status && ['all', 'unlabeled', 'labeled'].includes(target.status)) {
        S.imgList.filter.status = target.status;      // 深链接：&status=unlabeled 只看未标注
      }
      S.autoRun = !!target.auto;
      if (target.view && TABS.some((t) => t.key === target.view)) {
        S.view = target.view;
        renderTabs();
        renderView();
      }
    }
  } else {
    renderEmpty();
  }
  window.addEventListener('resize', () => { if (S.annotator) S.annotator.draw(); });
  window.addEventListener('hashchange', async () => {
    const t = parseHash();
    if (t && S.dataset && t.ds !== S.dataset.id) await selectDataset(t.ds);
  });
}

function renderEnv() {
  const d = S.info?.device || {};
  const v = S.info?.versions || {};
  const el = $('#env-info');
  clear(el);
  el.append(
    h('span', { class: `badge ${d.cuda_available ? 'ok' : ''}`, text: d.cuda_available ? `GPU ${d.gpu}` : 'CPU 训练' }),
    h('span', { class: 'tiny', text: `ultralytics ${v.ultralytics || '-'} · torch ${(v.torch || '-').replace('+cpu', '')}` }),
  );
}

/* ================================================================ 数据集列表 */
async function loadDatasets() {
  const res = await API.get('/api/datasets');
  S.datasets = res.items || [];
  renderSidebar();
}

function renderSidebar() {
  const box = clear($('#dataset-list'));
  if (!S.datasets.length) {
    box.append(h('div', { class: 'empty small', text: '还没有数据集' }));
    return;
  }
  S.datasets.forEach((d) => {
    const active = S.dataset && S.dataset.id === d.id;
    box.append(h('div', {
      class: `ds-item ${active ? 'active' : ''}`,
      title: `${d.name}｜${d.image_count} 张 / ${d.box_count || 0} 框 / ${d.job_count || 0} 次训练`,
      onclick: () => selectDataset(d.id),
    }, [
      h('div', { class: 'name', text: d.name }),
      h('div', { class: 'meta' }, [
        h('span', { text: `${d.image_count} 张` }),
        h('i'),
        h('span', { text: `${d.class_count} 类` }),
        h('i'),
        h('span', { text: `已标注 ${d.labeled_count}` }),
      ]),
      h('div', { class: 'ds-actions' }, [
        iconBtn('✎', '重命名', (e) => { e.stopPropagation(); renameDatasetDialog(d); }),
        iconBtn('⧉', '复制数据集', (e) => { e.stopPropagation(); cloneDatasetDialog(d); }),
        iconBtn('✕', '删除数据集', (e) => { e.stopPropagation(); deleteDatasetWizard(d); }, true),
      ]),
    ]));
  });
}

function iconBtn(text, title, onclick, danger = false) {
  return h('button', {
    class: `icon-btn ${danger ? 'danger' : ''}`, title, text,
    onclick: (e) => { e.stopPropagation(); onclick(e); },
  });
}

async function selectDataset(id) {
  if (S.annotator && S.annotator.dirty) {
    if (!await confirmDiscard()) return;
  }
  const stats = await API.get(`/api/datasets/${id}/stats`);
  S.dataset = { id, name: stats.name, description: stats.description };
  S.stats = stats;
  S.classes = stats.classes || [];
  S.imgList = { items: [], page: 1, total: 0, filter: { split: 'all', status: 'all', keyword: '' } };
  S.currentImage = null;
  S.jobId = null;
  S.trainModel = null;
  S.trainBases = null;
  try { S.models = (await API.get('/api/models')).items || []; } catch (_) { S.models = []; }
  stopPolling();
  renderSidebar();
  renderHeader();
  renderTabs();
  renderView();
  syncHash();
}

async function reloadDatasetMeta() {
  if (!S.dataset) return;
  const stats = await API.get(`/api/datasets/${S.dataset.id}/stats`);
  S.stats = stats;
  S.classes = stats.classes || [];
  S.dataset.name = stats.name;
  S.dataset.description = stats.description;
  await loadDatasets();
  renderHeader();
}

function renderHeader() {
  const el = clear($('#ds-header'));
  if (!S.dataset) return;
  const st = S.stats || {};
  const total = st.image_count || 0;
  const labeled = st.labeled_count || 0;
  const rate = total ? labeled / total : 0;

  const meta = h('div', { class: 'sub' }, [
    h('span', { text: `${fmt.num(total)} 张图片` }),
    h('span', { class: 'dotsep' }),
    h('span', { text: `已标注 ${fmt.num(labeled)}（${fmt.pct(rate)}）` }),
    h('span', { class: 'dotsep' }),
    h('span', { text: `${fmt.num(st.total_boxes)} 个标注框` }),
    h('span', { class: 'dotsep' }),
    h('span', { text: `${fmt.num(st.class_count)} 个类别` }),
    st.splits && st.splits.train
      ? h('span', { class: `badge ${st.splits.val ? 'ok' : 'warn'}`, text: st.splits.val ? '已划分' : '缺验证集' })
      : h('span', { class: 'badge warn', text: '未划分' }),
  ]);

  el.append(
    h('div', { class: 'title-block' }, [h('h1', { text: S.dataset.name }), meta]),
    h('div', { class: 'actions' }, [
      h('button', { class: 'btn sm', text: '导入数据', onclick: () => switchView('import') }),
      h('button', { class: 'btn sm', text: '去标注', onclick: () => switchView('annotate') }),
      h('button', { class: 'btn sm primary', text: '训练模型', onclick: () => switchView('train') }),
    ]),
  );
}

function renderTabs() {
  const nav = clear($('#tabs'));
  if (!S.dataset) return;
  const st = S.stats || {};
  const splitTotal = st.splits ? (st.splits.train || 0) + (st.splits.val || 0) + (st.splits.test || 0) : 0;
  const counts = {
    annotate: st.image_count ? `${st.labeled_count || 0}/${st.image_count}` : '',
    split: splitTotal ? String(splitTotal) : '',
    train: (S.datasets.find((d) => d.id === S.dataset.id) || {}).job_count || '',
  };
  TABS.forEach((t) => {
    const c = counts[t.key];
    nav.append(h('button', {
      class: `tab ${S.view === t.key ? 'active' : ''}`,
      onclick: () => switchView(t.key),
    }, [
      h('span', { text: t.label }),
      c ? h('span', { class: 'cnt', text: String(c) }) : null,
    ]));
  });
}

function switchView(key) {
  if (S.annotator && S.annotator.dirty && S.view === 'annotate') {
    saveAnnotations(false);
  }
  S.view = key;
  if (key === 'overview' || key === 'train') S.health = null;  // 标注/导入可能改了数据，进页面重查一次
  stopPolling();
  renderTabs();
  renderView();
  syncHash();
}

function renderView() {
  const view = clear($('#view'));
  view.className = `view ${S.view === 'annotate' ? 'flush' : ''}`;
  if (!S.dataset) { renderEmpty(); return; }
  const map = {
    overview: renderOverview,
    import: renderImport,
    annotate: renderAnnotate,
    split: renderSplit,
    train: renderTrain,
    run: renderRun,
    export: renderExport,
  };
  map[S.view](view);
}

function renderEmpty() {
  const view = clear($('#view'));
  clear($('#ds-header'));
  clear($('#tabs'));
  view.className = 'view';
  view.append(h('div', { class: 'card', style: { padding: '44px 24px', maxWidth: '560px', margin: '48px auto', textAlign: 'center' } }, [
    h('div', { class: 'empty-icon', text: '◈' }),
    h('h3', { text: '开始你的第一个数据集' }),
    h('div', { class: 'hint', style: { marginBottom: '18px' }, text: '创建数据集 → 导入图片 → 建类别 → 在线标注 → 划分 → 训练 → 运行模型，全流程都在这一个页面里完成。' }),
    h('button', { class: 'btn primary', text: '新建数据集', onclick: newDatasetDialog }),
  ]));
}

function newDatasetDialog() {
  const nameInput = h('input', { type: 'text', placeholder: '例如：安全帽检测' });
  const descInput = h('textarea', { rows: 3, placeholder: '数据集用途、采集场景、标注规范…（可选）' });
  modal({
    title: '新建数据集',
    content: h('div', { class: 'grid' }, [
      h('div', { class: 'field' }, [h('label', { text: '数据集名称' }), nameInput]),
      h('div', { class: 'field' }, [h('label', { text: '描述' }), descInput]),
    ]),
    okText: '创建',
    onOk: async () => {
      if (!nameInput.value.trim()) { toast('请填写名称', 'err'); return false; }
      try {
        const ds = await API.post('/api/datasets', { name: nameInput.value.trim(), description: descInput.value.trim() });
        await loadDatasets();
        await selectDataset(ds.id);
        S.view = 'import'; renderTabs(); renderView();
        toast('数据集已创建', 'ok');
      } catch (e) { toast(e.message, 'err'); return false; }
    },
  });
}

/* ================================================================ 概览 */
function copyText(text) {
  const done = () => toast('已复制', 'ok');
  if (navigator.clipboard?.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => toast('复制失败', 'err'));
  } else {
    const ta = h('textarea', { style: { position: 'fixed', opacity: '0' } });
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
    done();
  }
}

function readinessSteps() {
  const st = S.stats || {};
  const imgN = st.image_count || 0;
  const clsN = st.class_count || 0;
  const labeled = st.labeled_count || 0;
  const tr = st.splits?.train || 0;
  const va = st.splits?.val || 0;
  const trained = (S.models || []).some((m) => m.dataset_id === S.dataset.id);

  return [
    { name: '导入数据', desc: imgN ? `${imgN} 张图片` : '上传或选本地目录', done: imgN > 0, view: 'import' },
    { name: '创建类别', desc: clsN ? `${clsN} 个类别` : '先定义要检测什么', done: clsN > 0, view: 'overview' },
    { name: '在线标注', desc: labeled ? `已标 ${labeled}/${imgN}` : '画框并选类别', done: labeled > 0, view: 'annotate' },
    { name: '划分数据', desc: tr && va ? `train ${tr} / val ${va}` : 'train/val 至少各 1 张', done: tr > 0 && va > 0, view: 'split' },
    { name: '训练模型', desc: trained ? '已产出 best.pt' : '配置参数开跑', done: trained, view: 'train' },
  ];
}

function stepsBlock() {
  const steps = readinessSteps();
  const cur = steps.findIndex((s) => !s.done);
  const doneCount = steps.filter((s) => s.done).length;

  return h('div', { class: 'card' }, [
    h('div', { class: 'card-head' }, [
      h('div', { class: 'grow' }, [
        h('div', { class: 'card-title' }, [
          '上手流程',
          h('span', { class: `badge ${doneCount === 5 ? 'ok' : ''}`, text: `${doneCount}/5` }),
        ]),
        h('div', { class: 'card-sub', text: '按顺序走完这 5 步，就能从原始图片得到一个可运行的检测模型；点击任一卡片可直接跳转。' }),
      ]),
      cur >= 0
        ? h('div', { class: 'actions' }, [
            h('button', {
              class: 'btn sm primary',
              text: `继续：${steps[cur].name} →`,
              onclick: () => switchView(steps[cur].view),
            }),
          ])
        : h('div', { class: 'actions' }, [h('span', { class: 'badge ok', text: '全流程已完成' })]),
    ]),
    h('div', { class: 'steps' }, steps.map((s, i) => h('button', {
      class: `step ${s.done ? 'done' : ''} ${i === cur ? 'current' : ''}`,
      onclick: () => switchView(s.view),
      title: s.desc,
    }, [
      h('div', { class: 'st-top' }, [
        h('span', { class: 'st-dot', text: s.done ? '✓' : String(i + 1) }),
        h('span', { class: 'st-name', text: s.name }),
      ]),
      h('div', { class: 'st-desc', text: s.desc }),
    ]))),
  ]);
}

function renderOverview(view) {
  const st = S.stats || {};
  const total = st.image_count || 0;
  const labeled = st.labeled_count || 0;

  const cards = h('div', { class: 'grid c4 mt16' }, [
    statCard('图片总数', fmt.num(total), total ? `${st.unlabeled_count || 0} 张待标注` : '还没有导入数据', '▤'),
    statCard('已标注', fmt.num(labeled), total ? `覆盖率 ${fmt.pct(labeled / total)}` : '—', '◎'),
    statCard('标注框', fmt.num(st.total_boxes), `${st.class_count || 0} 个类别`, '⬚'),
    statCard('训练集', fmt.num(st.splits?.train), `val ${st.splits?.val || 0} · test ${st.splits?.test || 0}`, '⇉'),
  ]);

  const classCard = h('div', { class: 'card' }, [
    h('div', { class: 'card-head' }, [
      h('div', { class: 'grow' }, [
        h('div', { class: 'card-title', text: '类别管理' }),
        h('div', { class: 'card-sub', text: '类别索引即训练时的 names 顺序；删除会导致索引重排，需重新训练。' }),
      ]),
      h('div', { class: 'actions' }, [
        h('button', { class: 'btn sm primary', text: '新增类别', onclick: addClassDialog }),
      ]),
    ]),
    classTable(),
  ]);

  const dataDir = S.info ? `${S.info.data_dir}\\datasets\\${S.dataset.id}` : '';
  const infoCard = h('div', { class: 'card' }, [
    h('div', { class: 'card-head' }, [
      h('div', { class: 'grow' }, [
        h('div', { class: 'card-title', text: '数据集信息' }),
        h('div', { class: 'card-sub', text: '数据全部落在 data/datasets/ 下，可整目录拷贝到其它机器复用。' }),
      ]),
      h('div', { class: 'actions' }, [
        h('button', { class: 'btn sm ghost', text: '编辑', onclick: () => editDatasetDialog() }),
        h('button', { class: 'btn sm ghost', text: '复制', onclick: () => cloneDatasetDialog(S.dataset) }),
        h('button', { class: 'btn sm danger', text: '删除', onclick: () => deleteDatasetWizard(S.dataset) }),
      ]),
    ]),
    h('dl', { class: 'kv' }, [
      h('dt', { text: '描述' }), h('dd', { text: st.description || '—' }),
      h('dt', { text: '创建时间' }), h('dd', { text: st.created_at || '-' }),
      h('dt', { text: '划分分布' }),
      h('dd', { text: `train ${st.splits?.train || 0} · val ${st.splits?.val || 0} · test ${st.splits?.test || 0} · 未分配 ${st.splits?.unassigned || 0}` }),
      h('dt', { text: '存储目录' }),
      h('dd', { class: 'row', style: { gap: '8px' } }, [
        h('span', { class: 'mono tiny', text: dataDir || '-' }),
        dataDir ? h('button', { class: 'link-btn', text: '复制', onclick: () => copyText(dataDir) }) : null,
      ]),
    ]),
    h('div', { class: 'divider' }),
    h('div', { class: 'row between' }, [
      st.empty_classes
        ? h('span', { class: 'badge warn', text: `${st.empty_classes} 个类别还没有标注框` })
        : h('span', { class: 'badge ok', text: '所有类别都有样本' }),
      h('button', { class: 'btn sm ghost', text: '去模型推理 →', onclick: () => switchView('run') }),
    ]),
  ]);

  const healthCard = h('div', { class: 'card mt16', id: 'health-card' }, [
    h('div', { class: 'card-sub', text: '正在体检数据…' }),
  ]);
  view.append(stepsBlock(), cards, healthCard, h('div', { class: 'grid c2 mt16' }, [classCard, infoCard]));
  loadHealth().then((hl) => renderHealthCard(healthCard, hl));

  // 深链接 #...&dlg=delete|rename|clone 直接打开对应对话框（便于演示/截图，不执行任何写操作）
  const dlg = /(?:^|[#&])dlg=(\w+)/.exec(location.hash || '');
  if (dlg && !S.dlgShown) {
    S.dlgShown = true;
    if (dlg[1] === 'delete') deleteDatasetWizard(S.dataset);
    else if (dlg[1] === 'rename') renameDatasetDialog(S.dataset);
    else if (dlg[1] === 'clone') cloneDatasetDialog(S.dataset);
  }
}

/* ================================================================ 数据体检 */
async function loadHealth(force = false) {
  if (!S.dataset) return null;
  if (!force && S.health && S.health.dataset_id === S.dataset.id) return S.health;
  try {
    S.health = await API.get(`/api/datasets/${S.dataset.id}/health`);
  } catch (_) {
    S.health = null;
  }
  return S.health;
}

const SEV = {
  critical: ['danger', '严重'],
  warning: ['warn', '建议'],
  info: ['line', '提示'],
};

const HEALTH_LEVEL = {
  good: ['ok', '数据可用'],
  fair: ['warn', '需要关注'],
  poor: ['danger', '不建议直接训练'],
};

function healthMetric(label, value, sub) {
  return h('div', { class: 'hm' }, [
    h('div', { class: 'hm-label', text: label }),
    h('div', { class: 'hm-value', text: value }),
    sub ? h('div', { class: 'hm-sub', text: sub }) : null,
  ]);
}

function renderHealthCard(host, health) {
  if (!host) return;
  clear(host);
  if (!health) {
    host.append(h('div', { class: 'card-sub', text: '体检数据暂不可用' }));
    return;
  }
  const [lvCls, lvText] = HEALTH_LEVEL[health.level] || ['line', '未知'];
  const sum = health.summary || {};
  const box = health.box_stats || {};
  const imb = health.imbalance || {};
  const issues = health.issues || [];
  const urgent = issues.filter((i) => i.severity !== 'info');

  const kids = [
    h('div', { class: 'card-head' }, [
      h('div', { class: 'grow' }, [
        h('div', { class: 'card-title' }, ['数据体检', h('span', { class: `badge ${lvCls}`, text: `${health.score} 分` })]),
        h('div', { class: 'card-sub', text: urgent.length
          ? `${urgent.length} 项待处理，处理完再训练，指标更可信。`
          : '未发现影响训练的问题。' }),
      ]),
      h('div', { class: 'actions' }, [
        h('button', { class: 'btn sm ghost', text: '重新体检', onclick: async () => {
          const hl = await loadHealth(true);
          renderHealthCard(host, hl);
        } }),
        h('button', { class: 'btn sm', text: '完整报告', onclick: () => healthReportDialog(health) }),
      ]),
    ]),
    h('div', { class: 'health-body' }, [
      h('div', { class: `health-score ${health.level}` }, [
        h('div', { class: 'hs-num', text: String(health.score) }),
        h('div', { class: 'hs-level', text: lvText }),
        h('div', { class: 'hs-bar' }, [h('i', { style: { width: `${health.score}%` } })]),
      ]),
      h('div', { class: 'health-metrics' }, [
        healthMetric('类别均衡', imb.ratio ? `${imb.ratio}:1` : '—',
          imb.ratio && imb.ratio >= 5 ? `少数类「${imb.minority?.name || '-'}」` : '分布正常'),
        healthMetric('小目标占比', `${Math.round((box.small_ratio || 0) * 100)}%`,
          `短边中位 ${box.median_short_side_px || 0}px`),
        healthMetric('标注密度', `${sum.avg_boxes_per_image ?? 0}`, `框 / 图`),
        healthMetric('待标注', `${sum.unlabeled_count ?? 0} 张`,
          (sum.unlabeled_count || 0) ? '会被训练集剔除' : '全部已标注'),
      ]),
    ]),
    issues.length
      ? h('div', { class: 'health-issues' }, issues.slice(0, 4).map((it) => {
          const [cls, label] = SEV[it.severity] || ['line', '提示'];
          return h('div', { class: 'hi' }, [
            h('span', { class: `hi-dot ${it.severity}` }),
            h('div', { class: 'hi-body' }, [
              h('div', { class: 'hi-title' }, [h('span', { text: it.title }), h('span', { class: `badge ${cls}`, text: label })]),
              h('div', { class: 'hi-detail', text: it.detail }),
            ]),
            issueButton(it),
          ]);
        }))
      : null,
    issues.length > 4
      ? h('div', { class: 'mt8' }, [h('button', { class: 'link-btn', text: `还有 ${issues.length - 4} 条 → 查看完整报告`, onclick: () => healthReportDialog(health) })])
      : null,
  ].filter(Boolean);
  host.append(...kids);

  // 深链接 #...&report=1 直接展开完整报告（便于分享/截图）
  if (S.reportRequested && !S.reportShown) {
    S.reportShown = true;
    healthReportDialog(health);
  }
}

function issueButton(it) {
  const a = it.action;
  if (!a) return null;
  if (a.type === 'view') {
    return h('button', { class: 'btn sm ghost', text: a.label || '去处理', onclick: () => switchView(a.target) });
  }
  if (a.type === 'train') {
    return h('button', { class: 'btn sm', text: a.label || '按建议训练', onclick: () => applyRecommendations(S.health?.recommendations) });
  }
  return null;
}

function distBar(parts, total) {
  const sum = total || parts.reduce((a, b) => a + b.value, 0) || 1;
  return h('div', { class: 'dist-bar' }, parts.map((p) =>
    h('i', { class: p.cls, style: { width: `${(p.value / sum) * 100}%` }, title: `${p.label} ${p.value}` })));
}

function healthReportDialog(health) {
  const sum = health.summary || {};
  const box = health.box_stats || {};
  const rec = health.recommendations || {};
  const classes = health.classes || [];
  const maxBox = Math.max(1, ...classes.map((c) => c.box_count || 0));

  const content = h('div', { class: 'health-report' }, [
    h('div', { class: 'hr-block' }, [
      h('div', { class: 'hr-title', text: '推荐训练参数' }),
      h('div', { class: 'rec-grid' }, [
        recCell('imgsz', rec.imgsz, '小目标多则加大'),
        recCell('epochs', rec.epochs, '按数据规模'),
        recCell('batch', rec.batch, '显存内尽量大'),
        recCell('mosaic', rec.mosaic, '小数据集关闭'),
        recCell('lr0', rec.lr0, '数据少则降学习率'),
        recCell('patience', rec.patience, '早停轮数'),
      ]),
      h('div', { class: 'row mt12' }, [
        h('span', { class: 'small muted', text: `另建议验证集占比 ${Math.round((rec.val_ratio || 0.15) * 100)}%` }),
        h('span', { class: 'spacer', style: { flex: '1' } }),
        h('button', {
          class: 'btn sm primary', text: '去训练页应用',
          onclick: () => { close(); S.pendingRec = rec; switchView('train'); },
        }),
      ]),
    ]),
    h('div', { class: 'hr-grid' }, [
      h('div', { class: 'hr-block' }, [
        h('div', { class: 'hr-title', text: '目标尺寸分布（COCO 定义）' }),
        distBar([
          { label: '小 (<32²)', value: box.small || 0, cls: 's-small' },
          { label: '中 (32²~96²)', value: box.medium || 0, cls: 's-med' },
          { label: '大 (≥96²)', value: box.large || 0, cls: 's-large' },
        ], sum.box_count),
        h('div', { class: 'tiny muted mt8', text: `小 ${box.small || 0} · 中 ${box.medium || 0} · 大 ${box.large || 0}；短边中位 ${box.median_short_side_px || 0}px` }),
      ]),
      h('div', { class: 'hr-block' }, [
        h('div', { class: 'hr-title', text: '标注质量' }),
        h('dl', { class: 'kv' }, [
          h('dt', { text: '极小框' }), h('dd', { text: `${box.tiny || 0} 个（短边 <8px）` }),
          h('dt', { text: '极端长宽比' }), h('dd', { text: `${box.extreme_aspect || 0} 个（>5:1）` }),
          h('dt', { text: '贴边截断' }), h('dd', { text: `${box.edge || 0} 个` }),
          h('dt', { text: '空类别' }), h('dd', { text: `${sum.empty_classes || 0} 个` }),
        ]),
      ]),
    ]),
    h('div', { class: 'hr-block' }, [
      h('div', { class: 'hr-title', text: '类别分布' }),
      classShareRows(classes, maxBox),
    ]),
    h('div', { class: 'hr-block' }, [
      h('div', { class: 'hr-title', text: `全部问题（${(health.issues || []).length}）` }),
      (health.issues || []).length
        ? h('div', { class: 'health-issues' }, health.issues.map((it) => {
            const [cls, label] = SEV[it.severity] || ['line', '提示'];
            return h('div', { class: 'hi' }, [
              h('span', { class: `hi-dot ${it.severity}` }),
              h('div', { class: 'hi-body' }, [
                h('div', { class: 'hi-title' }, [h('span', { text: it.title }), h('span', { class: `badge ${cls}`, text: label })]),
                h('div', { class: 'hi-detail', text: it.detail }),
              ]),
              issueButton(it),
            ]);
          }))
        : h('div', { class: 'small muted', text: '没有问题，可以直接训练。' }),
    ]),
  ]);
  const { close } = modal({ title: '数据体检报告', content, okText: '关闭', cancelText: '', width: '760px' });
}

function recCell(k, v, tip) {
  return h('div', { class: 'rec' }, [
    h('div', { class: 'rec-k', text: k }),
    h('div', { class: 'rec-v', text: String(v ?? '-') }),
    h('div', { class: 'rec-tip', text: tip }),
  ]);
}

function classShareRows(classes, maxBox) {
  if (!classes.length) return h('div', { class: 'small muted', text: '还没有类别' });
  return h('div', { class: 'class-share' }, classes.map((c) => h('div', { class: 'cs-row' }, [
    h('span', { class: 'cs-name', text: c.name }),
    h('span', { class: 'cs-bar' }, [h('i', { style: { width: `${((c.box_count || 0) / maxBox) * 100}%`, background: c.color } })]),
    h('span', { class: 'cs-num', text: String(c.box_count || 0) }),
    h('span', { class: 'cs-img', text: `${c.image_count || 0} 图` }),
  ])));
}

function applyRecommendations(rec) {
  if (!rec) return;
  const map = {
    imgsz: rec.imgsz, epochs: rec.epochs, batch: rec.batch,
    mosaic: rec.mosaic, lr0: rec.lr0, patience: rec.patience,
    close_mosaic: rec.close_mosaic,
  };
  let n = 0;
  $$('[data-k]').forEach((el) => {
    const k = el.dataset.k;
    if (!(k in map) || map[k] == null) return;
    el.value = String(map[k]);
    n += 1;
  });
  if (!n) {
    toast('请先切到「训练」页再应用推荐参数', 'err');
    return;
  }
  toast(`已应用 ${n} 项推荐参数：imgsz ${map.imgsz} / epochs ${map.epochs} / mosaic ${map.mosaic}`, 'ok');
}


function statCard(label, value, sub, icon) {
  return h('div', { class: 'stat' }, [
    h('div', { class: 'stat-label' }, [
      icon ? h('span', { class: 'stat-icon', text: icon }) : null,
      h('span', { text: label }),
    ]),
    h('div', { class: 'stat-value', text: String(value ?? '-') }),
    sub ? h('div', { class: 'stat-sub', text: sub }) : null,
  ]);
}

function classTable() {
  if (!S.classes.length) {
    return h('div', { class: 'empty' }, [
      h('div', { class: 'empty-icon', text: '＋' }),
      h('b', { text: '还没有类别' }),
      h('div', { text: '先新增 2~3 个要检测的类别（例如 person / helmet / car），再开始标注。' }),
      h('button', { class: 'btn sm primary mt12', text: '新增类别', onclick: addClassDialog }),
    ]);
  }
  const maxBox = Math.max(1, ...S.classes.map((c) => c.box_count || 0));

  const rows = S.classes.map((c, i) => h('tr', {}, [
    h('td', { class: 'mono', text: String(i) }),
    h('td', {}, [
      h('span', {
        style: {
          display: 'inline-block', width: '9px', height: '9px', borderRadius: '3px',
          background: c.color, marginRight: '8px', verticalAlign: 'middle',
          boxShadow: 'inset 0 0 0 1px rgba(0,0,0,.08)',
        },
      }),
      h('span', { text: c.name, style: { fontWeight: '550' } }),
    ]),
    h('td', { style: { width: '30%' } }, [
      h('div', { class: 'inline-bar' }, [
        h('i', { style: { width: `${((c.box_count || 0) / maxBox) * 100}%`, background: c.color } }),
      ]),
    ]),
    h('td', { class: 'num', text: fmt.num(c.box_count) }),
    h('td', { class: 'num', text: fmt.num(c.image_count) }),
    h('td', { class: 'nowrap', style: { textAlign: 'right' } }, [
      h('button', { class: 'btn sm ghost', text: '重命名', onclick: () => renameClassDialog(c) }),
      h('button', { class: 'btn sm ghost', text: '删除', onclick: () => deleteClass(c) }),
    ]),
  ]));

  return h('table', {}, [
    h('thead', {}, [h('tr', {}, [
      h('th', { text: '索引' }),
      h('th', { text: '类别名' }),
      h('th', { text: '框分布' }),
      h('th', { class: 'num', text: '框数' }),
      h('th', { class: 'num', text: '图片数' }),
      h('th', { text: '' }),
    ])]),
    h('tbody', {}, rows),
  ]);
}

function addClassDialog() {
  const input = h('input', { type: 'text', placeholder: '类别名，如 helmet' });
  modal({
    title: '新增类别', content: h('div', { class: 'field' }, [h('label', { text: '类别名称' }), input]),
    okText: '创建',
    onOk: async () => {
      if (!input.value.trim()) { toast('请填写类别名', 'err'); return false; }
      try {
        await API.post(`/api/datasets/${S.dataset.id}/classes`, { name: input.value.trim() });
        await reloadDatasetMeta();
        renderView();
        toast('类别已添加', 'ok');
      } catch (e) { toast(e.message, 'err'); return false; }
    },
  });
}

function renameClassDialog(c) {
  const input = h('input', { type: 'text', value: c.name });
  modal({
    title: `重命名类别 #${S.classes.indexOf(c)}`, content: h('div', { class: 'field' }, [h('label', { text: '类别名称' }), input]),
    okText: '保存',
    onOk: async () => {
      try {
        await API.patch(`/api/classes/${c.id}`, { name: input.value.trim() });
        await reloadDatasetMeta(); renderView();
        toast('已更新', 'ok');
      } catch (e) { toast(e.message, 'err'); return false; }
    },
  });
}

async function deleteClass(c) {
  if (c.box_count > 0) {
    const ok = await confirmDialog('删除类别', `类别「${c.name}」下还有 ${c.box_count} 个标注框，删除将一并移除这些标注，确定继续？`, true);
    if (!ok) return;
    try {
      await API.del(`/api/classes/${c.id}?force=true`);
      await reloadDatasetMeta(); renderView();
      toast('类别已删除', 'ok');
    } catch (e) { toast(e.message, 'err'); }
  } else {
    try {
      await API.del(`/api/classes/${c.id}`);
      await reloadDatasetMeta(); renderView();
    } catch (e) { toast(e.message, 'err'); }
  }
}

function editDatasetDialog(target) {
  const ds = target || S.dataset;
  const nameInput = h('input', { type: 'text', value: ds.name });
  const descInput = h('textarea', { rows: 4, text: ds.description || '' });
  const isCurrent = S.dataset && S.dataset.id === ds.id;
  modal({
    title: '编辑数据集信息',
    content: h('div', { class: 'grid' }, [
      h('div', { class: 'field' }, [h('label', { text: '名称' }), nameInput]),
      h('div', { class: 'field' }, [h('label', { text: '描述' }), descInput]),
    ]),
    okText: '保存',
    onOk: async () => {
      const name = nameInput.value.trim();
      if (!name) { toast('名称不能为空', 'err'); return false; }
      try {
        await API.patch(`/api/datasets/${ds.id}`, { name, description: descInput.value });
        await loadDatasets();
        if (isCurrent) { S.dataset.name = name; S.dataset.description = descInput.value; renderHeader(); renderView(); }
        toast('已保存', 'ok');
      } catch (e) { toast(e.message, 'err'); return false; }
    },
  });
}

function renameDatasetDialog(ds) {
  const input = h('input', { type: 'text', value: ds.name });
  modal({
    title: '重命名数据集',
    content: h('div', { class: 'grid' }, [
      h('div', { class: 'field' }, [h('label', { text: '新名称' }), input]),
      h('div', { class: 'small muted', text: '只改显示名与存储名，图片、标注、任务都不受影响。' }),
    ]),
    okText: '保存',
    onOk: async () => {
      const name = input.value.trim();
      if (!name) { toast('名称不能为空', 'err'); return false; }
      if (name === ds.name) return;
      try {
        await API.patch(`/api/datasets/${ds.id}`, { name });
        await loadDatasets();
        if (S.dataset && S.dataset.id === ds.id) { S.dataset.name = name; renderHeader(); renderView(); }
        toast('已重命名', 'ok');
      } catch (e) { toast(e.message, 'err'); return false; }
    },
  });
}

async function cloneDatasetDialog(ds) {
  const input = h('input', { type: 'text', value: `${ds.name}-副本` });
  const keep = h('input', { type: 'checkbox', checked: true });
  modal({
    title: `复制数据集「${ds.name}」`,
    content: h('div', { class: 'grid' }, [
      h('div', { class: 'field' }, [h('label', { text: '新数据集名称' }), input]),
      h('label', { class: 'check' }, [keep, '保留原划分（train/val/test）']),
      h('div', { class: 'small muted', text: '图片用硬链接复制（同盘零拷贝），类别与标注重建；训练任务不复制。适合做对照实验。' }),
    ]),
    okText: '开始复制',
    onOk: async () => {
      const name = input.value.trim();
      if (!name) { toast('名称不能为空', 'err'); return false; }
      try {
        const nd = await API.post(`/api/datasets/${ds.id}/clone`, { name, with_splits: keep.checked });
        await loadDatasets();
        await selectDataset(nd.id);
        toast(`已复制为「${nd.name}」（${nd.image_count} 图 / ${nd.class_count} 类）`, 'ok');
      } catch (e) { toast(e.message, 'err'); return false; }
    },
  });
}

async function deleteDatasetWizard(ds) {
  let impact = null;
  try { impact = await API.get(`/api/datasets/${ds.id}/impact`); } catch (_) { impact = null; }

  const input = h('input', { type: 'text', placeholder: `输入 ${ds.name} 以确认` });
  const rows = impact ? [
    h('dt', { text: '图片 / 已标注' }), h('dd', { text: `${impact.images} 张 / ${impact.labeled} 张` }),
    h('dt', { text: '标注框 / 类别' }), h('dd', { text: `${impact.boxes} 个 / ${impact.classes} 类` }),
    h('dt', { text: '训练任务' }), h('dd', { text: `${impact.jobs} 个${impact.running_jobs ? `（${impact.running_jobs} 个正在运行，会先取消）` : ''}` }),
    h('dt', { text: '磁盘占用' }), h('dd', { text: `${impact.disk_mb} MB` }),
  ] : [h('dt', { text: '统计' }), h('dd', { text: '暂不可用，仍将删除全部数据与磁盘文件' })];

  const { close } = modal({
    title: `删除数据集「${ds.name}」`,
    content: h('div', {}, [
      h('div', { class: 'banner danger mb12' }, [
        h('div', { class: 'grow' }, [
          h('div', { class: 'bn-title', text: '此操作不可恢复' }),
          h('div', { class: 'bn-body', text: '将永久删除图片、标注、类别、训练任务与磁盘文件。' }),
        ]),
      ]),
      h('dl', { class: 'kv' }, rows),
      h('div', { class: 'field mt12' }, [
        h('label', { text: '请输入数据集名称确认' }),
        input,
      ]),
    ]),
    okText: '永久删除',
    cancelText: '取消',
    onOk: async () => {
      if (input.value.trim() !== ds.name) {
        toast('名称不匹配，未删除', 'err');
        return false;   // 保持弹窗打开
      }
      try {
        await API.del(`/api/datasets/${ds.id}`);
      } catch (e) {
        toast(e.message, 'err');
        return false;
      }
      close();
      await afterDatasetDeleted(ds.id);
      return false;
    },
  });
}

async function afterDatasetDeleted(deletedId) {
  toast('数据集已删除', 'ok');
  const wasCurrent = !S.dataset || S.dataset.id === deletedId;
  S.health = null; S.trainBases = null; S.trainModel = null;
  if (wasCurrent) {
    S.dataset = null; S.stats = null; S.classes = []; S.currentImage = null; S.jobId = null;
  }
  await loadDatasets();
  if (wasCurrent) {
    if (S.datasets.length) await selectDataset(S.datasets[0].id);
    else renderEmpty();
  }
}

function deleteDataset() {
  return deleteDatasetWizard(S.dataset);
}

/* ================================================================ 导入 */
function renderImport(view) {
  const reportBox = h('div', { id: 'import-report' });

  const imagesZone = dropzone('拖拽图片到此处，或点击选择', `支持 ${(S.info?.limits?.image_exts || []).join(' / ')}，单图 ≤ ${S.info?.limits?.max_single_image_mb || 32}MB`, (files) => doImportFiles(files));
  const zipZone = dropzone('拖拽 .zip 压缩包到此处', '若压缩包内含 labels/ 与 data.yaml，将自动导入已有标注', (files) => doImportZip(files[0]));

  const dirInput = h('input', { type: 'text', placeholder: 'D:\\datasets\\helmet\\images' });
  const recursive = h('input', { type: 'checkbox', checked: true });
  const dirCard = h('div', { class: 'field' }, [
    h('label', { text: '服务器本地目录（大数据集推荐，不经过浏览器上传）' }),
    h('div', { class: 'row', style: { flexWrap: 'nowrap' } }, [
      h('div', { style: { flex: '1', maxWidth: '520px' } }, [dirInput]),
      h('label', { class: 'check nowrap' }, [recursive, '包含子目录']),
      h('button', {
        class: 'btn primary nowrap', text: '导入目录',
        onclick: async () => {
          if (!dirInput.value.trim()) { toast('请填写目录路径', 'err'); return; }
          await withBusy('正在扫描并导入…', async () => {
            const r = await API.post(`/api/datasets/${S.dataset.id}/import/directory?path=${encodeURIComponent(dirInput.value.trim())}&recursive=${recursive.checked}`);
            showImportReport(r); await reloadDatasetMeta();
          });
        },
      }),
    ]),
    h('div', { class: 'tip', text: '目录内若存在同名 .txt 或 labels/ 子目录，会自动作为 YOLO 标签导入。' }),
  ]);

  view.append(
    h('div', { class: 'card' }, [
      h('h3', { text: '导入数据' }),
      h('div', { class: 'hint', text: '导入即校验：解码检测、分辨率检查、EXIF 方向纠正、RGB 转换、MD5 去重。' }),
      h('div', { class: 'grid c2' }, [
        h('div', { class: 'field' }, [h('label', { text: '图片文件' }), imagesZone]),
        h('div', { class: 'field' }, [h('label', { text: '压缩包' }), zipZone]),
      ]),
      h('div', { class: 'mt16' }, [dirCard]),
    ]),
    reportBox,
  );
}

function dropzone(title, sub, onFiles) {
  const input = h('input', { type: 'file', multiple: true, style: { display: 'none' } });
  input.addEventListener('change', () => { if (input.files.length) onFiles(Array.from(input.files)); input.value = ''; });
  const zone = h('div', { class: 'dropzone' }, [
    h('div', { class: 'big', text: title }),
    h('div', { class: 'small', text: sub }),
    input,
  ]);
  zone.addEventListener('click', () => input.click());
  zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('over'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault(); zone.classList.remove('over');
    const files = Array.from(e.dataTransfer.files || []);
    if (files.length) onFiles(files);
  });
  return zone;
}

async function withBusy(msg, fn) {
  const t = h('div', { class: 'badge accent', text: msg });
  $('#toast').appendChild(t);
  try { await fn(); } catch (e) { toast(e.message, 'err'); } finally { t.remove(); }
}

async function doImportFiles(files) {
  const fd = new FormData();
  files.forEach((f) => fd.append('files', f));
  await withBusy(`正在上传并校验 ${files.length} 个文件…`, async () => {
    const r = await API.form(`/api/datasets/${S.dataset.id}/import/images`, fd);
    showImportReport(r);
    await reloadDatasetMeta();
    if (S.view === 'import') renderView();
  });
}

async function doImportZip(file) {
  const fd = new FormData();
  fd.append('file', file);
  await withBusy('正在解压并导入压缩包…', async () => {
    const r = await API.form(`/api/datasets/${S.dataset.id}/import/zip`, fd);
    showImportReport(r);
    await reloadDatasetMeta();
    if (S.view === 'import') renderView();
  });
}

function showImportReport(r) {
  const box = $('#import-report');
  if (!box) { toast(`导入完成：成功 ${r.imported}，跳过 ${r.skipped}，失败 ${r.failed}`, r.failed ? 'err' : 'ok'); return; }
  clear(box);
  box.append(h('div', { class: 'card mt16' }, [
    h('h3', { text: '导入结果' }),
    h('div', { class: 'grid c4 mt12' }, [
      statCard('成功导入', fmt.num(r.imported), '张图片'),
      statCard('带标注', fmt.num(r.with_labels), `${r.boxes} 个框`),
      statCard('跳过', fmt.num(r.skipped), '重复/非法'),
      statCard('失败', fmt.num(r.failed), '校验不通过'),
    ]),
    r.classes_created?.length ? h('div', { class: 'row mt12' }, [
      h('span', { class: 'small muted', text: '自动创建类别：' }),
      ...r.classes_created.map((n) => h('span', { class: 'badge accent', text: n })),
    ]) : null,
    r.skipped_items?.length || r.failed_items?.length ? h('table', { class: 'mt12' }, [
      h('thead', {}, [h('tr', {}, [h('th', { text: '文件' }), h('th', { text: '原因' })])]),
      h('tbody', {}, [
        ...(r.failed_items || []).map((it) => h('tr', {}, [h('td', { class: 'mono tiny', text: it.file }), h('td', {}, [h('span', { class: 'badge danger', text: it.reason })])])),
        ...(r.skipped_items || []).map((it) => h('tr', {}, [h('td', { class: 'mono tiny', text: it.file }), h('td', {}, [h('span', { class: 'badge', text: it.reason })])])),
      ]),
    ]) : null,
    h('div', { class: 'row mt12' }, [
      h('button', { class: 'btn sm primary', text: '去标注 →', onclick: () => switchView('annotate') }),
      r.imported === 0 ? h('span', { class: 'small muted', text: '没有新增图片，检查是否为重复文件' }) : null,
    ]),
  ]));
  toast(`导入完成：成功 ${r.imported}，跳过 ${r.skipped}，失败 ${r.failed}`, r.failed ? 'err' : 'ok');
}

/* ================================================================ 标注 */
const STATUS_TABS = [
  ['all', '全部'],
  ['unlabeled', '未标注'],
  ['labeled', '已标注'],
];

function renderStatusSeg() {
  const box = $('#status-seg');
  if (!box) return;
  const st = S.stats || {};
  const total = st.image_count || 0;
  const labeled = st.labeled_count || 0;
  const counts = { all: total, unlabeled: Math.max(0, total - labeled), labeled };
  clear(box);
  STATUS_TABS.forEach(([key, label]) => {
    box.append(h('button', {
      class: `grow ${S.imgList.filter.status === key ? 'active' : ''}`,
      onclick: () => setStatusFilter(key),
      title: key === 'unlabeled' ? '还没有任何标注框的图片' : key === 'labeled' ? '至少有一个标注框的图片' : '',
    }, [
      h('span', { text: label }),
      h('b', { class: 'seg-n', text: String(counts[key] ?? 0) }),
    ]));
  });
}

function setStatusFilter(key, silent = false) {
  if (S.imgList.filter.status === key) return;
  S.imgList.filter.status = key;
  S.imgList.page = 1;
  S.imgList.items = [];
  renderStatusSeg();
  loadImageList(true);
  if (!silent) {
    const label = (STATUS_TABS.find(([k]) => k === key) || [null, key])[1];
    toast(`已切换到「${label}」`);
  }
}

/** 跳到下一张未标注图：先在已加载列表里找，找不到再加载更多，仍没有就切到「未标注」筛选 */
async function goNextUnlabeled() {
  const curId = S.currentImage?.id;
  const pick = () => S.imgList.items.find((i) => i.status === 'unlabeled' && i.id !== curId);
  let target = pick();
  while (!target && S.imgList.items.length < S.imgList.total) {
    const before = S.imgList.items.length;
    S.imgList.page += 1;
    await loadImageList(false);
    if (S.imgList.items.length === before) break;
    target = pick();
  }
  if (target) return openImage(target.id);

  if (S.imgList.filter.status !== 'unlabeled') {
    S.imgList.filter.status = 'unlabeled';
    S.imgList.page = 1;
    renderStatusSeg();
    await loadImageList(true);
    const first = S.imgList.items.find((i) => i.status === 'unlabeled');
    if (first) return openImage(first.id);
  }
  toast('已经没有未标注的图片了', 'ok');
}

function renderAnnotate(view) {
  const leftPane = h('div', { class: 'pane left' }, [
    h('div', { class: 'pane-head' }, [
      h('span', { class: 'title', text: '图片' }),
      h('span', { class: 'spacer' }),
      h('div', { class: 'thumb-progress' }, [
        h('span', { id: 'img-count', text: `${S.stats?.labeled_count || 0}/${S.stats?.image_count || 0}` }),
        h('div', { class: 'progress' }, [
          h('i', { id: 'label-progress', style: { width: `${S.stats?.image_count ? Math.round(((S.stats.labeled_count || 0) / S.stats.image_count) * 100) : 0}%` } }),
        ]),
      ]),
    ]),
    h('div', { class: 'pane-head', style: { top: '38px' } }, [
      h('div', { class: 'seg', id: 'status-seg', style: { width: '100%' } }),
      h('div', { class: 'row', style: { width: '100%', flexWrap: 'nowrap', gap: '6px' } }, [
        selectInput({
          options: [['all', '全部划分'], ['unassigned', '未分配'], ['train', 'train'], ['val', 'val'], ['test', 'test']],
          value: S.imgList.filter.split,
          onchange: (v) => { S.imgList.filter.split = v; S.imgList.page = 1; loadImageList(true); },
          style: { height: '28px', flex: '1' },
        }),
        h('button', {
          class: 'btn sm ghost', text: '下一张未标注', title: '快捷键 U',
          onclick: () => goNextUnlabeled(),
        }),
      ]),
      h('input', {
        type: 'text', placeholder: '搜索文件名…', value: S.imgList.filter.keyword,
        style: { height: '28px', width: '100%' },
        onkeydown: (e) => {
          if (e.key === 'Enter') { S.imgList.filter.keyword = e.target.value; S.imgList.page = 1; loadImageList(true); }
        },
      }),
    ]),
    h('div', { class: 'thumb-grid', id: 'thumb-grid' }),
    h('div', { class: 'center', style: { padding: '0 10px 14px' } }, [
      h('button', { class: 'btn sm ghost', id: 'load-more', text: '加载更多', onclick: () => { S.imgList.page += 1; loadImageList(false); } }),
    ]),
  ]);

  const stage = h('div', { class: 'canvas-stage' }, [
    h('canvas', { id: 'anno-canvas' }),
    h('div', { class: 'canvas-hint', text: '拖拽画框 · 点击选中 · 拖手柄缩放 · 滚轮缩放 · 空格平移 · Delete 删除 · 1-9 切类别 · Ctrl+S 保存' }),
  ]);

  const bar = h('div', { class: 'canvas-bar' }, [
    h('span', { id: 'anno-title', class: 'name', text: '未选择图片' }),
    h('span', { class: 'sep' }),
    h('button', { class: 'btn', id: 'btn-prev', text: '← 上一张', onclick: () => navImage(-1) }),
    h('button', { class: 'btn', id: 'btn-next', text: '下一张 →', onclick: () => navImage(1) }),
    h('span', { class: 'sep' }),
    h('button', { class: 'btn', text: '适应', onclick: () => S.annotator?.fit() }),
    h('button', { class: 'btn', text: '－', title: '缩小', onclick: () => S.annotator?.zoomBy(1 / 1.2) }),
    h('button', { class: 'btn', text: '＋', title: '放大', onclick: () => S.annotator?.zoomBy(1.2) }),
    h('span', { class: 'sep' }),
    h('button', { class: 'btn', text: '撤销', title: 'Ctrl+Z', onclick: () => S.annotator?.undo() }),
    h('button', { class: 'btn', text: '清空', title: '删除本图全部框', onclick: () => { S.annotator?.clearAll(); } }),
    h('span', { class: 'sep' }),
    h('span', { id: 'dirty-flag', class: 'badge warn', style: { display: 'none' }, text: '未保存' }),
    h('span', { class: 'spacer', style: { flex: '1' } }),
    h('button', { class: 'btn', text: '⌨ 快捷键', onclick: keyHelpDialog }),
    h('button', { class: 'btn primary', id: 'btn-save', text: '保存', title: 'Ctrl+S', onclick: () => saveAnnotations(true) }),
  ]);

  const rightPane = h('div', { class: 'pane right' }, [
    h('div', { class: 'pane-head' }, [h('span', { class: 'title', text: '类别（数字键切换）' })]),
    h('div', { class: 'class-list', id: 'class-list' }),
    h('div', { class: 'pane-head', style: { top: '0' } }, [
      h('span', { class: 'title', text: '本图标注框' }),
      h('span', { class: 'spacer' }),
      h('span', { class: 'tiny muted', id: 'box-count', text: '0' }),
    ]),
    h('div', { id: 'box-list', style: { padding: '6px 8px' } }),
  ]);

  view.append(h('div', { class: 'annotator' }, [
    leftPane,
    h('div', { class: 'canvas-wrap' }, [bar, stage]),
    rightPane,
  ]));

  // 初始化标注器
  if (S.annotator) { S.annotator.destroy(); S.annotator = null; }
  const canvas = $('#anno-canvas');
  S.annotator = new Annotator(canvas, {
    onChange: (dirty, boxCount, selected) => {
      const flag = $('#dirty-flag');
      if (flag) flag.style.display = dirty ? '' : 'none';
      renderClassList();
      renderBoxList(selected);
    },
  });
  S.annotator.setClasses(S.classes);
  renderClassList();
  renderStatusSeg();

  bindAnnotateKeys();
  loadImageList(true);
}

function groupedSelect(groups, value, onchange, style) {
  const sel = h('select', { style: style || {} });
  groups.forEach(({ label, items }) => {
    if (!items || !items.length) return;
    const g = h('optgroup', { label });
    items.forEach(([v, l]) => {
      const o = h('option', { value: v, text: l });
      if (String(v) === String(value)) o.selected = true;
      g.appendChild(o);
    });
    sel.appendChild(g);
  });
  sel.addEventListener('change', () => onchange(sel.value));
  return sel;
}

function selectInput({ options, value, onchange, style }) {
  const sel = h('select', { style: style || {} });
  options.forEach(([v, l]) => {
    const o = h('option', { value: v, text: l });
    if (String(v) === String(value)) o.selected = true;
    sel.appendChild(o);
  });
  sel.addEventListener('change', () => onchange(sel.value));
  return sel;
}

async function loadImageList(reset) {
  const f = S.imgList.filter;
  if (reset) { S.imgList.items = []; S.imgList.page = 1; }
  const qs = new URLSearchParams({
    split: f.split, status: f.status, keyword: f.keyword,
    page: String(S.imgList.page), page_size: '60',
  });
  try {
    const res = await API.get(`/api/datasets/${S.dataset.id}/images?${qs}`);
    S.imgList.total = res.total;
    S.imgList.items = reset ? res.items : S.imgList.items.concat(res.items);
    renderThumbs();
    const cnt = $('#img-count');
    if (cnt) cnt.textContent = `${S.imgList.items.length}/${res.total}`;
    const more = $('#load-more');
    if (more) more.style.display = S.imgList.items.length < res.total ? '' : 'none';
    if (reset) {
      if (res.items.length) openImage(res.items[0].id);
      else { clearCanvas(); }
    }
  } catch (e) { toast(e.message, 'err'); }
}

function renderThumbs() {
  const grid = $('#thumb-grid');
  if (!grid) return;
  clear(grid);
  if (!S.imgList.items.length) {
    const f = S.imgList.filter;
    const hint = f.status === 'unlabeled' ? '所有图片都标注完了'
      : f.status === 'labeled' ? '还没有已标注的图片'
      : '没有符合条件的图片';
    grid.append(h('div', { class: 'empty', style: { gridColumn: '1/-1' } }, [
      h('div', { class: 'empty-icon', text: f.status === 'unlabeled' ? '✓' : '▤' }),
      h('b', { text: hint }),
      h('div', { class: 'small muted', text: f.keyword ? `关键词「${f.keyword}」` : '' }),
      (f.status !== 'all' || f.split !== 'all' || f.keyword)
        ? h('button', { class: 'btn sm mt12', text: '查看全部图片', onclick: () => {
            S.imgList.filter = { split: 'all', status: 'all', keyword: '' };
            S.imgList.page = 1;
            renderStatusSeg(); loadImageList(true);
          } })
        : null,
    ]));
    return;
  }
  S.imgList.items.forEach((it) => {
    const active = S.currentImage && S.currentImage.id === it.id;
    const unlabeled = it.status !== 'labeled';
    grid.append(h('div', {
      class: `thumb ${active ? 'active' : ''} ${unlabeled ? 'unlabeled' : 'labeled'}`,
      title: `${it.filename}｜${unlabeled ? '未标注' : `${it.box_count} 个框`}`,
      onclick: () => openImage(it.id),
    }, [
      h('img', { src: it.thumb_url, loading: 'lazy', alt: it.filename }),
      unlabeled
        ? h('span', { class: 'tag empty', text: '未标注' })
        : h('span', { class: 'tag', text: `${it.box_count}` }),
    ]));
  });
}

function clearCanvas() {
  S.currentImage = null;
  if (S.annotator) {
    S.annotator.img = null;
    S.annotator.boxes = [];
    S.annotator.draw();
  }
  const t = $('#anno-title');
  if (t) t.textContent = '未选择图片';
  renderBoxList(-1);
}

async function openImage(id) {
  if (S.annotator && S.annotator.dirty) {
    const ok = await saveAnnotations(false);
    if (!ok) return;
  }
  try {
    const img = await API.get(`/api/images/${id}`);
    S.currentImage = img;
    S.annotator.load({
      url: img.url,
      width: img.width,
      height: img.height,
      boxes: img.annotations,
      classes: S.classes,
      activeClassId: S.annotator.activeClassId,
    });
    const t = $('#anno-title');
    if (t) t.textContent = `${img.filename}  (${img.width}×${img.height})  ${img.index}/${img.total}`;
    renderThumbs();
    renderBoxList(-1);
    const prev = $('#btn-prev'); const next = $('#btn-next');
    if (prev) prev.disabled = !img.prev_id;
    if (next) next.disabled = !img.next_id;
  } catch (e) { toast(e.message, 'err'); }
}

function renderClassList() {
  const box = $('#class-list');
  if (!box) return;
  clear(box);
  if (!S.classes.length) {
    box.append(h('div', { class: 'empty small', text: '先在概览里创建类别' }));
    return;
  }
  S.classes.forEach((c, i) => {
    const active = S.annotator && S.annotator.activeClassId === c.id;
    box.append(h('div', {
      class: `class-item ${active ? 'active' : ''}`,
      onclick: () => { S.annotator.setActiveClass(c.id); renderClassList(); },
    }, [
      h('span', { class: 'swatch', style: { background: c.color } }),
      h('span', { class: 'nm', text: c.name }),
      i < 9 ? h('span', { class: 'key', text: String(i + 1) }) : null,
      h('span', { class: 'hit', text: String(c.box_count ?? '') }),
    ]));
  });
}

function renderBoxList(selected) {
  const box = $('#box-list');
  if (!box) return;
  clear(box);
  const boxes = S.annotator ? S.annotator.boxes : [];
  const cnt = $('#box-count');
  if (cnt) cnt.textContent = String(boxes.length);
  if (!boxes.length) {
    box.append(h('div', { class: 'empty small', text: '暂无标注，拖拽画一个框' }));
    return;
  }
  boxes.forEach((b, i) => {
    const cls = S.classes.find((c) => c.id === b.classId) || { name: '?', color: '#999' };
    box.append(h('div', {
      class: `box-item ${i === selected ? 'active' : ''}`,
      onclick: () => {
        if (S.annotator) { S.annotator.selected = i; S.annotator.draw(); renderBoxList(i); }
      },
    }, [
      h('span', { class: 'swatch', style: { background: cls.color } }),
      h('span', { text: cls.name }),
      h('span', { class: 'tiny muted', text: `${Math.round(b.w)}×${Math.round(b.h)}px` }),
      h('span', {
        class: 'del', text: '×', title: '删除',
        onclick: (e) => {
          e.stopPropagation();
          if (S.annotator) { S.annotator.selected = i; S.annotator.deleteSelected(); }
        },
      }),
    ]));
  });
}

async function navImage(dir) {
  if (!S.currentImage) return;
  const id = dir < 0 ? S.currentImage.prev_id : S.currentImage.next_id;
  if (id) await openImage(id);
}

async function saveAnnotations(showToast) {
  if (!S.currentImage || !S.annotator) return true;
  if (!S.annotator.dirty) { if (showToast) toast('没有需要保存的修改'); return true; }
  try {
    const boxes = S.annotator.getBoxes();
    const before = S.currentImage.status;
    const img = await API.put(`/api/images/${S.currentImage.id}/annotations`, { boxes });
    S.currentImage = img;
    S.annotator.markSaved();
    // 同步缩略图状态
    const item = S.imgList.items.find((i) => i.id === img.id);
    if (item) { item.status = img.status; item.box_count = img.annotations.length; }
    renderThumbs();
    renderBoxList(S.annotator.selected);
    // 当前筛选与新状态不匹配时（如"未标注"里标完一张）：从列表移除并自动跳到下一张
    const f = S.imgList.filter;
    const mismatched = f.status !== 'all' && f.status !== img.status;
    if (mismatched) {
      S.imgList.items = S.imgList.items.filter((i) => i.id !== img.id);
      S.imgList.total = Math.max(0, S.imgList.total - 1);
      renderThumbs();
    }
    // 标注进度联动（状态从未标注 → 已标注时 +1）
    if (before !== img.status && S.stats) {
      S.stats.labeled_count = Math.max(0, (S.stats.labeled_count || 0) + (img.status === 'labeled' ? 1 : -1));
      const pct = S.stats.image_count ? Math.round((S.stats.labeled_count / S.stats.image_count) * 100) : 0;
      const barEl = $('#label-progress');
      const cntEl = $('#img-count');
      if (barEl) barEl.style.width = `${pct}%`;
      if (cntEl) cntEl.textContent = `${S.stats.labeled_count}/${S.stats.image_count}`;
      renderHeader();
      renderStatusSeg();
    }
    if (showToast) toast(`已保存 ${boxes.length} 个标注框`, 'ok');
    if (mismatched && S.imgList.filter.status === 'unlabeled') {
      // 在「未标注」里标完：直接进入下一张，形成连续工作流
      await goNextUnlabeled();
    } else if (mismatched) {
      // 在「已标注」里把框删空了：仅从当前列表移除，不打断当前图片
      toast('该图已无标注框，已移出「已标注」列表');
    }
    return true;
  } catch (e) {
    toast(e.message, 'err');
    return false;
  }
}

function bindAnnotateKeys() {
  const handler = (e) => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (['input', 'textarea', 'select'].includes(tag)) return;
    if (S.view !== 'annotate') return;

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      e.preventDefault(); saveAnnotations(true); return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault(); S.annotator?.undo(); return;
    }
    if (e.key === 'Delete' || e.key === 'Backspace') {
      e.preventDefault(); S.annotator?.deleteSelected(); return;
    }
    if (e.key === 'Escape') { if (S.annotator) { S.annotator.selected = -1; S.annotator.draw(); renderBoxList(-1); } return; }
    if (e.key === 'ArrowLeft') { e.preventDefault(); navImage(-1); return; }
    if (e.key === 'ArrowRight') { e.preventDefault(); navImage(1); return; }
    if (e.key.toLowerCase() === 'u') { e.preventDefault(); goNextUnlabeled(); return; }
    if (/^[1-9]$/.test(e.key)) {
      const c = S.classes[Number(e.key) - 1];
      if (c) { S.annotator.setActiveClass(c.id); renderClassList(); }
    }
  };
  // 只注册一次
  if (!window.__annoKeysBound) { window.addEventListener('keydown', handler); window.__annoKeysBound = true; }
}

function keyHelpDialog() {
  const rows = [
    ['画框', '在图片空白处拖拽'],
    ['选中 / 移动框', '点击框选中，框内拖动移动'],
    ['缩放框', '拖动 8 个手柄'],
    ['切换类别', '数字键 1 – 9（已选中框会一起改类）'],
    ['删除选中框', 'Delete / Backspace'],
    ['撤销', 'Ctrl + Z'],
    ['保存', 'Ctrl + S'],
    ['上一张 / 下一张', '← / →'],
    ['跳到下一张未标注', 'U（"未标注"里保存后会自动跳）'],
    ['画布缩放', '滚轮（以光标为锚点）'],
    ['平移画布', '空格 + 拖动 / 中键拖动'],
    ['取消选中', 'Esc'],
  ];
  modal({
    title: '标注快捷键',
    okText: '知道了',
    cancelText: '',
    content: h('table', {}, [
      h('thead', {}, [h('tr', {}, [h('th', { text: '操作' }), h('th', { text: '按键 / 手势' })])]),
      h('tbody', {}, rows.map(([a, b]) => h('tr', {}, [
        h('td', { text: a }),
        h('td', { class: 'small muted', text: b }),
      ]))),
    ]),
  });
}

async function confirmDiscard() {
  return confirmDialog('有未保存的标注', '当前图片的标注还没保存，切换将丢失修改。确定继续？', true);
}

/* ================================================================ 划分 */
async function renderSplit(view) {
  let counts = {};
  try { counts = await API.get(`/api/datasets/${S.dataset.id}/split`); } catch (_) { counts = {}; }

  const total = (counts.train || 0) + (counts.val || 0) + (counts.test || 0) + (counts.unassigned || 0);
  const mk = (key, label, val) => {
    const input = h('input', { type: 'number', min: 0, max: 1, step: 0.05, value: val, 'data-ratio': key });
    return h('div', { class: 'field' }, [h('label', { text: label }), input]);
  };
  const seed = h('input', { type: 'number', value: 42, min: 0 });
  const clearExisting = h('input', { type: 'checkbox' });

  const presetRow = h('div', { class: 'row' }, [
    h('span', { class: 'small muted', text: '常用比例：' }),
    ...[['7 / 2 / 1', [0.7, 0.2, 0.1]], ['8 / 1 / 1', [0.8, 0.1, 0.1]], ['9 / 1 / 0', [0.9, 0.1, 0]]].map(([label, r]) => h('button', {
      class: 'btn sm', text: label,
      onclick: () => {
        const inputs = $$('[data-ratio]');
        inputs.forEach((inp, i) => { inp.value = r[i]; });
      },
    })),
  ]);

  view.append(
    h('div', { class: 'card' }, [
      h('h3', { text: '数据集划分' }),
      h('div', { class: 'hint', text: '按比例随机分配到 train / val / test，固定 seed 可复现。训练前必须先完成划分。' }),
      h('div', { class: 'grid c3' }, [mk('train', 'train 比例', 0.7), mk('val', 'val 比例', 0.2), mk('test', 'test 比例', 0.1)]),
      h('div', { class: 'grid c3 mt12' }, [
        h('div', { class: 'field' }, [h('label', { text: '随机种子 seed' }), seed]),
        h('div', { class: 'field' }, [h('label', { text: '重新划分' }), h('label', { class: 'check', style: { height: '33px' } }, [clearExisting, '清空已有分配，全部重排'])]),
      ]),
      presetRow,
      h('div', { class: 'row mt12' }, [
        h('button', {
          class: 'btn primary', text: '执行划分',
          onclick: async (e) => {
            const r = {};
            $$('[data-ratio]').forEach((inp) => { r[inp.dataset.ratio] = Number(inp.value); });
            const sum = r.train + r.val + r.test;
            if (Math.abs(sum - 1) > 1e-6) { toast(`比例之和必须为 1，当前 ${sum.toFixed(2)}`, 'err'); return; }
            e.target.disabled = true;
            try {
              const res = await API.post(`/api/datasets/${S.dataset.id}/split`, {
                train: r.train, val: r.val, test: r.test,
                seed: Number(seed.value) || 0, clear_existing: clearExisting.checked,
              });
              toast(`${res.message}：train ${res.counts.train} / val ${res.counts.val} / test ${res.counts.test}`, 'ok');
              await reloadDatasetMeta();
              renderView();
            } catch (err) { toast(err.message, 'err'); } finally { e.target.disabled = false; }
          },
        }),
      ]),
    ]),
    h('div', { class: 'card' }, [
      h('h3', { text: '当前分布' }),
      h('div', { class: 'grid c4 mt12' }, [
        statCard('train', counts.train ?? 0, total ? fmt.pct((counts.train || 0) / total) : ''),
        statCard('val', counts.val ?? 0, total ? fmt.pct((counts.val || 0) / total) : ''),
        statCard('test', counts.test ?? 0, total ? fmt.pct((counts.test || 0) / total) : ''),
        statCard('未分配', counts.unassigned ?? 0, ''),
      ]),
      splitBar(counts, total),
    ]),
    h('div', { class: 'card' }, [
      h('div', { class: 'row between' }, [
        h('div', {}, [h('h3', { text: 'data.yaml 预览' }), h('div', { class: 'hint', text: '训练时 ultralytics 实际读取的配置文件，类别索引即此处的 names 顺序。' })]),
        h('button', {
          class: 'btn sm', text: '刷新',
          onclick: async (e) => {
            e.target.disabled = true;
            try {
              const r = await API.get(`/api/datasets/${S.dataset.id}/yaml`);
              $('#yaml-box').textContent = r.content;
              toast(`已生成：${JSON.stringify(r.counts)}`, 'ok');
            } catch (err) { toast(err.message, 'err'); } finally { e.target.disabled = false; }
          },
        }),
      ]),
      h('pre', { id: 'yaml-box', class: 'log', style: { height: '200px', marginTop: '10px' }, text: '点击「刷新」生成/查看 data.yaml' }),
    ]),
  );

  // 自动预取一次 data.yaml（未划分时会失败，保持占位提示即可）
  try {
    const r = await API.get(`/api/datasets/${S.dataset.id}/yaml`);
    const box = $('#yaml-box');
    if (box) box.textContent = r.content;
  } catch (_) { /* 忽略 */ }
}

function splitBar(counts, total) {
  const parts = [['train', '#2f6fed'], ['val', '#12a150'], ['test', '#b3690a'], ['unassigned', '#c3cad6']];
  const bar = h('div', { style: { display: 'flex', height: '10px', borderRadius: '999px', overflow: 'hidden', marginTop: '14px', background: '#eef1f6' } });
  parts.forEach(([k, color]) => {
    const n = counts[k] || 0;
    if (!n || !total) return;
    bar.append(h('i', { style: { width: `${(n / total) * 100}%`, background: color }, title: `${k}: ${n}` }));
  });
  const legend = h('div', { class: 'legend' }, parts.map(([k, color]) => h('span', {}, [
    h('i', { style: { background: color } }), `${k} ${counts[k] || 0}`,
  ])));
  return h('div', {}, [bar, legend]);
}

/* ================================================================ 训练 */
const COMPAT_TEXT = {
  'same-dataset': ['info', '与当前数据集同源：可直接接着训练。建议 lr0 降到 0.001~0.005、epochs 20~50，避免把已收敛的权重打散。'],
  identical: ['ok', '类别与顺序完全一致：这是最稳的微调起点，收敛速度远快于冷启动。'],
  'same-count': ['warn', '类别数相同但名称/顺序不同：请确认索引含义一致，否则会把 A 类学成 B 类。'],
  different: ['warn', '类别数或名称与当前数据集不一致：分类头会被重建，只有骨干权重可迁移，效果接近在 COCO 权重上微调。'],
  unknown: ['line', '目标数据集还没有类别，先添加类别再训练。'],
};

function renderBaseHint(bases, ref, el) {
  if (!el) return;
  el.className = 'tip';
  el.textContent = '';
  const trained = (bases.trained || []).find((x) => x.ref === ref);
  if (trained) {
    const [kind, text] = COMPAT_TEXT[trained.compat] || COMPAT_TEXT.unknown;
    el.className = `base-hint ${kind}`;
    el.append(
      h('b', { text: `来自 #${trained.job_id}「${trained.name}」` }),
      h('span', { text: ` · ${trained.dataset_name} · ${trained.nc} 类 · mAP50-95 ${trained.best_map != null ? Number(trained.best_map).toFixed(3) : '-'}` }),
      h('div', { style: { marginTop: '3px' }, text }),
    );
    return;
  }
  if ((bases.local || []).some((x) => x.ref === ref)) {
    el.append(h('b', { text: '本地权重' }), h('span', { text: '：自定义或手工下载的 .pt，按当前数据集类别重建分类头。' }));
    return;
  }
  if (/[.]ya?ml$/i.test(ref)) {
    el.append(h('b', { text: '冷启动' }), h('span', { text: '：随机初始化，完全离线可用，但需要更多 epoch 才能收敛。' }));
    return;
  }
  el.append(h('b', { text: ref }), h('span', { text: '：COCO 80 类预训练，会用当前数据集的类别重建检测头。' }));
}


async function renderTrain(view) {
  const dp = S.info?.default_train_params || {};
  const models = S.info?.models || ['yolo11n.pt'];
  const dev = S.info?.device || {};
  const steps = readinessSteps();
  const ready = steps.slice(0, 4).every((s) => s.done);
  const blockedStep = steps.slice(0, 4).find((s) => !s.done);
  const health = await loadHealth();
  const urgent = (health?.issues || []).filter((i) => i.severity !== 'info');
  const rec = health?.recommendations || {};

  const healthBanner = health ? h('div', { class: `banner ${health.level === 'poor' ? 'danger' : health.level === 'fair' ? 'warn' : 'ok'} mb12` }, [
    h('div', { class: 'grow' }, [
      h('div', { class: 'bn-title' }, [`数据体检 ${health.score} 分 · `, h('span', { text: health.level === 'good' ? '可用' : health.level === 'fair' ? '需关注' : '不建议直接训练' })],
        h('span', { class: 'muted', text: urgent.length ? ` · ${urgent.length} 项待处理` : ' · 无阻塞问题' })),
      h('div', { class: 'bn-body' }, [
        urgent.length
          ? urgent.map((i) => i.title).slice(0, 3).join('；')
          : `推荐 imgsz ${rec.imgsz} · epochs ${rec.epochs} · mosaic ${rec.mosaic} · lr0 ${rec.lr0}`,
      ]),
    ]),
    h('button', { class: 'btn sm', text: '应用推荐参数', onclick: () => applyRecommendations(rec) }),
  ]) : null;

  // tip 允许是字符串，也允许直接传已构建的节点（如动态的初始权重提示）
  const field = (label, input, tip) => h('div', { class: 'field' }, [
    h('label', { text: label }),
    input,
    tip ? (typeof tip === 'string' ? h('div', { class: 'tip', text: tip }) : tip) : null,
  ]);
  const num = (k, val, min, max, step = 1) => h('input', { type: 'number', 'data-k': k, value: val, min, max, step });

  // 可作为初始权重的模型（官方预训练 / 本地 weights / 平台已训练）
  let bases = S.trainBases;
  if (!bases || bases.datasetId !== S.dataset.id) {
    try {
      bases = await API.get(`/api/datasets/${S.dataset.id}/train/bases`);
      bases.datasetId = S.dataset.id;
      S.trainBases = bases;
    } catch (_) {
      bases = { official: models.map((m) => ({ ref: m, label: m })), local: [], trained: [] };
    }
  }
  const baseHint = h('div', { class: 'tip', id: 'base-hint' });

  const officialPt = (bases.official || []).filter((x) => /[.]pt$/i.test(x.ref));
  const officialYaml = (bases.official || []).filter((x) => !/[.]pt$/i.test(x.ref));
  const trainedItems = (bases.trained || []).map((x) => [
    x.ref,
    `#${x.job_id} ${x.name}${x.best_map != null ? ` · mAP ${Number(x.best_map).toFixed(3)}` : ''} · ${x.nc} 类`,
  ]);

  const defaultModel = S.trainModel || dp.model || models[0];
  const modelSel = groupedSelect(
    [
      { label: '官方预训练（首次自动下载）', items: officialPt.map((x) => [x.ref, x.ref]) },
      { label: '冷启动结构（离线，随机初始化）', items: officialYaml.map((x) => [x.ref, x.ref]) },
      { label: '本地权重 weights/', items: (bases.local || []).map((x) => [x.ref, `${x.label} · ${x.size_mb}MB`]) },
      { label: '平台已训练模型（继续训练 / 微调）', items: trainedItems },
    ],
    defaultModel,
    (v) => { S.trainModel = v; renderBaseHint(bases, v, baseHint); },
  );
  modelSel.dataset.k = 'model';
  S.trainModel = defaultModel;
  renderBaseHint(bases, defaultModel, baseHint);
  const modelField = field('基础模型（初始权重）', modelSel, '官方预训练 / 本地 weights / 平台已训练模型，均可作为起点');
  modelField.style.gridColumn = 'span 2';

  const deviceSel = selectInput({
    options: [
      ['auto', `自动（${dev.cuda_available ? 'GPU' : 'CPU'}）`],
      ['0', 'GPU 0'],
      ['cpu', 'CPU'],
    ],
    value: dp.device || 'auto',
  });
  deviceSel.dataset.k = 'device';

  const optSel = selectInput({
    options: [['auto', 'auto'], ['SGD', 'SGD'], ['AdamW', 'AdamW']],
    value: dp.optimizer || 'auto',
  });
  optSel.dataset.k = 'optimizer';

  const advBtn = h('button', { class: 'btn sm ghost', text: '数据增强参数 ▾' });

  const augGrid = h('div', { class: 'grid c3' }, [
    field('mosaic', num('mosaic', dp.mosaic, 0, 1, 0.1)),
    field('degrees', num('degrees', dp.degrees, 0, 180, 1)),
    field('translate', num('translate', dp.translate, 0, 1, 0.05)),
    field('scale', num('scale', dp.scale, 0, 1, 0.05)),
    field('fliplr', num('fliplr', dp.fliplr, 0, 1, 0.1)),
    field('flipud', num('flipud', dp.flipud, 0, 1, 0.1)),
  ]);

  const startBtn = h('button', {
    class: 'btn primary',
    text: ready ? '开始训练' : '请先完成前置步骤',
    disabled: !ready,
    onclick: async (e) => {
      const params = collectTrainParams();
      e.target.disabled = true;
      try {
        const job = await API.post('/api/jobs', { dataset_id: S.dataset.id, params });
        toast(`任务已创建：#${job.id}`, 'ok');
        S.jobId = job.id;
        S.jobDetailTab = 'log';
        S.trainBases = null;   // 新任务可能成为后续训练的初始权重，清缓存
        await refreshJobList();
        renderView();
      } catch (err) {
        toast(err.message, 'err');
      } finally {
        e.target.disabled = !ready;
      }
    },
  });

  const form = h('div', { class: 'card' }, [
    h('div', { class: 'card-head' }, [
      h('div', { class: 'grow' }, [
        h('div', { class: 'card-title' }, [
          '训练配置',
          dev.cuda_available ? h('span', { class: 'badge ok', text: `GPU ${dev.gpu}` }) : h('span', { class: 'badge', text: 'CPU 训练' }),
        ]),
        h('div', { class: 'card-sub', text: '参数随任务存档，可在任务详情里复查；训练前会自动按最新标注重建 yolo/ 与 data.yaml。' }),
      ]),
    ]),
    healthBanner,
    h('div', { class: 'section-label', text: '基础' }),
    h('div', { class: 'grid c3' }, [
      modelField,
      field('设备', deviceSel, dev.cuda_available ? 'sm_89 · 8GB' : '未检测到可用 GPU'),
      field('epochs', num('epochs', dp.epochs, 1, 1000), '小数据集建议 100+'),
      field('imgsz', num('imgsz', dp.imgsz, 64, 2048, 32), '训练分辨率'),
      field('batch', num('batch', dp.batch, 1, 512), '显存不足就调小'),
      field('optimizer', optSel, 'auto 会自动选'),
    ]),
    h('div', { class: 'mt8' }, [baseHint]),
    h('div', { class: 'section-label', text: '优化' }),
    h('div', { class: 'grid c3' }, [
      field('lr0', num('lr0', dp.lr0, 0.0001, 1, 0.001), '初始学习率'),
      field('patience', num('patience', dp.patience, 0, 1000), '多少轮无提升则早停'),
      field('seed', num('seed', dp.seed, 0, 2147483647), '复现用'),
    ]),
    h('div', { class: 'row between mt12' }, [
      advBtn,
      h('div', { class: 'row' }, [
        h('label', { class: 'check' }, [h('input', { type: 'checkbox', 'data-k': 'amp', checked: dp.amp }), 'AMP 混合精度']),
        h('label', { class: 'check' }, [h('input', { type: 'checkbox', 'data-k': 'cache', checked: dp.cache }), 'cache 缓存']),
      ]),
    ]),
    h('div', { class: 'hidden mt12', id: 'aug-box' }, [
      augGrid,
      h('div', { class: 'banner info', style: { marginTop: '12px' } }, [
        h('div', {}, [
          h('div', { class: 'bn-title', text: '小数据集提示' }),
          h('div', { class: 'bn-body', text: '样本 < 100 张时建议 mosaic=0、scale=0.4，并至少训练 100 epoch；冷启动配 mosaic=1 往往几十轮都学不动。' }),
        ]),
      ]),
    ]),
    h('div', { class: 'divider' }),
    h('div', { class: 'row between' }, [
      ready
        ? h('span', { class: 'small muted', text: `将使用 train ${S.stats?.splits?.train || 0} / val ${S.stats?.splits?.val || 0} 张图片` })
        : h('span', { class: 'small', style: { color: 'var(--warn)' }, text: `尚未完成：${blockedStep?.name || '前置步骤'}` }),
      h('div', { class: 'row' }, [
        blockedStep ? h('button', { class: 'btn sm', text: `去${blockedStep.name} →`, onclick: () => switchView(blockedStep.view) }) : null,
        startBtn,
      ]),
    ]),
  ]);

  const listBox = h('div', { id: 'job-list', class: 'card', style: { padding: '0', overflow: 'hidden' } });
  view.append(h('div', { class: 'grid', style: { gridTemplateColumns: '1.25fr 1fr', alignItems: 'start' } }, [form, listBox]));

  advBtn.onclick = () => {
    const box = $('#aug-box');
    const open = box.classList.toggle('hidden');
    advBtn.textContent = open ? '数据增强参数 ▾' : '数据增强参数 ▴';
  };

  const detailHost = h('div', { id: 'job-detail-host' });
  view.append(detailHost);

  if (S.pendingRec) {
    const r = S.pendingRec;
    S.pendingRec = null;
    applyRecommendations(r);
  }

  await refreshJobList();
  if (S.jobId) await renderJobDetail();
}

function collectTrainParams() {
  const params = {};
  $$('[data-k]').forEach((el) => {
    const k = el.dataset.k;
    if (el.type === 'checkbox') params[k] = el.checked;
    else if (el.type === 'number' || el.type === 'range') {
      const v = Number(el.value);
      if (!Number.isNaN(v)) params[k] = v;
    } else if (el.value !== '') params[k] = el.value;
  });
  return params;
}

const JOB_STATUS = {
  running: ['accent', '训练中'],
  succeeded: ['ok', '已完成'],
  failed: ['danger', '失败'],
  cancelled: ['warn', '已取消'],
  pending: ['line', '排队中'],
};

function jobMeta(job) {
  const model = String(job.model || '').split(/[\\/]/).pop();
  const base = job.params?.base_job ? `（初始权重 ← #${job.params.base_job}）` : '';
  return `${model}${base} · ${job.current_epoch || 0}/${job.total_epochs} epoch · ${job.params?.imgsz}px · batch ${job.params?.batch}`;
}

async function fetchJobs() {
  try { return (await API.get(`/api/jobs?dataset_id=${S.dataset.id}`)).items || []; }
  catch (_) { return []; }
}

function jobsSig(jobs) {
  return jobs.map((j) => `${j.id}:${j.status}`).join('|');
}

function renderJobList(jobs) {
  const box = $('#job-list');
  if (!box) return;
  clear(box);
  box.append(h('div', { class: 'row between', style: { padding: '12px 14px', borderBottom: '1px solid var(--line)' } }, [
    h('div', { class: 'row' }, [
      h('span', { class: 'card-title', text: '训练任务' }),
      h('span', { class: 'badge', text: String(jobs.length) }),
    ]),
    h('button', { class: 'btn sm ghost', text: '刷新', onclick: () => refreshJobList() }),
  ]));

  if (!jobs.length) {
    box.append(h('div', { class: 'empty' }, [
      h('div', { class: 'empty-icon', text: '⇢' }),
      h('b', { text: '还没有训练任务' }),
      h('div', { text: '左侧配置好参数后点「开始训练」，任务会出现在这里。' }),
    ]));
    return;
  }

  jobs.forEach((j) => {
    const [cls, label] = JOB_STATUS[j.status] || ['line', j.status];
    box.append(h('div', {
      class: `job-card s-${j.status} ${S.jobId === j.id ? 'active' : ''}`,
      'data-id': String(j.id),
      onclick: () => { S.jobId = j.id; S.jobDetailTab = 'log'; refreshJobList(); renderJobDetail(); },
    }, [
      h('div', { class: 'top' }, [
        h('span', { class: 'mono', style: { color: 'var(--ink-4)' }, text: `#${j.id}` }),
        h('span', { class: 'nm', text: j.name }),
        h('span', { class: 'spacer' }),
        h('span', { class: `badge ${cls}` }, [
          j.status === 'running' ? h('span', { class: 'bdot' }) : null,
          label,
        ]),
      ]),
      h('div', { class: 'meta' }, [
        h('span', { text: String(j.model || '').split(/[\\/]/).pop() }),
        h('span', {}, [h('b', { text: `${j.current_epoch || 0}/${j.total_epochs}` }), ' epoch']),
        j.best_map != null ? h('span', {}, ['mAP ', h('b', { text: Number(j.best_map).toFixed(3) })]) : null,
        j.params?.base_job ? h('span', { class: 'from-base', text: `← #${j.params.base_job}` }) : null,
        h('span', { text: fmt.shortTime(j.created_at) }),
      ]),
      j.status === 'running'
        ? h('div', { class: 'progress', style: { marginTop: '9px' } }, [
            h('i', { style: { width: `${Math.round((j.progress || 0) * 100)}%` } }),
          ])
        : null,
    ]));
  });
}

async function refreshJobList() {
  const jobs = await fetchJobs();
  S.jobs = jobs;
  S.jobSig = jobsSig(jobs);
  renderJobList(jobs);
}

/** 只更新已有卡片上的进度，不重建列表（避免闪烁） */
async function tickJobList() {
  const jobs = await fetchJobs();
  S.jobs = jobs;
  if (jobsSig(jobs) !== S.jobSig) {
    S.jobSig = jobsSig(jobs);
    renderJobList(jobs);
    return;
  }
  jobs.forEach((j) => {
    const bar = document.querySelector(`.job-card[data-id="${j.id}"] .progress > i`);
    if (bar) bar.style.width = `${Math.round((j.progress || 0) * 100)}%`;
  });
}

function jobErrorBanner(job) {
  if (!job.error) return null;
  const isWeights = /Download failure|权重/i.test(job.error);
  return h('div', { class: `banner ${isWeights ? 'warn' : 'danger'} mb12` }, [
    h('div', { class: 'grow' }, [
      h('div', { class: 'bn-title', text: isWeights ? '缺少预训练权重（不是代码问题）' : '任务未成功' }),
      h('div', { class: 'bn-body' }, [
        isWeights
          ? '把 yolo11n.pt 放进 weights/ 目录即可（有网机器下好再拷过来），或运行 python fetch_weights.py，然后点「重新训练」；无外网时改用 yolo11n.yaml 从零训练。'
          : job.error.split('\n').slice(0, 2).join(' '),
      ]),
    ]),
    isWeights ? h('button', { class: 'btn sm', text: '重新训练', onclick: () => relaunch(job.id) }) : null,
  ]);
}

function renderJobActions(job) {
  const box = $('#job-actions');
  if (!box) return;
  if (box.dataset.status === job.status) return;   // 状态没变就不重建按钮
  box.dataset.status = job.status;
  clear(box);
  const btns = [
    job.has_model
      ? h('button', {
          class: 'btn sm', text: '以此继续训练',
          title: '把这个任务的 best.pt 作为初始权重，新建一个微调任务',
          onclick: () => {
            S.trainModel = `job:${job.id}`;
            S.trainBases = null;
            toast(`已选 #${job.id} 作为初始权重，请在训练配置里调整 epochs 后开始训练`, 'ok');
            switchView('train');
          },
        })
      : null,
    job.has_model ? h('button', { class: 'btn sm ghost', text: '下载 best.pt', onclick: () => window.open(job.download_url, '_blank') }) : null,
    job.status === 'running' || job.status === 'pending'
      ? h('button', { class: 'btn sm danger', text: '取消', onclick: () => cancelJob(job.id) })
      : h('button', { class: 'btn sm', text: '重新训练', onclick: () => relaunch(job.id) }),
    h('button', { class: 'btn sm ghost', text: '删除', onclick: () => removeJob(job.id) }),
    h('button', {
      class: 'btn sm ghost', text: '收起',
      onclick: () => { S.jobId = null; stopPolling(); renderJobDetail(); refreshJobList(); },
    }),
  ].filter(Boolean);
  box.append(...btns);
}

async function renderJobDetail() {
  const host = $('#job-detail-host');
  if (!host) return;
  clear(host);
  if (!S.jobId) return;

  // 切换任务/标签页时重置日志增量游标
  S.logOffset = null;
  S.logFollow = true;
  S.metricsEpoch = -1;

  let job;
  try { job = await API.get(`/api/jobs/${S.jobId}`); }
  catch (e) { host.append(h('div', { class: 'card', text: e.message })); return; }
  S.lastJob = job;

  const tabs = [['log', '日志'], ['metrics', '指标曲线'], ['predict', '结果预览']];
  const tabBar = h('div', { class: 'tabs', style: { padding: '0', borderBottom: '1px solid var(--line)', marginBottom: '14px', top: '0' } },
    tabs.map(([k, l]) => h('button', {
      class: `tab ${S.jobDetailTab === k ? 'active' : ''}`,
      text: l,
      onclick: () => { S.jobDetailTab = k; renderJobDetail(); },
    })));

  const [cls, label] = JOB_STATUS[job.status] || ['line', job.status];
  const body = h('div');

  host.append(h('div', { class: 'card mt16' }, [
    h('div', { class: 'row between', style: { marginBottom: '10px' } }, [
      h('div', { class: 'row' }, [
        h('span', { class: 'badge accent', text: `#${job.id}` }),
        h('h3', { text: job.name }),
        h('span', { class: `badge ${cls}`, id: 'job-status', text: label }),
        h('span', { class: 'small muted', id: 'job-meta', text: jobMeta(job) }),
      ]),
      h('div', { class: 'row', id: 'job-actions' }),
    ]),
    h('div', { class: `progress mb12 ${job.status === 'succeeded' ? 'ok' : job.status === 'failed' ? 'danger' : ''}`, id: 'job-progress' }, [
      h('i', { id: 'job-progress-bar', style: { width: `${Math.round((job.progress || 0) * 100)}%` } }),
    ]),
    jobErrorBanner(job),
    tabBar,
    body,
  ]));

  renderJobActions(job);

  if (S.jobDetailTab === 'log') renderJobLogPanel(body, job);
  else if (S.jobDetailTab === 'metrics') {
    S.metricsEpoch = job.current_epoch;
    body.append(h('div', { id: 'metric-host' }));
    await renderJobMetrics($('#metric-host'), job);
  } else {
    await renderJobPredict(body, job);
  }

  if (job.status === 'running' || job.status === 'pending') startPolling(tickJobDetail, 2000);
  else stopPolling();
}

/* ---------------- 日志面板：只 append 增量，不重建 DOM ---------------- */
function renderJobLogPanel(body, job) {
  const followBtn = h('button', { class: 'btn sm ghost', id: 'log-follow', text: '跟随最新 ✓' });
  const statusEl = h('span', { class: 'small muted', id: 'log-status', text: job.status === 'running' ? '实时输出中…' : '已结束' });
  const pre = h('pre', { class: 'log', id: 'job-log', text: '' });

  const setFollow = (on) => {
    S.logFollow = on;
    followBtn.textContent = on ? '跟随最新 ✓' : '跟随最新 ✗';
    followBtn.classList.toggle('primary', !on);
    if (on) pre.scrollTop = pre.scrollHeight;
  };

  followBtn.onclick = () => setFollow(!S.logFollow);

  pre.addEventListener('scroll', () => {
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 24;
    if (atBottom !== S.logFollow) setFollow(atBottom);
  });

  const download = () => {
    const blob = new Blob([pre.textContent || ''], { type: 'text/plain;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `job-${job.id}.log`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  body.append(
    h('div', { class: 'row between mb8' }, [
      h('div', { class: 'row' }, [statusEl]),
      h('div', { class: 'row' }, [
        followBtn,
        h('button', { class: 'btn sm ghost', text: '清屏', onclick: () => { pre.textContent = ''; S.logOffset = null; } }),
        h('button', { class: 'btn sm ghost', text: '复制', onclick: () => copyText(pre.textContent || '') }),
        h('button', { class: 'btn sm ghost', text: '下载', onclick: download }),
      ]),
    ]),
    pre,
  );

  appendJobLog(job, true);
}

async function appendJobLog(job, reset = false) {
  const pre = $('#job-log');
  if (!pre) return;
  try {
    const qs = new URLSearchParams({ max_bytes: '65536' });
    if (!reset && S.logOffset != null) qs.set('offset', String(S.logOffset));
    const r = await API.get(`/api/jobs/${job.id}/log?${qs.toString()}`);

    if (reset || r.truncated) pre.textContent = '';
    if (r.content) {
      // 1) 去 ANSI 转义；2) Windows 的 \r\n 先归一为 \n（否则会多出一半空行）；
      // 3) 残留的单独 \r（tqdm 进度覆盖）转成换行；4) 折叠 3+ 连续空行
      const text = String(r.content)
        .replace(/\x1b\[[0-9;?]*[A-Za-z]/g, '')
        .replace(/\r\n/g, '\n')
        .replace(/\r/g, '\n')
        .replace(/\n{3,}/g, '\n\n');
      pre.appendChild(document.createTextNode(text));
      if (pre.textContent.length > 300000) pre.textContent = pre.textContent.slice(-200000);
    }
    S.logOffset = r.offset;

    // 跟随最新：布局未完成时 scrollHeight 可能偏小，补一帧再滚一次
    const stick = () => { if (S.logFollow) pre.scrollTop = pre.scrollHeight; };
    stick();
    requestAnimationFrame(stick);

    const st = $('#log-status');
    if (st) {
      st.textContent = job.status === 'running'
        ? `实时输出中 · 已 ${fmt.bytes(r.size || 0)}`
        : `已结束 · 共 ${fmt.bytes(r.size || 0)}`;
    }
  } catch (e) {
    const st = $('#log-status');
    if (st) st.textContent = `日志读取失败：${e.message}`;
  }
}

/** 轮询：只动状态徽标/进度/日志增量，不重建页面 */
async function tickJobDetail() {
  if (!S.jobId) return;
  let job;
  try { job = await API.get(`/api/jobs/${S.jobId}`); } catch (_) { return; }
  if (!job || job.id !== S.jobId) return;
  S.lastJob = job;

  const badge = $('#job-status');
  if (badge) {
    const [cls, label] = JOB_STATUS[job.status] || ['line', job.status];
    badge.className = `badge ${cls}`;
    badge.textContent = label;
  }
  const meta = $('#job-meta');
  if (meta) meta.textContent = jobMeta(job);
  const bar = $('#job-progress-bar');
  if (bar) bar.style.width = `${Math.round((job.progress || 0) * 100)}%`;
  const prog = $('#job-progress');
  if (prog) {
    prog.className = `progress mb12 ${job.status === 'succeeded' ? 'ok' : job.status === 'failed' ? 'danger' : ''}`;
  }
  renderJobActions(job);

  if (S.jobDetailTab === 'log') await appendJobLog(job);
  else if (S.jobDetailTab === 'metrics' && job.current_epoch !== S.metricsEpoch) {
    S.metricsEpoch = job.current_epoch;
    const host = $('#metric-host');
    if (host) { clear(host); await renderJobMetrics(host, job); }
  }

  if (job.status !== 'running' && job.status !== 'pending') {
    stopPolling();
    await refreshJobList();
    if (S.jobDetailTab === 'log') await appendJobLog(job);
  } else {
    await tickJobList();
  }
}

async function renderJobMetrics(body, job) {
  const box = h('div', { text: '加载指标…' });
  body.append(box);
  let m;
  try { m = await API.get(`/api/jobs/${job.id}/metrics`); } catch (e) { box.textContent = e.message; return; }
  clear(box);
  if (!m.available) {
    box.append(h('div', { class: 'empty small', text: m.reason || '暂无指标' }));
    return;
  }

  const c = m.curves || {};
  const mkChart = (title, series, height = 200) => {
    const canvas = h('canvas');
    const wrap = h('div', { class: 'chart-box', style: { height: `${height}px` } }, [canvas]);
    requestAnimationFrame(() => Chart.draw(canvas, series, { height, dots: series[0]?.data?.length <= 20, xLabels: m.epochs.map(String) }));
    const legend = h('div', { class: 'legend' }, series.map((s) => h('span', {}, [h('i', { style: { background: s.color } }), s.name])));
    return h('div', { class: 'card' }, [h('h3', { text: title, style: { fontSize: '13px', marginBottom: '8px' } }), wrap, legend]);
  };

  const lossSeries = [
    c.train_box_loss ? { name: 'train/box_loss', color: '#2f6fed', data: c.train_box_loss } : null,
    c.train_cls_loss ? { name: 'train/cls_loss', color: '#7b5cf0', data: c.train_cls_loss } : null,
    c.train_dfl_loss ? { name: 'train/dfl_loss', color: '#12a594', data: c.train_dfl_loss } : null,
  ].filter(Boolean);
  const metricSeries = [
    c.mAP50 ? { name: 'mAP50', color: '#12a150', data: c.mAP50 } : null,
    c.mAP50_95 ? { name: 'mAP50-95', color: '#2f6fed', data: c.mAP50_95 } : null,
    c.precision ? { name: 'precision', color: '#b3690a', data: c.precision } : null,
    c.recall ? { name: 'recall', color: '#d93843', data: c.recall } : null,
  ].filter(Boolean);

  box.append(
    h('div', { class: 'grid c2' }, [
      lossSeries.length ? mkChart('训练损失', lossSeries) : h('div', { class: 'card small muted', text: '无损失曲线' }),
      metricSeries.length ? mkChart('验证指标', metricSeries) : h('div', { class: 'card small muted', text: '无验证指标' }),
    ]),
    h('div', { class: 'card mt16' }, [
      h('h3', { text: `最后一轮指标（epoch ${m.total_epochs}）` }),
      h('div', { class: 'grid c4 mt12' }, [
        statCard('mAP50-95', (m.last['metrics/mAP50-95(B)'] ?? m.last['metrics/mAP50-95'] ?? 0).toFixed(3), ''),
        statCard('mAP50', (m.last['metrics/mAP50(B)'] ?? m.last['metrics/mAP50'] ?? 0).toFixed(3), ''),
        statCard('precision', (m.last['metrics/precision(B)'] ?? 0).toFixed(3), ''),
        statCard('recall', (m.last['metrics/recall(B)'] ?? 0).toFixed(3), ''),
      ]),
      h('div', { class: 'hint mt12', text: `最佳 mAP50-95：${m.best_mAP50_95} · 共 ${m.total_epochs} 轮 · 原始 results.csv 位于任务目录 run/ 下` }),
    ]),
  );
}

async function renderJobPredict(body, job) {
  if (!job.has_model) {
    body.append(h('div', { class: 'empty small', text: '训练尚未产出 best.pt，无法预览' }));
    return;
  }
  if (!S.imgList.items.length) {
    try {
      const res = await API.get(`/api/datasets/${S.dataset.id}/images?page=1&page_size=60`);
      S.imgList.items = res.items || [];
      S.imgList.total = res.total;
    } catch (_) { /* 忽略 */ }
  }
  const imgSel = h('select', { style: { maxWidth: '340px' } });
  S.imgList.items.forEach((it) => {
    imgSel.append(h('option', { value: String(it.id), text: it.filename }));
  });
  const confInput = h('input', { type: 'number', value: 0.25, step: 0.05, min: 0.01, max: 1, style: { width: '80px' } });
  const stage = h('div', { class: 'preview-stage' }, h('div', { class: 'small', style: { color: '#8e9aab' }, text: '选择图片后点击「运行推理」' }));
  const infoBox = h('div');

  const run = async () => {
    const imageId = Number(imgSel.value);
    if (!imageId) { toast('数据集里没有图片', 'err'); return; }
    stage.textContent = '推理中…';
    try {
      const r = await API.post(`/api/jobs/${job.id}/predict`, {
        image_id: imageId, conf: Number(confInput.value) || 0.25, iou: 0.45, imgsz: job.params?.imgsz || 640,
      });
      clear(stage);
      if (r.preview_url) {
        stage.append(h('img', {
          src: `${r.preview_url}${r.preview_url.includes('?') ? '&' : '?'}t=${Date.now()}`,
          onerror: (e) => {
            e.target.remove();
            stage.append(h('div', { class: 'small', style: { color: '#8e9aab', textAlign: 'center', padding: '24px' } }, [
              h('div', { text: '预览图加载失败' }),
              h('div', { class: 'tiny', text: '检测数值仍然有效，见右侧结果；可尝试刷新或查看结果包' }),
            ]));
          },
        }));
      } else {
        stage.append(h('div', { class: 'small', style: { color: '#8e9aab' }, text: '预览图生成失败，但检测结果如下' }));
      }
      clear(infoBox);
      infoBox.append(
        h('div', { class: 'row' }, [
          h('span', { class: 'badge accent', text: `${r.count} 个目标` }),
          h('span', { class: 'tiny muted', text: `${r.elapsed_ms} ms` }),
          r.compare ? h('span', { class: 'badge ok', text: `TP ${r.compare.tp}` }) : null,
          r.compare ? h('span', { class: 'badge danger', text: `FP ${r.compare.fp} FN ${r.compare.fn}` }) : null,
        ]),
        h('table', { class: 'mt8' }, [
          h('thead', {}, [h('tr', {}, [h('th', { text: '类别' }), h('th', { class: 'num', text: '置信度' }), h('th', { class: 'num', text: '中心' }), h('th', { class: 'num', text: '尺寸' })])]),
          h('tbody', {}, r.detections.length ? r.detections.map((d) => h('tr', {}, [
            h('td', { text: d.class_name }),
            h('td', { class: 'num', text: d.conf.toFixed(3) }),
            h('td', { class: 'num', text: `${d.xc.toFixed(3)}, ${d.yc.toFixed(3)}` }),
            h('td', { class: 'num', text: `${d.w.toFixed(3)}×${d.h.toFixed(3)}` }),
          ])) : h('tr', {}, [h('td', { colspan: 4, class: 'muted small', text: '未检测到目标' })])),
        ]),
      );
    } catch (e) { stage.textContent = e.message; }
  };

  body.append(h('div', { class: 'row mb12' }, [
    h('span', { class: 'small muted', text: '数据集图片：' }),
    imgSel,
    h('span', { class: 'small muted', text: 'conf' }),
    confInput,
    h('button', { class: 'btn sm primary', text: '运行推理', onclick: run }),
    h('span', { class: 'small muted', text: '红色框为模型预测，可与右侧统计对比人工标注' }),
  ]));
  body.append(h('div', { class: 'preview-wrap' }, [stage, infoBox]));

  // 支持 #...&auto=1 直接跑一次推理（便于分享/演示，非必需）
  if (S.autoRun) { S.autoRun = false; setTimeout(run, 250); }
}

async function cancelJob(id) {
  try { await API.post(`/api/jobs/${id}/cancel`); toast('已取消', 'ok'); await refreshJobList(); await renderJobDetail(); } catch (e) { toast(e.message, 'err'); }
}

async function relaunch(id) {
  try { await API.post(`/api/jobs/${id}/launch`); toast('已重新启动', 'ok'); await refreshJobList(); await renderJobDetail(); } catch (e) { toast(e.message, 'err'); }
}

async function removeJob(id) {
  const ok = await confirmDialog('删除任务', '将删除该任务的日志、权重与指标，不可恢复。', true);
  if (!ok) return;
  try {
    await API.del(`/api/jobs/${id}`);
    if (S.jobId === id) S.jobId = null;
    await refreshJobList(); await renderJobDetail();
    toast('已删除', 'ok');
  } catch (e) { toast(e.message, 'err'); }
}

function startPolling(fn, ms) {
  stopPolling();
  S.pollTimer = setInterval(async () => {
    try { await fn(); } catch (_) { /* 忽略轮询错误 */ }
  }, ms);
}
function stopPolling() { if (S.pollTimer) { clearInterval(S.pollTimer); S.pollTimer = null; } }

/* ================================================================ 模型推理 */
let _runBusy = false;

async function renderRun(view) {
  let models = [];
  try { models = (await API.get('/api/models')).items || []; } catch (e) { toast(e.message, 'err'); }
  S.models = models;
  clear(view);

  if (!models.length) {
    view.append(h('div', { class: 'card empty' }, [
      h('b', { text: '还没有可运行的模型' }),
      h('div', { text: '先在「训练」页完成一次成功训练，产出 best.pt 后可在这里批量运行。' }),
      h('button', { class: 'btn primary mt12', text: '去训练 →', onclick: () => switchView('train') }),
    ]));
    return;
  }

  const current = models.find((m) => m.job_id === S.modelJobId) || models[0];
  S.modelJobId = current.job_id;

  const modelCard = h('div', { class: 'card' }, [
    h('div', { class: 'row between' }, [
      h('div', {}, [
        h('h3', { text: '运行哪个模型' }),
        h('div', { class: 'hint', text: '这里列出所有训练成功且权重仍在的模型；切换后即可用它跑数据。' }),
      ]),
      h('button', { class: 'btn sm ghost', text: '刷新列表', onclick: () => renderView() }),
    ]),
    h('div', { class: 'row' }, [
      selectInput({
        options: models.map((m) => [
          String(m.job_id),
          `#${m.job_id} · ${m.name} · ${m.dataset_name} · mAP50-95 ${m.best_map != null ? Number(m.best_map).toFixed(3) : '-'}`,
        ]),
        value: String(current.job_id),
        onchange: (v) => { S.modelJobId = Number(v); S.lastRun = null; renderView(); },
        style: { maxWidth: '520px' },
      }),
      h('a', { class: 'btn sm', href: current.download_url, download: '', text: '下载 best.pt' }),
    ]),
    h('div', { class: 'row mt12' }, [
      ...current.classes.map((c) => h('span', { class: 'badge accent', text: c })),
      h('span', { class: 'badge', text: `${current.size_mb} MB` }),
      h('span', { class: 'badge', text: `${current.epochs} epoch` }),
      h('span', { class: 'tiny muted', text: `训练完成于 ${current.finished_at || '-'}` }),
    ]),
  ]);

  // 通用参数
  const confInput = h('input', { type: 'number', value: 0.25, step: 0.05, min: 0.01, max: 1, style: { width: '84px' } });
  const iouInput = h('input', { type: 'number', value: 0.45, step: 0.05, min: 0.05, max: 1, style: { width: '84px' } });
  const imgszInput = h('input', { type: 'number', value: 640, step: 32, min: 64, max: 2048, style: { width: '90px' } });

  const paramRow = h('div', { class: 'row' }, [
    h('span', { class: 'small muted', text: 'conf' }), confInput,
    h('span', { class: 'small muted', text: 'iou' }), iouInput,
    h('span', { class: 'small muted', text: 'imgsz' }), imgszInput,
    h('span', { class: 'tip', text: '阈值越低召回越高、误检也越多' }),
  ]);

  const body = h('div');
  const resultBox = h('div');

  const seg = h('div', { class: 'seg' }, [
    ...[['dataset', '数据集图片'], ['upload', '上传图片'], ['video', '视频']].map(([k, label]) =>
      h('button', {
        class: S.runSource === k ? 'active' : '', text: label,
        onclick: (e) => {
          S.runSource = k;
          $$('.seg button', seg).forEach((b) => b.classList.remove('active'));
          e.target.classList.add('active');
          renderSourceBody();
        },
      })),
  ]);

  const runCard = h('div', { class: 'card', style: { position: 'relative' } }, [
    h('div', { class: 'row between' }, [
      h('div', {}, [h('h3', { text: '选择数据来源并运行' })]),
      seg,
    ]),
    h('div', { class: 'mt12' }, [paramRow]),
    h('div', { class: 'mt12' }, [body]),
  ]);

  function busy(flag, text) {
    _runBusy = flag;
    let mask = $('#run-busy');
    if (flag) {
      if (!mask) {
        mask = h('div', { class: 'busy-mask', id: 'run-busy' }, [
          h('div', { class: 'row' }, [
            h('span', { class: 'badge accent', text: text || '推理中…' }),
          ]),
        ]);
        runCard.append(mask);
      } else {
        mask.firstChild.firstChild.textContent = text || '推理中…';
      }
    } else if (mask) mask.remove();
  }

  function renderSourceBody() {
    clear(body);
    if (S.runSource === 'dataset') {
      const splitSel = selectInput({
        options: [['all', '全部'], ['val', 'val'], ['train', 'train'], ['test', 'test'], ['unassigned', '未分配']],
        value: 'val',
        style: { width: '120px' },
      });
      const limitSel = selectInput({
        options: [['12', '12 张'], ['24', '24 张'], ['48', '48 张'], ['100', '100 张'], ['200', '200 张']],
        value: '24',
        style: { width: '120px' },
      });
      body.append(h('div', { class: 'row' }, [
        h('span', { class: 'small muted', text: '划分' }), splitSel,
        h('span', { class: 'small muted', text: '数量' }), limitSel,
        h('button', {
          class: 'btn primary', text: '在数据集上运行',
          onclick: async () => {
            busy(true, '正在批量推理…');
            try {
              const r = await API.post(`/api/models/${S.modelJobId}/run/images`, {
                split: splitSel.value, limit: Number(limitSel.value),
                conf: Number(confInput.value) || 0.25, iou: Number(iouInput.value) || 0.45,
                imgsz: Number(imgszInput.value) || 640,
              });
              showRunResult(r);
            } catch (e) { toast(e.message, 'err'); }
            busy(false);
          },
        }),
        h('span', { class: 'tip', text: '默认跑 val 集，并自动与人工标注对比 TP/FP/FN' }),
      ]));
    } else if (S.runSource === 'upload') {
      const zone = dropzone('拖入若干图片，或点击选择', '支持 jpg/png/bmp/webp，单次最多 200 张', (files) => runUploads(files));
      body.append(h('div', { class: 'field' }, [zone]));
    } else {
      const input = h('input', { type: 'file', accept: 'video/*', style: { display: 'none' } });
      const strideSel = selectInput({
        options: [['1', '每帧'], ['2', '每 2 帧'], ['3', '每 3 帧'], ['5', '每 5 帧']],
        value: '1',
        style: { width: '120px' },
      });
      const maxSel = selectInput({
        options: [['300', '≤300 帧'], ['600', '≤600 帧'], ['1200', '≤1200 帧']],
        value: '300',
        style: { width: '120px' },
      });
      const zone = h('div', { class: 'dropzone' }, [
        h('div', { class: 'big', text: '拖入视频文件，或点击选择' }),
        h('div', { class: 'small', text: 'mp4/avi/mov/mkv，≤300MB；超过 30 秒建议跳帧或改用 predict.py' }),
        input,
      ]);
      input.addEventListener('change', () => { if (input.files[0]) runVideo(input.files[0]); input.value = ''; });
      zone.addEventListener('click', () => input.click());
      zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('over'); });
      zone.addEventListener('dragleave', () => zone.classList.remove('over'));
      zone.addEventListener('drop', (e) => {
        e.preventDefault(); zone.classList.remove('over');
        if (e.dataTransfer.files[0]) runVideo(e.dataTransfer.files[0]);
      });
      body.append(
        h('div', { class: 'row mb8' }, [
          h('span', { class: 'small muted', text: '跳帧' }), strideSel,
          h('span', { class: 'small muted', text: '最多帧数' }), maxSel,
        ]),
        zone,
      );
      // 供 runVideo 读取
      S._videoOpts = { stride: strideSel, max: maxSel };
    }
  }

  function currentOpts() {
    return {
      conf: Number(confInput.value) || 0.25,
      iou: Number(iouInput.value) || 0.45,
      imgsz: Number(imgszInput.value) || 640,
    };
  }

  async function runUploads(files) {
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    const o = currentOpts();
    busy(true, `正在推理 ${files.length} 张…`);
    try {
      const r = await API.form(`/api/models/${S.modelJobId}/run/upload?conf=${o.conf}&iou=${o.iou}&imgsz=${o.imgsz}`, fd);
      showRunResult(r);
    } catch (e) { toast(e.message, 'err'); }
    busy(false);
  }

  async function runVideo(file) {
    const fd = new FormData();
    fd.append('file', file);
    const o = currentOpts();
    const stride = S._videoOpts?.stride?.value || 1;
    const max = S._videoOpts?.max?.value || 300;
    busy(true, '正在逐帧推理并编码视频…');
    try {
      const r = await API.form(
        `/api/models/${S.modelJobId}/run/video?conf=${o.conf}&iou=${o.iou}&imgsz=${o.imgsz}&stride=${stride}&max_frames=${max}`,
        fd,
      );
      showRunResult(r);
    } catch (e) { toast(e.message, 'err'); }
    busy(false);
  }

  function showRunResult(r) {
    // 历史记录接口返回的是 DB 行（id 而非 run_id），统一一下字段
    const runId = r.run_id ?? r.id;
    S.lastRun = {
      ...r,
      run_id: runId,
      download_url: r.download_url || `/api/runs/${runId}/download`,
    };
    clear(resultBox);
    resultBox.append(renderRunSummary(S.lastRun));
    resultBox.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  view.append(modelCard, runCard, resultBox);

  // 历史记录
  const histBox = h('div', { class: 'card' }, [h('h3', { text: '最近运行记录' })]);
  view.append(histBox);
  try {
    const runs = (await API.get(`/api/runs?limit=12`)).items || [];
    if (!runs.length) histBox.append(h('div', { class: 'empty small', text: '还没有运行记录' }));
    else {
      histBox.append(h('table', { class: 'mt8' }, [
        h('thead', {}, [h('tr', {}, [
          h('th', { text: '#' }), h('th', { text: '模型' }), h('th', { text: '类型' }),
          h('th', { text: '规模' }), h('th', { class: 'num', text: '检出' }), h('th', { text: '时间' }), h('th', { text: '' }),
        ])]),
        h('tbody', {}, runs.map((x) => h('tr', {}, [
          h('td', { class: 'mono', text: String(x.id) }),
          h('td', { class: 'small', text: `#${x.job_id} ${x.job_name}` }),
          h('td', {}, [h('span', { class: 'badge', text: x.kind })]),
          h('td', { class: 'small muted', text: x.kind === 'video' ? `${x.summary?.frames_processed || 0} 帧` : `${x.image_count} 张` }),
          h('td', { class: 'num', text: String(x.det_count) }),
          h('td', { class: 'tiny muted', text: fmt.shortTime(x.created_at) }),
          h('td', {}, [
            h('button', {
              class: 'btn sm ghost', text: '查看',
              onclick: async () => {
                try { showRunResult(await API.get(`/api/runs/${x.id}`)); } catch (e) { toast(e.message, 'err'); }
              },
            }),
            h('a', { class: 'btn sm ghost', href: `/api/runs/${x.id}/download`, text: '下载' }),
          ]),
        ]))),
      ]));
    }
  } catch (e) { /* 历史加载失败不影响主流程 */ }

  renderSourceBody();
  if (S.lastRun) resultBox.append(renderRunSummary(S.lastRun));

  // #...&auto=1：直接用默认参数跑一次 val 集，便于演示/截图
  if (S.autoRun) {
    S.autoRun = false;
    setTimeout(async () => {
      try {
        const r = await API.post(`/api/models/${S.modelJobId}/run/images`, {
          split: 'val', limit: 12, conf: 0.3, iou: 0.45, imgsz: 320,
        });
        showRunResult(r);
      } catch (e) { toast(e.message, 'err'); }
    }, 300);
  }
}

function renderRunSummary(r) {
  const s = r.summary || {};
  const items = r.items || [];
  const isVideo = r.kind === 'video';

  const cards = h('div', { class: 'grid c4' }, isVideo ? [
    statCard('处理帧数', fmt.num(s.frames_processed), `跳帧 ${s.stride} / 共 ${s.frames_total || '-'} 帧`),
    statCard('检出目标', fmt.num(s.detections), `${s.fps ?? '-'} FPS`),
    statCard('平均耗时', `${s.avg_ms ?? '-'} ms`, '单帧推理'),
    statCard('输出视频', s.out_fps ? `${s.out_fps} fps` : '-', `源 ${s.src_fps || '-'} fps`),
  ] : [
    statCard('推理图片', fmt.num(s.images), `${s.with_detection || 0} 张有目标`),
    statCard('检出目标', fmt.num(s.detections), s.fps ? `${s.fps} FPS` : ''),
    statCard('平均耗时', `${s.avg_ms ?? '-'} ms`, s.model_load_ms ? `含预热 ${s.model_load_ms}ms` : '单张推理'),
    s.compare
      ? statCard('与标注对比', `TP ${s.compare.tp} / FP ${s.compare.fp}`, `FN ${s.compare.fn} · P ${s.compare.precision ?? '-'} R ${s.compare.recall ?? '-'}`)
      : statCard('模型', `#${r.job_id}`, ''),
  ]);

  const cc = s.class_counts || {};
  const classRows = Object.entries(cc).map(([k, v]) => h('tr', {}, [
    h('td', { text: k }), h('td', { class: 'num', text: String(v) }),
  ]));

  const gallery = h('div', { class: 'result-grid' }, items.filter((it) => it.preview_url).map((it) => h('figure', {
    onclick: () => window.open(it.preview_url, '_blank'),
    title: '点击查看原图',
  }, [
    h('img', {
      src: it.preview_url,
      loading: 'lazy',
      onerror: (e) => {
        e.target.style.display = 'none';
        e.target.parentElement.style.minHeight = '120px';
        e.target.parentElement.style.display = 'grid';
        e.target.parentElement.style.placeItems = 'center';
        e.target.parentElement.append(h('span', { class: 'tiny', style: { color: '#8e9aab' }, text: '预览不可用' }));
      },
    }),
    h('figcaption', {}, [
      h('span', { text: it.filename || `frame ${it.frame}` }),
      h('span', { text: `${it.count ?? 0} 个`, style: { color: it.count ? 'var(--accent)' : 'var(--muted)' } }),
    ]),
  ])));

  return h('div', { class: 'card mt16', style: { position: 'relative' } }, [
    h('div', { class: 'row between mb12' }, [
      h('div', { class: 'row' }, [
        h('h3', { text: '运行结果' }),
        h('span', { class: 'badge ok', text: `运行 #${r.run_id || '-'}` }),
        h('span', { class: 'badge line', text: { images: '数据集图片', upload: '上传图片', video: '视频' }[r.kind] || r.kind }),
        h('span', { class: 'tiny muted', text: `模型 #${r.job_id} · ${r.kind}` }),
      ]),
      h('div', { class: 'row' }, [
        r.video_url ? h('a', { class: 'btn sm', href: r.video_url, target: '_blank', text: '查看输出视频' }) : null,
        r.download_url ? h('a', { class: 'btn sm primary', href: r.download_url, text: '下载结果包' }) : null,
      ]),
    ]),
    cards,
    Object.keys(cc).length ? h('div', { class: 'grid c2 mt16' }, [
      h('div', {}, [
        h('div', { class: 'small', html: '<b>类别分布</b>' }),
        h('table', { class: 'mt8' }, [
          h('thead', {}, [h('tr', {}, [h('th', { text: '类别' }), h('th', { class: 'num', text: '检出数' })])]),
          h('tbody', {}, classRows),
        ]),
      ]),
      h('div', { class: 'small muted' }, [
        h('div', { html: '<b>产物</b>' }),
        h('div', { class: 'mt8', text: '结果包内含：带框图片、results.json、results.csv' + (isVideo ? '、annotated.mp4' : '') }),
        h('div', { class: 'mt8', text: isVideo
          ? '视频逐帧推理，跳帧越大速度越快；需要处理长视频/摄像头请用 predict.py --source 0。'
          : '可直接把 best.pt + predict.py 拷到现场机器部署，无需启动 Web 服务。' }),
      ]),
    ]) : null,
    r.video_url ? h('div', { class: 'video-box mt16' }, [
      h('video', { src: r.video_url, controls: true, playsinline: true }),
    ]) : null,
    gallery.childElementCount ? h('div', { class: 'mt16' }, [
      h('div', { class: 'small mb8', html: '<b>带框结果</b>（点击放大）' }),
      gallery,
    ]) : null,
    items.length ? h('div', { class: 'mt16' }, [
      h('div', { class: 'small mb8', html: '<b>逐图明细</b>' }),
      h('div', { style: { maxHeight: '260px', overflow: 'auto' } }, [
        h('table', {}, [
          h('thead', {}, [
            h('tr', {}, [
              h('th', { text: '文件' }),
              h('th', { class: 'num', text: '目标数' }),
              h('th', { class: 'num', text: '耗时' }),
              h('th', { text: '类别' }),
            ]),
          ]),
          h('tbody', {}, items.slice(0, 200).map((it) => h('tr', {}, [
            h('td', { class: 'mono tiny', text: it.filename || String(it.frame) }),
            h('td', { class: 'num', text: String(it.count ?? 0) }),
            h('td', { class: 'num', text: `${it.elapsed_ms ?? '-'} ms` }),
            h('td', { class: 'tiny muted', text: (it.detections || []).map((d) => `${d.class_name}:${d.conf}`).slice(0, 4).join(' ') || '-' }),
          ]))),
        ]),
      ]),
    ]) : null,
  ]);
}

/* ================================================================ 导出 */
function renderExport(view) {
  const fmtSel = selectInput({ options: [['yolo', 'YOLO txt + 图片（zip）'], ['coco', 'COCO json']], value: 'yolo' });
  const splitSel = selectInput({ options: [['all', '全部图片'], ['train', '仅 train'], ['val', '仅 val'], ['test', '仅 test']], value: 'all' });
  const includeEmpty = h('input', { type: 'checkbox', checked: true });
  const result = h('div', { class: 'mt16' });

  view.append(h('div', { class: 'card' }, [
    h('h3', { text: '导出标注结果' }),
    h('div', { class: 'hint', text: '导出内容始终以数据库中的最新标注为准，可直接用于其它平台或交付。' }),
    h('div', { class: 'grid c3' }, [
      h('div', { class: 'field' }, [h('label', { text: '格式' }), fmtSel]),
      h('div', { class: 'field' }, [h('label', { text: '范围' }), splitSel]),
      h('div', { class: 'field' }, [h('label', { text: '空图处理' }), h('label', { class: 'check', style: { height: '33px' } }, [includeEmpty, '包含无标注图片'])]),
    ]),
    h('div', { class: 'row mt16' }, [
      h('button', {
        class: 'btn primary', text: '生成导出文件',
        onclick: async (e) => {
          e.target.disabled = true;
          try {
            const r = await API.post(`/api/datasets/${S.dataset.id}/export`, {
              format: fmtSel.value, split: splitSel.value, include_empty: includeEmpty.checked,
            });
            S.exports.unshift(r);
            clear(result);
            result.append(h('div', { class: 'card' }, [
              h('div', { class: 'row between' }, [
                h('div', { class: 'row' }, [
                  h('span', { class: 'badge ok', text: '生成成功' }),
                  h('span', { class: 'mono small', text: r.filename }),
                  h('span', { class: 'tiny muted', text: fmt.bytes(r.size) }),
                ]),
                h('a', { class: 'btn sm primary', href: r.download_url, download: '', text: '下载' }),
              ]),
            ]));
            toast('导出文件已生成', 'ok');
          } catch (err) { toast(err.message, 'err'); } finally { e.target.disabled = false; }
        },
      }),
    ]),
    result,
  ]),
  h('div', { class: 'card' }, [
    h('h3', { text: '格式说明' }),
    h('div', { class: 'grid c2 mt12' }, [
      h('div', {}, [
        h('div', { class: 'small', html: '<b>YOLO 结构</b>' }),
        h('pre', { class: 'log', style: { height: '150px', marginTop: '6px' }, text: 'dataset.zip\n├── images/*.jpg\n├── labels/*.txt   # cls xc yc w h（归一化）\n├── data.yaml\n├── classes.txt\n└── README.txt' }),
      ]),
      h('div', {}, [
        h('div', { class: 'small', html: '<b>COCO 结构</b>' }),
        h('pre', { class: 'log', style: { height: '150px', marginTop: '6px' }, text: '{\n  "images": [...],\n  "categories": [{id, name}],\n  "annotations": [{image_id, category_id,\n      bbox: [x, y, w, h], area, iscrowd}]\n}' }),
      ]),
    ]),
  ]));
}

/* ================================================================ 页面交互 */
$('#btn-new-dataset').addEventListener('click', newDatasetDialog);
boot();
