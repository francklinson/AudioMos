/**
 * 主观评测模块前端（重构版）
 *
 * 设计参考 webMUSHRA（标准 MUSHRA 试验流程/垂直滑块/先播后评约束/锚点）与
 * speech-playground（wavesurfer 波形/A-B 切换/循环/片段选区）。
 *
 * 三部分：
 * 1. 实验管理（admin）：新建/编辑/激活/关闭/删除/查看结果
 * 2. 听音打分（听音人，需内网账号登录）：试次驱动，4 种打分类型交互
 * 3. 结果分析（admin）：Chart.js 可视化 + 导出
 *
 * 试次模型：服务端 start 时返回固化 trials 序列（含随机化与 A/B 位置），
 * 前端按 trial_index 逐屏推进；进度经 /progress 持久化、localStorage 断点续传。
 *
 * 复用 app.js 全局函数：api/apiUrl/showToast/showConfirm/formatDate/_escapeHtml/getToken/clearToken
 * 听音作答强制内网账号登录，listenApi 带 Authorization 头调用；音频URL由后端用登录JWT拼接返回。
 */
(function () {
'use strict';

// ======================== 工具 ========================
const $ = (id) => document.getElementById(id);
const TYPE_NAMES = { mos: 'MOS五分制', mos_ref: '带参考MOS', mushra: 'MUSHRA比较', abx: '偏好比较', detection: '异常检测' };
const STATUS_NAMES = { draft: '草稿', active: '进行中', closed: '已关闭' };
const MOS_LABELS = ['差', '较差', '一般', '较好', '优'];
// MOS 评分档位与相似度差异触发阈值等命名常量，集中管理避免散落的魔法数字
const MOS_SCALE = { 5: [1, 2, 3, 4, 5], 9: [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5] };
const DIFF_TRIGGER = 0.6;       // 帧相似度低于此值视为差异段
const MUSHRA_MAX = 100;         // MUSHRA 满分刻度
const MUSHRA_GRADES = [
  { v: 100, label: '极好', en: 'Excellent', lo: 90, color: '#1aa260' },
  { v: 80,  label: '好',   en: 'Good',     lo: 70, color: '#7cb342' },
  { v: 60,  label: '一般', en: 'Fair',     lo: 50, color: '#f6a609' },
  { v: 40,  label: '差',   en: 'Poor',     lo: 30, color: '#ef6c00' },
  { v: 20,  label: '很差', en: 'Bad',      lo: 0,  color: '#d32f2f' },
];
function mushraGrade(score) {
  for (const g of MUSHRA_GRADES) if (score >= g.lo) return g;
  return MUSHRA_GRADES[MUSHRA_GRADES.length - 1];
}

/** 听音作答专用请求（需登录，带 Authorization 头） */
async function listenApi(url, opts = {}) {
  const { body, method = 'GET' } = opts;
  const headers = { ...(opts.headers || {}) };
  if (body) headers['Content-Type'] = 'application/json';
  // 听音作答现在强制内网账号登录，复用全局 JWT
  const tok = getToken();
  if (tok) headers['Authorization'] = `Bearer ${tok}`;
  const resp = await fetch(url, {
    method: method.toUpperCase(),
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (resp.status === 401) {
    clearToken();
    throw new Error('未登录或登录已失效，请重新登录');
  }
  if (!resp.ok) {
    let msg = `请求失败 (${resp.status})`;
    try {
      const e = await resp.json();
      const d = e.detail;
      if (Array.isArray(d)) {
        // FastAPI 422 校验错误：[{loc, msg, ...}] → 「字段: 信息」
        msg = d.map(it => `${(it.loc || []).slice(-1)[0] || '?'}: ${it.msg || ''}`).join('; ');
      } else if (typeof d === 'string') {
        msg = d;
      } else if (d) {
        msg = JSON.stringify(d);
      }
    } catch (_) {}
    throw new Error(msg);
  }
  const text = await resp.text();
  return text ? JSON.parse(text) : null;
}

function lsKey(expId, sessionId) { return `subj_progress_${expId}_${sessionId}`; }

// ======================== 子视图切换 ========================
// opts.silent=true 仅翻转可见视图，不触发列表请求（数据已由调用方补载）
function switchView(view, opts = {}) {
  const silent = !!opts.silent;
  $('subj-mgmt-view').classList.toggle('d-none', view !== 'mgmt');
  $('subj-listen-view').classList.toggle('d-none', view !== 'listen');
  document.querySelectorAll('#subj-subnav .btn').forEach(b => {
    b.classList.toggle('active', b.dataset.subjView === view);
  });
  if (view === 'mgmt' && !silent) loadExpList();
  if (view === 'listen' && !silent) {
    // 未登录时听音列表接口必然 401，不发起请求、只留占位文案，
    // 登录后由 window.subjOnAuthChange 补载，避免页面残留「未授权」报错
    if (!getToken()) {
      $('subj-listen-list').innerHTML =
        '<div class="text-center text-muted py-4"><i class="bi bi-inbox" style="font-size:1.8rem"></i><div class="mt-2">登录后可查看进行中的听音实验</div></div>';
      return;
    }
    // 进入听音视图时若无进行中的会话则展示实验列表
    if (!_listenState || !_listenState.sessionId) loadListenList();
  }
}

// ======================== 听音实验列表 ========================
async function loadListenList() {
  const box = $('subj-listen-list');
  $('subj-listen-board').innerHTML = '';
  box.classList.remove('d-none');
  box.innerHTML = '<div class="text-center text-muted py-4"><div class="spinner-border spinner-border-sm"></div> 加载中…</div>';
  try {
    // 需登录的活跃实验列表接口（listenApi 自动带 Authorization 头）
    let exps = null;
    try {
      exps = await listenApi('/api/subjective/experiments/active/list');
    } catch (_) {
      exps = (await api(apiUrl('/api/subjective/experiments'))).filter(e => e.status === 'active');
    }
    renderListenList(exps || []);
  } catch (e) {
    box.innerHTML = `<div class="alert alert-danger">加载实验列表失败: ${e.message}</div>`;
  }
}

function renderListenList(exps) {
  const box = $('subj-listen-list');
  if (!exps.length) {
    box.innerHTML = '<div class="text-center text-muted py-4"><i class="bi bi-inbox" style="font-size:1.8rem"></i><div class="mt-2">当前没有进行中的听音实验</div></div>';
    return;
  }
  box.innerHTML = exps.map(e => `
    <div class="card mb-2 subj-listen-card" data-eid="${e.experiment_id}">
      <div class="card-body py-2 d-flex justify-content-between align-items-center flex-wrap gap-2">
        <div>
          <span class="fw-bold">${_escapeHtml(e.name)}</span>
          <span class="badge bg-info">${TYPE_NAMES[e.type] || e.type}</span>
          <span class="badge bg-light text-dark border">${e.stimuli_count || 0}个音频样本</span>
          <small class="text-muted ms-2">${formatDate(e.created_at)}</small>
        </div>
        <button class="btn btn-primary btn-sm subj-listen-enter"><i class="bi bi-play-fill"></i> 进入听音</button>
      </div>
    </div>`).join('');
  box.querySelectorAll('.subj-listen-card').forEach(card => {
    card.querySelector('.subj-listen-enter').onclick = () => {
      enterListen(card.dataset.eid);
    };
  });
}

// ======================== 实验管理 ========================
let _editingExpId = null;
let _pendingStimFileObjs = [];
let _pendingStimFiles = [];
let _compareStates = {};      // exp_id -> 预计算进度（轮询缓存）
let _lastExpList = [];        // 最近一次列表数据（供进度刷新复用）

async function loadExpList() {
  try {
    const data = await api(apiUrl('/api/subjective/experiments'));
    _lastExpList = data;
    renderExpList(data);
    // 对所有 active 的 mos_ref 实验拉取特征预计算进度并按需轮询，
    // 使刷新/重进视图后仍能看到「特征计算 x/y」进度标签
    refreshCompareStatuses(data);
  } catch (e) {
    showToast('加载实验列表失败: ' + e.message, 'error');
  }
}

/** 批量拉取列表中 active mos_ref 实验的预计算进度，running/pending 则启动轮询 */
async function refreshCompareStatuses(exps) {
  const targets = (exps || []).filter(e => e.type === 'mos_ref' && e.status === 'active');
  if (!targets.length) return;
  await Promise.all(targets.map(async e => {
    try {
      const st = await api(apiUrl(`/api/subjective/experiments/${e.experiment_id}/compare-status`));
      _compareStates[e.experiment_id] = st;
      if (['pending', 'running'].includes(st.status)) {
        pollCompareStatus(e.experiment_id);
      }
    } catch (_) { /* 忽略瞬时错误 */ }
  }));
  renderExpListLast();
}

// 用最近一次列表数据重渲染（轮询进度时用，避免重新请求）
function renderExpListLast() {
  if (_lastExpList.length) renderExpList(_lastExpList);
}

function renderExpList(exps) {
  const box = $('subj-exp-list');
  if (!exps || !exps.length) {
    box.innerHTML = '<div class="text-center text-muted py-4"><i class="bi bi-inbox" style="font-size:1.8rem"></i><div class="mt-2">暂无实验</div></div>';
    return;
  }
  box.innerHTML = exps.map(e => {
    const st = e.status || 'draft';
    const stBadge = {
      draft: '<span class="badge bg-secondary">草稿</span>',
      active: '<span class="badge bg-success">进行中</span>',
      closed: '<span class="badge bg-warning text-dark">已关闭</span>',
    }[st] || `<span class="badge bg-secondary">${st}</span>`;
    const stimN = (e.stimuli || []).length;
    // mos_ref 特征预计算进度标签
    let cmpBadge = '';
    const cs = _compareStates[e.experiment_id];
    if (e.type === 'mos_ref' && cs && cs.total > 0) {
      const pct = Math.round((cs.done_count / cs.total) * 100);
      if (cs.status === 'running' || cs.status === 'pending') {
        cmpBadge = `<span class="badge bg-info text-dark">特征计算 ${cs.done_count}/${cs.total}</span>`;
      } else if (cs.status === 'partial') {
        cmpBadge = `<span class="badge bg-warning text-dark">特征部分就绪 ${cs.done_count}/${cs.total}</span>`;
      } else if (cs.status === 'failed') {
        cmpBadge = `<span class="badge bg-danger">特征计算失败</span>`;
      }
    }
    const isAdmin = state && state.user && state.user.is_admin;
    // 管理员可操作任意实验；普通用户仅可操作自己创建的实验
    const canManage = isAdmin || (e.created_by && state && state.user && e.created_by === state.user.username);
    // 实验名经 HTML 转义展示；操作参数走 data-* 属性 + 事件委托，避免内联 onclick
    // 拼接 JS 字符串导致的单引号逃逸（_escapeHtml 不转义单引号，含撇号名称会失效并构成 XSS）
    const eid = _escapeHtml(e.experiment_id);
    const ename = _escapeHtml(e.name);
    return `<div class="card mb-2">
      <div class="card-body py-2">
        <div class="d-flex justify-content-between align-items-center flex-wrap gap-2">
          <div>
            <span class="fw-bold">${ename}</span>
            ${stBadge}
            <span class="badge bg-info">${TYPE_NAMES[e.type] || _escapeHtml(e.type)}</span>
            ${cmpBadge}
            <span class="badge bg-light text-dark border">${stimN}个样本</span>
            <span class="badge bg-light text-dark border">作答 ${e.completed_sessions || 0} 人</span>
            <small class="text-muted ms-2">创建 ${formatDate(e.created_at)}</small>
            <small class="text-muted ms-1">更新 ${formatDate(e.updated_at)}</small>
          </div>
          ${canManage ? `<div class="btn-group btn-group-sm">
            ${st === 'draft' ? `<button class="btn btn-outline-success subj-act" data-act="activate" data-id="${eid}"><i class="bi bi-play-fill"></i> 激活</button>` : ''}
            ${st === 'active' ? `<button class="btn btn-outline-warning subj-act" data-act="close" data-id="${eid}"><i class="bi bi-stop-fill"></i> 关闭</button>` : ''}
            ${st === 'draft' ? `<button class="btn btn-outline-primary subj-act" data-act="edit" data-id="${eid}"><i class="bi bi-pencil"></i> 编辑</button>` : ''}
            <button class="btn btn-outline-secondary subj-act" data-act="rename" data-id="${eid}" data-name="${ename}" title="重命名"><i class="bi bi-input-cursor-text"></i> 重命名</button>
            <button class="btn btn-outline-info subj-act" data-act="result" data-id="${eid}" data-name="${ename}"><i class="bi bi-graph-up"></i> 结果</button>
            <button class="btn btn-outline-danger subj-act" data-act="delete" data-id="${eid}" data-name="${ename}"><i class="bi bi-trash"></i></button>
          </div>` : ''}
        </div>
      </div>
    </div>`;
  }).join('');
  // 事件委托：统一绑定实验操作，避免内联 onclick
  box.querySelectorAll('.subj-act').forEach(btn => {
    btn.addEventListener('click', () => {
      const { act, id, name } = btn.dataset;
      if (act === 'activate') subjActivate(id);
      else if (act === 'close') subjClose(id);
      else if (act === 'edit') subjEdit(id);
      else if (act === 'rename') subjRename(id, name);
      else if (act === 'result') subjShowResult(id, name);
      else if (act === 'delete') subjDelete(id, name);
    });
  });
}

function openNewExp() {
  _editingExpId = null;
  _pendingStimFiles = [];
  _pendingStimFileObjs = [];
  _editorStim = [];
  _editorExplicitPairs = [];
  _nextStimId = 1;
  _mushraAutoHidden = true;
  $('subj-exp-modal-title').textContent = '新建实验';
  $('subj-exp-name').value = '';
  $('subj-exp-type').value = 'mos';
  renderTypeConfig('mos');
  renderStimEditor();
  new bootstrap.Modal($('subj-exp-modal')).show();
}

async function subjEdit(expId) {
  try {
    const e = await api(apiUrl(`/api/subjective/experiments/${expId}`));
    _editingExpId = expId;
    _pendingStimFiles = (e.stimuli || []).map(s => s.audio_path || s.filename || '');
    _pendingStimFileObjs = [];
    // 载入现有 stimuli 到编辑器
    _editorStim = (e.stimuli || []).map(s => ({
      stimulus_id: s.stimulus_id || _genSid(),
      label: s.label || _baseName(s.audio_path || s.filename || ''),
      role: s.role || 'condition',
      group: s.group || null,
      audio_path: s.audio_path || s.filename || '',
    }));
    _nextStimId = _editorStim.length + 1;
    _editorExplicitPairs = _loadExplicitPairs(e.config, _editorStim);
    _mushraAutoHidden = (e.config || {}).auto_hidden_reference !== false;
    $('subj-exp-modal-title').textContent = '编辑实验';
    $('subj-exp-name').value = e.name;
    $('subj-exp-type').value = e.type;
    renderTypeConfig(e.type, e.config);
    renderStimEditor();
    new bootstrap.Modal($('subj-exp-modal')).show();
  } catch (err) {
    showToast('加载实验失败: ' + err.message, 'error');
  }
}

/** MOS 评分档位选择：5 档（P.800 整数）或 9 档（0.5 步长半档）。 */
function _scaleStepsSelect(id, existing) {
  const cur = Number(existing) === 9 ? 9 : 5;
  return `<div class="mb-2">
    <label class="form-label small mb-1">评分档位</label>
    <select class="form-select form-select-sm" id="${id}">
      <option value="5" ${cur === 5 ? 'selected' : ''}>5 档（整数 1-5，ITU-T P.800 标准）</option>
      <option value="9" ${cur === 9 ? 'selected' : ''}>9 档（半档 1.0-5.0，区分度更高）</option>
    </select>
    <div class="form-text text-muted small">5 档为标准 MOS；9 档在每两档间插入半档，减少并列、提升统计区分度，适合内部对比。</div>
  </div>`;
}

/** 类型特化配置表单 */
function renderTypeConfig(type, existing = {}) {
  const area = $('subj-exp-config-area');
  let html = '';
  if (type === 'mos') {
    html = `<label class="form-label">MOS 配置</label>
      ${_scaleStepsSelect('cfg-mos-scale', existing.scale_steps)}
      <div class="form-check"><input class="form-check-input" type="checkbox" id="cfg-mos-randomize" ${existing.randomize !== false ? 'checked' : ''}><label class="form-check-label" for="cfg-mos-randomize">随机化呈现顺序</label></div>`;
  } else if (type === 'mushra') {
    html = `<label class="form-label">MUSHRA 配置</label>
      <div class="mb-2 d-flex align-items-center gap-2"><label class="form-label small mb-0 flex-shrink-0">每屏条件数</label>
        <input type="number" class="form-control form-control-sm" id="cfg-mushra-per-screen" min="1" max="20" value="${existing.per_screen || 5}" style="max-width:80px">
        <small class="text-muted">条件按顺序每 N 个切一屏，参考音频每屏复用；填 0 则全部一屏</small></div>
      <div class="form-check"><input class="form-check-input" type="checkbox" id="cfg-mushra-randomize" ${existing.randomize !== false ? 'checked' : ''}><label class="form-check-label" for="cfg-mushra-randomize">随机化条件顺序</label></div>
      <div class="form-check"><input class="form-check-input" type="checkbox" id="cfg-mushra-shownames" ${existing.show_condition_names ? 'checked' : ''}><label class="form-check-label" for="cfg-mushra-shownames">显示条件名（非盲测，仅训练用）</label></div>
      <div class="form-check"><input class="form-check-input" type="checkbox" id="cfg-mushra-waveform" ${existing.show_waveform !== false ? 'checked' : ''}><label class="form-check-label" for="cfg-mushra-waveform">显示波形</label></div>`;
  } else if (type === 'mos_ref') {
    html = `<label class="form-label">带参考 MOS 配置</label>
      ${_scaleStepsSelect('cfg-mosref-scale', existing.scale_steps)}
      <div class="form-check"><input class="form-check-input" type="checkbox" id="cfg-mosref-randomize" ${existing.randomize !== false ? 'checked' : ''}><label class="form-check-label" for="cfg-mosref-randomize">随机化呈现顺序</label></div>
      <div class="form-check"><input class="form-check-input" type="checkbox" id="cfg-mosref-showcompare" ${existing.show_compare !== false ? 'checked' : ''}><label class="form-check-label" for="cfg-mosref-showcompare">显示音频特征对比面板（默认展开，激活时后台预计算，评测时读盘秒回）</label></div>
      <div class="form-text text-muted small">对比面板展示样本与参考的客观特征（差异区段/mel频谱/F0/频谱质心），含通俗说明与提示，仅供听音人辅助参考，不影响打分。</div>
      <div class="mb-2"><label class="form-label small mb-1">对齐特征后端</label>
        <select class="form-select form-select-sm" id="cfg-mosref-feature">
          <option value="mfcc" ${existing.compare_feature !== 'ssl' ? 'selected' : ''}>MFCC（经典特征，轻量秒出）</option>
          <option value="ssl" ${existing.compare_feature === 'ssl' ? 'selected' : ''}>wav2vec2 SSL（深层表征，首次加载较慢）</option>
        </select></div>`;
  } else if (type === 'abx') {
    html = `<label class="form-label">偏好比较 配置</label>
      <div class="form-check mb-2"><input class="form-check-input" type="checkbox" id="cfg-abx-unforced" ${existing.unforced ? 'checked' : ''}><label class="form-check-label" for="cfg-abx-unforced">允许「无法判断」选项（听音人无法分辨/无偏好时可弃权，不强制二选一）</label></div>
      <div class="mb-2">
        <label class="form-label small mb-1">配对策略（未分组音频池）</label>
        <select class="form-select form-select-sm" id="cfg-abx-pairing">
          <option value="regular" ${existing.pairing !== 'full' ? 'selected' : ''}>平衡正则（推荐，每样本比较 r 次，避免疲劳）</option>
          <option value="full" ${existing.pairing === 'full' ? 'selected' : ''}>全量两两（遍历所有组合 C(N,2)）</option>
        </select>
      </div>
      <div class="mb-2">
        <label class="form-label small mb-1">每样本比较次数 r（仅平衡正则；N≤r+1 时自动退化为全量）</label>
        <input type="number" class="form-control form-control-sm" id="cfg-abx-pair-reps" min="2" max="20" value="${existing.pair_reps ?? 6}">
      </div>
      <div class="form-check"><input class="form-check-input" type="checkbox" id="cfg-abx-randomize" ${existing.randomize !== false ? 'checked' : ''}><label class="form-check-label" for="cfg-abx-randomize">随机化试次顺序与 A/B 位置</label></div>`;
  } else if (type === 'detection') {
    html = `<label class="form-label">异常检测 配置</label>
      <div class="form-text text-muted small mb-2">听音人逐段判断「有异常 / 无异常」。建议把每个音频的 <b>分组(group)</b> 设为丢包率数值（如 0、0.5、1），并务必包含 0% 干净音频以测虚警率。结果汇总为检出率曲线与 d' 信号检测论阈值。</div>
      <div class="form-check mb-2"><input class="form-check-input" type="checkbox" id="cfg-detect-unforced" ${existing.unforced ? 'checked' : ''}><label class="form-check-label" for="cfg-detect-unforced">允许「无法判断」选项（听音人无法确定时可弃权）</label></div>
      <div class="form-check"><input class="form-check-input" type="checkbox" id="cfg-detect-randomize" ${existing.randomize !== false ? 'checked' : ''}><label class="form-check-label" for="cfg-detect-randomize">随机化试次呈现顺序</label></div>`;
  }
  area.innerHTML = html;
  // ABX：配对策略/每样本比较数变更需重绘配对区，否则下方「对比配对」
  // 的策略描述与可选音频不刷新。在 renderTypeConfig（创建下拉的地方）
  // 绑定 onchange，避免依赖 _renderAbxEditor 的渲染时机——后者在
  // _editorStim 为空时提前返回不会绑定，导致改策略后下方不更新。
  if (type === 'abx') {
    const pairingSel = $('cfg-abx-pairing');
    const repsInput = $('cfg-abx-pair-reps');
    if (pairingSel) pairingSel.onchange = () => renderStimEditor();
    if (repsInput) repsInput.onchange = () => renderStimEditor();
  }
}

function collectConfig(type) {
  const cfg = {};
  if (type === 'mos') {
    cfg.randomize = $('cfg-mos-randomize')?.checked ?? true;
    cfg.scale_steps = Number($('cfg-mos-scale')?.value) || 5;
  } else if (type === 'mushra') {
    cfg.randomize = $('cfg-mushra-randomize')?.checked ?? true;
    cfg.show_condition_names = $('cfg-mushra-shownames')?.checked ?? false;
    cfg.show_waveform = $('cfg-mushra-waveform')?.checked ?? true;
    cfg.per_screen = Math.max(0, Number($('cfg-mushra-per-screen')?.value) || 0);
    cfg.scale = [0, 100];
  } else if (type === 'abx') {
    cfg.mode = 'preference';
    if ($('cfg-abx-unforced')?.checked) cfg.unforced = '无法判断';
    cfg.pairing = $('cfg-abx-pairing')?.value || 'regular';
    cfg.pair_reps = Math.max(2, Number($('cfg-abx-pair-reps')?.value) || 6);
    cfg.randomize = $('cfg-abx-randomize')?.checked ?? true;
    // 显式配对：仅保留两端都已选音频的完成配对，去重（无序组合）
    const seen = new Set();
    cfg.explicit_pairs = (_editorExplicitPairs || [])
      .filter(p => p[0] && p[1] && p[0] !== p[1])
      .filter(p => {
        const k = [p[0], p[1]].sort().join('||');
        if (seen.has(k)) return false; seen.add(k); return true;
      });
  } else if (type === 'mos_ref') {
    cfg.randomize = $('cfg-mosref-randomize')?.checked ?? true;
    cfg.show_compare = $('cfg-mosref-showcompare')?.checked ?? true;
    cfg.compare_feature = $('cfg-mosref-feature')?.value || 'mfcc';
    cfg.scale_steps = Number($('cfg-mosref-scale')?.value) || 5;
  } else if (type === 'detection') {
    cfg.abnormal_label = '有异常';
    if ($('cfg-detect-unforced')?.checked) cfg.unforced = '无法判断';
    cfg.randomize = $('cfg-detect-randomize')?.checked ?? true;
  }
  return cfg;
}

// ── 编辑器内部状态：stimuli 数组作为单一数据源 ──
// 每个元素: {stimulus_id, label, role, group, audio_path}
// role: reference|condition|anchor|hidden_reference；group 用于 ABX 配对
// 所有编辑操作只改这个数组，再 renderStimEditor() 重绘。
let _editorStim = [];
// ABX 显式配对：[[sidA, sidB], ...]，允许同一音频出现在多对中
// （如 A-B、A-C，实现「某音频与多音频对比」）。空字符串表示该端尚未选音频。
// 每对去重：同一对内 A≠B，且不与已有配对构成完全相同的无序组合。
let _editorExplicitPairs = [];
let _nextStimId = 1;
function _genSid() { return `s${_nextStimId++}`; }

/**
 * 从已存实验载入显式配对。
 * 优先用 config.explicit_pairs（新格式，[[sidA,sidB],...]，允许跨对复用音频）；
 * 回退到旧格式：按 stimuli 的 group 字段分组，组内两两展开为配对
 * （旧数据每对组内成员即一个显式配对）。
 */
function _loadExplicitPairs(config, stims) {
  const cfg = config || {};
  if (Array.isArray(cfg.explicit_pairs) && cfg.explicit_pairs.length) {
    return cfg.explicit_pairs
      .filter(p => Array.isArray(p) && p.length === 2)
      .map(p => [String(p[0] || ''), String(p[1] || '')]);
  }
  // 旧格式回退：按 group 归纳，组内全量两两成对
  const byGroup = {};
  stims.forEach(s => { if (s.group) { (byGroup[s.group] = byGroup[s.group] || []).push(s.stimulus_id); } });
  const pairs = [];
  Object.keys(byGroup).forEach(g => {
    const ids = byGroup[g];
    for (let j = 0; j < ids.length; j++)
      for (let k = j + 1; k < ids.length; k++)
        pairs.push([ids[j], ids[k]]);
  });
  return pairs;
}

function _syncEditorLabelsFromDOM() {
  // 保存当前 DOM 中的标签/分组输入回 _editorStim，避免重绘丢失用户输入
  _editorStim.forEach(s => {
    const lbl = document.querySelector(`.stim-row[data-sid="${s.stimulus_id}"] .stim-label`);
    if (lbl) s.label = lbl.value;
  });
}

/** 把 _editorStim 转成后端 stimuli（保证 stimulus_id 唯一、补全字段） */
function collectStimuli() {
  _syncEditorLabelsFromDOM();
  const type = $('subj-exp-type')?.value || 'mos';
  return _editorStim.filter(s => s.audio_path).map((s, i) => ({
    stimulus_id: s.stimulus_id || `s${i + 1}`,
    label: s.label || (s.audio_path || '').replace(/\.[^.]+$/, ''),
    role: s.role || 'condition',
    // ABX 配对改由 config.explicit_pairs 表达，stimuli 不再带 group
    // （旧实验载入时已把 group 转成显式配对，此处强制清空避免后端重复计入）
    group: type === 'abx' ? null : (s.group || null),
    audio_path: s.audio_path,
  }));
}

/** 音频文件名展示名 */
function _baseName(fn) { return (fn || '').replace(/\.[^.]+$/, ''); }

/** 单条音频行（标签输入 + 删除按钮），供 MOS/MUSHRA 复用 */
function _stimRowHtml(s, opts = {}) {
  const { showLabel = true } = opts;
  return `<div class="stim-row d-flex align-items-center gap-2 mb-1" data-sid="${s.stimulus_id}">
    <i class="bi bi-music-note-beamed text-muted"></i>
    <span class="stim-fname text-truncate flex-shrink-0" style="max-width:200px" title="${_escapeHtml(s.audio_path)}">${_escapeHtml(s.audio_path)}</span>
    ${showLabel ? `<input type="text" class="form-control form-control-sm stim-label" style="max-width:160px" value="${_escapeHtml(s.label || '')}" placeholder="标签">` : ''}
    <button class="btn btn-sm btn-outline-danger py-0 px-1 stim-remove" title="移除"><i class="bi bi-x"></i></button>
  </div>`;
}

function _bindRowRemovals() {
  document.querySelectorAll('#subj-stim-editor .stim-remove').forEach(btn => {
    btn.onclick = () => {
      const sid = btn.closest('.stim-row').dataset.sid;
      _editorStim = _editorStim.filter(s => s.stimulus_id !== sid);
      renderStimEditor();
    };
  });
}

/** 新上传的文件加入编辑器（默认 condition 角色） */
function _addUploadedFiles(filenames) {
  filenames.forEach(fn => {
    _editorStim.push({
      stimulus_id: _genSid(),
      label: _baseName(fn),
      role: 'condition',
      group: null,
      audio_path: fn,
    });
  });
}

/**
 * 按打分类型渲染分区编辑器。
 * MOS：单列表，所有音频都是待评样本
 * MUSHRA：参考区(1个) + 条件区(多个) + 隐藏参考开关
 * ABX：配对列表，每对两个下拉选音频
 */
function renderStimEditor() {
  const box = $('subj-stim-editor');
  if (!box) return;
  const type = $('subj-exp-type')?.value || 'mos';

  if (!type || _editorStim.length === 0) {
    box.innerHTML = '<small class="text-muted">尚未上传音频文件，请点击上方上传区选择文件</small>';
    return;
  }

  if (type === 'mushra' || type === 'mos_ref') _renderMushraEditor(box);
  else if (type === 'abx') _renderAbxEditor(box);
  else _renderSimpleEditor(box);   // mos / detection
}

// MOS：单一待评样本列表
function _renderSimpleEditor(box) {
  const conds = _editorStim;   // 全部视为待评样本
  box.innerHTML = `
    <div class="stim-section">
      <div class="stim-section-title"><i class="bi bi-collection-play"></i> 待评样本（逐个独立打分）</div>
      ${conds.length ? conds.map(s => _stimRowHtml(s)).join('') : '<small class="text-muted">尚无样本</small>'}
    </div>`;
  _bindRowRemovals();
}

// MUSHRA / 带参考 MOS：参考 + 条件分区（选参考，其余自动为条件）
function _renderMushraEditor(box) {
  _syncEditorLabelsFromDOM();
  const type = $('subj-exp-type')?.value || 'mushra';
  const ref = _editorStim.find(s => s.role === 'reference');
  const conds = _editorStim.filter(s => s.role !== 'reference');
  const fileOpts = _editorStim.map(s =>
    `<option value="${s.stimulus_id}" ${ref && ref.stimulus_id === s.stimulus_id ? 'selected' : ''}>${_escapeHtml(s.audio_path)}</option>`
  ).join('');
  const isMushra = type === 'mushra';

  box.innerHTML = `
    <div class="stim-section">
      <div class="stim-section-title"><i class="bi bi-star"></i> 参考音频（高质量原音，1 个）</div>
      <select class="form-select form-select-sm stim-ref-select" style="max-width:340px">
        <option value="">— 选择参考音频 —</option>
        ${fileOpts}
      </select>
      ${ref ? `<div class="small text-success mt-1"><i class="bi bi-check-circle"></i> 已选: ${_escapeHtml(ref.audio_path)}</div>` : '<div class="small text-muted mt-1">未选择参考音频</div>'}
    </div>
    <div class="stim-section mt-2">
      <div class="stim-section-title"><i class="bi bi-collection-play"></i> 待评条件（${isMushra ? '并排打分' : '逐个打分'}，可多个）</div>
      ${conds.length ? conds.map(s => _stimRowHtml(s)).join('') : '<small class="text-muted">尚无条件，请上传音频后保留为条件</small>'}
    </div>
    ${isMushra ? `<div class="form-check mt-2">
      <input class="form-check-input" type="checkbox" id="cfg-mushra-auto-hidden" ${(_mushraAutoHidden !== false) ? 'checked' : ''}>
      <label class="form-check-label small" for="cfg-mushra-auto-hidden">激活时自动加入隐藏参考（用参考音频副本校验听音人可靠性，推荐）</label>
    </div>` : ''}
    <div class="form-text text-muted small">未选为参考的音频自动作为待评条件；条件多时在上方「每屏条件数」设置自动分屏，参考音频每屏复用。</div>`;
  _bindRowRemovals();
  const sel = box.querySelector('.stim-ref-select');
  if (sel) sel.onchange = () => {
    _syncEditorLabelsFromDOM();
    const chosenSid = sel.value;
    _editorStim.forEach(s => { s.role = (s.stimulus_id === chosenSid) ? 'reference' : 'condition'; });
    renderStimEditor();
  };
}

let _mushraAutoHidden = true;

// ABX：配对列表
function _renderAbxEditor(box) {
  _syncEditorLabelsFromDOM();
  const pool = _editorStim;
  // 显式配对数据源：_editorExplicitPairs = [[sidA, sidB], ...]（'' 表示该端未选）
  const pairs = _editorExplicitPairs.map(p => [p[0] || '', p[1] || '']);
  // 已完成配对的无序组合键集合（用于判重）：仅两端都选了才算完成配对
  const pairKey = (a, b) => [a, b].sort().join('||');
  const completedKeys = new Set(pairs.filter(p => p[0] && p[1]).map(p => pairKey(p[0], p[1])));

  // 下拉选项：
  //  · 同一配对内 A≠B（禁掉本配对另一端已选的音频）；
  //  · 不允许与【其它已完成配对】构成完全相同的无序组合（禁重复配对）；
  //  · 允许同一音频出现在多个配对中（A-B、A-C 可并存，支持「某音频与多音频对比」）。
  // curIdx: 当前行配对下标；otherSel: 本行另一端已选 stimulus_id
  const fileOpts = (sel, curIdx, otherSel) => pool.map(s => {
    const isOther = s.stimulus_id === otherSel;             // 本配对另一端已选 → A≠B
    // 若本端选该音频，与另一端构成的无序组合是否与其它已完成配对重复
    let isDup = false;
    if (otherSel && s.stimulus_id !== otherSel) {
      const key = pairKey(otherSel, s.stimulus_id);
      // 排除当前配对自身（尚未提交，不算重复）
      const selfKey = pairs[curIdx][0] && pairs[curIdx][1] ? pairKey(pairs[curIdx][0], pairs[curIdx][1]) : null;
      if (completedKeys.has(key) && key !== selfKey) isDup = true;
    }
    const disabled = isOther || isDup;
    const tag = isOther ? '（本对另一端）' : (isDup ? '（重复配对）' : '');
    return `<option value="${s.stimulus_id}" ${sel === s.stimulus_id ? 'selected' : ''} ${disabled ? 'disabled' : ''}>${_escapeHtml(s.audio_path)}${tag}</option>`;
  }).join('');

  // 已被显式配对占用的音频（出现在任一已完成配对中）移出未分组池
  const usedSids = new Set();
  pairs.forEach(p => { if (p[0]) usedSids.add(p[0]); if (p[1]) usedSids.add(p[1]); });
  const unpaired = pool.filter(s => !usedSids.has(s.stimulus_id));

  // 统计将产生的对比对数：显式配对按完成数；未分组音频池按所选配对策略
  const nUngrouped = unpaired.length;
  const explicitPairsCount = pairs.filter(p => p[0] && p[1]).length;
  // 未分组池配对策略：regular 取每样本 r 次（试次=N·r/2），N≤r+1 退化为全量
  const pairing = $('cfg-abx-pairing')?.value || 'regular';
  const reps = Math.max(2, Number($('cfg-abx-pair-reps')?.value) || 6);
  let ungroupedPairs, ungroupedDesc;
  if (pairing === 'regular' && nUngrouped > 1 && reps < nUngrouped - 1) {
    // 平衡正则：向下取偶凑 r，试次≈N·r/2
    const effR = Math.min(reps, nUngrouped - 1);
    ungroupedPairs = Math.round(nUngrouped * effR / 2);
    ungroupedDesc = `平衡正则 ${nUngrouped} 个 → ${ungroupedPairs} 对（每样本比较 ${effR} 次）`;
  } else {
    ungroupedPairs = nUngrouped * (nUngrouped - 1) / 2;
    ungroupedDesc = `全量两两 ${nUngrouped} 个 → ${ungroupedPairs} 对${reps >= nUngrouped - 1 ? '（样本少，自动全量）' : ''}`;
  }
  const totalPairs = explicitPairsCount + ungroupedPairs;

  let html = `<div class="stim-section"><div class="stim-section-title"><i class="bi bi-arrow-left-right"></i> 对比配对（当前共 <b>${totalPairs}</b> 对：指定 ${explicitPairsCount} + 未分组 ${ungroupedPairs}）</div>`;
  if (pairs.length) {
    pairs.forEach((p, i) => {
      html += `<div class="abx-pair-row d-flex align-items-center gap-2 mb-1 flex-wrap" data-idx="${i}">
        <span class="badge bg-primary">配对 ${i + 1}</span>
        <select class="form-select form-select-sm abx-sel-a" style="max-width:240px"><option value="">—选音频A—</option>${fileOpts(p[0], i, p[1])}</select>
        <span class="text-muted">vs</span>
        <select class="form-select form-select-sm abx-sel-b" style="max-width:240px"><option value="">—选音频B—</option>${fileOpts(p[1], i, p[0])}</select>
        <button class="btn btn-sm btn-outline-danger py-0 px-1 abx-pair-remove" title="解散配对"><i class="bi bi-x"></i></button>
      </div>`;
    });
  } else {
    html += `<small class="text-muted">无指定配对，${ungroupedDesc}</small>`;
  }
  html += `<button class="btn btn-sm btn-outline-primary mt-1" id="abx-add-pair"><i class="bi bi-plus-lg"></i> 新建指定配对</button>`;
  html += `<div class="form-text text-muted small mt-1">未指定配对的音频按上方配对策略自动两两组合。点「新建指定配对」逐对选择 A、B：同一配对内 A≠B，且不可与已有配对构成完全相同的组合；但同一音频可出现在多个配对中（如 A-B、A-C），以支持「某音频与多音频对比」。</div>`;
  html += '</div>';

  // 未分组音频池：按所选配对策略（平衡正则/全量）两两组合
  if (nUngrouped) {
    html += `<div class="stim-section mt-2"><div class="stim-section-title"><i class="bi bi-inbox"></i> 未分组音频（评测时${ungroupedDesc}）</div>`;
    html += unpaired.map(s => _stimRowHtml(s, { showLabel: false })).join('');
    html += `<button class="btn btn-sm btn-outline-primary mt-1" id="abx-autopair"><i class="bi bi-shuffle"></i> 清空所有指定配对（走配对策略）</button>`;
    html += '</div>';
  } else if (explicitPairsCount) {
    html += `<div class="small text-muted mt-1"><i class="bi bi-check-circle text-success"></i> 所有音频已用于指定配对</div>`;
  }
  html += `<div class="form-text text-muted small mt-1">未分组音频默认按「平衡正则」配对（每样本比较 r 次，试次=N·r/2，均衡且避免疲劳），可在上方配置切换为「全量两两」遍历所有组合。若只想对比指定组合，用「新建指定配对」逐对指定。</div>`;

  box.innerHTML = html;
  _bindRowRemovals();

  // 配对选择变更：写回 _editorExplicitPairs[idx]
  box.querySelectorAll('.abx-pair-row').forEach(row => {
    const idx = Number(row.dataset.idx);
    const selA = row.querySelector('.abx-sel-a');
    const selB = row.querySelector('.abx-sel-b');
    const apply = () => {
      _syncEditorLabelsFromDOM();
      const aSid = selA.value, bSid = selB.value;
      // 同一配对内两端不可相同：若误选相同，保留另一端、清空本端
      _editorExplicitPairs[idx] = [aSid, (bSid && bSid !== aSid) ? bSid : ''];
      renderStimEditor();
    };
    selA.onchange = apply; selB.onchange = apply;
    row.querySelector('.abx-pair-remove').onclick = () => {
      _syncEditorLabelsFromDOM();
      _editorExplicitPairs.splice(idx, 1);
      renderStimEditor();
    };
  });

  // 新建指定配对：追加一行空配对供用户选 A/B
  const addBtn = $('abx-add-pair');
  if (addBtn) addBtn.onclick = () => {
    _syncEditorLabelsFromDOM();
    _editorExplicitPairs.push(['', '']);
    renderStimEditor();
  };

  // 清空所有指定配对：全部交给未分组池按配对策略两两组合
  const auto = $('abx-autopair');
  if (auto) auto.onclick = () => {
    _syncEditorLabelsFromDOM();
    _editorExplicitPairs = [];
    renderStimEditor();
  };
}

async function saveExp() {
  const name = $('subj-exp-name').value.trim();
  const type = $('subj-exp-type').value;
  if (!name) { showToast('请填写实验名称', 'error'); return; }
  const config = collectConfig(type);
  // MUSHRA：把隐藏参考开关存入 config
  if (type === 'mushra') {
    const cb = $('cfg-mushra-auto-hidden');
    if (cb) config.auto_hidden_reference = cb.checked;
  }
  const stimuli = collectStimuli();
  if (!stimuli.length) { showToast('请至少上传一个音频样本', 'error'); return; }
  // 需要参考音频的类型：必须已选参考，且至少一个待评条件
  if (type === 'mos_ref' || type === 'mushra') {
    const hasRef = stimuli.some(s => s.role === 'reference');
    const hasCond = stimuli.some(s => s.role !== 'reference');
    if (!hasRef) { showToast(`${TYPE_NAMES[type]} 需要选择一个参考音频，请在刺激编辑区指定`, 'error'); return; }
    if (!hasCond) { showToast(`${TYPE_NAMES[type]} 至少需要一个待评条件音频`, 'error'); return; }
  }
  // 偏好比较：每个指定配对两端都必须选了音频，否则该配对不完整。
  // 只选了一端的音频既不进显式配对也不回未分组池，会被彻底漏掉。
  if (type === 'abx') {
    const incomplete = (_editorExplicitPairs || []).findIndex(p => (p[0] && !p[1]) || (!p[0] && p[1]));
    if (incomplete >= 0) {
      showToast(`指定配对 ${incomplete + 1} 只选了一个音频，无法配对。请补选另一个音频，或解散该配对让其回到未分组池。`, 'error');
      return;
    }
  }
  try {
    if (_editingExpId) {
      await api(apiUrl(`/api/subjective/experiments/${_editingExpId}`), {
        method: 'PUT', body: { name, config, stimuli },
      });
      showToast('实验已更新', 'success');
    } else {
      const exp = await api(apiUrl('/api/subjective/experiments'), {
        method: 'POST', body: { name, type, config, stimuli: [] },
      });
      const expId = exp.experiment_id;
      if (_pendingStimFileObjs && _pendingStimFileObjs.length) {
        const fd = new FormData();
        _pendingStimFileObjs.forEach(f => fd.append('files', f));
        const up = await api(apiUrl(`/api/subjective/experiments/${expId}/stimuli`), {
          method: 'POST', formData: true, body: fd,
        });
        _pendingStimFiles = _pendingStimFiles.concat(up.saved || []);
      }
      if (stimuli.length) {
        await api(apiUrl(`/api/subjective/experiments/${expId}`), {
          method: 'PUT', body: { name, config, stimuli },
        });
      }
      _pendingStimFileObjs = [];
      _pendingStimFiles = [];
      showToast('实验已创建', 'success');
    }
    bootstrap.Modal.getInstance($('subj-exp-modal')).hide();
    loadExpList();
  } catch (e) {
    showToast('保存失败: ' + e.message, 'error');
  }
}

async function uploadStimFiles(files) {
  if (!files.length) return;
  if (!_editingExpId) {
    // 新建态：暂存 File 对象，保存时上传；先加入编辑器便于配置
    const names = Array.from(files).map(f => f.name);
    _pendingStimFiles = _pendingStimFiles.concat(names);
    _pendingStimFileObjs = _pendingStimFileObjs.concat(Array.from(files));
    _addUploadedFiles(names);
    renderStimEditor();
    showToast(`已选择 ${files.length} 个文件，保存实验后上传`, 'info');
  } else {
    // 编辑态：立即上传
    const fd = new FormData();
    Array.from(files).forEach(f => fd.append('files', f));
    try {
      const res = await api(apiUrl(`/api/subjective/experiments/${_editingExpId}/stimuli`), {
        method: 'POST', formData: true, body: fd,
      });
      _pendingStimFiles = _pendingStimFiles.concat(res.saved || []);
      _addUploadedFiles(res.saved || []);
      renderStimEditor();
      showToast(`已上传 ${res.count} 个文件`, 'success');
    } catch (e) {
      showToast('上传失败: ' + e.message, 'error');
    }
  }
}

async function subjActivate(expId) {
  try {
    const res = await api(apiUrl(`/api/subjective/experiments/${expId}/activate`), { method: 'POST' });
    showToast('实验已激活，可在「听音打分」中参与', 'success');
    loadExpList();
    // mos_ref：后台预计算音频特征，不论激活返回何种状态都启动轮询，
    // 确保进度标签即时出现（pending→running→done 全程可见）
    if (res && res.type === 'mos_ref') {
      // 先用激活返回的 compare_status 立即填充，避免首帧空白
      if (res.compare_status) _compareStates[expId] = res.compare_status;
      pollCompareStatus(expId);
    }
  } catch (e) { showToast('激活失败: ' + e.message, 'error'); }
}

// 轮询 mos_ref 特征预计算进度，更新卡片标签
let _comparePollTimers = {};
function pollCompareStatus(expId) {
  if (_comparePollTimers[expId]) return;
  let retries = 0;
  const MAX_RETRIES = 15; // 连续失败上限，避免实验删除/接口持续报错时定时器永不清理
  const stopPoll = () => {
    if (_comparePollTimers[expId]) {
      clearInterval(_comparePollTimers[expId]);
      delete _comparePollTimers[expId];
    }
  };
  const tick = async () => {
    try {
      const st = await api(apiUrl(`/api/subjective/experiments/${expId}/compare-status`));
      retries = 0; // 成功一次即重置失败计数
      _compareStates[expId] = st;
      renderExpListLast(); // 仅刷新列表（保留滚动等）
      if (['done', 'partial', 'failed', 'skipped', 'disabled', 'idle'].includes(st.status)) {
        stopPoll();
        if (st.status === 'done') showToast('音频特征预计算完成', 'success');
        else if (st.status === 'partial') showToast('音频特征预计算部分完成（缺失项评测时现场补算）', 'info');
        return;
      }
    } catch (_) {
      // 连续失败达上限则停止轮询，防止定时器泄漏
      if (++retries >= MAX_RETRIES) stopPoll();
    }
  };
  _comparePollTimers[expId] = setInterval(tick, 2000);
  tick();
}
async function subjClose(expId) {
  try {
    await api(apiUrl(`/api/subjective/experiments/${expId}/close`), { method: 'POST' });
    showToast('实验已关闭', 'success');
    loadExpList();
  } catch (e) { showToast('关闭失败: ' + e.message, 'error'); }
}
function subjRename(expId, oldName) {
  showPrompt('重命名实验', '请输入新的实验名称', oldName, async (newName) => {
    const name = (newName || '').trim();
    if (!name) { showToast('名称不能为空', 'error'); return; }
    if (name === oldName) return;
    try {
      await api(apiUrl(`/api/subjective/experiments/${expId}/rename`), { method: 'PATCH', body: { name } });
      showToast('已重命名', 'success');
      loadExpList();
    } catch (e) { showToast('重命名失败: ' + e.message, 'error'); }
  });
}
function subjDelete(expId, name) {
  showConfirm(`确定删除实验「${name}」及其全部数据？`, async () => {
    try {
      await api(apiUrl(`/api/subjective/experiments/${expId}`), { method: 'DELETE' });
      showToast('已删除', 'success');
      loadExpList();
    } catch (e) { showToast('删除失败: ' + e.message, 'error'); }
  });
}

// ======================== 听音打分 ========================
let _listenState = null;   // {exp, token, sessionId, listener, trials, idx, answers, players}

let _enteringListen = false;   // 防止重复点击「进入听音」导致并发重置 _listenState

async function enterListen(expId) {
  // 防重入：双击或快速重入会让两次 enterListen 交错执行，第二次的
  // `_listenState = {...sessionId:null}` 会覆盖第一次刚设好的 sessionId，
  // 导致打分板已渲染但提交时 session_id 为空 → 后端 422。
  if (_enteringListen) return;
  _enteringListen = true;
  try {
    // 听音作答强制内网账号登录，鉴权由 listenApi 带的 Authorization 头完成；
    // 音频URL由后端用登录JWT拼接返回，前端无需再维护实验 access_token。
    const exp = await listenApi(`/api/subjective/listen/${expId}`);
    _listenState = { exp, sessionId: null, listener: null, trials: [], idx: 0, answers: [], compareCache: {} };
    // 优先尝试恢复该实验下未完成的会话
    const resumed = await tryResume(expId);
    if (!resumed) await startListenSession(expId);
  } catch (e) {
    showToast('进入听音失败: ' + e.message, 'error');
  } finally {
    _enteringListen = false;
  }
}

async function startListenSession(expId) {
  try {
    const sess = await listenApi(`/api/subjective/listen/${expId}/start`, {
      method: 'POST', body: {},   // listener_id 由后端取登录用户名，无需前端传
    });
    _listenState.sessionId = sess.session_id;
    _listenState.listener = sess.listener_id || '听音人';
    _listenState.trials = sess.trials || [];
    _listenState.answers = sess.answers || [];
    _listenState.compareCache = sess.compare_features || {};
    if (sess.status === 'completed') {
      // 已完成：保持 completed 状态不回退（统计口径以 ever_completed_at 为准，
      // 作答接口本就不校验会话状态，回改无需 reopen）。
      // 从第一屏开始复查/回改；仅当用户走到末尾重新提交或点击「返回修改」时
      // 才会经 finish/reopen 显式变更状态。
      _listenState.idx = 0;
      _listenState.reopened = true;
      showToast('已完成过一轮听音，可在此复查调整后重新提交', 'info');
    } else {
      // 未完成：跳到第一个未作答的试次
      _listenState.idx = _firstUnanswered(_listenState.trials, _listenState.answers);
      _listenState.reopened = _allAnswered(_listenState.trials, _listenState.answers, (_listenState.exp || {}).type);
    }
    saveListenProgress();
    renderListenBoard();
  } catch (e) {
    showToast('开始会话失败: ' + e.message, 'error');
  }
}

/** localStorage 持久化断点 */
function saveListenProgress() {
  const st = _listenState;
  if (!st || !st.sessionId) return;
  try {
    localStorage.setItem(lsKey(st.exp.experiment_id, st.sessionId), JSON.stringify({
      sessionId: st.sessionId, listener: st.listener, idx: st.idx,
    }));
  } catch (_) {}
}
function clearListenProgress(expId, sessionId) {
  try { localStorage.removeItem(lsKey(expId, sessionId)); } catch (_) {}
}

/** 尝试从 localStorage 恢复未完成会话 */
async function tryResume(expId) {
  let resumeInfo = null;
  try {
    for (let i = localStorage.length - 1; i >= 0; i--) {
      const k = localStorage.key(i);
      if (k && k.startsWith(`subj_progress_${expId}_`)) {
        resumeInfo = JSON.parse(localStorage.getItem(k));
        break;
      }
    }
  } catch (_) {}
  if (!resumeInfo) return false;
  try {
    const r = await listenApi(`/api/subjective/listen/${expId}/resume?session_id=${resumeInfo.sessionId}`);
    if (r.status === 'completed') {
      clearListenProgress(expId, resumeInfo.sessionId);
      return false;
    }
    const exp = await listenApi(`/api/subjective/listen/${expId}`);
    const trials = r.trials || [];
    // 未完成：跳到第一个未作答的试次
    const idx = _firstUnanswered(trials, r.answers || []);
    _listenState = {
      exp, sessionId: r.session_id, listener: r.listener_id,
      trials, idx, answers: r.answers || [],
      compareCache: r.compare_features || {},
    };
    // 恢复时若所有试次均已作答，说明此前已完成过一遍（处于回改态）
    _listenState.reopened = _allAnswered(trials, r.answers || [], exp.type);
    renderListenBoard();
    showToast(`已恢复上次进度（听音人 ${r.listener_id}），从第 ${(_listenState.idx + 1)} 屏继续`, 'info');
    return true;
  } catch (e) {
    clearListenProgress(expId, resumeInfo.sessionId);
    return false;
  }
}

function destroyPlayers() {
  if (_listenState && _listenState.players) {
    Object.values(_listenState.players).forEach(p => { try { p.destroy(); } catch (_) {} });
  }
  _listenState && (_listenState.players = {});
}

/** 找到第一个未作答的试次索引（未答完则返回第一个空位，全答完返回0） */
function _firstUnanswered(trials, answers) {
  if (!trials || !trials.length) return 0;
  const answered = new Set((answers || []).map(a => a.trial_index));
  for (let i = 0; i < trials.length; i++) {
    if (!answered.has(i)) return i;
  }
  return 0; // 全部已答，从第一屏开始
}

/** 判断是否所有试次均已完整作答（用于识别回改态） */
function _allAnswered(trials, answers, type) {
  if (!trials || !trials.length) return false;
  const ans = answers || [];
  // 按实验类型判断：abx 作答键用 B 的 stimulus_id；
  // 注意 detection 也用 choice 提交，不能用答案字段推断类型
  const isAbx = type === 'abx';
  for (let i = 0; i < trials.length; i++) {
    const trial = trials[i];
    const conds = trial.conditions || trial.stimuli || [];
    if (!conds.length) return false;
    const needIds = isAbx ? [conds[1].stimulus_id] : conds.map(c => c.stimulus_id);
    const have = new Set(ans
      .filter(a => a.trial_index === i && (a.score != null || a.choice != null))
      .map(a => a.stimulus_id));
    if (!needIds.every(sid => have.has(sid))) return false;
  }
  return true;
}

/** 从已答列表中取某试次某刺激的作答（回改恢复用） */
function findAnswer(trialIndex, stimulusId) {
  const st = _listenState;
  if (!st) return null;
  return (st.answers || []).find(a => a.trial_index === trialIndex && a.stimulus_id === stimulusId) || null;
}

/** 判断某试次是否已完整作答（所有需评分/选择的刺激都已答） */
function _trialAnswered(st, trialIdx) {
  const trial = st.trials[trialIdx];
  if (!trial) return false;
  const conds = trial.conditions || trial.stimuli || [];
  if (!conds.length) return false;
  const exp = st.exp || {};
  // 各类型需作答的 stimulus_id 集合：
  //  - mos/mos_ref：每个条件评分（mos_ref 参考不计）
  //  - mushra：每个条件评分
  //  - abx：作答键用 B 的 stimulus_id（与提交逻辑一致）
  let needIds;
  if (exp.type === 'abx') {
    needIds = [conds[1].stimulus_id];
  } else {
    needIds = conds.map(c => c.stimulus_id);
  }
  const have = new Set((st.answers || [])
    .filter(a => a.trial_index === trialIdx && (a.score != null || a.choice != null))
    .map(a => a.stimulus_id));
  return needIds.every(sid => have.has(sid));
}

/** 渲染可点击的试次跳跃导航条（仅在回改态显示，首次顺序答题不开放跳跃） */
function renderTrialNav(st, total) {
  const box = $('subj-trialnav');
  if (!box) return;
  // 首次顺序答题时不显示，避免跳过未答试次
  if (!st.reopened) { box.innerHTML = ''; box.style.display = 'none'; return; }
  box.style.display = '';
  const frag = document.createDocumentFragment();
  for (let i = 0; i < total; i++) {
    const dot = document.createElement('span');
    dot.className = 'subj-trialnav-dot';
    if (i === st.idx) dot.classList.add('current');
    else if (_trialAnswered(st, i)) dot.classList.add('answered');
    dot.textContent = (i + 1);
    dot.title = `第 ${i + 1} 屏`;
    dot.onclick = () => {
      if (i === st.idx) return;
      st.idx = i;
      saveListenProgress();
      renderListenBoard();
    };
    frag.appendChild(dot);
  }
  box.innerHTML = '';
  box.appendChild(frag);
}

/** 写入/覆盖本地作答，与后端 append_answer 的幂等覆盖保持一致：
 * 同一 trial_index+stimulus_id 已存在则替换，否则追加。
 * 若直接 push，回改后本地会堆积重复项，findAnswer 永远命中旧值，
 * 导致「改了不生效」且完成提示的作答条数偏大。*/
function _upsertAnswer(st, answer) {
  const tidx = answer.trial_index, sid = answer.stimulus_id;
  const i = st.answers.findIndex(a => a.trial_index === tidx && a.stimulus_id === sid);
  if (i >= 0) st.answers[i] = answer;
  else st.answers.push(answer);
}

function renderListenBoard() {
  const board = $('subj-listen-board');
  const st = _listenState;
  if (!st) return;
  destroyPlayers();
  // 进入打分板：隐藏实验列表
  const listBox = $('subj-listen-list');
  if (listBox) listBox.classList.add('d-none');
  const exp = st.exp;
  const total = st.trials.length;
  if (!total) {
    board.innerHTML = `<div class="subj-board text-center text-muted py-5"><i class="bi bi-exclamation-circle" style="font-size:2rem"></i><div class="mt-2">该实验无可评测的试次。</div><div class="small mt-1">MOS 类型需把被评音频角色设为「条件」；MUSHRA 需每组含一个「参考」+ 至少一个「条件」；偏好比较需至少两个「条件」音频（未分组的自动两两配对）。</div></div>`;
    return;
  }
  const cur = st.trials[st.idx];
  if (!cur) {
    // idx 越界（如完成态 current_trial 指向末尾后）：回退到最后一屏
    st.idx = Math.max(0, total - 1);
    if (!st.trials[st.idx]) return;
    return renderListenBoard();
  }
  const pct = Math.round(((st.idx + 1) / total) * 100);

  board.innerHTML = `
    <div class="subj-board">
      <div class="subj-board-head">
        <div><span class="exp-name">${_escapeHtml(exp.name)}</span>
          <span class="badge bg-info ms-2">${TYPE_NAMES[exp.type]}</span></div>
        <div class="d-flex align-items-center gap-3">
          <div class="text-muted small">听音人: <b>${_escapeHtml(st.listener)}</b></div>
          <button class="btn btn-outline-secondary btn-sm" id="subj-back-list"><i class="bi bi-arrow-left"></i> 返回实验列表</button>
        </div>
      </div>
      <div class="subj-progress-wrap">
        <div class="subj-progress"><div class="subj-progress-bar" style="width:${pct}%"></div></div>
        <span class="subj-progress-text">${st.idx + 1} / ${total}</span>
      </div>
      <div class="subj-trialnav" id="subj-trialnav"></div>
      <div id="subj-trial-area"></div>
      <div class="subj-nav">
        <button class="subj-prev" id="subj-prev-btn" ${st.idx === 0 ? 'disabled' : ''}><i class="bi bi-arrow-left"></i> 上一屏</button>
        <span class="subj-hint" id="subj-nav-hint"></span>
        <button class="subj-next" id="subj-next-btn" disabled>下一屏 <i class="bi bi-arrow-right"></i></button>
      </div>
    </div>`;

  const trialArea = $('subj-trial-area');
  renderTrialNav(st, total);
  if (exp.type === 'mos') renderMosTrial(trialArea, cur);
  else if (exp.type === 'mos_ref') renderMosRefTrial(trialArea, exp, cur);
  else if (exp.type === 'mushra') renderMushraTrial(trialArea, exp, cur);
  else if (exp.type === 'abx') renderAbxTrial(trialArea, exp, cur);
  else if (exp.type === 'detection') renderDetectionTrial(trialArea, exp, cur);

  $('subj-prev-btn').onclick = () => { if (st.idx > 0) { st.idx--; saveListenProgress(); renderListenBoard(); } };
  // 返回实验列表：销毁播放器、清空打分板、恢复列表
  const backBtn = $('subj-back-list');
  if (backBtn) backBtn.onclick = () => {
    destroyPlayers();
    board.innerHTML = '';
    if (listBox) listBox.classList.remove('d-none');
    _listenState = null;
  };
}

/** 创建一个 WaveSurfer 播放器，返回容器 HTML 与初始化函数 */
function playerHtml(id, isRef) {
  return `<div class="subj-player-card ${isRef ? 'is-ref' : ''}">
    <div class="subj-player-head">
      <span class="subj-player-label" id="${id}-label"></span>
      <span class="subj-player-actions" id="${id}-actions"></span>
    </div>
    <div class="subj-wave-wrap"><div class="subj-wave" id="${id}-wave"></div></div>
    <div class="subj-time-row"><span id="${id}-cur">0:00</span><span id="${id}-dur">0:00</span></div>
  </div>`;
}

function fmtTime(s) {
  if (!isFinite(s) || s < 0) s = 0;
  const m = Math.floor(s / 60), sec = Math.floor(s % 60);
  return `${m}:${sec.toString().padStart(2, '0')}`;
}

/** 初始化一个 WaveSurfer 实例 */
async function makePlayer(id, url, opts = {}) {
  const { label, roleTag, onPlay, showWave = true } = opts;
  const labelEl = $(`${id}-label`);
  if (labelEl) labelEl.innerHTML = `${roleTag ? `<span class="role-tag ${roleTag.cls}">${roleTag.text}</span>` : ''}${_escapeHtml(label || '')}`;
  const actionsEl = $(`${id}-actions`);
  actionsEl.innerHTML = `
    <button class="subj-btn-play" id="${id}-playbtn"><i class="bi bi-play-fill"></i> 播放</button>
    <button class="subj-btn-loop" id="${id}-loopbtn"><i class="bi bi-repeat"></i> 循环</button>`;
  let ws = null;
  // 后端在 start/resume 时把一个短时效音频令牌固化进了每个 trial 的 audio_url。
  // 听音中途令牌过期后，wavesurfer 加载后续试次会全部 401。这里剥离旧令牌，
  // 用 withAudioTokenUrl() 即时换取（带本地缓存与到期前刷新）的新鲜令牌拼入，
  // 保证每次渲染播放器都拿到有效令牌。
  const audioUrl = await withAudioTokenUrl(url.split('?')[0]).catch(() => url);
  if (showWave && window.WaveSurfer) {
    ws = WaveSurfer.create({
      container: `#${id}-wave`,
      url: audioUrl,
      waveColor: '#c4c9e0',
      progressColor: '#667eea',
      cursorColor: '#764ba2',
      barWidth: 2, barRadius: 1, height: 64, normalize: true,
    });
    ws.on('ready', () => { $(`${id}-dur`).textContent = fmtTime(ws.getDuration()); });
    ws.on('audioprocess', () => { $(`${id}-cur`).textContent = fmtTime(ws.getCurrentTime()); });
    ws.on('seeking', () => { $(`${id}-cur`).textContent = fmtTime(ws.getCurrentTime()); });
    ws.on('finish', () => {
      if (_loopOn[id]) { ws.play(); }
      else { setPlayBtn(false); }
    });
  } else {
    // 无波形：用原生 audio 退化（仍由播放按钮控制，并触发 onPlay）
    $(`${id}-wave`).innerHTML = `<audio src="${audioUrl}" preload="auto" style="width:100%;display:none"></audio>`;
  }
  const playBtn = $(`${id}-playbtn`);
  const loopBtn = $(`${id}-loopbtn`);
  const audioEl = ws ? null : $(`${id}-wave`).querySelector('audio');
  const setPlayBtn = (playing) => {
    playBtn.innerHTML = playing ? '<i class="bi bi-pause-fill"></i> 暂停' : '<i class="bi bi-play-fill"></i> 播放';
    playBtn.classList.toggle('active', playing);
  };
  if (audioEl) {
    audioEl.addEventListener('play', () => setPlayBtn(true));
    audioEl.addEventListener('pause', () => setPlayBtn(false));
    audioEl.addEventListener('ended', () => setPlayBtn(false));
  }
  playBtn.onclick = () => {
    if (ws) {
      if (ws.isPlaying()) { ws.pause(); setPlayBtn(false); }
      else { stopAllPlayersExcept(id); ws.play(); setPlayBtn(true); onPlay && onPlay(); }
    } else if (audioEl) {
      if (!audioEl.paused) { audioEl.pause(); setPlayBtn(false); }
      else { stopAllPlayersExcept(id); audioEl.play().catch(() => {}); setPlayBtn(true); onPlay && onPlay(); }
    }
  };
  const _loopOn = _listenState._loopOn || (_listenState._loopOn = {});
  if (_loopOn[id]) loopBtn.classList.add('active');
  loopBtn.onclick = () => {
    _loopOn[id] = !_loopOn[id];
    loopBtn.classList.toggle('active', _loopOn[id]);
  };
  _listenState.players = _listenState.players || {};
  _listenState.players[id] = {
    ws, audioEl,
    play: () => {
      if (ws && !ws.isPlaying()) { stopAllPlayersExcept(id); ws.play(); setPlayBtn(true); }
      else if (audioEl && audioEl.paused) { stopAllPlayersExcept(id); audioEl.play().catch(() => {}); setPlayBtn(true); }
    },
    pause: () => {
      if (ws && ws.isPlaying()) { ws.pause(); setPlayBtn(false); }
      else if (audioEl && !audioEl.paused) { audioEl.pause(); setPlayBtn(false); }
    },
    setPlayBtn,
  };
  return _listenState.players[id];
}

function stopAllPlayersExcept(exceptId) {
  const players = _listenState && _listenState.players;
  if (!players) return;
  Object.entries(players).forEach(([pid, p]) => {
    if (pid !== exceptId) p.pause();
  });
}

function enableNext(message) {
  const btn = $('subj-next-btn');
  const hint = $('subj-nav-hint');
  if (btn) btn.disabled = false;
  if (hint) hint.textContent = message || '';
}
function disableNext(message) {
  const btn = $('subj-next-btn');
  const hint = $('subj-nav-hint');
  if (btn) btn.disabled = true;
  if (hint) hint.textContent = message || '';
}

// ── MOS 评分（档位可配置：5 档整数 / 9 档半档）──────────────────────────────
/** 生成 MOS 评分按钮 HTML。档位来自实验 config.scale_steps（缺省 5）。
 * 5 档：整数 1-5，每按钮显数字 + 语义标签；9 档：1.0-5.0 半档，整数档显标签、半档只显数字。 */
function _mosScaleButtons(btnsId) {
  const steps = Number((_listenState?.exp?.config || {}).scale_steps) === 9 ? 9 : 5;
  const scores = MOS_SCALE[steps];
  const btns = scores.map(sc => {
    const isHalf = steps === 9 && !Number.isInteger(sc);
    const label = isHalf ? '' : `<span class="lbl">${MOS_LABELS[sc - 1]}</span>`;
    const cls = isHalf ? 'mos-btn mos-btn-half' : 'mos-btn';
    // data-score 用数值字符串（1.5 等）；半档不显示标签
    return `<button class="${cls}" data-score="${sc}"><span class="num">${sc}</span>${label}</button>`;
  }).join('');
  return `<div class="mos-btn-group" id="${btnsId}">${btns}</div>`;
}

function renderMosTrial(area, trial) {
  const st = _listenState;
  const cond = trial.conditions[0];
  const pid = 'subj-mos-play';
  area.innerHTML = `<div>${playerHtml(pid, false)}</div>
    <div class="text-center mt-3">
      <div class="text-muted small mb-2">请听完样本后选择评分</div>
      ${_mosScaleButtons('subj-mos-btns')}
    </div>`;
  let played = false, t0 = Date.now();
  makePlayer(pid, cond.audio_url, {
    label: `样本 ${st.idx + 1}`, roleTag: { cls: 'cond', text: '样本' },
    onPlay: () => { if (!played) { played = true; t0 = Date.now(); } },
  });
  disableNext('请先播放样本并打分');
  // 恢复已有评分（回改）
  const prev = findAnswer(trial.trial_index, cond.stimulus_id);
  if (prev && prev.score != null) {
    played = true;
    const sel = document.querySelector(`#subj-mos-btns .mos-btn[data-score="${prev.score}"]`);
    if (sel) sel.classList.add('selected');
    enableNext('已记录，点击下一屏继续');
  }
  document.querySelectorAll('#subj-mos-btns .mos-btn').forEach(b => {
    b.onclick = async () => {
      if (!played) { showToast('请先播放样本', 'error'); return; }
      const score = Number(b.dataset.score);
      document.querySelectorAll('#subj-mos-btns .mos-btn').forEach(x => x.classList.remove('selected'));
      b.classList.add('selected');
      const ok = await submitAnswer({
        trial_index: trial.trial_index, stimulus_id: cond.stimulus_id,
        score, response_time_ms: Date.now() - t0,
      });
      if (ok) enableNext('已记录，点击下一屏继续');
    };
  });
  setupNextBtn(trial);
}

// ── 异常检测（detection）────────────────────────────
function renderDetectionTrial(area, exp, trial) {
  const st = _listenState;
  const cfg = exp.config || {};
  const cond = trial.conditions[0];
  const pid = 'subj-detect-play';
  const unforced = cfg.unforced;
  area.innerHTML = `<div>${playerHtml(pid, false)}</div>
    <div class="text-center mt-3">
      <div class="text-muted small mb-3">请听完样本后判断：是否听到异常（卡顿 / 杂音 / 断裂 / 缺失）？</div>
      <div class="d-flex justify-content-center gap-3 flex-wrap" id="subj-detect-btns">
        <button class="btn btn-lg subj-detect-btn subj-detect-abnormal" data-choice="有异常"><i class="bi bi-exclamation-triangle-fill"></i> 有异常</button>
        <button class="btn btn-lg subj-detect-btn subj-detect-normal" data-choice="无异常"><i class="bi bi-check-circle"></i> 无异常</button>
        ${unforced ? `<button class="btn btn-lg btn-outline-secondary subj-detect-btn" data-choice="无法判断"><i class="bi bi-question-circle"></i> 无法判断</button>` : ''}
      </div>
    </div>`;
  let played = false, t0 = Date.now();
  makePlayer(pid, cond.audio_url, {
    label: `样本 ${st.idx + 1}`, roleTag: { cls: 'cond', text: '样本' },
    onPlay: () => { if (!played) { played = true; t0 = Date.now(); } },
  });
  disableNext('请先播放样本并判断');
  // 恢复已有判断（回改）
  const prev = findAnswer(trial.trial_index, cond.stimulus_id);
  if (prev && prev.choice != null) {
    played = true;
    const sel = document.querySelector(`#subj-detect-btns .subj-detect-btn[data-choice="${prev.choice}"]`);
    if (sel) sel.classList.add('selected');
    enableNext('已记录，点击下一屏继续');
  }
  document.querySelectorAll('#subj-detect-btns .subj-detect-btn').forEach(b => {
    b.onclick = async () => {
      if (!played) { showToast('请先播放样本', 'error'); return; }
      const choice = b.dataset.choice;
      document.querySelectorAll('#subj-detect-btns .subj-detect-btn').forEach(x => x.classList.remove('selected'));
      b.classList.add('selected');
      const ok = await submitAnswer({
        trial_index: trial.trial_index, stimulus_id: cond.stimulus_id,
        choice, response_time_ms: Date.now() - t0,
      });
      if (ok) enableNext('已记录，点击下一屏继续');
    };
  });
  setupNextBtn(trial);
}

// ── 带参考 MOS（mos_ref）────────────────────────────
function renderMosRefTrial(area, exp, trial) {
  const st = _listenState;
  const cfg = exp.config || {};
  const ref = trial.reference;
  const cond = trial.conditions[0];
  const pid = 'subj-mosref-play';
  const rid = 'subj-mosref-ref';
  area.innerHTML = `
    ${ref ? `<div class="mb-2">${playerHtml(rid, true)}</div>` : ''}
    <div class="mb-2">${playerHtml(pid, false)}</div>
    ${cfg.show_compare !== false && ref ? `<div id="subj-mosref-compare" class="mt-2"></div>` : ''}
    <div class="text-center mt-3">
      <div class="text-muted small mb-2">先听参考再听样本，听完样本后选择评分</div>
      ${_mosScaleButtons('subj-mosref-btns')}
    </div>`;
  let played = false, t0 = Date.now();
  if (ref) makePlayer(rid, ref.audio_url, { label: ref.label || '参考', roleTag: { cls: 'ref', text: '参考' } });
  makePlayer(pid, cond.audio_url, {
    label: `样本 ${st.idx + 1}`, roleTag: { cls: 'cond', text: '样本' },
    onPlay: () => { if (!played) { played = true; t0 = Date.now(); } },
  });
  disableNext('请先播放样本并打分');
  // 恢复已有评分（回改）
  const prev = findAnswer(trial.trial_index, cond.stimulus_id);
  if (prev && prev.score != null) {
    played = true;
    const sel = document.querySelector(`#subj-mosref-btns .mos-btn[data-score="${prev.score}"]`);
    if (sel) sel.classList.add('selected');
    enableNext('已记录，点击下一屏继续');
  }
  document.querySelectorAll('#subj-mosref-btns .mos-btn').forEach(b => {
    b.onclick = async () => {
      if (!played) { showToast('请先播放样本', 'error'); return; }
      const score = Number(b.dataset.score);
      document.querySelectorAll('#subj-mosref-btns .mos-btn').forEach(x => x.classList.remove('selected'));
      b.classList.add('selected');
      const ok = await submitAnswer({
        trial_index: trial.trial_index, stimulus_id: cond.stimulus_id,
        score, response_time_ms: Date.now() - t0,
      });
      if (ok) enableNext('已记录，点击下一屏继续');
    };
  });
  // 音频特征对比面板：默认展开。优先读会话启动时批量取回的缓存（零网络），
  // 缓存未命中（如预计算未完成/重启未补算）才走单样本接口降级。
  const cmpBox = $('subj-mosref-compare');
  if (cmpBox) {
    const cached = st.compareCache && st.compareCache[cond.stimulus_id];
    if (cached && cached.available) {
      renderComparePanel(cmpBox, cached);
    } else {
      fetchComparePanel(exp.experiment_id, cond.stimulus_id, cmpBox);
    }
  }
  setupNextBtn(trial);
}

async function fetchComparePanel(expId, stimulusId, container) {
  if (!container) return;
  container.innerHTML = `<div class="subj-compare-panel"><div class="compare-skel"><span class="spinner-border spinner-border-sm"></span> 正在加载音频特征…</div></div>`;
  try {
    // compare 端点用 get_current_user_optional，listenApi 已带 Authorization 头
    const data = await listenApi(`/api/subjective/compare/${expId}/${stimulusId}`);
    renderComparePanel(container, data);
  } catch (e) {
    container.innerHTML = `<div class="subj-compare-panel"><div class="compare-error"><i class="bi bi-exclamation-triangle"></i> 特征暂不可用：${_escapeHtml(e.message || '未知错误')}</div></div>`;
  }
}

// inferno 色映射（dB → 色）
const _INFERNO = [
  [0.0, [0, 0, 4]], [0.25, [60, 15, 110]], [0.5, [155, 50, 120]],
  [0.75, [220, 110, 60]], [1.0, [252, 255, 164]],
];
function _inferno(t) {
  t = Math.max(0, Math.min(1, t));
  let i = 0;
  while (i < _INFERNO.length - 1 && t > _INFERNO[i + 1][0]) i++;
  const [x0, c0] = _INFERNO[i], [x1, c1] = _INFERNO[Math.min(i + 1, _INFERNO.length - 1)];
  const f = x1 === x0 ? 0 : (t - x0) / (x1 - x0);
  return [Math.round(c0[0] + (c1[0] - c0[0]) * f), Math.round(c0[1] + (c1[1] - c0[1]) * f), Math.round(c0[2] + (c1[2] - c0[2]) * f)];
}

function _melCanvas(canvas, melDb) {
  if (!canvas || !melDb || !melDb.length) return;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  const rows = melDb.length, cols = melDb[0].length;
  // 列数过大时（如 SSL 768 维）按步长采样，避免主线程逐像素全量循环卡顿
  const MAX_COLS = 512;
  const stepC = Math.max(1, Math.ceil(cols / MAX_COLS));
  const effCols = Math.ceil(cols / stepC);
  // 找全局 min/max 归一化
  let mn = Infinity, mx = -Infinity;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { const v = melDb[r][c]; if (v < mn) mn = v; if (v > mx) mx = v; }
  const rng = (mx - mn) || 1;
  // 先在离屏 canvas 上按（采样后）分辨率逐像素填色，再用 drawImage 缩放到目标尺寸——
  // 浏览器双线性插值得到平滑频谱，消除块状模糊。
  const off = document.createElement('canvas');
  off.width = effCols; off.height = rows;
  const octx = off.getContext('2d');
  const img = octx.createImageData(effCols, rows);
  for (let r = 0; r < rows; r++) {
    for (let ec = 0; ec < effCols; ec++) {
      const c = ec * stepC;
      const t = (melDb[r][c] - mn) / rng;
      const col = _inferno(t);
      // img.data 按 RGBA 顺序，行从上到下；mel 行 0 是低频，画到底部 → 翻转
      const row = rows - 1 - r;
      const idx = (row * effCols + ec) * 4;
      img.data[idx] = col[0]; img.data[idx + 1] = col[1];
      img.data[idx + 2] = col[2]; img.data[idx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  // 目标 canvas 按物理像素绘制，drawImage 开启平滑插值
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(off, 0, 0, effCols, rows, 0, 0, W, H);
}

// 差异红条：frame_sim 按阈值合并成 region（移植 speech-playground buildContinuousRegions）
function _diffRegions(frameSim, trigger = DIFF_TRIGGER) {
  if (!frameSim || !frameSim.length) return [];
  const regions = [];
  let cur = null;
  const n = frameSim.length;
  for (let i = 0; i < n; i++) {
    const s = frameSim[i];
    if (s < trigger) {
      if (!cur) {
        let j = i - 1;
        while (j >= 0 && frameSim[j] < trigger) j--;
        cur = { start: j + 1, scores: [] };
      }
      cur.scores.push(s);
    } else if (cur) {
      regions.push(cur);
      cur = null;
    }
  }
  if (cur) regions.push(cur);
  return regions.map(r => {
    const avg = r.scores.reduce((a, b) => a + b, 0) / r.scores.length;
    const opacity = Math.max(0, Math.min(1, ((trigger - avg) / trigger) * 2)) * 0.8;
    return { start: r.start / n, end: (r.scores.length + r.start) / n, opacity };
  });
}

function _curveSvg(values, color, w, h, vmin, vmax) {
  if (!values || !values.length) return '';
  const rng = (vmax - vmin) || 1;
  const pts = [];
  values.forEach((v, i) => {
    if (v == null || (typeof v === 'number' && isNaN(v))) return;
    const x = (i / (values.length - 1)) * w;
    const y = h - ((v - vmin) / rng) * h;
    pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  });
  return `<polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="1" vector-effect="non-scaling-stroke" />`;
}

// 各特征区块的通俗说明：标题旁 ⓘ 的 tooltip 文案 + 区块下方一行小字
const _COMPARE_HINTS = {
  diff: {
    tip: '红色越深，表示该时间段样本与参考差异越大；无红色则整体接近参考。',
    hint: '红条越少越浅，样本与参考越接近',
  },
  mel: {
    tip: '横轴为时间、纵轴为频率，颜色越亮表示该频段能量越高。用于直观对比两段音频的频谱形状。',
    hint: '横轴时间·纵轴频率，颜色越亮能量越高',
  },
  f0: {
    tip: 'F0 基频是声带振动的基本频率，即人耳感知的「音高」，单位 Hz。男声通常 80~180Hz、女声 160~300Hz。曲线起伏反映语调变化（升降调）。蓝线=被测、橙线=参考；两线越重合说明音高与语调越一致，明显偏移或抖动可能提示音质劣化或音色失真。空白段为静音/非浊音，属正常。',
    hint: '音高随时间变化（Hz），两线重合=音高语调一致；空白=静音',
  },
  centroid: {
    tip: '频谱质心是各频率按能量加权的平均频率，近似描述声音的「明亮度/暗沉度」，单位 Hz。值越高能量越集中在高频（明亮、尖锐），越低越偏中低频（沉闷、浑厚）。对比被测与参考：曲线整体接近说明音色亮度一致；被测偏高可能偏刺耳，偏低可能发闷。',
    hint: '声音明暗度（Hz），越高越亮越尖锐、越低越沉闷',
  },
};

/** 生成带 ⓘ 提示的小标题 */
function _compareSub(title, hintKey) {
  const h = _COMPARE_HINTS[hintKey];
  if (!h) return `<div class="compare-sub">${title}</div>`;
  return `<div class="compare-sub">${title}
    <i class="bi bi-info-circle-fill compare-tip-icon" title="${_escapeHtml(h.tip)}"></i>
  </div>
  <div class="compare-hint">${_escapeHtml(h.hint)}</div>`;
}

function renderComparePanel(container, data) {
  if (!data || data.available === false) {
    container.innerHTML = `<div class="subj-compare-panel"><div class="compare-error"><i class="bi bi-info-circle"></i> 特征暂不可用${data && data.reason ? '：' + _escapeHtml(data.reason) : ''}</div></div>`;
    return;
  }
  const featLabel = data.feature === 'ssl' ? 'wav2vec2 SSL' : 'MFCC';
  const hasDiff = data.frame_sim && data.frame_sim.length;
  const diffRegions = hasDiff ? _diffRegions(data.frame_sim) : [];
  const W = 100; // SVG viewBox 宽（百分比基准）
  let html = `<div class="subj-compare-panel">
    <div class="compare-head">
      <span class="compare-title"><i class="bi bi-graph-up"></i> 音频特征对比</span>
      <span class="compare-feature-tag">对齐特征：${featLabel}</span>
    </div>
    <div class="compare-intro">以下为样本与参考音频的客观特征对比，仅供辅助参考，不影响您的打分。将鼠标移到各特征标题的 <i class="bi bi-info-circle-fill"></i> 上可查看说明。</div>`;

  // 差异红条（逐帧相似度低于阈值的区段标红；波形已在播放器中显示，此处不重复）
  if (hasDiff) {
    html += `<div class="compare-wave-block">
      ${_compareSub('差异区段', 'diff')}
      <svg class="diff-bar" viewBox="0 0 100 6" preserveAspectRatio="none">
        ${diffRegions.map(r => `<rect x="${(r.start * 100).toFixed(2)}" y="0" width="${((r.end - r.start) * 100).toFixed(2)}" height="6" fill="rgba(255,0,0,${r.opacity})" />`).join('')}
      </svg>
    </div>`;
  }

  // mel 频谱热力图
  if (data.mel_db_test || data.mel_db_ref) {
    html += `<div class="compare-mel-row">
      <div class="compare-mel-cell">${_compareSub('被测 mel 频谱', 'mel')}<canvas class="mel-canvas" data-mel="test"></canvas></div>
      <div class="compare-mel-cell">${_compareSub('参考 mel 频谱', 'mel')}<canvas class="mel-canvas" data-mel="ref"></canvas></div>
    </div>`;
  }

  // F0 / 频谱质心 / 滚降 曲线
  const curves = [];
  if (data.f0_test || data.f0_ref) {
    const all = [...(data.f0_test || []), ...(data.f0_ref || [])].filter(v => v != null && !isNaN(v));
    const mn = all.length ? Math.min(...all) : 60, mx = all.length ? Math.max(...all) : 500;
    curves.push({ title: 'F0 基频轨迹', hintKey: 'f0', test: data.f0_test, ref: data.f0_ref, mn, mx });
  }
  if (data.spectral_test || data.spectral_ref) {
    const ct = (data.spectral_test || {}).centroid, cr = (data.spectral_ref || {}).centroid;
    if (ct || cr) {
      const all = [...(ct || []), ...(cr || [])].filter(v => v != null);
      const mn = all.length ? Math.min(...all) : 0, mx = all.length ? Math.max(...all) : 1;
      curves.push({ title: '频谱质心', hintKey: 'centroid', test: ct, ref: cr, mn, mx });
    }
  }
  if (curves.length) {
    html += `<div class="compare-curves">${curves.map(c => `
      <div class="compare-curve-cell">
        ${_compareSub(c.title, c.hintKey)}
        <svg class="compare-curve" viewBox="0 0 100 30" preserveAspectRatio="none">
          ${_curveSvg(c.test, '#667eea', 100, 30, c.mn, c.mx)}
          ${_curveSvg(c.ref, '#e67e22', 100, 30, c.mn, c.mx)}
        </svg>
      </div>`).join('')}</div>`;
  }
  html += `<div class="compare-legend"><span style="color:#667eea">━ 被测</span> <span style="color:#e67e22">━ 参考</span></div>`;
  html += `</div>`;
  container.innerHTML = html;
  // 绘制 mel canvas
  container.querySelectorAll('.mel-canvas').forEach(cv => {
    const tag = cv.dataset.mel;
    _melCanvas(cv, tag === 'test' ? data.mel_db_test : data.mel_db_ref);
  });
}

function renderMushraTrial(area, exp, trial) {
  const st = _listenState;
  const cfg = exp.config || {};
  const showWave = cfg.show_waveform !== false;
  const showNames = cfg.show_condition_names;
  const ref = trial.reference;
  const conds = trial.conditions;

  // 参考播放器
  let html = `<div class="mb-2"><div class="text-muted small mb-1"><i class="bi bi-info-circle"></i> 先听参考，再逐个播放条件并打分（0=差，100=优）。</div>`;
  if (ref) html += playerHtml('subj-mushra-ref', true);
  html += `</div><hr class="my-2"><div class="text-muted small mb-2">条件评分</div>`;

  // 每个条件一行：播放器 + 右侧水平滑块
  conds.forEach((c, i) => {
    html += `<div class="mushra-row locked" data-idx="${i}" data-stim="${c.stimulus_id}">
      <div class="mushra-row-player">${playerHtml(`subj-mc-${i}`, false)}</div>
      <div class="mushra-row-score">
        <div class="mushra-row-name">${showNames ? _escapeHtml(c.label) : `条件 ${i + 1}`}</div>
        <input type="range" class="mushra-slider-h" min="0" max="100" value="100" data-idx="${i}">
        <div class="mushra-row-value">— <span class="mushra-row-grade"></span></div>
        <div class="mushra-row-ticks"><div class="mushra-row-ticks-inner">${MUSHRA_GRADES.map(g => `<span style="left:${g.v}%;color:${g.color}">${g.label}</span>`).join('')}</div></div>
      </div>
    </div>`;
  });

  area.innerHTML = html;

  // 参考播放器
  if (ref) makePlayer('subj-mushra-ref', ref.audio_url, { label: ref.label || '参考', roleTag: { cls: 'ref', text: '参考' }, showWave });

  // 条件播放器 + 滑块启用约束
  const played = new Array(conds.length).fill(false);
  conds.forEach((c, i) => {
    makePlayer(`subj-mc-${i}`, c.audio_url, {
      label: showNames ? c.label : `条件 ${i + 1}`, roleTag: { cls: 'cond', text: `C${i + 1}` }, showWave,
      onPlay: () => {
        played[i] = true;
        const row = document.querySelector(`.mushra-row[data-idx="${i}"]`);
        if (row) row.classList.remove('locked');
        _setMushraValue(i);
        checkMushraReady();
      },
    });
  });

  // 滑块联动
  document.querySelectorAll('.mushra-slider-h').forEach(sl => {
    sl.oninput = () => {
      _setMushraValue(sl.dataset.idx);
      checkMushraReady();
    };
  });

  // 恢复已有评分（回改）：每个条件恢复分数并解锁
  conds.forEach((c, i) => {
    const prev = findAnswer(trial.trial_index, c.stimulus_id);
    if (prev && prev.score != null) {
      played[i] = true;
      const row = document.querySelector(`.mushra-row[data-idx="${i}"]`);
      if (row) row.classList.remove('locked');
      const sl = document.querySelector(`.mushra-slider-h[data-idx="${i}"]`);
      if (sl) sl.value = prev.score;
      _setMushraValue(i);
    }
  });
  checkMushraReady();

  function _setMushraValue(i) {
    const sl = document.querySelector(`.mushra-slider-h[data-idx="${i}"]`);
    if (!sl) return;
    const row = document.querySelector(`.mushra-row[data-idx="${i}"]`);
    const valEl = row && row.querySelector('.mushra-row-value');
    if (!valEl) return;
    const v = Number(sl.value);
    const g = mushraGrade(v);
    valEl.innerHTML = `${v} <span class="mushra-row-grade" style="color:${g.color};background:${g.color}1f">${g.label}</span>`;
    valEl.style.color = g.color;
    sl.style.color = g.color;
  }

  function checkMushraReady() {
    const allPlayed = played.every(Boolean);
    if (allPlayed) enableNext('');
    else disableNext('');
  }
  checkMushraReady();
  setupNextBtn(trial, () => {
    // 批量提交本屏所有条件评分
    const answers = conds.map((c, i) => ({
      trial_index: trial.trial_index,
      stimulus_id: c.stimulus_id,
      score: Number(document.querySelector(`.mushra-slider-h[data-idx="${i}"]`).value),
    }));
    return submitAnswersBatch(answers);
  });
}

// ── ABX / 偏好 ──────────────────────────────────────
function renderAbxTrial(area, exp, trial) {
  const st = _listenState;
  const cfg = exp.config || {};
  // 注意：用 condA/condB 命名条件音频，避免下方 forEach(btn => ...) 的按钮
  // 变量 b 遮蔽 condition b——曾经因此导致 (xIsA?a:b).stimulus_id 取到按钮元素
  // 的 undefined 属性，stimulus_id 缺失触发后端 422。
  const condA = trial.conditions[0], condB = trial.conditions[1];
  // 作答标识用 B 的 stimulus_id（与历史数据幂等键一致）
  const xStimulusId = condB.stimulus_id;

  let html = `<div class="row g-2 mb-2">
      <div class="col-md-6">${playerHtml('subj-abx-a', false)}</div>
      <div class="col-md-6">${playerHtml('subj-abx-b', false)}</div>
    </div>
    <div class="text-center text-muted small mt-1">比较 A 与 B，选择你更喜欢的</div>`;

  let opts = ['更喜欢 A', '更喜欢 B'];
  if (cfg.unforced) opts.push(cfg.unforced);
  html += `<div class="abx-choice-group" id="subj-abx-choices">
    ${opts.map(o => `<button class="abx-choice" data-choice="${_escapeHtml(o)}">${_escapeHtml(o)}</button>`).join('')}
  </div>`;

  area.innerHTML = html;

  // 先播后评：A、B 均需播放过才能作答（与其他类型一致）
  let playedA = false, playedB = false, t0 = Date.now();
  const bothPlayed = () => playedA && playedB;
  const updateGate = () => {
    if (!bothPlayed()) { disableNext('请先听完 A 与 B 再选择'); }
  };
  makePlayer('subj-abx-a', condA.audio_url, {
    label: 'A', roleTag: { cls: 'cond', text: 'A' },
    onPlay: () => { if (!playedA) { playedA = true; t0 = Date.now(); } updateGate(); },
  });
  makePlayer('subj-abx-b', condB.audio_url, {
    label: 'B', roleTag: { cls: 'cond', text: 'B' },
    onPlay: () => { if (!playedB) { playedB = true; } updateGate(); },
  });

  disableNext('请先听完 A 与 B 再选择');

  // 恢复已有选择（回改）：已有作答视为已听过，解锁选择
  const prev = findAnswer(trial.trial_index, xStimulusId);
  if (prev && prev.choice) {
    playedA = playedB = true;
    const sel = document.querySelector(`#subj-abx-choices .abx-choice[data-choice="${CSS.escape(prev.choice)}"]`);
    if (sel) sel.classList.add('selected');
    enableNext('已记录，点击下一屏继续');
  }

  document.querySelectorAll('#subj-abx-choices .abx-choice').forEach(btn => {
    btn.onclick = async () => {
      if (!bothPlayed()) { showToast('请先听完 A 与 B 再选择', 'error'); return; }
      document.querySelectorAll('#subj-abx-choices .abx-choice').forEach(x => x.classList.remove('selected'));
      btn.classList.add('selected');
      const choice = btn.dataset.choice;
      const ok = await submitAnswer({
        trial_index: trial.trial_index,
        stimulus_id: xStimulusId,
        choice,
        response_time_ms: Date.now() - t0,
      });
      if (ok) enableNext('已记录，点击下一屏继续');
    };
  });
  setupNextBtn(trial);
}

// ── 下一屏按钮 ─────────────────────────────────────
function setupNextBtn(trial, customSubmit) {
  const btn = $('subj-next-btn');
  btn.onclick = async () => {
    if (customSubmit) {
      const ok = await customSubmit();
      if (ok === false) return;
    }
    const st = _listenState;
    if (!st) return;
    // 推进进度并持久化
    await listenApi(`/api/subjective/listen/${st.exp.experiment_id}/progress`, {
      method: 'POST', body: { session_id: st.sessionId, current_trial: st.idx + 1 },
    }).catch(() => {});
    st.idx++;
    saveListenProgress();
    if (st.idx >= st.trials.length) finishListen();
    else renderListenBoard();
  };
}

async function submitAnswer(answer) {
  const st = _listenState;
  if (!st) return false;
  if (!st.sessionId) {
    // 会话尚未建立（如进入听音时 start/resume 失败但打分板已渲染）。
    // 此时提交必被后端 422（session_id 必填），先拦截并提示，避免无意义请求。
    showToast('会话未就绪，请返回实验列表重新进入', 'error');
    return false;
  }
  try {
    await listenApi(`/api/subjective/listen/${st.exp.experiment_id}/answer`, {
      method: 'POST', body: { session_id: st.sessionId, ...answer },
    });
    _upsertAnswer(st, answer);
    return true;
  } catch (e) {
    showToast('提交失败: ' + e.message, 'error');
    return false;
  }
}

async function submitAnswersBatch(answers) {
  const st = _listenState;
  if (!st) return false;
  if (!st.sessionId) {
    showToast('会话未就绪，请返回实验列表重新进入', 'error');
    return false;
  }
  try {
    await listenApi(`/api/subjective/listen/${st.exp.experiment_id}/answer/batch`, {
      method: 'POST', body: { session_id: st.sessionId, answers },
    });
    answers.forEach(a => _upsertAnswer(st, a));
    return true;
  } catch (e) {
    showToast('提交失败: ' + e.message, 'error');
    return false;
  }
}

async function finishListen() {
  const st = _listenState;
  if (!st) return;
  destroyPlayers();
  try {
    await listenApi(`/api/subjective/listen/${st.exp.experiment_id}/finish`, {
      method: 'POST', body: { session_id: st.sessionId },
    });
    clearListenProgress(st.exp.experiment_id, st.sessionId);
    $('subj-listen-board').innerHTML = `<div class="subj-board text-center py-5">
      <i class="bi bi-check-circle text-success" style="font-size:3rem"></i>
      <h4 class="mt-3">听音完成！</h4>
      <p class="text-muted">感谢参与，您的 ${st.answers.length} 条作答已提交。</p>
      <button class="btn btn-outline-primary mt-3" id="subj-reedit-btn"><i class="bi bi-pencil"></i> 返回修改</button>
      <button class="btn btn-outline-secondary mt-3 ms-2" id="subj-done-exit-btn"><i class="bi bi-arrow-left"></i> 返回实验列表</button>
    </div>`;
    const reedit = $('subj-reedit-btn');
    if (reedit) reedit.onclick = () => reopenListen();
    const exit = $('subj-done-exit-btn');
    if (exit) exit.onclick = () => {
      _listenState = null;
      const listBox = $('subj-listen-list');
      if (listBox) listBox.classList.remove('d-none');
      $('subj-listen-board').innerHTML = '';
      loadExpList();
    };
  } catch (e) {
    showToast('完成提交失败: ' + e.message, 'error');
  }
}

async function reopenListen() {
  const st = _listenState;
  if (!st) return;
  try {
    await listenApi(`/api/subjective/listen/${st.exp.experiment_id}/reopen`, {
      method: 'POST', body: { session_id: st.sessionId },
    });
    // 进入回改态：开放跳跃导航
    st.reopened = true;
    // 回到最后一屏，便于从后往前调整
    st.idx = Math.min(st.idx, st.trials.length - 1);
    if (st.idx < 0) st.idx = 0;
    saveListenProgress();
    renderListenBoard();
    showToast('已返回修改，调整后再次走到末尾即重新提交', 'info');
  } catch (e) {
    showToast('返回修改失败: ' + e.message, 'error');
  }
}

// ======================== 结果分析 ========================
let _resultCharts = [];

// ── 浅色高端图表主题（与网页渐变主题协调）──
const _SUBJ_CHART = {
  accent: '#667eea',       // 主强调（品牌蓝紫）
  accent2: '#764ba2',      // 次强调（误差线/包络）
  grid: 'rgba(102,126,234,.08)',
  axis: '#e9ebf5',
  tick: '#8a8aa0',
  title: '#2c2c40',
  // 排名渐变停点（高分→低分）：青 → 黄绿 → 琥珀 → 红橙
  _stops: [[34,211,238],[163,230,53],[251,191,36],[248,113,113]],
};

// 按数值在 [vmin,vmax] 区间映射排名渐变色，返回 'rgb(r,g,b)'。
function _rankColor(value, vmin, vmax) {
  if (vmax <= vmin) return _rgb(_SUBJ_CHART._stops[1]);
  let t = (value - vmin) / (vmax - vmin);       // 高分→1（青），低分→0（红）
  t = Math.min(1, Math.max(0, t));
  // 翻转：高分对应亮端（stops[0] 青）
  t = 1 - t;
  const stops = _SUBJ_CHART._stops;
  const seg = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(seg));
  const f = seg - i;
  const a = stops[i], b = stops[i + 1];
  return _rgb([Math.round(a[0] + (b[0]-a[0])*f),
               Math.round(a[1] + (b[1]-a[1])*f),
               Math.round(a[2] + (b[2]-a[2])*f)]);
}
function _rgb(c) { return `rgb(${c[0]},${c[1]},${c[2]})`; }

// 统一注入 Chart.js scales 默认样式，减少重复配置。
function _chartScaleOpts(axis, title) {
  return {
    title: title ? { display: true, text: title, color: _SUBJ_CHART.title,
                     font: { weight: '600', size: 12 } } : { display: false },
    grid: { color: axis === 'x' ? _SUBJ_CHART.grid : 'rgba(102,126,234,.05)' },
    border: { color: _SUBJ_CHART.axis, display: true },
    ticks: { color: _SUBJ_CHART.tick, font: { size: 11 } },
  };
}

// 胶囊式 95%CI 误差线 + 柱端数值标签插件（实例级注入，不污染全局 Chart）。
// dataset 上可设：errorBar:[[errLow,errHigh],...]（误差）、
//                 valueLabel:true（柱端标签）、labelFmt:(v,raw)=>string。
const _errorBarPlugin = {
  id: 'subjErrorBar',
  afterDatasetsDraw(chart) {
    const horizontal = chart.options.indexAxis === 'y';
    const { ctx } = chart;
    chart.data.datasets.forEach((ds, di) => {
      const meta = chart.getDatasetMeta(di);
      if (meta.hidden) return;
      const eb = ds.errorBar;
      const wantLabel = ds.valueLabel;
      const fmt = ds.labelFmt;
      const errColor = ds.errorBarColor || _SUBJ_CHART.accent2;
      (ds.data || []).forEach((raw, idx) => {
        const bar = meta.data[idx];
        if (!bar) return;
        // ── 误差线 ──
        if (eb && eb[idx]) {
          const [lo, hi] = eb[idx];
          if (lo > 0 || hi > 0) {
            const val = chart.scales[horizontal ? 'x' : 'y'].getPixelForValue(raw);
            const pLo = chart.scales[horizontal ? 'x' : 'y'].getPixelForValue(raw - lo);
            const pHi = chart.scales[horizontal ? 'x' : 'y'].getPixelForValue(raw + hi);
            ctx.save();
            ctx.strokeStyle = errColor;
            ctx.fillStyle = 'rgba(118,75,162,.12)';
            ctx.lineWidth = 1.8;
            const cap = 7;
            if (horizontal) {
              const y = bar.y;
              const x0 = Math.min(pLo, pHi), x1 = Math.max(pLo, pHi);
              ctx.beginPath();
              ctx.roundRect ? ctx.roundRect(x0, y - cap/2, x1 - x0, cap, 3) :
                ctx.rect(x0, y - cap/2, x1 - x0, cap);
              ctx.fill();
              ctx.beginPath(); ctx.moveTo(x0, y - cap/2); ctx.lineTo(x0, y + cap/2);
              ctx.moveTo(x1, y - cap/2); ctx.lineTo(x1, y + cap/2);
              ctx.moveTo(x0, y); ctx.lineTo(x1, y);
              ctx.stroke();
            } else {
              const x = bar.x;
              const y0 = Math.min(pLo, pHi), y1 = Math.max(pLo, pHi);
              ctx.beginPath();
              ctx.roundRect ? ctx.roundRect(x - cap/2, y0, cap, y1 - y0, 3) :
                ctx.rect(x - cap/2, y0, cap, y1 - y0);
              ctx.fill();
              ctx.beginPath(); ctx.moveTo(x - cap/2, y0); ctx.lineTo(x + cap/2, y0);
              ctx.moveTo(x - cap/2, y1); ctx.lineTo(x + cap/2, y1);
              ctx.moveTo(x, y0); ctx.lineTo(x, y1);
              ctx.stroke();
            }
            ctx.restore();
          }
        }
        // ── 柱端数值标签 ──
        if (wantLabel) {
          const text = fmt ? fmt(raw, idx) : String(raw);
          ctx.save();
          ctx.font = '600 11px Inter, sans-serif';
          ctx.fillStyle = '#2c2c40';
          ctx.textBaseline = 'middle';
          if (horizontal) {
            ctx.textAlign = 'left';
            const pad = 4;
            const tx = bar.x + pad, ty = bar.y;
            const w = ctx.measureText(text).width + 8;
            ctx.fillStyle = 'rgba(255,255,255,.72)';
            ctx.beginPath();
            ctx.roundRect ? ctx.roundRect(tx - 2, ty - 9, w, 18, 4) :
              ctx.rect(tx - 2, ty - 9, w, 18);
            ctx.fill();
            ctx.fillStyle = '#2c2c40';
            ctx.fillText(text, tx + 2, ty);
          } else {
            ctx.textAlign = 'center';
            ctx.fillText(text, bar.x, bar.y - 8);
          }
          ctx.restore();
        }
      });
    });
  }
};

async function subjShowResult(expId, name) {
  $('subj-result-title').textContent = name;
  $('subj-result-body').innerHTML = '<div class="text-center py-4"><div class="spinner-border" role="status"></div></div>';
  $('subj-result-export-btn').onclick = async () => {
    try {
      // 用 fetch 带 Authorization 头下载（window.open 无法带自定义头，会 401）
      const resp = await api(apiUrl(`/api/subjective/experiments/${expId}/results/export`), { raw: true });
      const blob = await resp.blob();
      // 从响应头取文件名，回退用默认名
      let fname = `主观评测报表_${expId.slice(0, 8)}.pdf`;
      const cd = resp.headers.get('content-disposition');
      if (cd) {
        const m = cd.match(/filename\*?=(?:UTF-8'')?["']?([^"';\n]+)/i);
        if (m) fname = decodeURIComponent(m[1]);
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = fname;
      document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(url);
    } catch (e) { showToast('导出失败: ' + e.message, 'error'); }
  };
  new bootstrap.Modal($('subj-result-modal')).show();
  _resultCharts.forEach(c => { try { c.destroy(); } catch (_) {} });
  _resultCharts = [];
  try {
    const res = await api(apiUrl(`/api/subjective/experiments/${expId}/results`));
    renderResultBody(res, expId);
  } catch (e) {
    $('subj-result-body').innerHTML = `<div class="alert alert-danger">加载结果失败: ${e.message}</div>`;
  }
}

function renderResultBody(res, expId) {
  const body = $('subj-result-body');
  if (!res.sessions) {
    body.innerHTML = '<div class="text-muted text-center py-4">暂无完成的听音会话</div>';
    return;
  }
  let html = `<div class="subj-result-cards">
    <div class="stat-card"><div class="stat-value">${res.sessions}</div><div class="stat-label">完成会话</div></div>
    <div class="stat-card"><div class="stat-value">${res.listeners}</div><div class="stat-label">听音人</div></div>
    <div class="stat-card"><div class="stat-value">${res.total_answers}</div><div class="stat-label">作答数</div></div>
  </div>`;
  const cond = res.per_condition || {};
  const labels = Object.keys(cond);
  const isDetect = res.type === 'detection';
  if (labels.length) {
    if (isDetect) {
      html += `<div class="subj-chart-box"><h6>检出率曲线（丢包率 → 检出「有异常」比例）</h6><canvas id="subj-chart-detect" height="160"></canvas></div>`;
    } else if (res.type !== 'abx') {
      html += `<div class="subj-chart-box"><h6>各条件得分统计（均值 ± 95%CI）</h6><canvas id="subj-chart-cond" height="120"></canvas></div>`;
      html += `<div class="subj-chart-box"><h6>得分分布（min / Q1 / 中位数 / Q3 / max 五数）</h6><canvas id="subj-chart-box" height="120"></canvas></div>`;
    } else {
      html += `<div class="subj-chart-box"><h6>各配对选择比例</h6><canvas id="subj-chart-cond" height="140"></canvas></div>`;
    }
  }
  // 异常检测结论：虚警率 + 两个阈值
  if (isDetect && res.extra && res.extra.detection) {
    const det = res.extra.detection;
    const fa = det.false_alarm_rate;
    const t50 = det.threshold_50 || {};
    const td1 = det.threshold_d1 || {};
    const t50txt = t50.plr != null ? `${t50.plr}%` : (t50.note || '—');
    const td1txt = td1.plr != null ? `${td1.plr}%` : (td1.note || '—');
    html += `<div class="alert alert-success"><i class="bi bi-bullseye"></i>
      <b>感知阈值结论</b>：虚警率（0% 丢包误报）= <b>${(fa * 100).toFixed(1)}%</b>。
      50% 检出率阈值（表面感知）≈ <b>${t50txt}</b>；
      d'=1 阈值（稳健工程门限，约 76% 检出率扣除虚警）≈ <b>${td1txt}</b>。
      <div class="form-text text-muted small mt-1">建议将无线丢包率控制在 d'=1 阈值以下，可确保多数用户感知不到异常。</div>
    </div>`;
  }
  if (res.extra && res.extra.hidden_reference) {
    const hr = res.extra.hidden_reference;
    html += `<div class="alert alert-info"><i class="bi bi-shield-check"></i> 隐藏参考得分均值: <b>${hr.mean}</b> (n=${hr.n})。应接近 100，偏低则相关听音人数据可疑。</div>`;
  }
  if (res.extra && res.extra.abx_overall) {
    const o = res.extra.abx_overall;
    const dist = Object.entries(o.counts || {}).map(([k, v]) => `${_escapeHtml(k)}: ${v} (${(((o.proportions || {})[k] || 0) * 100).toFixed(0)}%)`).join('，');
    html += `<div class="alert alert-info"><i class="bi bi-bar-chart"></i> 偏好选择总体分布（${res.total_answers} 次作答）：<b>${dist}</b></div>`;
  }
  // Bradley-Terry 偏好能力排行（仅 preference/ab 模式）：比单纯计数更稳健，
  // 能估计未直接配对的音频间相对偏好（缩减配对设计下尤其有价值）
  if (res.extra && res.extra.bradley_terry) {
    const bt = res.extra.bradley_terry;
    const ranking = bt.ranking || [];
    if (ranking.length) {
      // 冠军高亮：直接点明最受偏好的音频，实验者第一眼可见结论
      const top = ranking[0];
      const runnerUp = ranking[1];
      let champHtml = '';
      if (top && runnerUp && top.ability > runnerUp.ability) {
        champHtml = `<div class="subj-champion-card">
          <div class="subj-champion-badge"><i class="bi bi-trophy-fill"></i> 最受偏好</div>
          <div class="subj-champion-name">${_escapeHtml(top.label)}</div>
          <div class="subj-champion-meta">偏好能力值 ${top.ability >= 0 ? '+' : ''}${top.ability.toFixed(3)}　·　对局 ${top.wins}胜 ${top.losses}负</div>
        </div>`;
      } else if (top) {
        champHtml = `<div class="subj-champion-card">
          <div class="subj-champion-badge"><i class="bi bi-trophy-fill"></i> 并列最优</div>
          <div class="subj-champion-name">${ranking.filter(r => r.ability === top.ability).map(r => _escapeHtml(r.label)).join('、')}</div>
          <div class="subj-champion-meta">多个音频偏好能力值相同，无明显最优</div>
        </div>`;
      }
      html += champHtml;
      // 横向条形图：按能力值排序，最佳置顶，比表格更直观
      html += `<div class="subj-chart-box"><h6><i class="bi bi-bar-chart-line"></i> 偏好能力排行（Bradley-Terry 对数能力值，越高越受偏好）</h6>
        <canvas id="subj-chart-bt" height="${Math.max(80, ranking.length * 36)}"></canvas>
        <div class="form-text text-muted small mt-1">能力值为对数尺度（均值 0），由所有成对比较经 Bradley-Terry 模型拟合得出，比单纯计数更稳健，且能间接估计未直接配对音频间的相对偏好。条形越长越受偏好。</div>
      </div>`;
    }
  }
  // 胜率矩阵热力图：每对音频的直接对比，颜色越绿表示行音频越压制列音频
  if (res.extra && res.extra.win_matrix) {
    const wm = res.extra.win_matrix;
    const items = wm.items || [];
    if (items.length > 1) {
      const cells = items.map(a => `<tr><td class="wm-rowhead"><b>${_escapeHtml(a)}</b></td>` +
        items.map(b => {
          if (a === b) return '<td class="wm-diag">—</td>';
          const w = (wm.matrix[a] || {})[b] || 0;
          const l = (wm.matrix[b] || {})[a] || 0;
          const total = w + l;
          if (total === 0) return '<td class="wm-na">·</td>';
          const rate = w / total;
          // 胜率映射柔和色：0=红粉, 0.5=浅灰, 1=品牌绿；文字色按底色亮度自适应
          const bg = `rgb(${Math.round(255 - rate * 173)},${Math.round(120 + rate * 76)},${Math.round(127 - rate * 111)})`;
          const lum = (0.299 * (255 - rate * 173) + 0.587 * (120 + rate * 76) + 0.114 * (127 - rate * 111));
          const fg = lum > 180 ? '#3a3a4a' : '#fff';
          return `<td class="wm-cell" style="background:${bg};color:${fg}" title="${_escapeHtml(a)} 胜 ${_escapeHtml(b)}：${w}/${total}">${w}/${total}</td>`;
        }).join('') + '</tr>').join('');
      html += `<div class="subj-chart-box"><h6><i class="bi bi-grid-3x3"></i> 胜率矩阵（行 vs 列，单元格为行音频胜次/总对局数）</h6>
        <div class="table-responsive"><table class="table table-sm table-bordered wm-table">
          <thead><tr><th></th>${items.map(b => `<th class="wm-colhead">${_escapeHtml(b)}</th>`).join('')}</tr></thead>
          <tbody>${cells}</tbody>
        </table></div>
        <div class="form-text text-muted small mt-1">读法：单元格「行音频」对「列音频」的胜次/对局数。颜色越绿表示行音频越占优，越红越劣势，· 表示该对未直接比较。</div>
      </div>`;
    }
  }
  const ll = Object.keys(res.per_listener || {});
  if (ll.length) {
    html += `<div class="subj-chart-box"><h6>听音人评分尺度（个人均值 / 标准差 / 作答数）</h6><canvas id="subj-chart-listener" height="100"></canvas></div>`;
  }
  // ── 听音人一致性 ICC（仅得分型且有计算结果时）──
  if (res.type !== 'abx' && res.extra && res.extra.icc) {
    const icc = res.extra.icc;
    const v = icc.icc;
    const ratingCls = v < 0.5 ? 'subj-icc-bad' : v < 0.75 ? 'subj-icc-mid' : v < 0.9 ? 'subj-icc-good' : 'subj-icc-excellent';
    const tip = v < 0.5 ? '听音人间排序分歧较大，结果可靠性低，建议增加听音人或复核异常者。'
              : v < 0.75 ? '相对一致性中等，结果基本可信，可关注异常听音人。'
              : v < 0.9 ? '听音人相对一致性良好，结果可信。'
              : '听音人高度一致，结果非常可靠。';
    const form = icc.form || 'ICC(C,1)';
    html += `<div class="subj-chart-box subj-icc-box">
      <h6><i class="bi bi-people-fill"></i> 听音人相对一致性（ICC）</h6>
      <div class="subj-icc-row">
        <div class="subj-icc-value ${ratingCls}">${v.toFixed(3)}</div>
        <div class="subj-icc-meta">
          <span class="subj-icc-badge ${ratingCls}">${_escapeHtml(icc.rating)}</span>
          <span class="text-muted small">${icc.n_listeners} 位听音人 · ${icc.n_conditions} 个条件 · ${_escapeHtml(form)}</span>
        </div>
      </div>
      <div class="form-text text-muted small mt-2">${tip} 采用相对一致性口径（${_escapeHtml(form)}），只看听音人对各音频的排序是否一致，忽略偏严/偏松的绝对分差异。ICC 越接近 1 越一致；&lt;0.5 为差，0.5–0.75 中，0.75–0.9 好，&gt;0.9 优。</div>
    </div>`;
  }
  // ── 异常听音人提示（仅有标记时显示）──
  if (res.extra && res.extra.listener_flags && res.extra.listener_flags.length) {
    const items = res.extra.listener_flags.map(f =>
      `<li><b>${_escapeHtml(f.listener_id)}</b>（均值 ${f.mean}，std ${f.std}）：${f.flags.map(_escapeHtml).join('；')}</li>`
    ).join('');
    html += `<div class="alert alert-warning subj-flags-alert">
      <i class="bi bi-exclamation-triangle-fill"></i> <b>以下听音人评分可能异常，建议复核：</b>
      <ul class="mb-0 mt-1">${items}</ul>
    </div>`;
  }
  const isAbx = res.type === 'abx';
  const detailHead = isAbx
    ? `<thead><tr><th>听音人</th><th>配对(A vs B)</th><th>选择</th><th>耗时(s)</th></tr></thead>`
    : `<thead><tr><th>听音人</th><th>试次</th><th>样本</th><th>得分/选择</th><th>耗时(s)</th></tr></thead>`;
  html += `<div class="subj-chart-box"><h6>逐条明细</h6>
    <div class="table-responsive" style="max-height:340px">
      <table class="table table-sm table-bordered subj-detail-table">
        ${detailHead}
        <tbody id="subj-detail-tbody"></tbody>
      </table>
    </div>
    <div id="subj-detail-pager"></div></div>`;
  body.innerHTML = html;

  if (labels.length && isDetect) {
    drawDetectionChart(labels, cond, res.extra && res.extra.detection);
  } else if (labels.length && res.type !== 'abx') {
    drawCondChart(labels, cond);
    drawBoxChart(labels, cond);
  } else if (labels.length && res.type === 'abx') {
    drawAbxChart(labels, cond);
  }
  if (ll.length) drawListenerChart(ll, res.per_listener);
  if (res.extra && res.extra.bradley_terry && (res.extra.bradley_terry.ranking || []).length) {
    drawBtChart(res.extra.bradley_terry.ranking);
  }
  loadDetailTable(expId);
}

// ── 异常检测检出率曲线 ──────────────────────────────
function drawDetectionChart(labels, cond, det) {
  const ctx = $('subj-chart-detect');
  if (!ctx || !window.Chart) return;
  // 按 plr 升序排列条件
  const items = labels.map(lbl => ({ lbl, st: cond[lbl], plr: (cond[lbl] && cond[lbl].plr != null) ? cond[lbl].plr : null }))
    .filter(it => it.plr != null)
    .sort((a, b) => a.plr - b.plr);
  if (!items.length) return;
  const xLabels = items.map(it => it.plr + '%');
  const hitData = items.map(it => +(it.st.hit_rate * 100).toFixed(1));
  const dpData = items.map(it => +it.st.d_prime.toFixed(2));
  const fa = det ? det.false_alarm_rate : 0;
  const datasets = [{
    label: '检出率 (%)', data: hitData, borderColor: '#dc2626', backgroundColor: 'rgba(220,38,38,.12)',
    fill: true, tension: 0.3, pointRadius: 5, pointHoverRadius: 7, yAxisID: 'y',
  }];
  if (dpData.some(v => v !== 0)) {
    datasets.push({
      label: "d' (敏感度)", data: dpData, borderColor: '#2563eb', backgroundColor: 'rgba(37,99,235,.1)',
      borderDash: [6, 4], tension: 0.3, pointRadius: 4, yAxisID: 'y1',
    });
  }
  _resultCharts.push(new Chart(ctx, {
    type: 'line',
    data: { labels: xLabels, datasets },
    options: {
      responsive: true,
      plugins: {
        legend: { display: true },
        tooltip: { callbacks: { afterLabel: () => `虚警率 ${(fa * 100).toFixed(1)}%` } },
        annotation: false,
      },
      scales: {
        x: { title: { display: true, text: '丢包率 (%)' } },
        y: { title: { display: true, text: '检出率 (%)' }, min: 0, max: 100, position: 'left' },
        y1: { title: { display: true, text: "d'" }, position: 'right', grid: { drawOnChartArea: false } },
      },
    },
  }));
}

function drawBtChart(ranking) {
  const ctx = $('subj-chart-bt');
  if (!ctx || !window.Chart) return;
  // 横向条形图：ranking 已按 ability 降序，最佳置顶。
  // 能力值正负分色：正→青绿端、负→红橙端；第 1 名金色描边与冠军卡片呼应。
  const labels = ranking.map(r => r.label);
  const data = ranking.map(r => r.ability);
  const amax = Math.max(...data.map(Math.abs)) || 1;
  const bgColors = data.map(a => {
    // 正值映射到渐变亮端（青），负值映射到暗端（红橙），0 取中段灰绿
    const t = Math.abs(a) / amax;
    return _rankColor(a >= 0 ? t : -t, -1, 1);
  });
  _resultCharts.push(new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: '偏好能力值',
        data,
        backgroundColor: bgColors.map(c => c.replace('rgb', 'rgba').replace(')', ',.9)')),
        borderColor: ranking.map((r, i) => i === 0 ? '#f59e0b' : 'rgba(102,126,234,.25)'),
        borderWidth: ranking.map((r, i) => i === 0 ? 2 : 1),
        borderRadius: 6,
        borderSkipped: false,
        valueLabel: true,
        labelFmt: (v, i) => {
          const r = ranking[i];
          return `${v >= 0 ? '+' : ''}${v.toFixed(2)} (${r.wins}胜${r.losses}负)`;
        },
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { afterLabel: (it) => {
          const r = ranking[it.dataIndex];
          return `对局 ${r.n} 次：${r.wins} 胜 ${r.losses} 负`;
        } } },
      },
      scales: {
        x: _chartScaleOpts('x', '偏好能力值（对数尺度，均值 0）'),
        y: _chartScaleOpts('y', ''),
      },
    },
    plugins: [_errorBarPlugin],
  }));
}

// 明细表分页：避免一次性渲染数百行 DOM 导致结果页卡顿
const _DETAIL_PAGE_SIZE = 20;
let _detailRows = [];
let _detailType = '';
let _detailPage = 1;

function _renderDetailRow(r) {
  const rt = r.response_time_ms != null ? (r.response_time_ms / 1000).toFixed(1) : '';
  if (_detailType === 'abx') {
    const pair = (r.a_label && r.b_label) ? `${_escapeHtml(r.a_label)} vs ${_escapeHtml(r.b_label)}` : (r.trial_group ? `配对 ${_escapeHtml(r.trial_group)}` : _escapeHtml(r.stimulus_id || ''));
    const choice = _escapeHtml(r.choice || '');
    return `<tr><td>${_escapeHtml(r.listener_id || '')}</td><td>${pair}</td><td>${choice}</td><td>${rt}</td></tr>`;
  }
  // val 可能来自作答 choice / dimensions 拼接串，统一转义避免 DOM 注入
  let val = r.score != null ? String(r.score) : _escapeHtml(r.choice || '');
  if (r.dimensions) val = Object.entries(r.dimensions).map(([k, v]) => `${_escapeHtml(k)}:${_escapeHtml(String(v))}`).join(' ');
  const tidx = r.trial_index != null ? r.trial_index + 1 : '';
  return `<tr><td>${_escapeHtml(r.listener_id || '')}</td><td>${tidx}</td><td>${_escapeHtml(r.stimulus_id || '')}</td><td>${val}</td><td>${rt}</td></tr>`;
}

function _renderDetailPage() {
  const tb = $('subj-detail-tbody');
  if (!tb) return;
  const total = _detailRows.length;
  const totalPages = Math.max(1, Math.ceil(total / _DETAIL_PAGE_SIZE));
  if (_detailPage > totalPages) _detailPage = totalPages;
  if (_detailPage < 1) _detailPage = 1;
  const start = (_detailPage - 1) * _DETAIL_PAGE_SIZE;
  const slice = _detailRows.slice(start, start + _DETAIL_PAGE_SIZE);
  tb.innerHTML = slice.map(_renderDetailRow).join('');
  // 分页控件
  const pager = $('subj-detail-pager');
  if (pager) {
    pager.innerHTML = `<div class="d-flex align-items-center justify-content-between flex-wrap gap-2 mt-2">
      <span class="text-muted small">共 ${total} 条，第 ${_detailPage}/${totalPages} 页</span>
      <div class="btn-group btn-group-sm">
        <button class="btn btn-outline-secondary subj-detail-prev" ${_detailPage <= 1 ? 'disabled' : ''}>上一页</button>
        <button class="btn btn-outline-secondary subj-detail-next" ${_detailPage >= totalPages ? 'disabled' : ''}>下一页</button>
      </div>
    </div>`;
    const prev = pager.querySelector('.subj-detail-prev');
    const next = pager.querySelector('.subj-detail-next');
    if (prev) prev.onclick = () => { if (_detailPage > 1) { _detailPage--; _renderDetailPage(); } };
    if (next) next.onclick = () => { if (_detailPage < totalPages) { _detailPage++; _renderDetailPage(); } };
  }
}

async function loadDetailTable(expId) {
  try {
    const det = await api(apiUrl(`/api/subjective/experiments/${expId}/results/detail`));
    _detailRows = det.rows || [];
    _detailType = det.type || '';
    _detailPage = 1;
    _renderDetailPage();
  } catch (e) {
    // 明细加载失败给出可见反馈，不再静默吞掉
    const tb = $('subj-detail-tbody');
    if (tb) tb.innerHTML = `<tr><td colspan="5" class="text-center text-danger">明细加载失败：${_escapeHtml(e.message || '未知错误')}</td></tr>`;
  }
}

function drawCondChart(labels, cond) {
  const ctx = $('subj-chart-cond');
  if (!ctx || !window.Chart) return;
  // 按均值降序（最佳置顶，与 PDF 一致）
  const order = labels.slice().sort((a, b) => (cond[b].mean || 0) - (cond[a].mean || 0));
  const data = order.map(l => cond[l].mean || 0);
  const errLow = order.map(l => Math.max(0, (cond[l].mean || 0) - (cond[l].ci_low || 0)));
  const errHigh = order.map(l => (cond[l].ci_high || 0) - (cond[l].mean || 0));
  const vmin = Math.min(...data), vmax = Math.max(...data);
  _resultCharts.push(new Chart(ctx, {
    type: 'bar',
    data: { labels: order, datasets: [{
      label: '均值 (95%CI)', data,
      backgroundColor: data.map(v => _rankColor(v, vmin, vmax).replace('rgb', 'rgba').replace(')', ',.9)')),
      borderColor: data.map(v => _rankColor(v, vmin, vmax)),
      borderWidth: 1,
      borderRadius: 6,
      borderSkipped: false,
      errorBar: errLow.map((lo, i) => [lo, errHigh[i]]),
      valueLabel: true,
      labelFmt: (v, i) => `${v.toFixed(2)} ±${((errLow[i] + errHigh[i]) / 2).toFixed(2)}`,
    }] },
    options: {
      indexAxis: 'y',
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { afterLabel: (i) => {
          const c = cond[order[i.dataIndex]];
          const iqr = c.q1 != null && c.q3 != null ? `，IQR=${c.iqr}` : '';
          return `n=${c.n}，std=${c.std}，95%CI:[${c.ci_low}, ${c.ci_high}]，Q1=${c.q1 ?? '—'}，Q3=${c.q3 ?? '—'}${iqr}`;
        } } },
      },
      scales: {
        x: _chartScaleOpts('x', '均值（含 95% 置信区间）'),
        y: _chartScaleOpts('y', ''),
      },
    },
    plugins: [_errorBarPlugin],
  }));
}

function drawBoxChart(labels, cond) {
  const ctx = $('subj-chart-box');
  if (!ctx || !window.Chart) return;
  // 五数分布柱（min/Q1/中位数/Q3/max）并排，直观呈现分布离散度与离群倾向。
  // 注意：显示标签（中文）与 cond 里的数据键（英文）需分开；q1/q3 可能为 null（n<2）。
  const mk = (label, key, color, border) => ({
    label, data: labels.map(l => cond[l][key] ?? null),
    backgroundColor: color, borderColor: border, borderWidth: 1,
    borderRadius: 5, borderSkipped: false,
  });
  _resultCharts.push(new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        mk('最小值', 'min', 'rgba(148,163,184,.45)', 'rgba(148,163,184,.7)'),
        mk('Q1', 'q1', 'rgba(148,163,184,.7)', 'rgba(100,116,139,1)'),
        mk('中位数', 'median', 'rgba(102,126,234,.9)', 'rgba(90,111,214,1)'),
        mk('Q3', 'q3', 'rgba(82,196,26,.7)', 'rgba(60,160,16,1)'),
        mk('最大值', 'max', 'rgba(82,196,26,.45)', 'rgba(60,160,16,.7)'),
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { position: 'top', labels: { color: _SUBJ_CHART.tick, font: { size: 11 } } },
        tooltip: { callbacks: { label: (i) => i.raw == null ? null : `${i.dataset.label}: ${i.raw}` } },
      },
      scales: {
        x: _chartScaleOpts('x', ''),
        y: _chartScaleOpts('y', '得分'),
      },
    },
  }));
}

function drawAbxChart(labels, cond) {
  const ctx = $('subj-chart-cond');
  if (!ctx || !window.Chart) return;
  const choices = new Set();
  labels.forEach(l => Object.keys(cond[l].counts || {}).forEach(c => choices.add(c)));
  const ch = Array.from(choices);
  // 品牌渐变三色：首选项蓝紫、次琥珀、弃权/其它灰
  const palette = ['rgba(102,126,234,.88)', 'rgba(245,158,11,.85)', 'rgba(148,163,184,.8)'];
  const borderP = ['rgba(90,111,214,1)', 'rgba(217,119,6,1)', 'rgba(100,116,139,1)'];
  const datasets = ch.map((c, i) => ({
    label: c,
    data: labels.map(l => (cond[l].proportions || {})[c] || 0),
    backgroundColor: palette[i % 3],
    borderColor: borderP[i % 3],
    borderWidth: 1,
    borderRadius: 4,
    borderSkipped: false,
  }));
  _resultCharts.push(new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets },
    options: {
      responsive: true,
      plugins: {
        legend: { position: 'top', labels: { color: _SUBJ_CHART.tick, font: { size: 11 } } },
        tooltip: { callbacks: { afterLabel: (it) => {
          const c = cond[labels[it.dataIndex]];
          const cnt = (c.counts || {})[it.dataset.label] || 0;
          return `${cnt}/${c.n} 次`;
        } } },
      },
      scales: {
        x: { ..._chartScaleOpts('x', ''), stacked: true },
        y: { ..._chartScaleOpts('y', '比例'), stacked: true, beginAtZero: true, max: 1,
             ticks: { color: _SUBJ_CHART.tick, font: { size: 11 }, callback: v => (v * 100) + '%' } },
      },
    },
  }));
}

function drawListenerChart(labels, perListener) {
  const ctx = $('subj-chart-listener');
  if (!ctx || !window.Chart) return;
  // 均值柱（排名渐变色）+ 95%CI 胶囊误差线为主；std/作答数移入 tooltip，画面更干净。
  const data = labels.map(l => perListener[l].mean || 0);
  const errLow = labels.map(l => Math.max(0, (perListener[l].mean || 0) - (perListener[l].ci_low || 0)));
  const errHigh = labels.map(l => (perListener[l].ci_high || 0) - (perListener[l].mean || 0));
  const vmin = Math.min(...data), vmax = Math.max(...data);
  _resultCharts.push(new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets: [{
      label: '个人均值 (95%CI)', data,
      backgroundColor: data.map(v => _rankColor(v, vmin, vmax).replace('rgb', 'rgba').replace(')', ',.9)')),
      borderColor: data.map(v => _rankColor(v, vmin, vmax)),
      borderWidth: 1,
      borderRadius: 6,
      borderSkipped: false,
      errorBar: errLow.map((lo, i) => [lo, errHigh[i]]),
      valueLabel: true,
      labelFmt: v => v.toFixed(2),
    }] },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { afterLabel: (i) => {
          const l = labels[i.dataIndex], s = perListener[l];
          return `std=${s.std}, 作答=${s.answers || s.n}, 95%CI:[${s.ci_low}, ${s.ci_high}]`;
        } } },
      },
      scales: {
        x: _chartScaleOpts('x', ''),
        y: _chartScaleOpts('y', '个人评分均值'),
      },
    },
    plugins: [_errorBarPlugin],
  }));
}

// ======================== 初始化 ========================
function init() {
  document.querySelectorAll('#subj-subnav .btn').forEach(b => {
    b.onclick = () => switchView(b.dataset.subjView);
  });
  $('subj-new-exp-btn')?.addEventListener('click', openNewExp);
  $('subj-exp-type')?.addEventListener('change', e => { renderTypeConfig(e.target.value); renderStimEditor(); });
  $('subj-exp-save-btn')?.addEventListener('click', saveExp);
  // 文件选择后清空 value，允许同一/不同文件多次重复上传（与 mos/ref 上传区一致）
  $('subj-stim-file-input')?.addEventListener('change', e => {
    uploadStimFiles(e.target.files);
    e.target.value = '';
  });
  // 上传区支持拖拽（与 mos/ref 上传区一致）
  const stimZone = $('subj-stim-upload-zone');
  const stimInput = $('subj-stim-file-input');
  if (stimZone && stimInput) {
    stimZone.addEventListener('dragover', e => { e.preventDefault(); stimZone.classList.add('dragover'); });
    stimZone.addEventListener('dragleave', () => stimZone.classList.remove('dragover'));
    stimZone.addEventListener('drop', e => {
      e.preventDefault();
      stimZone.classList.remove('dragover');
      const files = Array.from(e.dataTransfer.files).filter(f =>
        /\.(wav|mp3|flac|ogg|m4a)$/i.test(f.name));
      if (files.length) uploadStimFiles(files);
    });
  }
  $('subj-listen-refresh')?.addEventListener('click', loadListenList);
  // 默认加载实验管理列表（否则刷新后列表为空，需切换视图才触发）。
  // 但管理列表需 admin 认证，未登录时跳过，避免页面一加载就报「未授权」
  // 打断未登录用户（听音人打开网站时仍是登录页）。
  if (getToken()) {
    switchView('mgmt');
  } else {
    // 未登录：默认展示听音视图（免认证），不触发管理列表
    switchView('listen');
  }
}

// 暴露给 inline onclick
window.subjActivate = subjActivate;
window.subjClose = subjClose;
window.subjEdit = subjEdit;
window.subjRename = subjRename;
window.subjShowResult = subjShowResult;
window.subjDelete = subjDelete;
// 暴露列表刷新，供 app.js 认证成功后统一补载（修复 token 过期时首次加载 401 导致列表空白）
window.subjRefresh = loadExpList;

/**
 * 登录成功后的统一同步入口（app.js 在 handleLogin / checkAuth 通过后调用）。
 * 修复「登录后进入主观测评页仍显示未授权」：页面初次加载时未登录，
 * 听音视图残留了 401 的失败提示，登录成功后按身份切到正确子视图并补载数据，
 * 无需用户手动刷新页面。
 */
function onAuthChange(user) {
  const isAdmin = !!(user && user.is_admin);
  if (isAdmin) {
    // 管理员：实验列表已由 app.js 的 loadAllData→subjRefresh 补载，
    // 这里仅负责把可见子视图从残留 401 提示的听音视图切回实验管理
    switchView('mgmt', { silent: true });
  } else {
    // 普通听音人：听音视图在未登录时只渲染了占位文案，登录后补载实验列表
    switchView('listen');
  }
}
window.subjOnAuthChange = onAuthChange;

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
})();
