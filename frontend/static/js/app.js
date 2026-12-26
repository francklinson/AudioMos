/* ===================== AudioMOS 前端应用 ===================== */

// ======================== 工具函数 ========================
const $ = id => document.getElementById(id);
const qs = (s, c) => (c || document).querySelector(s);
const qsa = (s, c) => (c || document).querySelectorAll(s);

// 任务列表分页
const MOS_PAGE_SIZE = 10;           // 每页条数
let _mosAllTasks = [];              // 全量任务（最新在前）
let _mosPage = 1;                   // 当前页码
let _mosPrevTaskIds = null;         // 上一轮轮询的任务ID集合（用于检测新任务）

function formatTime(t) {
  if (!t || isNaN(t)) return '00:00';
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function formatSize(bytes) {
  if (!bytes) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  let i = 0;
  let size = bytes;
  while (size >= 1024 && i < units.length - 1) { size /= 1024; i++; }
  return `${size.toFixed(i > 0 ? 1 : 0)} ${units[i]}`;
}

function formatDate(ts) {
  if (!ts) return '-';
  const d = new Date(ts);
  return `${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

/** 把秒数格式化为人类可读时长，如 1m 23s / 45s / 2.1s */
function formatDuration(sec) {
  if (sec == null || isNaN(sec)) return '-';
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return s > 0 ? `${m}m ${s}s` : `${m}m`;
}

function statusBadge(status) {
  const map = {
    completed: '<span class="badge badge-status-completed">已完成</span>',
    processing: '<span class="badge badge-status-processing">处理中</span>',
    failed: '<span class="badge badge-status-failed">失败</span>',
    pending: '<span class="badge badge-status-pending">排队中</span>',
    queued: '<span class="badge badge-status-queued">排队中</span>',
  };
  return map[status] || `<span class="badge bg-secondary">${status}</span>`;
}

function shortId(id) { return id ? id.slice(0, 8) : ''; }

// ======================== Toast ========================
function showToast(msg, type = 'info') {
  let container = $('toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toast-container';
    container.className = 'toast-container';
    document.body.appendChild(container);
  }
  const icons = { success: 'bi-check-circle-fill', error: 'bi-x-circle-fill', warning: 'bi-exclamation-triangle-fill', info: 'bi-info-circle-fill' };
  const el = document.createElement('div');
  el.className = `toast-custom ${type}`;
  el.innerHTML = `<i class="bi ${icons[type] || icons.info}"></i> ${msg}`;
  container.appendChild(el);
  setTimeout(() => { el.style.opacity = '0'; el.style.transition = 'opacity .3s'; setTimeout(() => el.remove(), 300); }, 3000);
}

// ======================== API ========================
// token 存取用 try/catch 容错：浏览器隐私/追踪保护可能拦截 localStorage，
// 拦截时返回 null（用户需重新登录），不抛异常、不中断流程。
function getToken() { try { return localStorage.getItem('token'); } catch (_) { return null; } }
function setToken(t) { try { localStorage.setItem('token', t); } catch (_) {} }
function clearToken() { try { localStorage.removeItem('token'); } catch (_) {} }

function getAuthHeaders() {
  const t = getToken();
  return t ? { 'Authorization': `Bearer ${t}` } : {};
}

async function api(path, opts = {}) {
  const { body, formData, method = 'GET', raw } = opts;
  const headers = { ...(opts.headers || {}) };
  if (!formData) {
    headers['Content-Type'] = 'application/json';
  }
  Object.assign(headers, getAuthHeaders());
  // 确保方法大写
  const meth = method.toUpperCase();
  const resp = await fetch(path, {
    method: meth,
    headers,
    body: formData ? body : (body ? JSON.stringify(body) : undefined),
  });
  if (resp.status === 401) {
    clearToken();
    // 不在此处自动跳转——让 checkAuth 或调用者处理，避免轮询时意外退出
    throw new Error('未授权');
  }
  if (!resp.ok) {
    let msg = `请求失败 (${resp.status})`;
    try { const e = await resp.json(); msg = e.detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  if (raw) return resp;
  const text = await resp.text();
  return text ? JSON.parse(text) : null;
}

function apiUrl(path) { return path; }

// ======================== 音频令牌（短时效，避免登录 JWT 进 URL） ========================
// wavesurfer/<audio> 无法设请求头，需把令牌以 ?token= 嵌入 URL。直接用登录 JWT 会经
// 访问日志/Referer/历史记录泄露长效凭证，故先用登录 JWT 调 /auth/audio-token 换取
// 30 秒过期的 scope=audio 受限令牌，再拼入 URL。带本地缓存与到期前刷新。
let _audioToken = null;
let _audioTokenExp = 0;
let _audioTokenReq = null;
async function getAudioToken() {
  const now = Date.now();
  // 余 5 秒缓冲，避免拼入 URL 时刚好过期
  if (_audioToken && now < _audioTokenExp - 5000) return _audioToken;
  // 单飞：同一时刻多个播放器并发渲染只发一次换 token 请求，避免请求风暴
  if (!_audioTokenReq) {
    _audioTokenReq = (async () => {
      try {
        const data = await api(apiUrl('/api/auth/audio-token'));
        _audioToken = data.token;
        _audioTokenExp = Date.now() + (data.expires_in || 30) * 1000;
      } finally {
        _audioTokenReq = null;
      }
    })();
  }
  await _audioTokenReq;
  return _audioToken;
}
async function withAudioTokenUrl(path) {
  const tok = await getAudioToken();
  const sep = path.includes('?') ? '&' : '?';
  return `${path}${sep}token=${encodeURIComponent(tok || '')}`;
}

// ======================== 认证 ========================
// CAS 启用时登录页文案切换；非管理员隐藏管理操作按钮（admin-only）
let _authModeLoaded = false;

async function loadAuthConfig() {
  if (_authModeLoaded) return;
  try {
    const cfg = await fetch(apiUrl('/api/auth/config')).then(r => r.ok ? r.json() : null);
    if (!cfg) return;
    const casEnabled = !!cfg.cas_enabled;
    const subtitle = $('login-subtitle');
    const footer = $('login-footer-text');
    if (casEnabled) {
      if (subtitle) subtitle.textContent = '请使用 TP-LINK 内网账号登录';
      if (footer) footer.textContent = '使用公司 CAS 账号（邮箱前缀）登录';
      const userInput = $('username-input');
      if (userInput) userInput.placeholder = 'CAS 账号（邮箱前缀）';
    }
    _authModeLoaded = true;
  } catch (_) { /* 免认证接口失败时不阻塞登录 */ }
}

function applyAdminVisibility(isAdmin) {
  state.user = state.user || {};
  state.user.is_admin = isAdmin;
  document.querySelectorAll('.admin-only').forEach(el => {
    el.classList.toggle('d-none', !isAdmin);
  });
}

function showApp(show) {
  // 隐藏加载状态
  const loading = $('loading-section');
  if (loading) loading.classList.add('d-none');

  $('login-section').classList.toggle('d-none', show);
  $('login-section').classList.toggle('d-flex', !show);
  $('app-section').classList.toggle('d-none', !show);
}

let _authing = false;

/**
 * 带超时的 fetch 封装：超过 timeoutMs 毫秒则 reject
 */
function fetchWithTimeout(url, options = {}, timeoutMs = 8000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  return fetch(url, { ...options, signal: controller.signal }).finally(() => clearTimeout(timer));
}

function checkAuth() {
  if (_authing) return;
  const token = getToken();
  if (token) {
    _authing = true;

    // 有 token 时立即显示主页面，避免"验证会话中..."闪烁
    showApp(true);

    const fallbackTimer = setTimeout(() => {
      if (_authing) {
        _authing = false;
        showToast('与服务器连接超时，部分功能可能不可用', 'error');
      }
    }, 8000);

    api(apiUrl('/api/auth/me')).then(user => {
      clearTimeout(fallbackTimer);
      state.user = user;
      $('user-display').textContent = user.display_name || user.username;
      applyAdminVisibility(!!user.is_admin);
      loadAllData();
      // 主观评测：登录态确认后同步子视图，修复首屏未登录残留「未授权」、
      // 登录后仍显示旧错误提示的问题（用户此前须手动刷新才恢复）
      if (window.subjOnAuthChange) window.subjOnAuthChange(user);
    }).catch((err) => {
      clearTimeout(fallbackTimer);
      // 区分认证错误和网络错误
      if (err.name === 'AbortError' || err.message === '未授权') {
        // 401 或超时 → 清除 token，踢回登录页
        clearToken();
        showApp(false);
        showToast(err.name === 'AbortError' ? '连接服务器超时，请重新登录' : '登录已过期，请重新登录', 'error');
      } else {
        // 网络错误 — 已在主页面，保留界面，后台重试
        showToast('连接服务器失败 (' + err.message + ')', 'error');
        setTimeout(() => { _authing = false; checkAuth(); }, 3000);
        return;
      }
    }).finally(() => { if (_authing) _authing = false; });
  } else {
    showApp(false);
  }
}

async function handleLogin(e) {
  e.preventDefault();
  e.stopPropagation();

  // 手动验证：确保字段非空
  const username = $('username-input').value.trim();
  const password = $('password-input').value;
  if (!username || !password) {
    showToast('请输入用户名和密码', 'warning');
    return;
  }

  const btn = $('login-btn');
  const text = $('login-btn-text');
  const spinner = $('login-spinner');
  btn.disabled = true;
  text.textContent = '登录中...';
  spinner.classList.remove('d-none');
  try {
    const params = new URLSearchParams();
    params.append('username', username);
    params.append('password', password);
    const data = await fetchWithTimeout(apiUrl('/api/auth/login'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: params.toString(),
    }, 10000);
    if (!data.ok) {
      let msg = '用户名或密码错误';
      try { const e = await data.json(); msg = e.detail || msg; } catch (_) {}
      throw new Error(msg);
    }
    const result = await data.json();
    setToken(result.access_token);
    showToast('登录成功', 'success');
    checkAuth();
  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    btn.disabled = false;
    text.textContent = '登录';
    spinner.classList.add('d-none');
  }
}

function handleLogout() {
  api(apiUrl('/api/auth/logout'), { method: 'POST' }).catch(() => {});
  clearToken();
  showApp(false);
  showToast('已退出登录', 'info');
}

// ======================== 全局状态 ========================
const state = {
  user: null,
  mosPollTimer: null,
  mosPrevStats: { total: -1, completed: -1, processing: -1 },
  mosWsConnections: {},       // { taskId: WebSocket }
  mosStepNames: {             // 进度步骤名称映射
    'uploading': '上传文件中',
    'matching': '匹配参考音频',
    'splitting': '切分音频',
    'computing': '计算MOS得分',
    'generating': '生成报告',
    'done': '处理完成',
  },
  mosStepOrder: ['uploading', 'matching', 'splitting', 'computing', 'generating', 'done'],
  _pollInterval: 5000,        // 默认轮询间隔
};

// ======================== 页面初始化数据加载 ========================
function loadAllData() {
  loadMosTasks();
  loadRefAudioList();
  // 主观评测列表：认证成功后补载。修复打开页面时 token 过期→首次加载 401
  // 导致"实验管理"列表空白、且登录后不会自动重载的问题。
  if (window.subjRefresh) window.subjRefresh();
}

// ==================== MOS 评分 ====================
let mosFiles = [];
const _DNSMOSC_PRO_KEYS = ['dnsmosc_nisqa', 'dnsmosc_bvcc', 'dnsmosc_tencent', 'dnsmospro_nisqa', 'dnsmospro_bvcc', 'dnsmospro_vcc2018'];
// 默认只勾 dnsmospro_bvcc（拾音器实验补测 |r|=0.833，全场第二强单指标）；
// 其余 5 个子指标 |r| 0.37~0.61 低于现有默认集中位数，横向对比场景手动勾选。
const _DNSMOSC_PRO_DEFAULT = ['dnsmospro_bvcc'];
let mosMetrics = ['pesq', 'stoi', 'sisdr', 'wer', 'tcf', 'dnsmos', 'nisqa', 'scoreq', 'utmos', ..._DNSMOSC_PRO_DEFAULT];
const MOS_ALL_METRICS = ['pesq', 'stoi', 'sisdr', 'wer', 'tcf', 'dnsmos', 'nisqa', 'scoreq', 'utmos', 'snr_metrics', ..._DNSMOSC_PRO_KEYS];
const MOS_REF_METRICS = ['pesq', 'stoi', 'sisdr', 'wer', 'tcf'];
const MOS_DEFAULT_METRICS = ['pesq', 'stoi', 'sisdr', 'wer', 'tcf', 'dnsmos', 'nisqa', 'scoreq', 'utmos', ..._DNSMOSC_PRO_DEFAULT];
// 音乐质量指标
const MUSIC_ALL_METRICS = ['visqol', 'peaq', 'mf0', 'ab_pq', 'ab_cu', 'peaq_adv', 'songeval', 'band', 'note'];
const MUSIC_DEFAULT_METRICS = ['visqol', 'peaq', 'mf0', 'ab_pq'];
let mosAudioType = 'voice';

function initMosPage() {
  // 上传区域（文件 input 用 absolute 覆盖层，直接点它即可打开选择器，不加额外 click 防止冲突）
  const zone = $('mos-upload-zone');
  const input = $('mos-file-input');
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    handleMosFiles(e.dataTransfer.files);
  });
  input.addEventListener('change', () => handleMosFiles(input.files));

  // 指标配置
  $('mos-toggle-config').addEventListener('click', () => {
    const pane = $('mos-metrics-config');
    const btn = $('mos-toggle-config');
    pane.classList.toggle('d-none');
    btn.innerHTML = pane.classList.contains('d-none') ? '<i class="bi bi-gear"></i> 展开' : '<i class="bi bi-gear"></i> 收起';
  });

  qsa('.mos-metric').forEach(cb => cb.addEventListener('change', updateMosMetrics));
  $('mos-select-all').addEventListener('click', () => { qsa('.mos-metric').forEach(c => c.checked = true); updateMosMetrics(); });
  $('mos-deselect-all').addEventListener('click', () => { qsa('.mos-metric').forEach(c => c.checked = false); updateMosMetrics(); });
  // 页面加载即同步一次摘要徽章/计数（HTML 里的 badge 初始 class 是硬编码的全高亮，
  // 与收敛后的默认勾选集不一致——此前默认=全量时恰好掩盖了这个问题）
  updateMosMetrics();
  $('mos-reset-default').addEventListener('click', () => {
    const defaults = mosAudioType === 'music' ? MUSIC_DEFAULT_METRICS : MOS_DEFAULT_METRICS;
    qsa('.mos-metric').forEach(c => c.checked = defaults.includes(c.value));
    updateMosMetrics();
  });

  // 音频类型切换：人声 ↔ 音乐（互斥显示指标组）
  qsa('input[name="mos-audio-type"]').forEach(radio => radio.addEventListener('change', () => {
    mosAudioType = radio.value;
    const isMusic = mosAudioType === 'music';
    $('mos-music-group').classList.toggle('d-none', !isMusic);
    $('mos-voice-groups').classList.toggle('d-none', isMusic);
    // 切换到对应类型的默认勾选
    const defaults = isMusic ? MUSIC_DEFAULT_METRICS : MOS_DEFAULT_METRICS;
    qsa('.mos-metric').forEach(c => c.checked = defaults.includes(c.value));
    updateMosMetrics();
  }));

  $('mos-submit-btn').addEventListener('click', uploadMosFiles);
}

function handleMosFiles(files) {
  mosFiles = Array.from(files).filter(f => /\.(wav|mp3)$/i.test(f.name));
  const skipped = files.length - mosFiles.length;
  if (skipped > 0) showToast(`已过滤 ${skipped} 个非音频文件`, 'warning');
  updateMosSubmitBtn();
}

function updateMosMetrics() {
  mosMetrics = [];
  // 只收集当前音频类型可见的指标（音乐/人声互斥）
  const scope = mosAudioType === 'music' ? '#mos-music-group ' : '#mos-voice-groups ';
  qsa(scope + '.mos-metric:checked').forEach(cb => mosMetrics.push(cb.value));
  // 更新标签显示
  qsa('#mos-metrics-summary .badge').forEach(b => {
    const m = b.dataset.metric;
    b.classList.toggle('bg-primary', mosMetrics.includes(m));
    b.classList.toggle('bg-secondary', !mosMetrics.includes(m));
  });
  // 更新分组卡片右侧已选计数
  const refKeys = MOS_REF_METRICS;
  const norefKeys = MOS_ALL_METRICS.filter(k => !refKeys.includes(k));
  const refChecked = refKeys.filter(k => mosMetrics.includes(k)).length;
  const norefChecked = norefKeys.filter(k => mosMetrics.includes(k)).length;
  const refBadge = $('mos-ref-count'); if (refBadge) refBadge.textContent = `${refChecked}/${refKeys.length}`;
  const norefBadge = $('mos-noref-count'); if (norefBadge) norefBadge.textContent = `${norefChecked}/${norefKeys.length}`;
  // 有参考指标被勾选时，摘要区常驻提示（用户可能未展开配置面板）
  const refHint = $('mos-ref-hint');
  if (refHint) refHint.classList.toggle('d-none', refChecked === 0);
  updateMosSubmitBtn();
}

function updateMosSubmitBtn() {
  const btn = $('mos-submit-btn');
  const text = $('mos-submit-text');
  if (mosFiles.length === 0) {
    btn.disabled = true;
    text.textContent = '请选择音频文件';
  } else if (mosMetrics.length === 0) {
    btn.disabled = true;
    text.textContent = '请至少选择一项计算指标';
  } else {
    btn.disabled = false;
    text.textContent = `开始上传并处理 (${mosFiles.length} 个文件)`;
  }
}

async function uploadMosFiles() {
  const btn = $('mos-submit-btn');
  btn.disabled = true;
  $('mos-submit-text').textContent = '上传处理中...';
  const fileCount = mosFiles.length;
  try {
    // 先上传
    const fd = new FormData();
    mosFiles.forEach(f => fd.append('files', f));
    if (mosMetrics.length > 0) fd.append('metrics', JSON.stringify(mosMetrics));
    fd.append('audio_type', mosAudioType);
    const uploadResult = await api(apiUrl('/api/mos/upload'), { method: 'POST', formData: true, body: fd });
    const taskId = uploadResult.task_id;
    if (!taskId) throw new Error('后端未返回任务ID');
    // 启动处理
    await api(apiUrl(`/api/mos/process/${taskId}`), { method: 'POST' });
    mosFiles = [];
    $('mos-file-input').value = '';
    updateMosSubmitBtn();
    // 等待任务列表刷新后再提示
    await loadMosTasks();
    showToast(`已提交任务，正在处理 ${fileCount} 个文件`, 'success');
  } catch (err) {
    showToast('上传失败: ' + err.message, 'error');
    updateMosSubmitBtn();
  }
}

async function loadMosTasks() {
  try {
    const data = await api(apiUrl('/api/mos/tasks'));
    const tasks = data.tasks || data || [];
    renderMosTasks(tasks);
    updateMosStats(tasks);
    return tasks;
  } catch (_) { return []; }
}

/** 判断任务是否为处理中/排队中 */
function _isActiveTask(t) {
  return t.status === 'processing' || t.status === 'pending' || t.status === 'queued';
}

/** 构建单个任务卡片的HTML */
function _buildMosTaskHtml(t) {
  const status = t.status || 'pending';
  const progress = t.progress || 0;
  // 优先使用后端返回的 file_summary，降级到文件名列表
  const fileSummary = t.file_summary || (
    t.files ? (Array.isArray(t.files) ? t.files.join(', ') : t.files) :
    (t.file_name || '')
  );
  const fileCount = t.file_count || 0;
  const isProcessing = _isActiveTask(t);
  const msg = t.message || '';
  const stepMatch = msg.match(/^\[(\w+)\](.+)/);
  const stepDesc = stepMatch ? stepMatch[2].trim() : msg;

  // 丰富信息：耗时 / 指标 / 综合得分摘要
  const durationStr = formatDuration(t.duration_seconds);
  const metricNames = Array.isArray(t.metric_names) ? t.metric_names : [];
  const metricStr = metricNames.length ? `${metricNames.length}项: ${metricNames.join('、')}` : '';
  const sc = t.score_summary;
  const scoreStr = sc ? `均分 ${sc.avg}（${sc.min}~${sc.max}，${sc.count}文件）` : '';

  const metaParts = [`创建: ${formatDate(t.created_at || t.create_time)}`];
  if (t.duration_seconds != null) metaParts.push(`耗时: ${durationStr}`);
  if (metricStr) metaParts.push(metricStr);
  // 参考匹配情况：未检索到参考的文件自动走无参考计算
  const rms = t.ref_match_summary;
  if (rms) {
    metaParts.push(rms.unmatched > 0
      ? `参考匹配: ${rms.matched}/${rms.matched + rms.unmatched}`
      : '参考匹配: 全部命中');
  }

  return `<div class="task-item" id="mos-task-${t.task_id}">
    <div class="task-header">
      <div class="task-info">
        <div class="task-title">
          <span class="task-file-count badge bg-secondary me-1">${fileCount}个文件</span>
          ${t.audio_type === 'music' ? '<span class="badge bg-info-subtle text-info-emphasis border border-info me-1"><i class="bi bi-music-note-beamed"></i> 音乐</span>' : ''}
          <span class="task-file">${_escapeHtml(fileSummary)}</span>
        </div>
        <div class="task-meta text-muted small">
          ${metaParts.join(' · ')}
        </div>
        ${scoreStr ? `<div class="task-score small"><span class="badge bg-success-subtle text-success-emphasis">综合得分 ${scoreStr}</span></div>` : ''}
      </div>
      <div class="task-actions">
        ${statusBadge(status)}
        ${status === 'completed' ? `<button class="btn btn-sm btn-outline-info" onclick="showMosResult('${t.task_id}')"><i class="bi bi-eye"></i> 查看</button>
          <button class="btn btn-sm btn-outline-success" onclick="downloadMosResult('${t.task_id}')"><i class="bi bi-download"></i> 下载</button>` : ''}
        <button class="btn btn-sm btn-outline-danger" onclick="deleteMosTask('${t.task_id}')"><i class="bi bi-trash"></i></button>
      </div>
    </div>
    ${isProcessing ? `<div class="mt-2 progress-wrap">
      <div class="progress progress-enhanced" style="height:8px">
        <div class="progress-bar progress-bar-striped progress-bar-animated" style="width:${progress}%"></div>
        <span class="progress-percent">${progress}%</span>
      </div>
    </div>
    <div class="progress-detail" id="mos-progress-detail-${shortId(t.task_id)}">
      <div class="progress-step active">
        <span class="step-icon"><div class="spinner-border spinner-sm" role="status"></div></span>
        <span>${_escapeHtml(stepDesc || '处理中...')}</span>
      </div>
    </div>` : ''}
    <div class="task-detail small text-muted">${t.message && !stepMatch ? _escapeHtml(t.message) : ''}</div>
  </div>`;
}

/** 增量更新已存在的任务卡片的进度和状态（不替换DOM） */
function _updateMosTaskElement(el, t) {
  const taskId = el.id.replace('mos-task-', '');
  const status = t.status || 'pending';
  const progress = t.progress || 0;
  const msg = t.message || '';
  const stepMatch = msg.match(/^\[(\w+)\](.+)/);
  const stepDesc = stepMatch ? stepMatch[2].trim() : msg;

  // 1. 更新状态徽章
  const badgeContainer = el.querySelector('.task-actions');
  if (badgeContainer) {
    const oldBadge = badgeContainer.querySelector('.badge');
    const newBadgeHtml = statusBadge(status);
    if (!oldBadge || oldBadge.outerHTML !== newBadgeHtml) {
      if (oldBadge) oldBadge.outerHTML = newBadgeHtml;
      else badgeContainer.insertAdjacentHTML('afterbegin', newBadgeHtml);
    }
  }

  // 2. 更新/移除查看/下载按钮（状态切换时：processing→completed 或反之）
  const hasViewBtn = el.querySelector('.btn-outline-info');
  const shouldHaveViewBtn = status === 'completed';
  if (shouldHaveViewBtn && !hasViewBtn) {
    const actionsDiv = el.querySelector('.task-actions');
    if (actionsDiv) {
      // 在删除按钮之前插入查看/下载按钮，保持 DOM 顺序一致性
      const delBtn = actionsDiv.querySelector('.btn-outline-danger');
      if (delBtn) {
        delBtn.insertAdjacentHTML('beforebegin',
          `<button class="btn btn-sm btn-outline-info" onclick="showMosResult('${taskId}')"><i class="bi bi-eye"></i> 查看</button>
         <button class="btn btn-sm btn-outline-success" onclick="downloadMosResult('${taskId}')"><i class="bi bi-download"></i> 下载</button>`);
      } else {
        actionsDiv.insertAdjacentHTML('beforeend',
          `<button class="btn btn-sm btn-outline-info" onclick="showMosResult('${taskId}')"><i class="bi bi-eye"></i> 查看</button>
         <button class="btn btn-sm btn-outline-success" onclick="downloadMosResult('${taskId}')"><i class="bi bi-download"></i> 下载</button>`);
      }
    }
  } else if (!shouldHaveViewBtn && hasViewBtn) {
    // 从completed变成非completed（罕见但处理）
    const btns = el.querySelectorAll('.btn-outline-info, .btn-outline-success');
    btns.forEach(b => b.remove());
  }

  // 3. 更新进度条
  const progressWrap = el.querySelector('.progress-wrap');
  if (status === 'processing' || status === 'pending') {
    if (!progressWrap) {
      // 尚未有进度条 → 插入
      const detailDiv = el.querySelector('.task-detail');
      const newWrap = document.createElement('div');
      newWrap.className = 'mt-2 progress-wrap';
      newWrap.innerHTML = `<div class="progress progress-enhanced" style="height:8px">
        <div class="progress-bar progress-bar-striped progress-bar-animated" style="width:${progress}%"></div>
        <span class="progress-percent">${progress}%</span>
      </div>`;
      el.insertBefore(newWrap, detailDiv);

      const newDetail = document.createElement('div');
      newDetail.className = 'progress-detail';
      newDetail.id = `mos-progress-detail-${shortId(taskId)}`;
      newDetail.innerHTML = `<div class="progress-step active"><span class="step-icon"><div class="spinner-border spinner-sm" role="status"></div></span><span>${_escapeHtml(stepDesc || '处理中...')}</span></div>`;
      el.insertBefore(newDetail, detailDiv);
    } else {
      // 已有进度条 → 只改宽度和百分比文字
      const bar = progressWrap.querySelector('.progress-bar');
      const pct = progressWrap.querySelector('.progress-percent');
      if (bar) bar.style.width = progress + '%';
      if (pct) pct.textContent = progress + '%';
    }
  } else {
    // 非处理中 → 移除进度条
    if (progressWrap) progressWrap.remove();
    const detailDiv = el.querySelector('.progress-detail');
    if (detailDiv) detailDiv.remove();
  }

  // 4. 更新步骤详情 — 仅在无WebSocket连接时通过轮询更新
  //    有WebSocket时由ws实时推送，轮询不覆盖（防止实时步骤跳跃）
  if (status === 'processing' || status === 'pending') {
    const hasWs = state.mosWsConnections && !!state.mosWsConnections[taskId];
    if (!hasWs) {
      renderMosProgressSteps(taskId, progress, msg);
    }
  }
}

/** HTML转义（防止文件名/消息中包含特殊字符破坏HTML） */
function _escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

/**
 * 渲染MOS任务列表 — 智能增量更新
 *
 * 关键设计：避免全量innerHTML替换，防止WebSocket实时进度被轮询重置。
 * - 首次渲染：创建当前页所有任务卡片
 * - 后续轮询：增量更新已有卡片的进度/状态
 * - 新任务出现时：插入到当前页顶部
 * - 分页：按时间倒序分页显示，每页 MOS_PAGE_SIZE 条
 */
function renderMosTasks(tasks) {
  const container = $('mos-task-list');
  if (!tasks || tasks.length === 0) {
    container.innerHTML = '<div class="text-center text-muted py-4"><i class="bi bi-inbox"></i> 暂无任务</div>';
    _mosAllTasks = [];
    return;
  }

  // 缓存全量任务（最新在前）
  _mosAllTasks = [...tasks].sort((a, b) => {
    const ta = a.created_at || a.create_time || '';
    const tb = b.created_at || b.create_time || '';
    return ta > tb ? -1 : ta < tb ? 1 : 0;
  });

  const needsFullRender = !container.querySelector('.task-item');

  if (needsFullRender) {
    // ====== 全量渲染 ======
    _renderCurrentPage();
    return;
  }

  // ====== 增量更新 ======
  const existingIds = new Set();
  const taskContainer = $('mos-task-container');

  // 增量更新只针对当前页：历史上"不在 DOM 的任务一律插到顶部"会把
  // 其它页的老任务反复插进来，下一轮顺序校验又全量重渲，
  // 造成列表（尤其顶部任务）周期性上下跳动。
  const totalPages = Math.ceil(_mosAllTasks.length / MOS_PAGE_SIZE) || 1;
  if (_mosPage > totalPages) _mosPage = totalPages;
  if (_mosPage < 1) _mosPage = 1;
  const pageStart = (_mosPage - 1) * MOS_PAGE_SIZE;
  const pageTasks = _mosAllTasks.slice(pageStart, pageStart + MOS_PAGE_SIZE);
  const pageTaskIds = new Set(pageTasks.map(t => t.task_id));

  // 校验当前 DOM 顺序是否与当前页排序结果一致；
  // 不一致（如后端顺序变化、历史数据乱序）则退回全量重渲，保证最新在前。
  const currentIds = Array.from(
    container.querySelectorAll('.task-item[id^="mos-task-"]')
  ).map(el => el.id.replace('mos-task-', ''));
  const expectedIds = pageTasks.map(t => t.task_id);
  const orderMismatch = currentIds.length === expectedIds.length
    && currentIds.some((id, i) => id !== expectedIds[i]);
  if (orderMismatch) {
    _renderCurrentPage();
    return;
  }

  _mosAllTasks.forEach(t => {
    existingIds.add(t.task_id);
    const el = $(`mos-task-${t.task_id}`);
    if (el) {
      _updateMosTaskElement(el, t);
    } else if (pageTaskIds.has(t.task_id)) {
      // 新任务且属于当前页 → 插入到列表顶部
      (taskContainer || container).insertAdjacentHTML('afterbegin', _buildMosTaskHtml(t));
      if (_isActiveTask(t)) connectMosWs(t.task_id);
    }
  });

  // 移除已删除的任务、以及已翻出当前页的冗余卡片
  container.querySelectorAll('.task-item[id^="mos-task-"]').forEach(el => {
    const id = el.id.replace('mos-task-', '');
    if (!existingIds.has(id) || !pageTaskIds.has(id)) {
      disconnectMosWs(id);
      el.remove();
    }
  });

  // 仅当出现新任务时才跳回第一页展示；普通轮询不得打断用户翻页浏览
  const prevIds = _mosPrevTaskIds || new Set();
  const hasNewTask = _mosAllTasks.some(t => !prevIds.has(t.task_id));
  _mosPrevTaskIds = new Set(_mosAllTasks.map(t => t.task_id));
  if (hasNewTask && _mosPage !== 1) {
    _mosPage = 1;
    _renderCurrentPage();
  } else {
    _syncPaginationControls();
  }
}

function _renderCurrentPage() {
  const container = $('mos-task-list');
  const totalPages = Math.ceil(_mosAllTasks.length / MOS_PAGE_SIZE) || 1;
  if (_mosPage > totalPages) _mosPage = totalPages;
  if (_mosPage < 1) _mosPage = 1;

  const start = (_mosPage - 1) * MOS_PAGE_SIZE;
  const pageTasks = _mosAllTasks.slice(start, start + MOS_PAGE_SIZE);

  let html = '<div id="mos-task-container">';
  pageTasks.forEach(t => { html += _buildMosTaskHtml(t); });
  html += '</div>';
  html += _buildPaginationHtml();
  container.innerHTML = html;
  pageTasks.forEach(t => { if (_isActiveTask(t)) connectMosWs(t.task_id); });
}

function _buildPaginationHtml() {
  const totalCount = _mosAllTasks.length;
  const totalPages = Math.ceil(totalCount / MOS_PAGE_SIZE) || 1;
  if (totalPages <= 1) return '';

  if (_mosPage > totalPages) _mosPage = totalPages;
  if (_mosPage < 1) _mosPage = 1;

  let html = '<div class="d-flex justify-content-center align-items-center gap-2 py-2" id="mos-pagination">';
  html += `<button class="btn btn-sm btn-outline-secondary" onclick="_changeMosPage(-1)" ${_mosPage <= 1 ? 'disabled' : ''}><i class="bi bi-chevron-left"></i> 上一页</button>`;

  // 页码按钮
  const rangeStart = Math.max(1, _mosPage - 2);
  const rangeEnd = Math.min(totalPages, _mosPage + 2);
  for (let p = rangeStart; p <= rangeEnd; p++) {
    if (p === _mosPage) {
      html += `<span class="btn btn-sm btn-primary disabled">${p}</span>`;
    } else {
      html += `<button class="btn btn-sm btn-outline-secondary" onclick="_goMosPage(${p})">${p}</button>`;
    }
  }

  html += `<button class="btn btn-sm btn-outline-secondary" onclick="_changeMosPage(1)" ${_mosPage >= totalPages ? 'disabled' : ''}>下一页 <i class="bi bi-chevron-right"></i></button>`;
  html += `<span class="text-muted small ms-1">共 ${totalCount} 条</span>`;
  html += '</div>';
  return html;
}

function _syncPaginationControls() {
  const pagination = $('mos-pagination');
  if (!pagination) return;
  const totalCount = _mosAllTasks.length;
  const totalPages = Math.ceil(totalCount / MOS_PAGE_SIZE) || 1;
  if (totalPages <= 1) { pagination.remove(); return; }
  // 替换整个分页控件
  pagination.outerHTML = _buildPaginationHtml();
}

function _changeMosPage(delta) {
  _mosPage += delta;
  const totalPages = Math.ceil(_mosAllTasks.length / MOS_PAGE_SIZE) || 1;
  if (_mosPage < 1) _mosPage = 1;
  if (_mosPage > totalPages) _mosPage = totalPages;
  _renderCurrentPage();
}

function _goMosPage(page) {
  _mosPage = page;
  _renderCurrentPage();
}

/** WebSocket推送的处理进度步骤 — 根据后端报告的步骤名确定完成状态 */
function renderMosProgressSteps(taskId, progress, message) {
  const shortId_ = shortId(taskId);
  const container = $(`mos-progress-detail-${shortId_}`);
  if (!container) return;
  // 如果消息是纯文本（非步骤格式），直接更新文本
  const stepMatch = message ? message.match(/^\[(\w+)\](.+)/) : null;
  if (!stepMatch) {
    const activeStep = container.querySelector('.progress-step.active');
    if (activeStep) {
      activeStep.innerHTML = `<span class="step-icon"><div class="spinner-border spinner-sm" role="status"></div></span><span>${message || '处理中...'}</span>`;
    }
    return;
  }
  const currentStep = stepMatch[1].toLowerCase();
  const stepDesc = stepMatch[2].trim();

  // 关键：根据步骤名在 order 中的位置确定完成状态
  // 步骤顺序: ['uploading','matching','splitting','computing','generating','done']
  // 当前步骤 → 活跃(⏳)，之前的步骤 → 已完成(✓)，之后的步骤 → 待处理(○)
  // 绝不靠 progress 值来猜"是否完成"——后端报告了哪个步骤就是哪个
  const order = state.mosStepOrder;
  const currentIdx = order.indexOf(currentStep);
  const hasCurrent = currentIdx >= 0;

  let html = '';
  order.forEach(step => {
    const stepLabel = state.mosStepNames[step] || step;
    const idx = order.indexOf(step);

    const isCompleted = hasCurrent && idx < currentIdx;
    const isActive = step === currentStep;

    let iconHtml;
    if (isActive) {
      iconHtml = '<div class="spinner-border spinner-sm" role="status"></div>';
    } else if (isCompleted) {
      iconHtml = '<i class="bi bi-check-circle-fill text-success" style="font-size:.85rem"></i>';
    } else {
      iconHtml = '<i class="bi bi-circle" style="font-size:.85rem;color:#ddd"></i>';
    }

    html += `<div class="progress-step ${isActive ? 'active' : ''} ${isCompleted ? 'completed' : ''}">
      <span class="step-icon">${iconHtml}</span>
      <span>${stepLabel}</span>
      ${isActive ? `<span class="ms-1 small text-muted">— ${stepDesc}</span>` : ''}
    </div>`;
  });

  container.innerHTML = html;
}

/** 连接到WebSocket获取实时进度 */
function connectMosWs(taskId) {
  // 避免重复连接
  if (state.mosWsConnections[taskId]) return;
  try {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    // WS 现要求 ?token= 携带登录 JWT（2026-11-21 评审修复 P1-9）
    const _jwt = localStorage.getItem('token');
    const wsUrl = `${protocol}//${window.location.host}/api/mos/ws/${taskId}?token=${encodeURIComponent(_jwt || '')}`;
    const ws = new WebSocket(wsUrl);
    state.mosWsConnections[taskId] = ws;

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.status && data.progress !== undefined) {
          // 更新任务列表中的进度条
          const taskEl = $(`mos-task-${taskId}`);
          if (taskEl) {
            const progressBar = taskEl.querySelector('.progress-bar');
            const percentEl = taskEl.querySelector('.progress-percent');
            if (progressBar) progressBar.style.width = data.progress + '%';
            if (percentEl) percentEl.textContent = data.progress + '%';
          }
          // 更新详细步骤
          if (data.progress < 100) {
            renderMosProgressSteps(taskId, data.progress, data.message || '');
          } else {
            // 任务完成 - 关闭WebSocket
            disconnectMosWs(taskId);
          }
        }
      } catch (_) {}
    };

    ws.onerror = () => { disconnectMosWs(taskId); };
    ws.onclose = () => { disconnectMosWs(taskId); };

    // 5分钟后自动断开（防止残留连接），并在提前断开时清理该定时器
    state.mosWsTimers = state.mosWsTimers || {};
    state.mosWsTimers[taskId] = setTimeout(() => {
      if (state.mosWsConnections[taskId]) {
        disconnectMosWs(taskId);
      }
    }, 300000); // 5分钟超时
  } catch (_) {
    // WebSocket不可用时静默失败，靠轮询兜底
  }
}

function disconnectMosWs(taskId) {
  if (state.mosWsTimers && state.mosWsTimers[taskId]) {
    clearTimeout(state.mosWsTimers[taskId]);
    delete state.mosWsTimers[taskId];
  }
  if (state.mosWsConnections[taskId]) {
    try {
      state.mosWsConnections[taskId].close();
    } catch (_) {}
    delete state.mosWsConnections[taskId];
  }
}

function updateMosStats(tasks) {
  if (!tasks) return;
  const total = tasks.length;
  const completed = tasks.filter(t => t.status === 'completed').length;
  const processing = tasks.filter(t => t.status === 'processing' || t.status === 'pending' || t.status === 'queued').length;

  // 检测变化并触发动画
  const prev = state.mosPrevStats;
  const changed = [];
  if (prev.total !== -1 && prev.total !== total) changed.push('mos-stat-total');
  if (prev.completed !== -1 && prev.completed !== completed) changed.push('mos-stat-completed');
  if (prev.processing !== -1 && prev.processing !== processing) changed.push('mos-stat-processing');

  state.mosPrevStats = { total, completed, processing };

  // 更新值
  const totalEl = $('mos-stat-total');
  const compEl = $('mos-stat-completed');
  const procEl = $('mos-stat-processing');
  totalEl.textContent = total;
  compEl.textContent = completed;
  procEl.textContent = processing;

  // 触发脉冲动画
  changed.forEach(id => {
    const el = $(id);
    if (!el) return;
    el.classList.remove('stat-updated');
    // 强制回流使动画可重复触发
    void el.offsetWidth;
    el.classList.add('stat-updated');
    // 动画结束后移除类
    setTimeout(() => el.classList.remove('stat-updated'), 700);
  });

  // 更新"最后更新"时间
  const now = new Date();
  const timeStr = `${String(now.getHours()).padStart(2,'0')}:${String(now.getMinutes()).padStart(2,'0')}:${String(now.getSeconds()).padStart(2,'0')}`;
  // 为每个stat-card添加更新时间
  const statCards = qsa('#mos-stat-cards .stat-card');
  statCards.forEach(card => {
    let updatedEl = card.querySelector('.stat-updated-at');
    if (!updatedEl) {
      updatedEl = document.createElement('div');
      updatedEl.className = 'stat-updated-at';
      card.appendChild(updatedEl);
    }
    updatedEl.textContent = `更新于 ${timeStr}`;
  });
}

/** 获取MOS结果音频试听URL（用短时效音频令牌，避免登录 JWT 进 URL） */
function getMosAudioUrl(taskId, filename, audioToken) {
  const tok = audioToken || '';
  return `/api/mos/audio/${taskId}/${encodeURIComponent(filename)}?token=${encodeURIComponent(tok)}`;
}

/** 按文件名中的数字自然排序 */
function sortByFileNameNumeric(arr, key = '文件名') {
  return [...arr].sort((a, b) => {
    const nameA = String(a[key] || a['file'] || '');
    const nameB = String(b[key] || b['file'] || '');
    const numA = parseInt(nameA.match(/\d+/)?.[0] || '0', 10);
    const numB = parseInt(nameB.match(/\d+/)?.[0] || '0', 10);
    if (numA !== numB) return numA - numB;
    return nameA.localeCompare(nameB);
  });
}

// ── SNR 成分分析列的显示名与解读（docs/snr_scoring_deploy_plan_v2.md）──
// 表头显示中文名；数值 hover 显示档位解读；文本归因列直接展示。
const SNR_COL_INFO = {
  'noise_floor_snr': {
    label: '噪底SNR(dB)',
    tip: v => v == null ? '未计算（信息量不足或8391不可用）'
      : v > 25 ? `${v.toFixed(1)} dB 优秀：底噪几乎不可闻`
      : v > 15 ? `${v.toFixed(1)} dB 正常：室内风扇/空调背景水平`
      : v > 8  ? `${v.toFixed(1)} dB 偏吵：明显底噪，设备风扇贴近级别`
      : `${v.toFixed(1)} dB 很差：持续嗡鸣/电流声级别`
  },
  'speech_ratio': {
    label: '语音帧占比',
    tip: v => v == null ? '未计算'
      : v >= 0.3 ? `${(v*100).toFixed(0)}% 语音占比正常，噪底分可信`
      : `${(v*100).toFixed(0)}% 语音太少，噪底分不可信，只看人声残留列`
  },
  'vocals_resid_snr': {
    label: '人声残留SNR(dB)',
    tip: v => v == null ? '未计算（时长<0.5s或分离失败）'
      : v > 30 ? `${v.toFixed(1)} dB 已达分离误差天花板，视作干净`
      : v > 15 ? `${v.toFixed(1)} dB 有可感知背景成分，人声仍主导`
      : v > 5  ? `${v.toFixed(1)} dB 显著污染：背景与人声能量差在10倍以内`
      : `${v.toFixed(1)} dB 严重：接近一半能量不是主说话人`
  },
  'vocals_resid_snr_p10': {
    label: '残留SNR最差1s窗(dB)',
    tip: v => v == null ? '音频过短，无窗级统计'
      : `${v.toFixed(1)} dB 最差1秒窗口（整段分与其差值>8dB说明污染集中在局部时段）`
  },
  'resid_energy_share': {
    label: '残差能量占比(%)',
    tip: v => v == null ? '未计算'
      : `${v.toFixed(2)}% 混音中非主说话人能量占比（线性量纲，适合跨文件直观比较）`
  },
  'residual_attribution': {
    label: '残差归因',
    tip: v => v == null ? '未计算'
      : `残差成分：${v}。低人声残留分时先看此列——音乐=BGM污染；人声=重叠说话（未必是质量问题）；噪声/电流声=环境底噪；其他=降噪残留`
  },
};
// SNR 列不进 0-5 红绿色阶（dB 语义不同），有值时用浅蓝底色与 MOS 列区分
function snrCellStyle(v) {
  return typeof v === 'number' ? 'background:#eff6ff;' : '';
}

async function showMosResult(taskId) {
  const modal = new bootstrap.Modal($('mos-result-modal'));
  const body = $('mos-result-body');
  body.innerHTML = '<div class="text-center py-4"><div class="spinner-border" role="status"></div></div>';
  modal.show();
  try {
    const data = await api(apiUrl(`/api/mos/results/${taskId}`));
    const results = data.results || (Array.isArray(data) ? data : [data]);
    if (!results || results.length === 0) {
      body.innerHTML = '<div class="text-center text-muted py-4">暂无结果数据</div>';
      return;
    }

    const cols = data.columns || Object.keys(results[0]);
    const filenameKey = cols.includes('文件名') ? '文件名' : 'file';
    const metricCols = cols.filter(c => c !== filenameKey);
    // 哪些列是数值列（用于排序/色阶判断）
    const numericCols = new Set(metricCols.filter(c => results.some(r => typeof r[c] === 'number')));

    // 预先换取一个短时效音频令牌，渲染时填入每行 <audio> 的 src 使按钮可用。
    // 但该 token 仅 30 秒有效；用户点播放时若已过期，则现换一个新鲜的再播。
    let audioToken = '';
    try { audioToken = await getAudioToken(); } catch (_) { /* 试听不可用不阻断结果展示 */ }

    // ── 表格状态（闭包管理） ──
    const PAGE_SIZE = 20;
    let sortKey = null;       // 当前排序列键（metricCols 之一或 filenameKey）
    let sortDir = 'asc';      // 'asc' | 'desc'
    let curPage = 1;
    let filterText = '';      // 文件名筛选关键字

    // 计算每列 min/max，用于色阶着色
    const colStats = {};
    metricCols.forEach(c => {
      if (!numericCols.has(c)) return;
      const vals = results.map(r => r[c]).filter(v => typeof v === 'number' && !isNaN(v));
      if (vals.length) {
        const mn = Math.min(...vals), mx = Math.max(...vals);
        colStats[c] = { min: mn, max: mx, range: mx - mn || 1 };
      }
    });

    // 色阶：低分偏红(#fee2e2) → 中性(#f8fafc) → 高分偏绿(#dcfce7)
    function heatColor(c, v) {
      const st = colStats[c];
      if (!st || typeof v !== 'number' || isNaN(v)) return '';
      const t = (v - st.min) / st.range;          // 0..1
      if (t <= 0.5) {
        const k = t / 0.5;                          // 0..1 红→中性
        return `background:rgb(${254-(254-248)*k},${226-(226-250)*k},${226-(226-252)*k})`;
      } else {
        const k = (t - 0.5) / 0.5;                  // 0..1 中性→绿
        return `background:rgb(${248-(248-220)*k},${250-(250-252)*k},${252-(252-231)*k})`;
      }
    }

    function sortedRows() {
      // 先按文件名筛选
      let rows = results;
      if (filterText) {
        const kw = filterText.toLowerCase();
        rows = rows.filter(r => String(r[filenameKey] || r['file'] || '').toLowerCase().includes(kw));
      }
      rows = [...rows];
      if (!sortKey) {
        return sortByFileNameNumeric(rows, filenameKey);
      }
      const dir = sortDir === 'asc' ? 1 : -1;
      rows.sort((a, b) => {
        if (sortKey === filenameKey) {
          return String(a[filenameKey] || '').localeCompare(String(b[filenameKey] || '')) * dir;
        }
        const va = a[sortKey], vb = b[sortKey];
        if (typeof va === 'number' && typeof vb === 'number') return (va - vb) * dir;
        if (va == null) return 1;
        if (vb == null) return -1;
        return String(va).localeCompare(String(vb)) * dir;
      });
      return rows;
    }

    function sortArrow(c) {
      if (sortKey !== c) return '<i class="bi bi-arrow-down-up sort-icon"></i>';
      return sortDir === 'asc' ? '<i class="bi bi-sort-asc text-primary"></i>' : '<i class="bi bi-sort-desc text-primary"></i>';
    }

    function renderTable() {
      const rows = sortedRows();
      const totalPages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
      if (curPage > totalPages) curPage = totalPages;
      const start = (curPage - 1) * PAGE_SIZE;
      const pageRows = rows.slice(start, start + PAGE_SIZE);

      let html = `<div class="d-flex justify-content-between align-items-center mb-2 flex-wrap gap-2">
        <div><strong>任务:</strong> ${shortId(taskId)} | <strong>文件数:</strong> ${rows.length}</div>
        <div class="d-flex gap-2 flex-wrap">
          <button class="btn btn-sm btn-outline-success" id="mos-export-pdf-btn"><i class="bi bi-file-earmark-pdf"></i> 导出 PDF</button>
          <button class="btn btn-sm btn-outline-primary" id="mos-download-xlsx-btn"><i class="bi bi-file-earmark-excel"></i> 下载 Excel</button>
        </div>
      </div>`;

      // SNR 成分分析列存在时给出解读提示条（浅蓝列=成分分析，非综合分）
      const hasSnrCols = metricCols.some(c => SNR_COL_INFO[c]);
      if (hasSnrCols) {
        html += `<div class="alert alert-info py-2 small mb-2">
          <i class="bi bi-info-circle"></i> <strong>SNR 成分分析</strong>（浅蓝底色列，dB 语义，不参与综合得分）：
          解读顺序 <strong>语音帧占比</strong>（≥30% 才可信）→ <strong>噪底SNR</strong>（稳态底噪有多重）→ <strong>人声残留SNR</strong>（混入多少非人声）→ <strong>残差归因</strong>（污染是什么）。鼠标悬停数值查看档位解读。
        </div>`;
      }

      // 排序与筛选工具栏
      const sortOpts = [`<option value="">按文件名默认</option>`];
      metricCols.forEach(c => {
        const sel = sortKey === c ? ' selected' : '';
        sortOpts.push(`<option value="${_escapeHtml(c)}"${sel}>${_escapeHtml(c)}</option>`);
      });
      html += `<div class="d-flex align-items-center gap-2 mb-2 flex-wrap">
        <span class="text-muted small"><i class="bi bi-sort-${sortDir === 'asc' ? 'up' : 'down'}"></i> 排序</span>
        <select class="form-select form-select-sm" id="mos-sort-select" style="width:auto">${sortOpts.join('')}</select>
        <button class="btn btn-sm btn-outline-secondary" id="mos-sort-dir-btn" title="切换升降序">
          <i class="bi bi-sort-${sortDir === 'asc' ? 'alpha-up' : 'alpha-down'}"></i> ${sortDir === 'asc' ? '升序' : '降序'}
        </button>
        <span class="text-muted small ms-2"><i class="bi bi-search"></i> 筛选</span>
        <input type="text" class="form-control form-control-sm" id="mos-filter-input" placeholder="按文件名筛选…" value="${_escapeHtml(filterText)}" style="width:200px">
        <span class="text-muted small ms-auto">显示 ${pageRows.length}/${rows.length} 条${filterText ? '（已筛选）' : ''}</span>
      </div>`;

      html += '<div class="result-table-wrap"><table class="table table-sm table-hover result-table">';
      html += '<thead><tr>';
      html += '<th class="th-idx" data-col="__idx">#</th>';
      html += `<th class="th-name sortable" data-col="${filenameKey}">文件名 ${sortArrow(filenameKey)}</th>`;
      metricCols.forEach(c => {
        const cls = numericCols.has(c) ? 'sortable' : '';
        const disp = SNR_COL_INFO[c] ? SNR_COL_INFO[c].label : c;
        const htip = SNR_COL_INFO[c] ? '成分分析指标（dB，不参与综合得分）。解读顺序：语音占比→噪底→残留→归因' : _escapeHtml(c);
        html += `<th class="${cls}" data-col="${c}" title="${_escapeHtml(htip)}">${_escapeHtml(disp)} ${numericCols.has(c) ? sortArrow(c) : ''}</th>`;
      });
      html += '<th class="th-audio">试听</th>';
      html += '</tr></thead><tbody>';

      pageRows.forEach((r, i) => {
        const idx = start + i + 1;
        const fname = r[filenameKey] || r['file'] || '';
        html += `<tr><td class="td-idx">${idx}</td><td class="td-name"><strong>${_escapeHtml(fname)}</strong></td>`;
        metricCols.forEach(c => {
          const v = r[c];
          if (SNR_COL_INFO[c]) {
            // SNR 列：浅蓝底色区分 dB 语义，hover 档位解读，None 显示 —
            const style = snrCellStyle(v);
            const tip = _escapeHtml(SNR_COL_INFO[c].tip(v));
            const txt = typeof v === 'number' ? v.toFixed(2) : (v ?? '—');
            html += `<td style="${style}" title="${tip}">${_escapeHtml(String(txt))}</td>`;
          } else {
            const style = heatColor(c, v);
            const txt = typeof v === 'number' ? v.toFixed(4) : (v ?? '-');
            html += `<td style="${style}">${txt}</td>`;
          }
        });
        const audioUrl = getMosAudioUrl(taskId, fname, audioToken);
        html += `<td class="td-audio"><audio controls style="height:28px;width:150px" preload="none" src="${audioUrl}" data-task="${_escapeHtml(taskId)}" data-filename="${_escapeHtml(fname)}"></audio></td></tr>`;
      });
      html += '</tbody></table></div>';

      // 分页
      html += '<div class="d-flex justify-content-between align-items-center mt-2 flex-wrap gap-2">';
      html += `<small class="text-muted">第 ${start + 1}-${Math.min(start + PAGE_SIZE, rows.length)} 条，共 ${rows.length} 条</small>`;
      html += '<nav><ul class="pagination pagination-sm mb-0">';
      html += `<li class="page-item ${curPage === 1 ? 'disabled' : ''}"><a class="page-link" href="#" data-page="${curPage - 1}">‹</a></li>`;
      const maxP = Math.min(totalPages, curPage + 4);
      const minP = Math.max(1, curPage - 4);
      for (let p = minP; p <= maxP; p++) {
        html += `<li class="page-item ${p === curPage ? 'active' : ''}"><a class="page-link" href="#" data-page="${p}">${p}</a></li>`;
      }
      html += `<li class="page-item ${curPage === totalPages ? 'disabled' : ''}"><a class="page-link" href="#" data-page="${curPage + 1}">›</a></li>`;
      html += '</ul></nav>';
      // 每页条数提示
      html += `<small class="text-muted">每页 ${PAGE_SIZE} 条</small>`;
      html += '</div>';

      body.innerHTML = html;

      // 试听令牌续命：渲染时塞入的音频令牌仅 30 秒有效，超过后再点播放会 401 静默失败
      //（即"有的能播有的不能"的真因）。用户点播放时若令牌已临近过期，现换新鲜的再播。
      body.querySelectorAll('audio[data-filename]').forEach(el => {
        el.addEventListener('play', async () => {
          if (el.dataset.refreshing) return;
          const tid = el.dataset.task;
          const fn = el.dataset.filename;
          if (!tid || !fn) return;
          // 余 >5 秒视为仍有效，直接用渲染时填好的 src 播放
          if (_audioToken && Date.now() < _audioTokenExp - 5000) return;
          el.dataset.refreshing = '1';
          el.pause();
          try {
            const tok = await getAudioToken();
            el.src = getMosAudioUrl(tid, fn, tok);
            el.load();
            await el.play().catch(() => {});
          } catch (_) { /* 换 token 失败则放任原 src */ }
          finally { delete el.dataset.refreshing; }
        });
      });

      // 绑定排序（表头点击）
      body.querySelectorAll('th.sortable').forEach(th => {
        th.addEventListener('click', () => {
          const c = th.dataset.col;
          if (sortKey === c) {
            sortDir = sortDir === 'asc' ? 'desc' : 'asc';
          } else {
            sortKey = c;
            sortDir = 'asc';
          }
          curPage = 1;
          renderTable();
        });
      });
      // 绑定排序下拉选择器
      const sortSelect = body.querySelector('#mos-sort-select');
      if (sortSelect) sortSelect.addEventListener('change', () => {
        sortKey = sortSelect.value || null;
        curPage = 1;
        renderTable();
      });
      // 绑定升降序切换
      const sortDirBtn = body.querySelector('#mos-sort-dir-btn');
      if (sortDirBtn) sortDirBtn.addEventListener('click', () => {
        sortDir = sortDir === 'asc' ? 'desc' : 'asc';
        curPage = 1;
        renderTable();
      });
      // 绑定文件名筛选（输入时仅刷新表格内容，不重建输入框以免失焦）
      const filterInput = body.querySelector('#mos-filter-input');
      if (filterInput) filterInput.addEventListener('input', () => {
        filterText = filterInput.value;
        curPage = 1;
        // 记录光标位置，重渲染后恢复
        const pos = filterInput.selectionStart;
        renderTable();
        const newInput = body.querySelector('#mos-filter-input');
        if (newInput) {
          newInput.focus();
          const p = Math.min(pos, newInput.value.length);
          newInput.setSelectionRange(p, p);
        }
      });
      // 绑定分页
      body.querySelectorAll('.pagination .page-link').forEach(a => {
        a.addEventListener('click', e => {
          e.preventDefault();
          const p = parseInt(a.dataset.page, 10);
          if (!isNaN(p) && p >= 1 && p <= totalPages && p !== curPage) {
            curPage = p;
            renderTable();
          }
        });
      });
      // 绑定导出 PDF
      const exportBtn = body.querySelector('#mos-export-pdf-btn');
      if (exportBtn) exportBtn.addEventListener('click', () => downloadMosPdf(taskId));
      // 绑定下载 Excel（需带鉴权头，不能用 <a> 跳转）
      const dlBtn = body.querySelector('#mos-download-xlsx-btn');
      if (dlBtn) dlBtn.addEventListener('click', () => downloadMosResult(taskId));
    }

    renderTable();
  } catch (err) {
    body.innerHTML = `<div class="alert alert-danger">加载结果失败: ${err.message}</div>`;
  }
}

// 导出 MOS 任务结果为 PDF
async function downloadMosPdf(taskId) {
  try {
    showToast('正在生成 PDF 报表，请稍候…', 'info');
    const resp = await api(apiUrl(`/api/mos/results/${taskId}/export`), { raw: true });
    const blob = await resp.blob();
    let fname = `MOS报表_${taskId.slice(0, 8)}.pdf`;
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
}

function drawMosChart(results) {
  const container = $('mos-result-body');
  if (!results || results.length === 0) return;
  // 为第一个文件构建指标图表
  const r = results[0];
  const scores = r.scores || r.metrics || r;
  const entries = Object.entries(scores).filter(([k, v]) => v !== null && v !== undefined && k !== 'file_name' && k !== 'file' && typeof v === 'number');
  if (entries.length < 2) return;
  const canvas = document.createElement('canvas');
  canvas.id = 'mos-chart-canvas';
  canvas.style.maxHeight = '200px';
  canvas.style.marginTop = '1rem';
  container.appendChild(canvas);
  try {
    new Chart(canvas, {
      type: 'bar',
      data: {
        labels: entries.map(([k]) => k.toUpperCase()),
        datasets: [{
          label: 'MOS 评分',
          data: entries.map(([, v]) => v),
          backgroundColor: ['#667eea', '#764ba2', '#52c41a', '#faad14', '#ff4d4f', '#1890ff', '#722ed1', '#13c2c2', '#eb2f96'],
          borderRadius: 4,
        }]
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: true, max: Math.max(5, ...entries.map(([, v]) => v + 1)) } }
      }
    });
  } catch (_) {}
}

async function downloadMosResult(taskId) {
  try {
    const resp = await api(apiUrl(`/api/mos/download/${taskId}`), { method: 'GET', raw: true });
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `mos_result_${shortId(taskId)}.xlsx`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  } catch (err) {
    showToast('下载失败: ' + err.message, 'error');
  }
}

async function deleteMosTask(taskId) {
  showConfirm('确定要删除此任务吗？', async () => {
    try {
      await api(apiUrl(`/api/mos/tasks/${taskId}`), { method: 'DELETE' });
      showToast('删除成功', 'success');
      loadMosTasks();
    } catch (err) {
      showToast('删除失败: ' + err.message, 'error');
    }
  });
}

// ==================== 音频播放器 ====================
// 使用全局 audio 元素
const audioEl = $('audio-player');
let activeAudioControls = null;

function toggleAudioPlay(btn) {
  const controls = btn.closest('.audio-controls');
  const url = controls.dataset.url;
  if (!url) return;
  if (activeAudioControls === controls && !audioEl.paused) {
    audioEl.pause();
    setPlayBtnIcon(btn, false);
    return;
  }
  // 停止之前的
  if (activeAudioControls && activeAudioControls !== controls) {
    const prevBtn = activeAudioControls.querySelector('.play-btn');
    if (prevBtn) setPlayBtnIcon(prevBtn, false);
  }
  activeAudioControls = controls;
  audioEl.src = url;
  audioEl.play().then(() => {
    setPlayBtnIcon(btn, true);
  }).catch(() => {});
  // 更新时间
  audioEl.ontimeupdate = () => {
    const pct = audioEl.currentTime / (audioEl.duration || 1) * 100;
    const fill = controls.querySelector('.progress-fill');
    if (fill) fill.style.width = pct + '%';
    const displays = controls.querySelectorAll('.time-display');
    if (displays[0]) displays[0].textContent = formatTime(audioEl.currentTime);
    if (displays[1]) displays[1].textContent = formatTime(audioEl.duration);
  };
  audioEl.onended = () => {
    setPlayBtnIcon(btn, false);
    activeAudioControls = null;
  };
}

function setPlayBtnIcon(btn, playing) {
  if (!btn) return;
  btn.innerHTML = playing ? '<i class="bi bi-pause-fill"></i>' : '<i class="bi bi-play-fill"></i>';
}

function seekAudio(bar, e) {
  if (!audioEl.src) return;
  const rect = bar.getBoundingClientRect();
  const pct = (e.clientX - rect.left) / rect.width;
  audioEl.currentTime = pct * audioEl.duration;
}

// 波形绘制共用一个 AudioContext（浏览器限制约 6 个，避免泄漏）
let _waveformAudioCtx = null;

async function drawWaveform(canvasId, url, color) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  try {
    const resp = await fetch(url);
    if (!resp.ok) return;
    const blob = await resp.blob();
    if (!_waveformAudioCtx) {
      _waveformAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    const buf = await _waveformAudioCtx.decodeAudioData(await blob.arrayBuffer());
    const data = buf.getChannelData(0);
    const w = canvas.clientWidth || canvas.width || 300;
    const h = canvas.clientHeight || canvas.height || 60;
    canvas.width = w * 2; canvas.height = h * 2;
    canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
    const cctx = canvas.getContext('2d');
    cctx.scale(2, 2);
    cctx.clearRect(0, 0, w, h);
    // 简化的波形绘制：上下半部分对称，提取公共取样/绘制逻辑避免重复
    const step = Math.ceil(data.length / w);
    const mid = h / 2;
    const drawHalf = (sign) => {
      cctx.beginPath();
      cctx.strokeStyle = color;
      cctx.lineWidth = 1.5;
      for (let i = 0; i < w; i++) {
        let max = 0;
        for (let j = 0; j < step && i * step + j < data.length; j++) {
          const abs = Math.abs(data[i * step + j]);
          if (abs > max) max = abs;
        }
        cctx.moveTo(i, mid);
        cctx.lineTo(i, mid + sign * max * mid * 0.8);
      }
      cctx.stroke();
    };
    drawHalf(-1); // 上半
    drawHalf(1);  // 下半
  } catch (_) {}
}

// ==================== 参考音频 ====================
async function loadRefAudioList() {
  try {
    const data = await api(apiUrl('/api/reference-audio/list'));
    const items = data.items || data.audio_list || (Array.isArray(data) ? data : []);
    renderRefAudioList(items);
    updateRefStats(items);
  } catch (_) {}
}

function renderRefAudioList(items) {
  const container = $('ref-audio-list');
  if (!items || items.length === 0) {
    container.innerHTML = '<div class="text-center text-muted py-4"><i class="bi bi-inbox"></i> 暂无参考音频</div>';
    return;
  }
  // 编辑/删除参考音频为管理员专属；普通用户仅可播放/下载
  const canManage = !!(state.user && state.user.is_admin);
  const esc = _escapeHtml;
  // 用户可控字段（文件名/描述）统一转义；id 用作 data 属性经属性转义，避免内联 onclick 注入
  container.innerHTML = items.map(item => {
    const id = String(item.id || item.audio_id || '');
    const fname = esc(item.filename || item.file_name || item.original_name || '未知');
    const desc = esc(item.description || '');
    const fsize = item.file_size || item.size || 0;
    const isMusic = item.audio_type === 'music';
    const typeBadge = isMusic
      ? '<span class="badge bg-info-subtle text-info-emphasis border border-info me-1"><i class="bi bi-music-note-beamed"></i> 音乐</span>'
      : '<span class="badge bg-secondary-subtle text-secondary-emphasis border border-secondary me-1"><i class="bi bi-person-voice"></i> 人声</span>';
    const manageBtns = canManage
      ? `<button class="btn btn-sm btn-outline-info ref-act" data-act="edit" data-id="${esc(id)}"><i class="bi bi-pencil"></i></button>
         <button class="btn btn-sm btn-outline-danger ref-act" data-act="delete" data-id="${esc(id)}"><i class="bi bi-trash"></i></button>`
      : '';
    return `<div class="ref-audio-item">
      <div class="ref-audio-info">
        <div class="ref-audio-name">${typeBadge}${fname}</div>
        <div class="ref-audio-meta">${item.duration ? item.duration.toFixed(1) + 's' : ''} ${item.sample_rate ? '| ' + item.sample_rate + 'Hz' : ''} ${fsize ? '| ' + formatSize(fsize) : ''}${desc ? ' | ' + desc : ''}</div>
      </div>
      <div class="task-actions">
        <button class="btn btn-sm btn-outline-primary ref-act" data-act="play" data-id="${esc(id)}"><i class="bi bi-play-circle"></i></button>
        ${manageBtns}
        <button class="btn btn-sm btn-outline-success ref-act" data-act="download" data-id="${esc(id)}"><i class="bi bi-download"></i></button>
      </div>
    </div>`;
  }).join('');
  // 事件委托绑定，避免内联 onclick 字符串拼接导致的 XSS / 引号逃逸
  container.querySelectorAll('.ref-act').forEach(btn => {
    btn.addEventListener('click', () => {
      const { act, id } = btn.dataset;
      if (act === 'play') playRefAudio(id);
      else if (act === 'download') downloadRefAudio(id);
      else if (act === 'edit') editRefAudio(id);
      else if (act === 'delete') deleteRefAudio(id);
    });
  });
}

function updateRefStats(items) {
  $('ref-stat-count').textContent = items ? items.length : 0;
  if (items && items.length > 0) {
    const totalSize = items.reduce((sum, i) => sum + (i.file_size || i.size || 0), 0);
    $('ref-stat-size').textContent = formatSize(totalSize);
  }
}

function initReferencePage() {
  // 合成总参考音频（speech_src.wav）：试听/下载
  $('symsrc-play-btn').addEventListener('click', async () => {
    // 用短时效音频令牌拼 URL，避免登录 JWT 进音频 URL（日志/Referer 泄露）
    const url = await withAudioTokenUrl(apiUrl('/api/reference-audio/synthesized-src/download'));
    const btn = $('symsrc-play-btn');
    if (audioEl.src !== url || audioEl.paused) {
      audioEl.src = url;
      audioEl.play().catch(() => {});
      btn.innerHTML = '<i class="bi bi-pause-circle"></i> 暂停';
    } else {
      audioEl.pause();
      btn.innerHTML = '<i class="bi bi-play-circle"></i> 试听';
    }
  });
  audioEl.addEventListener('play', () => {
    if (audioEl.src.includes('synthesized-src')) {
      $('symsrc-play-btn').innerHTML = '<i class="bi bi-pause-circle"></i> 暂停';
    }
  });
  audioEl.addEventListener('pause', () => {
    if (audioEl.src.includes('synthesized-src')) {
      $('symsrc-play-btn').innerHTML = '<i class="bi bi-play-circle"></i> 试听';
    }
  });
  audioEl.addEventListener('ended', () => {
    if (audioEl.src.includes('synthesized-src')) {
      $('symsrc-play-btn').innerHTML = '<i class="bi bi-play-circle"></i> 试听';
    }
  });
  $('symsrc-download-btn').addEventListener('click', async () => {
    try {
      // 下载走 Authorization 头（不进 URL），用登录 JWT 即可
      const resp = await fetch(apiUrl('/api/reference-audio/synthesized-src/download'), { headers: getAuthHeaders() });
      if (!resp.ok) throw new Error('下载失败');
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'speech_src.wav';
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      showToast('下载失败: ' + err.message, 'error');
    }
  });

  $('ref-file-input').addEventListener('change', () => {
    const files = $('ref-file-input').files;
    if (files.length > 0) {
      $('ref-upload-info').classList.remove('d-none');
      $('ref-upload-count').textContent = `已选择 ${files.length} 个文件`;
    } else {
      $('ref-upload-info').classList.add('d-none');
    }
  });
  $('ref-upload-btn').addEventListener('click', uploadRefAudio);

  // 编辑保存
  $('ref-edit-save-btn').addEventListener('click', saveRefAudioEdit);
}

async function uploadRefAudio() {
  const files = $('ref-file-input').files;
  if (files.length === 0) return;
  const btn = $('ref-upload-btn');
  const spinner = $('ref-upload-spinner');
  btn.disabled = true;
  spinner.classList.remove('d-none');
  try {
    const refType = ($('ref-upload-type') && $('ref-upload-type').value) || 'speech';
    if (files.length === 1) {
      const fd = new FormData();
      fd.append('file', files[0]);
      fd.append('audio_type', refType);
      await api(apiUrl('/api/reference-audio/upload'), { method: 'POST', formData: true, body: fd });
    } else {
      const fd = new FormData();
      for (const f of files) fd.append('files', f);
      fd.append('audio_type', refType);
      await api(apiUrl('/api/reference-audio/upload-batch'), { method: 'POST', formData: true, body: fd });
    }
    showToast('上传成功', 'success');
    $('ref-file-input').value = '';
    $('ref-upload-info').classList.add('d-none');
    loadRefAudioList();
  } catch (err) {
    showToast('上传失败: ' + err.message, 'error');
  } finally {
    btn.disabled = false;
    spinner.classList.add('d-none');
  }
}

async function deleteRefAudio(id) {
  showConfirm('确定要删除此参考音频吗？', async () => {
    try {
      await api(apiUrl(`/api/reference-audio/delete/${id}`), { method: 'DELETE' });
      showToast('删除成功', 'success');
      loadRefAudioList();
    } catch (err) {
      showToast('删除失败: ' + err.message, 'error');
    }
  });
}

async function editRefAudio(id) {
  try {
    const data = await api(apiUrl(`/api/reference-audio/detail/${id}`));
    const item = data.audio || data || {};
    const audioId = item.audio_id || item.id || id;
    $('ref-edit-modal').dataset.audioId = audioId;
    $('ref-edit-filename').value = item.file_name || item.filename || '';
    $('ref-edit-duration').value = item.duration ? item.duration.toFixed(2) + 's' : '';
    $('ref-edit-samplerate').value = item.sample_rate ? item.sample_rate + ' Hz' : '';
    $('ref-edit-description').value = item.description || '';
    $('ref-edit-type').value = item.audio_type || 'speech';
    $('ref-edit-groundtruth').value = item.ground_truth_text || '';
    new bootstrap.Modal($('ref-edit-modal')).show();
  } catch (err) {
    showToast('加载详情失败: ' + err.message, 'error');
  }
}

async function saveRefAudioEdit() {
  const audioId = $('ref-edit-modal').dataset.audioId;
  if (!audioId) return;
  try {
    await api(apiUrl(`/api/reference-audio/update/${audioId}`), {
      method: 'PUT',
      body: {
        description: $('ref-edit-description').value,
        ground_truth_text: $('ref-edit-groundtruth').value,
        audio_type: $('ref-edit-type').value,
      }
    });
    showToast('保存成功', 'success');
    bootstrap.Modal.getInstance($('ref-edit-modal')).hide();
    loadRefAudioList();
  } catch (err) {
    showToast('保存失败: ' + err.message, 'error');
  }
}

async function playRefAudio(id) {
  // 用短时效音频令牌拼 URL，避免登录 JWT 进音频 URL（日志/Referer 泄露）
  const url = await withAudioTokenUrl(apiUrl(`/api/reference-audio/download/${id}`));
  if (audioEl.src !== url || audioEl.paused) {
    audioEl.src = url;
    audioEl.play().catch(() => {});
  } else {
    audioEl.pause();
  }
}

async function downloadRefAudio(id) {
  try {
    // 下载走 Authorization 头（不进 URL），用登录 JWT 即可
    const resp = await fetch(apiUrl(`/api/reference-audio/download/${id}`), { headers: getAuthHeaders() });
    if (!resp.ok) throw new Error('下载失败');
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `reference_${id.slice(0, 8)}.wav`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  } catch (err) {
    showToast('下载失败: ' + err.message, 'error');
  }
}

// ==================== 确认对话框 ====================
let confirmCallback = null;
// 嵌套 Modal 修复：Bootstrap 5 多层 Modal 共享同一 z-index，后开的确认框及其
// backdrop 会被父 Modal（如留言板）的 backdrop 盖住、无法点击。解决：把确认框
// 及其 backdrop 抬到比所有业务 Modal 更高的层级。
function _stackModalOnTop(modalEl) {
  modalEl.style.zIndex = '1080';
  // backdrop 是 .show() 之后才插入 <body> 的元素，取最后插入的那个
  const backdrops = qsa('.modal-backdrop');
  if (backdrops.length) backdrops[backdrops.length - 1].style.zIndex = '1075';
}

function showConfirm(msg, cb) {
  confirmCallback = cb;
  $('confirm-modal-body').textContent = msg;
  const confirmEl = $('confirm-modal');
  $('confirm-modal-ok').onclick = () => {
    bootstrap.Modal.getInstance(confirmEl).hide();
    if (confirmCallback) confirmCallback();
    confirmCallback = null;
  };
  const inst = bootstrap.Modal.getInstance(confirmEl) || new bootstrap.Modal(confirmEl);
  // backdrop 插入发生在 show 之后的一帧，用 shown 事件回调调整层级
  confirmEl.addEventListener('shown.bs.modal', () => _stackModalOnTop(confirmEl), { once: true });
  inst.show();
}

let promptCallback = null;
/** 通用输入对话框：title 标题、msg 提示语、deflt 输入框默认值、cb(值) 回调 */
function showPrompt(title, msg, deflt, cb) {
  promptCallback = cb;
  $('prompt-modal-title').textContent = title || '输入';
  $('prompt-modal-msg').textContent = msg || '';
  const input = $('prompt-modal-input');
  input.value = deflt || '';
  const modal = new bootstrap.Modal($('prompt-modal'));
  const submit = () => {
    modal.hide();
    if (promptCallback) promptCallback(input.value);
    promptCallback = null;
  };
  $('prompt-modal-ok').onclick = submit;
  input.onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); submit(); } };
  const promptEl = $('prompt-modal');
  promptEl.addEventListener('shown.bs.modal', () => _stackModalOnTop(promptEl), { once: true });
  modal.show();
  // 自动聚焦并选中输入文本
  setTimeout(() => { input.focus(); input.select(); }, 200);
}

// ==================== 轮询 =====================
const POLL_INTERVAL_ACTIVE = 2000; // 有活动任务时的轮询间隔
const POLL_INTERVAL_IDLE = 5000;   // 空闲轮询间隔
let _pollTimerId = null;
let _pollIntervalCurrent = POLL_INTERVAL_IDLE;

function startPolling() {
  if (_pollTimerId) return;
  schedulePoll();
}

function schedulePoll() {
  if (_pollTimerId) clearTimeout(_pollTimerId);
  _pollTimerId = setTimeout(doPoll, _pollIntervalCurrent);
}

async function doPoll() {
  const token = getToken();
  if (!token) {
    if ($('app-section') && !$('app-section').classList.contains('d-none')) {
      showApp(false);
      showToast('会话已过期，请重新登录', 'error');
    }
    schedulePoll();
    return;
  }

  // 检查是否有处理中的任务，动态调整轮询间隔
  const curTasks = await loadMosTasks();

  let hasActive = false;
  if (curTasks && curTasks.length > 0) {
    hasActive = curTasks.some(t =>
      t.status === 'processing' || t.status === 'pending' || t.status === 'queued'
    );
  }

  // 有活动任务时高频轮询，空闲时低频
  _pollIntervalCurrent = hasActive ? POLL_INTERVAL_ACTIVE : POLL_INTERVAL_IDLE;

  schedulePoll();
}

// ==================== 初始化 ====================

// 立即执行：认证检查和页面切换（不依赖 Bootstrap / CDN 脚本）
// app.js 位于页面底部，此时上方 DOM 已全部就绪
// 不等 DOMContentLoaded — 那会阻塞在远程 CDN 脚本加载上（可能几秒）
// 先拉取认证模式（CAS/本地）以切换登录页文案（免认证接口，不阻塞登录流程）
loadAuthConfig();
checkAuth();

// 事件绑定 — DOM 已就绪
$('login-form').addEventListener('submit', handleLogin);
$('logout-btn').addEventListener('click', handleLogout);
$('api-doc-btn').addEventListener('click', () => {
  $('api-doc-base-url').textContent = window.location.origin;
  new bootstrap.Modal($('api-doc-modal')).show();
});

// 使用手册：全屏弹窗内切换客观/主观指导页
$('user-guide-btn').addEventListener('click', () => {
  new bootstrap.Modal($('user-guide-modal')).show();
});
document.querySelectorAll('#guide-tabs button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#guide-tabs button').forEach(b => {
      b.classList.remove('active', 'btn-light');
      b.classList.add('btn-outline-light');
    });
    btn.classList.add('active', 'btn-light');
    btn.classList.remove('btn-outline-light');
    const which = btn.dataset.guide;
    const frame = $('guide-frame');
    frame.src = which === 'subjective' ? '/subjective_guide.html?v=20260826b' : '/objective_guide.html?v=20260826b';
  });
});

// 更新日志 / 留言板
$('changelog-btn').addEventListener('click', showChangelog);
$('feedback-btn').addEventListener('click', () => {
  new bootstrap.Modal($('feedback-modal')).show();
  loadFeedbackMessages();
});

// 初始化各页面
initMosPage();
initReferencePage();
initFeedbackPage();

// ==================== 更新日志 / 留言板 ====================
// 极简 Markdown 渲染：仅处理标题、粗体、列表、分隔线、段落，足够展示 CHANGELOG。
// 不引入完整 markdown 库，避免增加依赖；内容来自后端 docs/CHANGELOG.md，可信但仍转义。
function _renderMarkdown(md) {
  const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const lines = (md || '').split(/\r?\n/);
  let html = '';
  let inList = false;
  const closeList = () => { if (inList) { html += '</ul>'; inList = false; } };
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (/^\s*$/.test(line)) { closeList(); continue; }
    // 标题
    const h = line.match(/^(#{1,6})\s+(.*)$/);
    if (h) { closeList(); const lvl = h[1].length; html += `<h${lvl}>${esc(h[2])}</h${lvl}>`; continue; }
    // 分隔线
    if (/^---+$/.test(line.trim())) { closeList(); html += '<hr>'; continue; }
    // 引用块
    const bq = line.match(/^>\s?(.*)$/);
    if (bq) { closeList(); html += `<blockquote class="blockquote"><p class="small mb-0 text-muted">${esc(bq[1])}</p></blockquote>`; continue; }
    // 无序列表
    const li = line.match(/^[-*]\s+(.*)$/);
    if (li) { if (!inList) { html += '<ul>'; inList = true; } html += `<li>${esc(li[1])}</li>`; continue; }
    // 段落
    closeList();
    html += `<p>${esc(line)}</p>`;
  }
  closeList();
  // 行内粗体
  return html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
}

async function showChangelog() {
  const modal = new bootstrap.Modal($('changelog-modal'));
  const body = $('changelog-body');
  body.innerHTML = '<div class="text-center py-4"><div class="spinner-border" role="status"></div></div>';
  modal.show();
  try {
    const data = await api(apiUrl('/api/feedback/changelog'));
    const md = (data && data.content) || '';
    if (!md.trim()) {
      body.innerHTML = '<div class="text-center text-muted py-4"><i class="bi bi-inbox"></i> 暂无更新日志</div>';
      return;
    }
    body.innerHTML = `<div class="changelog-content">${_renderMarkdown(md)}</div>`;
  } catch (err) {
    body.innerHTML = `<div class="alert alert-danger">加载更新日志失败: ${err.message}</div>`;
  }
}

// 留言板分页状态
const FB_PAGE_SIZE = 10;
let _fbPage = 1;
let _fbTotal = 0;
let _fbTotalPages = 1;

async function loadFeedbackMessages() {
  const listEl = $('feedback-list');
  listEl.innerHTML = '<div class="text-center py-3"><div class="spinner-border spinner-border-sm" role="status"></div></div>';
  try {
    const data = await api(apiUrl(`/api/feedback/messages?page=${_fbPage}&page_size=${FB_PAGE_SIZE}`));
    const msgs = (data && data.messages) || [];
    _fbTotal = data.total || 0;
    _fbTotalPages = data.total_pages || 1;
    _fbPage = data.page || 1;
    if (!msgs.length) {
      listEl.innerHTML = '<div class="text-center text-muted py-3"><i class="bi bi-inbox"></i> 暂无留言，快来留下第一条改进建议吧！</div>';
      renderFbPagination(listEl);
      return;
    }
    const canManage = !!(state.user && state.user.is_admin);
    let html = msgs.map(m => {
      const author = _escapeHtml(m.author || '匿名用户');
      const content = _escapeHtml(m.content || '');
      const time = formatDate(m.created_at);
      const delBtn = canManage
        ? `<button class="btn btn-sm btn-outline-danger fb-del" data-id="${_escapeHtml(m.id)}" title="删除（管理员）"><i class="bi bi-trash"></i></button>`
        : '';
      return `<div class="card mb-2">
        <div class="card-body py-2 px-3">
          <div class="d-flex justify-content-between align-items-center mb-1">
            <span class="fw-bold"><i class="bi bi-person-circle text-primary"></i> ${author}</span>
            <span class="text-muted small">${time}</span>
          </div>
          <div class="feedback-content">${content}</div>
          ${canManage ? `<div class="text-end mt-1">${delBtn}</div>` : ''}
        </div>
      </div>`;
    }).join('');
    html += renderFbPaginationHtml();
    listEl.innerHTML = html;
    // 绑定删除（管理员）
    listEl.querySelectorAll('.fb-del').forEach(btn => {
      btn.addEventListener('click', () => deleteFeedbackMessage(btn.dataset.id));
    });
    // 绑定分页
    listEl.querySelectorAll('.fb-page').forEach(btn => {
      btn.addEventListener('click', () => { _fbPage = parseInt(btn.dataset.page, 10) || 1; loadFeedbackMessages(); });
    });
  } catch (err) {
    listEl.innerHTML = `<div class="alert alert-danger">加载留言失败: ${err.message}</div>`;
  }
}

/** 生成分页控件 HTML（与 MOS 结果表分页风格一致） */
function renderFbPaginationHtml() {
  if (_fbTotalPages <= 1) {
    return `<div class="text-muted small text-center py-1">共 ${_fbTotal} 条留言</div>`;
  }
  let html = '<div class="d-flex justify-content-between align-items-center mt-2 flex-wrap gap-2">';
  html += `<small class="text-muted">第 ${(_fbPage - 1) * FB_PAGE_SIZE + 1}-${Math.min(_fbPage * FB_PAGE_SIZE, _fbTotal)} 条，共 ${_fbTotal} 条</small>`;
  html += '<nav><ul class="pagination pagination-sm mb-0">';
  html += `<li class="page-item ${_fbPage === 1 ? 'disabled' : ''}"><a class="page-link fb-page" href="#" data-page="${_fbPage - 1}">‹</a></li>`;
  const maxP = Math.min(_fbTotalPages, _fbPage + 4);
  const minP = Math.max(1, _fbPage - 4);
  for (let p = minP; p <= maxP; p++) {
    html += `<li class="page-item ${p === _fbPage ? 'active' : ''}"><a class="page-link fb-page" href="#" data-page="${p}">${p}</a></li>`;
  }
  html += `<li class="page-item ${_fbPage === _fbTotalPages ? 'disabled' : ''}"><a class="page-link fb-page" href="#" data-page="${_fbPage + 1}">›</a></li>`;
  html += '</ul></nav>';
  html += `<small class="text-muted">每页 ${FB_PAGE_SIZE} 条</small>`;
  html += '</div>';
  return html;
}

/** 空列表时仍显示总数提示 */
function renderFbPagination(listEl) {
  if (_fbTotal > 0) return;
  listEl.insertAdjacentHTML('beforeend', `<div class="text-muted small text-center py-1">共 0 条留言</div>`);
}

async function submitFeedback() {
  const content = $('feedback-content').value.trim();
  if (!content) { showToast('请输入留言内容', 'warning'); return; }
  const author = $('feedback-author').value.trim();
  const btn = $('feedback-submit-btn');
  btn.disabled = true;
  try {
    await api(apiUrl('/api/feedback/messages'), {
      method: 'POST',
      body: { content, author: author || undefined },
    });
    $('feedback-content').value = '';
    $('feedback-char-count').textContent = '0';
    showToast('留言提交成功，感谢您的反馈！', 'success');
    _fbPage = 1;  // 新留言后回到第 1 页，让用户立即看到自己的留言
    loadFeedbackMessages();
  } catch (err) {
    showToast('提交失败: ' + err.message, 'error');
  } finally {
    btn.disabled = false;
  }
}

async function deleteFeedbackMessage(msgId) {
  showConfirm('确定要删除这条留言吗？', async () => {
    try {
      await api(apiUrl(`/api/feedback/messages/${msgId}`), { method: 'DELETE' });
      showToast('删除成功', 'success');
      loadFeedbackMessages();
    } catch (err) {
      showToast('删除失败: ' + err.message, 'error');
    }
  });
}

function initFeedbackPage() {
  // 字数计数
  $('feedback-content').addEventListener('input', () => {
    $('feedback-char-count').textContent = $('feedback-content').value.length;
  });
  // 提交
  $('feedback-submit-btn').addEventListener('click', submitFeedback);
  // 刷新
  $('feedback-refresh-btn').addEventListener('click', loadFeedbackMessages);
}

// 启动轮询
startPolling();


// 暴露给 diagnosis.js 等其它脚本使用（跨文件作用域）
window.getAudioToken = getAudioToken;
