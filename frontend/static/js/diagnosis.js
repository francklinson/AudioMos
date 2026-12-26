/* ==================== AI 听诊 Tab ====================
 * 三引擎听检（docs/jev_audit_integration_design.md）：
 *   ming3：开放式听审（无评分指令）→ 规则解析 × 客观指标确认（两段式，M0 验证）
 *   jev：固定问法二元探针组 → P4 校准阈值判定（2026-12-05）
 *   sam：SAM-Audio Judge 恒等口径 4 维 1~5 分评分 → 分段均值（2026-12-05；
 *        实测与主观 MOS 相关性弱 r≈0.12，仅供同类音频横向对比）
 * 只支持上传音频即诊，不针对历史任务。
 * 结果仅供辅助定位，不作为评分依据。
 */
(function () {
  'use strict';

  const TYPE_LABELS = {
    steady_noise: '背景噪声',
    transient_noise: '突发噪声',
    clipping: '削波/爆音',
    codec_artifact: '编码失真',
    metallic: '金属感',
    dropout: '丢音/缺口',
    interruption: '断续/卡顿',
    muffled: '闷/高频缺失',
    echo: '混响',
    low_level: '响度低',
    excessive_level: '响度过高',
  };
  const TYPE_ICONS = {
    steady_noise: 'bi-water', clipping: 'bi-lightning-charge-fill',
    dropout: 'bi-scissors', muffled: 'bi-volume-off-fill',
    codec_artifact: 'bi-cpu', metallic: 'bi-magnet',
    echo: 'bi-arrow-repeat', interruption: 'bi-pause-fill',
  };
  const SCENE_LABELS = {
    'speech': '语音', 'meeting': '会议', 'music concert': '音乐会',
    'outdoor street': '户外街道', 'nature': '自然声', 'machine sound': '机器声', 'other': '其他',
  };
  const LANG_LABELS = {
    'Chinese': '中文', 'English': '英语', 'Japanese': '日语', 'Korean': '韩语', 'Other': '其他',
  };

  // ── 初始化 ──────────────────────────────────────
  function init() {
    const tab = document.getElementById('tab-diagnosis');
    if (!tab) return;
    document.getElementById('diag-file-input').addEventListener('change', onFilePicked);
    document.getElementById('diag-analyze-btn').addEventListener('click', onAnalyzeUpload);
    // 引擎卡片选中态
    document.querySelectorAll('input[name="diag-engine"]').forEach(radio => {
      radio.addEventListener('change', updateEngineCards);
    });
    updateEngineCards();
  }

  function currentEngine() {
    const el = document.querySelector('input[name="diag-engine"]:checked');
    return el ? el.value : 'ming3';
  }

  function updateEngineCards() {
    const ming3Card = document.getElementById('diag-engine-ming3-card');
    const jevCard = document.getElementById('diag-engine-jev-card');
    const samCard = document.getElementById('diag-engine-sam-card');
    const engine = currentEngine();
    ming3Card.classList.toggle('border-primary', engine === 'ming3');
    ming3Card.classList.toggle('border-2', engine === 'ming3');
    ming3Card.classList.toggle('bg-primary-subtle', engine === 'ming3');
    jevCard.classList.toggle('border-info', engine === 'jev');
    jevCard.classList.toggle('border-2', engine === 'jev');
    jevCard.classList.toggle('bg-info-subtle', engine === 'jev');
    if (samCard) {
      samCard.classList.toggle('border-warning', engine === 'sam');
      samCard.classList.toggle('border-2', engine === 'sam');
      samCard.classList.toggle('bg-warning-subtle', engine === 'sam');
    }
    // 时长提示随引擎切换
    const note = document.getElementById('diag-analyze-note');
    if (note) note.textContent =
      engine === 'jev' ? '探针约需 4~6 秒'
      : engine === 'sam' ? '首次约 15~30 秒（加载模型），之后约 5 秒'
      : '听诊约需 5~15 秒';
  }

  // ── 上传即分析 ──────────────────────────────────
  let pickedFile = null;

  function onFilePicked(e) {
    pickedFile = e.target.files[0] || null;
    const info = document.getElementById('diag-upload-info');
    const nameEl = document.getElementById('diag-upload-name');
    if (pickedFile) {
      info.classList.remove('d-none');
      nameEl.textContent = pickedFile.name + ' (' + (pickedFile.size/1024/1024).toFixed(1) + 'MB)';
      document.getElementById('diag-upload-result').innerHTML = '';
    } else {
      info.classList.add('d-none');
    }
  }

  async function onAnalyzeUpload() {
    if (!pickedFile) return;
    const btn = document.getElementById('diag-analyze-btn');
    const spinner = document.getElementById('diag-analyze-spinner');
    const engine = currentEngine();
    btn.disabled = true; spinner.classList.remove('d-none');
    try {
      const token = localStorage.getItem('token') || sessionStorage.getItem('token');
      const fd = new FormData();
      fd.append('file', pickedFile);
      const res = await fetch(`/api/diagnosis/analyze?engine=${encodeURIComponent(engine)}`, {
        method: 'POST',
        headers: token ? { 'Authorization': 'Bearer ' + token } : {},
        body: fd,
      });
      if (res.status === 401) { window.location.href = '/'; return; }
      if (!res.ok) throw new Error((await res.json().catch(()=>({}))).detail || res.statusText);
      const d = await res.json();
      renderUploadResult(d);
    } catch (e) {
      document.getElementById('diag-upload-result').innerHTML =
        `<div class="alert alert-danger py-2">听诊失败：${escapeHtml(e.message)}</div>`;
    } finally {
      btn.disabled = false; spinner.classList.add('d-none');
    }
  }

  const RISK_STYLE = {
    high: { label: '高风险', cls: 'bg-danger-subtle text-danger border-danger', icon: 'bi-exclamation-octagon-fill', bar: 'bg-danger' },
    mid:  { label: '中风险', cls: 'bg-warning-subtle text-dark border-warning', icon: 'bi-exclamation-triangle-fill', bar: 'bg-warning' },
    low:  { label: '正常',   cls: 'bg-success-subtle text-success border-success', icon: 'bi-check-circle-fill', bar: 'bg-success' },
  };

  function fmtOffset(sec) {
    const m = Math.floor(sec / 60), s = Math.round(sec % 60);
    return `${m}:${String(s).padStart(2, '0')}`;
  }

  function defectBadges(seg) {
    const badges = (seg.defects||[]).map(x =>
      `<span class="badge bg-danger-subtle text-danger border me-1 mb-1">
        <i class="bi ${TYPE_ICONS[x.type]||'bi-exclamation-triangle'}"></i>
        ${TYPE_LABELS[x.type]||x.type}
        <span class="badge bg-success-subtle text-success border ms-1" title="${escapeHtml(x.metric_desc||'')}">已核实</span>
      </span>`).join('');
    const unBadges = (seg.unconfirmed||[]).map(x =>
      `<span class="badge bg-secondary-subtle text-secondary border me-1 mb-1" title="暂无核实指标，可信度较低">
        <i class="bi bi-question-circle"></i> ${TYPE_LABELS[x.type]||x.type}?</span>`).join('');
    return badges + unBadges;
  }

  // 风险概览：一句话总结 + 高风险时间点列表
  function riskSummary(d, segs) {
    const n = { high: 0, mid: 0, low: 0 };
    segs.forEach(s => n[s.risk_level || 'low']++);
    if (n.high === 0 && n.mid === 0)
      return '<div class="alert alert-success py-2 mb-2"><i class="bi bi-check-circle-fill"></i> 全程未发现问题</div>';
    let html = '<div class="alert alert-danger py-2 mb-2"><i class="bi bi-exclamation-octagon-fill"></i> ';
    if (n.high > 0) {
      const spots = (d.hotspots||[]).map(h =>
        `<a href="#" class="diag-hotspot ms-1" data-off="${h.offset_sec}"><b>${fmtOffset(h.offset_sec)}</b>(${(h.types||[]).map(t=>TYPE_LABELS[t]||t).join('、')})</a>`
      ).join(' · ');
      html += `发现 <b>${n.high}</b> 个高风险时段：${spots}`;
    } else {
      html += `未发现已核实缺陷，但有 <b>${n.mid}</b> 个可疑时段建议人工复核`;
    }
    html += '</div>';
    return html;
  }

  // 时间轴色带：按段时长比例着色，点击跳转播放
  function timeline(d, segs) {
    const total = segs.reduce((a, s) => a + (s.duration_sec || 0), 0);
    if (!total || segs.length < 2) return '';
    const bars = segs.map((s, i) => {
      const pct = ((s.duration_sec / total) * 100).toFixed(2);
      const st = RISK_STYLE[s.risk_level || 'low'];
      return `<div class="${st.bar}" role="button" title="${fmtOffset(s.offset_sec)} ${st.label}"
               style="width:${pct}%; cursor:pointer" data-seg="${i}"></div>`;
    }).join('');
    return `<div class="d-flex rounded overflow-hidden mb-2" style="height:14px">${bars}</div>`;
  }

  function renderUploadResult(d) {
    const box = document.getElementById('diag-upload-result');
    if (d.engine === 'jev') {
      renderJevResult(d, box);
      return;
    }
    if (d.engine === 'sam') {
      renderSamResult(d, box);
      return;
    }
    const segs = d.segments || [];
    const multi = segs.length > 1;
    const status = d.clean_signal
      ? '<span class="badge bg-success fs-6">听诊无问题 ✓</span>'
      : (d.suspect_physical
          ? '<span class="badge bg-warning text-dark fs-6">⚠ 听审未发现问题，但物理指标异常，建议人工复核</span>'
          : '');
    const header = `
      <div class="d-flex align-items-center gap-2 flex-wrap mb-2">
        <strong>${escapeHtml(d.audio)}</strong>
        ${status}
        ${multi ? `<span class="text-muted small">共 ${segs.length} 段</span>` : ''}
      </div>`;
    let body;
    if (multi) {
      // 风险概览 + 时间轴 + 段落（高风险排前，其余按时间）
      const order = d.segment_order || segs.map((_, i) => i);
      const segHtml = order.map(i => {
        const s = segs[i];
        const st = RISK_STYLE[s.risk_level || 'low'];
        return `
        <div class="border rounded p-2 mb-2 ${s.risk_level === 'high' ? 'border-danger border-2' : ''}">
          <div class="d-flex align-items-center gap-2 flex-wrap mb-1">
            <button class="btn btn-sm btn-outline-secondary diag-seg-play"
                    data-aid="${s.play_audio_id}" data-fn="${escapeHtml(s.play_filename)}">
              <i class="bi bi-play-circle"></i>
            </button>
            <strong>第 ${i+1} 段</strong>
            <span class="text-muted small">${fmtOffset(s.offset_sec)} ~ ${fmtOffset(s.offset_sec + s.duration_sec)}（${s.duration_sec}s）</span>
            <span class="badge ${st.cls}"><i class="bi ${st.icon}"></i> ${st.label}</span>
            ${defectBadges(s)}
            <button class="btn btn-sm btn-link text-muted ms-auto" data-bs-toggle="collapse"
                    data-bs-target="#diag-seg-${i}">听审原文 <i class="bi bi-chevron-expand"></i></button>
          </div>
          <div class="collapse mt-1" id="diag-seg-${i}">
            <div class="bg-body-secondary rounded p-2 small" style="white-space:pre-wrap">${escapeHtml(s.audit_text)}</div>
          </div>
        </div>`;
      }).join('');
      body = riskSummary(d, segs) + timeline(d, segs) + segHtml;
    } else {
      const s = segs[0] || d;
      body = `
        <div class="d-flex align-items-center gap-2 flex-wrap mb-2">
          <button class="btn btn-sm btn-outline-secondary diag-seg-play"
                  data-aid="${s.play_audio_id || d.audio_id}" data-fn="${escapeHtml(s.play_filename || d.audio)}">
            <i class="bi bi-play-circle"></i>
          </button>
          ${defectBadges(d)}
        </div>
        <div class="bg-body-secondary rounded p-2 small" style="white-space:pre-wrap">${escapeHtml(s.audit_text)}</div>`;
    }
    box.innerHTML = `
      <div class="border rounded p-2">
        ${header}
        ${body}
        <div class="text-muted mt-1" style="font-size:.8rem">${escapeHtml(d.disclaimer||'')}</div>
      </div>`;
    box.querySelectorAll('.diag-seg-play').forEach(btn => {
      btn.addEventListener('click', async () => {
        const token = await window.getAudioToken();
        const url = `/api/diagnosis/standalone/audio/${btn.dataset.aid}/${encodeURIComponent(btn.dataset.fn)}?token=${encodeURIComponent(token || '')}`;
        const audio = new Audio(url);
        audio.play();
        btn.innerHTML = '<i class="bi bi-soundwave"></i>';
        audio.onended = () => btn.innerHTML = '<i class="bi bi-play-circle"></i>';
      });
    });
    // 时间轴色带点击 → 播放对应段
    box.querySelectorAll('[data-seg]').forEach(el => {
      el.addEventListener('click', () => {
        const seg = segs[+el.dataset.seg];
        const btn = box.querySelector(`.diag-seg-play[data-fn="${CSS.escape(seg.play_filename)}"]`);
        if (btn) btn.click();
      });
    });
    // 高风险时间点点击 → 播放对应段
    box.querySelectorAll('.diag-hotspot').forEach(a => {
      a.addEventListener('click', e => {
        e.preventDefault();
        const off = +a.dataset.off;
        const seg = segs.find(s => s.offset_sec === off);
        if (!seg) return;
        const btn = box.querySelector(`.diag-seg-play[data-fn="${CSS.escape(seg.play_filename)}"]`);
        if (btn) btn.click();
      });
    });
  }

  function escapeHtml(s) {
    return (s ?? '').toString().replace(/[&<>"']/g,
      c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }

  // ── SAM-Judge 评分结果渲染 ──────────────────────
  const SAM_DIMS = [
    { key: 'judge_overall',      label: '总体质量', desc: '整体分离/增强质量印象' },
    { key: 'judge_recall',       label: '内容保留度', desc: '该保的内容有没有保住' },
    { key: 'judge_precision',    label: '干净度',   desc: '该去的噪声有没有去干净' },
    { key: 'judge_faithfulness', label: '忠实度',   desc: '与"干净语音"目标的语义一致' },
  ];

  function scoreBadge(v) {
    // 1~5 分三档：≥4 绿 / 2.5~4 黄 / <2.5 红
    const cls = v >= 4 ? 'bg-success-subtle text-success border border-success'
      : v >= 2.5 ? 'bg-warning-subtle text-dark border border-warning'
      : 'bg-danger-subtle text-danger border border-danger';
    return `<span class="badge ${cls}" style="font-size:1rem">${v.toFixed(2)}</span>`;
  }

  function scoreBar(v) {
    const pct = Math.max(0, Math.min(100, (v / 5) * 100));
    const cls = v >= 4 ? 'bg-success' : v >= 2.5 ? 'bg-warning' : 'bg-danger';
    return `<div class="progress flex-grow-1" style="height:8px;min-width:5rem">
              <div class="progress-bar ${cls}" style="width:${pct}%"></div>
            </div>`;
  }

  function renderSamResult(d, box) {
    const ov = d.overall || {};
    const segs = d.segments_scores || [];
    const dimRows = SAM_DIMS.map(dim => {
      const v = ov[dim.key] ?? 0;
      const lo = ov[dim.key + '_min'] ?? null, hi = ov[dim.key + '_max'] ?? null;
      const spread = (lo !== null && hi !== null && segs.length > 1)
        ? `<span class="small text-muted">段间 ${lo.toFixed(2)} ~ ${hi.toFixed(2)}</span>` : '';
      return `
        <div class="py-1 border-bottom">
          <div class="d-flex align-items-center gap-2">
            <strong style="width:6.5rem" title="${escapeHtml(dim.desc)}">${dim.label}</strong>
            ${scoreBar(v)}
            ${scoreBadge(v)}
            ${spread}
          </div>
        </div>`;
    }).join('');

    // 分段明细（长音频才有多段）
    let segTable = '';
    if (segs.length > 1) {
      const rows = segs.map((s, i) => `
        <tr>
          <td>${i+1}</td>
          <td>${fmtOffset(s.offset_sec)} ~ ${fmtOffset(s.offset_sec + s.duration_sec)}</td>
          ${SAM_DIMS.map(dim => `<td>${(s[dim.key] ?? 0).toFixed(2)}</td>`).join('')}
        </tr>`).join('');
      segTable = `
        <div class="mt-2">
          <span class="small text-muted">分段明细（${segs.length} 段，整体分为各段均值）：</span>
          <div class="table-responsive mt-1">
            <table class="table table-sm table-bordered small mb-0">
              <thead><tr><th>#</th><th>时间</th>${SAM_DIMS.map(dim => `<th>${dim.label}</th>`).join('')}</tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>`;
    }

    box.innerHTML = `
      <div class="border border-warning border-2 rounded p-2">
        <div class="d-flex align-items-center gap-2 flex-wrap mb-2">
          <span class="badge bg-warning text-dark">SAM-Judge 整体评分</span>
          <strong>${escapeHtml(d.audio)}</strong>
          <button class="btn btn-sm btn-outline-secondary diag-seg-play"
                  data-aid="${d.audio_id}" data-fn="${escapeHtml(d.audio)}">
            <i class="bi bi-play-circle"></i>
          </button>
        </div>
        <div class="small text-muted mb-1">4 维评分（1~5 分，越高越好）：</div>
        ${dimRows}
        ${segTable}
        <div class="alert alert-warning py-2 mt-2 mb-1">
          <i class="bi bi-exclamation-triangle-fill"></i>
          <b>分值仅供同批同类音频横向对比</b>——${escapeHtml(d.reliability_note || '该评分与主观 MOS 相关性弱，勿对标主观分值。')}
          需要定位具体缺陷请切换「深度听审」或「快速探针」。
        </div>
        <div class="text-muted mt-1" style="font-size:.8rem">${escapeHtml(d.disclaimer||'')}</div>
      </div>`;
    box.querySelectorAll('.diag-seg-play').forEach(btn => {
      btn.addEventListener('click', async () => {
        const token = await window.getAudioToken();
        const url = `/api/diagnosis/standalone/audio/${btn.dataset.aid}/${encodeURIComponent(btn.dataset.fn)}?token=${encodeURIComponent(token || '')}`;
        const audio = new Audio(url);
        audio.play();
        btn.innerHTML = '<i class="bi bi-soundwave"></i>';
        audio.onended = () => btn.innerHTML = '<i class="bi bi-play-circle"></i>';
      });
    });
  }

  // ── Jev 探针结果渲染（设计文档 §4.3 解读指引）──────────
  function renderJevResult(d, box) {
    const probes = d.probes || {};
    const defectIds = ['probe_noise', 'probe_dropout', 'probe_clipping'];
    const metaIds = ['probe_language', 'probe_scene', 'probe_music', 'probe_speech_synth'];
    // 每个探针的用户解读（命中时给下一步建议，未命中时说明该探针的局限）
    const PROBE_NOTES = {
      probe_noise:    { hit: '轻度噪声也计入——深度听审对轻度噪声可能漏检，此结果可信度较高，建议人工试听确认严重程度。',
                        miss: '探针对轻度噪声最灵敏，未超阈值基本可排除背景噪声问题。' },
      probe_dropout:  { hit: '丢音/断续是深度听审的弱项，此探针为其主要补位。建议人工试听定位具体缺口位置。',
                        miss: '未检出丢音。注意：轻度断续两引擎都可能漏检，如仍怀疑请人工复核。' },
      // 2026-12-08 评审修复（P2）：削波探针 clean 基线 0.66 已逼近阈值 0.74，
      // 仅重度档（L4 0.75）可辨——「未超阈值」不构成任何程度的排除性结论。
      probe_clipping: { hit: '削波信号通常较重，建议立即人工试听确认（过载录制/播放）。',
                        miss: '探针仅对重度削波有区分度（校准源少、阈值贴近干净基线）；未超阈值不能排除轻度削波，请以「深度听审」结果为准。' },
    };

    const defectRows = defectIds.filter(id => probes[id]).map(id => {
      const p = probes[id];
      const hit = p.hit === true;
      const pct = typeof p.value === 'number' ? (p.value * 100).toFixed(0) : '—';
      const note = (PROBE_NOTES[id] || {})[hit ? 'hit' : 'miss'] || '';
      return `
        <div class="py-1 border-bottom">
          <div class="d-flex align-items-center gap-2">
            <span style="width:1.1rem;text-align:center"><i class="bi ${hit ? 'bi-record-circle-fill text-danger' : 'bi-circle text-secondary'}"></i></span>
            <strong style="width:6.5rem">${escapeHtml(p.label)}</strong>
            <div class="progress flex-grow-1" style="height:8px;min-width:6rem">
              <div class="progress-bar ${hit ? 'bg-danger' : 'bg-secondary'}" style="width:${Math.min(pct,100)}%"></div>
            </div>
            <span class="small text-muted" style="width:9rem">把握 ${pct}%${hit ? `（≥${Math.round(p.threshold*100)}%）` : ''}</span>
            <span class="badge ${hit ? 'bg-danger-subtle text-danger border border-danger' : 'bg-success-subtle text-success border border-success'}">${hit ? '疑似存在' : '未超阈值'}</span>
          </div>
          ${note ? `<div class="small text-muted ps-4 mt-1"><i class="bi bi-info-circle"></i> ${escapeHtml(note)}</div>` : ''}
        </div>`;
    }).join('');

    const metaItems = metaIds.filter(id => probes[id]).map(id => {
      const p = probes[id];
      let v;
      if (id === 'probe_language') v = LANG_LABELS[p.value] || p.value;
      else if (id === 'probe_scene') v = SCENE_LABELS[p.value] || p.value;
      else if (id === 'probe_music') v = p.hit ? '含音乐' : '无音乐';
      else v = p.value !== null && typeof p.value === 'number' ? `疑似 ${(p.value*100).toFixed(0)}%（未校准，仅供参考）` : '—';
      return `<span class="badge bg-light text-dark border me-1 mb-1">${escapeHtml(p.label)}：${escapeHtml(String(v))}</span>`;
    }).join('');

    const degraded = d.degraded
      ? `<div class="alert alert-warning py-2">部分探针失败（${escapeHtml(d.degraded)}），结果可能不完整</div>` : '';
    const uncovered = (d.uncovered_by_probes || []).length
      ? `${d.uncovered_by_probes.map(t => TYPE_LABELS[t] || t).join('、')}` : '';

    // 汇总结论行
    // 2026-12-08 评审修复（P1-5）：部分探针失败时不再给绿色「三项探针均未超阈值」——
    // 缺失的探针既不是「命中」也不是「排除」，结论必须如实反映覆盖缺口。
    const PROBE_LABELS = { probe_noise: '背景噪声', probe_dropout: '丢音/断续', probe_clipping: '削波/失真' };
    const hitDefects = defectIds.filter(id => probes[id] && probes[id].hit === true);
    const failedDefects = defectIds.filter(id => !probes[id]);
    const coveredDefects = defectIds.filter(id => probes[id]);
    let summary;
    if (hitDefects.length === 0 && failedDefects.length === 0) {
      summary = `<div class="alert alert-success py-2 mb-2"><i class="bi bi-check-circle-fill"></i> 三项缺陷探针均未超阈值，未发现疑似问题</div>`;
    } else if (hitDefects.length === 0 && failedDefects.length > 0) {
      const failedNames = failedDefects.map(id => PROBE_LABELS[id] || id).join('、');
      summary = `<div class="alert alert-warning py-2 mb-2"><i class="bi bi-exclamation-triangle-fill"></i> 已运行的 ${coveredDefects.length} 项探针未超阈值，但 <b>${escapeHtml(failedNames)}</b> 探针失败未覆盖，不能据此排除问题</div>`;
    } else {
      const names = hitDefects.map(id => probes[id].label).join('、');
      summary = `<div class="alert alert-danger py-2 mb-2"><i class="bi bi-exclamation-octagon-fill"></i> 发现 <b>${hitDefects.length}</b> 项疑似：<b>${escapeHtml(names)}</b> —— 建议切换「深度听审」二次确认，或人工试听复核</div>`;
    }

    box.innerHTML = `
      <div class="border border-info border-2 rounded p-2">
        <div class="d-flex align-items-center gap-2 flex-wrap mb-2">
          <span class="badge bg-info text-dark">Jev 快速探针</span>
          <strong>${escapeHtml(d.audio)}</strong>
          <span class="text-muted small">校准 ${escapeHtml(d.calibrated_on || '')}</span>
          <button class="btn btn-sm btn-outline-secondary diag-seg-play"
                  data-aid="${d.audio_id}" data-fn="${escapeHtml(d.audio)}">
            <i class="bi bi-play-circle"></i>
          </button>
        </div>
        ${degraded}
        ${summary}
        <div class="small text-muted mb-1">探针结果（每项 0~100% 为 AI 判断"存在该问题"的把握；<b>把握值只表示存在与否的置信度，不代表严重程度</b>）：</div>
        ${defectRows}
        <div class="mt-2">
          <span class="small text-muted">元信息：</span>${metaItems}
        </div>
        <div class="text-muted mt-2" style="font-size:.8rem">
          ⚠ 本结果为快速筛查，单项「疑似存在」不等于确诊。建议：对疑似项用「深度听审」二次确认，或人工试听复核。<br>
          ${uncovered ? `⚠ 探针不覆盖：${escapeHtml(uncovered)}（"闷"即高频缺失，听审与探针都测不出，请查看评分页的高频能量比指标）。` : ''}
        </div>
        <div class="text-muted mt-1" style="font-size:.8rem">${escapeHtml(d.disclaimer||'')}</div>
      </div>`;
    box.querySelectorAll('.diag-seg-play').forEach(btn => {
      btn.addEventListener('click', async () => {
        const token = await window.getAudioToken();
        const url = `/api/diagnosis/standalone/audio/${btn.dataset.aid}/${encodeURIComponent(btn.dataset.fn)}?token=${encodeURIComponent(token || '')}`;
        const audio = new Audio(url);
        audio.play();
        btn.innerHTML = '<i class="bi bi-soundwave"></i>';
        audio.onended = () => btn.innerHTML = '<i class="bi bi-play-circle"></i>';
      });
    });
  }

  window.addEventListener('DOMContentLoaded', init);
})();
