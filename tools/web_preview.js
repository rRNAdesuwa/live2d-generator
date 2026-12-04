const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const lerp = (a, b, t) => a + (b - a) * t;

const studioState = {
  genMode: 'default',
  uploadedPath: null,
  uploadedName: null,
  providersConfig: null,
  activeProject: null,
  activeJobId: null,
  chatHistory: [],
  previewInitialized: false,
  previewLoaded: false,
  batchStaged: [],
  batchPollTimer: null,
};

function switchView(name) {
  $$('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.view === name));
  $$('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + name));
  if (name === 'batch') {
    if (typeof refreshBatchStatus === 'function') refreshBatchStatus();
  } else if (name === 'preview') {
    if (!studioState.previewInitialized) {
      initPreview().catch(err => {
        $('#statusText').textContent = '预览加载失败: ' + err.message;
        window.__previewError = String(err);
      });
    } else if (typeof studioState.resizePreview === 'function') {
      studioState.resizePreview();
    }
  }
}
$$('.nav-btn').forEach(b => b.onclick = () => switchView(b.dataset.view));
$('#btnJumpPreview').onclick = () => switchView('preview');

/* ==================== STUDIO UI LOGIC ==================== */
function showCreateError(msg) {
  const el = $('#createErrorBanner');
  if (!el) return;
  if (!msg) {
    el.style.display = 'none';
    el.textContent = '';
  } else {
    el.style.display = 'block';
    el.textContent = '❌ ' + msg;
  }
}

function updateModeUI() {
  const mode = studioState.genMode;
  const isDirect = mode === 'direct';
  $$('.mode-card').forEach(c => c.classList.toggle('active', c.dataset.genMode === mode));
  const isCustom = mode !== 'default' || ($('#providerSelect').value && $('#providerSelect').value !== 'qwen-default');
  const badge = $('#gateModeBadge');
  badge.className = 'badge ' + (isCustom ? 'warn' : 'ok');
  badge.textContent = isDirect
    ? '直导模式 · 导入后确认拆层'
    : (isCustom ? '自定义模式 · 出图后拦截待确认' : '小白默认 · 单图直通');

  // Card 2: hide generation model presets & JSON editor in direct mode, keep ONLY compute GPU selector
  if ($('#card2Title')) {
    $('#card2Title').textContent = isDirect ? '2. 推理用卡配置（拆层 / Ultra-4K）' : '2. 生图模型配置（本机 / HF 任意模型）';
  }
  if ($('#btnToggleProviderJson')) $('#btnToggleProviderJson').style.display = isDirect ? 'none' : 'inline-flex';
  if ($('#providerModelSection')) $('#providerModelSection').style.display = isDirect ? 'none' : 'block';
  if ($('#computeBackendWrap')) {
    $('#computeBackendWrap').style.marginTop = isDirect ? '0' : '8px';
    $('#computeBackendWrap').style.paddingTop = isDirect ? '0' : '8px';
    $('#computeBackendWrap').style.borderTop = isDirect ? 'none' : '1px solid var(--border)';
  }

  // Card 3: adapt upload hint, prompt wrap, canvas selector & primary action button copy
  if ($('#card3Title')) {
    $('#card3Title').textContent = isDirect ? '3. 导入正面立绘（不调用生图）' : '3. 输入素材与角色设定';
  }
  $('#refUploadWrap').style.display = mode === 'text2img' ? 'none' : 'block';
  $('#promptWrap').style.display = isDirect ? 'none' : 'block';
  if ($('#canvasRowWrap')) $('#canvasRowWrap').style.display = isDirect ? 'none' : 'flex';
  if (studioState.uploadedName) {
    $('#dropzoneHint').textContent = (isDirect ? '已选择正面立绘：' : '已选择参考图：') + studioState.uploadedName;
  } else {
    $('#dropzoneHint').textContent = isDirect
      ? '点击或拖拽上传正面立绘（PNG / JPG / WEBP，直接导入不生图）'
      : '点击或拖拽上传角色参考图（PNG / JPG / WEBP）';
  }
  $('#btnStartGen').textContent = isDirect ? '📥 导入立绘并准备拆层' : '🚀 开始生图';
  $('#btnCreateOnly').title = isDirect
    ? '仅初始化直导项目目录，暂不执行立绘导入'
    : '仅初始化项目目录与参考图，不立即触发算力生图';
  if (mode === 'text2img' && !$('#selCanvas').value) $('#selCanvas').value = '960x1664';

  // Keep blank draft panel consistent when no existing project is open
  if (!studioState.activeProject) {
    if ($('#compareGrid')) $('#compareGrid').classList.toggle('single-col', isDirect);
    if ($('#refImgBox')) $('#refImgBox').style.display = isDirect ? 'none' : 'flex';
    if ($('#genBoxLabel')) $('#genBoxLabel').textContent = isDirect ? '待导入正面立绘 (Direct)' : '生成正面立绘 (Generated)';
    if (!studioState.uploadedPath) {
      $('#genBoxBody').innerHTML = isDirect
        ? '<div class="empty-hint">上传已有正面全身立绘后点击左侧「📥 导入立绘并准备拆层」</div>'
        : '<div class="empty-hint">点击左侧「🚀 开始生图」或选择已有项目查看生成图</div>';
    }
  }
}
$$('.mode-card').forEach(card => {
  card.onclick = () => {
    studioState.genMode = card.dataset.genMode;
    if (studioState.genMode === 'direct') $('#providerSelect').value = 'qwen-default';
    updateModeUI();
  };
});

async function loadProviders() {
  const res = await fetch('/api/studio/providers').then(r => r.json());
  studioState.providersConfig = res.config;
  const sel = $('#providerSelect');
  sel.innerHTML = '';
  for (const [name, spec] of Object.entries(res.config.providers || {})) {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = `${name} (${spec.type})`;
    sel.append(opt);
  }
  $('#providerJsonEditor').value = JSON.stringify(res.config, null, 2);
  updateProviderSummary();
}
function updateProviderSummary() {
  const name = $('#providerSelect').value;
  const spec = studioState.providersConfig?.providers?.[name];
  if (!spec) { $('#providerSummary').textContent = ''; return; }
  const extra = spec.url || spec.model_id || spec.model_path || spec.base_url || spec.description || '';
  $('#providerSummary').textContent = `类型: ${spec.type}` + (extra ? ` · ${extra}` : '');
  updateModeUI();
}
$('#providerSelect').onchange = updateProviderSummary;
$('#btnToggleProviderJson').onclick = () => {
  const w = $('#providerJsonWrap');
  w.style.display = w.style.display === 'none' ? 'block' : 'none';
};
$('#btnSaveProviders').onclick = async () => {
  try {
    const parsed = JSON.parse($('#providerJsonEditor').value);
    const res = await fetch('/api/studio/providers', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config: parsed }),
    }).then(r => r.json());
    if (!res.ok) throw Error(res.error);
    await loadProviders();
    appendStudioLog('已保存自定义模型配置至 ' + res.config_file);
  } catch (e) { appendStudioLog('保存配置失败: ' + e.message); }
};

function appendStudioLog(line) {
  const el = $('#studioLog');
  el.textContent += (el.textContent ? '\n' : '') + line;
  el.scrollTop = el.scrollHeight;
}

// File upload
const dropzone = $('#dropzone'), fileInput = $('#fileInput');
dropzone.onclick = () => fileInput.click();
dropzone.ondragover = e => { e.preventDefault(); dropzone.classList.add('drag'); };
dropzone.ondragleave = () => dropzone.classList.remove('drag');
dropzone.ondrop = e => { e.preventDefault(); dropzone.classList.remove('drag'); if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]); };
fileInput.onchange = () => { if (fileInput.files[0]) uploadFile(fileInput.files[0]); };

async function uploadFile(file) {
  showCreateError('');
  const reader = new FileReader();
  reader.onload = async () => {
    const dataUrl = reader.result;
    $('#uploadPreview').src = dataUrl;
    $('#uploadPreview').style.display = 'block';
    studioState.uploadedName = file.name;
    const isDirect = studioState.genMode === 'direct';
    $('#dropzoneHint').textContent = (isDirect ? '已选择正面立绘：' : '已选择参考图：') + file.name;
    const res = await fetch('/api/studio/upload', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: file.name, data_url: dataUrl }),
    }).then(r => r.json());
    if (res.ok) {
      studioState.uploadedPath = res.path;
      if (isDirect && !studioState.activeProject) {
        $('#genBoxBody').innerHTML = `<img src="${dataUrl}" alt="待导入正面立绘" draggable="false">`;
        $('#genMeta').textContent = file.name;
      } else {
        $('#refBoxBody').innerHTML = `<img src="${dataUrl}" alt="参考图" draggable="false">`;
        $('#refMeta').textContent = file.name;
      }
      appendStudioLog(`已上传${isDirect ? '正面立绘' : '参考图'}: ${file.name} (${Math.round(res.bytes / 1024)} KB)`);
    } else {
      showCreateError('上传失败: ' + res.error);
      appendStudioLog('上传失败: ' + res.error);
    }
  };
  reader.readAsDataURL(file);
}

function fmtTok(n) {
  const v = Number(n) || 0;
  if (v >= 1000000) return (v / 1000000).toFixed(2) + 'M';
  if (v >= 1000) return (v / 1000).toFixed(1) + 'k';
  return String(v);
}

function renderTokenHud(u) {
  const usage = u || {};
  const total = Number(usage.total_tokens) || 0;
  const promptTok = Number(usage.total_prompt_tokens) || 0;
  const compTok = Number(usage.total_completion_tokens) || 0;
  const calls = Number(usage.calls) || 0;
  const hit = Number(usage.total_cache_hit_tokens) || 0;
  const miss = Number(usage.total_cache_miss_tokens) || 0;
  const hitRate = Number(usage.cache_hit_rate_pct) || 0;
  const ctxCur = Number(usage.last_context_tokens) || 0;
  const ctxLim = Number(usage.context_limit_tokens) || 128000;
  const ctxPct = Number(usage.context_pct) || (ctxLim > 0 ? Math.min(100, ctxCur / ctxLim * 100) : 0);

  $('#hudTotalTokens').textContent = fmtTok(total);
  $('#hudTokenBreakdown').textContent = `输入 ${fmtTok(promptTok)} · 输出 ${fmtTok(compTok)} · ${calls} 次调用`;
  $('#hudCacheRate').textContent = `${hitRate.toFixed(1)}%`;
  $('#hudCacheRate').className = 'token-val ' + (hitRate >= 40 ? 'ok' : (hitRate > 0 ? 'accent' : ''));
  $('#hudCacheBreakdown').textContent = `命中 ${fmtTok(hit)} · 未命中 ${fmtTok(miss)}`;
  $('#hudCtxVal').textContent = `${fmtTok(ctxCur)} / ${fmtTok(ctxLim)} (${ctxPct.toFixed(1)}%)`;
  const fill = $('#hudCtxFill');
  fill.style.width = `${Math.min(100, Math.max(0, ctxPct)).toFixed(1)}%`;
  fill.style.background = ctxPct >= 85 ? 'var(--danger)' : (ctxPct >= 60 ? 'var(--warn)' : 'var(--accent)');
}

async function refreshProjects(selectName = null) {
  const res = await fetch('/api/studio/projects').then(r => r.json());
  const sel = $('#existingProjectSelect');
  sel.innerHTML = '<option value="">-- 选择已有项目查看 / 审查 --</option>';
  for (const p of (res.projects || [])) {
    const opt = document.createElement('option');
    opt.value = p.project;
    const tag = p.waiting_user_approval ? '⏸ 待放行' : (p.split_completed ? '✅ 已拆层' : `a0${p.current_attempt}`);
    const tokTag = (p.total_tokens > 0) ? ` · ${fmtTok(p.total_tokens)} tok` : '';
    opt.textContent = `${p.project} [${p.gen_mode} · ${p.provider} · ${tag}${tokTag}]`;
    sel.append(opt);
  }
  const hasTarget = Boolean(selectName && (res.projects || []).some(p => p.project === selectName));
  if (hasTarget) {
    sel.value = selectName;
    await loadProjectStatus(selectName);
  } else if (studioState.activeProject && (res.projects || []).some(p => p.project === studioState.activeProject)) {
    sel.value = studioState.activeProject;
  }
}
$('#btnRefreshProjects').onclick = () => refreshProjects(studioState.activeProject);
$('#existingProjectSelect').onchange = e => { if (e.target.value) loadProjectStatus(e.target.value); };

function attachImagePanZoom(boxEl, badgeEl, resetBtn) {
  const vz = { scale: 1, tx: 0, ty: 0, dragging: false, startX: 0, startY: 0, origTx: 0, origTy: 0 };
  const apply = () => {
    const img = boxEl.querySelector('img');
    if (badgeEl) badgeEl.textContent = Math.round(vz.scale * 100) + '%';
    if (!img) return;
    if (vz.scale <= 1.001) { vz.scale = 1; vz.tx = 0; vz.ty = 0; }
    else {
      const maxX = boxEl.clientWidth * (vz.scale - 0.5) * 0.65;
      const maxY = boxEl.clientHeight * (vz.scale - 0.5) * 0.65;
      vz.tx = clamp(vz.tx, -maxX, maxX);
      vz.ty = clamp(vz.ty, -maxY, maxY);
    }
    img.style.transform = `translate(${vz.tx.toFixed(1)}px, ${vz.ty.toFixed(1)}px) scale(${vz.scale.toFixed(3)})`;
  };
  const reset = () => { vz.scale = 1; vz.tx = 0; vz.ty = 0; apply(); };

  boxEl.addEventListener('wheel', e => {
    const img = boxEl.querySelector('img');
    if (!img) return;
    e.preventDefault();
    const rect = boxEl.getBoundingClientRect();
    const cx = e.clientX - rect.left - rect.width / 2;
    const cy = e.clientY - rect.top - rect.height / 2;
    const prev = vz.scale;
    const factor = e.deltaY < 0 ? 1.16 : (1 / 1.16);
    const next = clamp(prev * factor, 1.0, 6.0);
    if (next <= 1.001) {
      vz.scale = 1; vz.tx = 0; vz.ty = 0;
    } else {
      const ratio = next / prev;
      vz.tx = cx - (cx - vz.tx) * ratio;
      vz.ty = cy - (cy - vz.ty) * ratio;
      vz.scale = next;
    }
    apply();
  }, { passive: false });

  boxEl.addEventListener('pointerdown', e => {
    if (e.button !== 0 || !boxEl.querySelector('img')) return;
    vz.dragging = true;
    vz.startX = e.clientX; vz.startY = e.clientY;
    vz.origTx = vz.tx; vz.origTy = vz.ty;
    boxEl.classList.add('dragging');
    boxEl.setPointerCapture(e.pointerId);
  });
  boxEl.addEventListener('pointermove', e => {
    if (!vz.dragging) return;
    if (vz.scale <= 1.001) return;
    vz.tx = vz.origTx + (e.clientX - vz.startX);
    vz.ty = vz.origTy + (e.clientY - vz.startY);
    apply();
  });
  const endDrag = () => {
    if (!vz.dragging) return;
    vz.dragging = false;
    boxEl.classList.remove('dragging');
  };
  boxEl.addEventListener('pointerup', endDrag);
  boxEl.addEventListener('pointercancel', endDrag);
  boxEl.addEventListener('dblclick', reset);
  if (resetBtn) resetBtn.onclick = reset;
  return { apply, reset };
}

const refPanZoom = attachImagePanZoom($('#refBoxBody'), $('#refZoomBadge'), $('#btnResetRefZoom'));
const genPanZoom = attachImagePanZoom($('#genBoxBody'), $('#genZoomBadge'), $('#btnResetGenZoom'));

function setCompareStageHidden(inSplitOrLater) {
  studioState.inSplitStage = Boolean(inSplitOrLater);
  const toggleBtn = $('#btnToggleCompare');
  if (inSplitOrLater) {
    toggleBtn.style.display = 'inline-flex';
    if (!studioState.userExpandedCompare) {
      $('#compareSection').style.display = 'none';
      $('#studioLog').style.maxHeight = '420px';
      toggleBtn.textContent = '🖼️ 展开立绘对照';
    }
  } else {
    studioState.userExpandedCompare = false;
    toggleBtn.style.display = 'none';
    $('#compareSection').style.display = 'flex';
    $('#studioLog').style.maxHeight = '165px';
  }
}

$('#btnToggleCompare').onclick = () => {
  const sec = $('#compareSection');
  const hidden = sec.style.display === 'none';
  studioState.userExpandedCompare = hidden;
  sec.style.display = hidden ? 'flex' : 'none';
  $('#studioLog').style.maxHeight = hidden ? '165px' : '420px';
  $('#btnToggleCompare').textContent = hidden ? '🙈 隐藏立绘对照' : '🖼️ 展开立绘对照';
};

function renderAttemptImage(att) {
  const isDirectProj = studioState.lastProjectStatus?.gen_mode === 'direct';
  if (!att) {
    studioState.selectedAttempt = null;
    $('#genBoxBody').innerHTML = isDirectProj
      ? '<div class="empty-hint">尚未导入正面立绘</div>'
      : '<div class="empty-hint">尚未生成立绘</div>';
    $('#genBoxBody').dataset.rel = '';
    genPanZoom.reset();
    $('#genMeta').textContent = '—';
    $('#btnApproveAndSplit').textContent = '✅ 满意，放行并自动完成拆层与绑定';
    $('#btnApproveOnly').textContent = '仅放行暂不运行';
    $('#btnReviseGen').textContent = '✏️ 图像编辑';
    return;
  }
  const m = /^a(\d+)$/i.exec(att.dir || '');
  studioState.selectedAttempt = Number(att.attempt || (m ? m[1] : 0)) || null;
  const genKey = `${att.image_rel}|${att.sha256 || ''}`;
  if ($('#genBoxBody').dataset.rel !== genKey) {
    $('#genBoxBody').dataset.rel = genKey;
    $('#genBoxBody').innerHTML = `<img src="/ws/${att.image_rel}?v=${encodeURIComponent(att.sha256 || att.dir)}" alt="${att.dir}" draggable="false">`;
    genPanZoom.apply();
  }
  $('#genBoxLabel').textContent = isDirectProj
    ? `已导入正面立绘 (${att.dir})`
    : `生成正面立绘 (${att.dir} · 已选中)`;
  $('#genMeta').textContent = `${att.backend || (isDirectProj ? 'direct' : '')}${att.canvas ? ' · ' + att.canvas.join('×') : ''}`.replace(/^ · /, '');
  $$('.attempt-thumb').forEach(el => el.classList.toggle('active', el.dataset.dir === att.dir));
  $('#btnApproveAndSplit').textContent = isDirectProj
    ? `✅ 确认立绘，放行 ${att.dir} 并开始拆层与绑定`
    : `✅ 满意，放行 ${att.dir} 并自动拆层与绑定`;
  $('#btnApproveOnly').textContent = `仅放行 ${att.dir}`;
  $('#btnReviseGen').textContent = `✏️ 图像编辑 ${att.dir}`;
  $('#gateTitle').textContent = isDirectProj
    ? `📥 已导入正面立绘 (${att.dir})：确认画面完整无误后点击右侧放行开始拆层与绑定`
    : `🎯 当前选中版本：${att.dir}（点击下方缩略图可自由切换历史版本；点击「✏️ 图像编辑」将直接在此版上做局部修改，不从头重画）`;
}

async function loadProjectStatus(project) {
  showCreateError('');
  const isSameProject = studioState.activeProject === project;
  const prevSelected = isSameProject ? studioState.selectedAttempt : null;
  const st = await fetch('/api/studio/project?name=' + encodeURIComponent(project)).then(r => r.json());
  if (!st.exists) return;
  if (!isSameProject) {
    studioState.userExpandedCompare = false;
    refPanZoom.reset();
    genPanZoom.reset();
  }
  studioState.activeProject = project;
  studioState.lastProjectStatus = st;
  try { localStorage.setItem('live2d_active_project', project); } catch (e) {}
  $('#curProjTitle').textContent = project;
  const isDirectProj = st.gen_mode === 'direct';
  const badges = [
    `<span class="badge accent">${st.gen_mode}</span>`,
    `<span class="badge">${st.provider}</span>`,
    st.waiting_user_approval ? `<span class="badge warn">⏸ 等待用户确认放行</span>` :
      (st.user_approved ? `<span class="badge ok">✅ 已放行 a${String(st.current_attempt || 1).padStart(2, '0')}</span>` : ''),
    st.split_completed ? `<span class="badge ok">🧩 已完成 SeeThrough 拆层</span>` : '',
  ].filter(Boolean).join(' ');
  $('#curProjBadges').innerHTML = badges;
  renderTokenHud(st.token_usage);

  // In direct mode, avoid showing two identical copies of the same image side-by-side!
  if ($('#compareGrid')) $('#compareGrid').classList.toggle('single-col', isDirectProj);
  if ($('#refImgBox')) $('#refImgBox').style.display = isDirectProj ? 'none' : 'flex';
  if ($('#gateReviseRow')) $('#gateReviseRow').style.display = isDirectProj ? 'none' : 'grid';

  if (!isDirectProj && st.reference_rel) {
    if ($('#refBoxBody').dataset.rel !== st.reference_rel) {
      $('#refBoxBody').dataset.rel = st.reference_rel;
      $('#refBoxBody').innerHTML = `<img src="/ws/${st.reference_rel}" alt="参考图" draggable="false">`;
      refPanZoom.reset();
    }
    $('#refMeta').textContent = st.canvas ? st.canvas.join('×') : '';
  } else if (!isDirectProj) {
    $('#refBoxBody').dataset.rel = '';
    $('#refBoxBody').innerHTML = '<div class="empty-hint">本模式无参考图（自行设计 text2img）</div>';
    refPanZoom.reset();
    $('#refMeta').textContent = 'text2img';
  }

  const strip = $('#attemptStrip');
  const stripSig = (st.attempts || []).map(a => `${a.dir}:${a.sha256 || ''}`).join(',');
  if ($('#attemptStripWrap')) {
    $('#attemptStripWrap').style.display = (isDirectProj && (st.attempts || []).length <= 1) ? 'none' : 'block';
  }
  if (st.attempts && st.attempts.length) {
    if (strip.dataset.sig !== stripSig) {
      strip.dataset.sig = stripSig;
      strip.innerHTML = '';
      for (const att of st.attempts) {
        const d = document.createElement('div');
        d.className = 'attempt-thumb';
        d.dataset.dir = att.dir;
        d.innerHTML = `<img src="/ws/${att.image_rel}?v=${encodeURIComponent(att.sha256 || att.dir)}" alt="${att.dir}"><div style="font-size:11px;margin-top:3px;">${att.dir}</div>`;
        d.onclick = () => renderAttemptImage(att);
        strip.append(d);
      }
    }
    // Preserve user's explicitly clicked attempt on same project; otherwise pick approved/current attempt or latest
    const chosen =
      (prevSelected ? st.attempts.find(a => Number(a.attempt) === Number(prevSelected)) : null)
      || st.attempts.find(a => Number(a.attempt) === Number(st.current_attempt))
      || st.attempts[st.attempts.length - 1];
    renderAttemptImage(chosen);
  } else {
    strip.dataset.sig = '';
    strip.innerHTML = '<div style="color:var(--muted);font-size:12px;">暂无历史出图记录</div>';
    renderAttemptImage(null);
  }

  const gate = $('#gatePanel');
  if (st.attempts?.length) {
    gate.style.display = 'block';
    if (st.waiting_user_approval) {
      gate.className = 'gate-banner';
      $('#btnRunSplit').disabled = true;
    } else {
      gate.className = 'gate-banner approved';
      $('#btnRunSplit').disabled = false;
    }
  } else {
    gate.style.display = 'none';
    $('#btnRunSplit').disabled = true;
  }

  setCompareStageHidden(Boolean(st.split_completed));

  // If the server currently has an active running job for this project, automatically re-attach live polling!
  if (st.active_job && st.active_job.status === 'running') {
    updateResumeButton(st, true);
    if (studioState.activeJobId !== st.active_job.job_id) {
      pollJob(st.active_job.job_id, project);
    }
    return;
  }

  // If user switched away from another running project, detach UI polling without interrupting the other project on server
  if (studioState.activeJobId && studioState.activeJobProject && studioState.activeJobProject !== project) {
    studioState.activeJobId = null;
    studioState.activeJobProject = null;
  }

  // Sync 8-step progress bar from persisted job_state.json or actual project files when no active in-tab pollJob owns it
  if (!studioState.activeJobId) {
    await syncProjectPipeState(project, st);
  }
}

function updateResumeButton(st, isRunning) {
  const btn = $('#btnResumeJob');
  if (!btn) return;
  const ckpt = st?.checkpoints || null;
  // Hide redundant resume button when the approval gate banner is already showing primary approval actions!
  if (isRunning || !ckpt || !ckpt.exists || !ckpt.can_resume || st?.waiting_user_approval || ckpt.next_stage === 'user_review') {
    btn.style.display = 'none';
    return;
  }
  btn.style.display = 'inline-flex';
  btn.textContent = `▶ 从断点继续 (${ckpt.next_stage_label || '下一步'})`;
  btn.title = `自动跳过已完成步骤，直接从「${ckpt.next_stage_label}」继续执行`;
}

function computePipeBadge(steps, status) {
  const doneCnt = steps.filter(x => x.status === 'done').length;
  const curIdx = steps.findIndex(x => x.status === 'running');
  const allStepsDone = steps.length > 0 && steps.every(x => x.status === 'done');
  const waitingReview = steps.some(x => (x.id === 'user_review' || x.key === 'user_review') && x.status === 'pending');
  if (status === 'running') {
    return { cls: 'badge accent', text: `进行中 (${curIdx >= 0 ? (curIdx + 1) : doneCnt}/${steps.length})`, allStepsDone, waitingReview };
  }
  if (status === 'completed') {
    if (allStepsDone) {
      return { cls: 'badge ok', text: `全部完成 (${doneCnt}/${steps.length})`, allStepsDone, waitingReview };
    }
    if (waitingReview) {
      return { cls: 'badge warn', text: `⏸ 待确认放行 (${doneCnt}/${steps.length})`, allStepsDone, waitingReview };
    }
    return { cls: 'badge accent', text: `进度 (${doneCnt}/${steps.length})`, allStepsDone, waitingReview };
  }
  if (status === 'stopped') return { cls: 'badge warn', text: '已暂停', allStepsDone, waitingReview };
  if (status === 'failed') return { cls: 'badge danger', text: '执行失败', allStepsDone, waitingReview };
  if (waitingReview && doneCnt > 0) return { cls: 'badge warn', text: `⏸ 待确认放行 (${doneCnt}/${steps.length})`, allStepsDone, waitingReview };
  return { cls: 'badge accent', text: `进度 (${doneCnt}/${steps.length})`, allStepsDone, waitingReview };
}

function renderPipeSteps(steps, status, stepDetail, elapsedSec) {
  $('#autoPipeBar').style.display = 'block';
  if (elapsedSec !== null && elapsedSec !== undefined) {
    const s = Math.max(0, Math.floor(elapsedSec));
    const m = Math.floor(s / 60), r = s % 60;
    $('#pipeElapsedBadge').textContent = '已耗时 ' + `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
  }
  if (stepDetail) {
    $('#pipeDetailBanner').textContent = (status === 'running' ? '⏳ ' : (status === 'completed' ? '' : (status === 'failed' ? '❌ ' : ''))) + stepDetail;
  }
  const pb = computePipeBadge(steps, status);
  $('#pipePhaseBadge').className = pb.cls;
  $('#pipePhaseBadge').textContent = pb.text;
  $('#btnStopJob').style.display = status === 'running' ? 'inline-flex' : 'none';
  updateResumeButton(studioState.lastProjectStatus, status === 'running');
  if (window.DinoRunner) window.DinoRunner.setJobRunning(status === 'running', status);
  $('#pipeStepsRow').innerHTML = steps.map(s => {
    const cls = s.status === 'done' ? 'ok' : (s.status === 'running' ? 'accent' : (s.status === 'failed' ? 'warn' : ''));
    const icon = s.status === 'done' ? '✅' : (s.status === 'running' ? '⏳' : (s.status === 'failed' ? '❌' : '○'));
    return `<div class="badge ${cls}" style="justify-content:center;padding:6px 6px;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${icon} ${s.label}</div>`;
  }).join('');
}

async function syncProjectPipeState(project, st) {
  if (studioState._diskSyncTimer) {
    clearTimeout(studioState._diskSyncTimer);
    studioState._diskSyncTimer = null;
  }
  const ckpt = st?.checkpoints || {};
  const isDirectProj = st?.gen_mode === 'direct';
  // Read job_state directly from /api/studio/project response (no speculative /ws/.../job_state.json 404 fetch!)
  const js = st?.job_state || null;
  if (js && Array.isArray(js.steps) && js.steps.length) {
    const effectiveStatus = (js.status === 'running' && !st?.active_job) ? 'stopped' : (js.status || 'idle');
    const effectiveDetail = (js.status === 'running' && !st?.active_job && ckpt.can_resume)
      ? `⏸ 检测到中断断点（下一步：${ckpt.next_stage_label}），点击右上角「▶ 从断点继续」将自动跳过已完成步骤并继续执行。`
      : (js.step_detail || '');
    const stepsFixed = js.steps.map(s => (effectiveStatus !== 'running' && s.status === 'running') ? { ...s, status: 'pending' } : s);
    const elapsed = js.started_ts ? ((js.updated_ts || Date.now() / 1000) - js.started_ts) : null;
    renderPipeSteps(stepsFixed, effectiveStatus, effectiveDetail, elapsed);
    if (js.logs && js.logs.length) {
      $('#studioLog').textContent = js.logs.join('\n');
      $('#studioLog').scrollTop = $('#studioLog').scrollHeight;
    }
    const pb = computePipeBadge(stepsFixed, effectiveStatus);
    $('#jobStatusBadge').className = 'badge ' + (pb.allStepsDone && effectiveStatus === 'completed' ? 'ok' : (pb.waitingReview || effectiveStatus === 'failed' || effectiveStatus === 'stopped' ? 'warn' : 'accent'));
    $('#jobStatusBadge').textContent = (effectiveStatus === 'completed' && pb.allStepsDone)
      ? '已完成'
      : (pb.waitingReview ? '待用户确认放行' : (effectiveStatus === 'stopped' ? '已暂停 · 可续跑' : (effectiveStatus === 'failed' ? '失败 · 可续跑' : '运行中')));
    const jsInSplit = ['split', 'qa', 'psd', 'rig', 'verify'].includes(js.phase || '') || js.kind === 'autopipe';
    if (jsInSplit && effectiveStatus !== 'stopped') setCompareStageHidden(true);
    return;
  }

  // Fallback: build accurate 8-step status directly from server-verified disk checkpoints
  const hasGen = Boolean(ckpt.has_gen || (st.attempts && st.attempts.length));
  const hasSplit = Boolean(ckpt.has_split || st.split_completed);
  const hasQa = Boolean(ckpt.has_ultra4k);
  const hasPsd = Boolean(ckpt.has_psd);
  const hasRig = Boolean(ckpt.has_rig);
  const hasVerify = Boolean(ckpt.has_verify);
  const hasApproved = Boolean(ckpt.user_approved || hasSplit);

  const steps = [
    { key: 'prompt', label: isDirectProj ? '1. 检查导入立绘' : '1. 准备生图提示词', status: 'done' },
    { key: 'generate', label: isDirectProj ? '2. 导入正面立绘' : '2. 生成正面立绘', status: hasGen ? 'done' : 'pending' },
    { key: 'user_review', label: '3. 用户确认立绘', status: hasApproved ? 'done' : 'pending' },
    { key: 'split', label: '4. SeeThrough拆层', status: hasSplit ? 'done' : 'pending' },
    { key: 'qa', label: '5. Ultra-4K 升清修补', status: hasQa ? 'done' : 'pending' },
    { key: 'psd', label: '6. Ultra-4K PSD', status: hasPsd ? 'done' : 'pending' },
    { key: 'rig', label: '7. Cubism自动绑定', status: hasRig ? 'done' : 'pending' },
    { key: 'verify', label: '8. SDK实拍验收', status: hasVerify ? 'done' : 'pending' },
  ];
  const allDone = steps.every(s => s.status === 'done');
  const status = allDone ? 'completed' : 'idle';
  let detail = '';
  if (allDone) detail = '✅ 全流程已完成！模型已导出，可点击「前往 Live2D 预览」查看。';
  else if (hasRig) detail = '⏸ 检测到断点：已完成 Cubism 绑定与导出，点击「▶ 从断点继续」即可直接完成 SDK 验收并载入预览。';
  else if (hasPsd) detail = '⏸ 检测到断点：已完成 Ultra-4K PSD 封装，点击「▶ 从断点继续」即可直接跳过前面步骤进入 Cubism 自动绑定。';
  else if (hasQa) detail = '⏸ 检测到断点：已完成 Ultra-4K 3840 升清，点击「▶ 从断点继续」将继续封装 PSD 与绑定。';
  else if (hasSplit) detail = '⏸ 检测到断点：已完成 SeeThrough 拆层，点击「▶ 从断点继续」将跳过拆层直接进入质检与 Ultra-4K 升清。';
  else if (hasApproved) detail = '✅ 立绘已确认放行！点击「▶ 从断点继续」即可启动后台自动拆层与绑定。';
  else if (hasGen) detail = isDirectProj
    ? '✅ 正面立绘已导入（等待确认）：请检查下方立绘，无误后点击上方「✅ 确认立绘，放行并开始拆层与绑定」。'
    : '✅ 正面立绘已生成（等待确认）：满意请点上方「✅ 满意，放行并自动完成拆层与绑定」，如需调整请填写意见后点「✏️ 图像编辑」。';
  else detail = isDirectProj
    ? '📁 直导项目已创建，点击左侧「📥 导入立绘并准备拆层」即可导入。'
    : '📁 项目已创建，点击「▶ 从断点继续」或左侧「🚀 开始生图」即可开始。';

  renderPipeSteps(steps, status, detail, null);
  $('#pipeElapsedBadge').textContent = allDone ? '全部完成' : (hasGen && !hasApproved ? '等待放行' : '已同步磁盘断点');
  $('#jobStatusBadge').className = 'badge ' + (allDone ? 'ok' : (hasGen && !hasApproved ? 'warn' : 'accent'));
  $('#jobStatusBadge').textContent = allDone ? '已完成' : (hasGen && !hasApproved ? '待用户确认放行' : '可从断点继续');
}

async function pollJob(jobId, project) {
  studioState.activeJobId = jobId;
  studioState.activeJobProject = project;
  $('#jobStatusBadge').className = 'badge warn';
  $('#jobStatusBadge').textContent = '运行中';
  $('#autoPipeBar').style.display = 'block';
  $('#btnStopJob').style.display = 'inline-flex';
  updateResumeButton(studioState.lastProjectStatus, true);
  if (window.DinoRunner) window.DinoRunner.setJobRunning(true, 'running');
  let lastPhase = '';
  const startLocal = Date.now();
  const fmtTime = (sec) => {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60), r = s % 60;
    return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
  };
  while (studioState.activeJobId === jobId) {
    let j = null;
    try {
      const resp = await fetch('/api/studio/job?id=' + encodeURIComponent(jobId));
      if (!resp.ok) {
        studioState.activeJobId = null;
        studioState.activeJobProject = null;
        $('#btnStopJob').style.display = 'none';
        if (window.DinoRunner) window.DinoRunner.setJobRunning(false, 'stopped');
        await loadProjectStatus(project).catch(() => {});
        break;
      }
      j = await resp.json();
    } catch (err) {
      await new Promise(r => setTimeout(r, 2000));
      continue;
    }
    if (studioState.activeJobId !== jobId) break;
    const elapsedSec = j.started_ts ? (Date.now() / 1000 - j.started_ts) : ((Date.now() - startLocal) / 1000);
    $('#pipeElapsedBadge').textContent = '已耗时 ' + fmtTime(elapsedSec);
    if (j.token_usage) {
      renderTokenHud(j.token_usage);
    }
    if (j.step_detail) {
      $('#pipeDetailBanner').textContent = (j.status === 'running' ? '⏳ ' : (j.status === 'completed' || j.status === 'stopped' ? '' : '❌ ')) + j.step_detail;
    }
    if (j.steps && j.steps.length) {
      $('#autoPipeBar').style.display = 'block';
      const pb = computePipeBadge(j.steps, j.status);
      $('#pipePhaseBadge').className = pb.cls;
      $('#pipePhaseBadge').textContent = pb.text;
      $('#pipeStepsRow').innerHTML = j.steps.map(s => {
        const cls = s.status === 'done' ? 'ok' : (s.status === 'running' ? 'accent' : (s.status === 'failed' ? 'warn' : ''));
        const icon = s.status === 'done' ? '✅' : (s.status === 'running' ? '⏳' : (s.status === 'failed' ? '❌' : '○'));
        return `<div class="badge ${cls}" style="justify-content:center;padding:6px 6px;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${icon} ${s.label}</div>`;
      }).join('');
    }
    if (j.phase && j.phase !== lastPhase) {
      if (['split', 'qa', 'psd', 'rig', 'verify'].includes(j.phase)) {
        setCompareStageHidden(true);
      }
      if (['qwen_qa', 'user_review', 'split', 'qa'].includes(j.phase)) {
        loadProjectStatus(project).catch(() => {});
      }
      lastPhase = j.phase;
    }
    if (j.logs) {
      $('#studioLog').textContent = j.logs.join('\n');
      $('#studioLog').scrollTop = $('#studioLog').scrollHeight;
    }
    if (j.status !== 'running') {
      studioState.activeJobId = null;
      studioState.activeJobProject = null;
      $('#btnStopJob').style.display = 'none';
      if (window.DinoRunner) window.DinoRunner.setJobRunning(false, j.status);
      const pb = computePipeBadge(j.steps || [], j.status);
      $('#jobStatusBadge').className = 'badge ' + (j.status === 'completed' && pb.allStepsDone ? 'ok' : 'warn');
      $('#jobStatusBadge').textContent = (j.status === 'completed' && pb.allStepsDone)
        ? '已完成'
        : (pb.waitingReview ? '待用户确认放行' : (j.status === 'stopped' ? '已暂停' : '失败'));
      await refreshProjects(project);
      await loadModelList();
      break;
    }
    await new Promise(r => setTimeout(r, 1200));
  }
}

$('#btnResumeJob').onclick = async () => {
  const project = studioState.activeProject;
  if (!project) return;
  const btn = $('#btnResumeJob');
  const origTxt = btn.textContent;
  btn.disabled = true;
  btn.textContent = '⏳ 正在检测断点…';
  if (studioState._diskSyncTimer) { clearTimeout(studioState._diskSyncTimer); studioState._diskSyncTimer = null; }
  try {
    const res = await fetch('/api/studio/resume', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project,
        attempt: studioState.selectedAttempt,
        compute_backend: $('#selComputeBackend').value,
      }),
    }).then(r => r.json());
    if (!res.ok) {
      $('#pipeDetailBanner').textContent = '❌ 断点继续失败：' + (res.error || '未知错误');
      appendStudioLog('断点继续失败: ' + res.error);
      return;
    }
    if (res.already_completed) {
      $('#pipeDetailBanner').textContent = '✅ 该项目全部步骤已完成，最终模型已载入预览页！';
      appendStudioLog('✅ 项目已完成，已自动载入最终模型预览。');
      await loadModelList();
      await loadProjectStatus(project);
      return;
    }
    if (res.reattached) {
      appendStudioLog(`🔗 已重新连接正在运行的后台任务: ${res.job_id}`);
    } else {
      appendStudioLog(`▶ 已从断点 (${res.resumed_from || 'auto'}) 继续执行任务: ${res.job_id}`);
    }
    if (['split', 'qa', 'psd', 'rig', 'verify', 'user_review'].includes(res.resumed_from || '')) {
      setCompareStageHidden(true);
    }
    pollJob(res.job_id, res.project || project);
  } catch (err) {
    $('#pipeDetailBanner').textContent = '❌ 断点继续请求异常：' + err.message;
    appendStudioLog('断点继续请求异常: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = origTxt;
  }
};

$('#btnStopJob').onclick = async () => {
  const btn = $('#btnStopJob');
  btn.disabled = true;
  btn.textContent = '⏳ 正在停止…';
  if (studioState._diskSyncTimer) { clearTimeout(studioState._diskSyncTimer); studioState._diskSyncTimer = null; }
  const curJob = studioState.activeJobId;
  studioState.activeJobId = null;
  try {
    const res = await fetch('/api/studio/stop', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_id: curJob, project: studioState.activeProject }),
    }).then(r => r.json());
    const killedMsg = (res.killed_pids && res.killed_pids.length) ? `（已强杀进程树 PID: ${res.killed_pids.join(', ')}）` : '';
    $('#pipeDetailBanner').textContent = `⏹ 已暂停/停止当前步骤${killedMsg}，并已同步暂停云端 GPU 停止计费。你可以自由选择任意历史版本放行或修图。`;
    $('#pipePhaseBadge').className = 'badge warn';
    $('#pipePhaseBadge').textContent = '已暂停';
    $('#jobStatusBadge').className = 'badge warn';
    $('#jobStatusBadge').textContent = '已暂停';
    appendStudioLog(`⏹ 已停止当前步骤${killedMsg}并暂停云端 GPU。`);
    if (studioState.activeProject) await loadProjectStatus(studioState.activeProject);
  } catch (err) {
    appendStudioLog('停止任务异常: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '⏹ 暂停/停止当前步骤';
    btn.style.display = 'none';
    if (window.DinoRunner) window.DinoRunner.setJobRunning(false, 'stopped');
  }
};

/* ==================== PIXEL JRPG GPT DRAGON GIRL vs ERROR RUNNER ==================== */
(function initDinoRunner() {
  const wrap = $('#dinoWidget');
  const canvas = $('#dinoCanvas');
  const scoreEl = $('#dinoScoreText');
  const statusEl = $('#dinoStatusText');
  const dotEl = $('#dinoLiveDot');
  const toggleBtn = $('#btnToggleDino');
  const wheelBtn = $('#btnWheelchairMode');
  if (!wrap || !canvas) return;
  const ctx = canvas.getContext('2d');
  const W = 720, H = 126, GROUND = 106, PX = 3;

  // Minimalist JRPG chibi GPT Dragon Girl palette (silver-white hair/horns/tail + OpenAI emerald eyes/accents)
  const PAL = {
    H: '#f1f5f9', // silver-white hair, horns, cropped jacket
    S: '#b4c3d4', // silver-gray hair shade & dragon tail
    G: '#10a37f', // OpenAI emerald green eyes, hairclip, bow, tail tip & wheelchair hub
    L: '#56e3b8', // bright emerald highlight / aura
    F: '#fde0cc', // warm JRPG pixel skin
    D: '#353c48', // dark charcoal skirt & shoes
    W: '#ced9e8', // tiny dragon wing
    M: '#96a5b8', // wheelchair metal frame & wheel rim
    K: '#5a6678', // wheelchair dark frame / shadow
    O: '#ff8a3d', // turbo flame outer
    Y: '#ffe066', // turbo flame core
    R: '#ff4d4f', // dizzy / error red
  };

  // Ultra-compact squished JRPG chibi sprites (14x11 standing, 15x8 ducking, 17x14 wheelchair)
  const SPR_RUN_0 = [
    '...H......H...',
    '....SHHHHS....',
    '..SHHHHHHHHS..',
    '..SSHFFHFFHS..',
    '..SSHFGFFGFH..',
    '.W.SSHFFFFH...',
    '.WWSHHGGHH....',
    '..SSHHDDHH....',
    '.S..SDDDDD....',
    'GS..DDDDDD....',
    '....D....D....',
  ];
  const SPR_RUN_1 = [
    '...H......H...',
    '....SHHHHS....',
    '..SHHHHHHHHS..',
    '..SSHFFHFFHS..',
    '..SSHFGFFGFH..',
    '..WSSHFFFFH...',
    '.WWSHHGGHH....',
    '.S.SHHDDHH....',
    'GS..SDDDDD....',
    '....DDDDDD....',
    '......DD......',
  ];
  const SPR_DEAD = [
    '...H......H...',
    '....SHHHHS....',
    '..SHHHHHHHHS..',
    '..SSHFFHFFHS..',
    '..SSHFRFFRFH..',
    '.W.SSHFFFFH...',
    '.WWSHHGGHH....',
    '..SSHHDDHH....',
    '.S..SDDDDD....',
    'GS..DDDDDD....',
    '....D....D....',
  ];
  const SPR_DUCK_0 = [
    '....H......H...',
    '....SHHHHHHS...',
    '.W.SHHHHHHHHS..',
    '.WWSSHFFHFFHS..',
    '..SSSHFGFFGFH..',
    'GS..SSHHGGHH...',
    '.SS..SDDDDDD...',
    '.....D....D....',
  ];
  const SPR_DUCK_1 = [
    '....H......H...',
    '....SHHHHHHS...',
    '..WSHHHHHHHHS..',
    '.WWSSHFFHFFHS..',
    'G.SSSHFGFFGFH..',
    '.SS.SSHHGGHH...',
    '.....SDDDDDD...',
    '.......DD......',
  ];
  const SPR_WHEEL_0 = [
    '.....H......H....',
    '......SHHHHS.....',
    '....SHHHHHHHHS...',
    '....SSHFFHFFHS...',
    '....SSHFGFFGFH...',
    '...KWSSHFFFFH....',
    '...KWSHHGGHH.....',
    '.YYK.SHHDDHHM....',
    'OO.K.MMMMMMMK....',
    '....M..M..M..M...',
    '...M...G...M..M..',
    '...M.M.M.M.M..MM.',
    '....M..M..M..MM..',
    '.....MMMMM....M..',
  ];
  const SPR_WHEEL_1 = [
    '.....H......H....',
    '......SHHHHS.....',
    '....SHHHHHHHHS...',
    '....SSHFFHFFHS...',
    '....SSHFGFFGFH...',
    '...KWSSHFFFFH....',
    '...KWSHHGGHH.....',
    'OO.K.SHHDDHHM....',
    '.YYK.MMMMMMMK....',
    '....M.M.M.M..M...',
    '...M...G...M..M..',
    '...M..M.M..M..MM.',
    '....M.M.M.M..MM..',
    '.....MMMMM....M..',
  ];

  // Minimalist 3x5 pixel bitmap font for stretched ERROR & popups
  const PX_FONT = {
    E: ['111', '100', '110', '100', '111'],
    R: ['110', '101', '110', '101', '101'],
    O: ['111', '101', '101', '101', '111'],
    S: ['111', '100', '111', '001', '111'],
    M: ['101', '111', '111', '101', '101'],
    A: ['010', '101', '111', '101', '101'],
    H: ['101', '101', '111', '101', '101'],
    G: ['111', '100', '101', '101', '111'],
    V: ['101', '101', '101', '101', '010'],
    '!': ['1', '1', '1', '0', '1'],
    '+': ['000', '010', '111', '010', '000'],
    '5': ['111', '100', '111', '001', '111'],
    '0': ['111', '101', '101', '101', '111'],
    ' ': ['00', '00', '00', '00', '00'],
  };

  let hiScore = Number(localStorage.getItem('live2d_dino_hi') || 0) || 0;
  let rafId = null, lastTs = 0, userHidden = false;
  const g = {
    started: false, over: false, score: 0, speed: 310, t: 0,
    wheelchair: false, smashedCount: 0, shake: 0,
    dino: { x: 52, y: GROUND, vy: 0, duck: false },
    obs: [], smashed: [], sparks: [], popups: [],
    clouds: [{ x: 160, y: 24 }, { x: 430, y: 36 }, { x: 620, y: 18 }],
    pebbles: Array.from({ length: 24 }, (_, i) => ({ x: i * 32 + (i * 7) % 13, y: GROUND + 4 + (i % 3) * 4, w: 3 + (i % 3) * 3 })),
    nextObsIn: 0.9,
  };

  function pad5(n) { return String(Math.floor(n)).padStart(5, '0'); }
  function updateHud() {
    const smashTag = g.smashedCount > 0 ? ` · 创飞 ${g.smashedCount}` : '';
    scoreEl.textContent = `HI ${pad5(hiScore)} · ${pad5(g.score)}${smashTag}`;
  }
  function updateWheelchairBtn() {
    if (!wheelBtn) return;
    wheelBtn.classList.toggle('wheelchair-on', g.wheelchair);
    wheelBtn.textContent = g.wheelchair ? '♿ 轮椅模式: 开 (全创飞!)' : '♿ 轮椅模式: 关';
  }

  function resetRun(startNow = true) {
    g.started = startNow;
    g.over = false;
    g.score = 0;
    g.smashedCount = 0;
    g.speed = 310;
    g.t = 0;
    g.shake = 0;
    g.dino = { x: 52, y: GROUND, vy: 0, duck: false };
    g.obs = [];
    g.smashed = [];
    g.sparks = [];
    g.popups = [];
    g.nextObsIn = 0.72;
    updateHud();
  }

  function toggleWheelchair() {
    g.wheelchair = !g.wheelchair;
    updateWheelchairBtn();
    if (g.wheelchair) {
      if (!g.started) resetRun(true);
      else if (g.over) {
        g.over = false;
        g.obs = [];
        g.nextObsIn = 0.45;
      }
      // Burst of emerald sparks when activating wheelchair turbo!
      for (let i = 0; i < 12; i++) {
        const a = (Math.PI * 2 * i) / 12;
        g.sparks.push({
          x: g.dino.x + 24, y: g.dino.y - 16,
          vx: Math.cos(a) * (80 + Math.random() * 90),
          vy: Math.sin(a) * (70 + Math.random() * 80) - 40,
          c: i % 2 === 0 ? '#56e3b8' : '#ffe066',
          s: 3, life: 0.45,
        });
      }
    }
    ensureLoop();
  }

  function jump() {
    if (wrap.style.display === 'none') return;
    if (!g.started) { resetRun(true); g.dino.vy = -465; return; }
    if (g.over) { resetRun(true); return; }
    if (g.dino.y >= GROUND - 1) g.dino.vy = -465;
  }

  function drawSprite(grid, ox, bottomY, scale = PX) {
    const h = grid.length * scale;
    const topY = Math.round(bottomY - h);
    const rx = Math.round(ox);
    for (let r = 0; r < grid.length; r++) {
      const row = grid[r];
      for (let c = 0; c < row.length; c++) {
        const ch = row[c];
        if (ch === '.') continue;
        const col = PAL[ch];
        if (!col) continue;
        ctx.fillStyle = col;
        ctx.fillRect(rx + c * scale, topY + r * scale, scale, scale);
      }
    }
  }

  function drawPixelWord(word, x, y, cw, ch, color, shadowColor = null) {
    let curX = 0;
    const gap = cw < 2 ? 2 : 1;
    const shX = cw < 2 ? 0 : Math.max(1, Math.round(cw * 0.5));
    const shY = Math.max(1, Math.round(ch * 0.22));
    for (const chKey of word) {
      const glyph = PX_FONT[chKey] || PX_FONT[' '];
      const gw = glyph[0].length;
      for (let r = 0; r < glyph.length; r++) {
        for (let c = 0; c < gw; c++) {
          if (glyph[r][c] !== '1') continue;
          const px = Math.round(x + (curX + c) * cw);
          const py = Math.round(y + r * ch);
          if (shadowColor) {
            ctx.fillStyle = shadowColor;
            ctx.fillRect(px + shX, py + shY, Math.ceil(cw), Math.ceil(ch));
          }
          ctx.fillStyle = color;
          ctx.fillRect(px, py, Math.ceil(cw), Math.ceil(ch));
        }
      }
      curX += gw + gap;
    }
  }

  function drawErrorObs(o, frame) {
    const jitter = (o.kind === 'air' && (frame % 4 === 0)) ? 2 : 0;
    const bob = o.kind === 'air' ? ((frame % 2 === 0) ? -2 : 2) : 0;
    const col = o.kind === 'air'
      ? ((frame % 3 === 0) ? '#ff7a45' : '#ff3b6b')
      : '#ff4d4f';
    const shd = o.kind === 'air' ? '#5e172a' : '#571519';
    if (o.count === 2) {
      drawPixelWord('ERROR', o.x + jitter, o.y + bob, o.cw, o.ch, col, shd);
      drawPixelWord('ERROR', o.x + o.singleW + 4 + jitter, o.y + 6 + bob, o.cw, Math.max(4, o.ch - 1), '#ff6b6b', shd);
    } else {
      drawPixelWord('ERROR', o.x + jitter, o.y + bob, o.cw, o.ch, col, shd);
    }
  }

  function drawDragonGirl(frame) {
    const { x, y, duck } = g.dino;
    if (g.wheelchair) {
      // Subtle emerald-gold speed aura lines behind wheelchair
      if (g.started && !g.over) {
        ctx.fillStyle = 'rgba(86,227,184,0.35)';
        ctx.fillRect(Math.round(x - 18 - (frame % 3) * 4), Math.round(y - 26), 14, 2);
        ctx.fillRect(Math.round(x - 24 - ((frame + 1) % 3) * 5), Math.round(y - 12), 18, 2);
        ctx.fillStyle = 'rgba(255,224,102,0.35)';
        ctx.fillRect(Math.round(x - 14 - ((frame + 2) % 3) * 4), Math.round(y - 18), 10, 2);
      }
      drawSprite(frame % 2 === 0 ? SPR_WHEEL_0 : SPR_WHEEL_1, x - 4, y, PX);
      return;
    }
    if (g.over) {
      drawSprite(SPR_DEAD, x, y, PX);
      drawPixelWord('!', x + 18, y - 48, 2, 2, '#ff4d4f');
      return;
    }
    if (duck && y >= GROUND - 1) {
      drawSprite(frame % 2 === 0 ? SPR_DUCK_0 : SPR_DUCK_1, x - 2, y, PX);
      return;
    }
    const spr = (y < GROUND - 1) ? SPR_RUN_0 : (frame % 2 === 0 ? SPR_RUN_0 : SPR_RUN_1);
    drawSprite(spr, x, y, PX);
  }

  function smashObstacle(o) {
    g.smashedCount += 1;
    g.score += 50;
    g.shake = 0.11;
    g.smashed.push({
      ...o,
      vx: 440 + Math.random() * 260,
      vy: -(250 + Math.random() * 210),
      rot: 0,
      vrot: (Math.random() < 0.5 ? 1 : -1) * (9 + Math.random() * 7),
      life: 1.35,
    });
    const ix = o.x + o.w * 0.35, iy = o.y + o.h * 0.5;
    for (let i = 0; i < 12; i++) {
      const ang = -Math.PI * 0.75 + Math.random() * Math.PI * 1.1;
      const spd = 110 + Math.random() * 240;
      g.sparks.push({
        x: ix, y: iy,
        vx: Math.cos(ang) * spd + 140,
        vy: Math.sin(ang) * spd - 60,
        c: i % 3 === 0 ? '#ff4d4f' : (i % 3 === 1 ? '#ffe066' : '#56e3b8'),
        s: i % 2 === 0 ? 3 : 2,
        life: 0.48 + Math.random() * 0.2,
      });
    }
    g.popups.push({ text: '+50', x: Math.max(g.dino.x + 28, ix), y: Math.max(22, iy - 12), vy: -52, life: 0.65 });
  }

  function spawnObstacle() {
    const allowAir = (g.score > 160 || g.wheelchair) && Math.random() < 0.32;
    if (allowAir) {
      // Horizontally stretched flying pixel ERROR (19 cols x 5 rows)
      const cw = 3, ch = Math.random() < 0.5 ? 2 : 3;
      const w = 19 * cw, h = 5 * ch;
      const heights = g.wheelchair
        ? [GROUND - 24, GROUND - 38, GROUND - 50]
        : [GROUND - 22, GROUND - 38, GROUND - 56];
      g.obs.push({ kind: 'air', x: W + 24, y: heights[Math.floor(Math.random() * heights.length)], w, h, cw, ch, count: 1, singleW: w });
    } else {
      // Vertically stretched ground pixel ERROR (replaces cactus)
      const variant = Math.random();
      if (variant < 0.34) {
        // Tall skinny stretched ERROR (gap=2 => 5*3 + 4*2 = 23 cols)
        const cw = 1, ch = 8;
        const w = 23 * cw, h = 5 * ch;
        g.obs.push({ kind: 'ground', x: W + 24, y: GROUND - h, w, h, cw, ch, count: 1, singleW: w });
      } else if (variant < 0.68) {
        // Medium wide stretched ERROR
        const cw = 2, ch = Math.random() < 0.5 ? 6 : 5;
        const w = 19 * cw, h = 5 * ch;
        g.obs.push({ kind: 'ground', x: W + 24, y: GROUND - h, w, h, cw, ch, count: 1, singleW: w });
      } else {
        // Double stretched ERROR pillars
        const cw = 1, ch = 7;
        const sw = 23 * cw, h = 5 * ch;
        g.obs.push({ kind: 'ground', x: W + 24, y: GROUND - h, w: sw * 2 + 6, h, cw, ch, count: 2, singleW: sw });
      }
    }
  }

  function tick(ts) {
    if (wrap.style.display === 'none') { rafId = null; return; }
    const dt = lastTs ? Math.min(0.045, (ts - lastTs) / 1000) : 0.016;
    lastTs = ts;

    if (g.started && !g.over) {
      g.t += dt;
      const baseSpd = Math.min(600, 310 + g.score * 0.22);
      g.speed = g.wheelchair ? Math.min(690, baseSpd + 95) : baseSpd;
      g.score += dt * (g.wheelchair ? 18 : 15);
      if (g.score > hiScore) {
        hiScore = Math.floor(g.score);
        localStorage.setItem('live2d_dino_hi', String(hiScore));
      }
      updateHud();

      const grav = g.dino.duck ? 2600 : 1550;
      g.dino.vy += grav * dt;
      g.dino.y += g.dino.vy * dt;
      if (g.dino.y >= GROUND) { g.dino.y = GROUND; g.dino.vy = 0; }

      // Emit pixel turbo sparks behind wheelchair
      if (g.wheelchair && Math.random() < 0.45) {
        g.sparks.push({
          x: g.dino.x - 4, y: g.dino.y - 11 - Math.random() * 8,
          vx: -120 - Math.random() * 90, vy: (Math.random() - 0.5) * 45,
          c: Math.random() < 0.5 ? '#ff8a3d' : '#56e3b8', s: 2, life: 0.24,
        });
      }

      g.nextObsIn -= dt;
      if (g.nextObsIn <= 0) {
        spawnObstacle();
        const pace = g.wheelchair ? 0.78 : 1.0;
        g.nextObsIn = (Math.max(0.52, 1.28 - g.speed / 1250) + Math.random() * 0.48) * pace;
      }
      for (const o of g.obs) o.x -= g.speed * dt;
      g.obs = g.obs.filter(o => o.x + o.w > -30);

      for (const c of g.clouds) { c.x -= g.speed * 0.14 * dt; if (c.x < -50) c.x = W + 30; }
      for (const p of g.pebbles) { p.x -= g.speed * dt; if (p.x < -12) p.x = W + Math.random() * 20; }

      // Hitbox: in Wheelchair Mode, generous emerald bumper sweeps ALL ground & flying ERRORs!
      const dBox = g.wheelchair
        ? { x: g.dino.x - 2, y: Math.min(g.dino.y - 58, GROUND - 62), w: 54, h: 66 }
        : (g.dino.duck && g.dino.y >= GROUND - 1
          ? { x: g.dino.x + 6, y: g.dino.y - 21, w: 32, h: 19 }
          : { x: g.dino.x + 9, y: g.dino.y - 30, w: 24, h: 28 });

      const keepObs = [];
      for (const o of g.obs) {
        const oBox = { x: o.x + 2, y: o.y + 2, w: Math.max(4, o.w - 4), h: Math.max(4, o.h - 4) };
        const hit = dBox.x < oBox.x + oBox.w && dBox.x + dBox.w > oBox.x && dBox.y < oBox.y + oBox.h && dBox.y + dBox.h > oBox.y;
        if (hit) {
          if (g.wheelchair) {
            smashObstacle(o);
            continue;
          } else {
            g.over = true;
          }
        }
        keepObs.push(o);
      }
      g.obs = keepObs;
    } else if (!g.started) {
      g.t += dt * 0.7;
      for (const c of g.clouds) { c.x -= 24 * dt; if (c.x < -50) c.x = W + 30; }
      for (const p of g.pebbles) { p.x -= 100 * dt; if (p.x < -12) p.x = W + Math.random() * 20; }
    }

    // Update flying smashed ERRORs, pixel sparks, popups & micro screen-shake
    if (g.shake > 0) g.shake = Math.max(0, g.shake - dt);
    for (const s of g.smashed) {
      s.vy += 1050 * dt;
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      s.rot += s.vrot * dt;
      s.life -= dt;
    }
    g.smashed = g.smashed.filter(s => s.life > 0 && s.x < W + 160 && s.y < H + 120);
    for (const sp of g.sparks) {
      sp.vy += 420 * dt;
      sp.x += sp.vx * dt;
      sp.y += sp.vy * dt;
      sp.life -= dt;
    }
    g.sparks = g.sparks.filter(sp => sp.life > 0);
    for (const pp of g.popups) {
      pp.y += pp.vy * dt;
      pp.life -= dt;
    }
    g.popups = g.popups.filter(pp => pp.life > 0);

    // Render crisp minimalist pixel scene
    ctx.imageSmoothingEnabled = false;
    ctx.save();
    if (g.shake > 0) {
      const mag = Math.ceil((g.shake / 0.11) * 3);
      ctx.translate(Math.round((Math.random() - 0.5) * 2 * mag), Math.round((Math.random() - 0.5) * 2 * mag));
    }

    ctx.fillStyle = '#1b1d22';
    ctx.fillRect(-6, -6, W + 12, H + 12);

    // Minimalist pixel clouds
    ctx.fillStyle = '#2d323c';
    for (const c of g.clouds) {
      const cx = Math.round(c.x), cy = Math.round(c.y);
      ctx.fillRect(cx, cy, 24, 6);
      ctx.fillRect(cx + 6, cy - 3, 12, 3);
    }

    // Crisp pixel ground
    ctx.fillStyle = g.wheelchair ? '#10a37f' : '#4a5260';
    ctx.fillRect(0, GROUND, W, 2);
    ctx.fillStyle = '#383f4c';
    for (const p of g.pebbles) ctx.fillRect(Math.round(p.x), Math.round(p.y), p.w, 2);

    const frame = Math.floor(g.t * (g.wheelchair ? 14 : 10));
    for (const o of g.obs) drawErrorObs(o, frame);

    // Draw smashed ERRORs tumbling & flying off!
    for (const s of g.smashed) {
      ctx.save();
      ctx.translate(Math.round(s.x + s.w * 0.5), Math.round(s.y + s.h * 0.5));
      ctx.rotate(s.rot);
      drawErrorObs({ ...s, x: -s.w * 0.5, y: -s.h * 0.5 }, frame);
      ctx.restore();
    }

    // Draw GPT Dragon Girl
    drawDragonGirl(frame);

    // Pixel sparks & +50 popups
    for (const sp of g.sparks) {
      ctx.fillStyle = sp.c;
      ctx.fillRect(Math.round(sp.x), Math.round(sp.y), sp.s, sp.s);
    }
    for (const pp of g.popups) {
      drawPixelWord(pp.text, pp.x, pp.y, 2, 2, '#56e3b8', '#153a2e');
    }

    if (!g.started) {
      ctx.fillStyle = '#a4b0c0';
      ctx.font = '11px ui-monospace, Consolas, "Microsoft YaHei", sans-serif';
      ctx.fillText('进程持续运行中 · 点击 / 空格跳 ERROR · 按 W 开♿轮椅模式全创飞', 112, 54);
    } else if (g.over) {
      drawPixelWord('GAME OVER', W / 2 - 58, 34, 3, 3, '#f1f5f9', '#571519');
      ctx.fillStyle = '#9ea8b8';
      ctx.font = '11px ui-monospace, Consolas, "Microsoft YaHei", sans-serif';
      ctx.fillText('按 Space / 点击重开 · 或按 W 开启♿轮椅模式直接创飞所有 ERROR', W / 2 - 168, 68);
    }
    ctx.restore();

    rafId = requestAnimationFrame(tick);
  }

  function ensureLoop() {
    if (!rafId && wrap.style.display !== 'none') {
      lastTs = 0;
      rafId = requestAnimationFrame(tick);
    }
  }

  canvas.addEventListener('pointerdown', e => { e.preventDefault(); jump(); });
  if (wheelBtn) wheelBtn.onclick = e => { e.stopPropagation(); toggleWheelchair(); };
  window.addEventListener('keydown', e => {
    if (wrap.style.display === 'none') return;
    const tag = (document.activeElement?.tagName || '').toUpperCase();
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (e.code === 'Space' || e.code === 'ArrowUp') { e.preventDefault(); jump(); }
    else if (e.code === 'ArrowDown') { e.preventDefault(); g.dino.duck = true; }
    else if (e.code === 'KeyW') { e.preventDefault(); toggleWheelchair(); }
  });
  window.addEventListener('keyup', e => {
    if (e.code === 'ArrowDown') g.dino.duck = false;
  });

  toggleBtn.onclick = () => {
    const showing = wrap.style.display !== 'none';
    userHidden = showing;
    wrap.style.display = showing ? 'none' : 'block';
    if (!showing) { updateHud(); updateWheelchairBtn(); ensureLoop(); }
  };

  window.DinoRunner = {
    setJobRunning(running, status) {
      dotEl.style.background = running ? 'var(--ok)' : (status === 'completed' ? 'var(--accent)' : 'var(--warn)');
      dotEl.style.animation = running ? 'dinoPulse 1.2s infinite' : 'none';
      statusEl.textContent = running
        ? '后台进程运行中 · 空格 / ↑ / 点击跳跃，↓ 下蹲，W 轮椅模式'
        : (status === 'completed' ? '✅ 后台任务已完成！（可继续玩或点「🐉 龙娘小游戏」收起）' : '后台任务已停止');
      if (running && !userHidden) {
        wrap.style.display = 'block';
        updateHud();
        updateWheelchairBtn();
        ensureLoop();
      } else if (!running && !g.started) {
        wrap.style.display = 'none';
      }
    },
  };
})();

function enterNewProjectDraft() {
  if (studioState._diskSyncTimer) { clearTimeout(studioState._diskSyncTimer); studioState._diskSyncTimer = null; }
  showCreateError('');
  studioState.activeProject = null;
  studioState.lastProjectStatus = null;
  studioState.selectedAttempt = null;
  studioState.uploadedPath = null;
  studioState.uploadedName = null;
  studioState.userExpandedCompare = false;
  const isDirect = studioState.genMode === 'direct';
  $('#existingProjectSelect').value = '';
  $('#inpProject').value = '';
  $('#inpDesignPrompt').value = '';
  $('#uploadPreview').src = '';
  $('#uploadPreview').style.display = 'none';
  $('#curProjTitle').textContent = '✨ 新建项目（未创建）';
  $('#curProjBadges').innerHTML = '<span class="badge accent">草稿模式 · 不会自动开始生图</span>';
  renderTokenHud(null);
  setCompareStageHidden(false);
  if ($('#compareGrid')) $('#compareGrid').classList.toggle('single-col', isDirect);
  if ($('#refImgBox')) $('#refImgBox').style.display = isDirect ? 'none' : 'flex';
  if ($('#attemptStripWrap')) $('#attemptStripWrap').style.display = 'block';
  $('#refBoxBody').dataset.rel = '';
  $('#refBoxBody').innerHTML = '<div class="empty-hint">上传参考图后在此预览（点击「📁 仅创建项目」可先建项不生图，或直接点右侧主按钮启动）</div>';
  $('#refMeta').textContent = '—';
  refPanZoom.reset();
  $('#attemptStrip').dataset.sig = '';
  $('#attemptStrip').innerHTML = '<div style="color:var(--muted);font-size:12px;">新项目尚未生成立绘</div>';
  renderAttemptImage(null);
  $('#gatePanel').style.display = 'none';
  $('#btnRunSplit').disabled = true;
  $('#autoPipeBar').style.display = 'none';
  $('#btnResumeJob').style.display = 'none';
  $('#jobStatusBadge').className = 'badge';
  $('#jobStatusBadge').textContent = '空闲';
  $('#studioLog').textContent = isDirect
    ? '已进入新建项目模式（直导）：填写项目名并上传正面全身立绘后，点击「📥 导入立绘并准备拆层」。如需查看旧项目请在左下角「已有项目切换」中选择。'
    : '已进入新建项目模式：填写项目名并上传参考图后，可点「📁 仅创建项目」先建项，或直接点「🚀 开始生图」。如需查看旧项目请在左下角「已有项目切换」中选择。';
  updateModeUI();
}

$('#btnNewBlankProject').onclick = enterNewProjectDraft;
$('#btnNewProjQuick').onclick = enterNewProjectDraft;

function buildCreatePayload() {
  const isDirect = studioState.genMode === 'direct';
  return {
    project: $('#inpProject').value.trim(),
    gen_mode: studioState.genMode,
    provider: isDirect ? 'direct' : $('#providerSelect').value,
    input_path: studioState.uploadedPath,
    design_prompt: isDirect ? '' : $('#inpDesignPrompt').value.trim(),
    canvas: isDirect ? '' : $('#selCanvas').value,
    compute_backend: $('#selComputeBackend').value,
  };
}

$('#btnCreateOnly').onclick = async () => {
  showCreateError('');
  const payload = buildCreatePayload();
  const isDirect = payload.gen_mode === 'direct';
  const btn = $('#btnCreateOnly');
  btn.disabled = true;
  $('#studioLog').textContent = '正在创建项目…';
  try {
    const res = await fetch('/api/studio/create', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(r => r.json());
    if (!res.ok) {
      // Show creation error strictly inside Card 3 form banner; never stack onto an old project's pipeline progress!
      showCreateError('创建项目失败：' + res.error);
      appendStudioLog('创建项目失败: ' + res.error);
      return;
    }
    if (res.renamed_from) {
      appendStudioLog(`原项目名 "${res.renamed_from}" 已存在，已自动新建为 "${res.project}"（不覆盖旧数据）`);
    }
    $('#inpProject').value = res.project;
    studioState.uploadedPath = null;
    studioState.uploadedName = null;
    await refreshProjects(res.project);
    $('#autoPipeBar').style.display = 'block';
    $('#pipePhaseBadge').className = 'badge ok';
    $('#pipePhaseBadge').textContent = '已创建';
    $('#pipeElapsedBadge').textContent = '就绪';
    $('#pipeDetailBanner').textContent = isDirect
      ? `✅ 直导项目「${res.project}」已创建完成。点击左侧「📥 导入立绘并准备拆层」即可导入立绘。`
      : `✅ 项目「${res.project}」已创建完成（尚未调用 GPU 生图）。确认参考图与用卡设置无误后，点击左侧「🚀 开始生图」即可开始。`;
    appendStudioLog(`✅ 已创建项目 ${res.project}。`);
  } catch (err) {
    showCreateError('创建请求失败：' + err.message);
    appendStudioLog('创建请求异常: ' + err.message);
  } finally {
    btn.disabled = false;
  }
};

$('#btnStartGen').onclick = async () => {
  showCreateError('');
  const typedName = $('#inpProject').value.trim();
  const canRunExisting = Boolean(
    studioState.activeProject
    && !studioState.uploadedPath
    && (!typedName || typedName === studioState.activeProject)
  );
  const btn = $('#btnStartGen');
  btn.disabled = true;
  try {
    if (canRunExisting) {
      const isDirectProj = studioState.lastProjectStatus?.gen_mode === 'direct';
      $('#autoPipeBar').style.display = 'block';
      $('#pipeDetailBanner').textContent = isDirectProj
        ? `⏳ 正在为项目「${studioState.activeProject}」导入正面立绘…`
        : `⏳ 正在为项目「${studioState.activeProject}」提交生图任务…`;
      $('#studioLog').textContent = `正在为已有项目 ${studioState.activeProject} 启动任务…`;
      const res = await fetch('/api/studio/generate', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project: studioState.activeProject,
          design_prompt: isDirectProj ? '' : $('#inpDesignPrompt').value.trim(),
          compute_backend: $('#selComputeBackend').value,
        }),
      }).then(r => r.json());
      if (!res.ok) {
        showCreateError('启动失败：' + res.error);
        appendStudioLog('启动失败: ' + res.error);
        return;
      }
      appendStudioLog(`已为项目 ${res.project} 启动任务 ${res.job_id}`);
      pollJob(res.job_id, res.project);
      return;
    }

    const payload = buildCreatePayload();
    const isDirect = payload.gen_mode === 'direct';
    $('#studioLog').textContent = isDirect ? '正在创建直导项目并导入立绘…' : '正在创建项目并提交生图任务…';
    const res = await fetch('/api/studio/create_generate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(r => r.json());
    if (!res.ok) {
      // Isolate creation failure strictly in left form banner so old project's right-side progress is never polluted!
      showCreateError('启动失败：' + res.error);
      appendStudioLog('启动失败: ' + res.error);
      return;
    }
    if (res.renamed_from) {
      $('#inpProject').value = res.project;
      appendStudioLog(`原项目名 "${res.renamed_from}" 已存在，已自动新建为 "${res.project}"（不覆盖旧数据）`);
    }
    studioState.uploadedPath = null;
    studioState.uploadedName = null;
    $('#autoPipeBar').style.display = 'block';
    $('#pipeDetailBanner').textContent = isDirect
      ? `⏳ 项目「${res.project}」已创建，正在导入正面立绘…`
      : `⏳ 项目「${res.project}」已创建，正在提交生图任务…`;
    appendStudioLog(`已创建项目 ${res.project}，开始执行任务 ${res.job_id}`);
    pollJob(res.job_id, res.project);
  } catch (err) {
    showCreateError('请求异常：' + err.message);
    appendStudioLog('请求异常: ' + err.message);
  } finally {
    btn.disabled = false;
  }
};

$('#btnApproveOnly').onclick = async () => {
  if (!studioState.activeProject) return;
  $('#autoPipeBar').style.display = 'block';
  $('#pipeDetailBanner').textContent = '⏳ 正在提交放行当前选中立绘…';
  const res = await fetch('/api/studio/approve', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ project: studioState.activeProject, attempt: studioState.selectedAttempt, auto_pipeline: false }),
  }).then(r => r.json());
  if (!res.ok) {
    $('#pipeDetailBanner').textContent = '❌ 放行失败：' + res.error;
    appendStudioLog('放行失败: ' + res.error);
    return;
  }
  appendStudioLog('✅ 已放行拆层！');
  await loadProjectStatus(studioState.activeProject);
};

$('#btnApproveAndSplit').onclick = async () => {
  if (!studioState.activeProject) return;
  if (studioState._diskSyncTimer) { clearTimeout(studioState._diskSyncTimer); studioState._diskSyncTimer = null; }
  $('#autoPipeBar').style.display = 'block';
  $('#pipeDetailBanner').textContent = `⏳ 正在放行 ${studioState.selectedAttempt ? ('a0' + studioState.selectedAttempt) : '最新立绘'} 并启动后台自动拆层与绑定…`;
  const res = await fetch('/api/studio/approve', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      project: studioState.activeProject,
      attempt: studioState.selectedAttempt,
      auto_pipeline: true,
      compute_backend: $('#selComputeBackend').value,
    }),
  }).then(r => r.json());
  if (!res.ok) {
    $('#pipeDetailBanner').textContent = '❌ 放行启动失败：' + res.error;
    appendStudioLog('操作失败: ' + res.error);
    return;
  }
  appendStudioLog('✅ 已放行，后台 Agent 自动接管拆层质检与绑定：' + res.job_id);
  setCompareStageHidden(true);
  pollJob(res.job_id, studioState.activeProject);
};

$('#btnReviseGen').onclick = async () => {
  if (!studioState.activeProject) {
    showCreateError('请先在左侧选择一个已有项目后再使用「✏️ 图像编辑」。');
    return;
  }
  const rawNotes = $('#inpReviseNotes').value.trim();
  const rawPrefix = $('#inpRevisePrefix').value.trim();
  const notes = rawNotes || rawPrefix;
  if (!notes) {
    $('#autoPipeBar').style.display = 'block';
    $('#pipeDetailBanner').textContent = '⚠️ 请先在上方输入框填写你的修改意见（例如：保留原图半透明长袖、不要发箍、双腿略缩短）再点击「✏️ 图像编辑」。';
    $('#inpReviseNotes').focus();
    appendStudioLog('请先输入修改意见后再点击「✏️ 图像编辑」。');
    return;
  }
  if (studioState._diskSyncTimer) { clearTimeout(studioState._diskSyncTimer); studioState._diskSyncTimer = null; }
  const btn = $('#btnReviseGen');
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = '⏳ 正在提交编辑…';
  $('#autoPipeBar').style.display = 'block';
  $('#pipeDetailBanner').textContent = '⏳ 正在写入你的修改意见并启动新一版图像编辑，请稍候…';
  try {
    const res = await fetch('/api/studio/revise', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project: studioState.activeProject,
        base_attempt: studioState.selectedAttempt,
        notes,
        prefix: rawPrefix,
        compute_backend: $('#selComputeBackend').value,
      }),
    }).then(r => r.json());
    if (!res.ok) {
      $('#pipeDetailBanner').textContent = '❌ 图像编辑启动失败：' + (res.error || '未知错误');
      appendStudioLog('修图启动失败: ' + res.error);
      return;
    }
    $('#inpReviseNotes').value = '';
    $('#inpRevisePrefix').value = '';
    appendStudioLog('✏️ 已递增版本并按你的修改意见开始重新生图：' + res.job_id);
    pollJob(res.job_id, studioState.activeProject);
  } catch (err) {
    $('#pipeDetailBanner').textContent = '❌ 请求失败（请检查本地服务是否已启动）：' + err.message;
    appendStudioLog('修图请求异常: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
};
$('#inpReviseNotes').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); $('#btnReviseGen').click(); } };
$('#inpRevisePrefix').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); $('#btnReviseGen').click(); } };

$('#btnRunSplit').onclick = async () => {
  if (!studioState.activeProject) return;
  if (studioState._diskSyncTimer) { clearTimeout(studioState._diskSyncTimer); studioState._diskSyncTimer = null; }
  $('#autoPipeBar').style.display = 'block';
  $('#pipeDetailBanner').textContent = `⏳ 正在以 ${studioState.selectedAttempt ? ('a' + String(studioState.selectedAttempt).padStart(2, '0')) : '当前版本'} 启动后台自动拆层与绑定…`;
  const res = await fetch('/api/studio/split', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      project: studioState.activeProject,
      attempt: studioState.selectedAttempt,
      compute_backend: $('#selComputeBackend').value,
    }),
  }).then(r => r.json());
  if (!res.ok) {
    $('#pipeDetailBanner').textContent = '❌ 拆层启动失败：' + res.error;
    appendStudioLog('拆层启动失败: ' + res.error);
    return;
  }
  setCompareStageHidden(true);
  pollJob(res.job_id, studioState.activeProject);
};

/* ==================== LIVE2D PREVIEW & LLM SEMANTIC ==================== */
async function loadModelList() {
  const res = await fetch('/api/studio/models').then(r => r.json());
  const sel = $('#modelSelect');
  sel.innerHTML = '';
  for (const m of (res.models || [])) {
    const opt = document.createElement('option');
    opt.value = m.path;
    opt.textContent = m.label;
    if (m.path === res.active) opt.selected = true;
    sel.append(opt);
  }
}
$('#modelSelect').onchange = async e => {
  if (!e.target.value) return;
  const res = await fetch('/api/studio/select_model', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: e.target.value }),
  }).then(r => r.json());
  if (res.ok) location.hash = 'preview', location.reload();
};

async function initPreview() {
  studioState.previewInitialized = true;
  const [metadata, presets] = await Promise.all([
    fetch('/model.json').then(r => r.json()),
    fetch('/api/presets').then(r => r.ok ? r.json() : { llm_semantic_presets: {}, preview_sequences: [], available_motions: [] }),
  ]);
  if (!metadata.FileReferences?.Moc) {
    $('#statusText').textContent = '当前尚未选择已导出的 Live2D 模型';
    return;
  }
  $('#modelTitle').textContent = metadata.FileReferences.Moc.replace(/\.moc3$/i, '');

  const fetchBuffer = async name => {
    const r = await fetch('/sdk/' + name);
    if (!r.ok) throw Error(name + ' ' + r.status);
    return r.arrayBuffer();
  };

  const FW = req('live2dcubismframework').CubismFramework;
  if (!FW.isStarted()) { FW.startUp(); FW.initialize(256 * 1024 * 1024); }

  const canvas = $('#view');
  const initRect = canvas.getBoundingClientRect();
  canvas.width = Math.max(512, Math.round((initRect.width || 800) * Math.min(window.devicePixelRatio || 1, 2)));
  canvas.height = Math.max(512, Math.round((initRect.height || 800) * Math.min(window.devicePixelRatio || 1, 2)));
  const gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true });
  if (!gl) throw Error('WebGL2 unavailable');

  const moc = req('model/cubismmoc').CubismMoc.create(await fetchBuffer(metadata.FileReferences.Moc));
  const model = moc.createModel();
  const renderer = new (req('rendering/cubismrenderer_webgl').CubismRenderer_WebGL)();
  renderer.initialize(model);
  renderer.setRenderTargetSize(canvas.width, canvas.height);
  renderer.startUp(gl);
  renderer.setIsPremultipliedAlpha(true);

  const shader = req('rendering/cubismshader_webgl').CubismShaderManager_WebGL.getInstance().getShader(gl);
  shader.setShaderPath('/shaders/');
  shader.generateShaders();
  for (let i = 0; !shader._isShaderLoaded && i < 250; i++) await new Promise(r => setTimeout(r, 50));
  if (!shader._isShaderLoaded) throw Error('Shaders unavailable');

  for (const [i, name] of (metadata.FileReferences.Textures || []).entries()) {
    const image = await createImageBitmap(new Blob([await fetchBuffer(name)]), { premultiplyAlpha: 'premultiply' });
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    renderer.bindTexture(i, tex);
    image.close();
  }

  let physics = null;
  if (metadata.FileReferences.Physics) {
    try {
      const buf = await fetchBuffer(metadata.FileReferences.Physics);
      physics = req('physics/cubismphysics').CubismPhysics.create(buf, buf.byteLength);
      if (physics) physics.stabilization(model);
    } catch (e) {}
  }

  const QueueClass = req('motion/cubismmotionqueuemanager').CubismMotionQueueManager;
  const ExpClass = req('motion/cubismexpressionmotion').CubismExpressionMotion;
  const MotionClass = req('motion/cubismmotion').CubismMotion;
  const groupIds = name => ((metadata.Groups || []).find(x => x.Name === name)?.Ids || []).map(id => FW.getIdManager().getId(id));

  const expCache = new Map();
  for (const entry of (metadata.FileReferences.Expressions || [])) {
    try { expCache.set(entry.Name, await fetchBuffer(entry.File)); } catch (e) {}
  }
  const expQueue = new QueueClass();
  let activeExpName = null;
  function applyExpression(name) {
    activeExpName = name || null;
    expQueue.stopAllMotions();
    if (name && expCache.has(name)) {
      const buf = expCache.get(name);
      const motion = ExpClass.create(buf, buf.byteLength);
      if (motion) expQueue.startMotion(motion, false, 0);
    }
    $$('#expGrid .chip').forEach(el => el.classList.toggle('active', el.dataset.exp === (name || '')));
  }

  const core = model.getModel(), p = core.parameters, ids = Array.from(p.ids);
  const d = core.drawables, dIds = Array.from(d.ids);
  const idxMap = new Map(ids.map((id, i) => [id, i]));
  const dims = core.canvasinfo, unit = dims.PixelsPerUnit, cw = dims.CanvasWidth, ch = dims.CanvasHeight;
  const ox = dims.CanvasOriginX ?? cw / 2, oy = dims.CanvasOriginY ?? ch / 2;

  // Auto-discover left/right iris drawables for true 3D binocular vergence (depth focus / cross-eye)
  model.update();
  const irisMeshes = [];
  for (let i = 0; i < d.count; i++) {
    const nm = dIds[i] || '';
    if (/iris|eyeball/i.test(nm) && !/white|sclera/i.test(nm) && d.vertexPositions[i]?.length >= 6) {
      const vp = d.vertexPositions[i];
      let sx = 0, sy = 0, minX = Infinity, maxX = -Infinity;
      const n = vp.length / 2;
      for (let k = 0; k < vp.length; k += 2) { sx += vp[k]; sy += vp[k + 1]; if (vp[k] < minX) minX = vp[k]; if (vp[k] > maxX) maxX = vp[k]; }
      irisMeshes.push({ index: i, id: nm, cx: sx / n, cy: sy / n, w: maxX - minX });
    }
  }
  irisMeshes.sort((a, b) => a.cx - b.cx);
  // viewerLeftIris sits at smaller X (inward = +axis toward viewer-right); viewerRightIris sits at larger X (inward = -axis)
  const viewerLeftIris = irisMeshes.length >= 2 ? irisMeshes[0] : null;
  const viewerRightIris = irisMeshes.length >= 2 ? irisMeshes[irisMeshes.length - 1] : null;
  // Measure sclera width for anatomically accurate cross-eye travel limit (stays clipped inside eye white)
  let scleraSpan = viewerLeftIris ? viewerLeftIris.w * 1.45 : 0.04;
  for (let i = 0; i < d.count; i++) {
    const nm = dIds[i] || '';
    if (/eye_?white|sclera/i.test(nm) && d.vertexPositions[i]?.length >= 6) {
      const vp = d.vertexPositions[i];
      let minX = Infinity, maxX = -Infinity;
      for (let k = 0; k < vp.length; k += 2) { if (vp[k] < minX) minX = vp[k]; if (vp[k] > maxX) maxX = vp[k]; }
      scleraSpan = Math.max(scleraSpan, maxX - minX);
    }
  }
  const maxVergenceUnits = scleraSpan * 0.21;
  const matrix = new (req('math/cubismmatrix44').CubismMatrix44)();
  const view = { zoom: 1.0, panX: 0.0, panY: 0.0 };
  const previewPane = $('#view-preview');
  let sizeDirty = true, matrixDirty = true, lastDpr = 0;

  function resizeCanvas(dpr) {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const w = Math.round(rect.width * dpr), h = Math.round(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h;
      renderer.setRenderTargetSize(w, h);
      matrixDirty = true;
    }
  }
  function updateMatrix() {
    const ma = matrix.getArray(), aspect = canvas.width / Math.max(1, canvas.height);
    const s = (1.88 * unit / Math.max(cw / aspect, ch)) * view.zoom;
    ma[0] = s / aspect; ma[5] = s;
    ma[12] = ((ox - cw / 2) * s / unit + view.panX) / aspect;
    ma[13] = (ch / 2 - oy) * s / unit + view.panY;
    renderer.setMvpMatrix(matrix);
  }
  const invalidateSize = () => { sizeDirty = true; };
  studioState.resizePreview = invalidateSize;
  window.addEventListener('resize', invalidateSize);
  const canObserveSize = typeof ResizeObserver !== 'undefined';
  if (canObserveSize) {
    new ResizeObserver(invalidateSize).observe(canvas);
  }

  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener('pointerdown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => {
    if (!dragging) return;
    view.panX += (e.clientX - lastX) / Math.max(1, canvas.clientWidth) * 2.2;
    view.panY -= (e.clientY - lastY) / Math.max(1, canvas.clientHeight) * 2.2;
    matrixDirty = true;
    lastX = e.clientX; lastY = e.clientY;
  });
  canvas.addEventListener('pointerup', () => { dragging = false; });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    view.zoom = clamp(view.zoom * (e.deltaY < 0 ? 1.08 : 0.92), 0.35, 5.0);
    matrixDirty = true;
  }, { passive: false });
  $('#btnResetView').onclick = () => {
    view.zoom = 1.0; view.panX = 0; view.panY = 0;
    matrixDirty = true;
  };

  $$('[data-bg]').forEach(btn => {
    btn.onclick = () => {
      $$('[data-bg]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      $('#stageWrap').className = 'stage-wrap ' + (btn.dataset.bg || '');
    };
  });
  $$('.subtab-btn').forEach(btn => {
    btn.onclick = () => {
      $$('.subtab-btn').forEach(b => b.classList.remove('active'));
      $$('.subtab-pane').forEach(pane => pane.classList.remove('active'));
      btn.classList.add('active');
      $('#subtab-' + btn.dataset.subtab).classList.add('active');
    };
  });

  const semanticPresets = presets.llm_semantic_presets || {};
  const state = {
    emotion: 'neutral', action: null, intensity: 0.9, gaze: [0, 0],
    mouseTrack: true, mouseTarget: [0, 0], mouseCur: [0, 0],
    focusTarget: 0.0, focusCur: 0.0, sideHoldDir: 0,
    speaking: false, autoBlink: true, breath: true, physics: true,
    subtitleUntil: 0, speakUntil: 0, targetParams: {},
    currentParams: Object.fromEntries(ids.map((id, i) => [id, p.defaultValues[i]])),
    manualOverrides: {}, activeGesture: null, gestureStart: 0, gestureUntil: 0,
    motionMode: null, motionPaused: false, motionTime: 0,
  };
  const motionQueue = new QueueClass();

  function setSubtitle(text, sec = 3.5) {
    const el = $('#subtitle');
    if (text) { el.textContent = text; el.classList.add('show'); state.subtitleUntil = performance.now() / 1000 + sec; }
    else { el.classList.remove('show'); state.subtitleUntil = 0; }
  }
  function stopMotion() {
    motionQueue.stopAllMotions(); state.motionMode = null; state.motionPaused = false; state.motionTime = 0;
    $('#motionProgress').value = 0; $('#motionTime').textContent = '0.00s'; updateStatusPill();
  }
  function updateStatusPill() {
    $('#statusDot').classList.add('ready');
    if (state.motionMode) $('#statusText').textContent = `播放动作: ${state.motionMode.label || state.motionMode.seq?.label}`;
    else $('#statusText').textContent = `语义在线 · ${state.emotion} (${state.intensity.toFixed(2)})${state.action ? ' · ' + state.action : ''}`;
  }
  function syncGazePad() {
    $('#gazeDot').style.left = ((state.gaze[0] + 1) * 50) + '%';
    $('#gazeDot').style.top = ((1 - state.gaze[1]) * 50) + '%';
    $('#gazeVal').textContent = `[${state.gaze[0].toFixed(2)}, ${state.gaze[1].toFixed(2)}]`;
  }
  function applyIntent(payload = {}) {
    const now = performance.now() / 1000;
    const emoKey = (payload.emotion && semanticPresets[payload.emotion]) ? payload.emotion : state.emotion;
    const intensity = payload.intensity !== undefined ? clamp(Number(payload.intensity) || 0, 0, 1) : state.intensity;
    const actionKey = (payload.action && payload.action !== 'none' && semanticPresets[payload.action]) ? payload.action : null;
    state.emotion = emoKey; state.action = actionKey; state.intensity = intensity;
    $('#intensitySlider').value = intensity; $('#intensityVal').textContent = intensity.toFixed(2);
    $('#activeEmotionBadge').textContent = actionKey ? `${emoKey} + ${actionKey}` : emoKey;
    if (!payload._fromReel && state.motionMode) stopMotion();

    const basePreset = semanticPresets[emoKey] || {}, actionPreset = actionKey ? semanticPresets[actionKey] : null;
    const merged = {};
    for (const [k, v] of Object.entries(basePreset.params || {})) { const i = idxMap.get(k); if (i !== undefined) merged[k] = lerp(p.defaultValues[i], v, intensity); }
    if (actionPreset) for (const [k, v] of Object.entries(actionPreset.params || {})) { const i = idxMap.get(k); if (i !== undefined) merged[k] = lerp(p.defaultValues[i], v, intensity); }
    if (Array.isArray(payload.gaze) && payload.gaze.length === 2) { state.gaze = [clamp(Number(payload.gaze[0]) || 0, -1, 1), clamp(Number(payload.gaze[1]) || 0, -1, 1)]; syncGazePad(); }
    else if (merged.ParamEyeBallX !== undefined || merged.ParamEyeBallY !== undefined) { state.gaze = [merged.ParamEyeBallX ?? 0, merged.ParamEyeBallY ?? 0]; syncGazePad(); }
    if (payload.params) Object.assign(merged, payload.params);
    state.targetParams = merged;
    applyExpression(payload.expression !== undefined ? payload.expression : (actionPreset?.expression || basePreset.expression || null));
    const gesture = actionPreset?.gesture || basePreset.gesture || null;
    const dur = Number(payload.duration_sec) || actionPreset?.hold_sec || basePreset.hold_sec || 3.2;
    state.activeGesture = gesture; state.gestureStart = now; state.gestureUntil = gesture ? now + dur : 0;
    if (payload.speaking !== undefined) { state.speaking = !!payload.speaking; $('#chkSpeaking').checked = state.speaking; state.speakUntil = state.speaking && payload.duration_sec ? now + dur : 0; }
    if (payload.text !== undefined) { setSubtitle(payload.text, Math.max(2.2, dur)); if (payload.text && payload.speaking === undefined) { state.speaking = true; $('#chkSpeaking').checked = true; state.speakUntil = now + Math.min(5, Math.max(1.6, payload.text.length * 0.14)); } }
    $$('#emotionGrid .chip').forEach(el => el.classList.toggle('active', el.dataset.key === emoKey));
    $$('#gestureGrid .chip').forEach(el => el.classList.toggle('active', el.dataset.key === (actionKey || '')));
    updateStatusPill();
    return getState();
  }
  async function playMotion3(file, label) {
    stopMotion();
    const buf = await fetchBuffer(file);
    const raw = JSON.parse(new TextDecoder().decode(buf));
    const motion = MotionClass.create(buf, buf.byteLength);
    motion.setEffectIds(groupIds('EyeBlink'), groupIds('LipSync'));
    motion.setLoop(raw.Meta?.Loop !== false);
    motionQueue.startMotion(motion, false, 0);
    state.motionMode = { kind: 'motion3', file, label: label || file, duration: raw.Meta?.Duration || 4.0 };
    updateStatusPill();
  }
  function playSequence(seq) {
    if (seq.kind === 'motion3') { playMotion3(seq.motion_file, seq.label); return; }
    stopMotion();
    state.motionMode = { kind: seq.kind, seq, stepIdx: -1, total: seq.steps.reduce((s, x) => s + (x.duration_sec || 1), 0) };
    updateStatusPill();
  }
  function getState() {
    return { ready: true, model: metadata.FileReferences.Moc, emotion: state.emotion, action: state.action, intensity: state.intensity, gaze: state.gaze, speaking: state.speaking, expression: activeExpName, motion: state.motionMode ? (state.motionMode.label || state.motionMode.seq?.id) : null };
  }

  // Build preview controls
  for (const [key, preset] of Object.entries(semanticPresets)) {
    const btn = document.createElement('button');
    btn.className = 'chip' + (key === 'neutral' ? ' active' : ''); btn.dataset.key = key; btn.textContent = preset.label || key;
    if (preset.category === 'gesture') { btn.onclick = () => applyIntent({ action: key, intensity: state.intensity }); $('#gestureGrid').append(btn); }
    else if (preset.category === 'speech') { btn.onclick = () => applyIntent({ emotion: state.emotion, speaking: !state.speaking, duration_sec: 4 }); $('#gestureGrid').append(btn); }
    else { btn.onclick = () => applyIntent({ emotion: key, action: 'none', intensity: state.intensity }); $('#emotionGrid').append(btn); }
  }
  for (const seq of (presets.preview_sequences || [])) {
    const btn = document.createElement('button'); btn.className = 'btn'; btn.style.textAlign = 'left'; btn.textContent = '▶ ' + seq.label;
    btn.onclick = () => playSequence(seq); $('#sequenceList').append(btn);
  }
  for (const m of (presets.available_motions || [])) {
    const btn = document.createElement('button'); btn.className = 'btn'; btn.style.textAlign = 'left'; btn.textContent = `▶ ${m.label} (${m.file})`;
    btn.onclick = () => playMotion3(m.file, m.label); $('#motionList').append(btn);
  }
  const clearExpBtn = document.createElement('button'); clearExpBtn.className = 'chip active'; clearExpBtn.dataset.exp = ''; clearExpBtn.textContent = '无表情 (默认)'; clearExpBtn.onclick = () => applyExpression(null); $('#expGrid').append(clearExpBtn);
  for (const entry of (metadata.FileReferences.Expressions || [])) {
    const btn = document.createElement('button'); btn.className = 'chip'; btn.dataset.exp = entry.Name; btn.textContent = entry.Name; btn.onclick = () => applyExpression(entry.Name); $('#expGrid').append(btn);
  }
  const sliderEls = new Map();
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i], lo = p.minimumValues[i], hi = p.maximumValues[i], def = p.defaultValues[i];
    const row = document.createElement('div'); row.className = 'slider-item';
    const nameEl = document.createElement('span'); nameEl.className = 'pid'; nameEl.title = id; nameEl.textContent = id;
    const input = document.createElement('input'); input.type = 'range'; input.min = lo; input.max = hi; input.step = (hi - lo) / 200 || 0.01; input.value = def;
    const valEl = document.createElement('span'); valEl.className = 'val'; valEl.textContent = def.toFixed(2);
    input.oninput = () => { const v = Number(input.value); state.manualOverrides[id] = v; valEl.textContent = v.toFixed(2); };
    row.append(nameEl, input, valEl); $('#paramSliders').append(row); sliderEls.set(id, { input, valEl });
  }
  let gazeDrag = false;
  const pickGaze = e => { const r = $('#gazePad').getBoundingClientRect(); state.gaze = [clamp((e.clientX - r.left) / r.width * 2 - 1, -1, 1), clamp(1 - (e.clientY - r.top) / r.height * 2, -1, 1)]; syncGazePad(); };
  $('#gazePad').addEventListener('pointerdown', e => { gazeDrag = true; pickGaze(e); $('#gazePad').setPointerCapture(e.pointerId); });
  $('#gazePad').addEventListener('pointermove', e => { if (gazeDrag) pickGaze(e); });
  $('#gazePad').addEventListener('pointerup', () => { gazeDrag = false; });
  $('#btnCenterGaze').onclick = () => { state.gaze = [0, 0]; syncGazePad(); };
  $('#intensitySlider').oninput = e => { state.intensity = Number(e.target.value); $('#intensityVal').textContent = state.intensity.toFixed(2); applyIntent({ emotion: state.emotion, action: state.action || 'none', intensity: state.intensity }); };
  function syncFocusUI() {
    const pct = Math.round(state.focusTarget * 100);
    $('#focusSlider').value = state.focusTarget.toFixed(2);
    const tag = pct >= 85 ? '斗鸡眼' : (pct >= 45 ? '近景' : (pct >= 10 ? '中景' : '远景'));
    $('#focusVal').textContent = `${tag} ${pct}%`;
  }
  $('#focusSlider').oninput = e => { state.focusTarget = clamp(Number(e.target.value) || 0, 0, 1); syncFocusUI(); };

  // Mouse side buttons (button 4 = Forward -> pull focus closer / cross-eye; button 3 = Back -> push focus farther)
  // Prevent browser Back/Forward navigation while preview is active!
  const handleSideDown = e => {
    if (!$('#view-preview').classList.contains('active')) return;
    if (e.button === 4 || e.button === 3) {
      e.preventDefault();
      e.stopPropagation();
      const dir = (e.button === 4) ? 1 : -1;
      state.sideHoldDir = dir;
      // Instant tap nudge so both single click and press-and-hold feel crisp
      state.focusTarget = clamp(state.focusTarget + dir * 0.14, 0, 1);
      syncFocusUI();
    }
  };
  const handleSideUp = e => {
    if (e.button === 4 || e.button === 3) {
      if ($('#view-preview').classList.contains('active')) { e.preventDefault(); e.stopPropagation(); }
      state.sideHoldDir = 0;
    }
  };
  window.addEventListener('mousedown', handleSideDown, { capture: true });
  window.addEventListener('mouseup', handleSideUp, { capture: true });
  window.addEventListener('auxclick', e => {
    if ((e.button === 3 || e.button === 4) && $('#view-preview').classList.contains('active')) {
      e.preventDefault(); e.stopPropagation();
    }
  }, { capture: true });
  window.addEventListener('keydown', e => {
    if (!$('#view-preview').classList.contains('active')) return;
    if (document.activeElement && ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) return;
    if (e.key === ']') { state.focusTarget = clamp(state.focusTarget + 0.12, 0, 1); syncFocusUI(); }
    else if (e.key === '[') { state.focusTarget = clamp(state.focusTarget - 0.12, 0, 1); syncFocusUI(); }
  });

  function setMouseTrack(enabled) {
    state.mouseTrack = !!enabled;
    $('#chkMouseTrack').checked = state.mouseTrack;
    $('#btnMouseTrackTop').classList.toggle('active', state.mouseTrack);
    if (!state.mouseTrack) state.mouseTarget = [0, 0];
  }
  $('#chkMouseTrack').onchange = e => setMouseTrack(e.target.checked);
  $('#btnMouseTrackTop').onclick = () => setMouseTrack(!state.mouseTrack);
  window.addEventListener('pointermove', e => {
    if (!state.mouseTrack || gazeDrag || dragging) return;
    if (!$('#view-preview').classList.contains('active')) return;
    const r = $('#stageWrap').getBoundingClientRect();
    if (!r.width || !r.height) return;
    // Map cursor position relative to stage center (slightly upper-center near character's face)
    const cx = r.left + r.width * 0.5;
    const cy = r.top + r.height * 0.42;
    const nx = clamp((e.clientX - cx) / (r.width * 0.45), -1, 1);
    const ny = clamp((cy - e.clientY) / (r.height * 0.45), -1, 1);
    state.mouseTarget = [nx, ny];
  });
  window.addEventListener('pointerleave', () => { state.mouseTarget = [0, 0]; });
  window.addEventListener('blur', () => { state.mouseTarget = [0, 0]; });

  $('#chkSpeaking').onchange = e => { state.speaking = e.target.checked; state.speakUntil = 0; };
  $('#chkAutoBlink').onchange = e => { state.autoBlink = e.target.checked; };
  $('#chkBreath').onchange = e => { state.breath = e.target.checked; };
  $('#chkPhysics').onchange = e => { state.physics = e.target.checked; };
  $('#btnClearOverrides').onclick = () => { state.manualOverrides = {}; };
  $('#btnResetPose').onclick = () => { stopMotion(); state.manualOverrides = {}; state.speaking = false; $('#chkSpeaking').checked = false; state.gaze = [0, 0]; state.focusTarget = 0; state.focusCur = 0; syncGazePad(); syncFocusUI(); setSubtitle(''); applyIntent({ emotion: 'neutral', action: 'none', intensity: 1 }); };
  $('#btnTogglePlay').onclick = () => { state.motionPaused = !state.motionPaused; };
  $('#btnStopMotion').onclick = stopMotion;
  $('#btnSendSemantic').onclick = () => {
    const raw = $('#semanticInput').value.trim(); if (!raw) return;
    if (raw.startsWith('{')) { try { applyIntent(JSON.parse(raw)); } catch (e) { setSubtitle('JSON 错误: ' + e.message, 3); } return; }
    const low = raw.toLowerCase(); let bestEmo = 'happy', bestAct = null, matched = false;
    for (const [k, pr] of Object.entries(semanticPresets)) {
      if ((pr.triggers || []).some(t => low.includes(t.toLowerCase()))) {
        if (pr.category === 'gesture' && !bestAct) bestAct = k;
        else if (pr.category === 'emotion' && !matched) { bestEmo = k; matched = true; }
      }
    }
    applyIntent({ emotion: matched || bestAct ? bestEmo : 'neutral', action: bestAct, intensity: 0.9, speaking: true, text: raw });
  };
  $('#btnCopyApi').onclick = () => { navigator.clipboard?.writeText(`curl -X POST ${location.origin}/api/intent -H "Content-Type: application/json" -d '{"emotion":"shy","intensity":0.9,"action":"curious_tilt","speaking":true,"text":"谢谢！"}'`).catch(() => {}); setSubtitle('已复制 API 示例', 2); };

  window.Live2DSemanticController = { applyIntent, playMotion3, playSequenceById: id => { const s = (presets.preview_sequences || []).find(x => x.id === id); if (s) playSequence(s); return !!s; }, setExpression: applyExpression, stopMotion, getState };

  let prevMs = performance.now(), nextBlinkAt = performance.now() / 1000 + 2.8;
  let fpsFrames = 0, fpsWindowStart = prevMs;
  const fpsBadgeEl = $('#fpsBadge');
  function tick(nowMs) {
    const dt = Math.min(0.05, Math.max(0.001, (nowMs - prevMs) / 1000)); prevMs = nowMs; const t = nowMs / 1000;
    if (previewPane.classList.contains('active')) {
      fpsFrames += 1;
      const fpsElapsed = nowMs - fpsWindowStart;
      if (fpsElapsed >= 500) {
        const fpsVal = Math.round((fpsFrames * 1000) / fpsElapsed);
        fpsFrames = 0;
        fpsWindowStart = nowMs;
        if (fpsBadgeEl) {
          fpsBadgeEl.textContent = `${fpsVal} FPS`;
          fpsBadgeEl.className = 'fps-pill' + (fpsVal < 30 ? ' low' : (fpsVal < 50 ? ' mid' : ''));
        }
      }
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (sizeDirty || dpr !== lastDpr || !canObserveSize) {
        resizeCanvas(dpr);
        sizeDirty = false;
        lastDpr = dpr;
      }
      if (matrixDirty) {
        updateMatrix();
        matrixDirty = false;
      }
      p.values.set(p.defaultValues);
      if (state.subtitleUntil && t > state.subtitleUntil) setSubtitle('');
      if (state.speakUntil && t > state.speakUntil) { state.speaking = false; state.speakUntil = 0; $('#chkSpeaking').checked = false; }
      if (state.motionMode && state.motionMode.kind === 'motion3') {
        if (!state.motionPaused) state.motionTime += dt;
        motionQueue.doUpdateMotion(model, state.motionTime);
        const dur = Math.max(0.1, state.motionMode.duration);
        $('#motionTime').textContent = (state.motionTime % dur).toFixed(2) + 's';
        $('#motionProgress').value = (state.motionTime % dur) / dur;
      } else {
        if (state.motionMode && !state.motionPaused) {
          state.motionTime += dt; const seq = state.motionMode.seq, total = Math.max(0.1, state.motionMode.total);
          const loopT = seq.loop ? (state.motionTime % total) : Math.min(state.motionTime, total);
          $('#motionTime').textContent = loopT.toFixed(2) + 's'; $('#motionProgress').value = loopT / total;
          let acc = 0, idx = 0;
          for (let i = 0; i < seq.steps.length; i++) { const d = seq.steps[i].duration_sec || 1; if (loopT <= acc + d || i === seq.steps.length - 1) { idx = i; break; } acc += d; }
          if (state.motionMode.kind === 'keyframes') state.targetParams = { ...(seq.steps[idx].params || {}) };
          else if (state.motionMode.kind === 'semantic_reel' && idx !== state.motionMode.stepIdx) { state.motionMode.stepIdx = idx; applyIntent({ ...seq.steps[idx], _fromReel: true }); }
        }
        const blend = 1 - Math.exp(-8.0 * dt);
        for (let i = 0; i < ids.length; i++) { const id = ids[i], tgt = (id in state.targetParams) ? state.targetParams[id] : p.defaultValues[i]; state.currentParams[id] = lerp(state.currentParams[id], tgt, blend); p.values[i] = clamp(state.currentParams[id], p.minimumValues[i], p.maximumValues[i]); }
        if (activeExpName) expQueue.doUpdateMotion(model, t);
        // Smooth mouse tracking (eyes + 3D head turn + subtle organic head Z & body follow)
        const mBlend = 1 - Math.exp(-10.0 * dt);
        const mGoalX = state.mouseTrack ? state.mouseTarget[0] : 0;
        const mGoalY = state.mouseTrack ? state.mouseTarget[1] : 0;
        state.mouseCur[0] = lerp(state.mouseCur[0], mGoalX, mBlend);
        state.mouseCur[1] = lerp(state.mouseCur[1], mGoalY, mBlend);
        const mx = state.mouseCur[0], my = state.mouseCur[1];
        const addParam = (pid, delta) => {
          const k = idxMap.get(pid);
          if (k !== undefined) p.values[k] = clamp(p.values[k] + delta, p.minimumValues[k], p.maximumValues[k]);
        };
        if (Math.abs(mx) > 1e-4 || Math.abs(my) > 1e-4) {
          addParam('ParamAngleX', mx * 28.0);
          addParam('ParamAngleY', my * 20.0);
          addParam('ParamAngleZ', mx * my * -10.0 - mx * 4.5);
          addParam('ParamBodyAngleX', mx * 8.5);
          addParam('ParamBodyAngleY', my * 7.0);
          addParam('ParamBodyAngleZ', -mx * 5.0);
        }
        const effGazeX = clamp(state.gaze[0] + mx * 0.95, -1, 1);
        const effGazeY = clamp(state.gaze[1] + my * 0.95, -1, 1);
        if (idxMap.has('ParamEyeBallX')) p.values[idxMap.get('ParamEyeBallX')] = effGazeX;
        if (idxMap.has('ParamEyeBallY')) p.values[idxMap.get('ParamEyeBallY')] = effGazeY;
        if (state.mouseTrack && !gazeDrag && (Math.abs(mx) > 1e-3 || Math.abs(my) > 1e-3)) {
          $('#gazeDot').style.left = ((effGazeX + 1) * 50) + '%';
          $('#gazeDot').style.top = ((1 - effGazeY) * 50) + '%';
          $('#gazeVal').textContent = `[${effGazeX.toFixed(2)}, ${effGazeY.toFixed(2)}]`;
        }
        if (state.breath && idxMap.has('ParamBreath')) p.values[idxMap.get('ParamBreath')] = 0.5 - 0.5 * Math.cos(t * 1.85);
        if (state.autoBlink) {
          let bf = 1.0;
          if (t >= nextBlinkAt) { const el = t - nextBlinkAt; if (el < 0.08) bf = 1 - el / 0.08; else if (el < 0.14) bf = 0; else if (el < 0.24) bf = (el - 0.14) / 0.10; else nextBlinkAt = t + 2.4 + Math.random() * 2.8; }
          for (const eid of ['ParamEyeLOpen', 'ParamEyeROpen']) if (idxMap.has(eid)) p.values[idxMap.get(eid)] *= bf;
        }
        if (state.activeGesture && t <= state.gestureUntil) {
          const g = state.activeGesture, gt = t - state.gestureStart;
          const env = Math.min(1, gt / 0.25) * Math.min(1, Math.max(0, (state.gestureUntil - t) / 0.35));
          const idx = idxMap.get(g.axis);
          if (idx !== undefined) p.values[idx] = clamp(p.values[idx] + Math.sin(gt * Math.PI * 2 * (g.freq || 1.5)) * (g.amp || 5) * state.intensity * env, p.minimumValues[idx], p.maximumValues[idx]);
        }
        if (state.speaking && idxMap.has('ParamMouthOpenY')) {
          const mi = idxMap.get('ParamMouthOpenY');
          p.values[mi] = clamp(Math.max(0, 0.42 + 0.34 * Math.sin(t * 13.5) * Math.cos(t * 5.2) + 0.16 * Math.sin(t * 21.0)), p.minimumValues[mi], p.maximumValues[mi]);
        }
      }
      if (state.sideHoldDir !== 0) {
        state.focusTarget = clamp(state.focusTarget + state.sideHoldDir * 0.78 * dt, 0, 1);
        syncFocusUI();
      }
      state.focusCur = lerp(state.focusCur, state.focusTarget, 1 - Math.exp(-12.0 * dt));
      for (const [id, val] of Object.entries(state.manualOverrides)) { const idx = idxMap.get(id); if (idx !== undefined) p.values[idx] = clamp(val, p.minimumValues[idx], p.maximumValues[idx]); }
      if (physics && state.physics) physics.evaluate(model, dt);
      model.update();
      // True 3D binocular vergence (focal depth -> cross-eyed at focusCur=1.0) along the live eye-to-eye axis
      if (viewerLeftIris && viewerRightIris && state.focusCur > 1e-4) {
        const vpL = d.vertexPositions[viewerLeftIris.index];
        const vpR = d.vertexPositions[viewerRightIris.index];
        let lx = 0, ly = 0, rx = 0, ry = 0;
        const nL = vpL.length / 2, nR = vpR.length / 2;
        for (let k = 0; k < vpL.length; k += 2) { lx += vpL[k]; ly += vpL[k + 1]; }
        for (let k = 0; k < vpR.length; k += 2) { rx += vpR[k]; ry += vpR[k + 1]; }
        lx /= nL; ly /= nL; rx /= nR; ry /= nR;
        const dx = rx - lx, dy = ry - ly;
        const dist = Math.hypot(dx, dy);
        if (dist > 1e-5) {
          const ux = dx / dist, uy = dy / dist; // unit vector pointing from viewer-left eye to viewer-right eye
          const baseShift = Math.pow(state.focusCur, 1.35) * maxVergenceUnits;
          // 3D parallax asymmetry: when gazing off-center at a near point, the nearer eye converges more inward
          const mxBias = clamp(state.mouseCur[0] + state.gaze[0], -1, 1);
          const shiftL = baseShift * (1.0 - 0.30 * mxBias);
          const shiftR = baseShift * (1.0 + 0.30 * mxBias);
          for (let k = 0; k < vpL.length; k += 2) { vpL[k] += ux * shiftL; vpL[k + 1] += uy * shiftL; }
          for (let k = 0; k < vpR.length; k += 2) { vpR[k] -= ux * shiftR; vpR[k + 1] -= uy * shiftR; }
        }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      renderer.setRenderState(null, [0, 0, canvas.width, canvas.height]); renderer.drawModel();
      if (Math.floor(nowMs / 100) !== Math.floor((nowMs - dt * 1000) / 100)) {
        for (let i = 0; i < ids.length; i++) { const ui = sliderEls.get(ids[i]); if (ui && !(ids[i] in state.manualOverrides)) { ui.input.value = p.values[i]; ui.valEl.textContent = p.values[i].toFixed(2); } }
      }
    }
    requestAnimationFrame(tick);
  }
  updateStatusPill();
  studioState.previewLoaded = true;
  window.__previewReady = true;
  requestAnimationFrame(tick);
}

async function refreshZeroGpuQuota() {
  const txt = $('#zeroGpuQuotaText');
  const bar = $('#zeroGpuQuotaBar');
  if (!txt || !bar) return;
  txt.textContent = '正在查询 HF ZeroGPU 剩余额度…';
  try {
    const q = await fetch('/api/studio/hf_quota').then(r => r.json());
    if (!q.ok) {
      txt.textContent = 'ZeroGPU 额度：' + (q.error || '查询失败');
      bar.style.width = '0%';
      bar.style.background = '#666';
      return;
    }
    const pct = clamp(Number(q.remaining_pct || 0), 0, 100);
    bar.style.width = pct + '%';
    bar.style.background = pct > 20 ? '#52c48c' : (pct > 0 ? '#e0a943' : '#e05c5c');
    let resetStr = '';
    if (q.resets_at) {
      try {
        const d = new Date(q.resets_at);
        resetStr = ` · 重置 ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
      } catch (e) {}
    }
    if (q.is_exhausted) {
      const over = q.overquota_used_minutes > 0 ? `，已超额 ${q.overquota_used_minutes} 分钟` : '';
      txt.innerHTML = `<span style="color:#f08888;">ZeroGPU 剩余 0 / ${q.base_minutes} 分钟${over}${resetStr}</span>`;
    } else {
      txt.innerHTML = `<span style="color:#83e6b5;">ZeroGPU 剩余 ${q.current_minutes} / ${q.base_minutes} 分钟 (${pct}%)${resetStr}</span>`;
    }
  } catch (err) {
    txt.textContent = 'ZeroGPU 额度查询失败';
  }
}
$('#btnRefreshQuota').onclick = refreshZeroGpuQuota;

async function loadEnvStatus() {
  const st = await fetch('/api/studio/env').then(r => r.json());
  $('#envApiBase').value = st.agent_api_base || '';
  $('#envApiModel').value = st.agent_model || '';
  if ($('#envKaggleUrl')) $('#envKaggleUrl').value = st.kaggle_url || '';
  if ($('#kaggleStatusHint')) {
    $('#kaggleStatusHint').textContent = st.kaggle_url
      ? `已配置 Kaggle 隧道：${st.kaggle_url}（导入 deploy/kaggle_live2d_worker.ipynb 免费用双 T4）`
      : '无本机大显存时：将 deploy/kaggle_live2d_worker.ipynb 导入 Kaggle（开 GPU T4×2 + Internet）即可免费获得 30h/周云端算力。';
  }
  if (st.hf_backend && $('#selComputeBackend')) {
    const validVals = Array.from($('#selComputeBackend').options).map(o => o.value);
    if (validVals.includes(st.hf_backend)) $('#selComputeBackend').value = st.hf_backend;
  }
  const b = $('#envKeyBadge');
  if (st.agent_key_set) {
    b.className = 'badge ok';
    b.textContent = `Key 已就绪 (${st.agent_key_masked})`;
  } else {
    b.className = 'badge warn';
    b.textContent = '未配置 Agent Key';
  }
}
$('#btnSaveEnv').onclick = async () => {
  const res = await fetch('/api/studio/env', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      LIVE2D_AGENT_API_BASE: $('#envApiBase').value.trim(),
      LIVE2D_AGENT_MODEL: $('#envApiModel').value.trim(),
      LIVE2D_AGENT_API_KEY: $('#envApiKey').value.trim(),
      HF_TOKEN: $('#envHfToken').value.trim(),
      LIVE2D_KAGGLE_URL: $('#envKaggleUrl') ? $('#envKaggleUrl').value.trim() : '',
      LIVE2D_KAGGLE_TOKEN: $('#envKaggleToken') ? $('#envKaggleToken').value.trim() : '',
    }),
  }).then(r => r.json());
  if (res.ok) {
    $('#envApiKey').value = '';
    $('#envHfToken').value = '';
    if ($('#envKaggleToken')) $('#envKaggleToken').value = '';
    await loadEnvStatus();
    refreshZeroGpuQuota();
    appendStudioLog('已更新本地 .env 环境配置。');
  } else {
    appendStudioLog('保存 .env 失败: ' + res.error);
  }
};
if ($('#btnCheckKaggle')) {
  $('#btnCheckKaggle').onclick = async () => {
    const hint = $('#kaggleStatusHint');
    hint.textContent = '正在检测 Kaggle Dual-T4 Worker 连通性…';
    try {
      const kurl = $('#envKaggleUrl').value.trim();
      const ktok = $('#envKaggleToken').value.trim();
      const qs = new URLSearchParams();
      if (kurl) qs.set('url', kurl);
      if (ktok) qs.set('token', ktok);
      const r = await fetch('/api/studio/kaggle_status?' + qs.toString()).then(x => x.json());
      if (r.ok) {
        hint.style.color = 'var(--ok)';
        hint.textContent = `✅ Kaggle 在线 (${r.latency_ms || 0}ms) · GPUs: ${(r.gpus || []).join(', ') || 'T4×2'} · SeeThrough=${r.seethrough_ready ? '就绪' : '加载中'}`;
      } else {
        hint.style.color = 'var(--warn)';
        hint.textContent = '⚠️ ' + (r.error || 'Kaggle Worker 未连接');
      }
    } catch (e) {
      hint.style.color = 'var(--warn)';
      hint.textContent = '⚠️ 检测失败: ' + e.message;
    }
  };
}

/* ==================== BATCH DIRECT-IMPORT QUEUE UI ==================== */
function showBatchError(msg) {
  const el = $('#batchErrorBanner');
  if (!el) return;
  if (!msg) { el.style.display = 'none'; el.textContent = ''; }
  else { el.style.display = 'block'; el.textContent = '❌ ' + msg; }
}

function renderBatchStaged() {
  const list = $('#batchStagedList');
  const badge = $('#batchCountBadge');
  if (!list || !badge) return;
  badge.textContent = `${studioState.batchStaged.length} 张待排队`;
  if (!studioState.batchStaged.length) {
    list.innerHTML = '<div class="empty-hint" style="padding:12px;">尚未添加立绘文件</div>';
    return;
  }
  list.innerHTML = '';
  studioState.batchStaged.forEach((it, idx) => {
    const row = document.createElement('div');
    row.className = 'batch-staged-row';
    const img = document.createElement('img');
    img.src = it.dataUrl || '';
    img.alt = it.filename;
    const meta = document.createElement('div');
    meta.className = 'meta';
    const fn = document.createElement('div');
    fn.className = 'fname';
    fn.textContent = `${idx + 1}. ${it.filename}` + (it.uploading ? '（上传中…）' : (it.error ? `（失败: ${it.error}）` : ''));
    const inp = document.createElement('input');
    inp.type = 'text';
    inp.value = it.project || '';
    inp.placeholder = '项目名（留空按文件名）';
    inp.oninput = () => { it.project = inp.value.trim(); };
    meta.append(fn, inp);
    const delBtn = document.createElement('button');
    delBtn.className = 'btn';
    delBtn.style.cssText = 'padding:2px 6px;font-size:10px;';
    delBtn.textContent = '✕';
    delBtn.title = '移除';
    delBtn.onclick = () => {
      studioState.batchStaged.splice(idx, 1);
      renderBatchStaged();
    };
    row.append(img, meta, delBtn);
    list.append(row);
  });
}

async function addBatchFiles(fileList) {
  showBatchError('');
  const files = Array.from(fileList || []).filter(f => f && (!f.type || f.type.startsWith('image/')));
  if (!files.length) return;
  for (const file of files) {
    const baseProj = file.name.replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^[_-]+|[_-]+$/g, '').slice(0, 40);
    const entry = { filename: file.name, project: baseProj, path: null, dataUrl: '', uploading: true, error: null };
    studioState.batchStaged.push(entry);
    renderBatchStaged();
    await new Promise(resolve => {
      const reader = new FileReader();
      reader.onload = async () => {
        entry.dataUrl = reader.result;
        renderBatchStaged();
        try {
          const res = await fetch('/api/studio/upload', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename: file.name, data_url: reader.result }),
          }).then(r => r.json());
          if (res.ok) {
            entry.path = res.path;
          } else {
            entry.error = res.error || '上传失败';
          }
        } catch (err) {
          entry.error = err.message;
        } finally {
          entry.uploading = false;
          renderBatchStaged();
          resolve();
        }
      };
      reader.onerror = () => { entry.uploading = false; entry.error = '读取文件失败'; renderBatchStaged(); resolve(); };
      reader.readAsDataURL(file);
    });
  }
}

function renderBatchStatus(st) {
  if (!st) return;
  const gpu = st.local_gpu;
  if ($('#batchLocalGpuBadge')) {
    if (gpu && gpu.ok) {
      $('#batchLocalGpuBadge').className = 'badge ' + (gpu.free_gb >= 8 ? 'ok' : 'warn');
      $('#batchLocalGpuBadge').textContent = `本机空闲 ${gpu.free_gb.toFixed(1)} / ${gpu.total_gb.toFixed(0)} GB`;
    } else {
      $('#batchLocalGpuBadge').className = 'badge';
      $('#batchLocalGpuBadge').textContent = '本机 GPU 未知';
    }
  }
  const active = Boolean(st.active);
  if ($('#btnStartBatch')) $('#btnStartBatch').disabled = active;
  if ($('#btnCancelBatch')) $('#btnCancelBatch').disabled = !active;
  if ($('#batchBackendBadge')) {
    $('#batchBackendBadge').textContent = '当前后端：' + (st.active_backend_label || '—');
    $('#batchBackendBadge').className = 'badge ' + (active ? 'accent' : '');
  }
  if ($('#batchStatusBadge')) {
    const map = {
      idle: ['badge', '空闲'],
      running: ['badge accent', '运行中'],
      completed: ['badge ok', '已完成'],
      cancelled: ['badge warn', '已取消'],
      failed: ['badge danger', '异常终止'],
    };
    const [cls, txt] = map[st.status] || ['badge', st.status || '空闲'];
    $('#batchStatusBadge').className = cls;
    $('#batchStatusBadge').textContent = txt;
  }
  const total = Number(st.total || 0);
  const done = Number(st.done || 0);
  const failed = Number(st.failed || 0);
  const pct = total > 0 ? Math.round(((done + failed) / total) * 100) : 0;
  if ($('#batchProgressFill')) $('#batchProgressFill').style.width = pct + '%';
  if ($('#batchProgressText')) {
    $('#batchProgressText').textContent = total > 0
      ? `批次 ${st.batch_id || ''} · 已完成 ${done}/${total}${failed ? ` · 失败 ${failed}` : ''} (${pct}%)`
      : '暂无运行中的批量队列';
  }
  if ($('#batchFallbackCount')) {
    const fbs = st.fallback_events || [];
    $('#batchFallbackCount').textContent = fbs.length ? `⚡ 自动回退 ${fbs.length} 次` : '';
  }
  if ($('#batchWaitBanner')) {
    if (st.waiting_reason) {
      $('#batchWaitBanner').style.display = 'block';
      $('#batchWaitBanner').textContent = '⏳ ' + st.waiting_reason;
    } else {
      $('#batchWaitBanner').style.display = 'none';
    }
  }
  const list = $('#batchItemsList');
  if (list) {
    const items = st.items || [];
    if (!items.length) {
      list.innerHTML = '<div class="empty-hint">在左侧拖入多张正面立绘并点击「🚀 启动批量直导队列」后，此处实时显示每个角色的执行阶段、实际用卡与预览入口。</div>';
    } else {
      list.innerHTML = '';
      items.forEach((it, idx) => {
        const row = document.createElement('div');
        row.className = 'batch-item-row ' + (it.status || 'queued');
        const statusMap = {
          queued: ['badge', '排队中'],
          running: ['badge accent', '执行中'],
          done: ['badge ok', '完成'],
          failed: ['badge danger', '失败'],
          cancelled: ['badge warn', '已取消'],
        };
        const [sCls, sTxt] = statusMap[it.status] || ['badge', it.status || ''];
        row.innerHTML = `
          <div class="batch-item-idx">#${idx + 1}</div>
          <div class="batch-item-main">
            <div class="batch-item-title">
              <span>${it.project}</span>
              <span class="${sCls}" style="padding:1px 6px;font-size:10px;">${sTxt}</span>
              ${it.backend ? `<span class="badge" style="padding:1px 6px;font-size:10px;">${it.backend}</span>` : ''}
            </div>
            <div class="batch-item-detail">${it.detail || it.filename}</div>
          </div>
          <div class="batch-item-actions"></div>
        `;
        const act = row.querySelector('.batch-item-actions');
        const openBtn = document.createElement('button');
        openBtn.className = 'btn';
        openBtn.style.cssText = 'padding:2px 7px;font-size:10.5px;';
        openBtn.textContent = '查看项目';
        openBtn.onclick = async () => {
          switchView('studio');
          await refreshProjects(it.project);
        };
        act.append(openBtn);
        if (it.model3) {
          const prevBtn = document.createElement('button');
          prevBtn.className = 'btn ok';
          prevBtn.style.cssText = 'padding:2px 7px;font-size:10.5px;';
          prevBtn.textContent = '✨ 预览';
          prevBtn.onclick = async () => {
            await fetch('/api/studio/select_model', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ path: it.model3 }),
            });
            await loadModelList();
            switchView('preview');
          };
          act.append(prevBtn);
        }
        list.append(row);
      });
    }
  }
  if ($('#batchLog') && st.logs && st.logs.length) {
    $('#batchLog').textContent = st.logs.join('\n');
    $('#batchLog').scrollTop = $('#batchLog').scrollHeight;
  }
}

async function refreshBatchStatus() {
  try {
    const st = await fetch('/api/studio/batch/status').then(r => r.json());
    if (st && st.ok) {
      renderBatchStatus(st);
      if (st.active) {
        if (!studioState.batchPollTimer) {
          studioState.batchPollTimer = setInterval(refreshBatchStatus, 2500);
        }
      } else if (studioState.batchPollTimer) {
        clearInterval(studioState.batchPollTimer);
        studioState.batchPollTimer = null;
        await refreshProjects(studioState.activeProject);
        await loadModelList();
      }
    }
  } catch (err) {}
}

function initBatchUI() {
  const dz = $('#batchDropzone'), fi = $('#batchFileInput');
  if (dz && fi) {
    dz.onclick = () => fi.click();
    dz.ondragover = e => { e.preventDefault(); dz.classList.add('drag'); };
    dz.ondragleave = () => dz.classList.remove('drag');
    dz.ondrop = e => { e.preventDefault(); dz.classList.remove('drag'); addBatchFiles(e.dataTransfer.files); };
    fi.onchange = () => { addBatchFiles(fi.files); fi.value = ''; };
  }
  if ($('#btnClearBatchFiles')) {
    $('#btnClearBatchFiles').onclick = () => { studioState.batchStaged = []; renderBatchStaged(); showBatchError(''); };
  }
  if ($('#selBatchPolicy')) {
    const syncVramRow = () => {
      const p = $('#selBatchPolicy').value;
      if ($('#batchVramRow')) $('#batchVramRow').style.display = (p === 'zerogpu_fallback_local' || p === 'local_only') ? 'flex' : 'none';
    };
    $('#selBatchPolicy').onchange = syncVramRow;
    syncVramRow();
  }
  if ($('#btnRefreshBatch')) $('#btnRefreshBatch').onclick = refreshBatchStatus;
  if ($('#btnStartBatch')) {
    $('#btnStartBatch').onclick = async () => {
      showBatchError('');
      if (studioState.batchStaged.some(x => x.uploading)) {
        showBatchError('仍有图片正在上传中，请稍候 1 秒后再启动。');
        return;
      }
      const valid = studioState.batchStaged.filter(x => x.path);
      if (!valid.length) {
        showBatchError('请先添加至少 1 张正面立绘。');
        return;
      }
      const res = await fetch('/api/studio/batch/create', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          items: valid.map(x => ({ filename: x.filename, path: x.path, project: x.project })),
          auto_approve: Boolean($('#chkBatchAutoApprove')?.checked),
          compute_policy: $('#selBatchPolicy')?.value || 'zerogpu_fallback_local',
          vram_min_gb: Number($('#inpBatchVramMin')?.value || 8),
        }),
      }).then(r => r.json());
      if (!res.ok) {
        showBatchError(res.error || '启动批量队列失败');
        return;
      }
      studioState.batchStaged = [];
      renderBatchStaged();
      renderBatchStatus(res.status);
      if (!studioState.batchPollTimer) {
        studioState.batchPollTimer = setInterval(refreshBatchStatus, 2500);
      }
    };
  }
  if ($('#btnCancelBatch')) {
    $('#btnCancelBatch').onclick = async () => {
      const res = await fetch('/api/studio/batch/cancel', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: '{}',
      }).then(r => r.json());
      if (res.status) renderBatchStatus(res.status);
    };
  }
}

/* ==================== BOOTSTRAP ==================== */
if ($('#selComputeBackend')) {
  $('#selComputeBackend').addEventListener('change', e => {
    try { localStorage.setItem('live2d_compute_backend', e.target.value); } catch (err) {}
  });
}

async function boot() {
  const health = await fetch('/api/health').then(r => r.json());
  $('#globalDot').classList.add('ready');
  $('#globalStatus').textContent = health.model ? `在线 · 模型 ${health.model}` : '在线 · 生图工作台就绪';

  const hashTab = location.hash.replace('#', '');
  const initialTab = ['studio', 'batch', 'preview'].includes(hashTab) ? hashTab : (health.default_tab || 'studio');
  initBatchUI();
  switchView(initialTab);
  void refreshZeroGpuQuota();
  void refreshBatchStatus();

  // Only auto-attach to a project on boot if the server currently has an actively running job!
  // Otherwise start cleanly in blank new-project draft mode so old projects & errors never bleed in.
  let savedProj = null;
  try { savedProj = localStorage.getItem('live2d_active_project') || null; } catch (e) {}
  let activeJobs = [];
  try {
    const jr = await fetch('/api/studio/jobs?active_only=1').then(r => r.json());
    activeJobs = jr.jobs || [];
  } catch (e) {}

  let initialProject = null;
  if (savedProj && activeJobs.some(j => j.project === savedProj)) {
    initialProject = savedProj;
  } else if (activeJobs.length) {
    initialProject = activeJobs[0].project;
  }

  await Promise.all([loadEnvStatus(), loadProviders(), refreshProjects(initialProject), loadModelList()]);
  if (!initialProject) {
    enterNewProjectDraft();
  }
  try {
    const savedBackend = localStorage.getItem('live2d_compute_backend');
    if (savedBackend && $('#selComputeBackend')) {
      const validVals = Array.from($('#selComputeBackend').options).map(o => o.value);
      if (validVals.includes(savedBackend)) $('#selComputeBackend').value = savedBackend;
    }
  } catch (e) {}

  try {
    const es = new EventSource('/api/events');
    es.onmessage = ev => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'intent' && window.Live2DSemanticController) window.Live2DSemanticController.applyIntent(msg.payload || {});
        else if (msg.type === 'motion' && window.Live2DSemanticController && msg.file) window.Live2DSemanticController.playMotion3(msg.file, msg.label);
      } catch (e) {}
    };
  } catch (e) {}

  window.__studioReady = true;
}

boot().catch(err => {
  $('#globalStatus').textContent = '初始化错误: ' + err.message;
  console.error(err);
});
