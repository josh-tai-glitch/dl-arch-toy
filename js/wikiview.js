// 積木百科 / LLM Wiki 審稿頁。localhost 上可以審稿並存回 wiki/wiki.json;部署後是唯讀的百科。
import { buildFacts } from './wikifacts.js';
import { loadWiki, wikiData, setWiki, mdToHtml, sections, inline, esc, initWikiLinks, shortModel } from './wiki.js';
import { makeWikiNotebook } from './wikinb.js';
import { MODEL, listModels, currentPrompt, versionFor, generatePage, lint, startRound, addResult, autoFix } from './wikigen.js';

const $ = (s) => document.querySelector(s);
// 加上 ?view 可以在本機預覽部署後別人看到的樣子
const REVIEW = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname) && !new URLSearchParams(location.search).has('view');
const KIND = { block: '積木', term: '名詞', error: '形狀錯誤', template: '範本' };
const ORDER = ['block', 'term', 'error', 'template'];
const SECS = {
  block: ['一句話', '它在做什麼', '參數改了會怎樣', '形狀怎麼變', '在 PyTorch 裡', '常見用法'],
  term: ['一句話', '說明'], error: ['為什麼會這樣', '怎麼修'],
  template: ['一句話', '這個架構的重點', '資料怎麼流', '和原論文的差別'],
};
const STATUS = { ok: '已通過', rejected: '已退回', pending: '待審', missing: '還沒產生' };

let facts = null, wiki = null, cur = null;
const factOf = {};

const statusOf = (id) => (wiki?.pages?.[id] ? wiki.pages[id].review?.status || 'pending' : 'missing');
const stale = (id) => { const p = wiki?.pages?.[id]; return p && factOf[id] && p.factsHash !== factOf[id].hash; };
const now = () => { const d = new Date(); const z = (n) => String(n).padStart(2, '0'); return `${d.getFullYear()}-${z(d.getMonth() + 1)}-${z(d.getDate())} ${z(d.getHours())}:${z(d.getMinutes())}`; };

// ---------- 存檔 ----------
async function save() {
  setWiki(wiki);
  if (!REVIEW) return;
  const st = $('#save-state');
  st.textContent = '存檔中…';
  try {
    const r = await fetch('wiki/wiki.json', { method: 'PUT', body: JSON.stringify(wiki) });
    if (!r.ok) throw new Error(r.status);
    st.textContent = `已存到 wiki/wiki.json(${now().slice(11)})`;
  } catch (e) {
    st.textContent = '沒辦法自動存檔,請按「匯出 wiki.json」保存。';
  }
}
function download(name, text) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// 從 Colab 匯入:Colab 的結果已經包含上一輪,但下載筆記本之後才審的頁,要以網站這邊為準
function merge(a, b) {
  if (!a) return b;
  const out = { ...b, pages: { ...b.pages }, prompts: { ...a.prompts, ...b.prompts } };
  for (const [id, p] of Object.entries(a.pages || {})) {
    const q = b.pages[id];
    if (!q || (q.round || 0) <= (p.round || 0)) out.pages[id] = p;
  }
  out.rounds = (b.rounds || []).length >= (a.rounds || []).length ? b.rounds : a.rounds;
  return out;
}

// ---------- 上方統計與調整紀錄 ----------
function renderStats() {
  if (!REVIEW) return;
  const c = { ok: 0, rejected: 0, pending: 0, missing: 0 };
  for (const p of facts.pages) c[statusOf(p.id)]++;
  const st = facts.pages.filter((p) => stale(p.id)).length;
  $('#w-stats').innerHTML = `共 ${facts.pages.length} 頁:<span class="st ok">已通過 ${c.ok}</span><span class="st pending">待審 ${c.pending}</span><span class="st rejected">已退回 ${c.rejected}</span><span class="st missing">還沒產生 ${c.missing}</span>${st ? `<span class="st stale">事實已更新 ${st}</span>` : ''}${wiki ? `<span class="muted small">模型 ${esc(shortModel(wiki.rounds?.at(-1)?.model))}</span>` : ''}`;
  renderRounds();
}

function roundReview(r) {
  const c = { ok: 0, rejected: 0, pending: 0 };
  for (const p of Object.values(wiki?.pages || {})) {
    for (const v of [...(p.history || []), p]) if (v.round === r) c[v.review?.status || 'pending']++;
  }
  return c;
}
function renderRounds() {
  const box = $('#w-rounds');
  if (!wiki?.rounds?.length) { box.innerHTML = '<div class="muted small">還沒有產生過。按上方的「產生待處理的頁」開始第一輪。</div>'; $('#w-prompts').innerHTML = ''; return; }
  const rows = wiki.rounds.map((r) => {
    const rv = roundReview(r.round);
    const lint = Object.entries(r.lint || {}).sort((a, b) => b[1] - a[1]).map(([t, n]) => `${esc(t)} ${n}`).join('、') || '沒有';
    return `<tr><td>${r.round}</td><td>${esc(r.date)}</td><td>${esc(r.promptVersion)}</td><td>${esc(shortModel(r.model))}<br><span class="small muted">${esc(r.runtime || 'Colab')}</span></td><td>${r.pages.length}</td><td>${r.clean ?? '?'} 頁沒問題<br><span class="small muted">${lint}</span></td><td><span class="st ok">通過 ${rv.ok}</span><span class="st rejected">退回 ${rv.rejected}</span><span class="st pending">待審 ${rv.pending}</span></td><td>${r.minutes || (r.minutes === 0 ? '<0.1' : '')}</td></tr>`;
  }).join('');
  box.innerHTML = `<table class="w-table"><tr><th>輪次</th><th>時間</th><th>prompt</th><th>模型</th><th>產生頁數</th><th>自動檢查(問題出現在幾頁)</th><th>人工審稿</th><th>分鐘</th></tr>${rows}</table>`;

  const vers = Object.keys(wiki.prompts || {});
  const txt = (v) => { const pr = wiki.prompts[v]; return [`【系統 prompt】`, pr.system, ...Object.entries(pr.templates).map(([k, t]) => `\n【${k}】\n${t}`)].join('\n'); };
  $('#w-prompts').innerHTML = vers.map((v, i) => `<details class="w-prompt"><summary>prompt ${esc(v)}(${esc(wiki.prompts[v].created || '')})${i ? `:和 ${esc(vers[i - 1])} 比較` : ''}</summary>${i ? diffHTML(txt(vers[i - 1]), txt(v)) : `<pre>${esc(txt(v))}</pre>`}</details>`).join('');
}

// 逐行比較(LCS)
function diffHTML(a, b) {
  const A = a.split('\n'), B = b.split('\n');
  const n = A.length, m = B.length;
  const L = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = A[i] === B[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out = [];
  let i = 0, j = 0;
  while (i < n || j < m) {
    if (i < n && j < m && A[i] === B[j]) { out.push(`<div class="d-same">${esc(A[i]) || '&nbsp;'}</div>`); i++; j++; }
    else if (j < m && (i >= n || L[i][j + 1] >= L[i + 1][j])) { out.push(`<div class="d-add">+ ${esc(B[j])}</div>`); j++; }
    else { out.push(`<div class="d-del">− ${esc(A[i])}</div>`); i++; }
  }
  return `<div class="w-diff">${out.join('')}</div>`;
}

// ---------- 左側清單 ----------
function renderList() {
  const q = $('#f-q').value.trim(), k = $('#f-kind').value, s = $('#f-status').value, onlyLint = $('#f-lint').checked;
  const box = $('#w-items');
  box.innerHTML = '';
  for (const kind of ORDER) {
    const items = facts.pages.filter((p) => p.kind === kind
      && (!k || k === kind) && (!q || p.title.includes(q))
      && (REVIEW ? (!s || statusOf(p.id) === s) : statusOf(p.id) === 'ok')
      && (!onlyLint || wiki?.pages?.[p.id]?.lint?.length));
    if (!items.length) continue;
    box.insertAdjacentHTML('beforeend', `<div class="w-group">${KIND[kind]}(${items.length})</div>`);
    for (const p of items) {
      const w = wiki?.pages?.[p.id];
      const el = document.createElement('div');
      el.className = `w-item${cur === p.id ? ' on' : ''}`;
      el.innerHTML = `${REVIEW ? `<span class="dot ${statusOf(p.id)}" title="${STATUS[statusOf(p.id)]}"></span>` : ''}<span class="w-it">${esc(p.title)}</span>${REVIEW && w?.lint?.length ? `<span class="lint-n" title="自動檢查發現的問題">${w.lint.length}</span>` : ''}${REVIEW && stale(p.id) ? '<span class="lint-n stale" title="事實已更新,下一輪會重新產生">新</span>' : ''}`;
      el.onclick = () => select(p.id);
      box.appendChild(el);
    }
  }
  if (!box.children.length) box.innerHTML = `<div class="muted small">${REVIEW ? '沒有符合條件的頁。' : '百科還在整理中。'}</div>`;
}

// ---------- 右側內容 ----------
function renderPage(f, md) {
  const s = sections(md);
  const want = SECS[f.kind] || Object.keys(s);
  const extraSecs = Object.keys(s).filter((h) => !want.includes(h));
  let html = '';
  for (const h of [...want, ...extraSecs]) {
    if (!(h in s)) { if (REVIEW) html += `<h3>${esc(h)}</h3><div class="w-missing">(缺這一段)</div>`; continue; }
    html += h === '一句話' ? `<p class="lead">${inline(s[h])}</p>` : `<h3>${esc(h)}${extraSecs.includes(h) ? ' <span class="st rejected">多出來的段落</span>' : ''}</h3>${mdToHtml(s[h])}`;
    if (h === '在 PyTorch 裡' && f.code?.length) html += `<div class="w-code-cap">網站產生的程式碼(不是 LLM 寫的)</div><pre class="w-code">${esc(f.code.join('\n'))}</pre>`;
  }
  if (f.kind === 'template' && f.paper) html += `<h3>論文</h3><p>${esc(f.paper.authors)},〈<a href="${esc(f.paper.url)}" target="_blank" rel="noopener">${esc(f.paper.title)}</a>〉,${esc(f.paper.venue)},${f.paper.year} 年。</p>`;
  return html;
}

function select(id) {
  cur = id;
  history.replaceState(null, '', `#${encodeURIComponent(id)}`);
  renderList();
  const f = factOf[id], p = wiki?.pages?.[id], box = $('#w-detail');
  if (!f) { box.innerHTML = '<div class="muted">找不到這一頁。</div>'; return; }
  const st = statusOf(id);
  if (!REVIEW && st !== 'ok') { box.innerHTML = `<h2>${esc(f.title)}</h2><div class="muted">這一頁還在整理中。</div>`; return; }
  let html = `<h2>${esc(f.title)}${f.kind === 'term' && f.en ? ` <span class="muted en">${esc(f.en)}</span>` : ''}</h2>`;
  html += `<div class="w-meta">${KIND[f.kind]}${p ? `・第 ${p.round} 輪・prompt ${esc(p.promptVersion)}・${esc(shortModel(p.model))}` : ''}${REVIEW ? `・<span class="st ${st}">${STATUS[st]}</span>` : ''}</div>`;
  if (!REVIEW && p) html += `<div class="w-src">由開源 LLM ${esc(shortModel(p.model))} 依網站算出的事實產生,經人工檢查。</div>`;
  if (REVIEW && stale(id)) html += '<div class="note">網站的事實(形狀、程式碼等)在這一頁產生之後改過了,下一輪會重新產生。</div>';
  if (!p) {
    html += '<div class="muted">這一頁還沒產生。</div>';
    if (REVIEW) html += '<div class="row"><button id="rv-gen" class="primary gen-btn">用本機模型產生這一頁</button></div>';
  } else {
    if (REVIEW && p.lint?.length) html += `<div class="w-lint"><b>自動檢查發現 ${p.lint.length} 個問題</b><ul>${p.lint.map((i) => `<li><b>${esc(i.type)}</b>${i.detail ? `:${esc(i.detail)}` : ''}</li>`).join('')}</ul></div>`;
    if (REVIEW && p.autoFixed?.length) html += `<div class="w-meta">程式自動修正:${esc(p.autoFixed.join('、'))}</div>`;
    if (REVIEW && p.review?.status === 'rejected') html += `<div class="w-note">退回原因${p.review.by ? `(${esc(p.review.by)})` : ''}:${esc(p.review.note || '(沒寫)')}</div>`;
    html += `<div class="w-render">${renderPage(f, p.md)}</div>`;
    if (REVIEW) {
      html += `<div class="w-review">
        <textarea id="rv-note" rows="2" placeholder="退回時寫下原因,下一輪會交給 LLM 參考,例如:「形狀怎麼變」少了參數量的算法">${esc(p.review?.status === 'rejected' ? p.review.note || '' : '')}</textarea>
        <div class="row"><button id="rv-ok" class="primary">✓ 通過</button><button id="rv-no">✗ 退回</button><button id="rv-regen" class="gen-btn" title="退回並馬上用本機模型重新產生這一頁,退回原因會交給模型">✗ 退回並重產</button><button id="rv-next">下一頁待審 →</button></div></div>`;
    }
  }
  html += `<details class="w-facts"><summary>交給 LLM 的事實</summary><pre>${esc(f.facts)}</pre></details>`;
  if (REVIEW && p?.history?.length) {
    html += `<details class="w-hist"><summary>之前的版本(${p.history.length})</summary>${p.history.slice().reverse().map((h) => `<div class="w-old"><div class="w-meta">第 ${h.round} 輪・prompt ${esc(h.promptVersion)}・<span class="st ${h.review?.status || 'pending'}">${STATUS[h.review?.status || 'pending']}</span>${h.review?.note ? `:${esc(h.review.note)}` : ''}${h.lint?.length ? `・自動檢查 ${h.lint.length} 個問題` : ''}</div>${renderPage(f, h.md)}</div>`).join('')}</details>`;
  }
  box.innerHTML = html;
  box.scrollTop = 0;
  if (REVIEW && p) {
    $('#rv-ok').onclick = () => review(id, 'ok');
    const needNote = () => {
      const note = $('#rv-note').value.trim();
      if (!note) { $('#rv-note').focus(); $('#rv-note').placeholder = '請先寫退回原因,LLM 下一輪才知道要改什麼'; }
      return note;
    };
    $('#rv-no').onclick = () => { const note = needNote(); if (note) review(id, 'rejected', note); };
    $('#rv-regen').onclick = () => { const note = needNote(); if (note) { review(id, 'rejected', note, false); runGen([id]); } };
    $('#rv-next').onclick = nextPending;
  }
  if (REVIEW && !p) $('#rv-gen').onclick = () => runGen([id]);
  syncGenButtons();
}
function review(id, status, note = '', next = true) {
  wiki.pages[id].review = { status, note, at: now() };
  save(); renderStats();
  if (next) nextPending(); else select(id);
}

// ---------- 本機產生(Ollama) ----------
let ollamaOK = false, running = null, draft = null;
const DRAFT_KEY = 'dlArchToy.wikiPromptDraft';
const todoIds = () => facts.pages.filter((p) => ['missing', 'rejected'].includes(statusOf(p.id)) || stale(p.id)).map((p) => p.id);

function syncGenButtons() {
  const n = todoIds().length;
  $('#btn-gen').textContent = n ? `產生待處理的 ${n} 頁` : '沒有待處理的頁';
  $('#btn-gen').disabled = !ollamaOK || !!running || !n;
  $('#btn-stop').hidden = !running;
  $('#btn-relint').disabled = !!running;
  document.querySelectorAll('.gen-btn').forEach((b) => { b.disabled = !ollamaOK || !!running; });
}

const PR_LABEL = { system: '系統 prompt', block: '積木頁', term: '名詞頁', error: '形狀錯誤頁', template: '範本頁', feedback: '退回重寫時附加' };
function renderPromptEditor() {
  const fields = [['system', draft.system], ...Object.entries(draft.templates)];
  $('#pr-fields').innerHTML = fields.map(([k, v]) => `<label class="pr-field"><span>${PR_LABEL[k] || k}</span><textarea data-k="${k}" rows="${Math.min(14, v.split('\n').length + 1)}">${esc(v)}</textarea></label>`).join('');
  $('#pr-fields').oninput = (e) => {
    const k = e.target.dataset.k; if (!k) return;
    if (k === 'system') draft.system = e.target.value; else draft.templates[k] = e.target.value;
    localStorage.setItem(DRAFT_KEY, JSON.stringify(draft));
    showPromptVersion();
  };
  showPromptVersion();
}
function showPromptVersion() {
  const { version, isNew } = versionFor(wiki, draft);
  $('#pr-ver').textContent = isNew ? `(改過了,下次產生會存成 ${version})` : `(目前使用 ${version})`;
  $('#pr-ver').className = `small ${isNew ? 'st pending' : 'muted'}`;
}
async function loadDraft() {
  const saved = JSON.parse(localStorage.getItem(DRAFT_KEY) || 'null');
  draft = saved?.system && saved?.templates ? saved : await currentPrompt(wiki);
  renderPromptEditor();
}
$('#pr-reset').onclick = async () => { localStorage.removeItem(DRAFT_KEY); draft = await currentPrompt(wiki); renderPromptEditor(); };

async function checkOllama() {
  try {
    const models = await listModels();
    $('#gen-model').innerHTML = models.map((m) => `<option${m === MODEL ? ' selected' : ''}>${esc(m)}</option>`).join('');
    ollamaOK = models.length > 0;
    $('#gen-status').textContent = models.includes(MODEL) ? `已連上本機的 Ollama。` : `已連上 Ollama,但沒有 ${MODEL};在 WSL 執行 ollama pull ${MODEL}。`;
  } catch {
    ollamaOK = false;
    $('#gen-status').textContent = '連不到本機的 Ollama(127.0.0.1:11434)。在 WSL 開著 Ollama 後重新整理這一頁;也可以改用 Colab 筆記本。';
  }
  syncGenButtons();
}

async function runGen(ids) {
  if (running || !ids.length) return;
  const model = $('#gen-model').value || MODEL;
  const pr = JSON.parse(JSON.stringify(draft));
  const { version } = versionFor(wiki, pr);
  running = new AbortController();
  const ctx = startRound(wiki, facts, pr, version, model);
  wiki = ctx.wiki;
  syncGenButtons();
  const errors = [];
  let aborted = false;
  for (const [i, id] of ids.entries()) {
    const f = factOf[id];
    $('#gen-status').textContent = `第 ${ctx.round.round} 輪(prompt ${version}):${i + 1}/${ids.length} 頁,正在寫「${f.title}」…`;
    try {
      const r = await generatePage(f, pr, wiki.pages[id], facts.linkNames, { model, signal: running.signal });
      const fx = await autoFix(r.md, f, facts.linkNames);
      addResult(ctx, f, fx.md, await lint(f, fx.md, r.truncated, facts.linkNames), fx.fixes);
      await save();
      renderStats(); renderList(); syncGenButtons();
      if (cur === id || ids.length === 1) select(id);
    } catch (e) {
      if (e.name === 'AbortError') { aborted = true; break; }
      errors.push(`${f.title}:${e.message}`);
    }
  }
  const done = ctx.round.pages.length;
  if (!done) { // 一頁都沒產生(停止或全部失敗):不要留下空的一輪
    wiki.rounds.pop();
    if (!Object.values(wiki.pages).some((p) => p.promptVersion === version)) delete wiki.prompts[version];
    await save();
  }
  running = null;
  if (done) localStorage.removeItem(DRAFT_KEY); // 草稿已經變成正式的版本
  showPromptVersion(); renderStats(); renderList(); syncGenButtons();
  $('#gen-status').textContent = `${done ? `第 ${ctx.round.round} 輪完成:產生 ${done} 頁,${ctx.round.clean} 頁自動檢查沒問題,花 ${ctx.round.minutes} 分鐘。` : '沒有產生任何頁。'}${errors.length ? ` 失敗 ${errors.length} 頁:${errors.slice(0, 3).join(';')}` : ''}`;
  return { aborted, round: done ? ctx.round.round : null };
}

// 把自動檢查的結果寫成模型看得懂、知道要怎麼改的退回原因
function fixHint(i) {
  const d = i.detail || '';
  const len = /^(\S+) (\d+) 字\(建議 (\d+)~(\d+)\)/.exec(d);
  switch (i.type) {
    case '事實裡沒有的數字': return `「${d}」這個數字事實裡沒有,請把含有它的句子刪掉或改寫成不用數字(也不要自己算出新的數字)`;
    case '事實裡沒有的形狀': return `「${d}」這個形狀事實裡沒有,請改用事實裡寫的形狀,或刪掉這句`;
    case '事實裡沒有的 PyTorch 寫法': return `「${d}」事實裡沒有,請刪掉這個 PyTorch 名稱,只用文字說明`;
    case '事實裡沒有的年份': return `「${d}」這個年份事實裡沒有,請刪掉`;
    case '長度': return len ? `「${len[1]}」段落目前 ${len[2]} 字,請${+len[2] > +len[4] ? `縮短到 ${Math.round(+len[4] * 0.8)} 字左右` : `補到 ${Math.round(+len[3] * 1.3)} 字左右`}` : `長度不對(${d})`;
    case '缺段落': return `缺少「${d}」段落,請照格式把所有段落都寫出來`;
    case '多出段落': return `多了「${d}」段落,請只寫規定的段落`;
    case '簡體字': return `有簡體字(${d}),請全部用繁體`;
    case '大陸用語': return `請改用台灣用語:${d}`;
    default: return `${i.type}${d ? `(${d})` : ''}`;
  }
}

// 產生後,自動檢查沒過的頁自動退回再重產,最多重試 tries 次;通過的頁留給人審
async function runAuto(ids, tries) {
  const human = {}; // 人寫的退回原因,每次自動重試都要一起帶著
  for (const id of ids) {
    const r = wiki?.pages?.[id]?.review;
    const note = r?.status === 'rejected' ? (r.note || '').replace(/;?自動檢查沒過:.*$/, '') : '';
    if (note) human[id] = note;
  }
  const log = [];
  let stopped = false;
  for (let t = 0; t <= tries && ids.length; t++) {
    const { aborted, round } = await runGen(ids);
    if (aborted || !round) { stopped = true; break; }
    const failed = ids.filter((id) => wiki.pages[id]?.round === round && wiki.pages[id].lint?.length);
    log.push(`第 ${round} 輪 ${ids.length} 頁,${ids.length - failed.length} 頁通過`);
    if (!failed.length || t === tries) { ids = failed; break; }
    for (const id of failed) {
      const issues = wiki.pages[id].lint.map(fixHint).join(';');
      wiki.pages[id].review = { status: 'rejected', note: [human[id], `自動檢查沒過:${issues}`].filter(Boolean).join(';'), at: now(), by: '自動檢查' };
    }
    await save();
    ids = failed;
  }
  if (stopped) { $('#gen-status').textContent = `${log.join(';')}${log.length ? '。' : ''}已停止。`; return; }
  $('#gen-status').textContent = `${log.join(';')}。${ids.length ?`還有 ${ids.length} 頁重試後自動檢查仍沒過,留在待審,請人工判斷。` : '全部通過自動檢查,請人工審稿。'}`;
}
$('#btn-gen').onclick = () => runAuto(todoIds(), Math.max(0, Number($('#gen-retry').value) || 0));
$('#btn-stop').onclick = () => running?.abort();
$('#btn-relint').onclick = async () => {
  if (!wiki) return;
  $('#btn-relint').disabled = true;
  let changed = 0;
  for (const [id, p] of Object.entries(wiki.pages)) {
    if (!factOf[id]) continue;
    const l = await lint(factOf[id], p.md, false, facts.linkNames);
    if (JSON.stringify(l) !== JSON.stringify(p.lint || [])) { p.lint = l; changed++; }
  }
  await save();
  renderList(); if (cur) select(cur);
  $('#btn-relint').disabled = false;
  $('#save-state').textContent += ` 重新檢查完成,${changed} 頁的結果有變。`;
};
function nextPending() {
  const ids = facts.pages.map((p) => p.id);
  const start = Math.max(0, ids.indexOf(cur));
  for (let k = 1; k <= ids.length; k++) {
    const id = ids[(start + k) % ids.length];
    if (statusOf(id) === 'pending') return select(id);
  }
  select(cur || ids[0]);
}

// ---------- 按鈕 ----------
$('#btn-nb').onclick = async () => {
  const nb = await makeWikiNotebook({ facts, wiki });
  download('wiki_gen.ipynb', JSON.stringify(nb, null, 1));
};
$('#btn-export').onclick = () => download('wiki.json', JSON.stringify(wiki || {}, null, 1));
$('#btn-import').onclick = () => $('#file-wiki').click();
$('#file-wiki').onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try {
    const j = JSON.parse(await f.text());
    if (j.kind !== 'llm-wiki') throw new Error('這不是 LLM Wiki 的檔案(wiki.json)');
    wiki = merge(wiki, j);
    await save();
    renderStats(); renderList();
    const r = wiki.rounds.at(-1);
    $('#save-state').textContent += ` 已匯入第 ${r.round} 輪(${r.pages.length} 頁)。`;
    if (cur) select(cur); else nextPending();
  } catch (err) { alert(`匯入失敗:${err.message}`); }
  e.target.value = '';
};
for (const id of ['#f-q', '#f-kind', '#f-status', '#f-lint']) $(id).oninput = renderList;

// ---------- 啟動 ----------
(async function start() {
  initWikiLinks({ approvedOnly: !REVIEW });
  document.body.classList.toggle('readonly', !REVIEW);
  $('#review-bar').hidden = !REVIEW;
  $('#mode-tag').textContent = REVIEW ? 'LLM Wiki 審稿(本機)' : 'LLM Wiki';
  facts = buildFacts();
  for (const p of facts.pages) factOf[p.id] = p;
  wiki = await loadWiki();
  if (wiki) setWiki(wiki);
  renderStats();
  renderList();
  if (REVIEW) { await loadDraft(); checkOllama(); }
  // 網址的 #頁面 :開頁時和之後改網址都會切換;編碼壞掉的網址就當作沒有指定
  const hashId = () => { try { return decodeURIComponent(location.hash.slice(1)); } catch { return ''; } };
  const want = hashId();
  if (factOf[want]) select(want);
  else if (REVIEW && wiki) nextPending();
  window.addEventListener('hashchange', () => { const id = hashId(); if (factOf[id] && id !== cur) select(id); });
  window.__wiki = { facts, get wiki() { return wiki; } }; // 除錯用
})();
