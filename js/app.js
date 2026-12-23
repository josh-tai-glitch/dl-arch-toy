// 主程式:編輯器、自訂模組、三種模式、播放、訓練的串接
import { BLOCKS, CATEGORIES, defaultParams, fmtShape, isDefaultTask, DATASETS } from './blocks.js';
import { analyze, TEMPLATES, TEMPLATE_LABELS, autoLayout } from './graph.js';
import { flatten, moduleStatus, checkGroup, safeName } from './modules.js';
import { Runtime, loadMNIST } from './model.js';
import { renderStrip, renderDetail, lineChart, drawGrid, diverging, viridis, drawRGB, setClassNames } from './viz.js';
import { OpAnimator } from './anim.js';
import { generate, initExpr, HELPERS, tshape } from './codegen.js';
import { loadWiki, wikiPage, sections, inline, mdToHtml, sourceTag, initWikiLinks, openCard } from './wiki.js';
import { decodeRecord, encodeRecord, runCheck, decodeSamples } from './record.js';
import { makeNotebook, localScript } from './notebook.js';
import { buildPrompt, currentArchText, parseReply, fixPrompt, layerPrompt, layerList, actStats } from './ai.js';

const $ = (s) => document.querySelector(s);
const STORE = 'dlArchToy.v1';
const S = {
  raw: null, fl: null, graph: null, an: null, acts: {}, cur: 0, mode: 'flow', sub: 'result',
  probe: new Float32Array(784), mnist: null, training: false, pendingRefresh: false,
  viewEpoch: 0, batchPts: [], loading: false, sel: null, playTimer: null,
  multi: new Set(), groupMode: false, shutCats: new Set(),
  record: null, // 目前的訓練紀錄 { sig, source, meta, hist, teach, check }
  exampleKey: null,
  tplKey: null, // 目前的架構來自哪個範本(範本導覽用)
  probeLabel: 7, // 輸入圖的正確答案(類別編號);自己寫的字或上傳的圖不知道,設為 null
  probeKey: 'default7', // 這個答案屬於哪個任務的類別表(換任務後舊答案就不算數)
};
const SOURCE_LABEL = { example: '範例結果', colab: 'Colab 訓練', local: '本機訓練', browser: '快速試跑', file: '匯入的紀錄' };
const rt = new Runtime();

// ---------- 版面:收合、拖動高度 ----------
document.querySelectorAll('.collapse').forEach((b) => {
  b.onclick = () => {
    const aside = document.getElementById(b.dataset.target);
    const shut = aside.classList.toggle('collapsed');
    const left = b.dataset.target === 'palette';
    b.textContent = shut ? (left ? '»' : '«') : (left ? '«' : '»');
    b.title = shut ? '展開' : '收合';
  };
});
(function splitter() {
  const sp = $('#splitter'), main = document.querySelector('main');
  let y0 = 0, h0 = 0;
  // 三欄各自顯示/隱藏:畫布(上)、每一層(中)、下方面板(下),可以任意組合,至少留一欄
  const LAYOUT = 'dlArchToy.layout';
  const PANES = ['top', 'mid', 'bot'];
  const body = document.body;
  const shown = (p) => !body.classList.contains(`no-${p}`);
  const apply = (hide) => {
    PANES.forEach((p) => body.classList.toggle(`no-${p}`, hide.includes(p)));
    sp.querySelectorAll('[data-pane]').forEach((b) => b.dataset.pane !== 'all' && b.classList.toggle('on', shown(b.dataset.pane)));
    body.classList.toggle('some-hidden', hide.length > 0);
    try { localStorage.setItem(LAYOUT, JSON.stringify(hide)); } catch {}
    window.dispatchEvent(new Event('resize')); // 讓畫布、圖表重新量尺寸
  };
  const toggle = (p) => {
    if (p === 'all') return apply([]);
    const hide = PANES.filter((q) => !shown(q));
    if (hide.includes(p)) return apply(hide.filter((q) => q !== p));
    if (hide.length >= 2) return; // 至少要留一欄
    apply([...hide, p]);
  };
  sp.querySelectorAll('[data-pane]').forEach((b) => {
    b.onpointerdown = (e) => e.stopPropagation();
    b.onclick = () => toggle(b.dataset.pane);
  });
  sp.ondblclick = (e) => { if (!e.target.closest('button')) apply([]); };
  try { const saved = JSON.parse(localStorage.getItem(LAYOUT) || '[]'); if (Array.isArray(saved) && saved.length < 3) apply(saved.filter((p) => PANES.includes(p))); } catch {}
  sp.onpointerdown = (e) => {
    if (!shown('top') || !shown('bot')) return; // 上下都顯示時才能拖動高度
    y0 = e.clientY; h0 = main.getBoundingClientRect().height; sp.setPointerCapture(e.pointerId); sp.classList.add('drag');
  };
  sp.onpointermove = (e) => {
    if (!sp.classList.contains('drag')) return;
    const h = Math.max(180, Math.min(window.innerHeight - 160, h0 + e.clientY - y0));
    main.style.height = `${h}px`;
  };
  sp.onpointerup = () => sp.classList.remove('drag');
})();

// ---------- 編輯器 ----------
const editor = new Drawflow($('#drawflow'));
editor.reroute = false;
editor.zoom_min = 0.25;
editor.start();
editor.precanvas.style.transformOrigin = '0 0';
const view = () => editor.module;

const catIdx = (type) => CATEGORIES.indexOf(BLOCKS[type].cat);
// 放進 innerHTML 的名字(模組名稱、類別名稱可能來自別人給的檔案)一律跳脫
const escH = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function nodeHtml(type, params, note) {
  const ai = note ? '<span class="nb-ai" title="這塊積木有 AI 的說明,點一下在右邊看">💬</span>' : '';
  if (type === 'Module') return `<div class="nb"><div class="nb-t">📦 ${escH(params.ref)}${ai}</div><div class="nb-p">${params.repeat > 1 ? `重複 ${params.repeat} 次` : '自訂模組'}</div><div class="nb-s"></div></div>`;
  const d = BLOCKS[type];
  return `<div class="nb"><div class="nb-t">${d.label}${ai}</div><div class="nb-p">${d.summary ? d.summary(params) : ''}</div><div class="nb-s"></div></div>`;
}
// extra.note:「請 AI 幫忙」拼出來的架構裡,AI 對這一層的一句說明;extra.srcId:架構檔裡原本的 id
function addBlock(type, params, x, y, extra = {}) {
  const d = BLOCKS[type];
  const cls = type === 'Module' ? 'blk mod' : type === 'ModuleIn' || type === 'ModuleOut' ? 'blk port' : `blk cat${catIdx(type)}`;
  const data = { type, params };
  if (extra.note) data.note = extra.note;
  if (extra.srcId !== undefined) data.srcId = String(extra.srcId);
  return editor.addNode(type, d.nIn, d.nOut ?? 1, x, y, cls, data, nodeHtml(type, params, extra.note));
}
function centerPos() {
  const r = editor.precanvas.getBoundingClientRect(), w = $('#drawflow').getBoundingClientRect();
  return { x: (w.left + w.width / 2 - r.left) / editor.zoom - 60 + Math.random() * 40, y: (w.top + w.height / 2 - r.top) / editor.zoom - 30 + Math.random() * 40 };
}

// 左側積木庫(分類可收合)
function buildPalette() {
  const pal = $('#palette-body');
  pal.innerHTML = '';
  const cats = [...CATEGORIES, '自訂模組'];
  for (const cat of cats) {
    const head = document.createElement('div');
    head.className = 'pal-cat' + (S.shutCats.has(cat) ? ' shut' : ''); head.textContent = cat;
    const grp = document.createElement('div');
    grp.className = 'pal-group' + (S.shutCats.has(cat) ? ' shut' : '');
    head.onclick = () => { S.shutCats.has(cat) ? S.shutCats.delete(cat) : S.shutCats.add(cat); head.classList.toggle('shut'); grp.classList.toggle('shut'); };
    pal.append(head, grp);
    if (cat === '自訂模組') {
      const names = S.raw ? Object.keys(S.raw.modules) : [];
      if (!names.length) grp.insertAdjacentHTML('beforeend', '<div class="muted small">還沒有模組。按畫布左下角的「組模組」,把幾塊積木包成一塊。</div>');
      for (const name of names) {
        const row = document.createElement('div'); row.className = 'pal-mod';
        const it = document.createElement('div'); it.className = 'pal-item cat7'; it.textContent = `📦 ${name}`; it.title = '加入一個這種模組';
        it.onclick = () => {
          if (view() !== 'Home') return flashMsg('模組裡暫時不能再放模組。');
          const p = centerPos(); const id = addBlock('Module', { ref: name, repeat: 1 }, p.x, p.y); selectNode(String(id));
        };
        const ed = document.createElement('button'); ed.textContent = '✎'; ed.title = '進入模組編輯';
        ed.onclick = () => enterModule(name);
        row.append(it, ed); grp.appendChild(row);
      }
      continue;
    }
    for (const [type, d] of Object.entries(BLOCKS)) {
      if (d.cat !== cat || d.hidden) continue;
      const it = document.createElement('div');
      it.className = `pal-item cat${catIdx(type)}`; it.textContent = d.label; it.draggable = true;
      it.onclick = () => {
        if (type === 'ImageInput' && view() !== 'Home') return flashMsg('模組裡不能放「圖片輸入」;模組的入口是「模組輸入」。');
        const p = centerPos(); const id = addBlock(type, defaultParams(type), p.x, p.y); selectNode(String(id));
      };
      it.ondragstart = (e) => e.dataTransfer.setData('text/plain', type);
      grp.appendChild(it);
    }
  }
}
const df = $('#drawflow');
df.ondragover = (e) => e.preventDefault();
df.ondrop = (e) => {
  e.preventDefault();
  const type = e.dataTransfer.getData('text/plain');
  if (!BLOCKS[type]) return;
  const r = editor.precanvas.getBoundingClientRect();
  const id = addBlock(type, defaultParams(type), (e.clientX - r.left) / editor.zoom - 60, (e.clientY - r.top) / editor.zoom - 20);
  selectNode(String(id));
};

function parseData(data) {
  const g = { nodes: {}, edges: [] };
  for (const [id, d] of Object.entries(data)) {
    g.nodes[id] = { id, type: d.data.type, params: { ...defaultParams(d.data.type), ...d.data.params }, x: d.pos_x, y: d.pos_y };
    if (d.data.note) g.nodes[id].note = d.data.note;
    if (d.data.srcId) g.nodes[id].srcId = d.data.srcId;
    for (const o of Object.values(d.outputs)) for (const c of o.connections) {
      g.edges.push({ from: id, to: String(c.node), port: parseInt(c.output.split('_')[1], 10) - 1 });
    }
  }
  return g;
}
function readAll() {
  const all = editor.export().drawflow;
  const raw = parseData(all.Home.data);
  raw.modules = {};
  for (const [name, m] of Object.entries(all)) if (name !== 'Home') raw.modules[name] = parseData(m.data);
  return raw;
}
const firstInst = (name) => S.raw && Object.keys(S.raw.nodes).find((id) => S.raw.nodes[id].type === 'Module' && S.raw.nodes[id].params.ref === name);

// 改某個模組(或主畫布)裡某塊積木的資料
function setNodeData(module, id, data) {
  const old = module === view() ? editor.getNodeFromId(id)?.data : editor.drawflow.drawflow[module]?.data[id]?.data;
  if (old) data = { ...old, ...data }; // 改參數時保留 AI 的說明(note)和原本的 id(srcId)
  if (module === view()) editor.updateNodeDataFromId(id, data);
  else editor.drawflow.drawflow[module].data[id].data = data;
  if (data.type === 'Module' && module === view()) {
    const el = document.getElementById(`node-${id}`);
    if (el) el.querySelector('.nb-p').textContent = data.params.repeat > 1 ? `重複 ${data.params.repeat} 次` : '自訂模組';
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// animateMs > 0:依資料流動的順序一塊一塊放上去、一條一條接線(「請 AI 幫忙」用)
async function placeNodes(g, perRow, animateMs = 0, seq = null) {
  const pos = g.nodes.every((n) => n.x !== undefined) ? null : autoLayout(g, perRow);
  const portCount = {};
  const edges = g.edges.map((e) => ({ a: e[0], b: e[1], port: e[2] !== undefined ? e[2] : (portCount[e[1]] = (portCount[e[1]] ?? -1) + 1) }));
  let order = g.nodes;
  if (animateMs) {
    const indeg = Object.fromEntries(g.nodes.map((n) => [n.id, 0]));
    for (const e of edges) if (e.b in indeg) indeg[e.b]++;
    const q = g.nodes.filter((n) => !indeg[n.id]), byId = Object.fromEntries(g.nodes.map((n) => [n.id, n]));
    order = [];
    while (q.length) { const n = q.shift(); order.push(n); for (const e of edges) if (e.a === n.id && byId[e.b] && --indeg[e.b] === 0) q.push(byId[e.b]); }
    for (const n of g.nodes) if (!order.includes(n)) order.push(n); // 有迴圈的部分最後再放
    if (pos) fitView(Object.values(pos).map((p) => ({ pos_x: p.x, pos_y: p.y })));
  }
  const idMap = {}, done = new Set();
  const connect = (e) => {
    if (done.has(e) || idMap[e.a] === undefined || idMap[e.b] === undefined) return;
    done.add(e); editor.addConnection(idMap[e.a], idMap[e.b], 'output_1', `input_${e.port + 1}`);
  };
  for (const n of order) {
    const p = pos ? pos[n.id] : n;
    idMap[n.id] = addBlock(n.type, { ...defaultParams(n.type), ...n.params }, p.x, p.y, { note: n.note, srcId: n.srcId ?? n.id });
    if (!animateMs) continue;
    document.getElementById(`node-${idMap[n.id]}`)?.classList.add('pop');
    for (const e of edges) if (e.b === n.id) connect(e);
    await sleep(animateMs);
    if (seq !== null && seq !== S.loadSeq) return false; // 動畫途中又載入了別的架構:這次的放置作廢
  }
  for (const e of edges) connect(e);
}

// tpl = { nodes:[{id,type,params,x?,y?,note?}], edges:[[from,to,port?]], modules?: {name: {nodes, edges}} }
// 不加動畫時整個過程是同步的(placeNodes 沒有 await 就會同步跑完),呼叫的地方接著就能用 S.an、rt

// 模組名稱會出現在畫面和 PyTorch 程式碼裡:從檔案或 AI 來的名字,換成和「組模組」一樣的安全名稱(英數字和底線)
function normalizeModuleNames(tpl) {
  const ren = {}, taken = new Set(), mods = {};
  for (const [name, def] of Object.entries(tpl.modules || {})) {
    const n = /^[A-Za-z_][A-Za-z0-9_]*$/.test(name) && !taken.has(name) ? name : safeName(name, taken);
    taken.add(n); ren[name] = n; mods[n] = def;
  }
  if (Object.entries(ren).every(([a, b]) => a === b)) return tpl;
  const fix = (nodes) => (nodes || []).map((nd) => (nd.type === 'Module' && nd.params && nd.params.ref in ren ? { ...nd, params: { ...nd.params, ref: ren[nd.params.ref] } } : nd));
  return { ...tpl, nodes: fix(tpl.nodes), modules: Object.fromEntries(Object.entries(mods).map(([n, d]) => [n, { ...d, nodes: fix(d.nodes) }])) };
}
function loadGraph(tpl, { animate = false } = {}) {
  tpl = normalizeModuleNames(tpl);
  const seq = S.loadSeq = (S.loadSeq || 0) + 1;
  S.loading = true;
  stopPlay(); clearMulti();
  editor.clear(); editor.module = 'Home';
  for (const [name, def] of Object.entries(tpl.modules || {})) {
    editor.addModule(name); editor.changeModule(name);
    placeNodes(def, 99);
    editor.changeModule('Home');
  }
  const perRow = Math.max(5, Math.floor(($('#drawflow').clientWidth / 0.75 - 40) / 150));
  if (animate) return placeNodes(tpl, perRow, Math.max(60, Math.min(220, 2600 / Math.max(1, tpl.nodes.length))), seq)
    .then((r) => { if (r === false || seq !== S.loadSeq) return false; finishLoad(); return true; });
  placeNodes(tpl, perRow);
  finishLoad();
}
// 畫布上積木的編號 → 架構檔裡的 id(給 AI 的修正請求用 AI 自己取的名字)
function tplIdOf(flatId) {
  const o = S.fl?.owner[flatId];
  const nd = o ? S.raw.modules[o.module]?.nodes[o.inner] : S.raw.nodes[flatId];
  return nd?.srcId || null;
}
function finishLoad() {
  S.loading = false;
  S.cur = 0; S.sel = null;
  fitView(); updateCrumb();
  refresh();
}

function fitView(given) {
  const w = $('#drawflow').clientWidth, h = $('#drawflow').clientHeight;
  if (!w || !h) { S.needFit = Array.isArray(given) ? given : true; return; } // 畫布藏起來時量不到尺寸:等它顯示再排
  const nodes = Array.isArray(given) ? given : Object.values(editor.export().drawflow[view()].data);
  if (!nodes.length) return;
  const minX = Math.min(0, ...nodes.map((n) => n.pos_x)), minY = Math.min(0, ...nodes.map((n) => n.pos_y));
  const spanX = Math.max(...nodes.map((n) => n.pos_x)) + 150 - minX, spanY = Math.max(...nodes.map((n) => n.pos_y)) + 100 - minY;
  editor.zoom = Math.max(0.3, Math.min(1, (w - 30) / spanX, (h - 60) / spanY));
  editor.canvas_x = 10 - minX * editor.zoom; editor.canvas_y = (view() === 'Home' ? 10 : 46) - minY * editor.zoom;
  editor.zoom_last_value = editor.zoom;
  editor.precanvas.style.transform = `translate(${editor.canvas_x}px, ${editor.canvas_y}px) scale(${editor.zoom})`;
}
$('#zoom-in').onclick = () => editor.zoom_in();
$('#zoom-out').onclick = () => editor.zoom_out();
$('#zoom-fit').onclick = () => fitView(); // 不能直接給 fitView:點擊事件會被當成積木清單
// 畫布從隱藏變回顯示:補做縮放,並重畫連線(隱藏時算出來的線位置是錯的)
window.addEventListener('resize', () => {
  if (!$('#drawflow').clientWidth) return;
  if (S.needFit) { const g = S.needFit; S.needFit = null; fitView(Array.isArray(g) ? g : undefined); }
  Object.keys(editor.export().drawflow[view()].data).forEach((id) => editor.updateConnectionNodes(`node-${id}`));
});

// ---------- 模組:進入、離開、組成、解散 ----------
function enterModule(name) {
  if (!editor.drawflow.drawflow[name]) return;
  stopPlay(); clearMulti();
  S.loading = true; editor.changeModule(name); S.loading = false;
  fitView(); updateCrumb(); refresh();
}
function backHome() {
  S.loading = true; editor.changeModule('Home'); S.loading = false;
  fitView(); updateCrumb(); refresh();
}
function updateCrumb() {
  const c = $('#crumb');
  if (view() === 'Home') { c.hidden = true; $('#group-bar').hidden = false; return; }
  c.hidden = false; $('#group-bar').hidden = true;
  c.innerHTML = `<button id="btn-home">← 回主畫布</button><span>正在編輯模組 <b>📦 ${view()}</b>。這裡的修改,會套用到所有使用這個模組的地方。</span>`;
  $('#btn-home').onclick = backHome;
}
function flashMsg(t) { $('#group-msg').textContent = t; clearTimeout(flashMsg.t); flashMsg.t = setTimeout(() => ($('#group-msg').textContent = ''), 5000); }

function clearMulti() {
  S.multi.clear(); S.groupMode = false;
  document.querySelectorAll('.drawflow-node.msel').forEach((e) => e.classList.remove('msel'));
  $('#group-tools').hidden = true; $('#btn-group-mode').hidden = false;
}
function toggleMulti(id) {
  S.multi.has(id) ? S.multi.delete(id) : S.multi.add(id);
  document.getElementById(`node-${id}`)?.classList.toggle('msel', S.multi.has(id));
  $('#group-count').textContent = S.multi.size;
}
$('#btn-group-mode').onclick = () => {
  S.groupMode = true; $('#group-tools').hidden = false; $('#btn-group-mode').hidden = true;
  $('#group-count').textContent = S.multi.size;
  $('#group-name').value = safeName('MyBlock', new Set(Object.keys(editor.drawflow.drawflow)));
  flashMsg('點選要包進模組的積木(再點一次取消)。');
};
$('#btn-group-cancel').onclick = () => { clearMulti(); $('#group-msg').textContent = ''; };
df.addEventListener('click', (e) => {
  if (view() !== 'Home') return;
  const nodeEl = e.target.closest('.drawflow-node');
  if (!nodeEl || e.target.closest('.input, .output')) return;
  if (S.groupMode || e.ctrlKey || e.metaKey) {
    if (!S.groupMode) $('#btn-group-mode').onclick();
    toggleMulti(nodeEl.id.slice(5));
  }
});
$('#btn-group-make').onclick = () => {
  const raw = readAll();
  const chk = checkGroup(raw, [...S.multi]);
  if (chk.error) return flashMsg(chk.error);
  const name = safeName($('#group-name').value, new Set(Object.keys(editor.drawflow.drawflow)));
  const sel = [...S.multi];
  const xs = sel.map((id) => raw.nodes[id].x), ys = sel.map((id) => raw.nodes[id].y);
  const minX = Math.min(...xs), minY = Math.min(...ys), maxX = Math.max(...xs);
  S.loading = true;
  editor.addModule(name); editor.changeModule(name);
  const map = {};
  const inId = addBlock('ModuleIn', {}, 20, 40);
  for (const id of sel) { const n = raw.nodes[id]; map[id] = addBlock(n.type, n.params, n.x - minX + 190, n.y - minY + 40, n); }
  const outId = addBlock('ModuleOut', {}, maxX - minX + 360, 40);
  for (const e of raw.edges) if (S.multi.has(e.from) && S.multi.has(e.to)) editor.addConnection(map[e.from], map[e.to], 'output_1', `input_${e.port + 1}`);
  for (const e of chk.inEdges) editor.addConnection(inId, map[e.to], 'output_1', `input_${e.port + 1}`);
  editor.addConnection(map[chk.exit], outId, 'output_1', 'input_1');
  editor.changeModule('Home');
  for (const id of sel) editor.removeNodeId(`node-${id}`);
  const mid = addBlock('Module', { ref: name, repeat: 1 }, (minX + maxX) / 2, Math.min(...ys));
  if (chk.src !== undefined) editor.addConnection(chk.src, mid, 'output_1', 'input_1');
  for (const e of chk.outEdges) editor.addConnection(mid, e.to, 'output_1', `input_${e.port + 1}`);
  S.loading = false;
  clearMulti();
  flashMsg(`已組成模組「${name}」。點它可以設定重複次數,或按 ✎ 進入編輯。`);
  fitView(); refresh(); selectNode(String(mid));
};

function ungroup(m) {
  const raw = readAll(); const node = raw.nodes[m];
  const def = raw.modules[node.params.ref]; if (!def) return;
  const R = node.params.repeat;
  const inner = Object.values(def.nodes).filter((n) => n.type !== 'ModuleIn' && n.type !== 'ModuleOut');
  const inId = Object.keys(def.nodes).find((k) => def.nodes[k].type === 'ModuleIn');
  const outId = Object.keys(def.nodes).find((k) => def.nodes[k].type === 'ModuleOut');
  const minX = Math.min(...inner.map((n) => n.x)), minY = Math.min(...inner.map((n) => n.y));
  const w = Math.max(...inner.map((n) => n.x)) - minX + 180;
  const src = raw.edges.find((e) => e.to === m)?.from;
  const targets = raw.edges.filter((e) => e.from === m);
  S.loading = true;
  let prev = src;
  for (let r = 0; r < R; r++) {
    const map = {};
    for (const n of inner) map[n.id] = String(addBlock(n.type, n.params, node.x + n.x - minX + r * w, node.y + n.y - minY, n));
    let exit;
    for (const e of def.edges) {
      if (e.from === inId && e.to === outId) exit = prev;
      else if (e.from === inId) { if (prev !== undefined) editor.addConnection(prev, map[e.to], 'output_1', `input_${e.port + 1}`); }
      else if (e.to === outId) exit = map[e.from];
      else editor.addConnection(map[e.from], map[e.to], 'output_1', `input_${e.port + 1}`);
    }
    prev = exit;
  }
  if (prev !== undefined) for (const e of targets) editor.addConnection(prev, e.to, 'output_1', `input_${e.port + 1}`);
  editor.removeNodeId(`node-${m}`);
  S.loading = false; S.sel = null;
  refresh();
}

// ---------- 編輯器事件 ----------
let refreshTimer = null;
function schedule(ms = 250) { if (S.loading) return; clearTimeout(refreshTimer); refreshTimer = setTimeout(refresh, ms); }
editor.on('nodeCreated', () => schedule());
editor.on('nodeRemoved', (id) => { S.multi.delete(String(id)); if (S.sel && S.sel.node === String(id)) S.sel = null; schedule(); });
editor.on('connectionRemoved', () => schedule());
editor.on('nodeMoved', () => save());
editor.on('nodeSelected', (id) => { if (!S.loading) selectNode(String(id)); });
editor.on('connectionCreated', (info) => {
  if (S.loading) return;
  // 一個輸入只能接一條線:保留最新的
  const node = editor.getNodeFromId(info.input_id);
  const conns = node.inputs[info.input_class].connections;
  for (const c of conns.slice()) {
    if (!(String(c.node) === String(info.output_id) && c.input === info.output_class)) {
      editor.removeSingleConnection(c.node, info.input_id, c.input, info.input_class);
    }
  }
  schedule();
});

// ---------- 分析、建模、計算 ----------
function refresh() {
  if (S.training) { S.pendingRefresh = true; setStatus('訓練中;架構的修改會在訓練結束後套用。'); return; }
  S.raw = readAll();
  S.fl = flatten(S.raw);
  S.graph = S.fl.flat;
  S.an = analyze(S.graph);
  updateLabels();
  const gm = $('#global-msg');
  gm.hidden = !S.an.global || view() !== 'Home'; gm.innerHTML = S.an.global ? `${S.an.global}${whyBtn(S.an.globalCode)}` : '';
  try {
    if (S.an.order.length) rt.build(S.graph, S.an, S.fl); else { rt.dispose(); rt.history = []; rt.sig = null; }
  } catch (e) {
    console.error(e);
    gm.hidden = false; gm.textContent = `建立模型時出錯:${e.message}`;
  }
  S.viewEpoch = 0; S.batchPts = [];
  // 架構和訓練紀錄相同(例如改回原樣)時,自動套用
  if (S.record && S.record.sig === rt.sig) applyRecord();
  // 任務的圖片尺寸或通道變了:依手寫板上的畫面重新取樣
  const [H, W, C] = inShape();
  if (S.probe.length !== H * W * C) padToProbe();
  setClassNames(classNames());
  renderSamples();
  S.cur = Math.min(S.cur, Math.max(0, S.an.order.length - 1));
  if (S.sel && S.sel.flat && S.an.order.includes(S.sel.flat)) S.cur = S.an.order.indexOf(S.sel.flat);
  compute();
  buildPalette();
  renderAll();
  renderTrain();
  save();
}

// 畫布上每塊積木的形狀文字與錯誤標示
function updateLabels() {
  const an = S.an, v = view();
  const data = S.raw.nodes && v === 'Home' ? S.raw.nodes : (S.raw.modules[v] || { nodes: {} }).nodes;
  const m = v === 'Home' ? null : firstInst(v);
  for (const [id, node] of Object.entries(data)) {
    const elx = document.getElementById(`node-${id}`);
    if (!elx) continue;
    const s = elx.querySelector('.nb-s');
    let shape = null, error = null, grey = false, text = '';
    if (node.type === 'Module') {
      const st = moduleStatus(id, S.fl, an); shape = st.shape; error = st.error;
    } else if (v === 'Home') {
      shape = an.shapes[id]; error = an.errors[id]; grey = an.unreachable.has(id) || an.blocked.has(id);
      if (!shape && an.unreachable.has(id)) text = '未連到輸入';
    } else if (!m) {
      text = '主畫布還沒用到這個模組';
    } else if (node.type === 'ModuleIn') {
      shape = an.shapes[S.fl.inst[m].entry];
    } else if (node.type === 'ModuleOut') {
      shape = an.shapes[S.fl.inst[m].exits[0]];
    } else {
      const f = `${m}~0~${id}`; shape = an.shapes[f]; error = an.errors[f]; grey = an.unreachable.has(f) || an.blocked.has(f);
    }
    if (node.type !== 'Module' && BLOCKS[node.type].summary) elx.querySelector('.nb-p').textContent = BLOCKS[node.type].summary(node.params);
    elx.classList.toggle('err', !!error);
    elx.classList.toggle('grey', grey);
    elx.title = error || '';
    s.textContent = error ? '⚠ 接不起來' : shape ? `→ ${fmtShape(shape)}` : text;
  }
}

function compute() { S.acts = S.an && S.an.inputId ? rt.compute(S.probe, S.viewEpoch) : {}; }
function curId() { return S.an ? S.an.order[S.cur] : null; }

function renderAll() {
  renderStripUI();
  renderDetailUI();
  renderInspector();
  renderCode();
  highlightNode();
  $('#p-pos').textContent = S.an && S.an.order.length ? `第 ${S.cur + 1} / ${S.an.order.length} 層` : '';
  renderEpochBox();
}

// 上方的 epoch 滑桿:有訓練紀錄才出現
function renderEpochBox() {
  const has = rt.history && rt.history.length > 1;
  $('#epoch-none').hidden = has;
  $('#epoch-has').hidden = !has;
  if (!has) return;
  const sl = $('#epoch-slider');
  sl.max = rt.latest; sl.value = S.viewEpoch; sl.disabled = S.training;
  $('#epoch-val').textContent = S.viewEpoch;
  $('#epoch-max').textContent = rt.latest;
  const src = S.training ? '訓練中' : S.record && S.record.sig === rt.sig ? SOURCE_LABEL[S.record.source] || '訓練紀錄' : '訓練紀錄';
  $('#rec-tag').textContent = src;
}
$('#go-train').onclick = () => document.querySelector('#mode-tabs [data-mode=train]').click();

// ---------- 訓練紀錄 ----------
// 把 S.record 放進 runtime(rt 已經依照同一個架構建好)
function applyRecord() {
  const r = S.record;
  rt.history = r.hist.map((h) => ({ ...h }));
  rt.filterNames = r.teach ? { ...r.teach } : {};
  rt.loadWeights(rt.history[rt.latest].weights);
  S.viewEpoch = rt.latest;
}
function recordSummary(r) {
  const last = r.hist[r.hist.length - 1];
  const n = r.meta.dataset && r.meta.dataset.train;
  const acc = last && last.valAcc != null ? `,最後驗證準確率 ${(last.valAcc * 100).toFixed(1)}%` : '';
  const be = r.meta.baseEpochs, from = r.meta.basedOn && be ? `(前 ${be} 個接續自${SOURCE_LABEL[r.meta.basedOn] || '之前的紀錄'})` : '';
  return `${SOURCE_LABEL[r.source] || '訓練紀錄'}:${r.hist.length - 1} 個 epoch${from}${n ? `、${from ? '這次' : ''}訓練 ${n.toLocaleString()} 張` : ''}${acc}`;
}
// 讀入一份紀錄檔。withGraph:先把畫布換成紀錄裡的架構
function useRecordFile(rec, { source, withGraph }) {
  if (!rec || rec.kind !== 'training-record') throw new Error('這不是訓練紀錄檔。');
  if (withGraph) {
    if (!rec.graph || !validFile(rec.graph)) throw new Error('紀錄裡沒有可用的架構。');
    S.record = null; S.exampleKey = null;
    loadGraph(rec.graph);
  }
  if (!rt.canon || !rt.canon.length) throw new Error('目前的架構沒有可以載入權重的積木。');
  const dec = decodeRecord(rec, rt);
  if (dec.error) throw new Error(dec.error);
  const samples = decodeSamples(rec.samples);
  S.record = {
    sig: rt.sig, source: source || rec.source || 'file', meta: { hp: rec.hp, dataset: rec.dataset, created: rec.created }, hist: dec.hist,
    teach: rec.format === 'tfjs' ? dec.teach : null,
    task: rec.task || null, samples, samplesRaw: rec.samples || null,
  };
  if (rec.format !== 'tfjs') rt.filterNames = {}; // 權重來自 PyTorch,教學濾鏡的名稱不適用
  applyRecord();
  const check = runCheck(rec, rt, samples);
  S.batchPts = [];
  setClassNames(classNames());
  // 有展示樣本時,輸入圖換成第一張(使用者自己的資料)
  if (samples && samples.shape.join() === inShape().join()) { S.userProbe = true; S.probe = Float32Array.from(samples.images.subarray(0, samples.per)); setProbeFromSample(S.probe, samples.labels[0]); }
  renderSamples();
  compute(); renderAll(); renderTrain();
  return check;
}
const EXAMPLES = new Set(['lenet', 'vgg', 'resnet', 'vit']); // U-Net 不是分類模型,沒有範例結果
async function loadExample(key) {
  if (!EXAMPLES.has(key)) return;
  S.exampleKey = key;
  try {
    const res = await fetch(`examples/${key}.json`, { cache: 'no-store' });
    if (!res.ok) return;
    const rec = await res.json();
    if (rec.sig !== rt.sig) return; // 架構已經被改過
    useRecordFile(rec, { source: 'example', withGraph: false });
    setStatus(`已載入範例結果。拖動上方的 epoch 滑桿,看模型怎麼一步步學會。`);
    save();
  } catch (e) { console.warn('範例結果載入失敗', e); }
}

// 記住最後一份自己的訓練紀錄(Colab 匯入、快速試跑),重新整理後自動載回。
// 紀錄可能有好幾 MB,localStorage 放不下,所以存在 IndexedDB
const REC_DB = 'dlArchToy', REC_STORE = 'records', REC_KEY = 'last';
function recDB() {
  return new Promise((ok, bad) => {
    const r = indexedDB.open(REC_DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(REC_STORE);
    r.onsuccess = () => ok(r.result);
    r.onerror = () => bad(r.error);
  });
}
async function recDo(mode, fn) {
  const db = await recDB();
  try {
    return await new Promise((ok, bad) => {
      const tx = db.transaction(REC_STORE, mode), req = fn(tx.objectStore(REC_STORE));
      tx.oncomplete = () => ok(req && req.result);
      tx.onerror = () => bad(tx.error);
    });
  } finally { db.close(); }
}
const rememberRecord = (rec) => { S.lastRec = rec; return recDo('readwrite', (s) => s.put(JSON.stringify(rec), REC_KEY)).catch((e) => console.warn('無法記住訓練紀錄', e)); };
const forgetRecord = () => { S.lastRec = null; return recDo('readwrite', (s) => s.delete(REC_KEY)).catch(() => {}); };
// 記住的紀錄和目前畫布對不上時(換了範本、改了積木),提供按鈕載回,連同當時的架構
function renderRecLast() {
  const r = S.lastRec;
  const show = !!(r && r.sig !== rt.sig && !S.training);
  $('#rec-last').hidden = !show;
  if (!show) return;
  const n = (r.epochs || []).length - 1, last = (r.epochs || [])[n] || {};
  const t = r.task;
  const what = t ? `${t.dataset === 'custom' ? '自己的資料' : DATASETS[t.dataset] ? DATASETS[t.dataset].short : t.dataset}${Array.isArray(t.classes) ? `(${t.classes.slice(0, 4).join('、')}${t.classes.length > 4 ? '…' : ''})` : ''}・` : '';
  $('#rec-last-text').textContent = `上次的訓練紀錄:${what}${SOURCE_LABEL[r.source] || '訓練紀錄'} ${n} 個 epoch${last.valAcc != null ? `,驗證準確率 ${(last.valAcc * 100).toFixed(1)}%` : ''}。它的架構和目前畫布上的不同;載回會把畫布換成當時的架構。`;
}
$('#btn-rec-last').onclick = () => {
  if (!S.lastRec) return;
  if (S.training || S.live) return setStatus('正在訓練,等訓練結束再載回紀錄。');
  try {
    const check = useRecordFile(S.lastRec, { source: S.lastRec.source || 'file', withGraph: true });
    $('#train-status').innerHTML = `已載回上次的訓練紀錄。${recordSummary(S.record)}。${checkHTML(check)}`;
  } catch (e) { setStatus(`載回失敗:${e.message}`); }
  renderRecLast();
};
async function recallRecord() {
  try { const s = await recDo('readonly', (st) => st.get(REC_KEY)); return s ? JSON.parse(s) : null; } catch (_) { return null; }
}

function groupTag(id) {
  const o = S.fl.owner[id]; if (!o) return '';
  const R = S.fl.inst[o.inst].R;
  return `📦 ${o.module}${R > 1 ? ` 第 ${o.rep + 1} 份` : ''}`;
}
function renderStripUI() {
  if (!S.an) return;
  const items = S.an.order.map((id) => ({ label: BLOCKS[S.graph.nodes[id].type].label.split(' ')[0], shape: S.an.shapes[id], group: groupTag(id) }));
  renderStrip($('#strip'), items, S.cur, (i) => { stopPlay(); S.cur = i; S.sel = { flat: curId() }; onCurChange(); });
}

function highlightNode() {
  document.querySelectorAll('.drawflow-node.cur').forEach((e) => e.classList.remove('cur'));
  const id = curId(); if (!id) return;
  const o = S.fl.owner[id];
  let target = null;
  if (view() === 'Home') target = o ? o.inst : id;
  else if (o && o.module === view()) target = o.inner;
  if (target) document.getElementById(`node-${target}`)?.classList.add('cur');
}

function onCurChange() {
  renderStripUI(); renderDetailUI(); renderInspector(); highlightCode(); highlightNode();
  $('#p-pos').textContent = `第 ${S.cur + 1} / ${S.an.order.length} 層`;
}

// 編輯器裡點到某塊積木
function selectNode(id) {
  if (!S.raw) return;
  const v = view();
  const node = v === 'Home' ? S.raw.nodes[id] : S.raw.modules[v]?.nodes[id];
  if (!node) { S.sel = { module: v, node: id }; renderInspector(); return; }
  if (node.type === 'Module') {
    S.sel = { module: 'Home', node: id, inst: true };
    const first = S.an.order.findIndex((f) => S.fl.owner[f] && S.fl.owner[f].inst === id);
    if (first >= 0) S.cur = first;
  } else {
    const m = v === 'Home' ? null : firstInst(v);
    const flat = v === 'Home' ? id : m ? `${m}~0~${id}` : null;
    S.sel = { module: v, node: id, flat };
    if (flat && S.an.order.includes(flat)) S.cur = S.an.order.indexOf(flat);
  }
  onCurChange();
}

// ---------- 右側說明與參數 ----------
let wikiLevel = 'basic';
function inspectorTarget() {
  if (S.sel && S.sel.node) return S.sel;
  const id = S.sel?.flat || curId(); if (!id) return null;
  const o = S.fl.owner[id];
  return o ? { module: o.module, node: o.inner, flat: id } : { module: 'Home', node: id, flat: id };
}
function nodeAt(module, id) { return module === 'Home' ? S.raw.nodes[id] : S.raw.modules[module]?.nodes[id]; }

function renderInspector() {
  const box = $('#inspector-body');
  const t = S.raw && inspectorTarget();
  const node = t && nodeAt(t.module, t.node);
  if (!node) { box.innerHTML = '<div class="muted">點一塊積木,這裡會顯示它的講解和參數。</div>'; return; }
  if (node.type === 'Module') return renderModuleInspector(box, t.node, node);
  const d = BLOCKS[node.type], an = S.an, f = t.flat;
  box.innerHTML = '';
  const ins = f ? (an.parents[f] || []).filter(Boolean).map((p) => an.shapes[p] ? fmtShape(an.shapes[p]) : '?') : [];
  const where = t.module !== 'Home' ? `<div class="small" style="color:#7c3aed">在模組 📦 ${t.module} 裡${f && S.fl.owner[f] && S.fl.inst[S.fl.owner[f].inst].R > 1 ? `(第 ${S.fl.owner[f].rep + 1} 份)` : ''}。改參數會套用到這個模組的每一份。</div>` : '';
  box.insertAdjacentHTML('beforeend', `<h3>${d.label}</h3>${where}<div class="io">${d.cat}${ins.length ? `・輸入 ${ins.join('、')}` : ''}${f && an.shapes[f] ? `・輸出 <b>${fmtShape(an.shapes[f])}</b>` : ''}</div>`);
  if (node.note) box.insertAdjacentHTML('beforeend', `<div class="ai-note"><b>💬 AI 的說明</b>${esc(node.note)}<div class="small muted">這是 AI 寫的,不一定對;請對照網站算出的實際形狀。</div></div>`);
  if (f && an.shapes[f]) {
    const ask = document.createElement('button'); ask.className = 'ai-ask'; ask.textContent = '💬 問 AI 這一層';
    ask.title = '把這一層的實際形狀、參數和數值整理成提問,複製到你自己的 AI';
    ask.onclick = () => openAI('ask', f);
    box.appendChild(ask);
  }
  if (f && an.errors[f]) box.insertAdjacentHTML('beforeend', `<div class="err">⚠ ${an.errors[f]}${whyBtn(an.codes[f])}</div>`);
  if (f && an.unreachable.has(f)) box.insertAdjacentHTML('beforeend', '<div class="note">這塊還沒有從「圖片輸入」連過來,所以不會被計算。</div>');
  if (d.note) box.insertAdjacentHTML('beforeend', `<div class="note">${d.note}</div>`);
  box.appendChild(wikiBox(d, node.type, f && an.shapes[f] ? liveCode(node, f) : ''));

  const mk = (p) => {
    const lab = document.createElement('label');
    lab.append(p.label);
    let inp;
    if (p.type === 'select') {
      inp = document.createElement('select');
      for (const o of p.options) { const op = document.createElement('option'); op.value = o; op.textContent = p.labels ? p.labels[o] : o; inp.appendChild(op); }
    } else { inp = document.createElement('input'); inp.type = 'number'; inp.min = p.min; inp.max = p.max; }
    inp.value = node.params[p.key];
    inp.onchange = () => {
      let v = inp.value;
      if (typeof p.default === 'number') { v = Number(v); if (p.min !== undefined) v = Math.max(p.min, Math.min(p.max, Math.round(v))); }
      // 從編輯器讀最新的參數:連續改兩欄時,面板還沒重畫,node.params 是舊的
      const now = (t.module === view() ? editor.getNodeFromId(t.node)?.data : editor.drawflow.drawflow[t.module]?.data[t.node]?.data)?.params;
      setNodeData(t.module, t.node, { type: node.type, params: { ...(now || node.params), [p.key]: v } });
      schedule(350);
    };
    lab.appendChild(inp);
    return lab;
  };
  const basic = d.params.filter((p) => !p.advanced), adv = d.params.filter((p) => p.advanced);
  if (basic.length || adv.length) box.insertAdjacentHTML('beforeend', '<div class="panel-title" style="margin-top:10px">參數</div>');
  basic.forEach((p) => box.appendChild(mk(p)));
  if (adv.length) {
    const det = document.createElement('details'); det.innerHTML = '<summary>進階</summary>';
    adv.forEach((p) => det.appendChild(mk(p)));
    box.appendChild(det);
  }
  if (t.module === view()) {
    const del = document.createElement('button'); del.textContent = '刪除這塊積木'; del.style.marginTop = '12px';
    del.onclick = () => editor.removeNodeId(`node-${t.node}`);
    box.appendChild(del);
  } else if (t.module !== 'Home') {
    const go = document.createElement('button'); go.textContent = `✎ 進入模組 ${t.module} 編輯`; go.style.marginTop = '12px';
    go.onclick = () => enterModule(t.module);
    box.appendChild(go);
  }
}

// 這塊積木現在對應的 PyTorch 程式碼(依目前的參數和輸入形狀,由網站產生)
function liveCode(node, f) {
  const an = S.an;
  const ins = (an.parents[f] || []).filter(Boolean).map((p) => an.shapes[p]);
  const out = an.shapes[f];
  if (node.type === 'ImageInput') return `# x 的形狀 ${tshape(out)}(批次, 通道, 高, 寬)`;
  if (ins.some((s) => !s)) return '';
  const expr = node.type === 'Add' ? 'h1 + h2' : node.type === 'Concat' ? `torch.cat([h1, h2], dim=${out.length === 3 ? 1 : out.length})` : node.type === 'TakeCLS' ? 'h[:, 0]' : initExpr(node.type, node.params, ins, out);
  if (!expr) return '';
  return `${expr}\n# ${ins.map(tshape).join(' 和 ')} → ${tshape(out)}`;
}
const whyBtn = (code) => (code && wikiPage(`error:${code}`) ? ` <button class="link why" data-card data-err="${code}">為什麼?怎麼修?</button>` : '');
document.addEventListener('click', (e) => {
  const b = e.target.closest('button.why');
  if (b) openCard(b, `error:${b.dataset.err}`);
});

// 講解:有人工檢查通過的 LLM Wiki 頁就用它,沒有就顯示草稿
const BASIC_SECS = ['它在做什麼', '參數改了會怎樣'], ADV_SECS = ['形狀怎麼變', '在 PyTorch 裡', '常見用法'];
function wikiBox(d, type, live = '') {
  const wrap = document.createElement('div');
  const seg = document.createElement('div'); seg.className = 'seg';
  for (const [k, lab] of [['basic', '基礎'], ['adv', '進階']]) {
    const b = document.createElement('button'); b.textContent = lab; b.classList.toggle('on', wikiLevel === k);
    b.onclick = () => { wikiLevel = k; renderInspector(); };
    seg.appendChild(b);
  }
  wrap.appendChild(seg);
  const page = type && wikiPage(`block:${type}`);
  const code = live ? `<div class="live-cap">這一塊現在的 PyTorch 程式碼(依目前的參數)</div><div class="live-code">${live.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</div>` : '';
  let html;
  if (page) {
    const s = sections(page.md);
    const sec = (h) => (s[h] ? `<h4>${h}</h4>${mdToHtml(s[h])}` : '');
    html = wikiLevel === 'basic'
      ? `${s['一句話'] ? `<p class="lead">${inline(s['一句話'])}</p>` : ''}${BASIC_SECS.map(sec).join('')}`
      : `${sec('形狀怎麼變')}${code}${sec('在 PyTorch 裡')}${sec('常見用法')}`;
    html += `<div class="wiki-tag">${sourceTag(page)}・<a href="wiki.html#${encodeURIComponent(`block:${type}`)}" target="_blank">在百科打開</a></div>`;
  } else {
    html = `${d.wiki[wikiLevel]}${wikiLevel === 'adv' ? code : ''}<div class="wiki-tag">講解草稿:LLM Wiki 的這一頁還沒產生或還沒通過人工檢查</div>`;
  }
  wrap.insertAdjacentHTML('beforeend', `<div class="wiki">${html}</div>`);
  return wrap;
}

// 範本導覽
function updateGuide() {
  const b = $('#btn-guide');
  const ok = S.tplKey && wikiPage(`template:${S.tplKey}`);
  b.hidden = !ok;
  if (ok) b.textContent = `範本導覽:${TEMPLATE_LABELS[S.tplKey]}`;
}
$('#btn-guide').onclick = (e) => openCard(e.currentTarget, `template:${S.tplKey}`);

function renderModuleInspector(box, id, node) {
  const st = moduleStatus(id, S.fl, S.an);
  const def = S.raw.modules[node.params.ref];
  box.innerHTML = `<h3>📦 模組 ${escH(node.params.ref)}</h3><div class="io">自訂模組${st.shape ? `・輸出 <b>${fmtShape(st.shape)}</b>` : ''}</div>`;
  if (st.error) box.insertAdjacentHTML('beforeend', `<div class="err">⚠ ${st.error}${whyBtn(st.code)}</div>`);
  box.appendChild(wikiBox(BLOCKS.Module, 'Module'));
  const lab = document.createElement('label'); lab.append('重複次數');
  const inp = document.createElement('input'); inp.type = 'number'; inp.min = 1; inp.max = 12; inp.value = node.params.repeat;
  inp.onchange = () => {
    const v = Math.max(1, Math.min(12, Math.round(Number(inp.value) || 1)));
    setNodeData('Home', id, { type: 'Module', params: { ...node.params, repeat: v } });
    schedule(200);
  };
  lab.appendChild(inp);
  box.insertAdjacentHTML('beforeend', '<div class="panel-title" style="margin-top:10px">參數</div>');
  box.appendChild(lab);
  if (def) {
    const inner = Object.values(def.nodes).filter((n) => n.type !== 'ModuleIn' && n.type !== 'ModuleOut');
    box.insertAdjacentHTML('beforeend', `<div class="small muted" style="margin-top:8px">裡面有 ${inner.length} 塊積木:</div><ul class="mod-list">${inner.map((n) => `<li>${BLOCKS[n.type].label}</li>`).join('')}</ul>`);
  }
  const row = document.createElement('div'); row.className = 'row';
  const b1 = document.createElement('button'); b1.textContent = '✎ 進入編輯'; b1.onclick = () => enterModule(node.params.ref);
  const b2 = document.createElement('button'); b2.textContent = '解散模組'; b2.title = '把模組裡的積木放回主畫布(重複幾次就放幾份)'; b2.onclick = () => ungroup(id);
  const b3 = document.createElement('button'); b3.textContent = '刪除'; b3.onclick = () => editor.removeNodeId(`node-${id}`);
  row.append(b1, b2, b3); box.appendChild(row);
}

// ---------- ① 資料流 ----------
const anim = new OpAnimator($('#op-canvas'), $('#op-info'));
anim.onEnd = () => { $('#op-play').textContent = '⏵ 播放'; };

function renderDetailUI() {
  const id = curId();
  const det = $('#detail');
  if (!id) { det.innerHTML = '<div class="muted">畫布上還沒有可以計算的積木。</div>'; return; }
  const node = S.graph.nodes[id];
  renderDetail(det, { node, act: S.acts[id], extra: lossExtra(id) });
  const tag = groupTag(id);
  if (tag) det.querySelector('.detail-head')?.insertAdjacentHTML('beforeend', ` <span class="strip-group">${tag}</span>`);
  const kind = BLOCKS[node.type].anim;
  $('#tab-op').disabled = !kind || !S.acts[id];
  $('#tab-op').title = kind ? '' : '這種積木沒有運算過程動畫(目前有:Conv2d、MaxPool、Patchify、多頭自注意力)';
  if (!kind && S.sub === 'op') setSub('result');
  if (S.sub === 'op') setupAnim();
}

function setupAnim() {
  const id = curId(); if (!id) return;
  const node = S.graph.nodes[id], kind = BLOCKS[node.type].anim, act = S.acts[id];
  if (!kind || !act) return;
  anim.pause(); $('#op-play').textContent = '⏵ 播放';
  const parent = S.an.parents[id][0];
  const ctx = { inp: S.acts[parent], out: act, params: node.params, kernel: act.kernel, filterNames: act.filterNames, attn: act.attn };
  const sel = $('#op-sel'); sel.innerHTML = '';
  let n = 0, label = '通道';
  if (kind === 'conv') { n = act.shape[2]; label = '卷積核'; }
  if (kind === 'pool') { n = act.shape[2]; label = '通道'; }
  if (kind === 'attn') {
    n = act.attn.heads; label = '頭';
    let p = parent, guard = 0;
    while (p && S.graph.nodes[p].type !== 'Patchify' && guard++ < 200) p = S.an.parents[p][0];
    if (p && S.graph.nodes[p].type === 'Patchify') {
      const img = S.acts[S.an.inputId], g = img.shape[0] / S.graph.nodes[p].params.patch;
      const N = act.shape[0];
      if (N - g * g >= 0) ctx.patchInfo = { g, offset: N - g * g, image: img };
    }
  }
  $('#op-sel-wrap').hidden = !n;
  $('#op-sel-label').textContent = label;
  for (let i = 0; i < n; i++) {
    const o = document.createElement('option'); o.value = i;
    o.textContent = `${label} ${i + 1}${kind === 'conv' && act.filterNames && act.filterNames[i] ? `(${act.filterNames[i]})` : ''}`;
    sel.appendChild(o);
  }
  anim.opts = { channel: 0, head: 0 };
  anim.setup(kind, ctx);
}
$('#op-play').onclick = () => { $('#op-play').textContent = anim.toggle() ? '⏸ 暫停' : '⏵ 播放'; };
$('#op-step').onclick = () => anim.stepBy(1);
$('#op-back').onclick = () => anim.stepBy(-1);
$('#op-end').onclick = () => anim.toEnd();
$('#op-speed').onchange = (e) => { anim.speed = Number(e.target.value); };
$('#op-sel').onchange = (e) => { const v = Number(e.target.value); anim.setOpt(anim.kind === 'attn' ? 'head' : 'channel', v); };

function setSub(sub) {
  S.sub = sub;
  document.querySelectorAll('#flow-tabs button').forEach((b) => b.classList.toggle('on', b.dataset.sub === sub));
  $('#detail').hidden = sub !== 'result';
  $('#op').hidden = sub !== 'op';
  if (sub === 'op') setupAnim(); else anim.pause();
}
document.querySelectorAll('#flow-tabs button').forEach((b) => (b.onclick = () => setSub(b.dataset.sub)));

// 逐層播放
function stopPlay() { clearInterval(S.playTimer); S.playTimer = null; $('#p-play').textContent = '⏵ 播放'; }
$('#p-play').onclick = () => {
  if (S.playTimer) return stopPlay();
  if (!S.an || !S.an.order.length) return;
  if (S.cur >= S.an.order.length - 1) S.cur = 0;
  S.sel = null; onCurChange();
  $('#p-play').textContent = '⏸ 暫停';
  S.playTimer = setInterval(() => {
    if (S.cur >= S.an.order.length - 1) return stopPlay();
    S.cur++; S.sel = null; onCurChange();
  }, 1100);
};
const go = (i) => { stopPlay(); if (!S.an) return; S.cur = Math.max(0, Math.min(S.an.order.length - 1, i)); S.sel = null; onCurChange(); };
$('#p-first').onclick = () => go(0);
$('#p-prev').onclick = () => go(S.cur - 1);
$('#p-next').onclick = () => go(S.cur + 1);

// 模式切換
document.querySelectorAll('#mode-tabs button').forEach((b) => (b.onclick = () => {
  S.mode = b.dataset.mode;
  document.querySelectorAll('#mode-tabs button').forEach((x) => x.classList.toggle('on', x === b));
  for (const m of ['flow', 'code', 'train']) $(`#mode-${m}`).hidden = m !== S.mode;
  if (S.mode === 'code') renderCode();
  if (S.mode === 'train') renderTrain();
}));

// ---------- 輸入圖片(手寫板) ----------
const pad = $('#pad'), pctx = pad.getContext('2d');
const inShape = () => (rt.inputShape || [28, 28, 1]);
const darkBg = () => !rt.task || rt.task.dataset === 'mnist' || rt.task.dataset === 'fashion'; // 黑底的資料集
function clearPad() { pctx.fillStyle = '#000'; pctx.fillRect(0, 0, pad.width, pad.height); }
// 手寫板上的畫面 → 模型的輸入(依任務的尺寸與通道)
function padToProbe() {
  const [H, W, C] = inShape();
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const x = c.getContext('2d'); x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
  x.drawImage(pad, 0, 0, W, H);
  const d = x.getImageData(0, 0, W, H).data;
  if (S.probe.length !== H * W * C) S.probe = new Float32Array(H * W * C);
  for (let i = 0; i < H * W; i++) {
    if (C === 1) S.probe[i] = (d[i * 4] + d[i * 4 + 1] + d[i * 4 + 2]) / 765;
    else for (let k = 0; k < 3; k++) S.probe[i * 3 + k] = d[i * 4 + k] / 255;
  }
}
function defaultDigit() {
  clearPad();
  pctx.fillStyle = '#fff'; pctx.font = 'bold 104px Arial'; pctx.textAlign = 'center'; pctx.textBaseline = 'middle';
  pctx.fillText('7', 70, 76);
  padToProbe();
}
let drawing = false;
pad.onpointerdown = (e) => { drawing = true; S.userProbe = true; S.probeLabel = null; pad.setPointerCapture(e.pointerId); stroke(e); };
pad.onpointermove = (e) => drawing && stroke(e);
pad.onpointerup = () => { drawing = false; padToProbe(); probeChanged(); };
function stroke(e) {
  const r = pad.getBoundingClientRect();
  pctx.fillStyle = '#fff'; pctx.beginPath(); pctx.arc(e.clientX - r.left, e.clientY - r.top, 7, 0, 7); pctx.fill();
}
$('#pad-clear').onclick = () => { S.userProbe = true; S.probeLabel = null; clearPad(); padToProbe(); probeChanged(); };
$('#pad-upload').onchange = (e) => {
  const f = e.target.files[0]; if (!f) return;
  const img = new Image();
  img.onload = () => {
    clearPad();
    if (darkBg()) {
      // MNIST、Fashion-MNIST:整張放進來、轉灰階,亮底的照片反相成黑底
      const s = Math.min(pad.width / img.width, pad.height / img.height);
      pctx.drawImage(img, (pad.width - img.width * s) / 2, (pad.height - img.height * s) / 2, img.width * s, img.height * s);
      const d = pctx.getImageData(0, 0, pad.width, pad.height);
      let mean = 0;
      for (let i = 0; i < d.data.length; i += 4) { const g = (d.data[i] + d.data[i + 1] + d.data[i + 2]) / 3; d.data[i] = d.data[i + 1] = d.data[i + 2] = g; mean += g; }
      mean /= d.data.length / 4;
      if (mean > 127) for (let i = 0; i < d.data.length; i += 4) d.data[i] = d.data[i + 1] = d.data[i + 2] = 255 - d.data[i];
      pctx.putImageData(d, 0, 0);
    } else {
      // 其他資料:和 Colab 相同,從中間裁成正方形
      const s = Math.min(img.width, img.height);
      pctx.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, 0, 0, pad.width, pad.height);
    }
    S.userProbe = true; S.probeLabel = null;
    padToProbe(); probeChanged();
    URL.revokeObjectURL(img.src);
  };
  img.src = URL.createObjectURL(f);
  e.target.value = '';
};
let probeTimer = null;
function probeChanged() {
  clearTimeout(probeTimer);
  probeTimer = setTimeout(() => { if (!S.an) return; compute(); renderStripUI(); renderDetailUI(); renderTrainSide(); }, 120);
}
// 一張樣本圖(高×寬×通道,0~1)畫到 canvas
function drawSample(cv, arr, [H, W, C], size) {
  if (C === 3) drawRGB(cv, H, W, arr, size);
  else drawGrid(cv, H, W, (i, j) => arr[i * W + j], { min: 0, max: 1, size });
}
// Softmax 細節面板的 loss 說明:只在「任務類別數的分類出口」顯示
// 正確答案要屬於目前任務的類別表才算數;不知道就讓使用者自己選
const labelKey = () => JSON.stringify([rt.task ? rt.task.dataset : 'mnist', rt.task ? rt.task.classes : 10, classNames()]);
function isClassOut(id) {
  const a = S.acts[id], N = rt.task ? rt.task.classes : 10;
  return !!(S.an && S.an.sinks && S.an.sinks.length === 1 && S.an.sinks[0] === id && S.graph.nodes[id].type === 'Softmax' && a && a.shape.length === 1 && a.shape[0] === N);
}
function currentAnswer() {
  if (S.probeLabel == null) return null;
  if (S.probeKey === 'default7') return !rt.task || rt.task.dataset === 'mnist' ? S.probeLabel : null; // 開頁時畫的「7」只對 MNIST 有意義
  return S.probeKey === labelKey() ? S.probeLabel : null;
}
function lossExtra(id) {
  if (!isClassOut(id)) return {};
  return { answer: currentAnswer(), onAnswer: (i) => { S.probeLabel = i; S.probeKey = i == null ? null : labelKey(); S.userProbe = true; } };
}
function setProbeFromSample(arr, label = null) {
  S.probeLabel = label; S.probeKey = label == null ? null : labelKey();
  const shp = inShape();
  S.probe = Float32Array.from(arr);
  const c = document.createElement('canvas');
  drawSample(c, arr, shp, [shp[1], shp[0]]);
  clearPad(); pctx.imageSmoothingEnabled = false; pctx.drawImage(c, 0, 0, pad.width, pad.height);
  probeChanged();
}

async function ensureMNIST() {
  if (S.mnist) return S.mnist;
  setStatus('正在下載 MNIST(約 10 MB),第一次需要一點時間…');
  $('#load-samples').disabled = true;
  try {
    S.mnist = await loadMNIST(10000, 1000);
    renderSamples();
    setStatus('MNIST 已載入。');
    return S.mnist;
  } catch (e) {
    setStatus(`MNIST 下載失敗:${e.message}。請確認網路連線。`);
    $('#load-samples').disabled = false;
    throw e;
  }
}
// 範例圖:有訓練紀錄的展示樣本就用它;MNIST 任務可以下載 MNIST;其他任務請使用者上傳
function activeSamples() {
  const s = S.record && S.record.sig === rt.sig && S.record.samples;
  return s && s.shape.join() === inShape().join() ? s : null;
}
function renderSamples() {
  const box = $('#samples'); box.innerHTML = '';
  const smp = activeSamples();
  $('#load-samples').hidden = !!smp || !isDefaultTask(rt.task || {}) || !!S.mnist;
  if (smp) {
    const names = classNames();
    const preds = samplePreds();
    box.insertAdjacentHTML('beforeend', `<div class="muted small samples-note">你的資料裡的展示樣本(每類 ${Math.ceil(smp.n / names.length)} 張)。${preds ? '紅框 = 這個 epoch 的模型分錯。' : ''}</div>`);
    for (let i = 0; i < smp.n; i++) {
      const arr = smp.images.subarray(i * smp.per, (i + 1) * smp.per);
      const c = document.createElement('canvas');
      drawSample(c, arr, smp.shape, [28, 28]);
      const lab = names[smp.labels[i]] ?? smp.labels[i];
      const wrong = preds && preds[i] !== smp.labels[i];
      c.title = `答案:${lab}${preds ? `・模型猜:${names[preds[i]] ?? preds[i]}` : ''}`;
      if (wrong) c.classList.add('wrong');
      c.onclick = () => { S.userProbe = true; setProbeFromSample(arr, smp.labels[i]); };
      box.appendChild(c);
    }
    return;
  }
  if (!isDefaultTask(rt.task || {})) {
    box.innerHTML = '<div class="muted small">這個任務沒有內建的範例圖。可以按「上傳」放一張你的圖片;在 Colab 訓練完匯入紀錄後,這裡會出現你資料裡的展示樣本。</div>';
    return;
  }
  if (!S.mnist) return;
  const seen = new Set();
  for (let i = 0; i < S.mnist.nVal && seen.size < 10; i++) {
    const lab = S.mnist.label(i); if (seen.has(lab)) continue; seen.add(lab);
    const arr = S.mnist.sample(i);
    const c = document.createElement('canvas'); c.width = 28; c.height = 28; c.title = `數字 ${lab}`;
    drawGrid(c, 28, 28, (r, k) => arr[r * 28 + k], { min: 0, max: 1 });
    c.onclick = () => { S.userProbe = true; setProbeFromSample(arr, lab); };
    box.appendChild(c);
    // 使用者還沒自己寫字時,換成真正的 MNIST「7」,比電腦字型更像訓練資料
    if (lab === 7 && !S.userProbe && !S.autoSeven) { S.autoSeven = true; setProbeFromSample(arr, 7); }
  }
}
// 展示樣本在目前 epoch 的預測(每次換 epoch 重算)
let predCache = { key: null, preds: null };
function samplePreds() {
  const smp = activeSamples();
  if (!smp || !rt.trainModel || rt.history.length <= 1) return null;
  const key = `${rt.sig}|${S.viewEpoch}|${rt.history.length}`;
  if (predCache.key !== key) {
    const p = rt.predictBatch(smp.images, smp.n, S.viewEpoch);
    predCache = { key, preds: p && p.map((r) => r.indexOf(Math.max(...r))) };
  }
  return predCache.preds;
}
function classNames() {
  const t = S.record && S.record.sig === rt.sig && S.record.task;
  const names = (t && Array.isArray(t.classes) && t.classes) || (rt.task ? rt.task.names : null) || [];
  // 類別名稱可能來自別人分享的紀錄:拿掉會被當成 HTML 的字元
  return names.map((n) => String(n).replace(/[<>&"'`]/g, ''));
}
$('#load-samples').onclick = () => ensureMNIST().catch(() => {});

// ---------- ② 程式碼 ----------
let codeMap = {};
function hp() {
  return {
    epochs: Math.max(1, Math.min(50, Math.round(Number($('#hp-epochs').value)) || 5)), lr: Number($('#hp-lr').value), batchSize: Number($('#hp-batch').value),
    optimizer: $('#hp-opt').value, trainSize: Number($('#hp-size').value), task: rt.task,
  };
}
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
function colorize(line) {
  const i = line.indexOf('#');
  const [code, cm] = i >= 0 && !line.slice(0, i).includes("'") ? [line.slice(0, i), line.slice(i)] : [line, ''];
  const c = esc(code).replace(/\b(import|from|class|def|return|for|in|super|self)\b/g, '<span class="kw">$1</span>');
  return c + (cm ? `<span class="cm">${esc(cm)}</span>` : '');
}
const genCode = () => generate(S.graph, S.an, rt.trainModel ? hp() : null, S.fl);
function renderCode() {
  if (!S.an || !S.an.order.length) { $('#code').textContent = '# 畫布上還沒有可以轉成程式的架構'; return; }
  const { code, lines } = genCode();
  codeMap = lines;
  const pre = $('#code'); pre.innerHTML = '';
  code.split('\n').forEach((ln, i) => {
    const d = document.createElement('div'); d.className = 'ln'; d.innerHTML = colorize(ln) || ' ';
    d.onclick = () => { const id = Object.keys(codeMap).find((k) => codeMap[k].includes(i)); if (id) { S.cur = S.an.order.indexOf(id); S.sel = { flat: id }; onCurChange(); } };
    pre.appendChild(d);
  });
  highlightCode();
}
function highlightCode() {
  const pre = $('#code'); const id = curId();
  pre.querySelectorAll('.hl').forEach((e) => e.classList.remove('hl'));
  (codeMap[id] || []).forEach((i, k) => { const e = pre.children[i]; if (e) { e.classList.add('hl'); if (k === codeMap[id].length - 1 && S.mode === 'code') e.scrollIntoView({ block: 'nearest' }); } });
}
$('#btn-copy').onclick = async () => {
  try { await navigator.clipboard.writeText(genCode().code); $('#btn-copy').textContent = '已複製'; }
  catch { $('#btn-copy').textContent = '複製失敗'; }
  setTimeout(() => ($('#btn-copy').textContent = '複製程式碼'), 1500);
};
for (const sel of ['#hp-epochs', '#hp-lr', '#hp-batch', '#hp-opt', '#hp-size']) $(sel).addEventListener('change', () => S.mode === 'code' && renderCode());
// 優化器下方的說明:跟著選項換
const OPT_HINT = {
  adam: '<b>Adam</b>:每個權重各自調整步伐,很多情況下不太需要細調就能穩定下降,適合先用(學習率可以從 0.001 試起)。',
  sgd: '<b>SGD</b>:每次照梯度走固定比例的一步,最單純;常常比較慢,學習率可以從 0.01 試起,再依 loss 曲線調整。',
  momentum: '<b>SGD + Momentum</b>:像推球下坡,會累積前幾步的方向,通常比純 SGD 走得順;學習率可以從 0.01 試起。',
};
function renderOptHint() { $('#opt-hint').innerHTML = `優化器 = 依照梯度更新權重的方法。${OPT_HINT[$('#hp-opt').value] || ''}學習率太大,loss 可能上下震盪甚至變大。比較優化器時,要從未訓練的狀態開始、其他設定不變,再看 loss 曲線下降的速度(快速試跑可以先按「回到未訓練」,這會清掉網站目前記住的訓練紀錄)。`; }
$('#hp-opt').addEventListener('change', renderOptHint);
renderOptHint();

// ---------- ③ 訓練 ----------
function setStatus(t) { $('#train-status').textContent = t; }
function renderTrain() {
  const live = S.live; // 本機訓練中:圖表先畫小幫手即時回報的數字
  const h = (live ? live.hist : rt.history).filter((r) => r.epoch > 0);
  const issue = rt.trainIssue;
  const quickOk = rt.task && isDefaultTask(rt.task);
  if (rt.task) {
    const t = rt.task;
    $('#task-note').textContent = `任務:${DATASETS[t.dataset].label}(${t.size}×${t.size} ${t.channels === 1 ? '灰階' : '彩色'},${t.classes} 類)。要換任務,點畫布上的「圖片輸入」積木修改。`;
  }
  $('#btn-train').disabled = S.training || !!live || !!issue || !rt.trainModel || !quickOk;
  $('#btn-train').title = quickOk ? '' : '快速試跑只支援 MNIST 28×28 灰階;其他任務請改用「Colab」或「本機 GPU」分頁。';
  $('#quick-note').textContent = quickOk ? '驗證集 1,000 張。訓練都在你的瀏覽器裡進行。' : '快速試跑只支援 MNIST 28×28 灰階。這個任務請改用「Colab」或「本機 GPU」分頁訓練。';
  $('#btn-stop').disabled = !S.training;
  $('#btn-reset').disabled = S.training || rt.history.length <= 1;
  $('#btn-notebook').disabled = !!issue || !rt.trainModel;
  $('#btn-notebook').title = issue || '';
  $('#btn-rec-export').disabled = S.training || rt.history.length <= 1;
  if (issue && !S.training) $('#train-status').innerHTML = `${issue}${whyBtn(rt.trainIssueCode)}`;
  renderEpochBox();
  renderRecLast();
  renderLocal();
  const now = $('#rec-now');
  const active = S.record && S.record.sig === rt.sig && rt.history.length > 1;
  now.classList.toggle('ok', !!active);
  now.textContent = S.training ? '快速試跑中…' : live ? '本機訓練中…(圖表是即時回報的數字;訓練完才會換上新的權重)' : active ? `目前使用:${recordSummary(S.record)}`
    : rt.history.length > 1 ? `目前使用:快速試跑 ${rt.latest} 個 epoch` : '目前沒有訓練紀錄,顯示的是未訓練的模型。';
  drawCharts();
  renderTrainSide();
}
function drawCharts() {
  const live = S.live;
  const h = (live ? live.hist : rt.history).filter((r) => r.epoch > 0);
  const xm = live ? Math.max(1, live.epochs || 1) : Math.max(1, rt.latest);
  const bp = live ? live.batchPts : S.batchPts;
  const trainPts = bp.length ? bp : h.filter((r) => r.loss != null).map((r) => [r.epoch, r.loss]);
  lineChart($('#chart-loss'), [
    { label: '訓練 loss', color: '#e0565b', pts: trainPts, dots: !bp.length },
    { label: '驗證 loss', color: '#2c7be5', pts: h.map((r) => [r.epoch, r.valLoss]), dots: true },
  ], { xMax: xm, title: 'Loss(越低越好)' });
  lineChart($('#chart-acc'), [
    { label: '訓練準確率', color: '#e0565b', pts: h.map((r) => [r.epoch, r.acc]), dots: true },
    { label: '驗證準確率', color: '#0e9f6e', pts: h.map((r) => [r.epoch, r.valAcc]), dots: true },
  ], { xMax: xm, yMax: 1, title: '準確率' });
}
// 圖表跟著欄寬伸縮:尺寸一變就重畫
new ResizeObserver(() => S.mode === 'train' && drawCharts()).observe($('.train-charts'));
// 訓練方式分頁:一次只顯示一種
function setSrcTab(k) {
  document.querySelectorAll('#src-tabs button').forEach((b) => b.classList.toggle('on', b.dataset.src === k));
  document.querySelectorAll('.src-pane').forEach((p) => (p.hidden = p.dataset.src !== k));
}
document.querySelectorAll('#src-tabs button').forEach((b) => (b.onclick = () => setSrcTab(b.dataset.src)));
function renderTrainSide() {
  const pred = $('#train-pred');
  const sink = S.an && S.an.sinks && S.an.sinks[0];
  const a = sink && S.acts[sink];
  const N = rt.task ? rt.task.classes : 10;
  if (a && a.shape.length === 1 && a.shape[0] === N && S.graph.nodes[sink].type === 'Softmax') {
    renderDetail(pred, { node: S.graph.nodes[sink], act: a, extra: lossExtra(sink) });
  } else pred.innerHTML = `<div class="muted small">架構的輸出不是 ${N} 類的機率。</div>`;
  renderConfusion();
  const kb = $('#train-kernels'); kb.innerHTML = '';
  const first = S.an && S.an.order.find((id) => S.graph.nodes[id].type === 'Conv2d');
  const k = first && S.acts[first] && S.acts[first].kernel;
  if (!k) { kb.textContent = '架構裡沒有卷積層。'; return; }
  const [kh, kw, cin, cout] = k.shape;
  for (let o = 0; o < Math.min(cout, 32); o++) {
    const c = document.createElement('canvas');
    drawGrid(c, kh, kw, (i, j) => k.data[((i * kw + j) * cin) * cout + o], { cmap: diverging, size: [kh * 8, kw * 8] });
    c.title = `卷積核 ${o + 1}${S.acts[first].filterNames ? `(${S.acts[first].filterNames[o]})` : ''}`;
    kb.appendChild(c);
  }
}
// 混淆矩陣:列 = 正確答案,欄 = 模型猜的;跟著 epoch 滑桿變化
function renderConfusion() {
  const box = $('#train-confusion');
  const h = rt.history && rt.history[S.viewEpoch];
  const conf = h && h.confusion;
  $('#confusion-wrap').hidden = !conf;
  if (!conf) { box.innerHTML = ''; return; }
  const names = classNames().map(escH), N = conf.length;
  let total = 0, right = 0, worst = null;
  conf.forEach((row, i) => row.forEach((v, j) => {
    total += v; if (i === j) right += v;
    else if (v && (!worst || v > worst.v)) worst = { i, j, v };
  }));
  const cs = N <= 10 ? 26 : 18;
  let html = `<div class="muted small">驗證集 ${total.toLocaleString()} 張,第 ${S.viewEpoch} 個 epoch。列是正確答案,欄是模型猜的;對角線以外的格子就是分錯。</div>`;
  html += `<table class="conf" style="--cs:${cs}px"><tr><th></th>${names.slice(0, N).map((n) => `<th class="ch" title="${n}">${n}</th>`).join('')}</tr>`;
  conf.forEach((row, i) => {
    const rs = row.reduce((a, b) => a + b, 0) || 1;
    html += `<tr><th class="rh" title="${names[i]}">${names[i] ?? i}</th>`;
    row.forEach((v, j) => {
      const t = v / rs, c = viridis(t);
      html += `<td style="background:rgb(${c.join(',')});color:${t > 0.55 ? '#000' : '#fff'}" title="答案 ${names[i]}、猜成 ${names[j]}:${v} 張(${(t * 100).toFixed(1)}%)">${N <= 12 && v ? v : ''}</td>`;
    });
    html += '</tr>';
  });
  html += '</table>';
  html += `<div class="small">正確率 ${(right / (total || 1) * 100).toFixed(1)}%${worst ? `。最常搞混:把「${names[worst.i]}」猜成「${names[worst.j]}」(${worst.v} 張)` : ''}</div>`;
  html += confusionHint(conf, names, total, right);
  box.innerHTML = html;
}
// 模型只會猜同一類、或和亂猜差不多時,用白話說明可能的原因和可以怎麼改
function confusionHint(conf, names, total, right) {
  const N = conf.length;
  if (N < 2 || !total) return '';
  if (S.viewEpoch === 0) return '<div class="conf-hint info">這是還沒訓練(第 0 個 epoch)的模型,亂猜或都猜同一類是正常的。往右拉 epoch 滑桿,看訓練後的樣子。</div>';
  const colTot = conf[0].map((_, j) => conf.reduce((a, row) => a + row[j], 0));
  const top = colTot.indexOf(Math.max(...colTot)), share = colTot[top] / total;
  const acc = right / total, chance = 1 / N;
  const collapsed = share >= 0.8, nearChance = acc < chance + 0.1 * (1 - chance);
  if (!collapsed && !nearChance) return '';
  const pct = (v) => `${(v * 100).toFixed(1)}%`;
  const head = collapsed
    ? `模型幾乎都猜「${names[top] ?? top}」(${total} 張裡猜了 ${colTot[top]} 張),還沒學會分辨不同的類別。`
    : `準確率 ${pct(acc)},和亂猜(${pct(chance)})差不多,模型還沒學會分辨不同的類別。`;
  const tips = [];
  const h0 = rt.history[0] && rt.history[0].valLoss, hv = rt.history[S.viewEpoch] && rt.history[S.viewEpoch].valLoss;
  if (h0 != null && hv != null && hv > h0 * 0.95) {
    tips.push(`驗證 loss 從 ${h0.toFixed(3)} 到 ${hv.toFixed(3)},幾乎沒有下降。${N} 類時完全亂猜的 loss 大約是 ${Math.log(N).toFixed(2)}。`);
  }
  const meta = (S.record && S.record.sig === rt.sig && S.record.meta) || {};
  const train = meta.dataset && meta.dataset.train, bs = meta.hp && meta.hp.batchSize;
  if (train && bs) {
    const steps = Math.ceil(train / bs) * S.viewEpoch;
    if (steps < 1000) tips.push(`<b>訓練次數太少:</b>到這個 epoch,權重只更新了約 ${steps.toLocaleString()} 次(${train.toLocaleString()} 張 ÷ batch ${bs} × ${S.viewEpoch} 個 epoch)。通常需要幾百到幾千次。可以把「Epoch 數」調大,例如 20~30。`);
  }
  if (train && train / N < 500) tips.push(`<b>資料太少:</b>每類平均只有約 ${Math.round(train / N)} 張。每類多一些(最好上千張),模型比較容易找到規律。`);
  const t = rt.task;
  if (t && t.dataset === 'custom' && t.size <= 32) tips.push(`<b>圖片太小:</b>${t.size}×${t.size} 會讓照片的細節消失。可以把「圖片輸入」改成 64×64(架構會跟著改,要重新下載筆記本)。`);
  tips.push('都試過還是不行的話,學習率可以在 0.0005~0.005 之間調整,太大或太小都可能學不動。');
  return `<div class="conf-hint"><b>⚠ ${head}</b><ul>${tips.map((x) => `<li>${x}</li>`).join('')}</ul><div class="muted">改完設定後重新下載 Colab 筆記本再跑一次,匯入後就能和這次的結果比較。</div></div>`;
}
$('#epoch-slider').oninput = (e) => {
  S.viewEpoch = Number(e.target.value);
  $('#epoch-val').textContent = S.viewEpoch;
  compute(); renderStripUI(); renderDetailUI(); renderTrainSide(); renderSamples();
};
$('#btn-train').onclick = async () => {
  if (S.training) return;
  // 先鎖住按鈕:下載 MNIST 的時候再按一次,會同時開兩個訓練而出錯
  S.training = true; S.stopReq = false; renderTrain();
  let data;
  try { data = await ensureMNIST(); } catch { data = null; }
  if (!data || S.stopReq) { // 下載失敗,或下載中就按了停止
    S.training = false; if (data) setStatus('已取消試跑。'); renderTrain();
    if (S.pendingRefresh) { S.pendingRefresh = false; refresh(); }
    return;
  }
  S.viewEpoch = rt.latest; renderTrain();
  const p = hp();
  const base = rt.latest;
  setStatus(`訓練中:共 ${p.epochs} 個 epoch…`);
  try {
    await rt.train(data, p, {
      onBatch: (b, logs, nb) => {
        const done = rt.latest - base;
        $('#train-prog').value = (done + (b + 1) / nb) / p.epochs;
        if (b % 4 === 0) { S.batchPts.push([rt.latest + (b + 1) / nb, logs.loss]); renderTrain(); }
      },
      onEpoch: (rec) => {
        S.viewEpoch = rec.epoch;
        setStatus(`第 ${rec.epoch} 個 epoch:loss ${rec.loss.toFixed(3)}・驗證準確率 ${(rec.valAcc * 100).toFixed(1)}%`);
        compute(); renderAll(); renderTrain();
      },
    });
    const prev = S.record && S.record.sig === rt.sig ? S.record : null;
    S.record = {
      sig: rt.sig, source: 'browser', hist: rt.history.map((h) => ({ ...h })), teach: { ...rt.filterNames },
      meta: { hp: p, dataset: { train: Math.min(p.trainSize, data.nTrain), val: data.nVal }, basedOn: prev ? prev.source : null, baseEpochs: base },
    };
    rememberRecord(currentRecordJSON());
    const added = rt.latest - base, va = rt.history[rt.latest].valAcc;
    const accTxt = va != null ? `最後的驗證準確率 ${(va * 100).toFixed(1)}%。` : '';
    setStatus(rt.stopFlag
      ? `已停止。${added ? `保留完整跑完的 ${added} 個 epoch;${accTxt}` : '這次還沒跑完任何一個 epoch,模型維持原樣。'}`
      : `試跑完成。${accTxt}拖動上方的 epoch 滑桿,看模型怎麼一步步學會。`);
  } catch (e) {
    console.error(e); setStatus(`訓練出錯:${e.message}`);
  } finally {
    S.training = false; $('#train-prog').value = 0; renderTrain();
    if (S.pendingRefresh) { S.pendingRefresh = false; refresh(); }
  }
};
$('#btn-stop').onclick = () => { rt.stopFlag = true; S.stopReq = true; setStatus('會在這個 batch 結束後停止…'); };
$('#btn-reset').onclick = () => { S.record = null; S.exampleKey = null; forgetRecord(); refresh(); setStatus('已回到未訓練的模型,記住的訓練紀錄也清掉了。'); };

// Colab 筆記本
$('#btn-notebook').onclick = () => {
  const nb = makeNotebook({ modelCode: generate(S.graph, S.an, null, S.fl).code, graphJSON: toJSON(), sig: rt.sig, hp: hp(), task: rt.task });
  download(JSON.stringify(nb, null, 1), 'dl-arch-toy-train.ipynb');
  setStatus('已下載筆記本。到 colab.research.google.com 選「上傳」,開啟這個檔案。');
};
// ---------- 本機訓練小幫手(local_trainer.py)----------
// 只有使用者按「連線」(或從小幫手打開網頁、之前配對過)才會連 127.0.0.1,
// 避免一般訪客一打開網頁,瀏覽器就跳出「是否允許存取本機網路」的詢問
const LT = { port: 5190, token: null, info: null, timer: null, uploaded: null, busy: false };
const ltKey = () => `dlArchToy.trainer.${LT.port}`;
const ltBase = () => (['localhost', '127.0.0.1'].includes(location.hostname) && location.port === String(LT.port) ? location.origin : `http://127.0.0.1:${LT.port}`);
async function ltFetch(path, opt = {}, ms = 0) {
  const ctl = new AbortController(), t = ms ? setTimeout(() => ctl.abort(), ms) : null;
  try {
    const r = await fetch(ltBase() + path, { ...opt, signal: ctl.signal, headers: { ...(opt.headers || {}), ...(LT.token ? { 'X-Token': LT.token } : {}) } });
    const body = (r.headers.get('content-type') || '').includes('json') ? await r.json() : null;
    if (!r.ok) { const e = new Error((body && body.error) || `HTTP ${r.status}`); e.status = r.status; throw e; }
    return body;
  } finally { clearTimeout(t); }
}
const ltMsg = (html) => { $('#local-msg').innerHTML = html; };
function renderLocal() {
  const on = !!(LT.info && LT.token);
  $('#local-setup').hidden = on;
  $('#local-pair-row').hidden = on;
  $('#local-run-row').hidden = !on;
  $('#local-data').hidden = !on || !(rt.task && rt.task.dataset === 'custom');
  const i = LT.info;
  $('#local-state').innerHTML = on
    ? `<span class="check-ok">✓ 已連上本機訓練程式:${esc(i.deviceName)}${i.memoryGB ? `(${i.memoryGB} GB)` : ''}・PyTorch ${esc(i.torch)}</span>${i.warning ? `<div class="check-bad">⚠ ${esc(i.warning)}</div>` : ''}${i.device === 'cpu' ? '<div class="muted">只用 CPU 訓練:小模型沒問題,大模型會很慢,可以改用 ② Colab。</div>' : ''}`
    : '';
  const issue = rt.trainIssue;
  $('#local-train').disabled = !on || LT.busy || S.training || !!issue || !rt.trainModel;
  $('#local-train').title = issue || '';
  $('#local-stop').disabled = !LT.busy;
}
// 連線:有配對碼就配對;沒有就用之前存的配對
async function ltConnect(code, { quiet = false } = {}) {
  LT.token = LT.token || localStorage.getItem(ltKey());
  try {
    LT.info = await ltFetch('/api/hello', {}, 2500);
  } catch (e) {
    LT.info = null; renderLocal();
    if (!quiet) ltMsg(`<span class="check-bad">連不到本機訓練程式。請確認已經執行 <code>python local_trainer.py</code>,而且那個視窗沒有關掉。${e.status === 403 ? `(${esc(e.message)})` : ''}</span>`);
    return false;
  }
  if (!LT.info.paired) {
    LT.token = null; localStorage.removeItem(ltKey());
    if (!code) { renderLocal(); if (!quiet) ltMsg(`找到本機訓練程式(${esc(LT.info.deviceName)})。請輸入它視窗上顯示的 6 位數配對碼,再按「連線」。`); $('#local-code').focus(); return false; }
    try {
      const r = await ltFetch('/api/pair', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ code }) });
      LT.token = r.token; localStorage.setItem(ltKey(), r.token);
    } catch (e) { renderLocal(); ltMsg(`<span class="check-bad">${esc(e.message)}</span>`); return false; }
  }
  ltMsg('');
  renderLocal();
  // 重新整理網頁時,訓練可能還在跑:接著看進度
  try { const st = await ltFetch('/api/status'); if (st.state === 'running') ltWatch(); } catch (_) {}
  return true;
}
$('#local-connect').onclick = () => ltConnect($('#local-code').value.trim());
$('#local-code').onkeydown = (e) => { if (e.key === 'Enter') $('#local-connect').click(); };
// 下載小幫手時,把網站自己的網址填進去,啟動後就能自動打開這個網站
$('#local-dl').onclick = async (e) => {
  e.preventDefault();
  try {
    const src = await (await fetch('local_trainer.py', { cache: 'no-store' })).text();
    const site = location.origin + location.pathname.replace(/[^/]*$/, '');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([src.replace(/^SITE_URL = ''$/m, `SITE_URL = ${JSON.stringify(site)}`)], { type: 'text/x-python' }));
    a.download = 'local_trainer.py'; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch (_) { location.href = 'local_trainer.py'; }
};
$('#local-train').onclick = async () => {
  const task = rt.task;
  let upload = null;
  LT.busy = true; renderLocal();
  try {
    if (task.dataset === 'custom') {
      const f = $('#local-zip').files[0];
      if (!f) throw new Error('請先選擇你的資料 zip 檔(一類一個資料夾)。');
      if (!LT.uploaded || LT.uploaded.file !== f) {
        ltMsg(`把資料傳給小幫手…(${(f.size / 1e6).toFixed(1)} MB,只在你的電腦裡傳送)`);
        const r = await ltFetch('/api/upload', { method: 'POST', headers: { 'X-File-Name': encodeURIComponent(f.name) }, body: f });
        LT.uploaded = { file: f, id: r.id };
      }
      upload = LT.uploaded.id;
    }
    const script = localScript({ modelCode: generate(S.graph, S.an, null, S.fl).code, graphJSON: toJSON(), sig: rt.sig, hp: hp(), task });
    await ltFetch('/api/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ script, upload }) });
    ltWatch();
  } catch (e) {
    LT.busy = false; renderLocal();
    if (e.status === 401) { LT.token = null; localStorage.removeItem(ltKey()); LT.info = null; renderLocal(); }
    ltMsg(`<span class="check-bad">${esc(e.message)}</span>`);
  }
};
$('#local-stop').onclick = () => { ltFetch('/api/stop', { method: 'POST' }).catch(() => {}); ltMsg('會在這個 batch 結束後停止,已完成的 epoch 會保留…'); };
function ltWatch() {
  LT.busy = true; S.live = { hist: [], batchPts: [], epochs: hp().epochs };
  $('#local-prog').hidden = false;
  renderLocal(); renderTrain();
  clearInterval(LT.timer);
  LT.timer = setInterval(ltPoll, 1000);
  ltPoll();
}
function ltEnd() {
  clearInterval(LT.timer); LT.timer = null; LT.busy = false; S.live = null;
  $('#local-prog').hidden = true; $('#local-prog').value = 0;
  renderLocal(); renderTrain();
}
async function ltPoll() {
  if (ltPoll.on) return; ltPoll.on = true;
  try {
    const st = await ltFetch('/api/status', {}, 5000);
    const L = S.live;
    if (st.state === 'running' && L) {
      L.epochs = st.epochs || L.epochs;
      L.hist = st.hist || [];
      if (st.batches && st.loss != null) {
        const x = st.epoch + st.batch / st.batches;
        if (!L.batchPts.length || L.batchPts[L.batchPts.length - 1][0] < x) L.batchPts.push([x, st.loss]);
      }
      $('#local-prog').value = st.epochs ? (st.epoch + (st.batches ? st.batch / st.batches : 0)) / st.epochs : 0;
      const done = L.hist.filter((h) => h.epoch > 0).slice(-3).map((h) => `epoch ${h.epoch}:loss ${h.loss.toFixed(3)}・驗證準確率 ${(h.valAcc * 100).toFixed(1)}%(${h.seconds.toFixed(0)} 秒)`);
      const head = st.phase === '準備資料'
        ? `準備資料中…${task1st()}`
        : `第 ${Math.min(st.epoch + 1, st.epochs)} / ${st.epochs} 個 epoch${st.batches ? `,batch ${st.batch} / ${st.batches}` : ''}${st.loss != null ? `,loss ${st.loss.toFixed(3)}` : ''}${st.params ? `(${st.params.toLocaleString()} 個參數${st.half ? ',權重存半精度' : ''})` : ''}`;
      const last = st.log && st.log.length ? st.log[st.log.length - 1] : '';
      ltMsg(`${esc(head)}${done.length ? `<br>${done.map(esc).join('<br>')}` : ''}${st.phase === '準備資料' && last ? `<br><span class="muted">${esc(last)}</span>` : ''}`);
      renderTrain();
    } else if (st.state === 'done' || st.state === 'stopped') {
      ltMsg('訓練完成,把結果載入網站…');
      const rec = await ltFetch('/api/result', {}, 120000);
      ltEnd();
      if (rec.epochs.length < 2) { ltMsg('已停止。還沒有完成任何一個 epoch,所以沒有載入結果。'); return; }
      if (rec.sig !== rt.sig) {
        // 訓練期間畫布改過了:不要直接蓋掉使用者的修改,先記起來,讓他自己決定要不要載回
        await rememberRecord(rec); renderRecLast(); ltMsg('');
        $('#train-status').textContent = `本機訓練完成。不過訓練期間你改了畫布上的架構,所以沒有自動換掉你的畫布;按上面的「載回上次的紀錄」,就會換成這次訓練的架構和結果。`;
        return;
      }
      const check = useRecordFile(rec, { source: 'local', withGraph: false });
      rememberRecord(rec);
      ltMsg('');
      $('#train-status').innerHTML = `${st.state === 'stopped' ? '已停止,載入完成的部分。' : '本機訓練完成。'}${recordSummary(S.record)}。${checkHTML(check)} 拖動上方的 epoch 滑桿,看模型怎麼一步步學會。`;
    } else if (st.state === 'error') {
      ltEnd();
      ltMsg(`<span class="check-bad">訓練出錯:${esc(st.error || '')}</span>${st.hint ? `<br>${esc(st.hint)}` : ''}${st.trace ? `<details><summary>詳細錯誤訊息</summary><pre class="ai-pre">${esc(st.trace)}</pre></details>` : ''}`);
    } else if (st.state === 'idle') {
      ltEnd(); ltMsg('小幫手沒有在訓練(可能重新啟動過)。');
    }
  } catch (e) {
    if (e.status === 401) { LT.token = null; LT.info = null; localStorage.removeItem(ltKey()); }
    ltEnd();
    ltMsg(`<span class="check-bad">和本機訓練程式的連線中斷了:${esc(e.message)}。如果小幫手還開著,按「連線」重新連上;訓練會在背景繼續跑。</span>`);
    if (e.status === 401) renderLocal();
  } finally { ltPoll.on = false; }
}
function task1st() {
  const t = rt.task;
  return t && t.dataset !== 'custom' ? '(第一次用這個資料集時,小幫手會先下載它,要等一下)' : '';
}
// 從小幫手打開的網頁(網址後面有 #pair=配對碼),或之前配對過:自動連線
{
  const m = location.hash.match(/pair=(\d{6})/), p = location.hash.match(/port=(\d+)/);
  if (p) LT.port = Number(p[1]);
  if (m) {
    setSrcTab('local');
    history.replaceState(null, '', location.pathname + location.search);
    ltConnect(m[1]).then((ok) => ok && ltMsg('已和本機訓練程式配對。到「③ 訓練」按「用自己的電腦訓練」就會用你的電腦訓練。'));
  } else if (localStorage.getItem(`dlArchToy.trainer.${LT.port}`)) { setSrcTab('local'); ltConnect('', { quiet: true }); }
}

function download(text, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function currentRecordJSON() {
  const r = S.record && S.record.sig === rt.sig ? S.record : { source: 'browser', teach: rt.filterNames, meta: {} };
  return encodeRecord({ hist: rt.history, teach: r.teach, meta: { source: r.source, ...r.meta }, task: r.task || undefined, samples: r.samplesRaw || undefined }, rt, toJSON());
}
function checkHTML(check) {
  if (!check) return '';
  // 權重存成半精度時,會有一點點捨入誤差
  return check.maxDiff < (check.half ? 2e-2 : 1e-3)
    ? ` <span class="check-ok">✓ 對照檢查通過:${check.n} 張測試圖,網站和 PyTorch 算出的機率一致(最大差 ${check.maxDiff.toExponential(1)}${check.half ? ',權重存成半精度' : ''})。</span>`
    : ` <span class="check-bad">⚠ 對照檢查不一致:最大差 ${check.maxDiff.toFixed(3)}(${check.agree}/${check.n} 張預測相同)。網站上看到的數值可能和 PyTorch 不同。</span>`;
}
$('#btn-rec-export').onclick =() => download(JSON.stringify(currentRecordJSON()), 'training-record.json');
$('#btn-rec-import').onclick = () => { if (S.training || S.live) return setStatus('正在訓練,等訓練結束再匯入紀錄。'); $('#file-rec').click(); };
$('#file-rec').onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  e.target.value = '';
  setStatus('讀取中…');
  try {
    const rec = JSON.parse(await f.text());
    const check = useRecordFile(rec, { source: rec.source === 'colab' ? 'colab' : 'file', withGraph: true });
    rememberRecord(rec);
    $('#train-status').innerHTML = `已匯入。${recordSummary(S.record)}。${checkHTML(check)}`;
  } catch (err) {
    console.error(err);
    setStatus(`匯入失敗:${err.message}`);
  }
};

// ---------- 範本、存檔 ----------
const tplSel = $('#tpl');
for (const [k, lab] of Object.entries(TEMPLATE_LABELS)) { const o = document.createElement('option'); o.value = k; o.textContent = lab; tplSel.appendChild(o); }
tplSel.onchange = () => {
  const key = tplSel.value; tplSel.value = '';
  if (!key) return;
  S.record = null; S.exampleKey = null; S.tplKey = key;
  loadGraph(TEMPLATES[key]());
  updateGuide();
  loadExample(key);
};

function toList(g) {
  return {
    nodes: Object.values(g.nodes).map((n) => ({ id: n.id, type: n.type, params: n.params, x: Math.round(n.x), y: Math.round(n.y), ...(n.note ? { note: n.note } : {}), ...(n.srcId ? { srcId: n.srcId } : {}) })),
    edges: g.edges.map((e) => [e.from, e.to, e.port]),
  };
}
function toJSON() {
  const raw = readAll();
  const modules = {};
  for (const [name, m] of Object.entries(raw.modules)) modules[name] = toList(m);
  return { version: 1, app: 'dl-arch-toy', ...toList(raw), modules, example: S.exampleKey || undefined, tpl: S.tplKey || undefined };
}
function save() { if (!S.loading) try { localStorage.setItem(STORE, JSON.stringify(toJSON())); } catch (_) { /* 空間不足時略過 */ } }
function validFile(j) {
  const ok = (g) => g && Array.isArray(g.nodes) && Array.isArray(g.edges) && g.nodes.every((n) => BLOCKS[n.type]);
  return ok(j) && Object.values(j.modules || {}).every(ok);
}
$('#btn-export').onclick = () => {
  const blob = new Blob([JSON.stringify(toJSON(), null, 2)], { type: 'application/json' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'architecture.json'; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$('#btn-import').onclick = () => $('#file-import').click();
$('#file-import').onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try {
    const j = JSON.parse(await f.text());
    if (!validFile(j)) throw new Error('格式不符');
    S.tplKey = TEMPLATES[j.tpl] ? j.tpl : null;
    loadGraph(j);
    updateGuide();
  } catch (err) { alert(`讀不進這個檔案:${err.message}`); }
  e.target.value = '';
};
$('#btn-clear').onclick = () => { if (confirm('確定清空畫布?(自訂模組也會一起清掉)')) { S.tplKey = null; updateGuide(); loadGraph({ nodes: [{ id: 'in', type: 'ImageInput', params: {} }], edges: [] }); } };

// ---------- 請 AI 幫忙(網站不連 AI:複製提問 → 使用者自己的 AI → 貼回回覆) ----------
const aiDlg = $('#ai-dlg');
let aiAskId = null, aiLast = null, aiBefore = null;
const paramText = (node) => BLOCKS[node.type].params.filter((x) => x.key !== 'init').map((x) => `${x.label} ${x.labels ? x.labels[node.params[x.key]] : node.params[x.key]}`).join('、');
function setAITab(tab) {
  $('#ai-build').hidden = tab !== 'build'; $('#ai-ask').hidden = tab !== 'ask';
  document.querySelectorAll('#ai-tabs button').forEach((b) => b.classList.toggle('on', b.dataset.ai === tab));
  if (tab === 'ask') renderAsk();
}
function openAI(tab, askId) {
  if (askId !== undefined) aiAskId = askId;
  if (!aiDlg.open) aiDlg.showModal();
  setAITab(tab);
}
document.querySelectorAll('#ai-tabs button').forEach((b) => (b.onclick = () => setAITab(b.dataset.ai)));
$('#btn-ai').onclick = () => openAI('build', S.sel?.flat ?? curId()); // 「問這一層」跟著目前選的積木

$('#ai-close').onclick = () => aiDlg.close();
aiDlg.addEventListener('click', (e) => { if (e.target === aiDlg) aiDlg.close(); }); // 點對話框外面關閉

async function copyText(text, msgEl) {
  let ok = false;
  try { await navigator.clipboard.writeText(text); ok = true; } catch (_) {
    const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select();
    try { ok = document.execCommand('copy'); } catch (__) { ok = false; }
    ta.remove();
  }
  if (msgEl) {
    msgEl.nextElementSibling?.classList.contains('ai-manual') && msgEl.nextElementSibling.remove();
    clearTimeout(msgEl.t);
    if (ok) {
      msgEl.textContent = '✓ 已複製。貼到 ChatGPT、Claude 或 Gemini 的對話框送出。';
      msgEl.t = setTimeout(() => (msgEl.textContent = ''), 8000);
    } else {
      // 瀏覽器不讓網頁自動複製時:把文字放進框裡選好,讓使用者自己按 Ctrl+C
      msgEl.textContent = '瀏覽器不讓網頁自動複製。下面的文字已經選好,請按 Ctrl+C(Mac 是 ⌘+C)複製:';
      const ta = document.createElement('textarea'); ta.className = 'ai-manual'; ta.readOnly = true; ta.rows = 6; ta.value = text;
      msgEl.after(ta); ta.focus(); ta.select();
    }
  }
  return ok;
}

// 1. 請 AI 幫我拼架構
const buildText = () => buildPrompt($('#ai-req').value, $('#ai-cur').checked ? currentArchText(toJSON(), S.an, S.fl, tplIdOf) : null);
$('#ai-copy').onclick = () => { $('#ai-build-pre').textContent = buildText(); copyText(buildText(), $('#ai-copy-msg')); };
$('#ai-build-prev').addEventListener('toggle', (e) => { if (e.target.open) $('#ai-build-pre').textContent = buildText(); });
$('#ai-load').onclick = async () => {
  const out = $('#ai-parse-msg');
  let r;
  try { r = parseReply($('#ai-reply').value); } catch (e) { out.className = 'err'; out.textContent = e.message; return; }
  out.className = ''; out.textContent = '';
  aiBefore = toJSON(); aiLast = r;
  S.record = null; S.exampleKey = null; S.tplKey = null; updateGuide();
  aiDlg.close();
  $('#ai-float').hidden = true;
  if (S.mode !== 'flow') document.querySelector('#mode-tabs [data-mode=flow]').click();
  try {
    if (await loadGraph(r.tpl, { animate: $('#ai-anim').checked }) === false) return; // 放到一半被別的架構取代
  } catch (e) {
    // 放不上去:換回原本的架構,不要留下空畫布
    console.error(e);
    const b = aiBefore;
    S.tplKey = TEMPLATES[b.tpl] ? b.tpl : null;
    loadGraph(b); updateGuide();
    if (b.example) loadExample(b.example);
    aiDlg.showModal(); setAITab('build');
    out.className = 'err'; out.textContent = `這個架構放不上畫布(${e.message}),已經換回原本的架構。請 AI 檢查有沒有接回自己的迴圈,或缺少的連線。`;
    return;
  }
  showAIResult();
};

// 放上畫布後:網站檢查的結果,浮在畫布右上角
function aiProblems() {
  const an = S.an, list = [...(aiLast?.problems || [])];
  if (an.global) list.push(an.global);
  const name = (f) => { const n = S.graph.nodes[f], o = S.fl.owner[f], sid = tplIdOf(f); return `${o ? `模組 ${o.module} 裡的` : ''}${BLOCKS[n.type].label}${sid ? `(id "${sid}")` : ''}`; };
  const seen = new Set();
  for (const [f, msg] of Object.entries(an.errors)) {
    const o = S.fl.owner[f]; const k = o ? `${o.module}:${o.inner}` : f; // 模組重複時同一個錯誤只說一次
    if (seen.has(k)) continue; seen.add(k);
    list.push(`${name(f)}:${msg}`);
  }
  for (const [id, n] of Object.entries(S.raw.nodes)) if (n.type === 'Module') {
    const st = moduleStatus(id, S.fl, an);
    if (st.error && !st.error.startsWith('模組內部有錯誤')) list.push(`模組 ${n.params.ref}${n.srcId ? `(id "${n.srcId}")` : ''}:${st.error}`);
  }
  for (const f of an.unreachable) if (S.graph.nodes[f] && !an.errors[f]) {
    const o = S.fl.owner[f]; const k = o ? `${o.module}:${o.inner}` : f;
    if (!seen.has(k)) { seen.add(k); list.push(`${name(f)}:沒有從圖片輸入連過來,不會被計算`); }
  }
  return list;
}
function showAIResult() {
  const box = $('#ai-float'), an = S.an;
  const problems = aiProblems();
  const fixes = aiLast?.fixes || [];
  const n = Object.keys(S.graph.nodes).length;
  const out = an.sinks?.length === 1 ? fmtShape(an.shapes[an.sinks[0]]) : null;
  let html = '<button class="ai-x" title="關閉">✕</button><b>💬 AI 給的架構已經放上畫布</b>';
  if (!problems.length) {
    html += `<div class="ok">✓ 形狀全部接得起來:${n} 塊積木${out ? `,最後輸出 ${out}` : ''}。</div>`;
    if (rt.trainIssue) html += `<div class="small note">訓練前要注意:${esc(rt.trainIssue)}</div>`;
    html += '<div class="small">接下來:按下方的 ⏵ 播放,一層一層看資料怎麼流;點有 💬 的積木,把 AI 的說明和網站算出的實際形狀對照;② 程式碼 可以看 PyTorch 寫法。</div>';
  } else {
    html += `<div class="err">有 ${problems.length} 個地方接不起來(畫布上紅框的積木):</div><ul class="small">${problems.slice(0, 6).map((p) => `<li>${esc(p)}</li>`).join('')}${problems.length > 6 ? `<li>…還有 ${problems.length - 6} 個</li>` : ''}</ul>`;
    html += '<div class="small muted">這正好是學習的機會:想想為什麼接不起來(紅框旁有「為什麼?怎麼修?」),或把錯誤交給 AI 修正。</div>';
  }
  if (fixes.length) html += `<details class="small"><summary>網站自動改了 ${fixes.length} 個地方</summary><ul>${fixes.map((f) => `<li>${esc(f)}</li>`).join('')}</ul></details>`;
  html += '<div class="row">';
  if (problems.length || fixes.length) html += `<button id="ai-fix" class="${problems.length ? 'primary' : ''}">複製修正請求給 AI</button>`;
  html += '<button id="ai-undo">復原成貼上之前的架構</button></div><div id="ai-fix-msg" class="small"></div>';
  box.innerHTML = html; box.hidden = false;
  box.querySelector('.ai-x').onclick = () => (box.hidden = true);
  box.querySelector('#ai-undo').onclick = () => {
    if (aiBefore) {
      S.tplKey = TEMPLATES[aiBefore.tpl] ? aiBefore.tpl : null;
      loadGraph(aiBefore); updateGuide();
      if (aiBefore.example) loadExample(aiBefore.example); // 範本的範例結果也帶回來
    }
    box.hidden = true;
  };
  const fx = box.querySelector('#ai-fix');
  if (fx) fx.onclick = () => copyText(fixPrompt({ problems, fixes, layers: layerList(S.an, S.fl, null, tplIdOf) }), $('#ai-fix-msg'));
}

// 2. 問 AI 這一層
function askText() {
  const f = aiAskId, an = S.an;
  const node = f && S.graph?.nodes[f];
  if (!node || !an.shapes[f]) return null;
  const d = BLOCKS[node.type];
  const insS = (an.parents[f] || []).filter(Boolean).map((p) => an.shapes[p]);
  const nParams = rt.layers?.[f] ? rt.layers[f].reduce((a, l) => a + l.trainableWeights.reduce((b, w) => b + w.shape.reduce((c, e) => c * e, 1), 0), 0) : null;
  const t = rt.task || { dataset: 'mnist', size: 28, channels: 1, classes: 10 };
  const o = S.fl.owner[f], raw = o ? S.raw.modules[o.module]?.nodes[o.inner] : S.raw.nodes[f];
  return layerPrompt({
    question: $('#ai-q').value,
    label: `${o ? `模組 ${o.module} 第 ${o.rep + 1} 份裡的` : ''}${d.label}`, typeName: node.type,
    params: paramText(node), ins: insS.map(fmtShape).join(' 和 '), out: fmtShape(an.shapes[f]),
    code: liveCode(node, f), nParams: node.type === 'ImageInput' ? null : nParams,
    stats: actStats(S.acts[f]),
    archList: layerList(an, S.fl, f),
    task: `${DATASETS[t.dataset]?.label || t.dataset}、${t.size}×${t.size} ${t.channels === 1 ? '灰階' : '彩色'}、${t.classes} 類`,
    train: S.record ? `已經訓練(${recordSummary(S.record)});下面的數值是第 ${S.viewEpoch} 個 epoch 的權重算出來的` : '還沒訓練,權重是隨機的(第一層卷積可能是網站放的教學用濾鏡)',
    note: raw?.note,
  });
}
function renderAsk() {
  const f = aiAskId, node = f && S.graph?.nodes[f];
  const tgt = $('#ai-ask-target');
  const ok = !!(node && S.an.shapes[f]);
  tgt.innerHTML = ok ? `要問的是:<b>${BLOCKS[node.type].label}</b>(輸出 ${fmtShape(S.an.shapes[f])})。會附上這一層的參數、形狀、可學參數數量、PyTorch 程式碼,以及現在這張輸入圖片在這一層算出的數值。`
    : '請先關掉這個視窗,在畫布上點一塊接得起來的積木,再按右側的「💬 問 AI 這一層」。';
  $('#ai-ask-copy').disabled = !ok;
  if ($('#ai-ask-prev').open) $('#ai-ask-pre').textContent = ok ? askText() : '';
}
$('#ai-ask-copy').onclick = () => { const t = askText(); if (t) { $('#ai-ask-pre').textContent = t; copyText(t, $('#ai-ask-msg')); } };
$('#ai-ask-prev').addEventListener('toggle', (e) => { if (e.target.open) renderAsk(); });
$('#ai-q').addEventListener('input', () => { if ($('#ai-ask-prev').open) renderAsk(); });

// ---------- 啟動 ----------
defaultDigit();
let saved = null;
try { saved = JSON.parse(localStorage.getItem(STORE) || 'null'); } catch (_) { saved = null; }
if (saved && saved.nodes && saved.nodes.length && validFile(saved)) {
  S.tplKey = TEMPLATES[saved.tpl] ? saved.tpl : TEMPLATES[saved.example] ? saved.example : null;
  loadGraph(saved);
  // 上次自己的訓練紀錄優先;架構對不上(換過範本、改過積木)就改用範例結果
  recallRecord().then((last) => {
    S.lastRec = last; renderRecLast();
    if (last && last.sig === rt.sig && !S.record) {
      try {
        const check = useRecordFile(last, { source: last.source || 'file', withGraph: false });
        $('#train-status').innerHTML = `已載回上次的訓練紀錄。${recordSummary(S.record)}。${checkHTML(check)} 不需要時,按「回到未訓練」清除。`;
        return;
      } catch (e) { console.warn('上次的訓練紀錄載入失敗', e); }
    }
    if (saved.example) loadExample(saved.example); // 只有架構沒被改過才會套用
  });
} else {
  S.tplKey = 'lenet';
  loadGraph(TEMPLATES.lenet());
  loadExample('lenet');
  recallRecord().then((last) => { S.lastRec = last; renderRecLast(); });
}
// LLM Wiki:點 [[名詞]] 開小卡;wiki.json 讀進來後重畫講解
initWikiLinks({ approvedOnly: true });
loadWiki().then(() => { renderInspector(); updateGuide(); });
window.__app = { S, rt, editor, useRecordFile, currentRecordJSON, encodeRecord, toJSON }; // 除錯、產生範例用
