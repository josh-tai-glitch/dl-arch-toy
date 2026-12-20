// 在審稿頁直接用本機的 Ollama 產生 LLM Wiki(和 wiki/wiki_gen.py 的 Colab 版做同一件事):
// 組 prompt → 呼叫模型 → 自動檢查 → 寫進 wiki.json(保留舊版本、記錄輪次和 prompt 版本)。
import { latestPrompt } from './wikinb.js';

export const OLLAMA = 'http://127.0.0.1:11434';
export const MODEL = 'qwen3:8b';
const OPTIONS = { temperature: 0.7, top_p: 0.8, top_k: 20, num_ctx: 8192 }; // Qwen3 建議的非思考模式設定
const MAX_NEW = { block: 1200, template: 1300, error: 700, term: 500 };

// ---------- prompt ----------
// 預設 prompt 寫在 wiki/wiki_gen.py 的 # <prompt> 區塊(Colab 版也用它),這裡讀出來,只維護一份
const unPy = (s) => s.replace(/\\"/g, '"').replace(/\\\\/g, '\\');
export async function defaultPrompt() {
  const src = (await (await fetch('wiki/wiki_gen.py', { cache: 'no-store' })).text()).replace(/\r\n/g, '\n');
  const block = src.match(/# <prompt>([\s\S]*?)# <\/prompt>/)[1];
  const system = unPy(block.match(/SYSTEM_PROMPT = """([\s\S]*?)"""/)[1]);
  const templates = {};
  for (const m of block.matchAll(/'(\w+)': """([\s\S]*?)"""/g)) templates[m[1]] = unPy(m[2]);
  return { system, templates };
}
export async function currentPrompt(wiki) {
  const last = latestPrompt(wiki);
  return last ? { system: last.system, templates: { ...last.templates } } : defaultPrompt();
}
const samePrompt = (a, b) => a.system === b.system && JSON.stringify(a.templates) === JSON.stringify(b.templates);
// 內容和某一版完全一樣就沿用那一版,否則是新的一版
export function versionFor(wiki, pr) {
  const vs = Object.entries(wiki?.prompts || {});
  const hit = vs.find(([, v]) => samePrompt(v, pr));
  return hit ? { version: hit[0], isNew: false } : { version: `v${vs.length + 1}`, isNew: true };
}

// {related}:這一頁的事實裡出現、而且有自己頁面的名詞(只列相關的,模型比較會照做)
export const relatedNames = (p, linkNames) => Object.keys(linkNames).filter((n) => linkNames[n] !== p.id && p.facts.includes(n)).join('、');

export function buildMessages(p, pr, old, linkNames) {
  const related = relatedNames(p, linkNames);
  let user = pr.templates[p.kind].replaceAll('{title}', p.title).replaceAll('{facts}', p.facts);
  if (old && old.review?.status === 'rejected' && pr.templates.feedback) {
    user += pr.templates.feedback.replaceAll('{note}', old.review.note || '(沒寫原因)').replaceAll('{old}', old.md);
  }
  user = user.replaceAll('{related}', related);
  return [{ role: 'system', content: pr.system.replaceAll('{links}', Object.keys(linkNames).join('、')).replaceAll('{related}', related) }, { role: 'user', content: user }];
}

function clean(text) {
  text = text.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
  const m = text.match(/^```(?:markdown|md)?\s*\n([\s\S]*)\n```$/);
  return (m ? m[1] : text).trim();
}

export async function listModels() {
  const r = await fetch(`${OLLAMA}/api/tags`, { signal: AbortSignal.timeout(3000) });
  return (await r.json()).models.map((m) => m.name);
}

export async function generatePage(p, pr, old, linkNames, { model = MODEL, signal } = {}) {
  const r = await fetch(`${OLLAMA}/api/chat`, {
    method: 'POST', signal,
    body: JSON.stringify({ model, stream: false, think: false, messages: buildMessages(p, pr, old, linkNames), options: { ...OPTIONS, num_predict: MAX_NEW[p.kind] } }),
  });
  if (!r.ok) throw new Error(`Ollama 回應 ${r.status}:${await r.text()}`);
  const j = await r.json();
  return { md: clean(j.message?.content || ''), truncated: j.done_reason === 'length' };
}

// ---------- 程式自動修正(不經過 LLM,會記錄在頁面的 autoFixed) ----------
// 只換意思確定一樣的大陸用語;「程序」「支持」這類台灣也用的詞留給自動檢查提醒
const SAFE_TW = { 網絡: '網路', 數據: '資料', 數組: '陣列', 概率: '機率', 默認: '預設', 信息: '資訊', 代碼: '程式碼', 視頻: '影片', 軟件: '軟體', 硬件: '硬體', 屏幕: '螢幕', 內存: '記憶體', 算法: '演算法', 識別: '辨識', 設置: '設定', 創建: '建立', 歸一化: '正規化', 説: '說' };
const LINK_ALIAS = { 模組: '自訂模組', 'Patchify 切塊': 'Patchify', 'Conv2d 卷積': 'Conv2d', 殘差區塊: '自訂模組', ResBlock: '自訂模組', 'MaxPool 最大池化': 'MaxPool' };
const isAscii = (c) => /[A-Za-z0-9_]/.test(c || '');

export async function autoFix(md, p, linkNames) {
  const fixes = [];
  // 簡體字:只換 OpenCC 會改、而且不在台灣常用例外裡的字(模型常常看不出來,重產也改不掉)
  const conv = [...(await converter())(md)];
  const chars = [...md];
  if (conv.length === chars.length) {
    const bad = new Set();
    for (let i = 0; i < chars.length; i++) if (chars[i] !== conv[i] && !OK_CHARS.has(chars[i])) { bad.add(`${chars[i]}→${conv[i]}`); chars[i] = conv[i]; }
    if (bad.size) { md = chars.join(''); fixes.push(`簡體字 ${[...bad].join('、')}`); }
  }
  for (const [a, b] of Object.entries(SAFE_TW)) if (md.includes(a)) { md = md.replaceAll(a, b); fixes.push(`${a}→${b}`); }
  // 不存在的連結:能對應到某一頁就改過去,否則拿掉方括號
  md = md.replace(/\[\[([^\]]+)\]\]/g, (m, n) => {
    if (n in linkNames) return m;
    const to = LINK_ALIAS[n] || Object.keys(linkNames).find((k) => n.startsWith(k));
    fixes.push(to ? `[[${n}]]→[[${to}]]` : `拿掉無效連結 ${n}`);
    return to ? `[[${to}]]` : n;
  });
  // 連到自己這一頁的、同一個名詞第二次以後的連結,拿掉方括號(只留第一次)
  const seen = new Set();
  let unlinkedCount = 0;
  md = md.replace(/\[\[([^\]]+)\]\]/g, (m, n) => {
    if (linkNames[n] === p.id || seen.has(n)) { unlinkedCount++; return n; }
    seen.add(n); return m;
  });
  if (unlinkedCount) fixes.push(`拿掉重複或連到自己的連結 ${unlinkedCount} 個`);
  // 名詞第一次出現時自動加 [[ ]](跳過段落標題、行內程式碼、已經有的連結;長的名詞先比)
  const linked = new Set([...md.matchAll(/\[\[([^\]]+)\]\]/g)].map((m) => m[1]));
  const names = Object.keys(linkNames).filter((n) => linkNames[n] !== p.id && n !== p.title && !linked.has(n)).sort((a, b) => b.length - a.length);
  const added = [];
  md = md.split('\n').map((line) => {
    if (/^#/.test(line)) return line;
    // 切成「可以加連結的文字」和「不能動的片段」
    const parts = line.split(/(`[^`]*`|\[\[[^\]]+\]\])/);
    for (let i = 0; i < parts.length; i += 2) {
      for (const n of names) {
        if (linked.has(n)) continue;
        let from = 0, at;
        // 包含這個名詞的較長名詞(例如「多頭自注意力」包含「注意力」)先遮起來,不要切開它
        const longer = Object.keys(linkNames).filter((L) => L.length > n.length && L.includes(n));
        const masked = () => longer.reduce((s, L) => s.replaceAll(L, '\u0000'.repeat(L.length)), parts[i]);
        while ((at = masked().indexOf(n, from)) >= 0) {
          const ascii = /^[A-Za-z0-9]/.test(n);
          if (ascii && (isAscii(parts[i][at - 1]) || isAscii(parts[i][at + n.length]))) { from = at + 1; continue; }
          if (parts[i][at - 1] === '[' || parts[i][at + n.length] === ']') { from = at + 1; continue; } // [批次, 通道, 高, 寬] 這種形狀寫法
          if (/[\[,]\s*$/.test(parts[i].slice(Math.max(0, at - 3), at)) && /^\s*[,\]]/.test(parts[i].slice(at + n.length))) { from = at + 1; continue; }
          // 不要切到已經加好的連結裡面
          const before = parts[i].slice(0, at);
          if ((before.match(/\[\[/g) || []).length > (before.match(/\]\]/g) || []).length) { from = at + 1; continue; }
          parts[i] = `${before}[[${n}]]${parts[i].slice(at + n.length)}`;
          linked.add(n); added.push(n);
          break;
        }
      }
    }
    return parts.join('');
  }).join('\n');
  if (added.length) fixes.push(`自動加連結 ${added.length} 個`);
  return { md, fixes };
}

// ---------- 自動檢查(和 wiki_gen.py 的 lint 相同) ----------
let s2t = null;
async function converter() {
  if (!s2t) { const m = await import('https://cdn.jsdelivr.net/npm/opencc-js@1.0.5/+esm'); s2t = m.Converter({ from: 'cn', to: 't' }); }
  return s2t;
}
// 台灣也這樣寫、OpenCC 卻會換成別的字(台→臺、群→羣、了→瞭、布→佈),不算簡體字
const OK_CHARS = new Set(['台', '群', '了', '布']);
const MAINLAND = {
  網絡: '網路', 模塊: '模組', 數據: '資料', 默認: '預設', 信息: '資訊', 代碼: '程式碼', 程序: '程式',
  實現: '實作', 支持: '支援', 運行: '執行', 算法: '演算法', 內存: '記憶體', 批量: '批次', 歸一化: '正規化',
  調用: '呼叫', 質量: '品質', 視頻: '影片', 軟件: '軟體', 硬件: '硬體', 屏幕: '螢幕', 鼠標: '滑鼠',
  激活值: '激活後的值', 卷積層數: '卷積層數量', 高效: '有效率',
  數組: '陣列', 文本: '文字', 識別: '辨識', 設置: '設定', 創建: '建立', 訪問: '存取', 概率: '機率',
};
export const LINT_SECTIONS = {
  block: { 一句話: [8, 45], 它在做什麼: [60, 220], 參數改了會怎樣: [8, 320], 形狀怎麼變: [40, 240], '在 PyTorch 裡': [40, 260], 常見用法: [25, 160] },
  term: { 一句話: [6, 45], 說明: [40, 220] },
  error: { 為什麼會這樣: [40, 220], 怎麼修: [20, 220] },
  template: { 一句話: [8, 50], 這個架構的重點: [80, 300], 資料怎麼流: [100, 450], 和原論文的差別: [50, 240] },
};
// 形狀(2 或 3 個數字相乘);4 個以上相乘的是參數量公式(例如 3×3×32×16),不當形狀檢查
const SHAPE_RE = /(?<![\d.]\s*[×xX*]\s*)(?<![\d.])\d+\s*[×xX*]\s*\d+(?:\s*[×xX*]\s*\d+)?(?!\s*[×xX*]\s*\d)(?![\d.])/g;
const normShape = (s) => s.replace(/\s/g, '').replace(/[xX*]/g, '×');
const nchars = (s) => s.replace(/[\s#*`[\]|>-]/g, '').length;
function splitSections(md) {
  const secs = {}, lead = []; let cur = null;
  for (const line of md.split('\n')) {
    const m = line.match(/^#{1,4}\s*(.+?)\s*$/);
    if (m) { cur = m[1].trim(); secs[cur] = []; continue; }
    (cur !== null ? secs[cur] : lead).push(line);
  }
  for (const k of Object.keys(secs)) secs[k] = secs[k].join('\n').trim();
  return [secs, lead.join('\n').trim()];
}

export async function lint(p, md, truncated, linkNames) {
  const facts = p.facts, issues = [];
  const add = (type, detail = '') => { if (!issues.some((i) => i.type === type && i.detail === detail)) issues.push({ type, detail }); };
  const conv = (await converter())(md);
  if (conv !== md) {
    const bad = conv.length === md.length ? [...new Set([...md].filter((c, i) => c !== conv[i] && !OK_CHARS.has(c)))].sort() : ['?'];
    if (bad.length) add('簡體字', bad.slice(0, 12).join('、'));
  }
  for (const [w, tw] of Object.entries(MAINLAND)) if (conv.includes(w)) add('大陸用語', `${w} → ${tw}`);
  const [secs, lead] = splitSections(md);
  const want = LINT_SECTIONS[p.kind];
  const miss = Object.keys(want).filter((h) => !(h in secs));
  const extra = Object.keys(secs).filter((h) => !(h in want));
  if (miss.length) add('缺段落', miss.join('、'));
  if (extra.length) add('多出段落', extra.join('、'));
  if (nchars(lead) > 0) add('有前言', lead.slice(0, 30));
  for (const [h, [lo, hi]] of Object.entries(want)) {
    if (h in secs) { const n = nchars(secs[h]); if (n < lo || n > hi) add('長度', `${h} ${n} 字(建議 ${lo}~${hi})`); }
  }
  const linked = [...md.matchAll(/\[\[([^\]]+)\]\]/g)].map((m) => m[1]);
  for (const n of linked) if (!(n in linkNames)) add('連結不存在', n);
  // 段落標題(例如「形狀怎麼變」)、行內程式碼、[批次, 通道, 高, 寬] 這種形狀寫法裡的名詞不算
  let plain = md.replace(/^#.*$/gm, '').replace(/\[\[[^\]]+\]\]/g, '').replace(/`[^`]*`/g, '').replace(/\[[^[\]]*,[^[\]]*\]/g, '');
  const unlinked = [];
  for (const n of Object.keys(linkNames).sort((a, b) => b.length - a.length)) { // 先比長的,「全域平均池化」不會再被算成「池化」
    if (plain.includes(n)) {
      if (linkNames[n] !== p.id && !linked.includes(n) && n !== p.title) unlinked.push(n);
      plain = plain.replaceAll(n, ' ');
    }
  }
  if (unlinked.length) add('名詞沒加連結', unlinked.slice(0, 8).join('、'));
  if (md.includes('```')) add('自己寫了程式碼區塊');
  for (const m of md.matchAll(/\[\s*\d+\s*(?:,\s*\d+\s*){1,3}\]/g)) add('PyTorch 形狀寫了具體批次', m[0].replace(/\s/g, '')); // 事實裡一律寫 [B, ...]
  const allowed = new Set();
  for (const m of facts.matchAll(SHAPE_RE)) {
    const s = normShape(m[0]); allowed.add(s);
    const parts = s.split('×'); if (parts.length === 3) allowed.add(parts.slice(0, 2).join('×'));
  }
  // 只拿掉千分位逗號(1,600 → 1600);「維度 768,12 個頭」這種列舉的逗號不能拿掉,不然會黏成 76812
  const factNums = new Set(facts.replace(/(\d),(?=\d{3}(?!\d))/g, '$1').match(/\d+/g) || []);
  for (const n of factNums) allowed.add(`${n}×${n}`); // 例如「卷積核大小 5」寫成 5×5
  for (const m of md.matchAll(SHAPE_RE)) {
    const s = normShape(m[0]);
    if (allowed.has(s)) continue;
    // 參數量的算式(例如 256×120 + 120、17 × 32 = 544):每個數字都在事實裡就不算編造
    const formula = /^\s*[+=]/.test(md.slice(m.index + m[0].length)) && s.split('×').every((n) => factNums.has(n));
    if (!formula) add('事實裡沒有的形狀', s);
  }
  for (const m of md.matchAll(/\d{1,3}(?:,\d{3})+(?!\d)|\d{3,}/g)) if (!factNums.has(m[0].replaceAll(',', ''))) add('事實裡沒有的數字', m[0]);
  for (const m of md.matchAll(/(?<!\d)(19[5-9]\d|20[0-2]\d)(?!\d)/g)) if (!facts.includes(m[1])) add('事實裡沒有的年份', m[1]);
  for (const n of new Set(md.match(/nn\.\w+/g) || [])) if (!facts.includes(n)) add('事實裡沒有的 PyTorch 寫法', n);
  if ((md.match(/[A-Za-z]/g) || []).length > 0.45 * Math.max(1, nchars(md))) add('英文太多');
  if (truncated) add('可能被截斷', '輸出達到長度上限');
  return issues;
}

// ---------- 寫進 wiki.json(和 Colab 版的存檔格相同) ----------
const stamp = () => { const d = new Date(); const z = (n) => String(n).padStart(2, '0'); return `${d.getFullYear()}-${z(d.getMonth() + 1)}-${z(d.getDate())} ${z(d.getHours())}:${z(d.getMinutes())}`; };

export function startRound(wiki, facts, pr, version, model) {
  wiki ||= { app: 'dl-arch-toy', kind: 'llm-wiki', version: 1, pages: {}, prompts: {}, rounds: [] };
  wiki.linkNames = facts.linkNames;
  wiki.factsHash = facts.hash;
  wiki.prompts[version] ||= { system: pr.system, templates: pr.templates, created: stamp() };
  const round = { round: wiki.rounds.length + 1, date: stamp(), promptVersion: version, model, runtime: 'Ollama(本機)', pages: [], lint: {}, clean: 0, minutes: 0 };
  wiki.rounds.push(round);
  return { wiki, round, t0: performance.now() };
}

export function addResult(ctx, p, md, issues, autoFixed = []) {
  const { wiki, round } = ctx;
  const old = wiki.pages[p.id];
  const history = old ? [...(old.history || []), Object.fromEntries(['md', 'promptVersion', 'round', 'model', 'lint', 'review'].filter((k) => k in old).map((k) => [k, old[k]]))] : [];
  wiki.pages[p.id] = { id: p.id, kind: p.kind, title: p.title, md, promptVersion: round.promptVersion, round: round.round, model: round.model, factsHash: p.hash, lint: issues, review: { status: 'pending' }, history };
  if (autoFixed.length) wiki.pages[p.id].autoFixed = autoFixed; // 程式自動修正了什麼(報告要能分辨哪些是 LLM 寫的)
  if (p.paper) wiki.pages[p.id].paper = p.paper; // 範本導覽的論文連結(來自事實,不是 LLM 寫的)
  if (!round.pages.includes(p.id)) round.pages.push(p.id);
  const lints = round.pages.map((id) => wiki.pages[id].lint || []);
  round.lint = {};
  for (const l of lints) for (const t of new Set(l.map((i) => i.type))) round.lint[t] = (round.lint[t] || 0) + 1;
  round.clean = lints.filter((l) => !l.length).length;
  round.minutes = Math.round((performance.now() - ctx.t0) / 6000) / 10;
}
