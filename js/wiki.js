// LLM Wiki:讀取 wiki/wiki.json、把 Markdown 轉成 HTML、點 [[名詞]] 跳出小卡。主畫面和審稿頁共用。
export const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

let WIKI = null;
let OPTS = { approvedOnly: true };

export async function loadWiki() {
  try {
    const r = await fetch('wiki/wiki.json', { cache: 'no-store' });
    if (!r.ok) return null;
    const j = await r.json();
    if (j && j.kind === 'llm-wiki') WIKI = j;
  } catch (_) { /* 還沒有 wiki.json */ }
  return WIKI;
}
export const wikiData = () => WIKI;
export function setWiki(w) { WIKI = w; }

// 主畫面只用人工檢查通過的頁;審稿頁可以看全部
export function wikiPage(id, all = !OPTS.approvedOnly) {
  const p = WIKI && WIKI.pages && WIKI.pages[id];
  if (!p) return null;
  return all || p.review?.status === 'ok' ? p : null;
}
export const linkTarget = (name) => WIKI?.linkNames?.[name] || null;

// ---------- Markdown(只支援說明頁會用到的部分) ----------
export function inline(s) {
  return esc(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
    .replace(/\[\[([^\]]+)\]\]/g, (_, n) => `<a class="wlink${linkTarget(n) ? '' : ' broken'}" data-link="${n}" href="#">${n}</a>`);
}
export function mdToHtml(md, { headingTag = 'h4' } = {}) {
  const out = [];
  let list = null, para = [];
  const flushPara = () => { if (para.length) out.push(`<p>${inline(para.join(''))}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join('')}</${list.tag}>`); list = null; };
  for (const raw of String(md || '').split('\n')) {
    const line = raw.trim();
    let m;
    if (!line) { flushPara(); flushList(); continue; }
    if ((m = line.match(/^#{1,4}\s*(.+)$/))) { flushPara(); flushList(); out.push(`<${headingTag}>${inline(m[1])}</${headingTag}>`); continue; }
    if ((m = line.match(/^(?:[-*•]|\d+[.)、])\s+(.*)$/))) {
      flushPara();
      const tag = /^\d/.test(line) ? 'ol' : 'ul';
      if (!list || list.tag !== tag) { flushList(); list = { tag, items: [] }; }
      list.items.push(m[1]); continue;
    }
    if (list) { list.items[list.items.length - 1] += line; continue; }
    para.push(line);
  }
  flushPara(); flushList();
  return out.join('');
}
// 依「## 標題」切段
export function sections(md) {
  const secs = {}; let cur = null;
  for (const line of String(md || '').split('\n')) {
    const m = line.match(/^#{1,4}\s*(.+?)\s*$/);
    if (m) { cur = m[1].trim(); secs[cur] = []; continue; }
    if (cur) secs[cur].push(line);
  }
  for (const k of Object.keys(secs)) secs[k] = secs[k].join('\n').trim();
  return secs;
}
export const shortModel = (m) => String(m || '').split('/').pop().replace(/^qwen(\d(?:\.\d)?):(\d+)b$/i, 'Qwen$1-$2B');
export function sourceTag(p) {
  return `LLM Wiki:${esc(shortModel(p.model))} 產生(prompt ${esc(p.promptVersion)}),人工檢查通過`;
}

// 每種頁面在小卡裡顯示的段落
const CARD_SECS = {
  term: ['一句話', '說明'], block: ['一句話', '它在做什麼'], error: ['為什麼會這樣', '怎麼修'],
  template: ['一句話', '這個架構的重點', '資料怎麼流', '和原論文的差別'],
};
export function cardHTML(p) {
  const s = sections(p.md);
  const want = CARD_SECS[p.kind] || Object.keys(s);
  let body = want.filter((h) => s[h]).map((h, i) => (h === '一句話' && i === 0 ? `<p class="lead">${inline(s[h])}</p>` : `<h4>${esc(h)}</h4>${mdToHtml(s[h])}`)).join('');
  if (p.paper) body += `<h4>論文</h4><p>${esc(p.paper.authors)},〈<a href="${esc(p.paper.url)}" target="_blank" rel="noopener">${esc(p.paper.title)}</a>〉,${esc(p.paper.venue)},${p.paper.year} 年。</p>`;
  return body || mdToHtml(p.md);
}

// ---------- 小卡 ----------
let card = null;
const stack = [];
function ensureCard() {
  if (card) return card;
  card = document.createElement('div');
  card.id = 'wiki-card'; card.hidden = true;
  document.body.appendChild(card);
  document.addEventListener('mousedown', (e) => { if (!card.hidden && !card.contains(e.target) && !e.target.closest('.wlink,[data-card]')) hideCard(); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hideCard(); });
  return card;
}
export function hideCard() { if (card) card.hidden = true; stack.length = 0; }

export function showCard(anchor, id, { extra = '' } = {}) {
  const c = ensureCard();
  const p = id && wikiPage(id);
  const kindLabel = { term: '名詞', block: '積木', error: '為什麼會出錯', template: '範本導覽' }[p?.kind] || '';
  let html;
  if (p) {
    html = `<div class="wc-head"><span class="wc-kind">${kindLabel}</span><b>${esc(p.title)}</b>${stack.length ? '<button class="link wc-back">← 返回</button>' : ''}<button class="wc-x" title="關閉">✕</button></div>
      <div class="wc-body">${extra}${cardHTML(p)}</div><div class="wc-tag">${OPTS.approvedOnly ? sourceTag(p) : `第 ${p.round} 輪・prompt ${esc(p.promptVersion)}・${p.review?.status === 'ok' ? '已通過' : p.review?.status === 'rejected' ? '已退回' : '待審'}`}</div>`;
  } else {
    html = `<div class="wc-head"><b>${esc(id ? id.split(':').pop() : '')}</b><button class="wc-x" title="關閉">✕</button></div><div class="wc-body muted">這一頁的說明還沒完成。</div>`;
  }
  c.innerHTML = html;
  c.hidden = false;
  c.querySelector('.wc-x').onclick = hideCard;
  const back = c.querySelector('.wc-back');
  if (back) back.onclick = () => { stack.pop(); const prev = stack.pop(); showCard(anchor, prev); };
  stack.push(id);
  // 放在按下的位置附近,不超出視窗
  const r = anchor.getBoundingClientRect();
  const w = Math.min(380, window.innerWidth - 16);
  c.style.width = `${w}px`;
  let left = Math.min(Math.max(8, r.left), window.innerWidth - w - 8);
  c.style.left = `${left + window.scrollX}px`;
  const h = c.offsetHeight;
  let top = r.bottom + 6;
  if (top + h > window.innerHeight - 8) top = Math.max(8, r.top - h - 6);
  c.style.top = `${top + window.scrollY}px`;
}

// 從按鈕開一張新的小卡(不保留返回紀錄)
export function openCard(anchor, id, opts) { stack.length = 0; showCard(anchor, id, opts); }

// 點 [[名詞]] 連結就開小卡
export function initWikiLinks(opts = {}) {
  OPTS = { ...OPTS, ...opts };
  document.addEventListener('click', (e) => {
    const a = e.target.closest('.wlink');
    if (!a) return;
    e.preventDefault();
    if (a.closest('#wiki-card')) { showCard(a, linkTarget(a.dataset.link)); return; }
    stack.length = 0;
    showCard(a, linkTarget(a.dataset.link));
  });
}
