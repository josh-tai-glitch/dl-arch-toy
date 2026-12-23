// 視覺化:色彩、特徵圖、形狀方塊、細節面板、折線圖
import { BLOCKS, fmtShape } from './blocks.js';

const VIR = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
export function viridis(t) {
  t = Math.max(0, Math.min(1, t)) * (VIR.length - 1);
  const i = Math.min(VIR.length - 2, Math.floor(t)), f = t - i;
  return VIR[i].map((v, k) => Math.round(v + (VIR[i + 1][k] - v) * f));
}
export function diverging(t) { // t ∈ [-1, 1]:藍—白—紅
  t = Math.max(-1, Math.min(1, t));
  return t < 0 ? [Math.round(255 * (1 + t)), Math.round(255 * (1 + t)), 255] : [255, Math.round(255 * (1 - t)), Math.round(255 * (1 - t))];
}
export const gray = (t) => { const v = Math.round(Math.max(0, Math.min(1, t)) * 255); return [v, v, v]; };

export function range(data, get = (i) => data[i], n = data.length) {
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < n; i++) { const v = get(i); if (v < mn) mn = v; if (v > mx) mx = v; }
  return [mn, mx];
}

// 畫一張 H×W 的圖;get(i, j) 取值
export function drawGrid(canvas, H, W, get, { cmap = gray, min, max, size } = {}) {
  if (min === undefined || max === undefined) {
    [min, max] = range(null, (k) => get(Math.floor(k / W), k % W), H * W);
  }
  const span = max - min || 1;
  const off = document.createElement('canvas');
  off.width = W; off.height = H;
  const octx = off.getContext('2d');
  const img = octx.createImageData(W, H);
  for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
    const c = cmap === diverging ? diverging(get(i, j) / (Math.max(Math.abs(min), Math.abs(max)) || 1)) : cmap((get(i, j) - min) / span);
    const o = (i * W + j) * 4;
    img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  if (size) { canvas.width = size[0]; canvas.height = size[1]; }
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
}

function el(tag, cls, html) { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; }

// ---------- (a) 形狀方塊 ----------
function drawCuboid(cv, shape, active, error) {
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  const fill = error ? '#f6c9c9' : active ? '#ffd27a' : '#cfe0f5';
  const edge = error ? '#c0392b' : active ? '#c47f00' : '#4a6fa5';
  ctx.lineWidth = 1.2; ctx.strokeStyle = edge;
  const cx = cv.width / 2, cy = cv.height / 2;
  if (!shape) { ctx.fillStyle = '#eee'; ctx.fillRect(cx - 15, cy - 15, 30, 30); return; }
  if (shape.length === 3) {
    const [H, W, C] = shape;
    const h = Math.min(56, 7 * Math.sqrt(H)), o = Math.min(18, 3.2 * Math.sqrt(W)), t = Math.min(44, 4 + 6 * Math.log2(C + 1));
    const x0 = cx - (t + o) / 2, y0 = cy - (h - o) / 2;
    ctx.fillStyle = fill;
    ctx.beginPath(); ctx.rect(x0, y0, t, h); ctx.fill(); ctx.stroke();
    ctx.fillStyle = shade(fill, -18);
    ctx.beginPath(); ctx.moveTo(x0 + t, y0); ctx.lineTo(x0 + t + o, y0 - o); ctx.lineTo(x0 + t + o, y0 + h - o); ctx.lineTo(x0 + t, y0 + h); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = shade(fill, 14);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0 + o, y0 - o); ctx.lineTo(x0 + t + o, y0 - o); ctx.lineTo(x0 + t, y0); ctx.closePath(); ctx.fill(); ctx.stroke();
  } else if (shape.length === 2) {
    const [N, D] = shape;
    const h = Math.min(58, 4 + 3.4 * N), w = Math.min(54, 6 + 6 * Math.log2(D));
    const x0 = cx - w / 2, y0 = cy - h / 2;
    ctx.fillStyle = fill; ctx.fillRect(x0, y0, w, h); ctx.strokeRect(x0, y0, w, h);
    if (N <= 24) { ctx.beginPath(); for (let i = 1; i < N; i++) { ctx.moveTo(x0, y0 + (h * i) / N); ctx.lineTo(x0 + w, y0 + (h * i) / N); } ctx.globalAlpha = 0.5; ctx.stroke(); ctx.globalAlpha = 1; }
  } else {
    const h = Math.min(60, 6 + 6 * Math.log2(shape[0] + 1));
    ctx.fillStyle = fill; ctx.fillRect(cx - 5, cy - h / 2, 10, h); ctx.strokeRect(cx - 5, cy - h / 2, 10, h);
  }
}
function shade(hex, amt) {
  const n = parseInt(hex.slice(1), 16);
  const c = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => Math.max(0, Math.min(255, v + amt)));
  return `rgb(${c.join(',')})`;
}

export function renderStrip(container, items, current, onClick) {
  container.innerHTML = '';
  items.forEach((it, idx) => {
    if (idx > 0) container.appendChild(el('div', 'strip-arrow', '→'));
    const box = el('div', 'strip-item' + (idx === current ? ' active' : ''));
    const cv = document.createElement('canvas'); cv.width = 84; cv.height = 70;
    drawCuboid(cv, it.shape, idx === current, false);
    box.appendChild(cv);
    box.appendChild(el('div', 'strip-name', it.label));
    box.appendChild(el('div', 'strip-shape', fmtShape(it.shape)));
    if (it.group) box.appendChild(el('div', 'strip-group', it.group));
    box.onclick = () => onClick(idx);
    container.appendChild(box);
  });
  const act = container.querySelector('.active');
  if (act) act.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}

// 類別名稱(預測長條圖用);由 app 依任務設定
let CLASS_NAMES = null;
export function setClassNames(names) { CLASS_NAMES = names; }

// 彩色圖(高×寬×3,數值 0~1)畫成一般的彩色圖片
export function drawRGB(cv, H, W, data, size = [168, 168]) {
  const tmp = document.createElement('canvas'); tmp.width = W; tmp.height = H;
  const tc = tmp.getContext('2d'), im = tc.createImageData(W, H);
  for (let i = 0; i < H * W; i++) {
    for (let c = 0; c < 3; c++) im.data[i * 4 + c] = Math.max(0, Math.min(255, data[i * 3 + c] * 255));
    im.data[i * 4 + 3] = 255;
  }
  tc.putImageData(im, 0, 0);
  cv.width = size[0]; cv.height = size[1];
  const ctx = cv.getContext('2d'); ctx.imageSmoothingEnabled = false;
  ctx.drawImage(tmp, 0, 0, size[0], size[1]);
}

// ---------- (b) 細節面板 ----------
export function renderDetail(container, { node, act, extra = {} }) {
  container.innerHTML = '';
  if (!act) { container.appendChild(el('div', 'muted', '這一層還沒有結果。')); return; }
  const def = BLOCKS[node.type];
  const { shape, data } = act;
  const [mn, mx] = range(data);
  let mean = 0; for (const v of data) mean += v; mean /= data.length;
  container.appendChild(el('div', 'detail-head', `<b>${def.label}</b> 輸出 ${fmtShape(shape)} <span class="muted">最小 ${mn.toFixed(2)}・最大 ${mx.toFixed(2)}・平均 ${mean.toFixed(2)}</span>`));
  if (def.note) container.appendChild(el('div', 'note', def.note));

  if (shape.length === 3) {
    const [H, W, C] = shape;
    const show = Math.min(C, 32);
    const rgbIn = node.type === 'ImageInput' && C === 3;
    container.appendChild(el('div', 'muted small', rgbIn ? '彩色圖片:左邊是原圖,右邊是拆開的紅、綠、藍 3 個通道。越亮代表數值越大。'
      : C === 1 ? '一張圖(高×寬)。越亮代表數值越大。' : `每一格是一張特徵圖,對應一個通道。共 ${C} 張${C > show ? `,只顯示前 ${show} 張` : ''}。每張各自調整亮度,越亮代表數值越大。`));
    const grid = el('div', 'fmap-grid');
    const sz = C === 1 ? 168 : rgbIn ? 120 : H >= 14 ? 72 : 56;
    if (rgbIn) {
      const cell = el('div', 'fmap'), cv = document.createElement('canvas');
      drawRGB(cv, H, W, data, [sz, sz]);
      cell.appendChild(cv); cell.appendChild(el('div', 'fmap-cap', '原圖'));
      grid.appendChild(cell);
    }
    for (let c = 0; c < show; c++) {
      const cell = el('div', 'fmap');
      const cv = document.createElement('canvas');
      drawGrid(cv, H, W, (i, j) => data[(i * W + j) * C + c], { size: [sz, sz] });
      cell.appendChild(cv);
      const name = rgbIn ? ['紅', '綠', '藍'][c] : act.filterNames && act.filterNames[c];
      cell.appendChild(el('div', 'fmap-cap', name ? name : `#${c + 1}`));
      grid.appendChild(cell);
    }
    container.appendChild(grid);
  } else if (shape.length === 2) {
    const [N, D] = shape;
    if (act.attn) renderAttention(container, act, extra);
    container.appendChild(el('div', 'muted small', `序列:每一列是一個 token(共 ${N} 個),每一欄是一個維度(共 ${D} 維)。紅色是正數、藍色是負數。`));
    const cv = document.createElement('canvas');
    drawGrid(cv, N, D, (i, j) => data[i * D + j], { cmap: diverging, size: [Math.min(520, Math.max(160, D * 8)), Math.min(260, Math.max(60, N * 10))] });
    cv.className = 'heat';
    container.appendChild(cv);
  } else {
    const D = shape[0];
    const isProb = node.type === 'Softmax';
    const names = isProb && CLASS_NAMES && CLASS_NAMES.length === D ? CLASS_NAMES : null;
    container.appendChild(el('div', 'muted small', isProb ? '模型認為每一類的機率。最長的那條就是它的答案。' : `一長條 ${D} 個數字。`));
    if (D <= 64) {
      const bars = el('div', 'bars');
      const scale = Math.max(Math.abs(mn), Math.abs(mx)) || 1;
      let best = 0; for (let i = 1; i < D; i++) if (data[i] > data[best]) best = i;
      for (let i = 0; i < D; i++) {
        const v = data[i];
        const row = el('div', 'bar-row' + (isProb && i === best ? ' best' : ''));
        row.appendChild(el('span', 'bar-lab', names ? names[i] : isProb ? `${i}` : `${i + 1}`));
        const track = el('span', 'bar-track');
        const bar = el('span', 'bar ' + (v < 0 ? 'neg' : 'pos'));
        bar.style.width = `${(Math.abs(v) / scale) * 100}%`;
        track.appendChild(bar); row.appendChild(track);
        row.appendChild(el('span', 'bar-val', isProb ? `${(v * 100).toFixed(1)}%` : v.toFixed(2)));
        bars.appendChild(row);
      }
      container.appendChild(bars);
      if (isProb && extra.onAnswer) renderLoss(container, data, names, best, extra);
    } else {
      const cv = document.createElement('canvas');
      drawGrid(cv, 1, D, (i, j) => data[j], { cmap: diverging, size: [Math.min(520, D * 2), 24] });
      cv.className = 'heat';
      container.appendChild(cv);
    }
  }
}

function renderAttention(container, act, extra) {
  const { heads, n, weights } = act.attn;
  const box = el('div', 'attn-box');
  const head = el('div', 'muted small', `注意力權重:第 i 列表示第 i 個 token 分配給每個 token 的注意力(每列加起來 = 1)。共 ${heads} 個頭,點按鈕切換。`);
  box.appendChild(head);
  const btns = el('div', 'seg');
  const cv = document.createElement('canvas'); cv.className = 'heat';
  const draw = (h) => {
    drawGrid(cv, n, n, (i, j) => weights[h * n * n + i * n + j], { cmap: viridis, min: 0, max: undefined, size: [Math.min(260, n * 12), Math.min(260, n * 12)] });
    [...btns.children].forEach((b, k) => b.classList.toggle('on', k === h));
  };
  for (let h = 0; h < heads; h++) { const b = el('button', '', `頭 ${h + 1}`); b.onclick = () => draw(h); btns.appendChild(b); }
  box.appendChild(btns); box.appendChild(cv);
  container.appendChild(box);
  draw(extra.head || 0);
}

// ---------- 折線圖 ----------
// Softmax 下方的 loss 說明:單張圖片的交叉熵 = −ln(正確答案那一類的機率)
const fmtP = (p) => (p >= 0.01 ? p.toFixed(3) : p >= 1e-4 ? p.toPrecision(2) : p.toExponential(1));
function renderLoss(container, data, names, best, { answer, onAnswer }) {
  const D = data.length, lnD = Math.log(D);
  const box = el('div', 'loss-box');
  const sel = document.createElement('select');
  const unk = document.createElement('option'); unk.value = ''; unk.textContent = '不知道'; sel.appendChild(unk);
  for (let i = 0; i < D; i++) { const o = document.createElement('option'); o.value = i; o.textContent = names ? names[i] : `${i}`; sel.appendChild(o); }
  // 選單節點固定不動,只改旁邊的文字(保留焦點、不打斷資料流動畫)
  const pre = document.createElement('span'), mid = document.createElement('span'), val = document.createElement('b');
  const head = el('div', 'loss-line'), note = el('div', 'muted small');
  head.append(pre, sel, mid, val);
  box._update = (ans) => {
    const known = ans != null && ans >= 0 && ans < D;
    const k = known ? ans : best;
    sel.value = known ? String(ans) : '';
    const raw = data[k], p = Math.max(raw, 1e-7), loss = -Math.log(p);
    pre.textContent = '正確答案 ';
    mid.textContent = `${known ? '' : `(先用機率最高的「${names ? names[k] : k}」示範)`}:模型給它的機率 ${raw >= 0.001 ? (raw * 100).toFixed(1) + '%' : fmtP(raw)} → loss = −ln(${fmtP(p)}) ≈ `;
    val.textContent = loss.toFixed(3);
    const tip = loss < 0.1 ? '給這一類的機率接近 100%,loss 接近 0。'
      : loss > lnD ? `給這一類的機率低於每類平分的 1/${D}(約 ${(100 / D).toFixed(1)}%),也就是 loss 大於 ln ${D} ≈ ${lnD.toFixed(2)},比完全亂猜還差。`
      : '機率越接近 100%,loss 越接近 0。';
    note.textContent = `${known ? '' : '這張圖不知道正確答案,可以從選單選。'}${tip}${raw < 1e-7 ? '(機率太小,用 0.0000001 代替,避免 ln 0 變成無限大。)' : ''}訓練就是一直調整權重,讓很多張圖片的這個數字平均變小;③ 訓練的 loss 曲線就是這種平均。`;
  };
  sel.onchange = () => {
    const i = sel.value === '' ? null : Number(sel.value);
    onAnswer(i);
    document.querySelectorAll('.loss-box').forEach((b) => b._update && b._update(i)); // 資料流和訓練頁兩個面板同步
  };
  box.append(head, note);
  box._update(answer);
  container.appendChild(box);
}

export function lineChart(cv, series, { yMax, yMin = 0, xMax, title } = {}) {
  const ctx = cv.getContext('2d');
  // 依畫面上的實際大小畫(高解析度螢幕也清楚);畫布被藏起來時就用原本的尺寸
  const cw = cv.clientWidth, ch = cv.clientHeight, dpr = window.devicePixelRatio || 1;
  if (cw && ch) {
    if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) { cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  } else ctx.setTransform(1, 0, 0, 1, 0, 0);
  const W = cw && ch ? cw : cv.width, H = cw && ch ? ch : cv.height, L = 36, B = 22, T = 34, R = 10;
  ctx.clearRect(0, 0, W, H);
  const pts = series.flatMap((s) => s.pts);
  const xm = xMax ?? Math.max(1, ...pts.map((p) => p[0]));
  const ym = yMax ?? Math.max(1e-6, ...pts.map((p) => p[1])) * 1.1; // 上方留空間,線不會貼頂
  ctx.strokeStyle = '#bbb'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(L, T); ctx.lineTo(L, H - B); ctx.lineTo(W - R, H - B); ctx.stroke();
  ctx.fillStyle = '#666'; ctx.font = '11px sans-serif';
  ctx.fillText(ym.toFixed(2), 2, T + 4); ctx.fillText(yMin.toFixed(1), 2, H - B);
  ctx.fillText(`${xm}`, W - R - 14, H - 6); ctx.fillText('0', L, H - 6);
  if (title) ctx.fillText(title, L + 4, 12);
  const X = (x) => L + (x / xm) * (W - L - R), Y = (y) => H - B - ((y - yMin) / (ym - yMin)) * (H - B - T);
  // 圖例放在標題下方、圖表區外面,不會壓到線
  let lx = L + 4;
  series.forEach((s) => {
    ctx.fillStyle = s.color; ctx.fillRect(lx, 20, 12, 3);
    ctx.fillStyle = '#555'; ctx.fillText(s.label, lx + 16, 26);
    lx += 16 + ctx.measureText(s.label).width + 14;
  });
  series.forEach((s) => {
    ctx.strokeStyle = s.color; ctx.fillStyle = s.color; ctx.lineWidth = 2;
    ctx.beginPath(); s.pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)))); ctx.stroke();
    if (s.dots) s.pts.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(X(x), Y(y), 2.5, 0, 7); ctx.fill(); });
  });
  return { X, Y };
}
