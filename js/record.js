// 訓練紀錄:每個 epoch 的權重和成績。可以匯出、匯入,也可以來自 Colab(PyTorch)訓練的結果
export function b64FromF32(arr) {
  const u8 = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}
export function f32FromB64(b64) {
  const s = atob(b64), u8 = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
  return new Float32Array(u8.buffer);
}

// 半精度(float16):範例檔用,大小減半,視覺化看不出差別
function f32ToF16(f) {
  const out = new Uint16Array(f.length), fv = new Float32Array(1), iv = new Uint32Array(fv.buffer);
  for (let i = 0; i < f.length; i++) {
    fv[0] = f[i];
    const x = iv[0], sign = (x >>> 16) & 0x8000, exp = ((x >>> 23) & 0xff) - 127 + 15;
    let mant = x & 0x7fffff;
    if (exp <= 0) { // 次正規數或 0
      if (exp < -10) { out[i] = sign; continue; }
      mant = (mant | 0x800000) >> (1 - exp);
      out[i] = sign | ((mant + 0x1000) >> 13);
    } else if (exp >= 31) out[i] = sign | 0x7c00;
    else out[i] = sign | Math.min(0x7c00, (exp << 10) + ((mant + 0x1000) >> 13)); // 進位會加到指數
  }
  return out;
}
function f16ToF32(h) {
  const out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const v = h[i], s = v & 0x8000 ? -1 : 1, e = (v >> 10) & 0x1f, m = v & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}
function bytesB64(u8) { let s = ''; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000)); return btoa(s); }
function b64Bytes(b64) { const s = atob(b64), u8 = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i); return u8; }
function decodeW(w) { return w.dtype === 'f16' ? f16ToF32(new Uint16Array(b64Bytes(w.data).buffer)) : f32FromB64(w.data); }
function encodeW(data, half) {
  if (!half) return { data: b64FromF32(data) };
  const h = f32ToF16(data);
  return { dtype: 'f16', data: bytesB64(new Uint8Array(h.buffer)) };
}

// 檔案 → 統一格式;rt 必須已經依照紀錄裡的架構建好
// 回傳 { hist:[{epoch, weights, loss, acc, valLoss, valAcc}], teach, error? }
export function decodeRecord(rec, rt) {
  if (!rec || rec.kind !== 'training-record' || !Array.isArray(rec.epochs) || !rec.epochs.length) return { error: '這不是訓練紀錄檔。' };
  const layout = rt.weightLayout();
  const expect = layout.flatMap((n) => n.shapes);
  if (rec.format === 'pytorch' && rt.permIssue) return { error: rt.permIssue };
  const hist = [];
  for (const ep of rec.epochs) {
    let ws = ep.weights.map((w) => ({ shape: w.shape, data: decodeW(w), name: w.name }));
    if (ws.length !== expect.length) return { error: `權重數量對不上:紀錄裡有 ${ws.length} 組,這個架構需要 ${expect.length} 組。請確認是用同一個架構訓練的。` };
    if (rec.format === 'pytorch') {
      const out = [];
      let k = 0;
      for (const node of layout) {
        const part = ws.slice(k, k + node.shapes.length);
        k += node.shapes.length;
        const conv = torchToTf(node, part);
        if (conv.error) return conv;
        out.push(...conv);
      }
      ws = out;
    }
    for (let i = 0; i < ws.length; i++) {
      if (ws[i].shape.join() !== expect[i].join()) {
        const who = layout.find((n, j) => layout.slice(0, j + 1).reduce((a, b) => a + b.shapes.length, 0) > i);
        return { error: `第 ${i + 1} 組權重的形狀是 ${ws[i].shape.join('×')},但這個架構(${who ? who.type : '?'})需要 ${expect[i].join('×')}。${ws[i].name ? `(PyTorch 名稱:${ws[i].name})` : ''}` };
      }
    }
    hist.push({ epoch: ep.epoch, weights: ws.map(({ shape, data }) => ({ shape, data })), loss: ep.loss, acc: ep.acc, valLoss: ep.valLoss, valAcc: ep.valAcc, confusion: ep.confusion || null });
  }
  hist.sort((a, b) => a.epoch - b.epoch);
  hist.forEach((h, i) => { h.epoch = i; });
  const teach = {};
  if (Array.isArray(rec.teach)) rec.teach.forEach((names, i) => { if (names && rt.canon[i]) teach[rt.canon[i]] = names; });
  return { hist, teach };
}

// 統一格式 → 檔案
export function encodeRecord({ hist, teach, meta, task, samples }, rt, graphJSON, { half = false } = {}) {
  return {
    app: 'dl-arch-toy', kind: 'training-record', version: 2, format: 'tfjs', task, samples,
    source: meta.source, created: meta.created || new Date().toISOString(), hp: meta.hp, dataset: meta.dataset,
    sig: rt.sig, graph: graphJSON,
    teach: rt.canon.map((id) => (teach && teach[id]) || null),
    epochs: hist.map((h) => ({
      epoch: h.epoch, loss: h.loss, acc: h.acc, valLoss: h.valLoss, valAcc: h.valAcc, confusion: h.confusion || undefined,
      weights: h.weights.map((w) => ({ shape: w.shape, ...encodeW(w.data, half) })),
    })),
  };
}

// 展示樣本:uint8(高×寬×通道)→ 0~1 的浮點數
export function decodeSamples(s) {
  if (!s || !s.images || !Array.isArray(s.labels)) return null;
  const u8 = b64Bytes(s.images), f = new Float32Array(u8.length);
  for (let i = 0; i < u8.length; i++) f[i] = u8[i] / 255;
  const per = s.shape[0] * s.shape[1] * s.shape[2];
  if (f.length !== per * s.labels.length) return null;
  return { shape: s.shape, n: s.labels.length, per, images: f, labels: s.labels };
}

// 用紀錄裡附的測試圖片(或展示樣本的前幾張),比對網站和 PyTorch 算出的機率
export function runCheck(rec, rt, samples) {
  if (!rec.check || !rec.check.probs) return null;
  const n = rec.check.probs.length;
  let imgs = null;
  if (rec.check.images) imgs = f32FromB64(rec.check.images);
  else if (samples && samples.n >= n) imgs = samples.images.subarray(0, n * samples.per);
  if (!imgs) return null;
  const ours = rt.predictBatch(imgs, n);
  if (!ours) return null;
  let maxDiff = 0, agree = 0;
  const arg = (a) => a.indexOf(Math.max(...a));
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < rec.check.probs[i].length; k++) maxDiff = Math.max(maxDiff, Math.abs(ours[i][k] - rec.check.probs[i][k]));
    if (arg(ours[i]) === arg(rec.check.probs[i])) agree++;
  }
  const lastW = rec.epochs[rec.epochs.length - 1].weights || [];
  return { n, maxDiff, agree, half: lastW.some((w) => w.dtype === 'f16') };
}

// ---------- PyTorch → TF.js 權重轉換 ----------
function strides(shape) { const s = new Array(shape.length).fill(1); for (let i = shape.length - 2; i >= 0; i--) s[i] = s[i + 1] * shape[i + 1]; return s; }
function permuteAxes({ shape, data }, axes) {
  const outShape = axes.map((a) => shape[a]);
  const is = strides(shape), os = strides(outShape), out = new Float32Array(data.length);
  for (let o = 0; o < data.length; o++) {
    let r = o, src = 0;
    for (let d = 0; d < axes.length; d++) { const q = Math.floor(r / os[d]); r -= q * os[d]; src += q * is[axes[d]]; }
    out[o] = data[src];
  }
  return { shape: outShape, data: out };
}
const T2 = (w) => permuteAxes(w, [1, 0]);
const OIHW = (w) => permuteAxes(w, [2, 3, 1, 0]); // [out,in,kh,kw] → [kh,kw,in,out];轉置卷積 [in,out,kh,kw] → [kh,kw,out,in]
function permRows({ shape, data }, P) { // TF 第 i 列 = 原本第 P[i] 列
  const [n, m] = shape, out = new Float32Array(data.length);
  for (let i = 0; i < n; i++) out.set(data.subarray(P[i] * m, P[i] * m + m), i * m);
  return { shape, data: out };
}
function permCols({ shape, data }, P) {
  const [n, m] = shape, out = new Float32Array(data.length);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) out[i * m + j] = data[i * m + P[j]];
  return { shape, data: out };
}
function permVec({ shape, data }, P) { const out = new Float32Array(data.length); for (let i = 0; i < data.length; i++) out[i] = data[P[i]]; return { shape, data: out }; }

function torchToTf(node, ws) {
  const P = node.permIn;
  const fit = (P2, n) => P2 && P2.length === n ? P2 : null;
  switch (node.type) {
    case 'Conv2d': case 'Patchify': case 'ConvTranspose':
      return [OIHW(ws[0]), ws[1]];
    case 'Linear': {
      let k = T2(ws[0]);
      const p = fit(P, k.shape[0]); if (p) k = permRows(k, p);
      return [k, ws[1]];
    }
    case 'MLP': {
      let k1 = T2(ws[0]), k2 = T2(ws[2]), b2 = ws[3];
      const p = fit(P, k1.shape[0]);
      if (p) { k1 = permRows(k1, p); k2 = permCols(k2, p); b2 = permVec(b2, p); }
      return [k1, ws[1], k2, b2];
    }
    case 'BatchNorm': case 'LayerNorm': {
      const p = fit(P, ws[0].data.length);
      return p ? ws.map((w) => permVec(w, p)) : ws;
    }
    case 'MHSA':
      return ws.map(T2);
    default:
      return ws;
  }
}
