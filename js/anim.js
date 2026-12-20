// (c) 運算過程動畫:Conv2d、MaxPool、Patchify、多頭自注意力
import { gray, viridis, diverging, range } from './viz.js';

export class OpAnimator {
  constructor(canvas, info) {
    this.cv = canvas; this.ctx = canvas.getContext('2d');
    this.info = info; // 說明文字的 DOM
    this.t = 0; this.playing = false; this.speed = 1; this.opts = { channel: 0, head: 0 };
    this._loop = this._loop.bind(this);
  }
  setup(kind, ctx) { this.kind = kind; this.c = ctx; this.t = 0; this.total = this._total(); this.draw(); }
  play() { if (this.playing) return; if (this.t >= this.total) this.t = 0; // 播完再按:從頭重播
    this.playing = true; this.last = performance.now(); requestAnimationFrame(this._loop); }
  pause() { this.playing = false; }
  toggle() { this.playing ? this.pause() : this.play(); return this.playing; }
  stepBy(d) {
    if (this.kind === 'attn') this.t = Math.max(0, Math.min(this.total - 0.001, Math.floor(this.t) + d + 0.999));
    else if (this.kind === 'patch') this.t = Math.max(0, Math.min(this.total, this.t + d * 0.5));
    else this.t = Math.max(0, Math.min(this.total, Math.floor(this.t) + d));
    this.draw();
  }
  toEnd() { this.t = this.total; this.draw(); }
  setOpt(k, v) { this.opts[k] = v; this.t = 0; this.total = this._total(); this.draw(); }
  _loop(now) {
    if (!this.playing) return;
    const dt = (now - this.last) / 1000; this.last = now;
    const rate = { conv: 40, pool: 25, patch: 2.2, attn: 0.8 }[this.kind] || 10;
    this.t = Math.min(this.total, this.t + dt * rate * this.speed);
    this.draw();
    if (this.t >= this.total) { this.playing = false; this.onEnd && this.onEnd(); return; }
    requestAnimationFrame(this._loop);
  }
  _total() {
    const c = this.c;
    if (this.kind === 'conv' || this.kind === 'pool') return c.out.shape[0] * c.out.shape[1];
    if (this.kind === 'patch') return c.out.shape[0] * 0.5 + 1.5;
    if (this.kind === 'attn') return c.out.shape[0];
    return 1;
  }
  draw() {
    const ctx = this.ctx; ctx.clearRect(0, 0, this.cv.width, this.cv.height);
    ctx.font = '12px sans-serif'; ctx.textBaseline = 'top';
    ({ conv: () => this.drawConv(), pool: () => this.drawPool(), patch: () => this.drawPatch(), attn: () => this.drawAttn() })[this.kind]?.();
  }

  // 畫格子;get(i,j) 回傳 [r,g,b] 或 null
  _cells(x0, y0, H, W, cs, color) {
    const ctx = this.ctx;
    for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
      const c = color(i, j); if (!c) continue;
      ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.fillRect(x0 + j * cs, y0 + i * cs, cs, cs);
    }
  }
  _rect(x, y, w, h, color, lw = 2) { const ctx = this.ctx; ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.strokeRect(x, y, w, h); }

  drawConv() {
    const ctx = this.ctx, c = this.c;
    const [H, W, Cin] = c.inp.shape, [Ho, Wo, Co] = c.out.shape;
    const f = Math.min(this.opts.channel, Co - 1);
    const { kernel: k, stride: s, padding } = c.params;
    const padT = padding === 'same' ? Math.floor(Math.max((Ho - 1) * s + k - H, 0) / 2) : 0;
    const padL = padding === 'same' ? Math.floor(Math.max((Wo - 1) * s + k - W, 0) / 2) : 0;
    const extraH = padding === 'same' ? (Ho - 1) * s + k - H : 0;
    const cs = Math.max(3, Math.min(10, Math.floor(250 / (H + extraH))));
    const x0 = 10, y0 = 34;
    const inGet = (i, j) => c.inp.data[(i * W + j) * Cin + 0];
    const [imn, imx] = range(null, (q) => inGet(Math.floor(q / W), q % W), H * W);
    ctx.fillStyle = '#333'; ctx.fillText(`輸入(通道 1 / ${Cin})`, x0, 8);
    // 補零區
    ctx.fillStyle = '#eef'; ctx.fillRect(x0, y0, (W + (padding === 'same' ? (Wo - 1) * s + k - W : 0)) * cs, (H + extraH) * cs);
    this._cells(x0 + padL * cs, y0 + padT * cs, H, W, cs, (i, j) => gray((inGet(i, j) - imn) / (imx - imn || 1)));
    const idx = Math.min(Math.floor(this.t), Ho * Wo - 1);
    const oi = Math.floor(idx / Wo), oj = idx % Wo;
    const wy = oi * s, wx = oj * s; // 以補零後座標計
    this._rect(x0 + wx * cs, y0 + wy * cs, k * cs, k * cs, '#e67e22');

    // 卷積核
    const kd = c.kernel.data, kidx = (i, j, ci, co) => ((i * k + j) * Cin + ci) * Co + co;
    const kx = x0 + Math.max(260, (W + 4) * cs) + 10, ky = y0;
    const kcs = Math.min(26, Math.floor(140 / k));
    ctx.fillStyle = '#333'; ctx.fillText(`卷積核 #${f + 1}${c.filterNames && c.filterNames[f] ? `(${c.filterNames[f]})` : ''}`, kx, 8);
    let kmax = 0; for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) kmax = Math.max(kmax, Math.abs(kd[kidx(i, j, 0, f)]));
    this._cells(kx, ky, k, k, kcs, (i, j) => diverging(kd[kidx(i, j, 0, f)] / (kmax || 1)));
    if (kcs >= 22) {
      ctx.fillStyle = '#222'; ctx.font = '9px sans-serif';
      for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) ctx.fillText(kd[kidx(i, j, 0, f)].toFixed(2), kx + j * kcs + 1, ky + i * kcs + 8);
      ctx.font = '12px sans-serif';
    }
    this._rect(kx, ky, k * kcs, k * kcs, '#e67e22');

    // 通道 1 的貢獻
    let part = 0;
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
      const ii = wy + i - padT, jj = wx + j - padL;
      if (ii >= 0 && ii < H && jj >= 0 && jj < W) part += inGet(ii, jj) * kd[kidx(i, j, 0, f)];
    }
    const outGet = (i, j) => c.out.data[(i * Wo + j) * Co + f];
    const val = outGet(oi, oj);
    const ty = ky + k * kcs + 12;
    ctx.fillStyle = '#333';
    const lines = [`位置 (${oi + 1}, ${oj + 1})`, '視窗內的值 × 卷積核,逐格相乘再加總', `通道 1 的貢獻:${part.toFixed(3)}`];
    if (Cin > 1) lines.push(`+ 其他 ${Cin - 1} 個通道 + bias`);
    else lines.push(`+ bias ${c.kernel.bias[f].toFixed(3)}`);
    lines.push(`= 輸出 ${val.toFixed(3)}`);
    lines.forEach((ln, i) => ctx.fillText(ln, kx, ty + i * 16));

    // 輸出
    const ocs = Math.max(3, Math.min(10, Math.floor(250 / Ho)));
    const ox = kx + 210, oy = y0;
    ctx.fillText(`輸出特徵圖 #${f + 1}(${Ho}×${Wo})`, ox, 8);
    const [omn, omx] = range(null, (q) => outGet(Math.floor(q / Wo), q % Wo), Ho * Wo);
    ctx.fillStyle = '#f3f3f3'; ctx.fillRect(ox, oy, Wo * ocs, Ho * ocs);
    this._cells(ox, oy, Ho, Wo, ocs, (i, j) => (i * Wo + j <= idx ? gray((outGet(i, j) - omn) / (omx - omn || 1)) : null));
    this._rect(ox + oj * ocs, oy + oi * ocs, ocs, ocs, '#e67e22');
    this.info.textContent = `卷積核每次移動 ${s} 格。輸出一格 = 輸入視窗和卷積核逐格相乘後加總${Cin > 1 ? `(所有 ${Cin} 個輸入通道都要做,再相加)` : ''},再加上 bias。`;
  }

  drawPool() {
    const ctx = this.ctx, c = this.c;
    const [H, W, C] = c.inp.shape, [Ho, Wo] = c.out.shape;
    const ch = Math.min(this.opts.channel, C - 1), p = c.params.size;
    const g = (i, j) => c.inp.data[(i * W + j) * C + ch];
    const cs = Math.max(4, Math.min(12, Math.floor(260 / H)));
    const x0 = 10, y0 = 34;
    ctx.fillStyle = '#333'; ctx.fillText(`輸入(通道 ${ch + 1} / ${C})`, x0, 8);
    const [mn, mx] = range(null, (q) => g(Math.floor(q / W), q % W), H * W);
    this._cells(x0, y0, H, W, cs, (i, j) => gray((g(i, j) - mn) / (mx - mn || 1)));
    const idx = Math.min(Math.floor(this.t), Ho * Wo - 1);
    const oi = Math.floor(idx / Wo), oj = idx % Wo;
    let bi = 0, bj = 0, best = -Infinity;
    for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) { const v = g(oi * p + i, oj * p + j); if (v > best) { best = v; bi = i; bj = j; } }
    this._rect(x0 + oj * p * cs, y0 + oi * p * cs, p * cs, p * cs, '#e67e22');
    this._rect(x0 + (oj * p + bj) * cs, y0 + (oi * p + bi) * cs, cs, cs, '#c0392b', 2);
    const ox = x0 + W * cs + 60;
    ctx.fillStyle = '#333'; ctx.fillText(`輸出(${Ho}×${Wo})`, ox, 8);
    const ocs = cs * p;
    ctx.fillStyle = '#f3f3f3'; ctx.fillRect(ox, y0, Wo * ocs, Ho * ocs);
    this._cells(ox, y0, Ho, Wo, ocs, (i, j) => (i * Wo + j <= idx ? gray((c.out.data[(i * Wo + j) * C + ch] - mn) / (mx - mn || 1)) : null));
    this._rect(ox + oj * ocs, y0 + oi * ocs, ocs, ocs, '#c0392b');
    ctx.fillStyle = '#333';
    ctx.fillText(`視窗 ${p}×${p} 裡最大的值:${best.toFixed(3)}`, ox + Wo * ocs + 16, y0);
    this.info.textContent = `每個 ${p}×${p} 的視窗只留下最大的值(紅框)。圖縮小 ${p} 倍,通道數不變。`;
  }

  drawPatch() {
    const ctx = this.ctx, c = this.c;
    const [H, W] = c.inp.shape, p = c.params.patch, g = W / p, N = c.out.shape[0], D = c.out.shape[1];
    const cs = 6, x0 = 10, y0 = 34;
    const img = (i, j) => c.inp.data[(i * W + j) * c.inp.shape[2]];
    const [mn, mx] = range(c.inp.data);
    ctx.fillStyle = '#333'; ctx.fillText('輸入圖片,切成小塊', x0, 8);
    this._cells(x0, y0, H, W, cs, (i, j) => gray((img(i, j) - mn) / (mx - mn || 1)));
    ctx.strokeStyle = '#e67e22'; ctx.lineWidth = 1;
    for (let k = 0; k <= g; k++) { ctx.beginPath(); ctx.moveTo(x0 + k * p * cs, y0); ctx.lineTo(x0 + k * p * cs, y0 + H * cs); ctx.moveTo(x0, y0 + k * p * cs); ctx.lineTo(x0 + W * cs, y0 + k * p * cs); ctx.stroke(); }
    const slot = Math.min(36, Math.floor((this.cv.width - 220) / N)), pcs = (slot - 4) / p;
    const sx = 220, sy = 40;
    ctx.fillStyle = '#333'; ctx.fillText(`排成一串 token(${N} 個)`, sx, 8);
    const [omn, omx] = range(c.out.data);
    for (let n = 0; n < N; n++) {
      const prog = Math.max(0, Math.min(1, this.t - n * 0.5)); // 每塊依序飛過去
      const pi = Math.floor(n / g), pj = n % g;
      const fx = x0 + pj * p * cs, fy = y0 + pi * p * cs, tx = sx + n * slot, ty = sy;
      const e = prog * prog * (3 - 2 * prog);
      const cx = fx + (tx - fx) * e, cy = fy + (ty - fy) * e, ccs = cs + (pcs - cs) * e;
      if (prog > 0) {
        this._cells(cx, cy, p, p, ccs, (i, j) => gray((img(pi * p + i, pj * p + j) - mn) / (mx - mn || 1)));
        this._rect(cx, cy, p * ccs, p * ccs, '#e67e22', 1);
      }
      if (prog >= 1) {
        // 這個 token 的嵌入向量(直條)
        const bh = Math.min(3, 150 / D);
        for (let d = 0; d < D; d++) {
          const v = c.out.data[n * D + d];
          const col = diverging(v / (Math.max(Math.abs(omn), Math.abs(omx)) || 1));
          ctx.fillStyle = `rgb(${col.join(',')})`; ctx.fillRect(tx + 2, ty + p * pcs + 10 + d * bh, slot - 8, bh);
        }
        ctx.fillStyle = '#555'; ctx.fillText(`${n + 1}`, tx + 2, ty + p * pcs + 14 + D * bh);
      }
    }
    if (this.t > N * 0.5 + 0.5) { ctx.fillStyle = '#333'; ctx.fillText(`每塊 ${p}×${p} 個像素,經過一次線性投影,變成 ${D} 維的向量(下方直條)`, sx, sy + p * pcs + 32 + D * Math.min(3, 150 / D)); }
    this.info.textContent = `圖片被切成 ${g}×${g} = ${N} 塊,每塊攤平後乘上同一個權重矩陣,得到一個 ${D} 維的 token。這等於「核大小 = 步長 = ${p}」的卷積。`;
  }

  drawAttn() {
    const ctx = this.ctx, c = this.c;
    const { heads, n: N, scores, weights } = c.attn;
    const h = Math.min(this.opts.head, heads - 1);
    const q = Math.min(Math.floor(this.t), N - 1), ph = this.t - Math.floor(this.t);
    const W = (i, j) => weights[h * N * N + i * N + j], S = (i, j) => scores[h * N * N + i * N + j];
    const pi = c.patchInfo; // {g, offset, image:{shape,data}}
    let x = 10;
    if (pi) {
      const [H, Wd] = pi.image.shape, cs = 7, y0 = 34, p = H / pi.g;
      const img = (i, j) => pi.image.data[(i * Wd + j) * pi.image.shape[2]];
      const [mn, mx] = range(pi.image.data);
      ctx.fillStyle = '#333';
      ctx.fillText(q < pi.offset ? 'CLS token 在看哪些區塊' : `第 ${q + 1} 個 token 在看哪些區塊`, x, 8);
      this._cells(x, y0, H, Wd, cs, (i, j) => gray((img(i, j) - mn) / (mx - mn || 1)));
      let wmax = 0; for (let j = pi.offset; j < N; j++) wmax = Math.max(wmax, W(q, j));
      for (let j = pi.offset; j < N; j++) {
        const t = j - pi.offset, r = Math.floor(t / pi.g), cc = t % pi.g;
        const a = ph > 0.5 || this.t >= N - 0.01 ? W(q, j) / (wmax || 1) : 0;
        ctx.fillStyle = `rgba(255,140,0,${0.7 * a})`; ctx.fillRect(x + cc * p * cs, y0 + r * p * cs, p * cs, p * cs);
      }
      if (q >= pi.offset) { const t = q - pi.offset; this._rect(x + (t % pi.g) * p * cs, y0 + Math.floor(t / pi.g) * p * cs, p * cs, p * cs, '#2c7be5', 3); }
      x += Wd * cs + 30;
    }
    // 長條:分數 → softmax
    const bw = Math.max(6, Math.min(22, Math.floor((this.cv.width - x - 20) / N)));
    const y1 = 60, hh = 90;
    let smin = Infinity, smax = -Infinity; for (let j = 0; j < N; j++) { smin = Math.min(smin, S(q, j)); smax = Math.max(smax, S(q, j)); }
    ctx.fillStyle = '#333'; ctx.fillText(`① 分數 q·k / √d(第 ${q + 1} 個 token 對每個 token)`, x, 8);
    const grow = Math.min(1, ph * 2.5);
    for (let j = 0; j < N; j++) {
      const v = S(q, j), m = Math.max(Math.abs(smin), Math.abs(smax)) || 1;
      const bh = (v / m) * (hh / 2) * grow;
      ctx.fillStyle = v >= 0 ? '#e88' : '#88e'; ctx.fillRect(x + j * bw, y1 + hh / 2 - Math.max(bh, 0), bw - 2, Math.abs(bh));
    }
    ctx.strokeStyle = '#999'; ctx.beginPath(); ctx.moveTo(x, y1 + hh / 2); ctx.lineTo(x + N * bw, y1 + hh / 2); ctx.stroke();
    const y2 = y1 + hh + 30;
    ctx.fillStyle = '#333'; ctx.fillText('② softmax 後的注意力權重(加起來 = 1)', x, y2 - 18);
    const sp = Math.max(0, Math.min(1, (ph - 0.4) * 2.5));
    let wmax = 0; for (let j = 0; j < N; j++) wmax = Math.max(wmax, W(q, j));
    for (let j = 0; j < N; j++) {
      const bh = (W(q, j) / (wmax || 1)) * hh * (this.t >= N - 0.01 ? 1 : sp);
      const col = viridis(W(q, j) / (wmax || 1));
      ctx.fillStyle = `rgb(${col.join(',')})`; ctx.fillRect(x + j * bw, y2 + hh - bh, bw - 2, bh);
    }
    this._rect(x + q * bw - 1, y2 - 4, bw, hh + 8, '#2c7be5', 1.5);
    ctx.fillStyle = '#333'; ctx.fillText('③ 輸出 = 用這些權重,把每個 token 的 V 加權平均', x, y2 + hh + 8);
    this.info.textContent = `第 ${h + 1} 個頭。每個 token 用自己的 Q 去和所有 token 的 K 比對,分數經過 softmax 變成權重,再用權重混合所有 token 的 V。播放時會依序換成下一個 token。`;
  }
}
