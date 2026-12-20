// 把架構圖建成 TF.js 模型;計算每一層的中間結果;訓練
import { BLOCKS, INPUT_SHAPE, resetSeeds, teachingKernel, taskOf, isDefaultTask } from './blocks.js';
const tf = window.tf;

// 讓出執行緒給畫面更新。分頁在背景時 requestAnimationFrame 不會觸發,改用 MessageChannel,訓練才不會停住
const mc = new MessageChannel(), waiting = [];
mc.port1.onmessage = () => { const r = waiting.shift(); r && r(); };
// 有些內嵌視窗看不見時 document.hidden 仍是 false,所以也加一個 50ms 的保底
const yieldUI = () => (document.hidden ? new Promise((r) => { waiting.push(r); mc.port2.postMessage(0); })
  : Promise.race([tf.nextFrame(), new Promise((r) => setTimeout(r, 50))]));

export class Runtime {
  constructor() { this.vizModel = null; this.trainModel = null; this.history = []; }

  dispose() {
    for (const m of [this.trainModel, this.vizModel]) { try { m && m.dispose(); } catch (_) { /* 共用的層可能已釋放 */ } }
    this.vizModel = this.trainModel = null;
  }

  build(graph, an, fl = { owner: {}, inst: {} }) {
    this.dispose();
    resetSeeds();
    this.graph = graph; this.an = an;
    this.task = taskOf(an.inputId ? graph.nodes[an.inputId].params : {});
    this.inputShape = an.inputId ? an.shapes[an.inputId].slice() : INPUT_SHAPE.slice();
    const inp = tf.input({ shape: this.inputShape });
    const sym = {}, layers = {};
    for (const id of an.order) {
      const node = graph.nodes[id], def = BLOCKS[node.type];
      if (node.type === 'ImageInput') { sym[id] = inp; continue; }
      const ps = an.parents[id].slice(0, def.nIn);
      const ls = def.build(node.params, { inShapes: ps.map((p) => an.shapes[p]) });
      layers[id] = ls;
      sym[id] = def.nIn === 2 ? ls[0].apply(ps.map((p) => sym[p])) : ls.reduce((t, l) => l.apply(t), sym[ps[0]]);
    }
    this.layers = layers;
    this.outIds = an.order.filter((id) => id !== an.inputId);
    this.vizModel = this.outIds.length ? tf.model({ inputs: inp, outputs: this.outIds.map((id) => sym[id]) }) : null;

    // 教學用濾鏡
    this.filterNames = {};
    for (const id of an.order) {
      const node = graph.nodes[id];
      if (node.type !== 'Conv2d') continue;
      const first = an.parents[id][0] === an.inputId;
      const mode = node.params.init;
      if (!(mode === 'teach' || (mode === 'auto' && first))) continue;
      const layer = layers[id][0];
      const [k, b] = layer.getWeights();
      const t = teachingKernel(node.params.kernel, k.shape[2], k.shape[3], k.dataSync());
      if (!t) { this.filterNames[id] = null; continue; }
      layer.setWeights([tf.tensor(t.kernel, k.shape), tf.zerosLike(b)]);
      this.filterNames[id] = t.names;
    }

    // 訓練用模型:只有一個出口時才建立
    this.trainModel = null;
    this.trainIssue = null;
    this.trainIssueCode = null;
    if (an.sinks.length !== 1) { this.trainIssue = `目前有 ${an.sinks.length} 個出口,訓練時模型只能有一個輸出。`; this.trainIssueCode = 'train-output'; }
    else {
      const s = an.sinks[0], node = graph.nodes[s];
      const shp = an.shapes[s];
      const N = this.task.classes;
      if (node.type !== 'Softmax' || shp.length !== 1 || shp[0] !== N) {
        this.trainIssue = node.type === 'Softmax' && shp.length === 1
          ? `這個任務有 ${N} 類,但最後輸出 ${shp[0]} 個數字。請把 Softmax 前面那塊 Linear 的輸出維度改成 ${N}。`
          : `訓練需要最後一塊是輸出 ${N} 類的 Softmax。這個架構的輸出不是分類結果,所以只能看資料流。`;
        this.trainIssueCode = 'train-output';
      }
      else this.trainModel = tf.model({ inputs: inp, outputs: sym[s] });
    }
    // 權重的固定順序:和產生的 PyTorch 程式碼註冊層的順序相同(state_dict 的順序)
    this.canon = canonicalOrder(an, fl).filter((id) => layers[id] && layers[id].some((l) => l.getWeights().length));
    // 架構指紋:用來判斷訓練紀錄是不是這個架構的
    this.sig = an.order.map((id) => {
      const n = graph.nodes[id];
      let p = { ...n.params }; delete p.init;
      if (n.type === 'ImageInput' && isDefaultTask(taskOf(p))) p = {}; // 預設任務維持舊指紋,範例結果才對得上
      return `${n.type}${JSON.stringify(p)}${(an.shapes[id] || []).join('x')}`;
    }).join('|');
    this.computePerms();
    this.history = [{ epoch: 0, weights: this.snapshot() }];
    this.viewEpoch = 0;
  }

  // Flatten 的順序:TF.js 是 高→寬→通道,PyTorch 是 通道→高→寬。
  // 記錄每塊積木的輸入向量相對於 PyTorch 的排列,匯入 PyTorch 權重時用來重新排列
  computePerms() {
    const { graph, an } = this;
    const perm = {}, keep = new Set(['ReLU', 'GELU', 'Sigmoid', 'Dropout', 'BatchNorm', 'LayerNorm', 'Softmax', 'MLP']);
    this.permIssue = null; this.permIn = {};
    for (const id of an.order) {
      const t = graph.nodes[id].type;
      const pin = (an.parents[id] || []).filter(Boolean).map((p) => perm[p] || null);
      this.permIn[id] = pin[0] || null;
      if (t === 'Flatten') {
        const s = an.shapes[an.parents[id][0]];
        perm[id] = s.length === 3 && s[0] * s[1] > 1 && s[2] > 1 ? flattenPerm(s) : null;
      } else if (keep.has(t)) perm[id] = pin[0] || null;
      else if (t === 'Add') {
        if (pin[0] !== pin[1]) this.permIssue = '兩路相加的向量排列方式不同,無法對應 PyTorch 的權重。';
        perm[id] = pin[0] || null;
      } else {
        if (t === 'Concat' && pin.some(Boolean)) this.permIssue = '攤平後的向量再拼接,目前無法對應 PyTorch 的權重。';
        perm[id] = null;
      }
    }
  }

  // 依固定順序取出所有權重
  snapshot() {
    const out = [];
    for (const id of this.canon || []) for (const l of this.layers[id]) for (const t of l.getWeights()) out.push({ shape: t.shape.slice(), data: Float32Array.from(t.dataSync()) });
    return out;
  }

  // 每塊有權重的積木:類型、各權重形狀
  weightLayout() {
    return this.canon.map((id) => ({ id, type: this.graph.nodes[id].type, shapes: this.layers[id].flatMap((l) => l.getWeights().map((t) => t.shape.slice())), permIn: this.permIn[id] }));
  }

  loadWeights(snap) {
    if (!snap || !snap.length) return;
    let k = 0;
    tf.tidy(() => {
      for (const id of this.canon) for (const l of this.layers[id]) {
        const n = l.getWeights().length;
        if (!n) continue;
        l.setWeights(snap.slice(k, k + n).map((w) => tf.tensor(w.data, w.shape)));
        k += n;
      }
    });
  }

  // 預測一批圖片。epoch 不是最新時,暫時換上那個 epoch 的權重
  predictBatch(images, n, epoch = this.latest) {
    if (!this.trainModel) return null;
    const swap = epoch !== this.latest;
    if (swap) this.loadWeights(this.history[epoch].weights);
    try {
      return tf.tidy(() => this.trainModel.predict(tf.tensor4d(images, [n, ...this.inputShape])).arraySync());
    } finally {
      if (swap) this.loadWeights(this.history[this.latest].weights);
    }
  }

  get latest() { return this.history.length - 1; }

  // 算出探針圖片在每一層的結果。epoch 不是最新時,暫時換上那個 epoch 的權重
  compute(probe, epoch = this.latest) {
    const acts = {};
    if (this.an.inputId) acts[this.an.inputId] = { shape: this.inputShape.slice(), data: Float32Array.from(probe) };
    if (!this.vizModel) return acts;
    const swap = epoch !== this.latest;
    if (swap) this.loadWeights(this.history[epoch].weights);
    try {
      tf.tidy(() => {
        const x = tf.tensor4d(probe, [1, ...this.inputShape]);
        let outs = this.vizModel.predict(x);
        if (!Array.isArray(outs)) outs = [outs];
        const tensorOf = { [this.an.inputId]: x };
        this.outIds.forEach((id, i) => {
          tensorOf[id] = outs[i];
          acts[id] = { shape: this.an.shapes[id], data: Float32Array.from(outs[i].dataSync()) };
        });
        for (const id of this.outIds) {
          const node = this.graph.nodes[id];
          if (node.type === 'MHSA') {
            const parent = this.an.parents[id][0];
            const [sc, w] = this.layers[id][0].scoresAndWeights(tensorOf[parent]);
            acts[id].attn = { heads: node.params.heads, n: sc.shape[1], scores: Float32Array.from(sc.dataSync()), weights: Float32Array.from(w.dataSync()) };
          }
          if (node.type === 'Conv2d') {
            const [k, b] = this.layers[id][0].getWeights();
            acts[id].kernel = { shape: k.shape, data: Float32Array.from(k.dataSync()), bias: Float32Array.from(b.dataSync()) };
            acts[id].filterNames = this.filterNames[id] || null;
          }
        }
      });
    } finally {
      if (swap) this.loadWeights(this.history[this.latest].weights);
    }
    return acts;
  }

  async train(data, hp, cb) {
    if (!this.trainModel) throw new Error(this.trainIssue || '無法訓練');
    // 從最新權重繼續
    const opt = hp.optimizer === 'sgd' ? tf.train.sgd(hp.lr) : hp.optimizer === 'momentum' ? tf.train.momentum(hp.lr, 0.9) : tf.train.adam(hp.lr);
    this.trainModel.compile({ optimizer: opt, loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    const n = Math.min(hp.trainSize, data.nTrain);
    const xs = tf.tensor4d(data.xs.subarray(0, n * 784), [n, 28, 28, 1]);
    const ys = tf.tensor2d(data.ys.subarray(0, n * 10), [n, 10]);
    const vx = tf.tensor4d(data.vxs, [data.nVal, 28, 28, 1]);
    const vy = tf.tensor2d(data.vys, [data.nVal, 10]);
    this.stopFlag = false;
    const startEpoch = this.latest;
    try {
      await this.trainModel.fit(xs, ys, {
        epochs: hp.epochs, batchSize: hp.batchSize, shuffle: true, validationData: [vx, vy], yieldEvery: 'never',
        callbacks: {
          onBatchEnd: async (batch, logs) => {
            cb.onBatch && cb.onBatch(batch, logs, Math.ceil(n / hp.batchSize));
            if (this.stopFlag) this.trainModel.stopTraining = true;
            await yieldUI();
          },
          onEpochEnd: async (ep, logs) => {
            // 按「停止」時,跑到一半的 epoch 沒有驗證結果:不記錄,紀錄停在上一個完整的 epoch
            if (this.stopFlag && logs.val_loss == null) return;
            const rec = {
              epoch: startEpoch + ep + 1, weights: this.snapshot(),
              loss: logs.loss, acc: logs.acc ?? logs.accuracy, valLoss: logs.val_loss, valAcc: logs.val_acc ?? logs.val_accuracy,
            };
            this.history.push(rec);
            cb.onEpoch && cb.onEpoch(rec);
            await yieldUI();
          },
        },
      });
    } finally {
      tf.dispose([xs, ys, vx, vy]);
      opt.dispose && opt.dispose();
    }
  }
}

// 和 codegen 產生的 PyTorch class 註冊順序一致:模組的每一份依序展開
export function canonicalOrder(an, fl) {
  const owner = fl.owner || {}, out = [], seen = new Set();
  for (const id of an.order) {
    const o = owner[id];
    if (!o) { out.push(id); continue; }
    if (seen.has(o.inst)) continue;
    seen.add(o.inst);
    const rep0 = an.order.filter((f) => owner[f] && owner[f].inst === o.inst && owner[f].rep === 0);
    for (let r = 0; r < fl.inst[o.inst].R; r++) for (const f of rep0) out.push(`${o.inst}~${r}~${owner[f].inner}`);
  }
  return out;
}

// P[TF.js 的位置] = PyTorch 的位置
function flattenPerm([H, W, C]) {
  const P = new Int32Array(H * W * C);
  for (let h = 0; h < H; h++) for (let w = 0; w < W; w++) for (let c = 0; c < C; c++) P[(h * W + w) * C + c] = c * H * W + h * W + w;
  return P;
}

// ---------- MNIST ----------
// 來源:TensorFlow.js 官方範例使用的 MNIST 檔案(Google Cloud Storage)
const MNIST_IMAGES = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
const MNIST_LABELS = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';

export async function loadMNIST(nTrain = 10000, nVal = 1000) {
  const total = nTrain + nVal;
  const img = new Image();
  img.crossOrigin = 'anonymous';
  const imgLoaded = new Promise((res, rej) => { img.onload = res; img.onerror = () => rej(new Error('MNIST 圖片下載失敗')); });
  img.src = MNIST_IMAGES;
  const [lblBuf] = await Promise.all([fetch(MNIST_LABELS).then((r) => { if (!r.ok) throw new Error('MNIST 標籤下載失敗'); return r.arrayBuffer(); }), imgLoaded]);
  const cv = document.createElement('canvas');
  cv.width = 784; cv.height = total;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, 784, total, 0, 0, 784, total);
  const px = ctx.getImageData(0, 0, 784, total).data;
  const all = new Float32Array(total * 784);
  for (let i = 0; i < all.length; i++) all[i] = px[i * 4] / 255;
  const labels = new Float32Array(new Uint8Array(lblBuf).subarray(0, total * 10));
  return {
    nTrain, nVal,
    xs: all.subarray(0, nTrain * 784), ys: labels.subarray(0, nTrain * 10),
    vxs: all.subarray(nTrain * 784), vys: labels.subarray(nTrain * 10),
    sample(i) { return all.subarray((nTrain + i) * 784, (nTrain + i + 1) * 784); },
    label(i) { const o = (nTrain + i) * 10; let m = 0; for (let k = 1; k < 10; k++) if (labels[o + k] > labels[o + m]) m = k; return m; },
  };
}
