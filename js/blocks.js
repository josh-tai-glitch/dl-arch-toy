// 積木定義:參數、形狀推算、TF.js 建構、PyTorch 對應、講解草稿
import { GeluLayer, CLSToken, PosEmbed, TakeCLS, MHSA } from './layers.js';
const tf = window.tf;

export const INPUT_SHAPE = [28, 28, 1]; // 預設:MNIST 灰階

// 影像分類任務的資料集。內建的在 Colab 用 torchvision 下載;custom 是使用者自己的 zip(一類一個資料夾)
export const DATASETS = {
  mnist: { label: 'MNIST 手寫數字', short: 'MNIST', classes: 10, names: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] },
  fashion: { label: 'Fashion-MNIST 衣物', short: 'Fashion', classes: 10, names: ['T恤', '褲子', '套頭衫', '洋裝', '外套', '涼鞋', '襯衫', '運動鞋', '包包', '短靴'] },
  cifar10: { label: 'CIFAR-10 物體', short: 'CIFAR-10', classes: 10, names: ['飛機', '汽車', '鳥', '貓', '鹿', '狗', '青蛙', '馬', '船', '卡車'] },
  custom: { label: '自己的資料(zip)', short: '自己的資料', classes: null, names: null },
};
// 從「圖片輸入」積木的參數取出任務設定
export function taskOf(p = {}) {
  const ds = DATASETS[p.dataset] ? p.dataset : 'mnist';
  const size = Number(p.size) || 28, channels = Number(p.channels) || 1;
  const classes = DATASETS[ds].classes || Math.max(2, Math.min(20, Number(p.classes) || 2));
  const names = DATASETS[ds].names || Array.from({ length: classes }, (_, i) => `類別 ${i + 1}`);
  return { dataset: ds, size, channels, classes, names };
}
export const isDefaultTask = (t) => t.dataset === 'mnist' && t.size === 28 && t.channels === 1;

export class ShapeError extends Error { constructor(m, code) { super(m); this.code = code; } }
// code 對應到 LLM Wiki 的「形狀錯誤」說明頁(見 js/wikifacts.js 的 ERRORS)
const err = (m, code) => { throw new ShapeError(m, code); };

export function fmtShape(s) {
  if (!s) return '?';
  if (s.length === 3) return `${s[0]}×${s[1]}×${s[2]}`;
  if (s.length === 2) return `${s[0]} 個 token × ${s[1]}`;
  return `${s[0]}`;
}
export function kindOf(s) {
  return s.length === 3 ? '影像' : s.length === 2 ? '序列' : '向量';
}
const need = (s, rank, name) => {
  if (s.length !== rank) {
    const want = rank === 3 ? '影像(高×寬×通道)' : rank === 2 ? '序列(token×維度)' : '向量';
    err(`${name} 需要${want}輸入,但收到的是${kindOf(s)}(${fmtShape(s)})。`, 'rank');
  }
};
const convOut = (n, k, s, pad) => pad === 'same' ? Math.ceil(n / s) : Math.floor((n - k) / s) + 1;

const P = {
  kernel: (d = 3) => ({ key: 'kernel', label: '卷積核大小', type: 'select', options: [1, 2, 3, 5, 7], default: d }),
  filters: (d = 8) => ({ key: 'filters', label: '卷積核數量', type: 'int', min: 1, max: 128, default: d }),
  stride: (d = 1) => ({ key: 'stride', label: 'stride(步長)', type: 'select', options: [1, 2, 3], default: d, advanced: true }),
  padding: (d = 'same') => ({ key: 'padding', label: 'padding', type: 'select', options: ['same', 'valid'], default: d, advanced: true }),
};

let seedCounter = 0;
const nextSeed = () => (++seedCounter * 7919) % 100000;
export function resetSeeds() { seedCounter = 0; }

export const BLOCKS = {
  ImageInput: {
    label: '圖片輸入', cat: '輸入/輸出', nIn: 0,
    params: [
      { key: 'dataset', label: '資料集', type: 'select', options: Object.keys(DATASETS), labels: Object.fromEntries(Object.entries(DATASETS).map(([k, d]) => [k, d.label])), default: 'mnist' },
      { key: 'size', label: '輸入尺寸', type: 'select', options: [28, 32, 64], labels: { 28: '28×28', 32: '32×32', 64: '64×64' }, default: 28 },
      { key: 'channels', label: '顏色', type: 'select', options: [1, 3], labels: { 1: '灰階(1 通道)', 3: '彩色(3 通道)' }, default: 1 },
      { key: 'classes', label: '類別數(自己的資料)', type: 'int', min: 2, max: 20, default: 2 },
    ],
    shape: (_, p = {}) => { const t = taskOf(p); return [t.size, t.size, t.channels]; },
    summary: (p) => { const t = taskOf(p); return `${DATASETS[t.dataset].short}・${t.size}×${t.size} ${t.channels === 1 ? '灰階' : '彩色'}・${t.classes} 類`; },
    note: '這塊積木也是「任務設定」:決定用哪份資料、圖片縮成多大、灰階或彩色、分成幾類。內建資料集固定 10 類;自己的資料請填類別數,要和 zip 裡的資料夾數量一樣。',
    wiki: {
      basic: '模型的起點。圖片會先縮成固定大小,每個像素變成 0~1 之間的數字(0 是黑、1 是最亮)。灰階圖每個位置 1 個數字;彩色圖有紅、綠、藍 3 個數字。',
      adv: '形狀寫成 高×寬×通道,例如 28×28×1、32×32×3。TF.js 用「通道在最後」,PyTorch 用「通道在最前」(例如 3×32×32)。',
    },
  },

  Conv2d: {
    label: 'Conv2d 卷積', cat: '卷積', nIn: 1, anim: 'conv',
    params: [P.kernel(3), P.filters(8), P.stride(1), P.padding('same'),
      { key: 'init', label: '初始化', type: 'select', options: ['auto', 'random', 'teach'], labels: { auto: '自動(第一層用教學濾鏡)', random: '隨機', teach: '教學用濾鏡' }, default: 'auto', advanced: true }],
    summary: (p) => `${p.kernel}×${p.kernel},${p.filters} 個${p.stride > 1 ? `,步長 ${p.stride}` : ''}`,
    shape([s], p) {
      need(s, 3, 'Conv2d');
      const h = convOut(s[0], p.kernel, p.stride, p.padding), w = convOut(s[1], p.kernel, p.stride, p.padding);
      if (h < 1 || w < 1) err(`圖片只剩 ${s[0]}×${s[1]},放不下 ${p.kernel}×${p.kernel} 的卷積核。可以把 padding 改成 same,或用小一點的卷積核。`, 'conv-too-small');
      return [h, w, p.filters];
    },
    build: (p) => [tf.layers.conv2d({ filters: p.filters, kernelSize: p.kernel, strides: p.stride, padding: p.padding, kernelInitializer: tf.initializers.glorotUniform({ seed: nextSeed() }) })],
    wiki: {
      basic: '拿一個小方格(卷積核)在圖上一格一格滑動,每到一個位置就把方格裡的數字和圖片相乘再加總,得到一個新數字。不同的卷積核會找出不同的花紋,例如橫線、直線、轉角。',
      adv: '輸出尺寸 = ⌊(輸入 − 核大小 + 2×padding) / 步長⌋ + 1。參數量 = 核大小² × 輸入通道 × 卷積核數量 + 卷積核數量(bias)。同一個卷積核在整張圖共用權重,所以參數比全連接層少很多。',
    },
  },

  ConvTranspose: {
    label: '轉置卷積', cat: '卷積', nIn: 1,
    params: [P.kernel(3), P.filters(8), P.stride(2), P.padding('same')],
    summary: (p) => `${p.kernel}×${p.kernel},${p.filters} 個,放大 ${p.stride} 倍`,
    shape([s], p) {
      need(s, 3, '轉置卷積');
      const f = (n) => p.padding === 'same' ? n * p.stride : (n - 1) * p.stride + p.kernel;
      return [f(s[0]), f(s[1]), p.filters];
    },
    build: (p) => [tf.layers.conv2dTranspose({ filters: p.filters, kernelSize: p.kernel, strides: p.stride, padding: p.padding, kernelInitializer: tf.initializers.glorotUniform({ seed: nextSeed() }) })],
    wiki: {
      basic: '把圖「放大」的卷積。常用在需要輸出一張圖的模型,例如 U-Net 的後半段。',
      adv: '可以想成卷積的反向操作:每個輸入像素把卷積核「蓋印」到輸出上,重疊的地方相加。步長 2 時輸出邊長約是輸入的 2 倍。',
    },
  },

  MaxPool: {
    label: 'MaxPool 最大池化', cat: '尺寸變化', nIn: 1, anim: 'pool',
    params: [{ key: 'size', label: '視窗大小', type: 'select', options: [2, 3], default: 2 }],
    summary: (p) => `${p.size}×${p.size}`,
    shape([s], p) {
      need(s, 3, 'MaxPool');
      const h = Math.floor(s[0] / p.size), w = Math.floor(s[1] / p.size);
      if (h < 1) err(`圖片只剩 ${s[0]}×${s[1]},已經小到不能再用 ${p.size}×${p.size} 池化。`, 'pool-too-small');
      return [h, w, s[2]];
    },
    build: (p) => [tf.layers.maxPooling2d({ poolSize: p.size, strides: p.size })],
    wiki: {
      basic: '把圖切成小格子,每格只留下最大的數字。圖會縮小,但最明顯的特徵會被保留下來。',
      adv: '沒有可學習的參數。2×2 池化讓高和寬各減半、通道數不變,同時讓模型對小幅位移比較不敏感。',
    },
  },

  AvgPool: {
    label: 'AvgPool 平均池化', cat: '尺寸變化', nIn: 1,
    params: [{ key: 'size', label: '視窗大小', type: 'select', options: [2, 3], default: 2 }],
    summary: (p) => `${p.size}×${p.size}`,
    shape([s], p) {
      need(s, 3, 'AvgPool');
      const h = Math.floor(s[0] / p.size), w = Math.floor(s[1] / p.size);
      if (h < 1) err(`圖片只剩 ${s[0]}×${s[1]},不能再池化。`, 'pool-too-small');
      return [h, w, s[2]];
    },
    build: (p) => [tf.layers.averagePooling2d({ poolSize: p.size, strides: p.size })],
    wiki: {
      basic: '和 MaxPool 一樣把圖切成小格子,但每格取平均值。',
      adv: '平均池化會保留比較平滑的資訊;MaxPool 保留最強的反應。',
    },
  },

  GlobalAvgPool: {
    label: '全域平均池化', cat: '尺寸變化', nIn: 1, params: [],
    summary: () => '每個通道取平均',
    shape([s]) { need(s, 3, '全域平均池化'); return [s[2]]; },
    build: () => [tf.layers.globalAveragePooling2d({})],
    wiki: {
      basic: '把每一張特徵圖整張取平均,變成一個數字。有幾個通道,就得到幾個數字。',
      adv: '常用來取代 Flatten,讓分類頭的參數大幅減少,ResNet 就是這樣做的。',
    },
  },

  Upsample: {
    label: 'Upsample 上採樣', cat: '尺寸變化', nIn: 1,
    params: [{ key: 'factor', label: '放大倍數', type: 'select', options: [2, 3], default: 2 }],
    summary: (p) => `放大 ${p.factor} 倍`,
    shape([s], p) { need(s, 3, 'Upsample'); return [s[0] * p.factor, s[1] * p.factor, s[2]]; },
    build: (p) => [tf.layers.upSampling2d({ size: [p.factor, p.factor] })],
    wiki: {
      basic: '把圖放大:每個像素複製成一個小方塊。沒有要學的參數。',
      adv: '這裡用最近鄰插值。和轉置卷積相比,它不會學習放大的方式,但不會出現棋盤格雜訊。',
    },
  },

  BatchNorm: {
    label: 'BatchNorm', cat: '正規化', nIn: 1, params: [],
    summary: () => '依批次正規化',
    shape([s]) {
      if (s.length === 2) err('BatchNorm 不適合用在序列上。序列資料請改用 LayerNorm。', 'bn-seq');
      return s.slice();
    },
    // epsilon、momentum 設成和 PyTorch 預設相同,匯入 PyTorch 權重時結果才會一致
    build: () => [tf.layers.batchNormalization({ axis: -1, epsilon: 1e-5, momentum: 0.9 })],
    note: '尚未訓練時沒有累積的平均值和變異數,這一層幾乎讓資料原樣通過。訓練後它會把數值調整到穩定的範圍。',
    wiki: {
      basic: '把數值調整到差不多的範圍(平均接近 0、變異接近 1),讓訓練更穩定、更快。',
      adv: '訓練時用目前這批資料的平均和變異數;推論時改用訓練期間累積的移動平均。每個通道各有一組可學的縮放 γ 和平移 β。',
    },
  },

  LayerNorm: {
    label: 'LayerNorm', cat: '正規化', nIn: 1, params: [],
    summary: () => '每個 token 各自正規化',
    shape([s]) {
      if (s.length === 3) err('影像資料請用 BatchNorm;LayerNorm 這裡只用在序列或向量上。', 'ln-image');
      return s.slice();
    },
    build: () => [tf.layers.layerNormalization({ axis: -1, epsilon: 1e-5 })],
    wiki: {
      basic: '對每一個 token 自己的那組數字做正規化,不受同一批其他資料影響。Transformer 幾乎都用它。',
      adv: '在最後一個維度(特徵維度)上計算平均和變異數,再乘上可學的 γ、加上 β。',
    },
  },

  ReLU: {
    label: 'ReLU', cat: '激活函數', nIn: 1, params: [], summary: () => 'max(0, x)',
    shape: ([s]) => s.slice(), build: () => [tf.layers.reLU({})],
    wiki: {
      basic: '負數變成 0,正數保持不變。它讓模型能學到「非線性」的關係,沒有它,疊再多層也等於一層。',
      adv: 'ReLU(x) = max(0, x)。計算很快,梯度不會在正數區變小;缺點是一直輸出 0 的神經元可能「死掉」。',
    },
  },

  GELU: {
    label: 'GELU', cat: '激活函數', nIn: 1, params: [], summary: () => '平滑版 ReLU',
    shape: ([s]) => s.slice(), build: () => [new GeluLayer({})],
    wiki: {
      basic: '和 ReLU 很像,但轉彎的地方是平滑的曲線。Transformer 常用它。',
      adv: 'GELU(x) = x·Φ(x),Φ 是標準常態分布的累積函數。這裡用 tanh 近似公式計算。',
    },
  },

  Sigmoid: {
    label: 'Sigmoid', cat: '激活函數', nIn: 1, params: [], summary: () => '壓到 0~1',
    shape: ([s]) => s.slice(), build: () => [tf.layers.activation({ activation: 'sigmoid' })],
    wiki: {
      basic: '把任何數字壓到 0 到 1 之間,常用來表示「機率」或「開關程度」。',
      adv: 'σ(x) = 1 / (1 + e⁻ˣ)。數值很大或很小時梯度接近 0,所以深層網路的中間層比較少用它。',
    },
  },

  Flatten: {
    label: 'Flatten 攤平', cat: '全連接', nIn: 1, params: [], summary: () => '攤成一長條',
    shape: ([s]) => [s.reduce((a, b) => a * b, 1)],
    build: () => [tf.layers.flatten({})],
    wiki: {
      basic: '把立體的資料攤成一長條數字,才能接到全連接層。',
      adv: '沒有參數,只改變形狀。例如 5×5×16 會變成 400 個數字。',
    },
  },

  Linear: {
    label: 'Linear 全連接', cat: '全連接', nIn: 1,
    params: [{ key: 'units', label: '輸出維度', type: 'int', min: 1, max: 512, default: 10 }],
    summary: (p) => `輸出 ${p.units}`,
    shape([s], p) {
      if (s.length === 3) err('Linear 前面要先接 Flatten 或全域平均池化,把影像變成一長條。', 'linear-image');
      return [...s.slice(0, -1), p.units];
    },
    build: (p) => [tf.layers.dense({ units: p.units, kernelInitializer: tf.initializers.glorotUniform({ seed: nextSeed() }) })],
    wiki: {
      basic: '每個輸出都和每個輸入相連,各自有一個權重。可以想成「把所有線索加權投票」。',
      adv: 'y = xW + b。參數量 = 輸入維度 × 輸出維度 + 輸出維度。接在序列後面時,會對每個 token 各自套用同一組權重。',
    },
  },

  Dropout: {
    label: 'Dropout', cat: '全連接', nIn: 1,
    params: [{ key: 'rate', label: '丟棄比例', type: 'select', options: [0.1, 0.25, 0.5], default: 0.25 }],
    summary: (p) => `訓練時丟 ${p.rate * 100}%`,
    shape: ([s]) => s.slice(), build: (p) => [tf.layers.dropout({ rate: p.rate })],
    note: '只在訓練時起作用;看資料流(推論)時資料會原樣通過。',
    wiki: {
      basic: '訓練時隨機關掉一部分神經元,逼模型不要只依賴少數幾條線索,減少「死背」。',
      adv: '訓練時把保留下來的值放大 1/(1−p) 倍,推論時什麼都不做。',
    },
  },

  Patchify: {
    label: 'Patchify 切塊', cat: 'Transformer', nIn: 1, anim: 'patch',
    params: [{ key: 'patch', label: 'patch 大小', type: 'select', options: [4, 7, 14], default: 7 },
      { key: 'dim', label: '嵌入維度', type: 'int', min: 4, max: 128, default: 32 }],
    summary: (p) => `${p.patch}×${p.patch} 一塊,維度 ${p.dim}`,
    shape([s], p) {
      need(s, 3, 'Patchify');
      if (s[0] % p.patch || s[1] % p.patch) err(`圖片 ${s[0]}×${s[1]} 不能被 ${p.patch} 整除,切不成整齊的小塊。`, 'patch-divide');
      return [(s[0] / p.patch) * (s[1] / p.patch), p.dim];
    },
    build: (p, ctx) => {
      const n = (ctx.inShapes[0][0] / p.patch) * (ctx.inShapes[0][1] / p.patch);
      return [tf.layers.conv2d({ filters: p.dim, kernelSize: p.patch, strides: p.patch, padding: 'valid', kernelInitializer: tf.initializers.glorotUniform({ seed: nextSeed() }) }),
        tf.layers.reshape({ targetShape: [n, p.dim] })];
    },
    wiki: {
      basic: '把圖片切成一塊一塊的小方格(patch),每一塊變成一個「token」,就像把一句話切成一個個字。之後 Transformer 就把圖片當成一串 token 來處理。',
      adv: '實作上等於一個「核大小 = 步長 = patch 大小」的卷積,再把空間攤平成序列。28×28 用 7×7 切,會得到 16 個 token。',
    },
  },

  PosEmbed: {
    label: '位置編碼', cat: 'Transformer', nIn: 1, params: [], summary: () => '加上位置資訊',
    shape([s]) { need(s, 2, '位置編碼'); return s.slice(); },
    build: () => [new PosEmbed({ seed: nextSeed() })],
    wiki: {
      basic: '注意力機制本身不知道 token 的順序。位置編碼替每個位置加上一組獨特的數字,讓模型知道「這塊在圖的哪裡」。',
      adv: 'ViT 使用可學習的位置向量,形狀 = token 數 × 維度,直接加到輸入上。',
    },
  },

  CLSToken: {
    label: 'CLS token', cat: 'Transformer', nIn: 1, params: [], summary: () => '前面多加一個 token',
    shape([s]) { need(s, 2, 'CLS token'); return [s[0] + 1, s[1]]; },
    build: () => [new CLSToken({ seed: nextSeed() })],
    wiki: {
      basic: '在序列最前面多放一個特別的 token。它一開始不代表任何一塊圖片,經過注意力層後會收集整張圖的資訊,最後用它來分類。',
      adv: 'CLS 是可學習的向量。最後只取出它(取出 CLS 積木)接分類頭;也有模型改用所有 token 的平均。',
    },
  },

  MHSA: {
    label: '多頭自注意力', cat: 'Transformer', nIn: 1, anim: 'attn',
    params: [{ key: 'heads', label: '頭數', type: 'select', options: [1, 2, 4, 8], default: 4 }],
    summary: (p) => `${p.heads} 個頭`,
    shape([s], p) {
      need(s, 2, '多頭自注意力');
      if (s[1] % p.heads) err(`維度 ${s[1]} 不能被頭數 ${p.heads} 整除。`, 'heads-divide');
      return s.slice();
    },
    build: (p) => [new MHSA({ heads: p.heads, seed: nextSeed() })],
    wiki: {
      basic: '每個 token 都去「看」其他所有 token,決定要從誰那裡收集多少資訊。多頭就是同時用好幾組不同的眼光去看。',
      adv: 'Q = XW_Q、K = XW_K、V = XW_V;注意力 = softmax(QKᵀ / √d)·V。每個頭用 D/頭數 維,最後拼回來再乘 W_O。',
    },
  },

  MLP: {
    label: 'MLP', cat: 'Transformer', nIn: 1,
    params: [{ key: 'hidden', label: '隱藏層維度', type: 'int', min: 4, max: 512, default: 64 }],
    summary: (p) => `隱藏 ${p.hidden}`,
    shape([s]) { if (s.length === 3) err('MLP 用在序列或向量上。', 'mlp-image'); return s.slice(); },
    build: (p, ctx) => {
      const D = ctx.inShapes[0][ctx.inShapes[0].length - 1];
      return [tf.layers.dense({ units: p.hidden, kernelInitializer: tf.initializers.glorotUniform({ seed: nextSeed() }) }),
        new GeluLayer({}),
        tf.layers.dense({ units: D, kernelInitializer: tf.initializers.glorotUniform({ seed: nextSeed() }) })];
    },
    wiki: {
      basic: 'Transformer 裡的「思考」步驟:每個 token 各自經過兩層全連接,先放大、再縮回原本的維度。',
      adv: 'Linear(D→hidden) → GELU → Linear(hidden→D),對每個 token 獨立套用。',
    },
  },

  TakeCLS: {
    label: '取出 CLS', cat: 'Transformer', nIn: 1, params: [], summary: () => '只留第一個 token',
    shape([s]) { need(s, 2, '取出 CLS'); return [s[1]]; },
    build: () => [new TakeCLS({})],
    wiki: {
      basic: '從整串 token 裡只拿出最前面的 CLS token,用它代表整張圖,接下去分類。',
      adv: '對應 PyTorch 的 x[:, 0]。',
    },
  },

  Add: {
    label: 'Add 相加(殘差)', cat: '結構', nIn: 2, params: [], summary: () => '兩路逐元素相加',
    shape(ins) {
      const [a, b] = ins;
      if (a.join() !== b.join()) err(`兩路的形狀要完全一樣才能相加:一邊是 ${fmtShape(a)},另一邊是 ${fmtShape(b)}。`, 'add-shape');
      return a.slice();
    },
    build: () => [tf.layers.add({})],
    wiki: {
      basic: '把兩條路的資料逐格相加。殘差連接就是「輸出 = 原本的輸入 + 這幾層學到的修正」,讓很深的網路也能訓練。',
      adv: 'ResNet 的核心。梯度可以沿著捷徑直接往回傳,減少梯度消失。兩邊形狀必須完全相同。',
    },
  },

  Concat: {
    label: 'Concat 拼接', cat: '結構', nIn: 2, params: [], summary: () => '兩路疊在一起',
    shape(ins) {
      const [a, b] = ins;
      if (a.length !== b.length) err(`一邊是${kindOf(a)}、一邊是${kindOf(b)},不能拼接。`, 'concat-shape');
      if (a.slice(0, -1).join() !== b.slice(0, -1).join()) err(`除了最後一維,其他維度要一樣:${fmtShape(a)} 和 ${fmtShape(b)} 對不起來。`, 'concat-shape');
      return [...a.slice(0, -1), a[a.length - 1] + b[b.length - 1]];
    },
    build: () => [tf.layers.concatenate({ axis: -1 })],
    wiki: {
      basic: '把兩條路的資料疊在一起(通道變多)。U-Net 用它把前面的細節接回後面。',
      adv: '沿著最後一個維度(通道)拼接,其餘維度要相同。',
    },
  },

  Softmax: {
    label: 'Softmax 輸出', cat: '輸入/輸出', nIn: 1, params: [], summary: () => '轉成機率',
    shape: ([s]) => s.slice(), build: () => [tf.layers.activation({ activation: 'softmax' })],
    wiki: {
      basic: '把最後一層的分數轉成機率,全部加起來等於 1。分數最高的類別就是模型的答案。',
      adv: 'softmax(zᵢ) = eᶻⁱ / Σⱼ eᶻʲ。訓練分類模型時,搭配交叉熵損失。',
    },
  },
};

// 模組用的特殊積木(不出現在積木庫)
Object.assign(BLOCKS, {
  Module: {
    label: '模組', cat: '結構', nIn: 1, hidden: true,
    params: [{ key: 'ref', label: '模組', type: 'text', default: '' }, { key: 'repeat', label: '重複次數', type: 'int', min: 1, max: 12, default: 1 }],
    summary: (p) => `${p.ref}${p.repeat > 1 ? ` ×${p.repeat}` : ''}`,
    shape() { err('模組裡暫時不能再放模組。', 'module-structure'); },
    wiki: {
      basic: '把好幾塊積木包成一塊。論文裡常常把同一種區塊重複使用,例如 ResNet 的殘差區塊、Transformer 的 Encoder。',
      adv: '重複 N 次時,每一份都有自己的權重(不是共用)。對應到 PyTorch,就是自己寫一個 nn.Module 類別,再用 nn.Sequential 疊 N 個。',
    },
  },
  ModuleIn: {
    label: '模組輸入', cat: '結構', nIn: 0, hidden: true, params: [], summary: () => '外面接進來的資料',
    shape() { err('「模組輸入」只能放在模組裡面。', 'module-structure'); },
    wiki: { basic: '模組的入口。主畫布上接到這個模組的資料,會從這裡進來。', adv: '對應 forward(self, x) 的 x。' },
  },
  ModuleOut: {
    label: '模組輸出', cat: '結構', nIn: 1, nOut: 0, hidden: true, params: [], summary: () => '送到模組外面',
    shape() { err('「模組輸出」只能放在模組裡面。', 'module-structure'); },
    wiki: { basic: '模組的出口。接到這裡的結果,就是整個模組的輸出。', adv: '對應 forward 最後的 return。' },
  },
});

export const CATEGORIES = ['輸入/輸出', '卷積', '尺寸變化', '正規化', '激活函數', '全連接', 'Transformer', '結構'];

export function defaultParams(type) {
  const o = {};
  for (const p of BLOCKS[type].params) o[p.key] = p.default;
  return o;
}

// 教學用濾鏡:3×3 與 5×5
const F3 = {
  '垂直邊緣': [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
  '水平邊緣': [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
  '輪廓(Laplacian)': [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
  '模糊': [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
  '銳化': [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
  '斜向邊緣': [[-2, -1, 0], [-1, 0, 1], [0, 1, 2]],
};
const F5 = {
  '垂直邊緣': [[-1, -2, 0, 2, 1], [-4, -8, 0, 8, 4], [-6, -12, 0, 12, 6], [-4, -8, 0, 8, 4], [-1, -2, 0, 2, 1]],
  '水平邊緣': [[-1, -4, -6, -4, -1], [-2, -8, -12, -8, -2], [0, 0, 0, 0, 0], [2, 8, 12, 8, 2], [1, 4, 6, 4, 1]],
  '輪廓(Laplacian)': [[0, 0, -1, 0, 0], [0, -1, -2, -1, 0], [-1, -2, 16, -2, -1], [0, -1, -2, -1, 0], [0, 0, -1, 0, 0]],
  '模糊': Array.from({ length: 5 }, () => [1, 1, 1, 1, 1]),
  '銳化': [[0, 0, 0, 0, 0], [0, 0, -1, 0, 0], [0, -1, 5, -1, 0], [0, 0, -1, 0, 0], [0, 0, 0, 0, 0]],
  '斜向邊緣': [[-4, -2, -1, 0, 0], [-2, -4, -1, 0, 0], [-1, -1, 0, 1, 1], [0, 0, 1, 4, 2], [0, 0, 1, 2, 4]],
};

// 回傳 {names, kernel: Float32Array[k*k*cin*cout]};不支援的大小回傳 null
export function teachingKernel(k, cin, cout, randomKernel) {
  const bank = k === 3 ? F3 : k === 5 ? F5 : null;
  if (!bank) return null;
  const names = Object.keys(bank);
  const out = Float32Array.from(randomKernel);
  const used = [];
  for (let o = 0; o < cout; o++) {
    if (o >= names.length) { used.push('隨機'); continue; }
    const m = bank[names[o]];
    const absSum = m.flat().reduce((a, b) => a + Math.abs(b), 0) || 1;
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) for (let c = 0; c < cin; c++) {
      out[((i * k + j) * cin + c) * cout + o] = (m[i][j] / absSum) * 2 / cin;
    }
    used.push(names[o]);
  }
  return { names: used, kernel: out };
}
