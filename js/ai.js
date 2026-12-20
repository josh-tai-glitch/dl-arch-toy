// 請 AI 幫忙:網站不連任何 AI。產生提問讓使用者複製到自己的 ChatGPT / Claude / Gemini,
// 再把 AI 的回覆貼回來,寬鬆地讀出架構(把常見的別名、Keras / PyTorch 寫法換成網站的積木)。
import { BLOCKS, DATASETS, defaultParams, fmtShape } from './blocks.js';

// ---------- 給 AI 的積木清單(從 BLOCKS 自動產生,積木改了這裡跟著變) ----------
const KIND = {
  ImageInput: '起點,沒有輸入', Conv2d: '影像→影像', ConvTranspose: '影像→影像(放大)', MaxPool: '影像→影像(縮小)', AvgPool: '影像→影像(縮小)',
  GlobalAvgPool: '影像→向量(每個通道取平均)', Upsample: '影像→影像(放大)', BatchNorm: '影像或向量,形狀不變', LayerNorm: '序列或向量,形狀不變',
  ReLU: '任何形狀,不變', GELU: '任何形狀,不變', Sigmoid: '任何形狀,不變', Flatten: '任何形狀→向量', Linear: '向量或序列→改最後一維',
  Dropout: '任何形狀,不變', Patchify: '影像→序列(token 數 × 維度)', PosEmbed: '序列,形狀不變', CLSToken: '序列→序列(token 數 +1)',
  MHSA: '序列,形狀不變', MLP: '序列或向量,形狀不變', TakeCLS: '序列→向量(只留第一個 token)', Add: '兩個輸入,形狀完全一樣才能相加',
  Concat: '兩個輸入,沿最後一維(通道)拼接', Softmax: '向量,轉成機率',
};
const SKIP_PARAM = new Set(['init']); // 教學用的進階參數,不給 AI 設

function paramSpec(p) {
  if (p.type === 'select') return `${p.key}: ${p.options.join(' / ')}(預設 ${p.default})`;
  if (p.type === 'int') return `${p.key}: ${p.min}~${p.max} 的整數(預設 ${p.default})`;
  return `${p.key}: 文字`;
}
export function blockCatalog() {
  const L = [];
  for (const [type, d] of Object.entries(BLOCKS)) {
    if (d.hidden) continue;
    const ps = d.params.filter((p) => !SKIP_PARAM.has(p.key)).map(paramSpec);
    L.push(`- ${type}(${d.label}):${KIND[type] || ''}${ps.length ? `;參數 ${ps.join('、')}` : ';沒有參數'}`);
  }
  return L.join('\n');
}

const EXAMPLE = `{
  "nodes": [
    {"id": "in", "type": "ImageInput", "params": {"dataset": "mnist", "size": 28, "channels": 1}, "note": "輸入 28×28 的灰階手寫數字"},
    {"id": "c1", "type": "Conv2d", "params": {"kernel": 3, "filters": 16}, "note": "用 16 個 3×3 卷積核找出筆畫的邊緣"},
    {"id": "r1", "type": "ReLU"},
    {"id": "blk", "type": "Module", "params": {"ref": "ResBlock", "repeat": 2}, "note": "殘差區塊重複 2 次"},
    {"id": "gap", "type": "GlobalAvgPool"},
    {"id": "fc", "type": "Linear", "params": {"units": 10}},
    {"id": "sm", "type": "Softmax"}
  ],
  "edges": [["in","c1"], ["c1","r1"], ["r1","blk"], ["blk","gap"], ["gap","fc"], ["fc","sm"]],
  "modules": {
    "ResBlock": {
      "nodes": [
        {"id": "in", "type": "ModuleIn"},
        {"id": "c", "type": "Conv2d", "params": {"kernel": 3, "filters": 16}},
        {"id": "r", "type": "ReLU"},
        {"id": "add", "type": "Add", "note": "把原本的輸入加回來(殘差)"},
        {"id": "out", "type": "ModuleOut"}
      ],
      "edges": [["in","c"], ["c","r"], ["r","add"], ["in","add"], ["add","out"]]
    }
  }
}`;

// 目前畫布的架構:精簡的 JSON + 每一層網站算出的形狀
export function currentArchText(json, an, fl, idOf) {
  const strip = (g) => {
    // 有原本的 id(範本或 AI 取的名字,例如 c1、fc)而且不重複,就用它;不然用畫布的編號
    const src = g.nodes.map((n) => n.srcId);
    const useSrc = src.every(Boolean) && new Set(src).size === src.length;
    const idm = Object.fromEntries(g.nodes.map((n) => [n.id, useSrc ? n.srcId : String(n.id)]));
    return { nodes: g.nodes.map(({ id, type, params, note }) => {
      const p = { ...params }; for (const k of SKIP_PARAM) delete p[k];
      if (type === 'ImageInput' && p.dataset !== 'custom') delete p.classes; // 內建資料集固定 10 類,classes 只對自己的資料有用
      return { id: idm[id], type, ...(Object.keys(p).length ? { params: p } : {}), ...(note ? { note } : {}) };
    }), edges: g.edges.map(([a, b]) => [idm[a], idm[b]]) };
  };
  const j = strip(json);
  const mods = Object.fromEntries(Object.entries(json.modules || {}).map(([k, m]) => [k, strip(m)]));
  if (Object.keys(mods).length) j.modules = mods;
  return `${JSON.stringify(j)}\n\n網站算出的每一層形狀(依資料流動的順序):\n${layerList(an, fl, null, idOf)}`;
}
export function layerList(an, fl, mark, idOf) {
  if (!an || !an.order || !an.order.length) return '(目前沒有可以計算的積木)';
  return an.order.map((id, i) => {
    const n = fl.flat.nodes[id], d = BLOCKS[n.type], o = fl.owner[id];
    const sum = d.summary ? d.summary(n.params) : '';
    const sid = idOf && idOf(id);
    return `${i + 1}. ${o ? `[模組 ${o.module} 第 ${o.rep + 1} 份] ` : ''}${d.label}${sid ? ` (id "${sid}")` : ''}${sum ? `(${sum})` : ''} → ${fmtShape(an.shapes[id])}${id === mark ? '  ◀ 這一層' : ''}`;
  }).join('\n');
}

const RULES = `規則(網站會檢查形狀,違反時積木接不起來):
1. 只能用上面列出的積木 type 和參數;參數值必須是列出的選項或範圍。網站會自己算輸入通道數、輸入維度,不用寫 in_channels。
2. 形狀:影像是 高×寬×通道,序列是 token 數 × 維度,向量是一個數字。網站上沒有批次維度。
3. 只能有一個 ImageInput。要訓練分類模型的話,最後是 Linear(units = 類別數)→ Softmax;內建資料集都是 10 類。
4. 影像要接 Linear 之前,先接 Flatten 或 GlobalAvgPool。
5. LayerNorm、MHSA、MLP、PosEmbed、CLSToken、TakeCLS 只能用在序列上,影像要先用 Patchify 切成 token;BatchNorm 不能用在序列上。
6. Patchify 的 patch 要能整除圖片邊長;MHSA 的維度要能被 heads 整除。
7. Add、Concat 有兩個輸入,要寫兩條連到它的 edge;Add 兩邊形狀要完全一樣,Concat 除了通道以外要一樣。
8. 只支援資料一路往前流的架構(不能有迴圈,沒有 RNN)。
9. 重複的區塊用 modules 定義:模組裡用 ModuleIn 當入口、ModuleOut 當出口,主架構用 {"type": "Module", "params": {"ref": "模組名稱", "repeat": 次數}}。模組裡不能再放模組或 ImageInput;repeat 大於 1 時,模組的輸出形狀要和輸入一樣。
10. 模型會在瀏覽器裡跑,請保持小型(例如卷積核數量 64 以內、Linear 256 以內)。
11. 每個 node 可以加 "note",用一句白話說明這一層在這個架構裡的作用,網站會把它顯示在積木旁邊,和網站算出的實際形狀放在一起。`;

export function buildPrompt(request, current) {
  return `我在用一個學深度學習的網站「積木神經網路」:用積木拼出神經網路,網站會算出每一層的實際形狀、讓我看資料怎麼流動,並產生 PyTorch 程式碼。請幫我用網站的積木拼出架構,回覆一段 JSON,我會貼回網站。

我的需求:${request.trim() || '(請幫我拼一個適合初學者理解的影像分類架構)'}
${current ? `\n目前畫布上的架構(請在這個基礎上修改,我沒提到的部分盡量保持不變):\n${current}\n` : ''}
網站有的積木(type 寫英文名稱):
${blockCatalog()}
另外有 Module、ModuleIn、ModuleOut 三種結構用的積木(見規則 9)。

${RULES}

回覆格式:先給一個 \`\`\`json 程式碼區塊,裡面是完整的架構;JSON 之後再用幾句話說明這個設計。格式範例(一個小 ResNet):
\`\`\`json
${EXAMPLE}
\`\`\``;
}

// 網站檢查出問題時,請 AI 修正
export function fixPrompt({ problems, fixes, layers }) {
  return `我把你給的架構貼進網站,網站檢查出下面的問題,請修正後再給我一次完整的 \`\`\`json(格式和剛才一樣)。
${problems.length ? `\n接不起來的地方:\n${problems.map((p) => `- ${p}`).join('\n')}\n` : ''}${fixes.length ? `\n網站自動改掉的地方(網站不支援原本的寫法):\n${fixes.map((f) => `- ${f}`).join('\n')}\n` : ''}
網站算出的每一層形狀:
${layers}

提醒:${RULES.split('\n').slice(1, 8).join(' ')}`;
}

// 問 AI 這一層:附上網站實際算出的數字,讓回答不要只停在抽象概念
export function layerPrompt({ question, label, typeName, params, ins, out, code, nParams, stats, archList, task, train, note }) {
  const L = [
    '我在用一個學深度學習的網站「積木神經網路」,下面是網站對我拼的架構實際算出來的數字。請用這些具體的數字和形狀來回答,不要只講抽象概念;需要舉例時,就用這個架構和這一層的數字舉例。',
    '',
    `任務:${task}`,
    `訓練狀態:${train}`,
    '',
    '整個架構(形狀是 高×寬×通道 或 token 數 × 維度,沒有批次維度):',
    archList,
    '',
    `我問的這一層:${label}(${typeName})`,
  ];
  if (params) L.push(`參數:${params}`);
  L.push(`輸入形狀:${ins || '(沒有)'};輸出形狀:${out}`);
  if (nParams !== null) L.push(`可學參數:${nParams.toLocaleString('en-US')} 個`);
  if (code) L.push(`對應的 PyTorch 程式碼:\n${code}`);
  if (stats) L.push(`我放進一張圖片後,這一層輸出的數值:${stats}`);
  if (note) L.push(`(拼這個架構時,AI 對這一層的說明是:「${note}」)`);
  L.push('', `我的問題:${question.trim() || '這一層具體做了什麼?為什麼輸出形狀會變成這樣?這些數字代表什麼?'}`);
  return L.join('\n');
}

export function actStats(act) {
  if (!act || !act.data || !act.data.length) return '';
  const a = act.data;
  let mn = Infinity, mx = -Infinity, sum = 0, zero = 0;
  for (const v of a) { if (v < mn) mn = v; if (v > mx) mx = v; sum += v; if (v === 0) zero++; }
  const f = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3));
  return `共 ${a.length.toLocaleString('en-US')} 個數字,最小 ${f(mn)}、最大 ${f(mx)}、平均 ${f(sum / a.length)}${zero ? `,其中 ${((zero / a.length) * 100).toFixed(1)}% 是 0` : ''}`;
}

// ---------- 讀回 AI 的回覆 ----------
const key = (s) => String(s).toLowerCase().replace(/[^a-z0-9一-鿿]/g, '');
const TYPE_ALIAS = {};
const alias = (type, ...names) => { for (const n of names) TYPE_ALIAS[key(n)] = type; };
alias('ImageInput', 'ImageInput', 'input', 'inputlayer', 'image', 'imageinput', 'images');
alias('Conv2d', 'Conv2d', 'conv', 'convolution', 'conv2d', 'convlayer', 'convolution2d');
alias('ConvTranspose', 'ConvTranspose', 'convtranspose2d', 'conv2dtranspose', 'deconv', 'deconvolution', 'transposedconv', 'transposeconv', 'upconv');
alias('MaxPool', 'MaxPool', 'maxpool2d', 'maxpooling2d', 'maxpooling', 'pool', 'pooling');
alias('AvgPool', 'AvgPool', 'avgpool2d', 'averagepooling2d', 'averagepool', 'averagepooling', 'meanpool');
alias('GlobalAvgPool', 'GlobalAvgPool', 'globalaveragepooling2d', 'globalaveragepooling', 'gap', 'adaptiveavgpool2d', 'adaptiveavgpool', 'globalaveragepool', 'globalpool', 'globalavgpooling');
alias('Upsample', 'Upsample', 'upsampling2d', 'upsampling', 'interpolate', 'upsamplingnearest2d');
alias('BatchNorm', 'BatchNorm', 'batchnorm2d', 'batchnorm1d', 'batchnormalization', 'bn');
alias('LayerNorm', 'LayerNorm', 'layernormalization', 'ln', 'norm');
alias('ReLU', 'ReLU', 'relu'); alias('GELU', 'GELU', 'gelu'); alias('Sigmoid', 'Sigmoid', 'sigmoid');
alias('Flatten', 'Flatten', 'flatten');
alias('Linear', 'Linear', 'dense', 'fc', 'fullyconnected', 'linearlayer', 'classifier', 'head');
alias('Dropout', 'Dropout', 'dropout');
alias('Patchify', 'Patchify', 'patchembed', 'patchembedding', 'patches', 'patchembeddings', 'patchpartition');
alias('PosEmbed', 'PosEmbed', 'positionalencoding', 'positionembedding', 'positionalembedding', 'posembedding', 'posencoding', 'positionencoding');
alias('CLSToken', 'CLSToken', 'cls', 'addclstoken', 'classtoken', 'clstokens');
alias('MHSA', 'MHSA', 'multiheadattention', 'multiheadselfattention', 'selfattention', 'attention', 'mha', 'msa');
alias('MLP', 'MLP', 'feedforward', 'ffn', 'mlpblock');
alias('TakeCLS', 'TakeCLS', 'selectcls', 'getcls', 'clsselect', 'extractcls', 'takeclstoken', 'clsoutput');
alias('Add', 'Add', 'residual', 'sum', 'skipadd', 'residualadd', 'shortcut');
alias('Concat', 'Concat', 'concatenate', 'cat', 'skipconcat');
alias('Softmax', 'Softmax', 'softmax', 'output');
alias('Module', 'Module', 'block', 'repeat', 'moduleref');
alias('ModuleIn', 'ModuleIn', 'moduleinput', 'blockinput', 'blockin');
alias('ModuleOut', 'ModuleOut', 'moduleoutput', 'blockoutput', 'blockout');
for (const [t, d] of Object.entries(BLOCKS)) { TYPE_ALIAS[key(d.label)] = t; TYPE_ALIAS[key(d.label.split(/\s/)[0])] ??= t; }

export function resolveType(t) {
  if (t === undefined || t === null) return null;
  if (BLOCKS[t]) return t;
  const s = String(t).replace(/^(?:torch\.)?(?:nn|layers|tf\.keras\.layers|keras\.layers)\./i, '').replace(/\(.*\)$/, '');
  return TYPE_ALIAS[key(s)] || null;
}

const PARAM_ALIAS = {
  Conv2d: { kernel: ['kernel', 'kernelsize', 'k', 'ksize', 'filtersize'], filters: ['filters', 'outchannels', 'channels', 'out', 'outch', 'numfilters', 'nfilters', 'features'], stride: ['stride', 'strides', 's'], padding: ['padding', 'pad'] },
  MaxPool: { size: ['size', 'poolsize', 'kernelsize', 'kernel', 'k', 'pool', 'window'] },
  Upsample: { factor: ['factor', 'scalefactor', 'scale', 'size'] },
  Linear: { units: ['units', 'outfeatures', 'out', 'outdim', 'dim', 'features', 'outputdim', 'outputs', 'size', 'neurons'] },
  Dropout: { rate: ['rate', 'p', 'dropout', 'prob', 'probability'] },
  Patchify: { patch: ['patch', 'patchsize', 'size'], dim: ['dim', 'embeddim', 'embeddingdim', 'hiddendim', 'd', 'dmodel', 'embedding', 'hidden'] },
  MHSA: { heads: ['heads', 'numheads', 'nhead', 'nheads', 'head'] },
  MLP: { hidden: ['hidden', 'hiddendim', 'mlpdim', 'dimfeedforward', 'ffdim', 'hiddensize', 'hiddenfeatures', 'units'] },
  ImageInput: { dataset: ['dataset', 'data'], size: ['size', 'imagesize', 'imgsize', 'resolution', 'inputsize', 'height', 'width'], channels: ['channels', 'inchannels', 'c', 'colorchannels'], classes: ['classes', 'numclasses', 'nclasses'] },
  Module: { ref: ['ref', 'name', 'module', 'block'], repeat: ['repeat', 'times', 'n', 'count', 'depth', 'num', 'repeats'] },
};
PARAM_ALIAS.ConvTranspose = PARAM_ALIAS.Conv2d;
PARAM_ALIAS.AvgPool = PARAM_ALIAS.MaxPool;
const QUIET = new Set(['inchannels', 'infeatures', 'bias', 'inputdim', 'indim', 'inplace', 'eps', 'momentum', 'affine', 'batchfirst', 'id', 'type', 'name', 'note', 'inputs', 'input', 'from', 'params', 'activation', 'act', 'dim'].map(key));
const DS_ALIAS = { mnist: 'mnist', fashion: 'fashion', fashionmnist: 'fashion', cifar10: 'cifar10', cifar: 'cifar10', custom: 'custom', 自己的資料: 'custom' };
const ACT = { relu: 'ReLU', gelu: 'GELU', sigmoid: 'Sigmoid', softmax: 'Softmax' };

// 寬鬆的 JSON:去掉註解、結尾多的逗號、彎引號
function lenientParse(s) {
  s = s.replace(/[“”]/g, '"').replace(/[‘’]/g, "'");
  let out = '', inStr = false, q = '';
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (inStr) { out += c; if (c === '\\') { out += s[++i] ?? ''; } else if (c === q) inStr = false; continue; }
    if (c === '"') { inStr = true; q = c; out += c; continue; }
    if (c === '/' && s[i + 1] === '/') { while (i < s.length && s[i] !== '\n') i++; out += '\n'; continue; }
    if (c === '/' && s[i + 1] === '*') { i = s.indexOf('*/', i + 2); if (i < 0) break; i++; continue; }
    if (c === '#') { while (i < s.length && s[i] !== '\n') i++; out += '\n'; continue; }
    out += c;
  }
  out = out.replace(/\((\s*-?\d+(?:\s*,\s*-?\d+)*\s*,?\s*)\)/g, '[$1]'); // Python 的 tuple:(3, 3) → [3, 3]
  out = out.replace(/,\s*([}\]])/g, '$1').replace(/\bTrue\b/g, 'true').replace(/\bFalse\b/g, 'false').replace(/\bNone\b/g, 'null');
  try { return JSON.parse(out); } catch (e) {
    // Python dict 的寫法:{'type': 'Conv2d'}
    if (!out.includes("'")) throw e;
    return JSON.parse(out.replace(/'((?:[^'\\\n]|\\.)*)'/g, (m, s) => JSON.stringify(s.replace(/\\'/g, "'"))));
  }
}
// 從整段回覆裡找出架構的 JSON
function extractJSON(text) {
  const cands = [];
  for (const m of text.matchAll(/```[a-zA-Z]*\s*\n([\s\S]*?)```/g)) cands.push(m[1]);
  for (const [o, cl] of [['{', '}'], ['[', ']']]) {
    const a = text.indexOf(o), b = text.lastIndexOf(cl);
    if (a >= 0 && b > a) cands.push(text.slice(a, b + 1));
  }
  let best = null, lastErr = null;
  for (const c of cands.sort((x, y) => y.length - x.length)) {
    try {
      let j = lenientParse(c);
      if (Array.isArray(j)) j = { nodes: j }; // 只給了一串層
      if (j && !j.nodes && !j.layers) { const inner = Object.values(j).find((v) => v && typeof v === 'object' && (v.nodes || v.layers)); if (inner) j = { ...inner, modules: inner.modules || j.modules }; }
      if (j && (j.nodes || j.layers)) { best = j; break; }
    } catch (e) { lastErr = e; }
  }
  if (!best) throw new Error(lastErr ? `找不到能讀的 JSON(${lastErr.message})。請確認有把 AI 回覆裡的 \`\`\`json 區塊一起貼上。` : '回覆裡找不到架構的 JSON。請確認有把 AI 回覆裡的 ```json 區塊一起貼上。');
  return best;
}

function snap(p, v, label, fixes) {
  if (p.type === 'select') {
    if (typeof p.default === 'number') {
      let n = Number(v);
      if (p.key === 'rate' && n > 1) n /= 100;
      if (!Number.isFinite(n)) { fixes.push(`${label}的 ${p.key}「${v}」看不懂,改用預設 ${p.default}`); return p.default; }
      if (p.options.includes(n)) return n;
      const best = p.options.reduce((a, b) => (Math.abs(b - n) < Math.abs(a - n) ? b : a));
      fixes.push(`${label}的 ${p.key} 是 ${v},網站只有 ${p.options.join('/')},改成最接近的 ${best}`);
      return best;
    }
    const s = String(v).toLowerCase();
    if (p.key === 'dataset') { const d = DS_ALIAS[key(s)]; if (d) return d; fixes.push(`資料集「${v}」網站沒有,改用 MNIST`); return 'mnist'; }
    if (p.key === 'padding') {
      if (s === 'same' || s === 'valid') return s;
      const n = Number(v);
      if (Number.isFinite(n)) { const r = n === 0 ? 'valid' : 'same'; fixes.push(`${label}的 padding=${v} 換成網站的 ${r}${n > 0 ? '(輸出尺寸和輸入一樣)' : '(不補邊)'}`); return r; }
    }
    if (p.options.includes(s)) return s;
    fixes.push(`${label}的 ${p.key}「${v}」網站沒有,改用預設 ${p.default}`);
    return p.default;
  }
  if (p.type === 'int') {
    const n = Math.round(Number(v));
    if (!Number.isFinite(n)) { fixes.push(`${label}的 ${p.key}「${v}」看不懂,改用預設 ${p.default}`); return p.default; }
    const c = Math.max(p.min, Math.min(p.max, n));
    if (c !== n) fixes.push(`${label}的 ${p.key} 是 ${n},網站的範圍是 ${p.min}~${p.max},改成 ${c}`);
    return c;
  }
  return String(v);
}

// 一張圖(主架構或一個模組)
function normGraph(g, where, fixes, problems, moduleNames) {
  let rawNodes = g.nodes || g.layers || [];
  if (!Array.isArray(rawNodes)) rawNodes = Object.entries(rawNodes).map(([id, n]) => ({ id, ...n }));
  const nodes = [], edges = [], idMap = {}, ignored = new Set();
  let inputShape = null; // Keras 的 input_shape,沒有圖片輸入時用來補
  const used = new Set();
  const newId = (base) => { let s = String(base || 'n').replace(/\s+/g, '_'); let k = 2; const b = s; while (used.has(s)) s = `${b}_${k++}`; used.add(s); return s; };
  const inputsOf = {};
  const bypass = {}; // 被拿掉的積木 → 它的上一塊
  for (const [i, n0] of rawNodes.entries()) {
    const n = typeof n0 === 'string' ? { type: n0 } : n0 || {};
    const origId = n.id ?? n.name ?? `n${i + 1}`;
    const rawType = n.type ?? n.layer ?? n.op ?? n.kind ?? n.block;
    const type = resolveType(rawType);
    const ins = n.inputs ?? n.input ?? n.from ?? n.in ?? n.prev;
    if (!type) {
      fixes.push(`${where}網站沒有「${rawType}」這種積木,先拿掉了(它前後的積木直接接起來)`);
      bypass[origId] = ins;
      continue;
    }
    const id = newId(origId);
    idMap[origId] = id;
    if (ins !== undefined && ins !== null) inputsOf[id] = Array.isArray(ins) ? ins : [ins];
    const d = BLOCKS[type];
    const label = `${where}${d.label}「${origId}」`;
    const src = { ...(n.params || n.args || n.config || {}) };
    for (const [k, v] of Object.entries(n)) if (!['id', 'type', 'layer', 'op', 'kind', 'block', 'params', 'args', 'config', 'note', 'inputs', 'input', 'from', 'in', 'prev', 'name', 'comment', 'desc', 'description'].includes(k)) src[k] ??= v;
    if (type === 'Module' && n.name && !src.ref && !n.id) src.ref = n.name;
    const params = defaultParams(type);
    const aliases = PARAM_ALIAS[type] || {};
    const taken = new Set();
    for (const p of d.params) {
      const names = aliases[p.key] || [p.key];
      const hit = Object.keys(src).find((k) => names.includes(key(k)) && !taken.has(k));
      if (hit === undefined) continue;
      taken.add(hit);
      let v = src[hit];
      if (Array.isArray(v)) v = v[0]; // kernel_size: [3, 3]
      params[p.key] = snap(p, v, label, fixes);
    }
    let act = null;
    for (const [k, v] of Object.entries(src)) {
      if (taken.has(k)) continue;
      const kk = key(k);
      if ((kk === 'inputshape' || kk === 'inputsize') && Array.isArray(v)) { inputShape ??= v.map(Number); continue; }
      if ((kk === 'activation' || kk === 'act') && v) { act = ACT[key(v)]; if (!act && key(v) !== 'linear' && key(v) !== 'none') fixes.push(`${label}的 activation「${v}」網站沒有,先拿掉了`); continue; }
      if (!QUIET.has(kk)) ignored.add(k);
    }
    if (type === 'ImageInput' && params.dataset === 'cifar10' && !Object.keys(src).some((k) => (aliases.channels || []).includes(key(k)))) params.channels = 3;
    if (type === 'ImageInput' && params.dataset === 'cifar10' && !Object.keys(src).some((k) => (aliases.size || []).includes(key(k)))) params.size = 32;
    if (type === 'Module' && moduleNames && !moduleNames.has(params.ref)) {
      const m = [...moduleNames].find((x) => key(x) === key(params.ref));
      if (m) params.ref = m; else problems.push(`${label}用的模組「${params.ref}」在 modules 裡找不到定義`);
    }
    const node = { id, type, params };
    if (typeof n.note === 'string' && n.note.trim()) node.note = n.note.trim().slice(0, 200);
    else if (typeof (n.comment ?? n.desc ?? n.description) === 'string') node.note = String(n.comment ?? n.desc ?? n.description).trim().slice(0, 200);
    nodes.push(node);
    if (act) {
      const aid = newId(`${id}_${act.toLowerCase()}`);
      nodes.push({ id: aid, type: act, params: {} });
      fixes.push(`${label}寫了 activation="${act.toLowerCase()}",網站把激活函數當成獨立的一塊,在它後面加了一塊 ${BLOCKS[act].label}`);
      idMap[`${origId}::out`] = aid;
    }
  }
  if (ignored.size) fixes.push(`${where}忽略了網站用不到的參數:${[...ignored].slice(0, 8).join('、')}(網站會自己算輸入的通道數和維度)`);

  // 把 id 對應到放上畫布的積木(被拿掉的積木往前找)
  const resolve = (ref, seen = new Set()) => {
    if (ref === undefined || ref === null) return null;
    const r = String(ref);
    if (idMap[`${r}::out`]) return idMap[`${r}::out`];
    if (idMap[r]) return idMap[r];
    if (r in bypass && !seen.has(r)) { seen.add(r); const b = bypass[r]; return resolve(Array.isArray(b) ? b[0] : b, seen); }
    return undefined;
  };
  const addEdge = (a, b, raw) => {
    if (b !== undefined && b !== null && String(b) in bypass && !idMap[String(b)]) return; // 連到被拿掉的積木:改由它的下一塊接上一塊
    const from = resolve(a); let to = resolve(b);
    if (to !== undefined && idMap[`${b}::out`] === to) to = idMap[String(b)]; // 連進「有 activation 的層」時連到層本身
    if (from === null) return;
    if (from === undefined || to === undefined || to === null) { problems.push(`${where}連線 ${JSON.stringify(raw)} 用到不存在的積木 id`); return; }
    if (from === to) return;
    edges.push([from, to]);
  };
  // activation 拆出來的那塊:層 → 激活函數
  for (const k of Object.keys(idMap)) if (k.endsWith('::out')) edges.push([idMap[k.slice(0, -5)], idMap[k]]);

  const rawEdges = g.edges ?? g.connections ?? g.links;
  if (Array.isArray(rawEdges) && rawEdges.length) {
    const pairs = rawEdges.map((e) => {
      if (Array.isArray(e)) return [e[0], e[1], e];
      if (e && typeof e === 'object') return [e.from ?? e.source ?? e.src, e.to ?? e.target ?? e.dst, e];
      if (typeof e === 'string' && /->|→/.test(e)) { const [a, b] = e.split(/\s*(?:->|→)\s*/); return [a, b, e]; }
      return null;
    }).filter(Boolean);
    // 被拿掉的積木:它的上一塊 = 連進它的那條線的來源
    for (const [a, b] of pairs) if (String(b) in bypass && bypass[String(b)] === undefined) bypass[String(b)] = a;
    for (const [a, b, raw] of pairs) addEdge(a, b, raw);
  } else if (Object.keys(inputsOf).length) {
    for (const [id, ins] of Object.entries(inputsOf)) {
      const orig = Object.keys(idMap).find((k) => idMap[k] === id && !k.endsWith('::out'));
      for (const a of ins) addEdge(a, orig, `${a}→${orig}`);
    }
  } else {
    // 沒寫連線:依順序串起來(拆出來的激活函數已經接好了)
    const heads = nodes.filter((n) => !edges.some(([, b]) => b === n.id));
    for (let i = 1; i < heads.length; i++) {
      const prevTail = (() => { let t = heads[i - 1].id; for (;;) { const nx = edges.find(([a]) => a === t); if (!nx) return t; t = nx[1]; } })();
      edges.push([prevTail, heads[i].id]);
    }
    if (nodes.length > 1) fixes.push(`${where}AI 沒有寫連線(edges),網站照積木的順序一塊接一塊串起來`);
  }

  // 每塊積木的輸入數量
  const seen = new Set(), keep = [];
  for (const e of edges) { const k = `${e[0]}>${e[1]}`; if (!seen.has(k)) { seen.add(k); keep.push(e); } }
  const byTo = {};
  for (const e of keep) (byTo[e[1]] = byTo[e[1]] || []).push(e);
  const final = [];
  for (const n of nodes) {
    const es = byTo[n.id] || [];
    const nIn = BLOCKS[n.type].nIn;
    if (es.length > nIn) {
      const d = BLOCKS[n.type];
      if (nIn === 0) problems.push(`${where}${d.label}「${n.id}」不能有輸入,多的連線拿掉了`);
      else problems.push(`${where}${d.label}「${n.id}」只能有 ${nIn} 個輸入,卻連了 ${es.length} 條;只保留前 ${nIn} 條${nIn === 1 ? '(要合併兩路請用 Add 或 Concat)' : '(三路以上請分兩次 Add / Concat)'}`);
    }
    es.slice(0, nIn).forEach((e, port) => final.push([e[0], e[1], port]));
  }
  return { nodes, edges: final, inputShape };
}

// 回傳 { tpl, fixes, problems }:tpl 可以直接交給 loadGraph
export function parseReply(text) {
  if (!text || !text.trim()) throw new Error('還沒有貼上 AI 的回覆。');
  const j = extractJSON(text);
  const fixes = [], problems = [];
  const modulesRaw = j.modules || j.blocks || {};
  const moduleNames = new Set(Object.keys(modulesRaw));
  const tpl = normGraph(j, '', fixes, problems, moduleNames);
  tpl.modules = {};
  for (const [name0, m] of Object.entries(modulesRaw)) {
    const name = name0.replace(/[^A-Za-z0-9_]/g, '_').replace(/^(\d)/, '_$1') || 'Block';
    if (name !== name0) { fixes.push(`模組名稱「${name0}」改成 ${name}(網站的模組名稱只能用英文字母、數字、底線,PyTorch 類別才寫得出來)`); for (const n of tpl.nodes) if (n.type === 'Module' && n.params.ref === name0) n.params.ref = name; }
    const g = normGraph(m, `模組 ${name} 裡:`, fixes, problems, null);
    // 模組只能有一個 ModuleIn、一個 ModuleOut;沒寫就補上
    const ins = g.nodes.filter((n) => n.type === 'ModuleIn'), outs = g.nodes.filter((n) => n.type === 'ModuleOut');
    const bad = g.nodes.filter((n) => n.type === 'ImageInput' || n.type === 'Module');
    for (const b of bad) { problems.push(`模組 ${name} 裡不能放${BLOCKS[b.type].label},拿掉了`); g.nodes = g.nodes.filter((n) => n !== b); g.edges = g.edges.filter(([a, c]) => a !== b.id && c !== b.id); }
    if (!ins.length) {
      const first = g.nodes.find((n) => n.type !== 'ModuleOut' && !g.edges.some(([, b]) => b === n.id));
      g.nodes.unshift({ id: '__in', type: 'ModuleIn', params: {} });
      if (first) g.edges.push(['__in', first.id, 0]);
      fixes.push(`模組 ${name} 沒有 ModuleIn(入口),網站幫它補上`);
    }
    if (!outs.length) {
      const last = [...g.nodes].reverse().find((n) => n.type !== 'ModuleIn' && !g.edges.some(([a]) => a === n.id));
      g.nodes.push({ id: '__out', type: 'ModuleOut', params: {} });
      if (last) g.edges.push([last.id, '__out', 0]);
      fixes.push(`模組 ${name} 沒有 ModuleOut(出口),網站幫它補上`);
    }
    if (ins.length > 1 || outs.length > 1) problems.push(`模組 ${name} 要剛好一個 ModuleIn 和一個 ModuleOut`);
    tpl.modules[name] = g;
  }
  // 主架構:只能有一個圖片輸入;沒有就補在最前面
  const inputs = tpl.nodes.filter((n) => n.type === 'ImageInput');
  if (!inputs.length) {
    const first = tpl.nodes.find((n) => !tpl.edges.some(([, b]) => b === n.id));
    const p = defaultParams('ImageInput');
    const s = tpl.inputShape;
    if (s && s.length === 3) {
      const chw = (s[0] === 1 || s[0] === 3) && s[2] > 3; // PyTorch 的 通道×高×寬
      const H = chw ? s[1] : s[0], C = chw ? s[0] : s[2];
      p.channels = C >= 3 ? 3 : 1;
      p.size = [28, 32, 64].reduce((a, b) => (Math.abs(b - H) < Math.abs(a - H) ? b : a));
      if (p.channels === 3) p.dataset = 'cifar10'; // 彩色就用 CIFAR-10(網站會縮放到指定尺寸)
    }
    tpl.nodes.unshift({ id: '__img', type: 'ImageInput', params: p });
    if (first) tpl.edges.push(['__img', first.id, 0]);
    fixes.push(`AI 沒有放「圖片輸入」,網站補了一塊在最前面(${s ? `依 input_shape ${JSON.stringify(s)} 設成 ` : ''}${p.size}×${p.size} ${p.channels === 1 ? '灰階' : '彩色'})`);
  }
  delete tpl.inputShape;
  for (const n of tpl.nodes) if (n.type === 'ModuleIn' || n.type === 'ModuleOut') problems.push(`主架構裡不能放${BLOCKS[n.type].label},它只能放在模組裡`);
  tpl.nodes = tpl.nodes.filter((n) => n.type !== 'ModuleIn' && n.type !== 'ModuleOut');
  const ids = new Set(tpl.nodes.map((n) => n.id));
  tpl.edges = tpl.edges.filter(([a, b]) => ids.has(a) && ids.has(b));
  if (tpl.nodes.length > 80) throw new Error(`架構有 ${tpl.nodes.length} 塊積木,太大了;請 AI 用 modules 和 repeat 把重複的部分包起來。`);
  return { tpl, fixes, problems };
}

export { DATASETS };
