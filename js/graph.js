// 架構圖:分析(拓撲排序、形狀推算、錯誤)與範本
import { BLOCKS, ShapeError, defaultParams } from './blocks.js';

// graph = { nodes: {id: {id, type, params, x, y}}, edges: [{from, to, port}] }
export function analyze(graph) {
  const ids = Object.keys(graph.nodes);
  const res = { order: [], shapes: {}, errors: {}, codes: {}, blocked: new Set(), unreachable: new Set(), parents: {}, children: {}, inputId: null, global: null };
  for (const id of ids) { res.parents[id] = []; res.children[id] = []; }
  for (const e of graph.edges) {
    if (!graph.nodes[e.from] || !graph.nodes[e.to]) continue;
    res.parents[e.to][e.port] = e.from;
    res.children[e.from].push(e.to);
  }
  const inputs = ids.filter((id) => graph.nodes[id].type === 'ImageInput');
  if (inputs.length === 0) { res.global = '畫布上需要一個「圖片輸入」積木。'; res.globalCode = 'no-input'; return res; }
  res.inputId = inputs[0];
  for (const extra of inputs.slice(1)) { res.errors[extra] = '只能有一個圖片輸入,這個不會被使用。'; res.codes[extra] = 'multi-input'; }

  // Kahn 拓撲排序
  const indeg = {};
  for (const id of ids) indeg[id] = res.parents[id].filter(Boolean).length;
  const q = ids.filter((id) => indeg[id] === 0);
  const topo = [];
  while (q.length) {
    const id = q.shift(); topo.push(id);
    for (const c of res.children[id]) if (--indeg[c] === 0) q.push(c);
  }
  if (topo.length < ids.length) {
    for (const id of ids) if (!topo.includes(id)) { res.errors[id] = '這裡形成了迴圈。目前只支援資料一路往前流的架構。'; res.codes[id] = 'cycle'; }
  }

  // 從輸入可以走到的節點
  const reach = new Set([res.inputId]);
  for (const id of topo) if (reach.has(id)) for (const c of res.children[id]) reach.add(c);
  for (const id of ids) if (!reach.has(id)) res.unreachable.add(id);

  for (const id of topo) {
    if (!reach.has(id) || res.errors[id]) continue;
    const node = graph.nodes[id], def = BLOCKS[node.type];
    if (node.type === 'ImageInput') { res.shapes[id] = def.shape([], node.params); res.order.push(id); continue; }
    const ps = res.parents[id];
    const connected = ps.slice(0, def.nIn).filter(Boolean);
    if (connected.length < def.nIn) {
      res.errors[id] = def.nIn === 2 ? `這塊需要兩個輸入,目前只接了 ${connected.length} 個。` : '這塊還沒有接上輸入。';
      res.codes[id] = 'missing-input';
      continue;
    }
    if (connected.some((p) => !res.shapes[p])) { res.blocked.add(id); continue; }
    try {
      res.shapes[id] = def.shape(connected.map((p) => res.shapes[p]), node.params);
      res.order.push(id);
    } catch (e) {
      if (e instanceof ShapeError) { res.errors[id] = e.message; res.codes[id] = e.code; } else throw e;
    }
  }
  res.valid = res.order.length > 0 && !Object.keys(res.errors).some((id) => reach.has(id)) && res.blocked.size === 0;
  // 出口:可到達且沒有往下接的節點
  res.sinks = res.order.filter((id) => !res.children[id].some((c) => res.order.includes(c)));
  return res;
}

// ---------- 範本 ----------
const n = (id, type, params = {}) => ({ id, type, params: { ...defaultParams(type), ...params } });

function chain(ids) { const e = []; for (let i = 1; i < ids.length; i++) e.push([ids[i - 1], ids[i]]); return e; }

function lenet() {
  const nodes = [n('in', 'ImageInput'), n('c1', 'Conv2d', { kernel: 5, filters: 6 }), n('r1', 'ReLU'), n('p1', 'MaxPool'),
    n('c2', 'Conv2d', { kernel: 5, filters: 16, padding: 'valid' }), n('r2', 'ReLU'), n('p2', 'MaxPool'), n('f', 'Flatten'),
    n('l1', 'Linear', { units: 120 }), n('r3', 'ReLU'), n('l2', 'Linear', { units: 84 }), n('r4', 'ReLU'), n('l3', 'Linear', { units: 10 }), n('sm', 'Softmax')];
  return { name: 'LeNet', nodes, edges: chain(nodes.map((x) => x.id)) };
}

function vgg() {
  const nodes = [n('in', 'ImageInput'), n('c1', 'Conv2d', { filters: 16 }), n('r1', 'ReLU'), n('c2', 'Conv2d', { filters: 16 }), n('r2', 'ReLU'), n('p1', 'MaxPool'),
    n('c3', 'Conv2d', { filters: 32 }), n('r3', 'ReLU'), n('c4', 'Conv2d', { filters: 32 }), n('r4', 'ReLU'), n('p2', 'MaxPool'),
    n('f', 'Flatten'), n('l1', 'Linear', { units: 64 }), n('r5', 'ReLU'), n('d', 'Dropout'), n('l2', 'Linear', { units: 10 }), n('sm', 'Softmax')];
  return { name: 'VGG(縮小版)', nodes, edges: chain(nodes.map((x) => x.id)) };
}

function resnet() {
  const nodes = [n('in', 'ImageInput'), n('c0', 'Conv2d', { filters: 16 }), n('b0', 'BatchNorm'), n('r0', 'ReLU'),
    n('blk', 'Module', { ref: 'ResBlock', repeat: 2 }),
    n('p', 'MaxPool'), n('gap', 'GlobalAvgPool'), n('l', 'Linear', { units: 10 }), n('sm', 'Softmax')];
  const ResBlock = {
    nodes: [n('in', 'ModuleIn'), n('c1', 'Conv2d', { filters: 16 }), n('b1', 'BatchNorm'), n('r1', 'ReLU'),
      n('c2', 'Conv2d', { filters: 16 }), n('b2', 'BatchNorm'), n('add', 'Add'), n('r2', 'ReLU'), n('out', 'ModuleOut')],
    edges: [...chain(['in', 'c1', 'b1', 'r1', 'c2', 'b2', 'add']), ['in', 'add'], ...chain(['add', 'r2', 'out'])],
  };
  return { name: 'ResNet(縮小版)', nodes, edges: chain(nodes.map((x) => x.id)), modules: { ResBlock } };
}

function vit() {
  const nodes = [n('in', 'ImageInput'), n('pt', 'Patchify', { patch: 7, dim: 32 }), n('cls', 'CLSToken'), n('pos', 'PosEmbed'),
    n('enc', 'Module', { ref: 'Encoder', repeat: 2 }),
    n('ln', 'LayerNorm'), n('tc', 'TakeCLS'), n('l', 'Linear', { units: 10 }), n('sm', 'Softmax')];
  const Encoder = {
    nodes: [n('in', 'ModuleIn'), n('ln1', 'LayerNorm'), n('at', 'MHSA', { heads: 4 }), n('add1', 'Add'),
      n('ln2', 'LayerNorm'), n('mlp', 'MLP', { hidden: 64 }), n('add2', 'Add'), n('out', 'ModuleOut')],
    edges: [['in', 'ln1'], ['ln1', 'at'], ['at', 'add1'], ['in', 'add1'], ['add1', 'ln2'], ['ln2', 'mlp'], ['mlp', 'add2'], ['add1', 'add2'], ['add2', 'out']],
  };
  return { name: 'ViT(縮小版)', nodes, edges: chain(nodes.map((x) => x.id)), modules: { Encoder } };
}

function unet() {
  const nodes = [n('in', 'ImageInput'), n('e1', 'Conv2d', { filters: 16 }), n('e1r', 'ReLU'), n('p1', 'MaxPool'),
    n('e2', 'Conv2d', { filters: 32 }), n('e2r', 'ReLU'), n('p2', 'MaxPool'), n('b', 'Conv2d', { filters: 64 }), n('br', 'ReLU'),
    n('u1', 'Upsample'), n('cat1', 'Concat'), n('d1', 'Conv2d', { filters: 32 }), n('d1r', 'ReLU'),
    n('u2', 'Upsample'), n('cat2', 'Concat'), n('d2', 'Conv2d', { filters: 16 }), n('d2r', 'ReLU'),
    n('o', 'Conv2d', { kernel: 1, filters: 1 }), n('sg', 'Sigmoid')];
  const edges = [...chain(['in', 'e1', 'e1r', 'p1', 'e2', 'e2r', 'p2', 'b', 'br', 'u1']), ['u1', 'cat1'], ['e2r', 'cat1'],
    ...chain(['cat1', 'd1', 'd1r', 'u2']), ['u2', 'cat2'], ['e1r', 'cat2'], ...chain(['cat2', 'd2', 'd2r', 'o', 'sg'])];
  return { name: 'U-Net(縮小版)', nodes, edges };
}

export const TEMPLATES = { lenet, vgg, resnet, vit, unet };
export const TEMPLATE_LABELS = { lenet: 'LeNet', vgg: 'VGG(縮小版)', resnet: 'ResNet(縮小版)', vit: 'ViT(縮小版)', unet: 'U-Net(縮小版)' };

// 自動排版:x 依最長路徑深度,y 依同一層的順序
export function autoLayout(tpl, perRow = 99) {
  const depth = {}, parents = {};
  for (const nd of tpl.nodes) parents[nd.id] = [];
  for (const [a, b] of tpl.edges) if (parents[b] && parents[a]) parents[b].push(a);
  // 有迴圈時(例如 AI 給的架構接回自己),走到正在計算中的積木就當作深度 0,不會無限遞迴;
  // 迴圈本身交給形狀分析標成錯誤
  const busy = new Set();
  const d = (id) => {
    if (depth[id] != null) return depth[id];
    if (busy.has(id)) return 0;
    busy.add(id);
    const v = parents[id].length ? Math.max(...parents[id].map(d)) + 1 : 0;
    busy.delete(id);
    return (depth[id] = v);
  };
  for (const nd of tpl.nodes) d(nd.id);
  // 匯流點(Add/Concat)的較深那一路往下排,捷徑留在上面
  const level = {};
  for (const nd of tpl.nodes) level[nd.id] = 0;
  const ancestors = (id, acc = new Set()) => { acc.add(id); for (const p of parents[id]) if (!acc.has(p)) ancestors(p, acc); return acc; };
  for (const nd of tpl.nodes) {
    const ps = parents[nd.id];
    if (ps.length < 2) continue;
    const sorted = ps.slice().sort((a, b) => depth[a] - depth[b]);
    const dmin = depth[sorted[0]];
    for (const a of ancestors(sorted[sorted.length - 1])) if (depth[a] > dmin) level[a]++;
  }
  const used = {}, lvOf = {};
  for (const nd of tpl.nodes) {
    let lv = level[nd.id];
    while (used[`${depth[nd.id]}:${lv}`]) lv++;
    used[`${depth[nd.id]}:${lv}`] = 1;
    lvOf[nd.id] = lv;
  }
  // 太長時折成好幾排(像蛇一樣),每排的高度依該排最深的分支決定
  const rowOf = (id) => Math.floor(depth[id] / perRow);
  const rowLevels = {};
  for (const nd of tpl.nodes) rowLevels[rowOf(nd.id)] = Math.max(rowLevels[rowOf(nd.id)] ?? 0, lvOf[nd.id]);
  const rowY = {}; let y = 30;
  const nRows = Math.max(...Object.keys(rowLevels).map(Number)) + 1;
  for (let r = 0; r < nRows; r++) { rowY[r] = y; y += ((rowLevels[r] ?? 0) + 1) * 105 + 45; }
  const pos = {};
  for (const nd of tpl.nodes) {
    pos[nd.id] = { x: 30 + (depth[nd.id] % perRow) * 150, y: rowY[rowOf(nd.id)] + lvOf[nd.id] * 105 };
  }
  return pos;
}
