// 由架構圖產生對應的 PyTorch 程式碼,並記錄每個積木對應的行號
import { transformPy, datasetPy } from './notebook.js';
const BASE = {
  Conv2d: 'conv', ConvTranspose: 'deconv', MaxPool: 'pool', AvgPool: 'avgpool', GlobalAvgPool: 'gap', Upsample: 'up',
  BatchNorm: 'bn', LayerNorm: 'ln', ReLU: 'relu', GELU: 'gelu', Sigmoid: 'sigmoid', Flatten: 'flatten', Linear: 'fc',
  Dropout: 'drop', Patchify: 'patch_embed', PosEmbed: 'pos_embed', CLSToken: 'cls_token', MHSA: 'attn', MLP: 'mlp', Softmax: 'softmax',
};

export const HELPERS = {
  Patchify: `class PatchEmbed(nn.Module):
    """把圖片切成 patch,每塊投影成一個 token"""
    def __init__(self, in_ch, dim, patch):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)

    def forward(self, x):                       # [B, C, H, W]
        x = self.proj(x)                        # [B, dim, H/p, W/p]
        return x.flatten(2).transpose(1, 2)     # [B, N, dim]`,
  CLSToken: `class CLSToken(nn.Module):
    """在序列最前面加一個可學習的 CLS token"""
    def __init__(self, dim):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):                       # [B, N, dim]
        return torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1)`,
  PosEmbed: `class PosEmbed(nn.Module):
    """可學習的位置編碼"""
    def __init__(self, n, dim):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, n, dim))

    def forward(self, x):
        return x + self.pos`,
  MHSA: `class SelfAttention(nn.Module):
    """多頭自注意力:Q、K、V 都由同一個輸入算出來"""
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, x):                       # [B, N, dim]
        B, N, D = x.shape
        h, d = self.heads, D // self.heads
        q = self.q(x).view(B, N, h, d).transpose(1, 2)   # [B, 頭, N, d]
        k = self.k(x).view(B, N, h, d).transpose(1, 2)
        v = self.v(x).view(B, N, h, d).transpose(1, 2)
        attn = torch.softmax(q @ k.transpose(-2, -1) / d ** 0.5, dim=-1)  # [B, 頭, N, N]
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.o(out)`,
};

export const tshape = (s) => s.length === 3 ? `[B, ${s[2]}, ${s[0]}, ${s[1]}]` : s.length === 2 ? `[B, ${s[0]}, ${s[1]}]` : `[B, ${s[0]}]`;

export function initExpr(type, p, ins, out) {
  const s = ins[0];
  switch (type) {
    case 'Conv2d': {
      const base = `nn.Conv2d(${s[2]}, ${p.filters}, kernel_size=${p.kernel}${p.stride > 1 ? `, stride=${p.stride}` : ''}`;
      if (p.padding !== 'same') return `${base})`;
      if (p.stride === 1) return `${base}, padding='same')`;
      // 步長大於 1 時,照 TF 的 same 規則補邊(多出來的一格補在右下)
      const pads = [s[0], s[1]].map((n) => { const t = Math.max((Math.ceil(n / p.stride) - 1) * p.stride + p.kernel - n, 0); return [Math.floor(t / 2), t - Math.floor(t / 2)]; });
      if (pads.every(([a, b]) => !a && !b)) return `${base})`;
      return `nn.Sequential(nn.ZeroPad2d((${pads[1][0]}, ${pads[1][1]}, ${pads[0][0]}, ${pads[0][1]})), ${base}))`;
    }
    case 'ConvTranspose': {
      if (p.padding !== 'same') return `nn.ConvTranspose2d(${s[2]}, ${p.filters}, kernel_size=${p.kernel}, stride=${p.stride})`;
      const pad = Math.max(0, Math.ceil((p.kernel - p.stride) / 2)), op = p.stride + 2 * pad - p.kernel;
      return `nn.ConvTranspose2d(${s[2]}, ${p.filters}, kernel_size=${p.kernel}, stride=${p.stride}, padding=${pad}, output_padding=${op})`;
    }
    case 'MaxPool': return `nn.MaxPool2d(${p.size})`;
    case 'AvgPool': return `nn.AvgPool2d(${p.size})`;
    case 'GlobalAvgPool': return 'nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())';
    case 'Upsample': return `nn.Upsample(scale_factor=${p.factor}, mode='nearest')`;
    case 'BatchNorm': return s.length === 3 ? `nn.BatchNorm2d(${s[2]})` : `nn.BatchNorm1d(${s[0]})`;
    case 'LayerNorm': return `nn.LayerNorm(${s[s.length - 1]})`;
    case 'ReLU': return 'nn.ReLU()';
    case 'GELU': return "nn.GELU(approximate='tanh')";
    case 'Sigmoid': return 'nn.Sigmoid()';
    case 'Flatten': return 'nn.Flatten()';
    case 'Linear': return `nn.Linear(${s[s.length - 1]}, ${p.units})`;
    case 'Dropout': return `nn.Dropout(${p.rate})`;
    case 'Patchify': return `PatchEmbed(${s[2]}, ${p.dim}, patch=${p.patch})`;
    case 'PosEmbed': return `PosEmbed(${s[0]}, ${s[1]})`;
    case 'CLSToken': return `CLSToken(${s[1]})`;
    case 'MHSA': return `SelfAttention(${s[1]}, heads=${p.heads})`;
    case 'MLP': { const D = s[s.length - 1]; return `nn.Sequential(nn.Linear(${D}, ${p.hidden}), nn.GELU(approximate='tanh'), nn.Linear(${p.hidden}, ${D}))`; }
    case 'Softmax': return 'nn.Softmax(dim=-1)';
    default: return null;
  }
}

const pad = (s, w) => s + ' '.repeat(Math.max(1, w - s.length));

function exprFor(node, id, ps, name, an) {
  if (node.type === 'Add') return `${ps[0]} + ${ps[1]}`;
  if (node.type === 'Concat') return `torch.cat([${ps[0]}, ${ps[1]}], dim=${an.shapes[id].length === 3 ? 1 : an.shapes[id].length === 2 ? 2 : 1})`;
  if (node.type === 'TakeCLS') return `${ps[0]}[:, 0]`;
  return `self.${name}(${ps[0]})`;
}

// 一段 forward:ids 依序產生程式碼。entryVar 對應到「外部輸入」
function body(graph, an, ids, isInside, entryVar, markLocal) {
  const init = [], fwd = [], names = {}, counters = {}, vars = {};
  for (const id of ids) {
    const t = graph.nodes[id].type;
    if (!BASE[t]) continue;
    counters[t] = (counters[t] || 0) + 1;
    names[id] = `${BASE[t]}${counters[t]}`;
  }
  for (const id of ids) {
    const node = graph.nodes[id];
    if (!names[id]) continue;
    const ins = an.parents[id].filter(Boolean).map((p) => an.shapes[p]);
    markLocal(id, 'init', init.length);
    init.push(`        self.${names[id]} = ${initExpr(node.type, node.params, ins, an.shapes[id])}`);
  }
  let k = 0;
  for (const id of ids) {
    const node = graph.nodes[id];
    const ps = an.parents[id].filter(Boolean).map((p) => (isInside(p) ? vars[p] : entryVar));
    const v = `h${++k}`;
    vars[id] = v;
    markLocal(id, 'fwd', fwd.length);
    fwd.push(pad(`        ${v} = ${exprFor(node, id, ps, names[id], an)}`, 52) + `# → ${tshape(an.shapes[id])}`);
  }
  return { init, fwd, vars };
}

export function generate(graph, an, hp, fl = { owner: {}, inst: {} }) {
  const lines = [];
  const map = {}; // 展開後的 nodeId -> [行號]
  const add = (id, i) => { (map[id] = map[id] || []).push(i); };
  const used = new Set(an.order.map((id) => graph.nodes[id].type));

  lines.push('import torch', 'import torch.nn as nn', '');
  lines.push('# 注意:PyTorch 的影像形狀是 [批次, 通道, 高, 寬];畫面上顯示的是 高×寬×通道。', '');
  for (const t of ['Patchify', 'CLSToken', 'PosEmbed', 'MHSA']) if (used.has(t)) { lines.push(...HELPERS[t].split('\n'), '', ''); }

  // ---- 自訂模組:每個模組(依輸入形狀)產生一個 class ----
  const owner = fl.owner || {};
  const classOf = {}; // 實例 id -> class 名稱
  const classes = {}; // 簽章 -> { name, innerLines: {innerId: [行號]} }
  const instOrder = [];
  for (const id of an.order) { const o = owner[id]; if (o && !instOrder.includes(o.inst)) instOrder.push(o.inst); }
  const nameCount = {};
  for (const m of instOrder) {
    const info = fl.inst[m];
    const sig = `${info.ref}|${(an.shapes[info.entry] || []).join(',')}`;
    if (!classes[sig]) {
      nameCount[info.ref] = (nameCount[info.ref] || 0) + 1;
      const cname = nameCount[info.ref] > 1 ? `${info.ref}_${nameCount[info.ref]}` : info.ref;
      const ids = an.order.filter((id) => owner[id] && owner[id].inst === m && owner[id].rep === 0);
      const inside = new Set(ids);
      const local = {};
      const b = body(graph, an, ids, (p) => inside.has(p), 'x', (id, part, i) => { (local[id] = local[id] || []).push([part, i]); });
      const start = lines.length;
      lines.push(`class ${cname}(nn.Module):`, `    """自訂模組 ${info.ref}"""`, '    def __init__(self):', '        super().__init__()');
      const initStart = lines.length;
      lines.push(...b.init, '', '    def forward(self, x):');
      const fwdStart = lines.length;
      lines.push(...b.fwd);
      const exitVar = inside.has(info.exits[0]) ? b.vars[info.exits[0]] : 'x';
      lines.push(`        return ${exitVar}`, '', '');
      const innerLines = {};
      for (const [id, arr] of Object.entries(local)) {
        innerLines[owner[id].inner] = arr.map(([part, i]) => (part === 'init' ? initStart : fwdStart) + i);
      }
      classes[sig] = { name: cname, innerLines, start };
    }
    classOf[m] = classes[sig];
  }

  // ---- 主模型 ----
  lines.push('class Net(nn.Module):', '    def __init__(self):', '        super().__init__()');
  const names = {}, counters = {}, instName = {};
  for (const id of an.order) {
    const t = graph.nodes[id].type;
    if (owner[id] || !BASE[t]) continue;
    counters[t] = (counters[t] || 0) + 1;
    names[id] = `${BASE[t]}${counters[t]}`;
  }
  const instInit = {}, instFwd = {};
  const seen = new Set();
  for (const id of an.order) {
    const o = owner[id];
    if (o) {
      if (seen.has(o.inst)) continue;
      seen.add(o.inst);
      const info = fl.inst[o.inst], cls = classOf[o.inst].name;
      counters[cls] = (counters[cls] || 0) + 1;
      instName[o.inst] = `${cls.toLowerCase()}${counters[cls]}`;
      instInit[o.inst] = lines.length;
      lines.push(`        self.${instName[o.inst]} = ${info.R > 1 ? `nn.Sequential(*[${cls}() for _ in range(${info.R})])  # 疊 ${info.R} 份,各有自己的權重` : `${cls}()`}`);
      continue;
    }
    if (!names[id]) continue;
    const node = graph.nodes[id];
    const ins = an.parents[id].filter(Boolean).map((p) => an.shapes[p]);
    add(id, lines.length);
    lines.push(`        self.${names[id]} = ${initExpr(node.type, node.params, ins, an.shapes[id])}`);
  }
  lines.push('');
  const vars = {};
  let k = 0;
  lines.push(`    def forward(self, x):`);
  seen.clear();
  for (const id of an.order) {
    const node = graph.nodes[id];
    const o = owner[id];
    if (o) {
      if (seen.has(o.inst)) continue;
      seen.add(o.inst);
      const info = fl.inst[o.inst];
      const v = `h${++k}`;
      instFwd[o.inst] = lines.length;
      lines.push(pad(`        ${v} = self.${instName[o.inst]}(${vars[info.entry]})`, 52) + `# → ${tshape(an.shapes[info.exit] || [])}`);
      for (const f of info.ids) vars[f] = v;
      continue;
    }
    if (node.type === 'ImageInput') { vars[id] = 'x'; add(id, lines.length); lines.push(`        # x: ${tshape(an.shapes[id])} 輸入圖片`); continue; }
    const ps = an.parents[id].filter(Boolean).map((p) => vars[p]);
    const v = `h${++k}`;
    vars[id] = v;
    add(id, lines.length);
    lines.push(pad(`        ${v} = ${exprFor(node, id, ps, names[id], an)}`, 52) + `# → ${tshape(an.shapes[id])}`);
  }
  const outs = an.sinks.map((s) => vars[s]);
  lines.push(`        return ${outs.join(', ') || 'x'}`);

  // 模組內的積木:對應到 class 內那一行,以及主模型呼叫模組的那一行
  for (const id of an.order) {
    const o = owner[id]; if (!o) continue;
    for (const i of classOf[o.inst].innerLines[o.inner] || []) add(id, i);
    add(id, instInit[o.inst]); add(id, instFwd[o.inst]);
  }

  if (hp) {
    const opt = hp.optimizer === 'sgd' ? `torch.optim.SGD(model.parameters(), lr=${hp.lr})`
      : hp.optimizer === 'momentum' ? `torch.optim.SGD(model.parameters(), lr=${hp.lr}, momentum=0.9)`
        : `torch.optim.Adam(model.parameters(), lr=${hp.lr})`;
    const task = hp.task || { dataset: 'mnist', size: 28, channels: 1 };
    lines.push('', '', '# ---------- 訓練(對應「訓練」模式的超參數;完整版請用 Colab 筆記本) ----------',
      'from torchvision import datasets, transforms',
      'from torch.utils.data import DataLoader, Subset', '',
      ...transformPy(task).split('\n'),
      datasetPy(task, hp.trainSize),
      `loader = DataLoader(train_set, batch_size=${hp.batchSize}, shuffle=True)`,
      'model = Net()',
      `optimizer = ${opt}`,
      '# 模型最後已經有 Softmax,所以先取 log 再用 NLLLoss(等同交叉熵)',
      'loss_fn = nn.NLLLoss()', '',
      `for epoch in range(${hp.epochs}):`,
      '    for images, labels in loader:',
      '        probs = model(images)',
      '        loss = loss_fn(torch.log(probs + 1e-9), labels)',
      '        optimizer.zero_grad()',
      '        loss.backward()',
      '        optimizer.step()',
      "    print(f'epoch {epoch + 1}: loss = {loss.item():.4f}')");
  }
  return { code: lines.join('\n'), lines: map };
}
