// 自訂模組:把主畫布上的模組展開成一般積木,供分析、建模、產生程式碼使用
import { fmtShape } from './blocks.js';

// raw = { nodes, edges, modules: { name: { nodes, edges } } }(nodes 以 id 為 key)
// 回傳 { flat: {nodes, edges}, owner: {flatId: {inst, rep, inner, module}}, inst: {homeId: {...}}, problems: {homeId: msg} }
export function flatten(raw) {
  const flat = { nodes: {}, edges: [] };
  const owner = {}, inst = {}, problems = {};
  const isMod = (id) => raw.nodes[id] && raw.nodes[id].type === 'Module';
  const incoming = {};
  for (const e of raw.edges) (incoming[e.to] = incoming[e.to] || [])[e.port] = e.from;

  for (const [id, n] of Object.entries(raw.nodes)) if (!isMod(id)) flat.nodes[id] = n;

  const building = new Set();
  const exitOf = (id) => (isMod(id) ? build(id) : id);
  function build(m) {
    if (inst[m]) return inst[m].exit;
    if (building.has(m)) { problems[m] = '模組之間形成了迴圈。'; return undefined; }
    building.add(m);
    const node = raw.nodes[m];
    const ref = node.params.ref, R = Math.max(1, Math.min(12, Number(node.params.repeat) || 1));
    const def = raw.modules[ref];
    const src = incoming[m] && incoming[m][0];
    const entry = src !== undefined ? exitOf(src) : undefined;
    const info = { ref, R, entry, exits: [], ids: [] };
    inst[m] = info;
    if (!def) { problems[m] = `找不到模組「${ref}」的定義。`; info.exit = undefined; return undefined; }
    const inIds = Object.keys(def.nodes).filter((k) => def.nodes[k].type === 'ModuleIn');
    const outIds = Object.keys(def.nodes).filter((k) => def.nodes[k].type === 'ModuleOut');
    if (inIds.length !== 1 || outIds.length !== 1) problems[m] = '模組裡要剛好有一個「模組輸入」和一個「模組輸出」。';
    const inId = inIds[0], outId = outIds[0];
    let prev = entry;
    for (let r = 0; r < R; r++) {
      const f = (k) => `${m}~${r}~${k}`;
      for (const [k, n] of Object.entries(def.nodes)) {
        if (k === inId || k === outId) continue;
        flat.nodes[f(k)] = { ...n, id: f(k) };
        owner[f(k)] = { inst: m, rep: r, inner: k, module: ref };
        info.ids.push(f(k));
      }
      let exit;
      for (const e of def.edges) {
        if (e.from === inId && e.to === outId) exit = prev;
        else if (e.from === inId) { if (prev !== undefined) flat.edges.push({ from: prev, to: f(e.to), port: e.port }); }
        else if (e.to === outId) exit = f(e.from);
        else flat.edges.push({ from: f(e.from), to: f(e.to), port: e.port });
      }
      info.exits.push(exit);
      prev = exit;
    }
    info.exit = prev;
    building.delete(m);
    return prev;
  }
  for (const id of Object.keys(raw.nodes)) if (isMod(id)) build(id);

  for (const e of raw.edges) {
    if (isMod(e.to)) continue; // 模組的入口已在展開時處理
    const from = exitOf(e.from);
    if (from !== undefined) flat.edges.push({ from, to: e.to, port: e.port });
  }
  return { flat, owner, inst, problems };
}

// 展開後的分析結果,對應回主畫布上的模組積木
export function moduleStatus(m, fl, an) {
  const info = fl.inst[m];
  if (fl.problems[m]) return { error: fl.problems[m], code: 'module-structure' };
  if (!info) return { error: '模組無法展開。', code: 'module-structure' };
  if (info.entry === undefined) return { error: '這個模組還沒有接上輸入。', code: 'missing-input' };
  const bad = info.ids.find((id) => an.errors[id]);
  if (bad) return { error: `模組內部有錯誤:${an.errors[bad]}`, code: an.codes?.[bad] };
  if (info.exit === undefined) return { error: '模組裡的「模組輸出」還沒接上任何積木。', code: 'module-structure' };
  const inS = an.shapes[info.entry], outS = an.shapes[info.exits[0]];
  if (info.R > 1 && inS && outS && inS.join() !== outS.join()) {
    return { error: `重複 ${info.R} 次時,模組的輸出形狀(${fmtShape(outS)})要和輸入(${fmtShape(inS)})一樣,才能一份接一份疊下去。`, code: 'module-repeat-shape' };
  }
  return { shape: an.shapes[info.exit] };
}

// 檢查選取的積木能不能組成模組。graph 是主畫布(未展開)
export function checkGroup(graph, sel) {
  const set = new Set(sel);
  if (set.size < 2) return { error: '至少要選 2 塊積木。' };
  for (const id of set) {
    const t = graph.nodes[id].type;
    if (t === 'ImageInput') return { error: '「圖片輸入」不能放進模組。' };
    if (t === 'Module') return { error: '模組裡暫時不能再放模組。' };
  }
  const inEdges = graph.edges.filter((e) => set.has(e.to) && !set.has(e.from));
  const outEdges = graph.edges.filter((e) => set.has(e.from) && !set.has(e.to));
  const srcs = new Set(inEdges.map((e) => e.from));
  if (srcs.size > 1) return { error: '模組只能有一個入口:從外面接進選取範圍的線,都要來自同一塊積木。' };
  const exits = new Set(outEdges.map((e) => e.from));
  if (exits.size > 1) return { error: '模組只能有一個出口:選取範圍裡只能有一塊積木把結果送到外面。' };
  let exit = [...exits][0];
  if (exit === undefined) {
    const sinks = [...set].filter((id) => !graph.edges.some((e) => e.from === id && set.has(e.to)));
    if (sinks.length !== 1) return { error: '選取範圍裡要剛好有一塊積木是最後的輸出。' };
    exit = sinks[0];
  }
  return { src: [...srcs][0], inEdges, outEdges, exit };
}

export function safeName(s, taken) {
  let n = (s || 'MyBlock').replace(/[^A-Za-z0-9_]/g, '_').replace(/^(\d)/, '_$1') || 'MyBlock';
  if (!taken.has(n)) return n;
  let k = 2; while (taken.has(`${n}${k}`)) k++;
  return `${n}${k}`;
}
