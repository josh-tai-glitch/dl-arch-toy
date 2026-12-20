// 產生「LLM Wiki 產生器」Colab 筆記本:讀 wiki/wiki_gen.py(# %% 分格),放入事實、上一輪的 wiki.json 和最新的 prompt
const lines = (s) => { const a = s.split('\n'); return a.map((l, i) => (i < a.length - 1 ? `${l}\n` : l)); };

// Python 的三引號字串
const pyStr = (t) => `"""${t.replace(/\\/g, '\\\\').replace(/"""/g, '\\"\\"\\"').replace(/"$/, '\\"')}"""`;
function promptBlock(pr) {
  const tpl = Object.entries(pr.templates).map(([k, v]) => `    '${k}': ${pyStr(v)},`).join('\n\n');
  return `# <prompt>\nSYSTEM_PROMPT = ${pyStr(pr.system)}\n\nTEMPLATES = {\n${tpl}\n}\n# </prompt>`;
}
export function latestPrompt(wiki) {
  const r = wiki?.rounds?.[wiki.rounds.length - 1];
  return r && wiki.prompts?.[r.promptVersion] ? { version: r.promptVersion, ...wiki.prompts[r.promptVersion] } : null;
}

export async function makeWikiNotebook({ facts, wiki }) {
  let src = await (await fetch('wiki/wiki_gen.py', { cache: 'no-store' })).text();
  src = src.replace(/\r\n/g, '\n');
  src = src.replace('__FACTS_JSON__', () => JSON.stringify(JSON.stringify(facts)));
  src = src.replace('__PREV_WIKI_JSON__', () => JSON.stringify(JSON.stringify(wiki || null)));
  const n = Object.keys(wiki?.prompts || {}).length;
  src = src.replace("PROMPT_VERSION = 'v1'", () => `PROMPT_VERSION = 'v${n + 1}'`);
  const last = latestPrompt(wiki);
  if (last) src = src.replace(/# <prompt>[\s\S]*?# <\/prompt>/, () => promptBlock(last));

  const cells = [];
  for (const chunk of src.split(/^# %%/m).slice(1)) {
    const nl = chunk.indexOf('\n');
    const head = chunk.slice(0, nl), body = chunk.slice(nl + 1).replace(/\n+$/, '');
    if (head.includes('[markdown]')) {
      cells.push({ cell_type: 'markdown', metadata: {}, source: lines(body.split('\n').map((l) => l.replace(/^# ?/, '')).join('\n')) });
    } else {
      cells.push({ cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: lines(body) });
    }
  }
  return {
    nbformat: 4, nbformat_minor: 4,
    metadata: { kernelspec: { name: 'python3', display_name: 'Python 3' }, language_info: { name: 'python' }, accelerator: 'GPU', colab: { provenance: [], gpuType: 'T4' } },
    cells,
  };
}
