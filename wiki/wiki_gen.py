# %% [markdown]
# # 積木神經網路:用開源 LLM 產生 LLM Wiki
#
# 這份筆記本由網站的「LLM Wiki 審稿」頁自動產生,裡面已經放好網站算出來的**事實**(每塊積木的形狀、參數量、PyTorch 程式碼,名詞、錯誤、範本的資料)。
# LLM 只負責把事實解釋清楚,寫成說明頁;寫完會自動檢查,再回網站人工審稿。
#
# 1. 上方選單「執行階段 → 變更執行階段類型」選 **T4 GPU**。
# 2. 要調整 prompt,改「2. Prompt」那一格,並把「1. 設定」的 `PROMPT_VERSION` 換成新的版本號。
# 3. 選單「執行階段 → 全部執行」。第一次下載模型約 5 分鐘;產生全部約 90 頁大約 20~40 分鐘。
# 4. 跑完會下載 `wiki.json`,回到網站的審稿頁按「匯入 wiki.json」。
#
# 被退回的頁,下一輪只會重新產生那些頁,並且把你寫的退回原因一起交給 LLM 參考。

# %%
!pip -q install -U "transformers>=4.51" accelerate bitsandbytes opencc-python-reimplemented

# %% [markdown]
# ## 1. 設定

# %%
MODEL_ID = 'Qwen/Qwen3-8B'   # 開源模型(Apache 2.0),4-bit 量化後 T4 跑得動
PROMPT_VERSION = 'v1'        # 改了下面的 prompt,就換一個新的版本號
TARGET = 'todo'              # 'todo':還沒產生、被退回、或事實有更新的頁;'all':全部重新產生;也可以填清單,例如 ['block:Conv2d', 'term:步長']
LIMIT = None                 # 想先試幾頁看效果就填數字,例如 6(會平均挑各種頁);None 表示不限
BATCH_SIZE = 8               # 一次同時產生幾頁;記憶體不夠時改小
TEMPERATURE = 0.7            # Qwen3 建議的非思考模式設定
TOP_P = 0.8
SEED = 0

# %% [markdown]
# ## 2. Prompt
# 每一輪調整都改這一格。`{links}`(全部名詞)、`{related}`(這一頁事實裡出現的名詞)、`{title}`、`{facts}`、`{note}`、`{old}` 會自動換成對應的內容。

# %%
# <prompt>
SYSTEM_PROMPT = """你是深度學習課程的助教,正在替教學網站「積木神經網路」撰寫說明頁。讀者是剛開始學深度學習的大學生。網站讓使用者用積木拼出神經網路,看資料在每一層怎麼流動,並對照 PyTorch 程式碼。

寫作規則:
1. 使用台灣的繁體中文。
2. 數字、公式、形狀、程式碼,只能使用「事實」裡出現的內容;事實沒有提到的,不要自己計算或猜測。
3. 用白話說明,可以用生活中的比喻,但比喻之後要接回真正的意思。
4. 提到下列名詞時,第一次出現用 [[名詞]] 標記,之後不用再標:{links}
5. 只輸出指定的 Markdown 段落,段落標題用「## 」開頭,照指定的順序,不要加其他標題、前言或結語。
6. 不要寫程式碼區塊,網站會在旁邊顯示真正的程式碼;需要時可以用 `nn.Conv2d` 這種行內寫法。"""

TEMPLATES = {
    'block': """請寫「{title}」這塊積木的說明頁。

事實:
{facts}

請依序寫出以下段落(括號裡是要求,不要照抄括號):
## 一句話
(一句話說出它在做什麼,30 字以內)
## 它在做什麼
(白話加一個比喻,80~150 字)
## 參數改了會怎樣
(用條列逐一說明網站上的每個參數調大調小會怎樣;沒有參數就寫一句「這塊積木沒有要設定的參數」,再補充它的特性)
## 形狀怎麼變
(用事實裡的例子說明輸入和輸出的形狀,以及可學參數怎麼算,60~150 字)
## 在 PyTorch 裡
(對照事實裡的 PyTorch 程式碼,說明每個引數對應到網站上的哪個參數;提醒 PyTorch 的影像形狀是 [批次, 通道, 高, 寬],60~150 字)
## 常見用法
(它通常放在架構的哪裡、和哪些積木搭配,40~100 字)""",

    'term': """請寫名詞「{title}」的辭典條目。

事實:
{facts}

請依序寫出以下段落(括號裡是要求,不要照抄括號):
## 一句話
(30 字以內的定義)
## 說明
(白話說明,可以舉網站上看得到的例子,60~150 字)""",

    'error': """網站在使用者拼錯積木時會顯示錯誤訊息。請寫「{title}」這種錯誤的說明頁,讓初學者看懂為什麼錯、怎麼修。

事實:
{facts}

請依序寫出以下段落(括號裡是要求,不要照抄括號):
## 為什麼會這樣
(用白話解釋背後的規則,可以舉事實裡的錯誤訊息當例子,60~150 字)
## 怎麼修
(條列 2~4 個具體的修法)""",

    'template': """請寫網站範本「{title}」的導覽頁。

事實:
{facts}

請依序寫出以下段落(括號裡是要求,不要照抄括號):
## 一句話
(這個架構最重要的想法,30 字以內)
## 這個架構的重點
(它解決了什麼問題、核心設計是什麼,100~200 字)
## 資料怎麼流
(依照事實裡的層,說明資料從輸入到輸出經過哪些階段、形狀怎麼變,150~300 字;可以把相似的層合併說明)
## 和原論文的差別
(網站縮小版和原論文差在哪裡,60~150 字)""",

    'feedback': """

審稿人退回了你上一版的內容,原因是:{note}
上一版的內容如下:
{old}

請針對退回的原因修正,重新完整寫一次。""",
}
# </prompt>

# %% [markdown]
# ## 3. 事實與上一輪的結果
# 由網站產生,請不要修改。

# %%
import json, re, time, datetime
from collections import Counter

FACTS = json.loads(__FACTS_JSON__)
PREV_WIKI = json.loads(__PREV_WIKI_JSON__)  # 上一輪的 wiki.json;第一次是 None

pages_all = FACTS['pages']
prev = (PREV_WIKI or {}).get('pages', {})
prompts = (PREV_WIKI or {}).get('prompts', {})

# prompt 版本號:內容和舊版一樣就沿用;版本號用過但內容不同就停下來
same = [v for v, pr in prompts.items() if pr.get('system') == SYSTEM_PROMPT and pr.get('templates') == TEMPLATES]
if same:
    if PROMPT_VERSION != same[0]:
        print(f'prompt 和 {same[0]} 完全一樣,沿用版本號 {same[0]}。')
    PROMPT_VERSION = same[0]
elif PROMPT_VERSION in prompts:
    raise ValueError(f'版本號 {PROMPT_VERSION} 已經用過,而且 prompt 內容和那一版不同。'
                     f'請把「1. 設定」的 PROMPT_VERSION 改成新的,例如 v{len(prompts) + 1}。')

def status(pid):
    return prev.get(pid, {}).get('review', {}).get('status')

def want(p):
    if TARGET == 'all':
        return True
    if isinstance(TARGET, (list, tuple, set)):
        return p['id'] in TARGET
    old = prev.get(p['id'])
    return old is None or status(p['id']) == 'rejected' or old.get('factsHash') != p['hash']

todo = [p for p in pages_all if want(p)]
if LIMIT:  # 各種頁輪流挑,試跑時每種都看得到
    groups = {}
    for p in todo:
        groups.setdefault(p['kind'], []).append(p)
    picked = []
    while len(picked) < LIMIT and any(groups.values()):
        for k in list(groups):
            if groups[k] and len(picked) < LIMIT:
                picked.append(groups[k].pop(0))
    todo = picked

KIND = {'block': '積木', 'term': '名詞', 'error': '錯誤', 'template': '範本'}
print(f'事實共 {len(pages_all)} 頁。這一輪用 prompt {PROMPT_VERSION} 產生 {len(todo)} 頁:',
      '、'.join(f'{KIND[k]} {n}' for k, n in Counter(p['kind'] for p in todo).items()) or '(沒有)')
for p in todo:
    if status(p['id']) == 'rejected':
        print(f"  退回重寫:{p['title']} ← {prev[p['id']]['review'].get('note') or '(沒寫原因)'}")

# %% [markdown]
# ## 4. 載入模型

# %%
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

assert torch.cuda.is_available(), '請先到「執行階段 → 變更執行階段類型」選 T4 GPU,再重新執行。'
print('GPU:', torch.cuda.get_device_name(0))
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map='auto')
model.eval()
print(f'模型載入完成({time.time() - t0:.0f} 秒)')

# %% [markdown]
# ## 5. 產生說明頁

# %%
LINKS = '、'.join(FACTS['linkNames'])
MAX_NEW = {'block': 1200, 'template': 1300, 'error': 700, 'term': 500}

def build_messages(p):
    # {related}:這一頁的事實裡出現、而且有自己頁面的名詞
    related = '、'.join(n for n, pid in FACTS['linkNames'].items() if pid != p['id'] and n in p['facts'])
    user = TEMPLATES[p['kind']].replace('{title}', p['title']).replace('{facts}', p['facts'])
    old = prev.get(p['id'])
    if old and status(p['id']) == 'rejected' and TEMPLATES.get('feedback'):
        user += TEMPLATES['feedback'].replace('{note}', old['review'].get('note') or '(沒寫原因)').replace('{old}', old['md'])
    return [{'role': 'system', 'content': SYSTEM_PROMPT.replace('{links}', LINKS).replace('{related}', related)},
            {'role': 'user', 'content': user.replace('{related}', related)}]

def clean(text):
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    m = re.match(r'^```(?:markdown|md)?\s*\n(.*)\n```$', text, re.S)
    return (m.group(1) if m else text).strip()

torch.manual_seed(SEED)
results = {}
order = sorted(todo, key=lambda p: (p['kind'], len(p['facts'])))
t0 = time.time()
for i in range(0, len(order), BATCH_SIZE):
    batch = order[i:i + BATCH_SIZE]
    texts = [tok.apply_chat_template(build_messages(p), tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in batch]
    enc = tok(texts, return_tensors='pt', padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max(MAX_NEW[p['kind']] for p in batch),
                             do_sample=TEMPERATURE > 0, temperature=TEMPERATURE or None, top_p=TOP_P, top_k=20,
                             pad_token_id=tok.pad_token_id)
    gen = out[:, enc['input_ids'].shape[1]:]
    for p, ids in zip(batch, gen):
        n = int((ids != tok.pad_token_id).sum())
        results[p['id']] = {'md': clean(tok.decode(ids, skip_special_tokens=True)), 'truncated': n >= MAX_NEW[p['kind']]}
    done, el = min(i + BATCH_SIZE, len(order)), time.time() - t0
    print(f'{done}/{len(order)} 頁,已用 {el / 60:.1f} 分鐘,預估還要 {el / done * (len(order) - done) / 60:.1f} 分鐘')
ELAPSED = time.time() - t0

if results:
    from IPython.display import Markdown, display
    first = order[0]
    print(f"\n範例:{first['title']}\n")
    display(Markdown(results[first['id']]['md']))

# %% [markdown]
# ## 6. 自動檢查
# 檢查項目:簡體字、大陸用語、段落齊不齊、長度、[[連結]] 有沒有對應的頁、有沒有出現事實裡沒有的形狀、數字、年份或 PyTorch 寫法、有沒有自己寫程式碼區塊、是否被截斷。
# 有問題的頁不會自動丟掉,會帶著檢查結果進審稿頁,由人決定通過或退回。

# %%
from opencc import OpenCC
import pandas as pd
_s2t = OpenCC('s2t')

MAINLAND = {'網絡': '網路', '模塊': '模組', '數據': '資料', '默認': '預設', '信息': '資訊', '代碼': '程式碼', '程序': '程式',
            '實現': '實作', '支持': '支援', '運行': '執行', '算法': '演算法', '內存': '記憶體', '批量': '批次', '歸一化': '正規化',
            '調用': '呼叫', '質量': '品質', '視頻': '影片', '軟件': '軟體', '硬件': '硬體', '屏幕': '螢幕', '鼠標': '滑鼠',
            '激活值': '激活後的值', '卷積層數': '卷積層數量', '高效': '有效率',
            '數組': '陣列', '文本': '文字', '識別': '辨識', '設置': '設定', '創建': '建立', '訪問': '存取', '概率': '機率'}
OK_CHARS = set('台群了布')  # 台灣也這樣寫、OpenCC 卻會換成別的字(台→臺、群→羣、了→瞭、布→佈)
SECTIONS = {
    'block': {'一句話': (8, 45), '它在做什麼': (60, 220), '參數改了會怎樣': (8, 320), '形狀怎麼變': (40, 240), '在 PyTorch 裡': (40, 260), '常見用法': (25, 160)},
    'term': {'一句話': (6, 45), '說明': (40, 220)},
    'error': {'為什麼會這樣': (40, 220), '怎麼修': (20, 220)},
    'template': {'一句話': (8, 50), '這個架構的重點': (80, 300), '資料怎麼流': (100, 450), '和原論文的差別': (50, 240)},
}
# 形狀(2 或 3 個數字相乘);4 個以上相乘的是參數量公式(例如 3×3×32×16),不當形狀檢查
CHAIN_RE = r'(?<![\d.])\d+(?:\s*[×xX*]\s*\d+)+(?![\d.])'
def shape_matches(text):  # 只留 2 或 3 個數字相乘的
    return [m for m in re.finditer(CHAIN_RE, text) if len(re.split(r'\s*[×xX*]\s*', m.group())) <= 3]

def norm_shape(s):
    return re.sub(r'\s', '', s).replace('x', '×').replace('X', '×').replace('*', '×')

def split_sections(md):
    secs, cur, lead = {}, None, []
    for line in md.split('\n'):
        m = re.match(r'^#{1,4}\s*(.+?)\s*$', line)
        if m:
            cur = m.group(1).strip(); secs[cur] = []; continue
        (secs[cur] if cur is not None else lead).append(line)
    return {k: '\n'.join(v).strip() for k, v in secs.items()}, '\n'.join(lead).strip()

def nchars(s):
    return len(re.sub(r'[\s#*`\[\]|>\-]', '', s))

def lint(p, r):
    md, facts, issues = r['md'], p['facts'], []
    add = lambda t, d='': None if {'type': t, 'detail': d} in issues else issues.append({'type': t, 'detail': d})
    conv = _s2t.convert(md)
    if conv != md:
        bad = sorted({a for a, b in zip(md, conv) if a != b and a not in OK_CHARS}) if len(conv) == len(md) else ['?']
        if bad: add('簡體字', '、'.join(bad[:12]))
    for w, tw in MAINLAND.items():
        if w in conv:
            add('大陸用語', f'{w} → {tw}')
    secs, lead = split_sections(md)
    want = SECTIONS[p['kind']]
    miss = [h for h in want if h not in secs]
    extra = [h for h in secs if h not in want]
    if miss: add('缺段落', '、'.join(miss))
    if extra: add('多出段落', '、'.join(extra))
    if nchars(lead) > 0: add('有前言', lead[:30])
    for h, (lo, hi) in want.items():
        if h in secs:
            n = nchars(secs[h])
            if n < lo or n > hi: add('長度', f'{h} {n} 字(建議 {lo}~{hi})')
    linked = re.findall(r'\[\[([^\]]+)\]\]', md)
    for name in linked:
        if name not in FACTS['linkNames']: add('連結不存在', name)
    plain = re.sub(r'`[^`]*`', '', re.sub(r'\[\[[^\]]+\]\]', '', re.sub(r'(?m)^#.*$', '', md)))  # 段落標題和行內程式碼不算
    plain = re.sub(r'\[[^\[\]]*,[^\[\]]*\]', '', plain)  # [批次, 通道, 高, 寬] 這種形狀寫法裡的名詞也不算
    unlinked = []
    for n in sorted(FACTS['linkNames'], key=len, reverse=True):  # 先比長的,「全域平均池化」不會再被算成「池化」
        if n in plain:
            if FACTS['linkNames'][n] != p['id'] and n not in linked and n != p['title']: unlinked.append(n)
            plain = plain.replace(n, ' ')
    if unlinked: add('名詞沒加連結', '、'.join(unlinked[:8]))
    if '```' in md: add('自己寫了程式碼區塊')
    for s in re.findall(r'\[\s*\d+\s*(?:,\s*\d+\s*){1,3}\]', md):
        add('PyTorch 形狀寫了具體批次', re.sub(r'\s', '', s))  # 事實裡一律寫 [B, ...]
    if True:  # 名詞頁的事實現在也附了網站上的實際形狀,一起檢查
        allowed = set()
        for m in shape_matches(facts):
            s = norm_shape(m.group()); allowed.add(s); parts = s.split('×')
            if len(parts) == 3: allowed.add('×'.join(parts[:2]))
        # 只拿掉千分位逗號(1,600 → 1600);「維度 768,12 個頭」的列舉逗號不能拿掉,不然會黏成 76812
        fact_nums = set(re.findall(r'\d+', re.sub(r'(\d),(?=\d{3}(?!\d))', r'\1', facts)))
        allowed |= {f'{n}×{n}' for n in fact_nums}  # 例如「卷積核大小 5」寫成 5×5
        for m in shape_matches(md):
            s = norm_shape(m.group())
            # 參數量的算式(例如 256×120 + 120):每個數字都在事實裡就不算編造
            formula = re.match(r'\s*[+=]', md[m.end():]) and all(n in fact_nums for n in s.split('×'))
            if s not in allowed and not formula: add('事實裡沒有的形狀', s)
        for n in re.findall(r'\d{1,3}(?:,\d{3})+(?!\d)|\d{3,}', md):
            if n.replace(',', '') not in fact_nums: add('事實裡沒有的數字', n)
    for y in re.findall(r'(?<!\d)(19[5-9]\d|20[0-2]\d)(?!\d)', md):
        if y not in facts: add('事實裡沒有的年份', y)
    for name in set(re.findall(r'nn\.\w+', md)):
        if name not in facts: add('事實裡沒有的 PyTorch 寫法', name)
    letters = len(re.findall(r'[A-Za-z]', md))
    if letters > 0.45 * max(1, nchars(md)): add('英文太多')
    if r['truncated']: add('可能被截斷', '輸出達到長度上限')
    return issues

LINT = {pid: lint(next(p for p in pages_all if p['id'] == pid), r) for pid, r in results.items()}
title = {p['id']: p['title'] for p in pages_all}
kind = {p['id']: p['kind'] for p in pages_all}
rows = [{'頁': title[pid], '種類': KIND[kind[pid]], '問題數': len(v), '問題': ';'.join(f"{i['type']}{':' + i['detail'] if i['detail'] else ''}" for i in v)} for pid, v in LINT.items()]
summary = Counter(t for v in LINT.values() for t in {i['type'] for i in v})
print(f'這一輪(prompt {PROMPT_VERSION})共 {len(LINT)} 頁,完全沒有問題的 {sum(1 for v in LINT.values() if not v)} 頁。')
print('各種問題出現在幾頁:', '、'.join(f'{t} {n} 頁' for t, n in summary.most_common()) or '沒有')
pd.set_option('display.max_colwidth', 120)
if rows:
    display(pd.DataFrame(rows).sort_values('問題數', ascending=False).reset_index(drop=True))

# %% [markdown]
# ## 7. 存成 wiki.json 並下載

# %%
now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
wiki = PREV_WIKI or {'app': 'dl-arch-toy', 'kind': 'llm-wiki', 'version': 1, 'pages': {}, 'prompts': {}, 'rounds': []}
wiki['linkNames'] = FACTS['linkNames']
wiki['factsHash'] = FACTS['hash']
wiki['prompts'].setdefault(PROMPT_VERSION, {'system': SYSTEM_PROMPT, 'templates': TEMPLATES, 'created': now})
rnd = len(wiki['rounds']) + 1
for p in order:
    old = wiki['pages'].get(p['id'])
    hist = []
    if old:
        hist = old.get('history', []) + [{k: old[k] for k in ('md', 'promptVersion', 'round', 'model', 'lint', 'review') if k in old}]
    wiki['pages'][p['id']] = {
        'id': p['id'], 'kind': p['kind'], 'title': p['title'], 'md': results[p['id']]['md'],
        'promptVersion': PROMPT_VERSION, 'round': rnd, 'model': MODEL_ID, 'factsHash': p['hash'],
        'lint': LINT[p['id']], 'review': {'status': 'pending'}, 'history': hist,
    }
    if p.get('paper'):
        wiki['pages'][p['id']]['paper'] = p['paper']  # 範本導覽的論文連結(來自事實,不是 LLM 寫的)
wiki['rounds'].append({'round': rnd, 'date': now, 'promptVersion': PROMPT_VERSION, 'model': MODEL_ID,
                       'pages': [p['id'] for p in order], 'lint': dict(summary),
                       'clean': sum(1 for v in LINT.values() if not v), 'minutes': round(ELAPSED / 60, 1)})
with open('wiki.json', 'w', encoding='utf-8') as f:
    json.dump(wiki, f, ensure_ascii=False)
print(f'第 {rnd} 輪完成:產生 {len(order)} 頁,wiki.json 共 {len(wiki["pages"])} 頁。')
try:
    from google.colab import files
    files.download('wiki.json')
except ImportError:
    print('不在 Colab 上執行:請把 wiki.json 拿回網站匯入。')
