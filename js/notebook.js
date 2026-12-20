// 訓練程式:用畫布上的架構和任務設定訓練,每個 epoch 存一份權重,最後打包成訓練紀錄。
// 同一份程式有兩種用法:
//   makeNotebook():Colab 筆記本(.ipynb),跑完下載 training-record.json
//   localScript():交給本機訓練小幫手(local_trainer.py)執行,進度即時回報給網站,結果直接傳回來
const lines = (s) => { const a = s.split('\n'); return a.map((l, i) => (i < a.length - 1 ? `${l}\n` : l)); };
const md = (s) => ({ cell_type: 'markdown', metadata: {}, source: lines(s) });
const code = (s) => ({ cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: lines(s) });
const TV = { mnist: 'MNIST', fashion: 'FashionMNIST', cifar10: 'CIFAR10' };
// 紀錄檔超過這個大小(每個 epoch 一份完整權重),權重改存半精度
export const HALF_BYTES = 50e6;

// 和網站相同的前處理:轉灰階或彩色 → 短邊縮到指定大小 → 中央裁成正方形 → 像素變 0~1
export function transformPy(task) {
  return `transform = transforms.Compose([
    transforms.Lambda(lambda im: im.convert('${task.channels === 1 ? 'L' : 'RGB'}')),  # ${task.channels === 1 ? '灰階' : '彩色'}
    transforms.Resize(${task.size}),
    transforms.CenterCrop(${task.size}),
    transforms.ToTensor(),                                  # 像素轉成 0~1
])`;
}

// 「② 程式碼」底下的簡短訓練範例用
export function datasetPy(task, trainSize) {
  if (TV[task.dataset]) return `train_set = Subset(datasets.${TV[task.dataset]}('data', train=True, download=True, transform=transform), range(${trainSize}))`;
  return "train_set = datasets.ImageFolder('my_data', transform=transform)  # 一類一個資料夾,例如 my_data/貓/、my_data/狗/";
}

// target:'colab' 或 'local'。回傳 [{md}|{code}],依序就是筆記本的格子
function parts({ modelCode, graphJSON, sig, hp, task }, target) {
  const local = target === 'local';
  const opt = { adam: 'adam', sgd: 'sgd', momentum: 'momentum' }[hp.optimizer] || 'adam';
  const custom = task.dataset === 'custom';
  const root = local ? 'DATA_DIR' : "'data'"; // 本機:小幫手指定的資料夾(預設在使用者的快取資料夾)
  return [
    { md: '## 1. 模型\n和網站「② 程式碼」顯示的內容相同。' },
    { code: modelCode },
    { md: `## 2. 設定\n訓練相關的數字可以直接在這裡改。改了上面的模型、或改了圖片大小、顏色、類別數,就無法匯入回網站,因為積木對不上。${custom ? '\n\n**自己的資料**:zip 裡一類一個資料夾,資料夾名稱就是類別名稱,例如 `貓/`、`狗/`。如果已經分好 `train/` 和 `val/` 兩個資料夾(裡面再一類一個資料夾),就照你的分法;沒有的話,自動拿 10% 當驗證集。' : ''}` },
    { code: `EPOCHS = ${hp.epochs}
LR = ${hp.lr}
BATCH_SIZE = ${hp.batchSize}
OPTIMIZER = '${opt}'   # 'adam' / 'sgd' / 'momentum'
TRAIN_SIZE = 60000      # 最多用幾張圖訓練

DATASET = '${task.dataset}'
IMAGE_SIZE = ${task.size}
CHANNELS = ${task.channels}
NUM_CLASSES = ${task.classes}${custom ? (local ? `
# DATA_ZIP:你在網站上選的 zip 檔,由本機訓練程式提供` : `
DATA_ZIP = ''   # 留空 = 執行時上傳;或填 Google Drive 路徑,例如 '/content/drive/MyDrive/my_data.zip'`) : `
CLASS_NAMES = ${JSON.stringify(task.names)}`}

# 下面兩行是給網站用的架構資料,請不要修改
ARCH_JSON = ${JSON.stringify(JSON.stringify(graphJSON))}
ARCH_SIG = ${JSON.stringify(sig)}` },
    { md: '## 3. 資料\n圖片的前處理和網站相同:轉成灰階或彩色、縮放、從中間裁成正方形、像素變成 0~1。' },
    { code: `import os, json, base64, time, random, shutil, zipfile
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

${transformPy(task)}
${custom ? `
def prepare_zip():
    path = DATA_ZIP${local ? `
    if not path:
        raise ValueError('請在網站上選擇你的資料 zip 檔。')
    out = os.path.join(WORK_DIR, 'user_data')` : `
    if path.startswith('/content/drive'):
        from google.colab import drive
        drive.mount('/content/drive')
    if not path:
        from google.colab import files
        print('請選擇你的資料 zip 檔(一類一個資料夾)')
        path = next(iter(files.upload()))
    out = '/content/user_data'`}
    shutil.rmtree(out, ignore_errors=True)
    with zipfile.ZipFile(path) as z:
        # 解壓前先檢查:檔案數量和解壓後的大小,避免把磁碟塞滿
        infos = z.infolist()
        total = sum(i.file_size for i in infos)
        free = shutil.disk_usage(os.path.dirname(out)).free
        if len(infos) > 300000:
            raise ValueError(f'zip 裡有 {len(infos):,} 個檔案,太多了(上限 300,000 個)。請先挑一部分圖片。')
        if total > free - 2 * 1024 ** 3:
            raise ValueError(f'這個 zip 解壓後要 {total / 1e9:.1f} GB,但磁碟只剩 {free / 1e9:.1f} GB 可用(至少要留 2 GB)。')
        try:
            z.extractall(out)
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)  # 解壓到一半失敗:不要留下一半的檔案
            raise
    shutil.rmtree(os.path.join(out, '__MACOSX'), ignore_errors=True)
    root = out
    while True:  # zip 外面多包了一層資料夾時,往下找
        entries = [e for e in os.listdir(root) if not e.startswith('.')]
        if len(entries) == 1 and os.path.isdir(os.path.join(root, entries[0])):
            root = os.path.join(root, entries[0])
        else:
            return root

root = prepare_zip()
try:
    if os.path.isdir(os.path.join(root, 'train')) and os.path.isdir(os.path.join(root, 'val')):
        train_full = datasets.ImageFolder(os.path.join(root, 'train'), transform=transform)
        val_set = datasets.ImageFolder(os.path.join(root, 'val'), transform=transform)
        if val_set.classes != train_full.classes:
            raise ValueError('train/ 和 val/ 裡的類別資料夾名稱不一樣。')
        class_names = train_full.classes
    else:
        full = datasets.ImageFolder(root, transform=transform)
        class_names = full.classes
        idx = list(range(len(full)))
        random.Random(0).shuffle(idx)
        n_val = max(1, len(idx) // 10)
        val_set, train_full = Subset(full, idx[:n_val]), Subset(full, idx[n_val:])
except FileNotFoundError as e:
    raise ValueError('讀不到圖片。請確認 zip 裡是一類一個資料夾,每個資料夾裡至少有一張圖片(jpg、png 等)。') from e

if len(class_names) != NUM_CLASSES:
    raise ValueError(f'資料裡有 {len(class_names)} 類 {class_names},但網站上設定的是 {NUM_CLASSES} 類。'
                     f'請回網站把「圖片輸入」的類別數改成 {len(class_names)},最後一層 Linear 的輸出也改成 {len(class_names)},再${local ? '訓練一次' : '重新下載筆記本'}。')` : `
ds = datasets.${TV[task.dataset] || 'MNIST'}
train_full = ds(${root}, train=True, download=True, transform=transform)
val_set = ds(${root}, train=False, download=True, transform=transform)
class_names = CLASS_NAMES`}

train_set = Subset(train_full, range(min(TRAIN_SIZE, len(train_full))))
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=256)
print(f'訓練 {len(train_set)} 張,驗證 {len(val_set)} 張,{len(class_names)} 類:{class_names}')` },
    { md: '## 4. 訓練\n每個 epoch 結束時,把當下的權重和驗證結果(含混淆矩陣)存一份。第 0 份是還沒訓練的初始狀態。模型很大時,權重改存半精度(float16),紀錄檔小一半,網站上看不出差別。' },
    { code: `if torch.cuda.is_available():
    device = 'cuda'                 # NVIDIA 顯示卡
elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
    device = 'mps'                  # Mac 的 Apple 晶片
else:
    device = 'cpu'
print('使用裝置:', device, f'({torch.cuda.get_device_name(0)})' if device == 'cuda' else '')
torch.manual_seed(0)

model = Net().to(device)
if OPTIMIZER == 'sgd':
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
elif OPTIMIZER == 'momentum':
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
else:
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.NLLLoss()  # 模型最後已經有 Softmax,所以對機率取 log 再算(等同交叉熵)

N_PARAMS = sum(p.numel() for p in model.parameters())
HALF = N_PARAMS * 4 * (EPOCHS + 1) > ${HALF_BYTES}   # 每個 epoch 存一份權重;太大就改存半精度
print(f'可學參數 {N_PARAMS:,} 個;訓練紀錄預估約 {N_PARAMS * (2 if HALF else 4) * (EPOCHS + 1) * 1.34 / 1e6:.0f} MB'
      + (',模型較大,權重改存半精度(float16)' if HALF else ''))

def snapshot():
    out = []
    for name, t in model.state_dict().items():
        if name.endswith('num_batches_tracked'):
            continue
        a = t.detach().float().cpu().numpy().astype('<f2' if HALF else '<f4')
        w = {'name': name, 'shape': list(a.shape), 'data': base64.b64encode(a.tobytes()).decode()}
        if HALF:
            w['dtype'] = 'f16'
        out.append(w)
    return out
${local ? `
def restore(ws):  # 把存下來的權重放回模型(停止訓練時用)
    import numpy as np
    sd = model.state_dict()
    with torch.no_grad():
        for w in ws:
            a = np.frombuffer(base64.b64decode(w['data']), dtype='<f2' if w.get('dtype') == 'f16' else '<f4')
            sd[w['name']].copy_(torch.from_numpy(a.astype('float32').reshape(w['shape'])))
` : ''}
def evaluate():
    model.eval()
    total = correct = 0
    loss_sum = 0.0
    conf = torch.zeros(NUM_CLASSES * NUM_CLASSES, dtype=torch.long)
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            p = model(x)
            pred = p.argmax(1)
            loss_sum += loss_fn(torch.log(p + 1e-9), y).item() * len(y)
            correct += (pred == y).sum().item()
            total += len(y)
            conf += torch.bincount((y * NUM_CLASSES + pred).cpu(), minlength=NUM_CLASSES * NUM_CLASSES)
    return loss_sum / total, correct / total, conf.view(NUM_CLASSES, NUM_CLASSES).tolist()

val_loss, val_acc, conf = evaluate()
epochs = [{'epoch': 0, 'valLoss': val_loss, 'valAcc': val_acc, 'confusion': conf, 'weights': snapshot()}]${local ? `
report('start', epochs=EPOCHS, batches=len(train_loader), params=N_PARAMS, device=device, half=HALF, valLoss=val_loss, valAcc=val_acc)
every = max(1, len(train_loader) // 40)   # 每個 epoch 回報大約 40 次進度` : ''}
for epoch in range(1, EPOCHS + 1):
    model.train()
    t0 = time.time()
    total = correct = 0
    loss_sum = 0.0
    for b, (x, y) in enumerate(train_loader):${local ? `
        if should_stop():
            break` : ''}
        x, y = x.to(device), y.to(device)
        p = model(x)
        loss = loss_fn(torch.log(p + 1e-9), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
        correct += (p.argmax(1) == y).sum().item()
        total += len(y)${local ? `
        if b % every == 0:
            report('batch', epoch=epoch, batch=b + 1, batches=len(train_loader), loss=loss.item())
    if should_stop():
        restore(epochs[-1]['weights'])  # 模型換回最後一個完成的 epoch,後面的對照檢查才對得上
        print(f'已停止:保留前面完成的 {epoch - 1} 個 epoch。')
        break` : ''}
    val_loss, val_acc, conf = evaluate()
    epochs.append({'epoch': epoch, 'loss': loss_sum / total, 'acc': correct / total,
                   'valLoss': val_loss, 'valAcc': val_acc, 'confusion': conf, 'weights': snapshot()})
    print(f'epoch {epoch}: loss {loss_sum / total:.4f}  驗證準確率 {val_acc:.2%}  ({time.time() - t0:.0f} 秒)')${local ? `
    report('epoch', epoch=epoch, epochs=EPOCHS, loss=loss_sum / total, acc=correct / total, valLoss=val_loss, valAcc=val_acc, seconds=time.time() - t0)` : ''}` },
    { md: `## 5. 打包成訓練紀錄${local ? '' : '並下載'}\n從驗證集每類挑 4 張當「展示樣本」,網站會用它們顯示資料流和預測,不需要整份資料集。前 8 張另外附上 PyTorch 算出的機率,網站匯入時會重算一次,確認權重轉換正確。` },
    { code: `SAMPLES_PER_CLASS = 4
picked = {c: [] for c in range(NUM_CLASSES)}
for i in range(len(val_set)):
    x, y = val_set[i]
    if len(picked[y]) < SAMPLES_PER_CLASS:
        picked[y].append(x)
    if all(len(v) >= SAMPLES_PER_CLASS for v in picked.values()):
        break
xs, ys = [], []
for k in range(SAMPLES_PER_CLASS):          # 輪流挑,前幾張就涵蓋不同類別
    for c in range(NUM_CLASSES):
        if k < len(picked[c]):
            xs.append(picked[c][k]); ys.append(c)
imgs = torch.stack(xs)                       # [張數, 通道, 高, 寬]

model.eval()
with torch.no_grad():
    probs = model(imgs[:8].to(device)).float().cpu().numpy()

u8 = (imgs * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()  # 網站用 高×寬×通道
record = {
    'app': 'dl-arch-toy', 'kind': 'training-record', 'version': 2,
    'source': '${local ? 'local' : 'colab'}', 'format': 'pytorch',
    'sig': ARCH_SIG, 'graph': json.loads(ARCH_JSON),
    'task': {'dataset': DATASET, 'size': IMAGE_SIZE, 'channels': CHANNELS, 'classes': list(class_names)},
    'hp': {'epochs': EPOCHS, 'lr': LR, 'batchSize': BATCH_SIZE, 'optimizer': OPTIMIZER},
    'dataset': {'train': len(train_set), 'val': len(val_set)},
    'epochs': epochs,
    'samples': {'shape': [IMAGE_SIZE, IMAGE_SIZE, CHANNELS], 'labels': ys, 'images': base64.b64encode(u8.tobytes()).decode()},
    'check': {'probs': probs.tolist()},
}${local ? `
RESULT = record   # 本機訓練程式會把它傳回網站` : `
with open('training-record.json', 'w') as f:
    json.dump(record, f, ensure_ascii=False)
print('檔案大小:', round(os.path.getsize('training-record.json') / 1e6, 1), 'MB')

try:
    from google.colab import files
    files.download('training-record.json')
except ImportError:
    print('不在 Colab 上執行:請把 training-record.json 拿回網站匯入。')`}` },
  ];
}

export function makeNotebook(opts) {
  const custom = opts.task.dataset === 'custom';
  const cells = [
    md(`# 積木神經網路:在 Colab 訓練你的架構

這份筆記本是網站依照你畫布上的架構和任務設定自動產生的。

1. (建議)上方選單「執行階段 → 變更執行階段類型」選 **GPU**,會快很多。
2. 選單「執行階段 → 全部執行」。${custom ? '\n3. 執行到「資料」那一格時,會跳出上傳按鈕,請選你的 zip 檔。也可以先在「設定」填 Google Drive 上的路徑。' : ''}
${custom ? 4 : 3}. 跑完會自動下載 \`training-record.json\`。回到網站的「③ 訓練」,按「匯入訓練紀錄」選這個檔。

網站會把每個 epoch 的權重放回積木裡,你就能用 epoch 滑桿看模型怎麼一步步學會。

也可以在自己的電腦上用 Jupyter 跑這份筆記本(需要先裝好 PyTorch 和 torchvision);不在 Colab 上時,跑完會在同一個資料夾留下 \`training-record.json\`${custom ? ',自己的資料請在「設定」的 `DATA_ZIP` 填 zip 檔的路徑' : ''}。`),
    ...parts(opts, 'colab').map((p) => (p.md ? md(p.md) : code(p.code))),
  ];
  return {
    nbformat: 4, nbformat_minor: 4,
    metadata: { kernelspec: { name: 'python3', display_name: 'Python 3' }, language_info: { name: 'python' }, accelerator: 'GPU', colab: { provenance: [] } },
    cells,
  };
}

// 給本機訓練小幫手的程式:和筆記本相同,只是資料位置、進度回報、停止和結果的交付方式不同。
// 小幫手執行時會提供 report()、should_stop()、print()、DATA_DIR、WORK_DIR、DATA_ZIP
export function localScript(opts) {
  return parts(opts, 'local').map((p) => (p.md ? p.md.split('\n').map((l) => `# ${l}`).join('\n') : p.code)).join('\n\n');
}
