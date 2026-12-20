// LLM Wiki 的「事實」:由網站程式算出來(形狀、參數量、PyTorch 程式碼),交給 LLM 解釋。
// LLM 只負責把事實講清楚,不能自己編公式或數字;Colab 的自動檢查會比對這裡的內容。
import { BLOCKS, defaultParams, fmtShape, ShapeError, DATASETS, taskOf } from './blocks.js';
import { analyze, TEMPLATES, TEMPLATE_LABELS } from './graph.js';
import { flatten } from './modules.js';
import { initExpr, HELPERS, tshape, generate } from './codegen.js';
import { transformPy } from './notebook.js';
const tf = window.tf;

// ---------- 連結用的短名稱 ----------
export const BLOCK_SHORT = {
  ImageInput: '圖片輸入', Conv2d: 'Conv2d', ConvTranspose: '轉置卷積', MaxPool: 'MaxPool', AvgPool: 'AvgPool',
  GlobalAvgPool: '全域平均池化', Upsample: 'Upsample', BatchNorm: 'BatchNorm', LayerNorm: 'LayerNorm',
  ReLU: 'ReLU', GELU: 'GELU', Sigmoid: 'Sigmoid', Flatten: 'Flatten', Linear: 'Linear', Dropout: 'Dropout',
  Patchify: 'Patchify', PosEmbed: '位置編碼', CLSToken: 'CLS token', MHSA: '多頭自注意力', MLP: 'MLP',
  TakeCLS: '取出 CLS', Add: 'Add', Concat: 'Concat', Softmax: 'Softmax', Module: '自訂模組',
};

// ---------- 積木:人工整理、確認過的重要事實 ----------
const BLOCK_FACTS = {
  ImageInput: [
    '圖片會依任務設定縮成正方形(28、32 或 64),每個像素變成 0~1 之間的數字(0 是黑,1 是最亮)。',
    '灰階圖每個位置 1 個數字(1 個通道);彩色圖有紅、綠、藍 3 個數字(3 個通道)。',
    '網站顯示形狀用「高×寬×通道」(TF.js 的慣例);PyTorch 的影像張量是 [批次, 通道, 高, 寬]。',
    '這塊積木也是任務設定:資料集可選 MNIST 手寫數字、Fashion-MNIST 衣物、CIFAR-10 物體(都固定 10 類),或自己的資料 zip(2~20 類,一類一個資料夾)。',
    '前處理和 Colab 筆記本相同:轉灰階或彩色 → 縮放 → 從中間裁成正方形 → 轉成 0~1,不做標準化。',
    '最後的 Softmax 必須輸出和類別數一樣多的數字,才能訓練。',
  ],
  Conv2d: [
    '卷積核在輸入上一格一格滑動;每到一個位置,把卷積核和它蓋住的區域逐格相乘,所有輸入通道的結果全部加起來,再加上 bias,得到輸出的一格。',
    '每個卷積核產生一張輸出特徵圖,所以輸出通道數 = 卷積核數量。',
    '輸出的高(寬同理):padding 為 valid 時 = ⌊(輸入高 − 核大小) / 步長⌋ + 1;padding 為 same 時 = ⌈輸入高 / 步長⌉,步長 1 時和輸入一樣大。',
    '可學參數 = 核大小 × 核大小 × 輸入通道 × 卷積核數量 + 卷積核數量(bias)。',
    '同一個卷積核在整張圖的每個位置共用同一組權重,所以參數比全連接層少很多。',
    '網站特有:直接接在「圖片輸入」後面的第一層卷積,預設使用教學用濾鏡(垂直邊緣、水平邊緣、輪廓、模糊、銳化等),讓特徵圖看得出意義;其他層用隨機權重。',
    '網站的「(c) 運算過程」動畫會一步一步畫出卷積核滑動、逐格相乘再相加的過程。',
  ],
  ConvTranspose: [
    '每個輸入像素乘上卷積核後「蓋印」到輸出上,重疊的地方相加,用來把特徵圖放大。',
    '輸出的高(寬同理):padding 為 same 時 = 輸入高 × 步長;valid 時 = (輸入高 − 1) × 步長 + 核大小。',
    '輸出通道數 = 卷積核數量;可學參數 = 核大小 × 核大小 × 輸入通道 × 卷積核數量 + 卷積核數量。',
    '常用在需要輸出一張圖的模型後半段,例如分割、自編碼器。',
  ],
  MaxPool: [
    '把特徵圖切成不重疊的「視窗×視窗」小格(步長 = 視窗大小),每格只留下最大值。',
    '輸出的高 = ⌊輸入高 / 視窗⌋,寬同理;通道數不變。',
    '沒有可學參數。',
    '讓特徵圖變小、後面的計算變少,也讓模型對小幅位移比較不敏感。',
    '網站的「(c) 運算過程」動畫會畫出每個視窗挑出最大值的過程。',
  ],
  AvgPool: [
    '把特徵圖切成不重疊的「視窗×視窗」小格(步長 = 視窗大小),每格取平均值。',
    '輸出的高 = ⌊輸入高 / 視窗⌋,寬同理;通道數不變。',
    '沒有可學參數。和 MaxPool 相比,保留的是比較平滑的整體資訊,而不是最強的反應。',
  ],
  GlobalAvgPool: [
    '每個通道把整張特徵圖取一個平均值:高×寬×通道 變成「通道數」個數字。',
    '沒有可學參數。',
    '可以取代 Flatten 接到分類用的 Linear,參數會少很多;ResNet 就是這樣做的。',
  ],
  Upsample: [
    '每個像素複製成「倍數×倍數」的小方塊(最近鄰插值),高和寬都乘上倍數,通道數不變。',
    '沒有可學參數。',
    '和轉置卷積相比,它不會學習怎麼放大,但也不會出現棋盤格狀的雜訊。U-Net 範本的後半段用它放大。',
  ],
  BatchNorm: [
    '對每個通道,用這一批資料的平均和變異數把數值正規化(平均約 0、變異約 1),再乘上可學的縮放 γ、加上可學的平移 β。',
    '可學參數 = 2 × 通道數(γ 和 β)。另外會記錄平均值和變異數的移動平均,這兩個不是用梯度學的。',
    '訓練時用當批資料的統計值;推論時改用訓練期間累積的移動平均。',
    'epsilon 和 PyTorch 一樣是 1e-5,所以匯入 PyTorch 權重後兩邊結果相同。',
    '網站特有:還沒訓練的模型沒有累積的統計值,這一層幾乎讓資料原樣通過;匯入訓練紀錄後才會真正調整數值。',
    '序列資料(token×維度)不能用 BatchNorm,要改用 LayerNorm。',
  ],
  LayerNorm: [
    '對每一個 token(或每一筆向量)自己的那組特徵計算平均和變異數做正規化,不受同一批其他資料影響。',
    '可學參數 = 2 × 最後一維的大小(γ 和 β)。',
    'Transformer(包括 ViT)主要用 LayerNorm。',
    '網站裡 LayerNorm 只能用在序列或向量上;影像請用 BatchNorm。',
  ],
  ReLU: [
    'ReLU(x) = max(0, x):負數變成 0,正數保持不變。',
    '沒有可學參數,形狀不變。',
    '激活函數讓模型能學到非線性的關係;如果沒有激活函數,疊再多層線性層也只等於一層。',
    '缺點:一直輸出 0 的神經元可能停止學習(俗稱 dying ReLU)。',
  ],
  GELU: [
    'GELU(x) = x·Φ(x),Φ 是標準常態分布的累積分布函數;形狀和 ReLU 類似,但轉彎的地方是平滑的曲線。',
    '網站和產生的 PyTorch 程式碼都用 tanh 近似公式(approximate=\'tanh\'),兩邊算出來的結果才會一致。',
    '沒有可學參數,形狀不變。Transformer 常用它。',
  ],
  Sigmoid: [
    'σ(x) = 1 / (1 + e^(−x)),把任何數字壓到 0 到 1 之間。',
    '沒有可學參數,形狀不變。',
    '數值很大或很小時梯度接近 0,所以深層網路的中間層比較少用它。',
    'U-Net 範本的最後一層用它把每個像素變成 0~1 之間的值。',
  ],
  Flatten: [
    '把所有維度攤成一長條,數字的個數 = 各維度相乘。',
    '沒有可學參數,只改變形狀。',
    '網站(TF.js)攤平的順序是 高→寬→通道,PyTorch 是 通道→高→寬;網站匯入 PyTorch 權重時會自動把後面 Linear 的權重重新排列,所以兩邊結果相同。',
  ],
  Linear: [
    'y = xW + b:每個輸出都和每個輸入相連,各自有一個權重,再加上 bias。',
    '可學參數 = 輸入維度 × 輸出維度 + 輸出維度。',
    '接在序列(token×維度)後面時,對每個 token 各自套用同一組權重,只改變最後一維。',
    '前面如果是影像,要先接 Flatten 或全域平均池化。',
    '分類模型最後一塊 Linear 的輸出維度要等於類別數。',
  ],
  Dropout: [
    '訓練時每個數字以「丟棄比例 p」的機率被設成 0,保留下來的數字放大 1/(1−p) 倍;推論時什麼都不做。',
    '沒有可學參數,形狀不變。',
    '網站的資料流是推論,所以資料原樣通過。',
    '用來減少過擬合:逼模型不要只依賴少數幾條線索。',
  ],
  Patchify: [
    '把影像切成「patch×patch」不重疊的小塊,每一塊投影成一個長度為「嵌入維度」的向量,也就是一個 token。',
    'token 數 = (高 / patch) × (寬 / patch)。高和寬必須能被 patch 大小整除。',
    '實作上等於「核大小 = 步長 = patch 大小」的卷積,再把空間攤平成序列。',
    '可學參數 = patch × patch × 輸入通道 × 嵌入維度 + 嵌入維度。',
    '網站的「(c) 運算過程」動畫會畫出圖片被切成小塊、每塊變成一個 token 的過程。',
  ],
  PosEmbed: [
    '為每個位置準備一個可學的向量,直接加到該位置的 token 上;形狀不變。',
    '可學參數 = token 數 × 維度。',
    '注意力機制本身不知道 token 的順序,所以需要位置編碼告訴模型每一塊在圖的哪裡。',
    'ViT 使用可學習的位置編碼;原始 Transformer 論文用的是固定的 sin/cos 公式。',
  ],
  CLSToken: [
    '在序列最前面加上一個可學的向量,token 數加 1,維度不變。',
    '可學參數 = 維度。',
    '它一開始不代表任何一塊圖片;經過注意力層後會收集整張圖的資訊,最後取出它來分類。',
  ],
  MHSA: [
    'Q = XW_Q、K = XW_K、V = XW_V;注意力權重 = softmax(QKᵀ / √d),輸出 = 注意力權重 × V。',
    '多頭時,每個頭使用 D / 頭數 維,各自計算注意力,最後把各頭的結果拼回 D 維,再乘上 W_O。',
    '可學參數 = 4 × D × D(W_Q、W_K、W_V、W_O;網站為了講解清楚,不含 bias)。',
    '形狀不變;維度 D 必須能被頭數整除。',
    '每個頭的注意力權重是一個「token 數 × token 數」的矩陣,每一列加起來等於 1。',
    '網站的「(c) 運算過程」動畫會畫出注意力熱圖。',
  ],
  MLP: [
    'Linear(D → 隱藏層維度) → GELU → Linear(隱藏層維度 → D),對每個 token 各自獨立套用;形狀不變。',
    '可學參數 = D × 隱藏 + 隱藏 + 隱藏 × D + D。',
    '在 Transformer Encoder 裡接在注意力之後:注意力負責 token 之間交換資訊,MLP 負責每個 token 自己的加工。',
  ],
  TakeCLS: [
    '從「token 數 × 維度」的序列只取出第 0 個 token(CLS),變成長度 = 維度的向量。',
    '沒有可學參數。PyTorch 寫成 x[:, 0]。',
  ],
  Add: [
    '把兩路資料逐元素相加,兩路的形狀必須完全一樣,輸出形狀不變。',
    '沒有可學參數。PyTorch 直接寫成兩個張量相加。',
    '殘差連接:輸出 = 輸入 + 這幾層學到的修正。梯度可以沿著捷徑直接往回傳,讓很深的網路也比較好訓練。',
    'ResNet 的殘差區塊和 Transformer Encoder 都用它。',
  ],
  Concat: [
    '沿著最後一維(影像就是通道)把兩路資料接在一起,其他維度必須相同;輸出通道數 = 兩邊通道數相加。',
    '沒有可學參數。PyTorch 的影像通道在第 1 維,所以寫成 torch.cat([a, b], dim=1)。',
    'U-Net 用它把前半段(編碼器)的細節接到後半段(解碼器)。',
  ],
  Softmax: [
    'softmax(zᵢ) = e^(zᵢ) / Σⱼ e^(zⱼ):輸出都在 0~1 之間,全部加起來等於 1,可以當成各類別的機率。',
    '沒有可學參數,形狀不變。數值最大的那一類就是模型的答案。',
    '網站要求最後一塊是輸出「類別數」個數字的 Softmax,才能訓練。',
    '訓練時對 Softmax 的機率取 log 再用 NLLLoss,等同交叉熵損失。',
  ],
  Module: [
    '把好幾塊積木包成一塊,只能有一個入口(模組輸入)和一個出口(模組輸出);模組裡暫時不能再放模組。',
    '可以重複 N 次。重複時每一份都有自己的權重(不共用),而且模組的輸出形狀必須和輸入一樣,才能一份接一份疊下去。',
    '在 PyTorch 裡,每個模組寫成一個自己的 nn.Module 類別;重複 N 次寫成 nn.Sequential(*[ResBlock() for _ in range(N)])。',
    '網站的 ResNet 範本用 ResBlock 重複 2 次,ViT 範本用 Encoder 重複 2 次。',
  ],
};

// 每塊積木的計算例子:輸入形狀與參數(輸出形狀、參數量、PyTorch 程式碼由網站實際計算)
const EXAMPLES = {
  Conv2d: [[[28, 28, 1], { kernel: 5, filters: 6, padding: 'valid' }], [[28, 28, 1], { kernel: 3, filters: 8, padding: 'same' }], [[32, 32, 3], { kernel: 3, filters: 16, stride: 2, padding: 'same' }]],
  ConvTranspose: [[[7, 7, 32], { kernel: 3, filters: 16, stride: 2, padding: 'same' }], [[7, 7, 32], { kernel: 3, filters: 16, stride: 2, padding: 'valid' }]],
  MaxPool: [[[24, 24, 6], { size: 2 }], [[28, 28, 8], { size: 3 }]],
  AvgPool: [[[24, 24, 6], { size: 2 }]],
  GlobalAvgPool: [[[7, 7, 32], {}]],
  Upsample: [[[7, 7, 64], { factor: 2 }]],
  BatchNorm: [[[28, 28, 16], {}], [[64], {}]],
  LayerNorm: [[[17, 32], {}], [[64], {}]],
  ReLU: [[[24, 24, 6], {}], [[120], {}]],
  GELU: [[[17, 64], {}]],
  Sigmoid: [[[28, 28, 1], {}]],
  Flatten: [[[4, 4, 16], {}], [[7, 7, 32], {}]],
  Linear: [[[256], { units: 120 }], [[120], { units: 84 }], [[17, 32], { units: 10 }]],
  Dropout: [[[64], { rate: 0.25 }]],
  Patchify: [[[28, 28, 1], { patch: 7, dim: 32 }], [[32, 32, 3], { patch: 4, dim: 64 }]],
  PosEmbed: [[[17, 32], {}]],
  CLSToken: [[[16, 32], {}]],
  MHSA: [[[17, 32], { heads: 4 }]],
  MLP: [[[17, 32], { hidden: 64 }]],
  TakeCLS: [[[17, 32], {}]],
  Add: [[[[28, 28, 16], [28, 28, 16]], {}]],
  Concat: [[[[14, 14, 64], [14, 14, 32]], {}]],
  Softmax: [[[10], {}]],
};

// ---------- 名詞辭典 ----------
// [名稱, 英文, 相關積木, 給 LLM 的事實提示]
const TERMS = [
  ['張量', 'tensor', [], '多維的數字陣列。網站上每一層的輸出都是張量,形狀寫成 高×寬×通道(影像)、token 數 × 維度(序列)或單一數字(向量)。'],
  ['形狀', 'shape', [], '張量每個維度的大小。網站在每塊積木下方即時顯示輸出形狀;PyTorch 多了最前面的批次維度,影像寫成 [批次, 通道, 高, 寬]。'],
  ['通道', 'channel', ['Conv2d', 'ImageInput'], '影像每個位置有幾個數字。灰階 1 個、彩色 3 個(紅綠藍);卷積層的輸出通道數 = 卷積核數量。'],
  ['特徵圖', 'feature map', ['Conv2d'], '卷積層輸出的每一個通道就是一張特徵圖,顯示某個卷積核在圖上每個位置的反應強弱。網站「(b) 這一層的結果」會畫出每張特徵圖。'],
  ['卷積核', 'kernel / filter', ['Conv2d', 'ConvTranspose'], '卷積時在圖上滑動的小方格權重,例如 3×3 或 5×5。網站第一層卷積預設使用教學用濾鏡,「③ 訓練」可以看到訓練後的第一層卷積核。'],
  ['步長', 'stride', ['Conv2d', 'ConvTranspose'], '卷積核每次移動幾格。步長 2 時輸出的高和寬大約減半。'],
  ['補邊', 'padding', ['Conv2d', 'ConvTranspose'], '在圖片邊緣補 0。網站的選項是 same(步長 1 時輸出和輸入一樣大)和 valid(不補,輸出變小)。'],
  ['感受野', 'receptive field', ['Conv2d', 'MaxPool'], '輸出的一格是由輸入的多大範圍算出來的。層數越深,感受野越大。'],
  ['權重', 'weight', ['Conv2d', 'Linear'], '模型裡要學的數字,例如卷積核裡的數字、Linear 的 W。訓練就是不斷調整權重。'],
  ['偏差', 'bias', ['Conv2d', 'Linear'], '加在輸出上的可學常數,每個輸出通道或每個輸出各一個。'],
  ['可學參數', 'trainable parameters', ['Conv2d', 'Linear'], '訓練時會被梯度更新的數字總數。網站的積木講解會列出參數量公式。'],
  ['激活函數', 'activation function', ['ReLU', 'GELU', 'Sigmoid'], '接在線性運算後面的非線性函數。網站提供 ReLU、GELU、Sigmoid。'],
  ['非線性', 'nonlinearity', ['ReLU'], '如果每一層都只是乘權重再相加(線性),疊再多層也只等於一層;激活函數提供非線性。'],
  ['池化', 'pooling', ['MaxPool', 'AvgPool', 'GlobalAvgPool'], '把一個小區域濃縮成一個數字,讓特徵圖變小。網站有 MaxPool、AvgPool、全域平均池化。'],
  ['下採樣', 'downsampling', ['MaxPool', 'Conv2d'], '讓特徵圖的高和寬變小,例如 2×2 池化或步長 2 的卷積。'],
  ['上採樣', 'upsampling', ['Upsample', 'ConvTranspose'], '讓特徵圖的高和寬變大,例如 Upsample 或轉置卷積。'],
  ['正規化', 'normalization', ['BatchNorm', 'LayerNorm'], '把數值調整到平均約 0、變異約 1 的範圍,讓訓練更穩定。網站有 BatchNorm 和 LayerNorm。'],
  ['批次', 'batch', ['BatchNorm'], '訓練時一次餵進模型的一組圖片;網站「③ 訓練」可以設定 batch size(16、32、64、128)。'],
  ['epoch', 'epoch', [], '把整份訓練資料完整看過一遍。網站的 epoch 滑桿可以切換到任一個 epoch 的模型,看資料流怎麼變。'],
  ['學習率', 'learning rate', [], '每次更新權重時跨多大一步。網站可選 0.1、0.01、0.001、0.0001。'],
  ['損失函數', 'loss function', ['Softmax'], '衡量模型預測和正確答案差多少的數字,訓練目標是讓它變小。網站「③ 訓練」會畫出每個 epoch 的 loss 曲線。'],
  ['交叉熵', 'cross-entropy', ['Softmax'], '分類常用的損失:−log(正確類別的機率)。網站產生的程式碼對 Softmax 的機率取 log 再用 NLLLoss,等同交叉熵。'],
  ['梯度', 'gradient', [], '損失對每個權重的變化率,告訴我們權重往哪個方向調、損失會變小。'],
  ['反向傳播', 'backpropagation', [], '從輸出往輸入一層一層用連鎖律算出每個權重梯度的方法。PyTorch 裡就是 loss.backward()。'],
  ['梯度消失', 'vanishing gradient', ['Add', 'Sigmoid'], '梯度往前傳時越乘越小,前面的層幾乎學不到東西。殘差連接和 ReLU 可以減輕這個問題。'],
  ['優化器', 'optimizer', [], '依照梯度更新權重的方法。網站可選 Adam、SGD、SGD + Momentum。'],
  ['過擬合', 'overfitting', ['Dropout'], '模型把訓練資料背起來,訓練準確率很高,驗證準確率卻不再進步或變差。網站「③ 訓練」同時畫出訓練和驗證的曲線,可以看出來。'],
  ['驗證集', 'validation set', [], '不拿來訓練、只拿來檢查模型的資料。網站 Colab 筆記本在每個 epoch 結束時用驗證集算準確率和混淆矩陣;自己的資料沒有分好時,自動拿 10% 當驗證集。'],
  ['準確率', 'accuracy', [], '預測正確的比例。網站顯示訓練準確率和驗證準確率。'],
  ['混淆矩陣', 'confusion matrix', [], '列是正確答案、欄是模型的預測,每一格是張數;對角線是答對的。網站「③ 訓練」右側會畫出混淆矩陣,並標出最常搞混的兩類。'],
  ['token', 'token', ['Patchify', 'CLSToken'], '序列裡的一個單位。ViT 把圖片的每一個 patch 變成一個 token,網站上序列的形狀寫成「token 數 × 維度」。'],
  ['嵌入', 'embedding', ['Patchify'], '把一個東西(例如一個 patch)轉成固定長度的向量。網站 Patchify 的「嵌入維度」就是這個長度。'],
  ['patch', 'patch', ['Patchify'], '把圖片切成的小方塊,例如 28×28 的圖用 7×7 切成 16 塊。'],
  ['注意力', 'attention', ['MHSA'], '每個 token 決定要從其他 token 收集多少資訊的機制,權重由 softmax 算出,每一列加起來是 1。'],
  ['Query、Key、Value', 'query / key / value', ['MHSA'], 'Q 代表「我在找什麼」、K 代表「我有什麼」、V 代表「我要提供的內容」;Q 和 K 的內積決定注意力權重,再拿權重對 V 加權平均。'],
  ['注意力頭', 'attention head', ['MHSA'], '多頭注意力裡的一組 Q、K、V 計算。每個頭用 D / 頭數 維,可以各自關注不同的關係。'],
  ['殘差連接', 'residual connection', ['Add', 'Module'], '把一段網路的輸入直接加到它的輸出上:輸出 = 輸入 + 修正。ResNet 和 Transformer 都靠它訓練很深的網路。'],
  ['跳接', 'skip connection', ['Concat', 'Add'], '讓資料跳過中間幾層、直接接到後面。U-Net 用 Concat 跳接,ResNet 用 Add 跳接(殘差連接)。'],
  ['編碼器與解碼器', 'encoder / decoder', ['Concat', 'Upsample'], '編碼器把輸入一步步壓縮成抽象特徵,解碼器再把它還原放大。U-Net 的左半是編碼器、右半是解碼器;ViT 只有編碼器。'],
  ['推論', 'inference', ['Dropout', 'BatchNorm'], '用模型做預測、不更新權重。網站的資料流就是推論:Dropout 不作用,BatchNorm 使用累積的統計值。'],
  ['初始化', 'initialization', ['Conv2d'], '訓練開始前權重的起始值。網站用固定亂數種子的隨機初始化,同一個架構每次結果都一樣;第一層卷積預設使用教學用濾鏡。'],
  ['教學用濾鏡', 'teaching filters', ['Conv2d'], '網站特有:直接接在圖片輸入後的第一層卷積,預設放入垂直邊緣、水平邊緣、輪廓(Laplacian)、模糊、銳化等人工設計的卷積核,讓未訓練的特徵圖也看得出意義。'],
  ['前處理', 'preprocessing', ['ImageInput'], '圖片進入模型前的處理。網站和 Colab 筆記本相同:轉灰階或彩色、縮放、從中間裁成正方形、像素變成 0~1。'],
];

// ---------- 形狀錯誤 ----------
const tryShape = (type, ins, p = {}) => {
  try { BLOCKS[type].shape(ins, { ...defaultParams(type), ...p }); } catch (e) { if (e instanceof ShapeError) return e.message; throw e; }
  return null;
};
const ERRORS = [
  { code: 'rank', title: '輸入的種類不對(影像、序列、向量)', blocks: ['Conv2d', 'MaxPool', 'Patchify', 'PosEmbed', 'MHSA'],
    msgs: () => [tryShape('MaxPool', [[64]]), tryShape('MHSA', [[7, 7, 32]])],
    rule: '每塊積木要求特定種類的輸入:卷積、池化、Patchify 要影像(高×寬×通道);位置編碼、CLS token、多頭自注意力、取出 CLS 要序列(token 數 × 維度)。Flatten 之後就變成向量,不能再接卷積或池化。',
    fixes: ['檢查前一塊的輸出形狀,確認是哪一種資料。', '影像要變成序列,中間接 Patchify;影像要變成向量,接 Flatten 或全域平均池化。', '卷積、池化要放在 Flatten 之前。'] },
  { code: 'conv-too-small', title: '圖片太小,放不下卷積核', blocks: ['Conv2d'],
    msgs: () => [tryShape('Conv2d', [[3, 3, 16]], { kernel: 5, filters: 8, padding: 'valid' })],
    rule: 'padding 為 valid 時,輸出邊長 = ⌊(輸入邊長 − 核大小) / 步長⌋ + 1;輸入比卷積核還小時,結果小於 1,沒辦法計算。',
    fixes: ['把 padding 改成 same。', '換成比較小的卷積核。', '減少前面的池化次數,讓圖片不要縮得那麼小。'] },
  { code: 'pool-too-small', title: '圖片太小,不能再池化', blocks: ['MaxPool', 'AvgPool'],
    msgs: () => [tryShape('MaxPool', [[1, 1, 32]], { size: 2 })],
    rule: '池化的輸出邊長 = ⌊輸入邊長 / 視窗大小⌋;輸入比視窗還小時會變成 0。',
    fixes: ['刪掉這一層池化。', '減少前面的池化或步長 2 的卷積。', '在圖片輸入改用比較大的尺寸。'] },
  { code: 'bn-seq', title: 'BatchNorm 接在序列上', blocks: ['BatchNorm'],
    msgs: () => [tryShape('BatchNorm', [[17, 32]])],
    rule: 'BatchNorm 用同一批資料的統計值,適合影像的每個通道;序列(token 數 × 維度)應該對每個 token 各自正規化,也就是 LayerNorm。',
    fixes: ['把這塊換成 LayerNorm。'] },
  { code: 'ln-image', title: 'LayerNorm 接在影像上', blocks: ['LayerNorm'],
    msgs: () => [tryShape('LayerNorm', [[28, 28, 8]])],
    rule: '網站裡 LayerNorm 只用在序列或向量上;影像的正規化用 BatchNorm。',
    fixes: ['把這塊換成 BatchNorm。', '如果是要做 ViT,先接 Patchify 把影像變成序列。'] },
  { code: 'linear-image', title: 'Linear 前面還是影像', blocks: ['Linear'],
    msgs: () => [tryShape('Linear', [[7, 7, 32]], { units: 10 })],
    rule: 'Linear 只處理最後一維。影像要先攤成一長條(Flatten)或每個通道取平均(全域平均池化),變成向量才能接 Linear。',
    fixes: ['在 Linear 前面加 Flatten。', '或在 Linear 前面加全域平均池化,參數會少很多。'] },
  { code: 'mlp-image', title: 'MLP 接在影像上', blocks: ['MLP'],
    msgs: () => [tryShape('MLP', [[7, 7, 32]], { hidden: 64 })],
    rule: 'MLP 對每個 token 或每個向量各自套用兩層 Linear,只能用在序列或向量上。',
    fixes: ['先用 Patchify 把影像變成序列。', '或先接 Flatten 變成向量。'] },
  { code: 'patch-divide', title: '圖片切不成整齊的 patch', blocks: ['Patchify'],
    msgs: () => [tryShape('Patchify', [[32, 32, 3]], { patch: 7, dim: 32 })],
    rule: 'Patchify 把圖片切成不重疊的 patch×patch 小塊,所以高和寬都必須能被 patch 大小整除。',
    fixes: ['換一個能整除的 patch 大小,例如 32×32 用 4,28×28 用 7 或 14。', '在圖片輸入改尺寸。'] },
  { code: 'heads-divide', title: '維度不能被頭數整除', blocks: ['MHSA', 'Patchify'],
    msgs: () => [tryShape('MHSA', [[17, 30]], { heads: 4 })],
    rule: '多頭自注意力把 D 維平均分給每個頭,每個頭 D / 頭數 維,所以 D 必須能被頭數整除。',
    fixes: ['改頭數,例如 1、2 或能整除的數。', '把 Patchify 的嵌入維度改成頭數的倍數,例如 32。'] },
  { code: 'add-shape', title: 'Add 兩路的形狀不一樣', blocks: ['Add'],
    msgs: () => [tryShape('Add', [[28, 28, 16], [14, 14, 16]])],
    rule: '逐元素相加需要兩路的每個維度都完全相同。',
    fixes: ['檢查兩路中間有沒有池化或步長 2 的卷積,讓尺寸不一樣。', '讓兩路的通道數相同,例如把卷積核數量改成一樣。', '如果只是想把兩路接在一起,改用 Concat。'] },
  { code: 'concat-shape', title: 'Concat 兩路對不起來', blocks: ['Concat'],
    msgs: () => [tryShape('Concat', [[14, 14, 64], [28, 28, 32]]), tryShape('Concat', [[14, 14, 64], [64]])],
    rule: 'Concat 沿最後一維(通道)拼接,兩路必須是同一種資料,而且除了最後一維以外都要一樣大。',
    fixes: ['讓兩路的高和寬一樣,例如在比較小的那一路加 Upsample。', '確認兩路都是影像,或都是序列。'] },
  { code: 'missing-input', title: '積木還沒接上輸入', blocks: ['Add', 'Concat', 'Module'],
    msgs: () => ['這塊還沒有接上輸入。', '這塊需要兩個輸入,目前只接了 1 個。', '這個模組還沒有接上輸入。'],
    rule: '每塊積木都要從「圖片輸入」一路連過來才會被計算;Add 和 Concat 需要接兩條線。',
    fixes: ['從前一塊右側的圓點拖一條線到這塊左側的圓點。', 'Add、Concat 的兩個輸入都要接。'] },
  { code: 'multi-input', title: '有不只一個圖片輸入', blocks: ['ImageInput'],
    msgs: () => ['只能有一個圖片輸入,這個不會被使用。'],
    rule: '網站的模型只接受一張輸入圖片,所以畫布上只能有一個「圖片輸入」。',
    fixes: ['刪掉多出來的「圖片輸入」。', '需要分支時,從同一個「圖片輸入」拉出兩條線。'] },
  { code: 'no-input', title: '畫布上沒有圖片輸入', blocks: ['ImageInput'],
    msgs: () => ['畫布上需要一個「圖片輸入」積木。'],
    rule: '資料流從「圖片輸入」開始;沒有它,所有形狀都算不出來。',
    fixes: ['從積木庫的「輸入/輸出」加入「圖片輸入」,再連到第一塊積木。'] },
  { code: 'cycle', title: '連線形成了迴圈', blocks: [],
    msgs: () => ['這裡形成了迴圈。目前只支援資料一路往前流的架構。'],
    rule: '網站只支援前饋架構:資料從輸入一路往前流,不能繞回前面的積木(RNN 之類有迴圈的架構不在範圍內)。',
    fixes: ['找出往回接的那條線並刪掉(選取連線後按 Delete)。'] },
  { code: 'module-structure', title: '模組的結構不對', blocks: ['Module'],
    msgs: () => ['模組裡要剛好有一個「模組輸入」和一個「模組輸出」。', '模組裡暫時不能再放模組。', '模組裡的「模組輸出」還沒接上任何積木。'],
    rule: '模組只能有一個入口(模組輸入)和一個出口(模組輸出),而且模組裡不能再放模組。',
    fixes: ['按 ✎ 進入模組編輯,確認入口和出口各一個,並且都有接線。', '模組裡的模組先解散成一般積木。'] },
  { code: 'module-repeat-shape', title: '模組重複時形狀接不起來', blocks: ['Module'],
    msgs: () => ['重複 2 次時,模組的輸出形狀(14×14×32)要和輸入(28×28×16)一樣,才能一份接一份疊下去。'],
    rule: '重複 N 次時,第一份的輸出就是第二份的輸入,所以模組的輸出形狀必須和輸入完全一樣。',
    fixes: ['把重複次數改成 1。', '調整模組內部,讓輸出的高、寬、通道和輸入相同(例如卷積用 same、卷積核數量和輸入通道一樣、不要池化)。'] },
  { code: 'train-output', title: '最後的輸出不能拿來訓練分類', blocks: ['Softmax', 'Linear'],
    msgs: () => ['這個任務有 10 類,但最後輸出 2 個數字。請把 Softmax 前面那塊 Linear 的輸出維度改成 10。', '訓練需要最後一塊是輸出 10 類的 Softmax。這個架構的輸出不是分類結果,所以只能看資料流。', '目前有 2 個出口,訓練時模型只能有一個輸出。'],
    rule: '網站的訓練是影像分類:模型只能有一個出口,最後一塊必須是 Softmax,輸出的數字個數 = 圖片輸入設定的類別數。',
    fixes: ['把 Softmax 前面那塊 Linear 的輸出維度改成類別數。', '在最後加上 Softmax。', '刪掉沒有接到最後的多餘分支。'] },
];

// ---------- 範本 ----------
const PAPERS = {
  lenet: { title: 'Gradient-Based Learning Applied to Document Recognition', authors: 'Y. LeCun, L. Bottou, Y. Bengio, P. Haffner', venue: 'Proceedings of the IEEE', year: 1998, url: 'https://doi.org/10.1109/5.726791',
    original: ['LeNet-5 的輸入是 32×32 的灰階手寫字元。', '兩層 5×5 卷積,分別有 6 個和 16 個卷積核;每層卷積後接 2×2 的次取樣(subsampling)層。', '激活函數是 tanh 類的 S 形函數,不是 ReLU。', '後面接 120、84 個單元的全連接層,最後輸出 10 類。'],
    mini: ['輸入改成 MNIST 的 28×28,第一層卷積用 same 補邊,所以第一層輸出仍是 28×28。', '激活函數改用 ReLU,次取樣改用 MaxPool。', '最後用 Softmax 輸出 10 類的機率。'] },
  vgg: { title: 'Very Deep Convolutional Networks for Large-Scale Image Recognition', authors: 'K. Simonyan, A. Zisserman', venue: 'ICLR 2015(arXiv:1409.1556)', year: 2014, url: 'https://arxiv.org/abs/1409.1556',
    original: ['輸入是 224×224 的彩色 ImageNet 圖片,分 1000 類。', '所有卷積都是 3×3、步長 1、same 補邊;每一段之後用 2×2 MaxPool 讓尺寸減半。', 'VGG16 有 13 層卷積和 3 層全連接(4096、4096、1000),通道數從 64 一路加倍到 512,約 1.38 億個參數。', '核心想法:用多層小的 3×3 卷積疊起來,取代一層大卷積核。'],
    mini: ['只保留兩段:每段兩層 3×3 卷積(16 個、32 個卷積核)加一層 MaxPool。', '全連接層縮小成 64,加上 Dropout,輸出 10 類。'] },
  resnet: { title: 'Deep Residual Learning for Image Recognition', authors: 'K. He, X. Zhang, S. Ren, J. Sun', venue: 'CVPR 2016(arXiv:1512.03385)', year: 2015, url: 'https://arxiv.org/abs/1512.03385',
    original: ['提出殘差區塊:輸出 = 輸入 + 兩層卷積學到的修正(捷徑連接),解決很深的網路反而訓練不起來的問題。', '每層卷積後接 BatchNorm 再接 ReLU。', '有 ResNet-18、34、50、101、152 等版本;152 層的版本贏得 ILSVRC 2015 影像分類比賽。', '最後用全域平均池化取代大型全連接層,再接一層全連接輸出 1000 類。'],
    mini: ['開頭只用一層 3×3 卷積(16 個卷積核)+ BatchNorm + ReLU。', '殘差區塊包成模組 ResBlock,重複 2 次,通道數維持 16。', '最後 MaxPool、全域平均池化、Linear 輸出 10 類。'] },
  vit: { title: 'An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale', authors: 'A. Dosovitskiy 等人', venue: 'ICLR 2021(arXiv:2010.11929)', year: 2020, url: 'https://arxiv.org/abs/2010.11929',
    original: ['把 224×224 的圖片切成 16×16 的 patch,得到 196 個 token,再加上 CLS token 共 197 個。', 'ViT-Base 有 12 層 Encoder,維度 768,12 個注意力頭,MLP 隱藏層 3072。', '每層 Encoder 是 LayerNorm → 多頭自注意力 → 殘差相加,再 LayerNorm → MLP → 殘差相加。', '使用可學習的位置編碼;需要先在很大的資料集(例如 ImageNet-21k、JFT-300M)預訓練才會比 CNN 好。'],
    mini: ['輸入 28×28,用 7×7 的 patch 切成 16 個 token,加上 CLS 共 17 個。', '維度 32、4 個頭、MLP 隱藏層 64,Encoder 包成模組重複 2 次。', '不做預訓練,直接在 MNIST 上訓練。'] },
  unet: { title: 'U-Net: Convolutional Networks for Biomedical Image Segmentation', authors: 'O. Ronneberger, P. Fischer, T. Brox', venue: 'MICCAI 2015(arXiv:1505.04597)', year: 2015, url: 'https://arxiv.org/abs/1505.04597',
    original: ['用在生醫影像分割:輸出和輸入差不多大的圖,標出每個像素屬於哪一類。', '左半(編碼器)每段兩層 3×3 卷積再 2×2 MaxPool,通道數從 64 加倍到 1024;右半(解碼器)用 2×2 上卷積放大。', '跳接:把左半同一層的特徵裁切後,用 Concat 接到右半,補回細節。', '原論文輸入 572×572,卷積不補邊,輸出 388×388。'],
    mini: ['只往下兩段(16、32 個卷積核),中間 64 個卷積核。', '放大用 Upsample,卷積用 same 補邊,所以不用裁切就能 Concat。', '最後用 1×1 卷積和 Sigmoid 輸出 28×28×1;不是分類,所以網站上只能看資料流,不能訓練。'] },
};
const TEMPLATE_POINTS = {
  lenet: '最基本的 卷積 → 池化 → 全連接,直線堆疊。',
  vgg: '卷積層一段一段疊加,每段之後池化讓尺寸減半、通道加倍。',
  resnet: '殘差連接(Add),用自訂模組包成殘差區塊並重複。',
  vit: '把圖片當成一串 token 處理:Patchify、CLS token、位置編碼、多頭自注意力,Encoder 包成模組重複。',
  unet: '先縮小再放大,中間用 Concat 跳接把細節接回來。',
};

// ---------- 計算工具 ----------
export function hashStr(s) { let h = 5381; for (let i = 0; i < s.length; i++) h = ((h * 33) ^ s.charCodeAt(i)) >>> 0; return h.toString(16); }

function countParams(type, p, ins) {
  const d = BLOCKS[type]; if (!d.build) return 0;
  const inputs = ins.map((s) => tf.input({ shape: s }));
  const layers = d.build(p, { inShapes: ins });
  let y = inputs.length > 1 ? inputs : inputs[0];
  for (const l of layers) y = l.apply(y);
  const n = layers.reduce((a, l) => a + l.trainableWeights.reduce((b, w) => b + w.shape.reduce((c, e) => c * e, 1), 0), 0);
  for (const l of layers) try { l.dispose(); } catch (_) { /* 已釋放 */ }
  return n;
}
const paramText = (type, p) => BLOCKS[type].params.filter((x) => x.key !== 'init').map((x) => `${x.label} ${x.labels ? x.labels[p[x.key]] : p[x.key]}`).join('、');

function toRaw(tpl) {
  const conv = (g) => {
    const nodes = {}; for (const nd of g.nodes) nodes[nd.id] = { ...nd, params: { ...defaultParams(nd.type), ...nd.params } };
    const pc = {};
    const edges = g.edges.map(([a, b, port]) => ({ from: a, to: b, port: port ?? (pc[b] = (pc[b] ?? -1) + 1) }));
    return { nodes, edges };
  };
  const raw = conv(tpl); raw.modules = {};
  for (const [k, m] of Object.entries(tpl.modules || {})) raw.modules[k] = conv(m);
  return raw;
}
function analyzeTemplate(key) {
  const raw = toRaw(TEMPLATES[key]());
  const fl = flatten(raw), an = analyze(fl.flat);
  return { raw, fl, an };
}

// ---------- 各種頁面的事實文字 ----------
function paramLines(type) {
  return BLOCKS[type].params.map((x) => {
    const range = x.type === 'select' ? `可選 ${x.options.map((o) => (x.labels ? x.labels[o] : o)).join('、')}` : x.type === 'int' ? `${x.min}~${x.max} 的整數` : '文字';
    const dv = x.labels ? x.labels[x.default] : x.default;
    return `- ${x.label}${x.advanced ? '(進階)' : ''}:${range},預設 ${dv === '' ? '(無)' : dv}`;
  });
}

function blockPage(type, usedIn) {
  const d = BLOCKS[type];
  const L = [`積木名稱:${d.label}(分類:${d.cat})`];
  const params = d.params.filter((x) => type !== 'Module' || x.key === 'repeat');
  L.push(params.length ? '網站上的參數:' : '網站上的參數:沒有');
  if (params.length) L.push(...(type === 'Module' ? paramLines(type).filter((l) => l.includes('重複')) : paramLines(type)));
  L.push('重要事實(請以這裡為準):', ...BLOCK_FACTS[type].map((x) => `- ${x}`));
  const code = [];
  if (type === 'ImageInput') {
    L.push('網站實際算出的例子:');
    const tasks = [{ dataset: 'mnist', size: 28, channels: 1 }, { dataset: 'cifar10', size: 32, channels: 3 }, { dataset: 'custom', size: 64, channels: 3, classes: 5 }];
    tasks.forEach((p, i) => {
      const t = taskOf(p), s = d.shape([], p);
      L.push(`${i + 1}. ${DATASETS[t.dataset].label}、${t.size}×${t.size}、${t.channels === 1 ? '灰階' : '彩色'}、${t.classes} 類 → 輸出 ${fmtShape(s)};PyTorch 的輸入張量形狀 ${tshape(s)}`);
    });
    const tp = transformPy({ size: 32, channels: 3 });
    L.push('PyTorch 的前處理程式碼(32×32 彩色):', tp);
    code.push(tp);
  } else if (type === 'Module') {
    const { raw, fl, an } = analyzeTemplate('resnet');
    const full = generate(fl.flat, an, null, fl).code;
    const cls = (full.match(/class ResBlock\(nn\.Module\):[\s\S]*?\n\n\n/) || [''])[0].trim();
    const use = full.split('\n').find((l) => l.includes('ResBlock() for')) || '';
    L.push('網站實際產生的例子(ResNet 範本的 ResBlock,輸入 28×28×16,重複 2 次,形狀不變):', 'PyTorch 程式碼:', cls, '主模型裡的使用方式:', use.trim());
    code.push(cls, use.trim());
    void raw;
  } else {
    L.push('網站實際算出的例子:');
    (EXAMPLES[type] || []).forEach(([ins0, p0], i) => {
      const ins = type === 'Add' || type === 'Concat' ? ins0 : [ins0];
      const p = { ...defaultParams(type), ...p0 };
      const out = d.shape(ins, p);
      const n = countParams(type, p, ins);
      const pt = type === 'Add' ? 'h3 = h1 + h2' : type === 'Concat' ? 'h3 = torch.cat([h1, h2], dim=1)' : type === 'TakeCLS' ? 'h2 = h1[:, 0]' : initExpr(type, p, ins, out);
      const pText = paramText(type, p);
      L.push(`${i + 1}. 輸入 ${ins.map(fmtShape).join(' 和 ')}${pText ? `,${pText}` : ''} → 輸出 ${fmtShape(out)},可學參數 ${n.toLocaleString('en-US')} 個`);
      L.push(`   PyTorch:${pt}(張量形狀 ${ins.map(tshape).join('、')} → ${tshape(out)})`);
      code.push(pt);
    });
    if (HELPERS[type]) { L.push('這塊積木在產生的 PyTorch 程式碼裡是一個自訂類別:', HELPERS[type]); code.push(HELPERS[type]); }
  }
  if (d.note) L.push(`網站上的備註:${d.note}`);
  L.push(`用到這塊積木的範本:${usedIn.length ? usedIn.join('、') : '沒有'}`);
  return { id: `block:${type}`, kind: 'block', type, title: d.label, facts: L.join('\n'), code };
}

// 名詞頁沒有自己的數字,LLM 會自己編例子(第 1 輪出現 256×256×3、[32, 64, 14, 14])。給它網站上真的看得到的形狀。
let SITE_EXAMPLE = null;
function siteExample() {
  if (SITE_EXAMPLE) return SITE_EXAMPLE;
  const { fl, an } = analyzeTemplate('lenet');
  const steps = an.order.map((id) => [BLOCK_SHORT[fl.flat.nodes[id].type], an.shapes[id]]).filter(([, s]) => s);
  return (SITE_EXAMPLE = [
    '網站寫形狀的方式:影像是 高×寬×通道(例如 28×28×6),序列是 token 數 × 維度,向量是一個數字。網站上沒有批次維度。',
    `舉例請用網站 LeNet 範本的實際形狀(不要自己編其他數字):${steps.map(([n, s]) => `${n} ${fmtShape(s)}`).join(' → ')}`,
    `同樣的形狀在 PyTorch 寫成:${steps.slice(0, 3).map(([n, s]) => `${n} ${tshape(s)}`).join('、')}(B 是批次大小,不要寫成具體數字)`,
  ]);
}

function termPage([name, en, related, hint]) {
  const L = [`名詞:${name}(英文:${en})`, `事實(請以這裡為準):${hint}`];
  if (related.length) L.push(`相關積木:${related.map((t) => BLOCK_SHORT[t]).join('、')}`);
  L.push(...siteExample());
  return { id: `term:${name}`, kind: 'term', title: name, en, facts: L.join('\n'), code: [] };
}

function errorPage(e) {
  const msgs = e.msgs().filter(Boolean);
  const L = [`錯誤:${e.title}`, '網站實際顯示的錯誤訊息(例子):', ...msgs.map((m) => `- 「${m}」`), `背後的規則:${e.rule}`, '可行的修法:', ...e.fixes.map((f) => `- ${f}`)];
  if (e.blocks.length) L.push(`常發生在:${e.blocks.map((t) => BLOCK_SHORT[t]).join('、')}`);
  return { id: `error:${e.code}`, kind: 'error', errorCode: e.code, title: e.title, facts: L.join('\n'), messages: msgs, code: [] };
}

function templatePage(key) {
  const { fl, an } = analyzeTemplate(key);
  const P = PAPERS[key];
  const L = [`範本:${TEMPLATE_LABELS[key]}`, `示範重點:${TEMPLATE_POINTS[key]}`, '網站上這個範本的每一層(依資料流動的順序,形狀為 高×寬×通道 或 token 數 × 維度):'];
  let total = 0, i = 0;
  for (const id of an.order) {
    const nd = fl.flat.nodes[id], d = BLOCKS[nd.type], o = fl.owner[id];
    const ins = an.parents[id].filter(Boolean).map((p) => an.shapes[p]);
    const n = nd.type === 'ImageInput' ? 0 : countParams(nd.type, nd.params, ins);
    total += n;
    const sum = d.summary ? d.summary(nd.params) : '';
    L.push(`${++i}. ${o ? `[模組 ${o.module} 第 ${o.rep + 1} 份] ` : ''}${d.label}${sum ? `(${sum})` : ''} → ${fmtShape(an.shapes[id])}${n ? `,參數 ${n.toLocaleString('en-US')}` : ''}`);
  }
  L.push(`可學參數總數:${total.toLocaleString('en-US')} 個`);
  if (key === 'unet') L.push('這個範本的輸出不是分類結果,網站上只能看資料流,不能訓練。');
  L.push(`原始論文:${P.authors},〈${P.title}〉,${P.venue},${P.year} 年。`);
  L.push('原論文的架構(請以這裡為準):', ...P.original.map((x) => `- ${x}`));
  L.push('網站縮小版的改動:', ...P.mini.map((x) => `- ${x}`));
  return { id: `template:${key}`, kind: 'template', key, title: TEMPLATE_LABELS[key], paper: P, facts: L.join('\n'), code: [] };
}

// ---------- 全部事實 ----------
export function buildFacts() {
  const usedIn = {};
  for (const key of Object.keys(TEMPLATES)) {
    const { fl } = analyzeTemplate(key);
    const types = new Set(Object.values(fl.flat.nodes).map((n) => n.type));
    if (TEMPLATES[key]().modules) types.add('Module');
    for (const t of types) (usedIn[t] = usedIn[t] || []).push(TEMPLATE_LABELS[key]);
  }
  const blockTypes = Object.keys(BLOCKS).filter((t) => !BLOCKS[t].hidden || t === 'Module');
  const pages = [
    ...blockTypes.map((t) => blockPage(t, usedIn[t] || [])),
    ...TERMS.map(termPage),
    ...ERRORS.map(errorPage),
    ...Object.keys(TEMPLATES).map(templatePage),
  ];
  for (const p of pages) p.hash = hashStr(p.facts);
  const linkNames = {};
  for (const t of blockTypes) linkNames[BLOCK_SHORT[t]] = `block:${t}`;
  for (const [name] of TERMS) linkNames[name] = `term:${name}`;
  const facts = { app: 'dl-arch-toy', kind: 'wiki-facts', version: 1, pages, linkNames };
  facts.hash = hashStr(JSON.stringify(pages.map((p) => p.hash)));
  return facts;
}
