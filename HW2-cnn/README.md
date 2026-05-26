# HW2 — Basic Convolutional & CIFAR-10 CNN

NTUST MVC Lab — Week 3 Homework 2
作者：GHOST8787

本作業分為三個部分：
1. **Part 1**：形態學操作（Erosion / Opening / Closing）
2. **Part 2**：CIFAR-10 影像分類 CNN
3. **Part 3**：本說明檔

---

## 檔案結構

```
HW2-cnn/
├── basic_conv.py              # Part 1: 形態學操作實作
├── hw2_cnn.py                 # Part 2: CIFAR-10 CNN 訓練 + 評估
├── outputs/
│   ├── training_curves.png    # Loss / Accuracy 訓練曲線
│   ├── activations.png        # 3 層 Conv 的 feature map 可視化
│   └── metrics.txt            # 測試集總體 + 每類別指標
├── .gitignore
└── README.md
```

---

## 環境建立

- **Python 版本**：Python 3.10+（建議 3.10 / 3.11）
- **作業系統**：Windows / macOS / Linux 皆可，支援 CUDA GPU、Apple MPS 或 CPU

### 安裝套件

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install torch torchvision numpy opencv-python matplotlib scikit-learn
```

---

## Part 1 — basic_conv.py

使用 `3-5-5-5-3 octogonal` 結構元素對 `lena.bmp`（灰階二值化）做四種形態學操作：

| 操作 | 說明 | 輸出檔案 |
|---|---|---|
| Binary | 以 128 為門檻二值化 | `lena_binary.bmp` |
| Dilation | 膨脹（課程已提供） | `lena_dilated.bmp` |
| Nonpad Dilation | 不 padding 的膨脹 | `lena_nonpad_dilated.bmp` |
| **Erosion** | 侵蝕（本次實作） | `lena_eroded.bmp` |
| **Opening** | Erosion → Dilation（本次實作） | `lena_opened.bmp` |
| **Closing** | Dilation → Erosion（本次實作） | `lena_closed.bmp` |

### 執行方式

```bash
python basic_conv.py --lena lena.bmp --output_dir .
```

參數：
- `--lena`：輸入影像路徑（預設 `lena.bmp`）
- `--output_dir`：輸出資料夾（預設當前目錄）
- `--show`：執行後用 OpenCV 視窗顯示每張結果

> 註：`lena.bmp` 與結果圖未包含在此 repo 中（助教會自行執行）。

---

## Part 2 — hw2_cnn.py

CIFAR-10 十類別分類任務，採用 3 層 Conv + BatchNorm 架構。

### 網路架構

| Block | Layer | Output Shape |
|---|---|---|
| Input | RGB 影像 | 3 × 32 × 32 |
| Block 1 | Conv(3→32, 3×3, pad=1) → BN → ReLU → MaxPool(2×2) | 32 × 16 × 16 |
| Block 2 | Conv(32→64, 3×3, pad=1) → BN → ReLU → MaxPool(2×2) | 64 × 8 × 8 |
| Block 3 | Conv(64→128, 3×3, pad=1) → BN → ReLU → MaxPool(2×2) | 128 × 4 × 4 |
| Head | Flatten → Linear(2048→256) → ReLU → Dropout(0.5) → Linear(256→10) | 10 |

### 訓練設定

| 項目 | 值 |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 20 |
| Loss | CrossEntropyLoss |
| 資料增強（Train） | RandomCrop(32, padding=4), RandomHorizontalFlip |
| 正規化 | CIFAR-10 官方 mean / std |
| 隨機種子 | 42 |

### 執行方式

```bash
python hw2_cnn.py
```

首次執行會自動下載 CIFAR-10 資料集到 `./data/`，並在 `./outputs/` 產生訓練結果。

### 效能報告

| Metric | Baseline | 本模型 | 差距 |
|---|---|---|---|
| Accuracy | 0.6397 | **0.8001** | +0.1604 |
| Precision (macro) | 0.6432 | **0.8026** | +0.1594 |
| Recall (macro) | 0.6397 | **0.8001** | +0.1604 |
| F1-Score (macro) | 0.6385 | **0.7997** | +0.1612 |

全數大幅超越 baseline。詳細每個類別的 precision / recall / f1 見 `outputs/metrics.txt`。

`outputs/training_curves.png` 呈現每個 epoch 的 train / test loss 與 accuracy 變化。

---

## Part 3 — Activations 可視化

`outputs/activations.png` 顯示測試集第一張影像依序通過三層 Conv 後的 feature map：

| 列 | 內容 | Feature Map 尺寸 |
|---|---|---|
| 第 0 列 | 原始輸入影像（反正規化後） | 32 × 32 |
| 第 1 列 | Conv1 + BN + ReLU 的前 8 個 channel | 32 × 32 |
| 第 2 列 | Conv2 + BN + ReLU 的前 8 個 channel | 16 × 16 |
| 第 3 列 | Conv3 + BN + ReLU 的前 8 個 channel | 8 × 8 |

可觀察到：
- **淺層**（Conv1）仍保有清楚的邊緣、紋理與低階局部特徵
- **中層**（Conv2）開始組合出較大範圍的結構響應
- **深層**（Conv3）空間解析度降低、特徵趨於抽象，對應到類別相關的高階語意
