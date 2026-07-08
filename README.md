**繁體中文** | [English](./README.en.md)

# NTUST MVC Lab 2026 — Coursework Portfolio

National Taiwan University of Science and Technology — Multimedia & Computer Vision Lab, 2026 Spring.
Author: **GHOST8787** (Sunny Huang)

七份作業合集，從傳統機器學習一路到 Transformer / 開集偵測 / 語意分割全鏈走過一遍。
每份作業都有跑出可驗證的 metric 數字，並在 Kaggle 或 dev set 上超過 baseline。

---

## 成果一覽

| HW | 主題 | 框架 / 模型 | 關鍵指標 |
|----|------|------------|---------|
| [HW1](HW1-kaggle/) | Kaggle: House Prices + Titanic | scikit-learn | RMSE(log) **0.12615** / Acc **0.76555** |
| [HW2](HW2-cnn/) | CIFAR-10 CNN + 形態學操作 | PyTorch (3-layer Conv+BN) | Acc **0.8001** / F1 **0.7997** (baseline 0.6397) |
| [HW3](HW3-bilstm/) | Intent Classification + Slot Tagging | BiLSTM + GloVe 840B.300d | Intent **0.822** / Slot F1 **0.8021** |
| [HW4](HW4-bert-ir/) | BM25 + BERT Rescoring (IR) | HuggingFace `bert-base-uncased` | Dev MAP@1000 **34.40** / Public **0.4545** / Private **0.4140** |
| [HW5](HW5-yolo/) | YOLO11n African Wildlife Detection | Ultralytics YOLO11n | mAP@0.5 **0.9577** / mAP@0.5:0.95 **0.8018** |
| [HW6](HW6-grounding-dino/) | Grounding DINO Prompt 工程（開集偵測） | HuggingFace `grounding-dino-tiny`（zero-shot，不訓練） | person `person.` precision **0.812** / car **0.889** |
| [HW7](HW7-unet/) | U-Net 語意分割（杜拜空拍影像） | PyTorch 從零實作 U-Net（7.76M 參數） | 驗證 pixel acc **0.8505** / mean IoU **0.575** |

每份作業詳細的問題定義、模型架構、超參數、訓練曲線見各自子資料夾的 `README.md`。

---

## 目錄結構

```
ntust-mvclab-2026/
├── README.md                  ← 本檔（合集索引）
├── .gitignore
├── requirements.txt           ← 七份作業共用的最小依賴集
├── LICENSE                    ← MIT
│
├── HW1-kaggle/                ← scikit-learn 兩題 Kaggle 入門
│   ├── README.md
│   ├── house-prices/
│   │   ├── hw2_hp.py
│   │   └── results/           ← 訓練曲線 + 分佈圖 + submission CSV
│   └── titanic/
│       ├── hw2_titanic.py
│       └── results/
│
├── HW2-cnn/                   ← CIFAR-10 + 形態學
│   ├── README.md
│   ├── basic_conv.py
│   ├── hw2_cnn.py
│   └── results/               ← training_curves.png / activations.png / metrics.txt
│
├── HW3-bilstm/                ← Intent + Slot Tagging
│   ├── README.md
│   ├── dataset.py, model.py
│   ├── train_intent.py, test_intent.py
│   ├── train_slot.py, test_slot.py
│   └── results/               ← 4 條訓練曲線
│
├── HW4-bert-ir/               ← BM25 + BERT Rescoring
│   ├── README.md
│   └── fill-blank-codes-to-get-baseline.ipynb
│
├── HW5-yolo/                  ← YOLO11n Object Detection
│   ├── README.md
│   ├── train_hw.ipynb
│   └── results/               ← loss curve / PR curve / confusion matrix / val 樣本
│
├── HW6-grounding-dino/        ← Grounding DINO 開集偵測（prompt 研究，不訓練）
│   ├── README.md
│   ├── 02_homework.ipynb      ← 已執行含輸出（Task 1/2/3 + Discussion）
│   ├── download_data.py       ← 一次性下載 COCO val2017 子集（約 50MB）
│   └── requirements.txt
│
└── HW7-unet/                  ← U-Net 語意分割
    ├── README.md
    ├── train_hw.ipynb         ← 已執行含輸出（5 個 TODO 全填）
    ├── loss_curve.png
    └── requirements.txt
```

---

## 環境

- **Python 3.10+**（建議 3.10 / 3.11）
- **PyTorch 2.x**（HW2~HW7 都會用到）
- **CUDA 建議但非必要**（CPU 也跑得動，只是 HW4/HW5/HW7 訓練、HW6 推論會慢很多）

整個 repo 共用的最小依賴在 `requirements.txt`。每份作業可能還有自己特有的套件（例如 HW3 的 `seqeval`、HW5 的 `ultralytics`、HW6 的 `transformers`/`accelerate`、HW7 的 `kagglehub`），各自 README 會列出。

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 沒有納入 repo 的東西

為了避免上傳大檔與課程資料外流，下列項目**不在** repo 內：

- 訓練好的模型權重（`*.pth` / `*.pt` / `*.ckpt`）— 自己跑 train 一次就會生
- 原始資料集（CIFAR-10 / GloVe 840B / Kaggle competitions / BERT IR documents）
  - HW1: Kaggle 競賽資料，請從各題頁面下載
  - HW2: `torchvision` 自動下載 CIFAR-10
  - HW3: GloVe 預訓練向量（5.6GB）+ 課程提供 intent/slot json
  - HW4: 課程提供的 `documents.csv` / `train_queries.csv` / `test_queries.csv`
  - HW5: Ultralytics 內建的 `african-wildlife.yaml` 自動下載
  - HW6: COCO val2017 影像子集（約 50MB），由 `download_data.py` 自動下載
  - HW7: 杜拜空拍影像 Kaggle 資料集（Humans in the Loop，CC0），由 `kagglehub` 自動下載
- Ultralytics 完整 `runs/` 訓練輸出（只保留關鍵 PR/F1 curve、confusion matrix、results.csv）
- HW6 把最佳 prompt 套到 `train_unlabeled/` 產出的 150 張 inspection 標註圖（`outputs/inspection/`，約 46MB）— 跑 notebook Task 3 自動生成
- Notebook 的 `.ipynb_checkpoints/`

各 HW 的 README 內有 dataset 下載連結或執行步驟。

---

## 學術誠信聲明

本 repo 為個人學習紀錄，公開出來只是為了讓自己未來檢視、與分享學習路徑。

- **不收錄助教提供的 starter code 原始版本**，HW4 的 `fill-blank-codes-to-get-baseline.ipynb` 是 baseline notebook 我自己已填好 5 個 TO-DO 的版本（標明出處：<https://www.kaggle.com/code/jerrykuo7727/fill-blank-codes-to-get-baseline>）。
- **不收錄課程提供的資料集檔案**（documents.csv、intent/slot json 等），請循正規管道取得。
- 若你是 NTUST MVC Lab 在學學生，**請勿直接抄用**，違反課程規定。歡迎參考結構與思路，但程式碼請自己寫過一次。

---

## License

MIT — 見 [LICENSE](LICENSE)。
