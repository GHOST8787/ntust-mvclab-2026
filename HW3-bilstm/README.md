# HW3 — NLP: Intent Classification & Slot Tagging (BiLSTM)

NTUST MVC Lab — Week 6 Homework 3
作者：GHOST8787

本作業使用 BiLSTM + 預訓練 GloVe 詞向量，完成兩個 NLP 任務：

1. **Intent Classification（意圖分類）**
   句子層級的多類別分類，給一句話預測單一 intent（例：`book_flight`、`play_music`）。
2. **Slot Tagging（插槽標註）**
   Token 層級的序列標註，給一句已斷詞的句子為每個 token 預測 BIO tag（例：`B-date`、`I-date`、`O`）。

---

## 檔案結構

```
HW3-nlp/
├── dataset.py                  # 兩個 Dataset 類別 + collate_fn（padding / encode）
├── model.py                    # SeqClassifier（Intent）、SlottTagger（Slot）
├── train_intent.py             # Intent 訓練腳本
├── test_intent.py              # Intent 推論腳本
├── train_slot.py               # Slot 訓練腳本
├── test_slot.py                # Slot 推論腳本（含 seqeval 報告）
├── curve_intent_acc.png        # Intent 訓練 accuracy 曲線
├── curve_intent_loss.png       # Intent 訓練 loss 曲線
├── curve_slot_acc.png          # Slot 訓練 accuracy 曲線（joint acc）
├── curve_slot_loss.png         # Slot 訓練 loss 曲線
├── report.md                   # 作業問答
└── README.md
```

> 註：`data/`、`cache/`、`ckpt/`、GloVe 權重檔未納入 repo（見最下方「資料與前處理」）。

---

## 環境建立

- **Python 版本**：Python 3.10+（建議 3.10 / 3.11）
- **作業系統**：Windows / macOS / Linux 皆可，支援 CUDA GPU 或 CPU

### 安裝套件

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

主要依賴：`torch`、`numpy`、`tqdm`、`matplotlib`、`seqeval`（slot tagging 的評估指標）。

---

## 模型架構

### 兩個模型共用部分

1. **Embedding**：從預訓練 GloVe 840B.300d 初始化，`freeze=False`（訓練時繼續微調）
2. **BiLSTM encoder**：
   - `input_size=300`（GloVe 維度）
   - `hidden_size=128`
   - `num_layers=2`
   - `dropout=0.2`
   - `bidirectional=True`
   - `batch_first=True`

### Intent（`SeqClassifier`）— many-to-one

```
token_ids → Embedding → BiLSTM → 取最後一個時間步 → Linear(256→128) → ReLU → Dropout → Linear(128→num_class)
```

輸出 shape：`(batch, num_class)`。分類頭輸入維度 `hidden_size × D = 128 × 2 = 256`。

### Slot（`SlottTagger`）— many-to-many

```
token_ids → Embedding → BiLSTM → 每個時間步 → Linear(256→128) → ReLU → Dropout → Linear(128→num_class+1)
                                                                                              ↑
                                                                                     多加一類給 PAD
```

輸出 shape：`(batch, num_class+1, seq_len)`（配合 `CrossEntropyLoss` 的輸入規範，C 擺在第二維）。Padding 位置當作額外一個 tag 類別，讓模型學會忽略。

---

## 訓練設定

| 項目 | Intent | Slot |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning rate | `1e-3` | `3e-4` |
| Batch size | 512 | 512 |
| Epochs | 100 | 200 |
| Max sequence length | 32 | 32 |
| Loss | CrossEntropyLoss | CrossEntropyLoss |
| Device | CUDA GPU | CUDA GPU |

訓練期間每個 epoch 都會畫 `curve_acc.png` / `curve_loss.png`（本次交付已分別另存為 `curve_intent_*.png` 和 `curve_slot_*.png`）。Best checkpoint 存於 `ckpt/{intent,slot}/best.ckpt`（未納入 repo）。

---

## 執行方式

### 前處理（只需跑一次）

```bash
bash preprocess.sh
```

會下載 GloVe 840B.300d（約 2GB），並在 `cache/intent/` 與 `cache/slot/` 產生：

- `vocab.pkl`：token → id 對應表
- `embeddings.pt`：`torch.Tensor`，shape = `(vocab_size, 300)`
- `intent2idx.json` / `tag2idx.json`：label → id 對應表

### 訓練

```bash
python train_intent.py
python train_slot.py
```

### 在標註檔上評估

```bash
python test_intent.py --test_file data/intent/eval.json --ckpt_path ckpt/intent/best.ckpt
python test_slot.py   --test_file data/slot/eval.json   --ckpt_path ckpt/slot/best.ckpt
```

`test_slot.py` 會印出 `seqeval` 的 `classification_report`、joint accuracy、token accuracy 與 F1。

---

## 效能報告

### Intent Classification

| Metric | Baseline | 本模型 | 差距 |
|---|---|---|---|
| Validation Accuracy | 0.68 | **0.822** | +0.142 |

大幅超越 baseline（+14.2 個百分點）。

### Slot Tagging

| Metric | Baseline | 本模型 | 差距 |
|---|---|---|---|
| Token Accuracy | 0.82 | **0.9659** | +0.1459 |
| F1 (seqeval, IOB2 strict) | — | **0.8021** | — |
| Joint Accuracy | — | **0.8020** | — |

Token 層級準確率大幅超越 baseline（+14.6 個百分點）。Joint Accuracy（整句所有 token 都要對）達 0.8020，代表約 80% 的句子能完全正確標註。

訓練曲線可參考 `curve_intent_*.png` 與 `curve_slot_*.png`。

---

## 資料與前處理

下列項目未納入 repo，需自行跑 `bash preprocess.sh` 產生：

- `data/intent/{train,eval}.json`、`data/slot/{train,eval}.json`：原始資料
- `glove.840B.300d.txt`：預訓練 GloVe 向量（約 5.6GB）
- `cache/intent/`、`cache/slot/`：前處理快取（vocab、embeddings、label2idx）
- `ckpt/intent/best.ckpt`、`ckpt/slot/best.ckpt`：訓練產出的最佳模型權重

所有路徑可由 `train_*.py` 與 `test_*.py` 的 `--data_dir` / `--cache_dir` / `--ckpt_dir` 參數自訂。

---

## 延伸筆記

作業問答、實驗設計細節與錯誤分析，請見 `report.md`。
