# W4 — Transformer (BERT IR Rescoring)

## 作業主題
Information Retrieval：使用 **BM25 + BERT Rescoring** 兩階段排序，在 Kaggle competition `ntust-ir2020-homework6` 上做文件重排。

## 環境

- **Python**: 3.10+（建議 Kaggle Notebook 環境，預裝完整）
- **GPU**: CUDA，VRAM ≥ 8GB（baseline batch_size=2 約 4-5GB；batch_size=8 約 9.2GB）
- **依賴**:
  ```bash
  pip install torch transformers ml_metrics pandas numpy
  ```

## 怎麼跑

### 方法 A：Kaggle Notebook（推薦）

1. 加入 competition：<https://www.kaggle.com/t/4a26f9f4ba1b4feb952d5aafd98eee94>
2. Fork baseline notebook：<https://www.kaggle.com/code/jerrykuo7727/fill-blank-codes-to-get-baseline>
3. 用本 repo 的 `fill-blank-codes-to-get-baseline.ipynb`（已填好 5 個 TO-DO）覆蓋 Kaggle notebook
4. **Settings → Accelerator → GPU T4/P100**，**Run All**
5. 跑完取 `bm25_bert_rescoring.csv` 提交 Kaggle leaderboard

### 方法 B：本機

```bash
# 1. 從 Kaggle 下載 dataset 至 ../input/ntust-ir2020-homework6/
kaggle competitions download -c ntust-ir2020-homework6
unzip ntust-ir2020-homework6.zip -d ../input/ntust-ir2020-homework6/

# 2. 跑 notebook
jupyter notebook fill-blank-codes-to-get-baseline.ipynb
```

dataset 包含三個檔案：`documents.csv` / `train_queries.csv` / `test_queries.csv`。

## 架構說明

### 兩階段排序（Two-stage Ranking）

1. **BM25（第一階段）**：傳統 TF-IDF 變體，已預先計算每個 query 的 top-1000 候選文件與 BM25 score
2. **BERT Rescoring（第二階段）**：用 `BertForMultipleChoice` 微調預測 query-document 相關性分數

### 加權合併

```
final_score = BM25_score + best_weight × BERT_score
```

`best_weight` 由 grid search（範圍 0~5、步長 0.001）在 dev set 上以 **MAP@1000** 為目標搜尋最佳值。

### 訓練設定

| Hyperparameter | Value |
|---|---|
| Base model | `bert-base-uncased` |
| Optimizer | AdamW, lr=3e-5 |
| Batch size | 2（每筆 = 1 正例 + 3 負例 = 4 選 1）|
| Epochs | 1 |
| Max query length | 64 tokens |
| Max input length | 512 tokens |
| Dev set ratio | 20% |
| Random seed | 42 |

### 五個 TO-DO 對應（Cell 編號 = `## (TO-DO!)` 標題下方那 cell）

| Cell | 任務 |
|---|---|
| Cell 15 | Validation loss（cross-entropy + 樣本數累加）|
| Cell 17 | Training step（loss / backward / optimizer.step）|
| Cell 21 | 預測 BERT logits 並搬回 CPU 轉 numpy |
| Cell 23 | Grid search 找最佳 BERT weight |
| Cell 26 | Test set rescoring + 輸出 submission CSV |

## 效能

於 Kaggle Notebook（GPU T4 x2）跑 1 epoch，dev set 上的 grid search 結果：

| Metric | Score |
|---|---|
| BM25 baseline MAP@1000 (dev) | **25.68422** |
| BM25 + BERT rescoring MAP@1000 (dev) | **34.39817** |
| Best BERT weight | **3.399** |

**Dev 提升**：+8.71 (絕對) / +33.9% (相對)

### Kaggle Leaderboard

| Set | MAP@1000 |
|---|---|
| **Public test** | **0.45446** |
| **Private test** | **0.41402** |

Test 表現比 dev 高 7-11 points，代表模型沒 overfit dev set，泛化良好。

### Grid search 趨勢（部分採樣）

| weight | MAP@1000 |
|---|---|
| 0.0 (BM25 only) | 25.68422 |
| 1.0 | 34.02959 |
| 2.0 | 34.24890 |
| 3.0 | 34.22166 |
| **3.399 (best)** | **34.39817** |
| 4.0 | 34.27741 |
| 5.0 | 33.96384 |

加大 BERT 權重在 weight ≈ 3.4 附近達峰值，再加會壓過 BM25 的詞彙比對訊號開始下降。

### 訓練時間

| Stage | Time |
|---|---|
| Tokenize + preprocess | 1m 42s |
| Train 1 epoch (3840 batches) | ~30 min |
| Predict dev BERT scores | ~14 min |
| Grid search (5000 weights) | <1 min |
| Predict test BERT scores | ~47 min |
| **Total** | **~1.5 hr** |

## Submission 檔格式

`bm25_bert_rescoring.csv` 兩欄：
- `query_id`：query 編號
- `ranked_doc_ids`：以空格分隔的 doc_id（重排後的 top-1000）
