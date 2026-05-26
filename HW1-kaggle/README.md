# HW1 — Kaggle 入門：House Prices + Titanic

NTUST MVC Lab — Week 1 & Week 2 Homework 1
作者：GHOST8787

兩題 Kaggle 入門競賽，練習資料前處理、特徵工程與基礎機器學習模型：

1. **House Prices — Advanced Regression Techniques**
   房價預測（回歸任務），目標是最小化 RMSE of log(SalePrice)。
2. **Titanic — Machine Learning from Disaster**
   鐵達尼號存活預測（二元分類任務），目標是最大化 Accuracy。

---

## Kaggle Public Score

| 子題 | 題目 | Metric | Public Score |
|---|---|---|---|
| W1-1 | House Prices — Advanced Regression Techniques | RMSE(log) | **0.12615** |
| W1-2 | Titanic — Machine Learning from Disaster | Accuracy | **0.76555** |

---

## 檔案結構

```
HW1-kaggle/
├── house-prices/
│   ├── hw2_hp.py                    # 主程式：特徵工程 + 回歸模型訓練 + 產生預測
│   ├── hw2_hp_loss.png              # 訓練 loss 曲線
│   ├── hw2_sample_submission.csv    # 上傳 Kaggle 的 submission
│   ├── price_distribution.png       # SalePrice 原始分佈
│   └── price_log_distribution.png   # SalePrice 經 log 轉換後的分佈
└── titanic/
    ├── hw2_titanic.py               # 主程式：特徵工程 + 分類模型 + 產生預測
    └── hw2_gender_submission.csv    # 上傳 Kaggle 的 submission
```

> 註：Kaggle 原始資料（`train.csv` / `test.csv`）未納入 repo（授權考量），請自行下載。

---

## 執行方式

### 安裝套件

```bash
pip install numpy pandas scikit-learn matplotlib
```

### House Prices

```bash
cd house-prices
python hw2_hp.py
```

會在當前目錄產出 `hw2_sample_submission.csv` 與 loss / 分佈圖。

### Titanic

```bash
cd titanic
python hw2_titanic.py
```

會在當前目錄產出 `hw2_gender_submission.csv`。

---

## 資料下載

Kaggle 原始資料未納入 repo，請從以下連結下載後放入各子資料夾的 `data/` 目錄：

- House Prices：<https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data>
- Titanic：<https://www.kaggle.com/competitions/titanic/data>
