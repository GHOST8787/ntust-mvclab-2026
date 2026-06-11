# HW7 — U-Net 語意分割（杜拜空拍影像）

用 PyTorch **從零實作 U-Net**，在 **杜拜空拍影像** 資料集
（[Humans in the Loop](https://www.kaggle.com/datasets/humansintheloop/semantic-segmentation-of-aerial-imagery)，CC0）上做 6 類語意分割。
72 張空拍影像（8 個 tile）切成不重疊的 **256×256 patch**（約 1300 張），以 80/20 切分訓練/驗證（`random_state=42`）。資料由 `kagglehub` 自動下載。

類別：Building（建築）／Land（裸地）／Road（道路）／Vegetation（植被）／Water（水體）／Unlabeled（未標註）。

## 結果（25 epoch、base=32 U-Net、Adam lr=1e-3、batch=16、RTX 4060）

| 指標 | 數值 |
|---|---|
| **驗證 pixel accuracy** | **0.8505**（目標 > 0.84 ✅）|
| 平均 IoU（有出現的類別）| 0.575 |
| U-Net 參數量 | 7.76 M |
| 最終 train / val loss | 0.476 / 0.462 |

各類別 IoU：

| 類別 | IoU |
|---|---|
| Water 水體 | 0.886 |
| Land 裸地 | 0.810 |
| Building 建築 | 0.658 |
| Vegetation 植被 | 0.568 |
| Road 道路 | 0.527 |
| Unlabeled 未標註 | 0.000 |

水體與裸地（面積大、紋理均勻）分割效果最好；道路最難（細長、面積占比低）。Unlabeled 是稀疏的 catch-all 類別，模型幾乎不會主動預測它，所以 IoU 為 0——但它不影響 pixel accuracy 的達標。

## 完成的五個 TODO

1. `rgb_to_label` — 每像素精確 RGB → 類別索引（0–5）對應。
2. `UNet.forward` — encoder → bottleneck → decoder，transposed-conv 上採樣 + skip connection（在 channel 維 concat）。
3. 每個 batch 的優化步驟（`zero_grad → forward → CrossEntropy → backward → step`）。
4. 驗證 **pixel accuracy** + 各類別 **IoU**（在全部驗證像素上算 intersection / union）。
5. 推論可視化：4 張隨機驗證 patch 的 `影像 | ground-truth | 預測`。

## 檔案

- `train_hw.ipynb` — 完成的 notebook，5 個 TODO 全填好、已執行含輸出（解碼遮罩 sanity grid、參數量/形狀檢查、loss 紀錄、pixel-acc + IoU 表、預測 grid）。
- `loss_curve.png` — 訓練 / 驗證 loss 曲線。
- `requirements.txt` — 相依套件。

> 註：本作業走 notebook 路線（非 CLI `train.py`），所以產物是 notebook 內嵌輸出加上 `loss_curve.png`，而非 `runs/` 目錄。

## 重現

```bash
pip install -r requirements.txt
jupyter lab train_hw.ipynb   # Run All — 資料會由 kagglehub 自動下載
```
