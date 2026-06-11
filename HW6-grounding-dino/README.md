# HW6 — Grounding DINO Prompt Engineering（開集偵測）

NTUST MVC Lab — Homework 6
作者：GHOST8787

用 **Grounding DINO**（`IDEA-Research/grounding-dino-tiny`，HuggingFace）做 zero-shot 開集（open-set）偵測。**不訓練模型**，整份作業是一個 **prompt engineering 研究**：設計 prompt → 在標註集量 precision@IoU=0.5 → 把最佳 prompt 套到較大的未標註集，再做質性觀察。

資料集：約 200 張 COCO val2017 影像，篩成 5 類（person、bicycle、car、cat、dog），由 `download_data.py` 自動切成 `prompt_study/`（20 張，有標註）、`train_unlabeled/`（150 張）、`test/`（30 張）。

## 結果 — Task 2 prompt 研究（precision@IoU=0.5，20 張 micro-average）

每類三種寫法：裸名詞 / 加冠詞 / 描述性片語。

| 類別 | `noun.` | `a noun.` | 描述性片語 | 勝出 |
|---|---|---|---|---|
| person  | **0.812** (39/48) | 0.800 (16/20) | 0.750 (15/20) | `person.` |
| bicycle | 0.000 (0/1)  | 0.067 (1/15) | **0.071** (1/14) | `a two-wheeled pedal bicycle.` |
| car     | **0.889** (8/9) | 0.500 (4/8) | 0.250 (3/12) | `car.` |
| cat     | **0.429** (3/7) | 0.214 (3/14) | 0.150 (3/20) | `cat.` |
| dog     | 0.000 (0/1)  | 0.000 (0/16) | 0.000 (0/18) | （全為 0，退回描述性）|

重點：對常見且視覺明顯的 COCO 類別（**person、car、cat**），**裸名詞勝出**——加冠詞或描述性子句只會多出低信心的框、拉低 precision。**bicycle** 與 **dog** 在這個小標註集上是病態案例（GT 實例極少；描述性 prompt 過度觸發、幾乎每個框都是 false positive），所以它們的「勝出 prompt」並不可靠。

## 失敗模式（質性觀察，引用真實檔名）

- **人群碎裂 / 重複框**：在密集場景，裸名詞 `person.` 會爆出大量重疊框——`000000218439.png` 出現 **46** 個 person 框、`000000290248.png` 出現 **43** 個，遠多於實際人數（無 NMS 時多為冗餘）。
- **幻覺動物**：描述性 dog prompt 會憑空生出狗——`000000507223.png`（3 dog + 9 person）、`000000505638.png`（3 dog）把「dog」框畫在人或背景紋理上。
- **腳踏車誤判**：`000000378139.png` 被描述性 prompt 框出 **4** 個 bicycle，其實是欄杆/肢體觸發的。

## 結論：若拿來當標註輔助工具

我會**把 `box_threshold` 提到約 0.40 並加上 class-wise NMS**，並改用裸名詞、捨棄描述性 prompt。標註者的瓶頸是「刪錯框」而非「補漏框」，所以這裡 precision 遠比 recall 重要。提高信心門檻 + NMS 能砍掉人群重複框與多數幻覺的 dog/bicycle，留下一個較小、較乾淨、標註者能快速接受或修正的集合。

## 檔案

- `02_homework.ipynb` — 完成的 notebook，所有 cell 已執行含輸出（Task 1 sanity 圖、Task 2 5×3 表 + `BEST_PROMPT`、Task 3 內嵌 2×3 grid、Discussion）。
- `download_data.py` — 一次性下載資料集（約 50 MB）。
- `requirements.txt` — 相依套件（transformers ≥ 4.40、torch、torchvision…）。

> 註：把 `BEST_PROMPT` 套到 `train_unlabeled/` 後會產出 150 張標註 PNG（`outputs/inspection/`，約 46 MB）。為了讓 repo 維持輕量，這些圖**不收進版本庫**，跑一次 notebook 的 Task 3 即會重新生成。

## 重現

```bash
pip install -r requirements.txt
python download_data.py
jupyter lab 02_homework.ipynb   # Run All
```

可在 CUDA / Apple MPS / CPU 上跑（notebook 自動選擇）。在 RTX 4060 上，Task 3 跑完 150 張約需 4 分鐘。
