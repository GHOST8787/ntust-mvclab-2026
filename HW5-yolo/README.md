# HW5 - YOLO Object Detection (African Wildlife)

Ultralytics YOLO11n fine-tuned on the built-in `african-wildlife.yaml` dataset
(buffalo / elephant / rhino / zebra).

## Results

| Metric | Score |
|---|---|
| mAP@0.5 | **0.9577** |
| mAP@0.5:0.95 | 0.8018 |

Per-class mAP@0.5: buffalo 0.959 / elephant 0.953 / rhino 0.970 / zebra 0.949.

## Files

- `train_hw.ipynb` - completed notebook with all 5 TODOs filled and outputs saved
- `runs/` - Ultralytics training run output (weights, plots, results.csv)
- `loss_curve.png` - training-loss curve

## Reproduce

```bash
pip install -r requirements.txt
jupyter lab train_hw.ipynb
# Run All
```
