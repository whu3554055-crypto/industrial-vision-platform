# Station A — surface defect detection (YOLO)

NEU-DET 六类金属表面缺陷。训练脚本完整，长训练请走 OPERATIONS_GUIDE 线上平台。

## 本机命令

```powershell
python scripts\prepare_neu_det.py
python scripts\verify_dataset.py
python scripts\train.py --config config.yaml --epochs 3 --name smoke
python scripts\infer.py --weights ..\..\checkpoints\station_a\best.pt --source ..\..\data\samples\defect
python scripts\threshold_sweep.py --weights ..\..\checkpoints\station_a\best.pt
python scripts\analyze_hard_cases.py --split test --top-k 20
python scripts\export_onnx.py --weights ..\..\checkpoints\station_a\best.pt
```

## 配置

见 `config.yaml`。
