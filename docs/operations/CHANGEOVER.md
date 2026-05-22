# 换型与增量训练（工位 A）

> 无真机条件下，用 NEU 数据集 + Kaggle 免费 GPU 模拟产线换型流程。

---

## 1. 何时换型 / 增量训

| 触发 | 动作 |
|------|------|
| 新增缺陷类 | 更新 `data.yaml` 类别 + 增标 ≥50 张/类 |
| 模型过杀高（难例 model_fp 多） | Kaggle 重训或 fine-tune |
| 漏检不可接受 | 降 conf 或增训难例 |
| 产线节拍够、精度够 | **不换**，只更新阈值 |

---

## 2. 换型闭环（6 步）

```
收集样本 → 更新 data.yaml → 改 labels → Kaggle 训练 → 回本机验证 → 更新 checkpoint + ONNX
```

### 2.1 本机准备

```powershell
# 1) 新类写入 station_a_defect/config.yaml class_names
# 2) 同步 data/processed/neu_det/data.yaml 的 names/nc
# 3) 新图放入 images/train + labels/train（YOLO 格式）

python station_a_defect\scripts\verify_dataset.py
```

### 2.2 Kaggle 训练（免费 GPU）

详见 [`docs/training/STATION_A_NEU_DET_KAGGLE.md`](../training/STATION_A_NEU_DET_KAGGLE.md)。

**增量 / fine-tune**（推荐，非从零）：

```python
# Kaggle Notebook 内
from ultralytics import YOLO
model = YOLO("/kaggle/input/your-weights/best.pt")  # 旧权重
model.train(data="/kaggle/input/.../data.yaml", epochs=50, imgsz=640, ...)
```

本机 smoke（可选）：

```powershell
python station_a_defect\scripts\train.py --epochs 3 --name changeover_smoke
```

### 2.3 回本机验收

```powershell
# 覆盖 checkpoints/station_a/best.pt 后：
python station_a_defect\scripts\infer.py --split test
python station_a_defect\scripts\analyze_hard_cases.py --top-k 20
python station_a_defect\scripts\review_hard_cases.py
python station_a_defect\scripts\export_onnx.py --weights checkpoints\station_a\best.pt
python deploy\benchmark.py --model checkpoints\station_a\best.onnx
python orchestrator\run_production_line.py --config orchestrator\production_line_ng.yaml
```

---

## 3. 部署侧同步

| 文件 | 说明 |
|------|------|
| `checkpoints/station_a/best.pt` | 推理源权重 |
| `checkpoints/station_a/best.onnx` | 部署默认 |
| `station_a_defect/config.yaml` | conf/iou 产线默认 |
| `config.yaml` deploy.backend | onnx / openvino |

---

## 4. DDP 双卡（可选，非 Kaggle 免费场景）

- 目标：测多卡线性加速比，适用于 **大规模数据集训练** 场景
- 免费 Kaggle 单卡 → **跳过**，见 `ROADMAP.md` Phase 5
- 若自有 2×GPU：`torchrun --nproc_per_node=2 station_a_defect/scripts/train.py --ddp`

---

## 5. Copilot 问答

```powershell
python copilot\scripts\run_demo.py "换型新增缺陷类要怎么做？"
```

知识库：`copilot/knowledge/vision_sop.md`
