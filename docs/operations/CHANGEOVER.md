# 换型与增量训练（工位 A）

> 无真机条件下，用 NEU 数据集 + Kaggle 免费 GPU 模拟产线换型流程。

---

## 1. 何时换型 / 增量训

| 触发 | 动作 |
|------|------|
| 新增缺陷类 | 更新 `data.yaml` 类别 + 增标 ≥50 张/类 |
| 模型过杀高（难例 model_fp 多） | **先 WPJO 后处理**（见 [`STATION_A_WORK_RULES.md`](../operations/STATION_A_WORK_RULES.md)）；再考虑 Phase 3 微调 |
| 漏检不可接受 | per-class 降阈（val 标定）或 T1-3 过采样；**禁止** test 调参 |
| 产线节拍够、精度够 | **不换**，只更新 preset（须 experiment_card） |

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

**逐步操作（Phase 1 + L1.2 fine-tune）**：[`docs/training/STATION_A_NEU_DET_KAGGLE.md`](../training/STATION_A_NEU_DET_KAGGLE.md)

- Phase 1 从零 100 epoch → 文档 **§3**
- **L1.2 增量 fine-tune** → 文档 **§10**（`train.py --finetune`）

> **2026-06-07 踩坑**：NEU 上 v1/v2 fine-tune 均未改善 test FP，产线仍用 Phase 1 权重 + L1.1 去重。详见 [`docs/journal/2026-06-07-station-a-l1-finetune-pitfalls.md`](../journal/2026-06-07-station-a-l1-finetune-pitfalls.md)。过杀下一步优先 **L2 PatchCore AD**，勿再堆 YOLO fine-tune。

本机打包（上传 Kaggle 前必跑）：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python station_a_defect\scripts\pack_kaggle_upload.py --target all
```

本机 smoke（可选，3 epoch 验脚本）：

```powershell
python station_a_defect\scripts\train.py --finetune --epochs 3 --name finetune_smoke
```

### 2.3 回本机验收（L1.4）

见 [`STATION_A_NEU_DET_KAGGLE.md` §11](../training/STATION_A_NEU_DET_KAGGLE.md#11-l14-回本机验收fine-tune-后)。摘要：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 覆盖 checkpoints/station_a/best.pt 后：
python station_a_defect\scripts\analyze_hard_cases.py --top-k 20
python station_a_defect\scripts\export_onnx.py --weights checkpoints\station_a\best.pt
python deploy\benchmark.py --model checkpoints\station_a\best.onnx
python station_a_defect\scripts\review_hard_cases.py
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
