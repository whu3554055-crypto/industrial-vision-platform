# 工位 A：NEU-DET + Roboflow 免费训练

> **适用场景**：零 GPU 预算、想先体验「一键云端训练」  
> **与本项目关系**：Roboflow **可以**免费训；但 **Public（免费）计划不能下载 `.pt` 权重**，无法直接对接本仓库的 `infer.py` / `threshold_sweep.py` / `export_onnx.py`  
> **若目标是完成 Phase 1 验收**：见本文 **§7 方案 B**（Roboflow 数据集 + Kaggle 跑 `train.py`），或继续用 [`STATION_A_NEU_DET_CLOUD.md`](STATION_A_NEU_DET_CLOUD.md) 的 AutoDL

---

## 0. 总流程一览

```mermaid
flowchart LR
    A[本机 verify 已通过] --> B[Roboflow 创建/导入 NEU 项目]
    B --> C[Generate Version]
    C --> D[Custom Training 开训]
    D --> E{需要本机 best.pt?}
    E -->|是 Phase 1| F[方案 B: 导出 YOLO + Kaggle train.py]
    E -->|仅体验/API| G[Roboflow Deploy 在线推理]
    F --> H[下载 best.pt 回本机]
    H --> I[infer / threshold_sweep / export_onnx]
```

| 阶段 | 在哪里 | 预计耗时 | 费用 |
|------|--------|----------|------|
| 数据已在 Roboflow | Universe / 自建 Public 项目 | 0（你已 verify 本机） | 免费 |
| Custom Training | Roboflow 云端 GPU | 1–6 小时（邮件通知完成） | 消耗 **Credits**（Public 约 **$60/月** 额度） |
| 权重回本机（Phase 1） | Kaggle + `train.py` 或 **Core 付费** 下载 | 1–4 小时 | Kaggle 免费 / Core $79+ |

**Credits 参考**（以 [Roboflow Credits](https://roboflow.com/credits) 为准）：GPU 训练约 **1 Credit = 30 分钟**；NEU-DET ~1800 张、YOLOv8n 量级通常 **2–6 Credits**。

---

## 1. 前置：本机数据已就绪（你已完成 ✅）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python station_a_defect\scripts\verify_dataset.py
```

应已看到 `Dataset verification PASSED`（train ~1259 / val ~269 / test ~271）。

---

## 2. Roboflow 账号与计划

1. 打开 https://roboflow.com → **Sign Up**（可用 GitHub / Google）
2. 选择 **Public** 计划（免费、无需信用卡）
3. 了解限制：

| Public 免费 | 说明 |
|-------------|------|
| ✅ 云端 **Custom Training** | 每月含 Credits（定价页约 **$60/月** 等值额度） |
| ✅ Workflow / Hosted API 部署 | 训完可直接在网页/API 试推理 |
| ⚠️ 数据与模型 **公开** 在 Universe | 适合学习/开源；产线私有数据勿用 Public |
| ❌ **Download Model Weights** | 仅 **Core（$79/月起）** 及以上；[官方文档](https://docs.roboflow.com/deploy/download-roboflow-model-weights) 标明为 Premium |

> **结论**：Roboflow 免费训练 ≠ 免费拿到 `best.pt` 走本仓库后续脚本。要完整 Phase 1，请用 **§7 方案 B**。

---

## 3. 准备 NEU-DET 项目（二选一）

### 3.1 方式 A — 使用 Universe 已有 NEU-DET（你下载 VOC 时可能已见过）

1. Universe 搜索 **NEU-DET**，筛选 **object detection**
2. 打开数据集页 → **Fork / Duplicate to Workspace**（或 **Download this Dataset** 后导入）
3. 确认 **6 类** 与图片总数 ~**1800**

### 3.2 方式 B — 上传本机已转换的 YOLO 数据

若 Roboflow 上尚无合适版本，可从本机 `data/processed/neu_det` 上传：

1. Dashboard → **Create New Project** → **Object Detection**
2. **Upload** → 选择 `images/train` + 对应 `labels/train`（Roboflow 支持 YOLO 格式拖拽/文件夹上传）
3. 重复 val / test，或上传后在 Roboflow 内 **Train/Valid/Test split**

类别名需与项目一致：

```
crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches
```

---

## 4. 生成 Dataset Version

1. 进入项目 → **Annotate** 页确认标注完整（Universe  fork 通常已标好）
2. 点击 **Generate New Version**
3. **Preprocessing**（可选，首次建议保守）：
   - Resize：640×640（对齐 `station_a_defect/config.yaml` 的 `imgsz: 640`）
   - Auto-Orient：开启
4. **Augmentation**（可选）：Public 计划增强倍数有限；首次可 **不增** 或轻度，便于和 AutoDL 结果对比
5. **Generate** → 得到 **Version 1**（或 v2、v3…）

---

## 5. Custom Training（对齐工位 A 尽量用 YOLOv8n）

1. 项目左侧 → **Train**
2. 点击 **Custom Training**
3. **选择架构**（Object Detection）：
   - 选 **YOLOv8**（或 YOLO11，若无可选 YOLOv8 则选最接近的小模型）
   - 尺寸选 **Nano**（对应本仓库 `yolov8n`）
   - 勿选 RF-DETR 若要与 `config.yaml` / 文献 YOLO 基线对比
4. **Checkpoint**：
   - 首次：**Train from Public Checkpoint**（默认 COCO 预训练，等同 `pretrained: true`）
5. 训练摘要页查看 **预计 Credits / 时长** → **Start Training**
6. 等待完成（多数情况 **数小时内**；完成后会 **邮件通知**）

### 5.1 与 `config.yaml` 的差异（心里有数）

| 本仓库 `train.py` | Roboflow Custom Train |
|-------------------|------------------------|
| `epochs: 100` | 平台自动定 epoch / 早停，**不能**完全自定义 |
| `batch_size: 16` | 平台自动 |
| `mosaic / mixup / cos_lr` | 内置，不可逐项对齐 |
| 输出 `train_metrics.json` | 在 Roboflow **Model Evaluation** 页查看 mAP |

Roboflow 训完适合看曲线、做 Demo API；**严格复现本仓库指标 JSON** 仍建议用 `train.py`。

---

## 6. 训练完成后：在 Roboflow 查看结果

1. 项目 → **Models** / 对应 Version → 查看 **mAP、Precision、Recall、混淆矩阵**
2. **Deploy** → **Test in Browser** 或 **Hosted API**，用 test 图试推理
3. 记录到 `docs/journal/YYYY-MM-DD.md`（ROADMAP 要求）：
   - Roboflow 面板上的 mAP@50 / mAP@50-95
   - 与 NEU 文献或后续 AutoDL  run 的对比（若有）

---

## 7. 权重回本机：两种方案

### 方案 A — Core 付费下载 `.pt`（最简单，但不免费）

1. 升级 **Core** 计划（含 Download Model Weights）
2. Model Version 页 → **Download Weights** → 得到 `weights.pt`
3. 本机放置：

```powershell
# 重命名为项目约定路径
Move-Item .\weights.pt D:\repo\industrial-vision-platform\checkpoints\station_a\best.pt
```

4. 手动补 `train_metrics.json`（从 Roboflow 面板抄 mAP），或本机再跑：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python -c "
from ultralytics import YOLO
from pathlib import Path
import json
m = YOLO('checkpoints/station_a/best.pt')
v = m.val(data='data/processed/neu_det/data.yaml')
out = Path('results/station_a/train_metrics.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'source':'roboflow_weights','val': dict(v.results_dict)}, indent=2))
print('saved', out)
"
```

然后继续 **§8**。

### 方案 B — 免费完成 Phase 1（推荐）：Roboflow 数据 + Kaggle `train.py`

**思路**：Roboflow 管数据；**权重**用本仓库脚本在 Kaggle 免费 GPU 上训，与 [`STATION_A_NEU_DET_CLOUD.md` §4](STATION_A_NEU_DET_CLOUD.md) 相同。

1. Roboflow 项目 Version 页 → **Export Dataset** → 格式选 **YOLOv8**
2. 复制页面上的 Python  snippet，或记下 `workspace / project / version`
3. Kaggle Notebook（GPU T4）中：

```python
!pip install -q ultralytics roboflow

from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")  # Roboflow Settings → API Key
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT")
dataset = project.version(1).download("yolov8")  # 版本号按实际改

import os, shutil
from pathlib import Path

WORK = Path("/kaggle/working/ivp")
# 若已上传代码 zip 或 git clone，解压/clone 到 WORK
# 此处假设你把 industrial-vision-platform 代码作为 Kaggle Dataset 上传

DATA = Path(dataset.location)
shutil.copytree(DATA, WORK / "data/processed/neu_det", dirs_exist_ok=True)

os.environ["IVP_ROOT"] = str(WORK)
os.environ["DATA_ROOT"] = str(WORK / "data/processed/neu_det")
os.chdir(WORK)
!python station_a_defect/scripts/verify_dataset.py
```

```python
os.chdir(WORK / "station_a_defect")
!python scripts/train.py --config config.yaml --epochs 100 --name roboflow_neu_v1
```

```python
!mkdir -p /kaggle/working/out/checkpoints/station_a
!cp results/station_a/roboflow_neu_v1/weights/best.pt /kaggle/working/out/checkpoints/station_a/
!cp results/station_a/train_metrics.json /kaggle/working/out/
!zip -r /kaggle/working/station_a_roboflow_kaggle.zip /kaggle/working/out
```

4. 下载 zip → 解压到本机 `checkpoints/station_a/` 与 `results/station_a/`

此方案 **$0**，且产出与 AutoDL 路径 **完全兼容**。

---

## 8. 本机：训练后验证（与 AutoDL 相同）

权重到位后（方案 A 或 B）：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

python station_a_defect\scripts\infer.py `
  --weights checkpoints\station_a\best.pt `
  --source data\processed\neu_det\images\test

python station_a_defect\scripts\threshold_sweep.py `
  --weights checkpoints\station_a\best.pt

python station_a_defect\scripts\export_onnx.py `
  --weights checkpoints\station_a\best.pt

python deploy\benchmark.py --model checkpoints\station_a\best.onnx
```

---

## 9. 平台选择建议

| 你的目标 | 推荐 |
|----------|------|
| **零预算 + 完成 Phase 1（best.pt + ONNX）** | Roboflow 导出 YOLO + **Kaggle `train.py`**（§7B） |
| **零预算 + 只看 mAP / 试 Hosted API** | Roboflow **Custom Training**（§5）即可 |
| **正式 100 epoch、超参可控、多轮调参** | **AutoDL 4090** + `train.py` |
| **已有 Roboflow Core、要省事下权重** | Roboflow Train + **Download Weights**（§7A） |
| 数据必须私有 | Roboflow **Core** 或 AutoDL，勿用 Public |

---

## 10. 检查清单

**Roboflow 免费训练（体验向）**

- [ ] Public 账号已创建
- [ ] NEU-DET 项目 6 类、~1800 张
- [ ] Version 已 Generate（建议 640 resize）
- [ ] Custom Training 已完成，面板有 mAP
- [ ] （可选）Hosted API 试推理通过

**Phase 1 本机验收（必须）**

- [ ] `checkpoints/station_a/best.pt` 已到位（§7A 或 §7B）
- [ ] `results/station_a/train_metrics.json` 存在
- [ ] `infer.py` / `threshold_sweep.py` / `export_onnx.py` 已跑
- [ ] `docs/journal/` 已记录指标

---

## 11. 常见问题

| 现象 | 处理 |
|------|------|
| 找不到 Download Weights | Public 计划无此按钮；用 §7B 或升级 Core |
| Credits 不足 | 等下月刷新；或 [申请学术 Credits](https://roboflow.com/credits)；或改 Kaggle |
| Roboflow 类别名与项目不一致 | Upload 时统一小写+下划线；或在 Export 后改 `data.yaml` names |
| 下到的 `weights.pt` 与 ultralytics 版本不兼容 | 本机 `pip show ultralytics` 与 Roboflow 文档要求对齐；或直接用 §7B |
| 只想验证数据、不训 | 你本机 `verify_dataset` 已过，可跳过 Roboflow 训练 |

---

## 12. 相关文档

- 本机数据准备 + AutoDL 主路径：[`STATION_A_NEU_DET_CLOUD.md`](STATION_A_NEU_DET_CLOUD.md)
- Kaggle 细节：同上文档 **§4**
- 算法选型：[`ALGORITHM_DECISION.md`](../../ALGORITHM_DECISION.md)
