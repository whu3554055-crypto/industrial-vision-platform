# 工位 A：NEU-DET 零预算 Kaggle 训练（Phase 1 + L1.2 + L2 AD）

> **Phase 1**：全量 NEU、100 epoch 从零训练 → **§3** Notebook  
> **L1.2 fine-tune**：在已有 `best.pt` 上 50 epoch → **§10** Notebook（需第三个 Dataset）  
> **L2 PatchCore AD**：`ok_bank` 建 memory bank → **§11** Notebook（需 `ivp-code` + `station-a-ad`）  
> **平台**：Kaggle 免费 GPU（T4，约 30h/周）  
> **前提**：本机 `verify_dataset.py` 已 PASSED（train ~1259 / val ~269 / test ~271）；L2 另需 `prepare_ad_datasets.py`（ok≥200）

与 `PROJECT_PRINCIPLES.md` 一致：**脚本与 config 不缩水**；训练在 Kaggle 跑，权重回本机走同一套验收流程。

**本机打包唯一入口**：`station_a_defect/scripts/pack_kaggle_upload.py`（§1；勿用 Windows `Compress-Archive`）。

---

## 0. 总流程

```mermaid
flowchart LR
    A[本机 verify 已通过] --> B[打包代码 + neu_det]
    B --> C[上传 Kaggle Datasets]
    C --> D[Notebook GPU 训练 100 epoch]
    D --> E[下载 best.pt + metrics]
    E --> F[本机 infer / threshold_sweep / export_onnx]
    F --> G[docs/journal 踩坑记录]
```

| 阶段 | 在哪里 | 预计耗时 | 费用 |
|------|--------|----------|------|
| 打包上传 | **本机** | 15–30 分钟 | $0 |
| 100 epoch 训练 | **Kaggle T4** | 3–6 小时 | $0 |
| 回本机验证 | **本机** | 15 分钟 | $0 |

> **不必再用 Roboflow**：数据已在 `data/processed/neu_det`，直接上传即可。

---

## 1. 本机：打包（你来执行）

Windows 的 `Compress-Archive` 会在 zip 内写入反斜杠 `\`，Kaggle 上传会报 **forbidden character `\`**。  
**统一用仓库脚本**（路径 posix、目录列表与线上一致）：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# Phase 1：数据 + 代码
python station_a_defect\scripts\pack_kaggle_upload.py --target data
python station_a_defect\scripts\pack_kaggle_upload.py --target code

# L1.2 fine-tune：在上述基础上再打权重包
python station_a_defect\scripts\pack_kaggle_upload.py --target weights

# 或一次性（L1.2 推荐；会先 verify 再打三个 zip）
python station_a_defect\scripts\pack_kaggle_upload.py --target all

# L2 PatchCore AD：代码 + AD 数据集（与 Phase 1 无关，单独两包）
python station_a_defect\scripts\pack_kaggle_upload.py --target code
python station_a_defect\scripts\pack_kaggle_upload.py --target ad
```

| 产出 zip | Kaggle Dataset slug 建议 | 内容 |
|----------|-------------------------|------|
| `neu_det_kaggle.zip` | `neu-det-kaggle` | 解压见 `data.yaml`、`images/`、`labels/` |
| `ivp_code.zip` | `ivp-code` | `ivp/`、`station_a_defect/`、`orchestrator/` 等 |
| `best_pt_kaggle.zip` | `station-a-best-pt` | 仅 `best.pt`（**L1.2 必需**） |
| `ad_kaggle.zip` | `station-a-ad` | `ok_bank/`、`pseudo_defect/`（**L2 必需**） |

脚本实现：`station_a_defect/scripts/pack_kaggle_upload.py`。

---

## 2. Kaggle：上传 Dataset

1. 打开 https://www.kaggle.com → 登录
2. **Settings** → **Phone Verification**（GPU 必需）
3. **Create** → **New Dataset**：
   - 上传 `neu_det_kaggle.zip`，slug **`neu-det-kaggle`**
   - 上传 `ivp_code.zip`，slug **`ivp-code`**
   - **L1.2 另传** `best_pt_kaggle.zip`，slug **`station-a-best-pt`**
4. Notebook **Add Data** 勾选所需 Dataset（Phase 1 两个；L1.2 三个）

### 2.1 挂载路径（新版 Kaggle，以你本机为准）

Notebook 里先跑：

```python
!ls /kaggle/input
!ls /kaggle/input/datasets/*/
```

常见两种挂载方式（**以 `ls` 结果为准，不要猜**）：

| 方式 | 代码目录 | 数据目录 |
|------|----------|----------|
| **新版（你当前）** | `/kaggle/input/datasets/whu3554055/ivp-code` | `/kaggle/input/datasets/whu3554055/neu-det-kaggle/neu_det` |
| 旧版直挂 | `/kaggle/input/ivp-code` | `/kaggle/input/neu-det-kaggle` |

> `whu3554055` 是你的 Kaggle 用户名；Dataset 文件夹名 = 创建 Dataset 时的 slug（`ivp-code`、`neu-det-kaggle`），**不是** zip 文件名。

---

## 3. Kaggle Notebook：训练

1. **Create** → **New Notebook**
2. **Add Data** → 选上述两个 Dataset
3. **Settings** → **Accelerator** → **GPU T4 x2**
4. **Internet** → **On**（需 pip ultralytics）
5. 按顺序粘贴以下 Cell。

### Cell 0 — 确认挂载路径（必跑）

```python
from pathlib import Path

candidates = list(Path("/kaggle/input").rglob("data.yaml"))
assert candidates, "未找到 data.yaml — 检查 Add Data、zip 内容"

for yaml_path in candidates:
    root = yaml_path.parent
    train_imgs = list((root / "images" / "train").glob("*")) if (root / "images" / "train").exists() else []
    print("DATA_ROOT:", root)
    print("  data.yaml:", yaml_path)
    print("  images/train:", len(train_imgs), "files")
    print("  labels/train exists:", (root / "labels" / "train").exists())
    print("  top-level dirs:", [p.name for p in root.iterdir() if p.is_dir()])

# 取第一个（通常只有一个）；train 应 ~1259
DATA_ROOT = candidates[0].parent
assert len(list((DATA_ROOT / "images" / "train").glob("*"))) > 100, (
    f"images/train 过少或缺失: {DATA_ROOT} — 需本机重打 zip 并重新上传 Dataset"
)
print("OK — use DATA_ROOT above in Cell 1")
```

> zip 解压后常见 **`neu-det-kaggle/neu_det/`** 多一层目录（正常）。`images/`、`labels/` 在 **`neu_det/` 里面**，不在 `neu-det-kaggle/` 根下。

### Cell 1 — 常量（按 Cell 0 打印的 DATA_ROOT 填写）

```python
from pathlib import Path

CODE_SRC = Path("/kaggle/input/datasets/whu3554055/ivp-code")
# Cell 0 打印的路径（你当前应是 neu_det 子目录）：
DATA_SRC = Path("/kaggle/input/datasets/whu3554055/neu-det-kaggle/neu_det")

RUN_NAME = "neu_det_v1"
EPOCHS = 100
```

### Cell 2 — 安装与布局

```python
# Kaggle 预装 RAPIDS/cuML 与 ultralytics 依赖可能版本冲突 — 警告可忽略，不影响 YOLO 训练
!pip install -q --upgrade-strategy only-if-needed ultralytics PyYAML opencv-python-headless 2>/dev/null || \
    pip install -q ultralytics PyYAML opencv-python-headless

import os, shutil, yaml
from pathlib import Path

WORK = Path("/kaggle/working/ivp")

# DATA_SRC = 含 data.yaml 的目录（Cell 0 的 DATA_ROOT；可为 .../neu-det-kaggle/neu_det）
if not (DATA_SRC / "data.yaml").exists():
    found = list(Path("/kaggle/input").rglob("data.yaml"))
    assert found, "no data.yaml"
    DATA_ROOT = found[0].parent
else:
    DATA_ROOT = DATA_SRC

assert (CODE_SRC / "station_a_defect" / "scripts" / "train.py").exists(), f"bad CODE_SRC: {CODE_SRC}"
assert (DATA_ROOT / "images" / "train").exists(), f"bad DATA_ROOT: {DATA_ROOT}"

if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(CODE_SRC, WORK)
shutil.copytree(DATA_ROOT, WORK / "data" / "processed" / "neu_det")

data_yaml = WORK / "data" / "processed" / "neu_det" / "data.yaml"
meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
meta["path"] = str(WORK / "data" / "processed" / "neu_det")
data_yaml.write_text(yaml.dump(meta, allow_unicode=True, default_flow_style=False), encoding="utf-8")

os.environ["IVP_ROOT"] = str(WORK)
os.environ["DATA_ROOT"] = str(WORK / "data" / "processed" / "neu_det")
print("WORK:", WORK)
print("data.yaml path:", meta["path"])
print("train images:", len(list((WORK / "data/processed/neu_det/images/train").glob('*'))))
```

### Cell 3 — 校验（必须通过再训）

```python
import os
os.chdir(WORK)
!python station_a_defect/scripts/verify_dataset.py
```

应输出 `Dataset verification PASSED`（train ~1259）。

### Cell 4 — 100 epoch 训练

```python
import os
os.chdir(WORK / "station_a_defect")
!python scripts/train.py --config config.yaml --epochs {EPOCHS} --name {RUN_NAME}
```

默认 `yolov8n`、`batch_size=16`、`imgsz=640`。OOM 时在同一 Cell 改为 `--batch-size 8`（**不减 epoch**）。

### Cell 5 — 打包输出

```python
import shutil
from pathlib import Path

out = Path("/kaggle/working/station_a_output")
out.mkdir(exist_ok=True)
shutil.copytree(WORK / "checkpoints" / "station_a", out / "checkpoints" / "station_a", dirs_exist_ok=True)
shutil.copy(WORK / "results" / "station_a" / "train_metrics.json", out / "train_metrics.json")
# 可选：曲线与混淆矩阵
run_dir = WORK / "results" / "station_a" / RUN_NAME
if run_dir.exists():
    shutil.make_archive("/kaggle/working/station_a_ultra_logs", "zip", run_dir)

shutil.make_archive("/kaggle/working/station_a_output", "zip", out)
print("Download: /kaggle/working/station_a_output.zip")
```

6. **Save Version** → **Save & Run All**（或逐 Cell 运行）  
7. 完成后 **Output** 页下载 `station_a_output.zip`

---

## 4. 本机：放置权重与指标

解压 `station_a_output.zip`：

```powershell
# 权重
Copy-Item .\checkpoints\station_a\best.pt D:\repo\industrial-vision-platform\checkpoints\station_a\best.pt

# 指标
Copy-Item .\train_metrics.json D:\repo\industrial-vision-platform\results\station_a\train_metrics.json
```

若 `checkpoints\station_a` 不存在，先建目录。

---

## 5. 本机：Phase 1 验收（不缩水，全部要跑）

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

### 5.1 踩坑 journal（ROADMAP 要求）

新建 `docs/journal/2026-06-06.md`（日期按实际）：

```markdown
## 现象
Kaggle T4 100 epoch NEU-DET 训练完成。

## 指标
- mAP50 / mAP50-95：来自 train_metrics.json
- 最优 conf/iou：来自 threshold_sweep 输出

## 与 smoke（3 epoch 合成）差异
- …

## 改动
- 平台：Kaggle 零预算；data.yaml path 在 Notebook 内重写
```

---

## 6. Kaggle 限制与应对（仍保持 100 epoch）

| 限制 | 应对 |
|------|------|
| 单次 Session ≤ **9 小时** | 100 epoch 通常 3–6h；超时用 Cell 4 加 `--resume` |
| 中断续训 | `!python scripts/train.py --resume /kaggle/working/ivp/results/station_a/neu_det_v1/weights/last.pt --name neu_det_v1` |
| T4 比 4090 慢 | **接受**，不因此减 epoch；Phase 1 验收看指标与流程 |
| 无持久盘 | 输出 zip **立即下载**；metrics 与 best.pt 不可丢 |
| 每周 GPU 配额 | 一次训练通常够用；配额用尽等下周 |

---

## 7. Phase 1 检查清单（零预算完整版）

**Kaggle 训练**

- [ ] 本机 verify PASSED（全量 ~1800，非 synthetic 60）
- [ ] `neu_det_kaggle.zip` + `ivp_code.zip` 已上传
- [ ] Notebook 内 `data.yaml` 的 `path` 已改为 Kaggle 路径
- [ ] 线上 verify PASSED
- [ ] `train.py --epochs 100` 完成
- [ ] **L1.2**：`pack_kaggle_upload.py --target all` + KAGGLE §10 Notebook + 下载 finetune zip

**本机验收**

- [ ] `infer.py` 对 test 集有输出
- [ ] `threshold_sweep.py` 完成
- [ ] `export_onnx.py` + `deploy/benchmark.py` 完成
- [ ] `docs/journal/` 已写

**Phase 1 打勾（ROADMAP §1）**

- [ ] 本机 NEU 转 YOLO + verify
- [ ] 线上 100 epoch（Kaggle 等价 AutoDL）
- [ ] `best.pt` → `checkpoints/station_a/`
- [ ] threshold_sweep + export ONNX

---

## 8. 常见问题

| 现象 | 处理 |
|------|------|
| pip 报 dask-cuda / cuml / numba 冲突 | **Cell 2 的警告，可忽略**；见下方 `train images: 1259` 即成功 |
| Cell 3 `NameError: WORK` | 同 Session 先跑 Cell 1→2，或 Cell 3 改用下面「合并 Cell」 |
| `images/train` 为 0 或 assert 失败 | 进 **`.../neu_det/`** 看是否有 images；若无则本机 §1.1 重打 zip 并 **New Dataset Version** 重传 |
| zip 多一层 `neu_det/` | 正常；Cell 1 的 `DATA_SRC` 指到 `.../neu_det` 即可 |
| `bad CODE_SRC` / `bad DATA_ROOT` | 跑 Cell 0；确认 Add Data 已勾选两个 Dataset |
| `FileNotFoundError` 找图片 | Cell 2 未改 `data.yaml` 的 `path` |
| verify 过、train 报 No labels | 同上；或 `DATA_ROOT` 未设 |
| CUDA OOM | `--batch-size 8`，**不要**减 epoch |
| Session 9h 超时 | `--resume last.pt` 新 Session 续跑 |
| Kaggle 国内访问慢 | 开代理或错峰；Dataset 上传可夜间进行 |
| L1.2 找不到 best.pt | 确认 Add Data 含 `station-a-best-pt`；Cell 1 打印 `WEIGHTS:` |
| L1.2 Cell 4 应用哪个命令 | `train.py --finetune`（§10），**不是** Phase 1 的 `--epochs 100` |
| L1.2 fine-tune 后 FP 反升 | 见 [`journal/2026-06-07-station-a-l1-finetune-pitfalls.md`](../journal/2026-06-07-station-a-l1-finetune-pitfalls.md)；勿直接覆盖产线 best.pt |
| EarlyStopping @ epoch 1 | val 无提升，权重≈起点；转 L2 AD，勿再堆 YOLO fine-tune |
| mAP50 在哪 | `train_metrics.json`，不在 `hard_cases.json` |
| L2 `Folder image_size` | 更新 `ivp_code.zip`；anomalib 2.x 无此参数 |
| L2 `Unknown device '0'` | 更新 `ad_roi.py`；或 `--eval-only` 复验 |
| L2 `pseudo_fp_rate` 很高 | RGB/路径推理已修；仍高则见 journal L2 §踩坑5 |

---

## 10. L1.2 fine-tune（V2-Lite，config → `training.finetune`）

在 Phase 1 的 `checkpoints/station_a/best.pt` 上增量训练，调用 `train.py --finetune`（当前 config 为 **v2 保守超参**：**50 ep**、lr0=0.0003、mosaic=0、freeze=10）。

> **2026-06-07 结论**：v1/v2 在 NEU test 上均未优于「Phase 1 权重 + L1.1 去重」，**不采纳 fine-tune 权重**。完整踩坑见 [`docs/journal/2026-06-07-station-a-l1-finetune-pitfalls.md`](../journal/2026-06-07-station-a-l1-finetune-pitfalls.md)。下一步优先 **L2 PatchCore AD**。

### 10.1 本机准备

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python station_a_defect\scripts\pack_kaggle_upload.py --target all
```

上传三个 zip（§2）；Notebook **Add Data** 勾选 **`ivp-code`**、**`neu-det-kaggle`**、**`station-a-best-pt`**。

Settings：**GPU T4**、**Internet On**。

### 10.2 Notebook Cell（按序粘贴；`whu3554055` 改为你的 Kaggle 用户名）

#### Cell 0 — 确认 data.yaml

```python
from pathlib import Path

candidates = list(Path("/kaggle/input").rglob("data.yaml"))
assert candidates, "未找到 data.yaml — 检查 Add Data、zip 内容"

for yaml_path in candidates:
    root = yaml_path.parent
    n_train = len(list((root / "images" / "train").glob("*"))) if (root / "images" / "train").exists() else 0
    print("DATA_ROOT:", root)
    print("  images/train:", n_train)

DATA_ROOT = candidates[0].parent
assert len(list((DATA_ROOT / "images" / "train").glob("*"))) > 100, f"images/train 过少: {DATA_ROOT}"
print("OK — use DATA_ROOT in Cell 1")
```

#### Cell 1 — 常量

```python
from pathlib import Path

CODE_SRC = Path("/kaggle/input/datasets/whu3554055/ivp-code")
# 若 zip 多一层 neu_det/，用 Cell 0 打印的路径：
DATA_SRC = Path("/kaggle/input/datasets/whu3554055/neu-det-kaggle/neu_det")

weights = list(Path("/kaggle/input").rglob("best.pt"))
assert weights, "未找到 best.pt — 检查 station-a-best-pt Dataset"
WEIGHTS_SRC = weights[0]
print("CODE:", CODE_SRC)
print("DATA:", DATA_SRC)
print("WEIGHTS:", WEIGHTS_SRC)
```

#### Cell 2 — 安装、布局、放入旧权重

```python
# Kaggle 预装 RAPIDS/cuML 与 ultralytics 依赖可能版本冲突 — 警告可忽略，不影响 YOLO 训练
!pip install -q --upgrade-strategy only-if-needed ultralytics PyYAML opencv-python-headless 2>/dev/null || \
    pip install -q ultralytics PyYAML opencv-python-headless

import os, shutil, yaml
from pathlib import Path

WORK = Path("/kaggle/working/ivp")
if not (DATA_SRC / "data.yaml").exists():
    DATA_ROOT = list(Path("/kaggle/input").rglob("data.yaml"))[0].parent
else:
    DATA_ROOT = DATA_SRC

assert (CODE_SRC / "station_a_defect" / "scripts" / "train.py").exists(), f"bad CODE_SRC: {CODE_SRC}"
assert (DATA_ROOT / "images" / "train").exists(), f"bad DATA_ROOT: {DATA_ROOT}"

if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(CODE_SRC, WORK)
shutil.copytree(DATA_ROOT, WORK / "data" / "processed" / "neu_det")

(WORK / "checkpoints" / "station_a").mkdir(parents=True, exist_ok=True)
shutil.copy2(WEIGHTS_SRC, WORK / "checkpoints" / "station_a" / "best.pt")

data_yaml = WORK / "data" / "processed" / "neu_det" / "data.yaml"
meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
meta["path"] = str(WORK / "data" / "processed" / "neu_det")
data_yaml.write_text(yaml.dump(meta, allow_unicode=True, default_flow_style=False), encoding="utf-8")

os.environ["IVP_ROOT"] = str(WORK)
os.environ["DATA_ROOT"] = str(WORK / "data" / "processed" / "neu_det")
print("WORK OK, best.pt:", (WORK / "checkpoints" / "station_a" / "best.pt").exists())
```

成功标志：`WORK OK, best.pt: True`（pip dependency conflicts **可忽略**，见 §8）。

#### Cell 3 — 校验

```python
import os
os.chdir(WORK)
!python station_a_defect/scripts/verify_dataset.py
```

应输出 `Dataset verification PASSED`。

#### Cell 4 — fine-tune（读 config `training.finetune`）

```python
import os
os.chdir(WORK)
!python station_a_defect/scripts/train.py --finetune
```

日志应含 `neu_det_finetune_v2`、`Starting training for 50 epochs`（或 config 中 epochs）。  
`--config station_a_defect/config.yaml` 可省略（默认即该路径）。

OOM 时：

```python
!python station_a_defect/scripts/train.py --finetune --batch-size 8
```

#### Cell 4b — T1-2 yolo11n A/B（同 Session 或新 Notebook）

**8n 与 11n 权重不通用**；11n 须改 config 后从 COCO 预训练起训（`--from-pretrained`），勿复用 `station-a-best-pt` 里的 8n `best.pt`。

Cell 2 完成后，在 `WORK` 内改 architecture 并跑 11n：

```python
import yaml
from pathlib import Path

cfg_path = WORK / "station_a_defect" / "config.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
cfg["model"]["architecture"] = "yolo11n"
cfg_path.write_text(yaml.dump(cfg, allow_unicode=True, default_flow_style=False), encoding="utf-8")
print("architecture -> yolo11n")
```

```python
import os
os.chdir(WORK)
!python station_a_defect/scripts/train.py --finetune --from-pretrained --name neu_det_finetune_11n_v2
```

Cell 5 打包时把两次 run 的 `best.pt` 分目录保存（避免覆盖）：

```python
import shutil
from pathlib import Path

out = Path("/kaggle/working/station_a_finetune_ab")
out.mkdir(exist_ok=True)
for tag, run in [("8n", "neu_det_finetune_v2"), ("11n", "neu_det_finetune_11n_v2")]:
    src = WORK / "results" / "station_a" / run / "weights" / "best.pt"
    if src.exists():
        dst = out / f"best_{tag}.pt"
        shutil.copy2(src, dst)
        print("packed", dst)
shutil.make_archive("/kaggle/working/station_a_finetune_ab", "zip", out)
print("Download: station_a_finetune_ab.zip")
```

#### Cell 5 — 打包下载

```python
import shutil
from pathlib import Path

out = Path("/kaggle/working/station_a_finetune_output")
out.mkdir(exist_ok=True)
shutil.copytree(WORK / "checkpoints" / "station_a", out / "checkpoints" / "station_a", dirs_exist_ok=True)
metrics = WORK / "results" / "station_a" / "train_metrics.json"
if metrics.exists():
    shutil.copy2(metrics, out / "train_metrics.json")
run_dir = WORK / "results" / "station_a" / "neu_det_finetune_v2"
if run_dir.exists():
    shutil.make_archive("/kaggle/working/station_a_finetune_ultra_logs", "zip", run_dir)
shutil.make_archive("/kaggle/working/station_a_finetune_output", "zip", out)
print("Download: station_a_finetune_output.zip")
```

Save & Run All → Output 下载 **`station_a_finetune_output.zip`**。

### 10.3 L1.2 检查清单

- [ ] 本机 `pack_kaggle_upload.py --target all` 成功
- [ ] 三个 Dataset 已上传且 Notebook 已 Add Data
- [ ] Cell 2 出现 `WORK OK, best.pt: True`
- [ ] Cell 3 PASSED
- [ ] Cell 4 完成（v2 约 50 epoch 或 EarlyStop；**训完须 L1.4 对比再决定是否替换 best.pt**）
- [ ] **T1-2**：Cell 4b `yolo11n` + `--from-pretrained` 完成；`station_a_finetune_ab.zip` 含 `best_8n.pt` / `best_11n.pt`
- [ ] 已下载 `station_a_finetune_output.zip`

### 10.4 踩坑摘要（详见 journal）

| 现象 | 处理 |
|------|------|
| test FP 反升（v1: 210，v2: 200） | 不采纳；保持 Phase 1 best.pt + L1.1 去重 |
| EarlyStopping best @ epoch 1 | fine-tune 对 val 无增益，转 L2 AD |
| 只看 val mAP 采纳 | 必须同时看 `analyze_hard_cases` test FP/FN |
| `hard_cases.json` 无 mAP50 | 看 `train_metrics.json` 或 `model.val()` |

全文：[`2026-06-07-station-a-l1-finetune-pitfalls.md`](../journal/2026-06-07-station-a-l1-finetune-pitfalls.md)

---

## 11. L2 PatchCore AD（`train_ad.py`）

在 `ok_bank` 上训练 anomalib PatchCore（无反向传播，约 5–15 分钟/T4），导出 `model.pt` 并在 `pseudo_defect` 上验收误报率。

> **2026-06-08 结论**：训练链路已通；验收注意 BGR/RGB、`device=0`、阈值标定。踩坑全文：[`2026-06-08-station-a-l2-patchcore-pitfalls.md`](../journal/2026-06-08-station-a-l2-patchcore-pitfalls.md)

### 11.1 本机：打包（你来执行）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 前置：AD 数据（缺则跑一次）
# python station_a_defect\scripts\prepare_ad_datasets.py
(Get-ChildItem data\processed\ad\ok_bank\*.jpg).Count        # ≥200
(Get-ChildItem data\processed\ad\pseudo_defect\*.jpg).Count  # ≥50

# 打包（勿用 Compress-Archive）
python station_a_defect\scripts\pack_kaggle_upload.py --target code
python station_a_defect\scripts\pack_kaggle_upload.py --target ad
```

上传 Kaggle Dataset：

| zip | slug | 说明 |
|-----|------|------|
| `ivp_code.zip` | `ivp-code` | 含 `train_ad.py`、`ivp/cave/ad_roi.py`；有旧版请 **New Version** |
| `ad_kaggle.zip` | `station-a-ad` | zip 根下为 `ok_bank/`、`pseudo_defect/` |

### 11.2 Kaggle：新建 Notebook

1. **Add Data** → `ivp-code`、`station-a-ad`
2. **Settings** → GPU T4 x2、**Internet On**
3. 按序粘贴 Cell 0–5 → **Save Version** → **Save & Run All**

以下 `whu3554055` 改为你的 Kaggle 用户名（Cell 0 会打印真实路径，以 `ls` 为准）。

#### Cell 0 — 探路（必跑）

```python
from pathlib import Path

for p in sorted(Path("/kaggle/input").rglob("*")):
    if p.is_dir() and p.name in ("ivp-code", "station-a-ad", "ok_bank"):
        print(p)

ok_dirs = list(Path("/kaggle/input").rglob("ok_bank"))
assert ok_dirs, "未找到 ok_bank — 检查 Add Data、ad_kaggle.zip"
AD_SRC = ok_dirs[0].parent
print("AD_SRC:", AD_SRC)
print("  ok_bank:", len(list((AD_SRC / "ok_bank").glob("*.jpg"))))
print("  pseudo:", len(list((AD_SRC / "pseudo_defect").glob("*.jpg"))))

code_dirs = list(Path("/kaggle/input").rglob("ivp-code"))
assert code_dirs, "未找到 ivp-code"
CODE_SRC = code_dirs[0]
print("CODE_SRC:", CODE_SRC)
print("  train_ad.py:", (CODE_SRC / "station_a_defect/scripts/train_ad.py").exists())
```

#### Cell 1 — 拷代码/数据 + 安装 anomalib

```python
import os, shutil, subprocess, sys
from pathlib import Path

CODE_SRC = next(Path("/kaggle/input").rglob("ivp-code"))
AD_SRC = next(Path("/kaggle/input").rglob("ok_bank")).parent

WORK = Path("/kaggle/working/ivp")
if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(CODE_SRC, WORK)

ad_dst = WORK / "data/processed/ad"
ad_dst.mkdir(parents=True, exist_ok=True)
for sub in ("ok_bank", "pseudo_defect"):
    src = AD_SRC / sub
    dst = ad_dst / sub
    if dst.exists():
        shutil.rmtree(dst)
    if src.exists():
        shutil.copytree(src, dst)

os.chdir(WORK)
# pip 可能报 dask-cuda/cuml 冲突 — 警告可忽略（见 §8）
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "anomalib>=2.0.0,<3.0"])
print("WORK:", WORK)
print("ok:", len(list((ad_dst / "ok_bank").glob("*.jpg"))))
print("pseudo:", len(list((ad_dst / "pseudo_defect").glob("*.jpg"))))
```

#### Cell 2 — 训练 + 验收（一键）

```python
import json, os, subprocess, sys
from pathlib import Path

WORK = Path("/kaggle/working/ivp")
os.chdir(WORK)
os.environ["TRUST_REMOTE_CODE"] = "1"

rc = subprocess.call([
    sys.executable, "station_a_defect/scripts/train_ad.py",
    "--device", "0",
])
print("train_ad exit code:", rc)

m = json.loads(Path("results/station_a/ad_train_metrics.json").read_text())
print("ok_mean:", m["ok_score_mean"], "pseudo_mean:", m["pseudo_score_mean"])
print("threshold_p:", m["calibration"]["percentile"], "method:", m["calibration"]["method"])
print("ok_exceed:", m["ok_exceed_rate"], "pseudo_fp:", m["pseudo_false_positive_rate"], "passed:", m["passed"])
print("model.pt:", Path("checkpoints/station_a/patchcore/model.pt").exists())
assert rc == 0 or m.get("passed"), "训练或验收失败 — 见 journal L2"
```

> 若训练已成功、仅验收曾失败：更新 `ivp_code.zip` 后重跑 Cell 1–2，或只跑  
> `!python station_a_defect/scripts/train_ad.py --eval-only --device 0`

#### Cell 3 — ad_roi 烟测（可选）

```python
from pathlib import Path
from ivp.cave.ad_roi import PatchCoreRoiScorer

s = PatchCoreRoiScorer()
ok = s.score_image_path(Path("data/processed/ad/ok_bank/ok_00001.jpg"))
pseudo = s.score_image_path(Path("data/processed/ad/pseudo_defect/pseudo_dust_001.jpg"))
print("ok:", ok)
print("pseudo:", pseudo)
# 期望：ok ad_raw < pseudo ad_raw（不一定同时 passed<5%）
```

#### Cell 4 — 打 zip（必跑，便于下载）

```python
import shutil
from pathlib import Path

out = Path("/kaggle/working/station_a_ad_output")
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)

root = Path("/kaggle/working/ivp")
for rel in [
    "checkpoints/station_a/patchcore/model.pt",
    "checkpoints/station_a/patchcore/last.ckpt",
    "results/station_a/ad_train_metrics.json",
]:
    src = root / rel
    if src.exists():
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print("packed:", rel, src.stat().st_size // 1024, "KB")

zip_path = shutil.make_archive("/kaggle/working/station_a_ad_output", "zip", out)
zp = Path(zip_path)
print("ZIP:", zp, zp.stat().st_size // 1024, "KB")
print(">>> Save Version 后，在该 Version 的 Output 标签下载 station_a_ad_output.zip")
```

#### Cell 5 — 合并版（Session 中断后一键重跑训练+打包）

```python
import json, os, shutil, subprocess, sys
from pathlib import Path

CODE_SRC = next(Path("/kaggle/input").rglob("ivp-code"))
AD_SRC = next(Path("/kaggle/input").rglob("ok_bank")).parent
WORK = Path("/kaggle/working/ivp")

if not (WORK / "station_a_defect/scripts/train_ad.py").exists():
    if WORK.exists():
        shutil.rmtree(WORK)
    shutil.copytree(CODE_SRC, WORK)
    ad_dst = WORK / "data/processed/ad"
    ad_dst.mkdir(parents=True, exist_ok=True)
    for sub in ("ok_bank", "pseudo_defect"):
        src, dst = AD_SRC / sub, ad_dst / sub
        if dst.exists():
            shutil.rmtree(dst)
        if src.exists():
            shutil.copytree(src, dst)

os.chdir(WORK)
os.environ["TRUST_REMOTE_CODE"] = "1"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "anomalib>=2.0.0,<3.0"])
rc = subprocess.call([sys.executable, "station_a_defect/scripts/train_ad.py", "--device", "0"])
m = json.loads(Path("results/station_a/ad_train_metrics.json").read_text())
print("exit:", rc, "pseudo_fp:", m["pseudo_false_positive_rate"], "passed:", m["passed"])

out = Path("/kaggle/working/station_a_ad_output")
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
for rel in ["checkpoints/station_a/patchcore/model.pt", "results/station_a/ad_train_metrics.json"]:
    src = WORK / rel
    if src.exists():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / rel)
shutil.make_archive("/kaggle/working/station_a_ad_output", "zip", out)
print("Download: /kaggle/working/station_a_ad_output.zip")
```

### 11.3 L2 检查清单

- [ ] 本机 `pack --target code` + `pack --target ad` 成功
- [ ] Kaggle Dataset `ivp-code`（含最新 `ad_roi`）、`station-a-ad` 已 Add Data
- [ ] Cell 2：`train_ad exit code: 0`；`model.pt: True`
- [ ] `pseudo_false_positive_rate` < 0.05（或记录数值进 L3）
- [ ] 已 **Save Version** 并下载 `station_a_ad_output.zip`

### 11.4 本机验收（拉回 zip 后）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

pip install "anomalib>=2.0.0,<3.0"

# 解压 station_a_ad_output.zip 到临时目录后：
Copy-Item -Force $env:TEMP\station_a_ad_output\checkpoints\station_a\patchcore\model.pt checkpoints\station_a\patchcore\
Copy-Item -Force $env:TEMP\station_a_ad_output\results\station_a\ad_train_metrics.json results\station_a\

# 复验（不必重训）
python station_a_defect\scripts\train_ad.py --eval-only --device 0

$m = Get-Content results\station_a\ad_train_metrics.json | ConvertFrom-Json
$m.pseudo_false_positive_rate
$m.passed
```

**L2 验收**：`model.pt` 存在；`pseudo_false_positive_rate` < 0.05（目标）；`passed: true`。

### 11.5 踩坑摘要

| 现象 | 处理 |
|------|------|
| `Compress-Archive` 上传失败 | 只用 `pack_kaggle_upload.py` |
| pip dask-cuda/cuml 警告 | 可忽略 |
| `Folder image_size` | 更新 `ivp_code.zip` |
| `Unknown device '0'` | 更新 `ad_roi.py`；`--eval-only` |
| `pseudo_fp_rate` ≈ 0.68 | RGB 推理 + 阈值网格；见 journal |
| Output 打不开 | Cell 4 打 zip + Save Version → Output 下载 |

全文：[`2026-06-08-station-a-l2-patchcore-pitfalls.md`](../journal/2026-06-08-station-a-l2-patchcore-pitfalls.md)

---

## 12. L1.4 回本机验收（fine-tune 后）

解压 `station_a_finetune_output.zip` 或 `station_a_finetune_ab.zip` 后：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 勿直接覆盖产线 best.pt；先放到 sidecar 再验收
New-Item -ItemType Directory -Force checkpoints\station_a\ab | Out-Null
Copy-Item -Force .\best_8n.pt checkpoints\station_a\ab\best_8n_finetune_v2.pt
Copy-Item -Force .\best_11n.pt checkpoints\station_a\ab\best_11n_finetune_v2.pt

# T1 主验收：dedupe + per-class conf（与当前产线 config 一致）
python station_a_defect\scripts\analyze_hard_cases.py --compare --top-k 20 `
  --weights checkpoints\station_a\ab\best_8n_finetune_v2.pt `
  --output-name hard_cases_8n_finetune

python station_a_defect\scripts\analyze_hard_cases.py --compare --top-k 20 `
  --weights checkpoints\station_a\ab\best_11n_finetune_v2.pt `
  --output-name hard_cases_11n_finetune

# 读 compare 摘要（per_class 行即产线等价路径）
(Get-Content results\station_a\hard_cases_8n_finetune_compare.json | ConvertFrom-Json).per_class
(Get-Content results\station_a\hard_cases_11n_finetune_compare.json | ConvertFrom-Json).per_class

python station_a_defect\scripts\export_onnx.py --weights checkpoints\station_a\ab\best_11n_finetune_v2.pt
python deploy\benchmark.py --model checkpoints\station_a\best.onnx
```

**采纳前对照**（你当前 T0 基线，per-class + dedupe）：FP=174、FN=186、`passed_fn=True`。

**L1 总验收**（相对 L0 基线 FP=197、FN=172）：FP ↓≥25%（≤148）；FN 恶化 ≤10%（≤189）；ONNX mean ms ≤ Phase1×1.2。  
**11n 额外**：ONNX ms ≤ 9.5×1.2；否则保留 8n。

**2026-06-07**：fine-tune 未达标；产线最优仍为 Phase 1 + 去重（FP≈187）。记录见 [`docs/journal/2026-06-07-station-a-l1-finetune-pitfalls.md`](../journal/2026-06-07-station-a-l1-finetune-pitfalls.md)。

---

## 13. 相关文档

- **魔搭 T1 一键（国内备选）**：[`STATION_A_T1_MODELSCOPE.md`](STATION_A_T1_MODELSCOPE.md)
- L2 踩坑 journal：[`2026-06-08-station-a-l2-patchcore-pitfalls.md`](../journal/2026-06-08-station-a-l2-patchcore-pitfalls.md)
- V2-Lite L2 路线图：[`PLATFORM_V2_LITE_ROADMAP.md`](../planning/PLATFORM_V2_LITE_ROADMAP.md) §L2
- AutoDL 主路径（付费、更快）：[`STATION_A_NEU_DET_CLOUD.md`](STATION_A_NEU_DET_CLOUD.md)
- Roboflow（仅当数据不在本机时）：[`STATION_A_NEU_DET_ROBOFLOW.md`](STATION_A_NEU_DET_ROBOFLOW.md) §7B
