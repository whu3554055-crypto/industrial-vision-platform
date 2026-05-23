# 工位 A：NEU-DET 零预算完整 Phase 1（Kaggle）

> **你的选择**：零预算 + **不缩水**（全量 NEU、100 epoch、`train.py`、本机 threshold_sweep / ONNX / journal）  
> **平台**：Kaggle 免费 GPU（T4，约 30h/周）  
> **前提**：本机 `verify_dataset.py` 已 PASSED（train ~1259 / val ~269 / test ~271）

与 `PROJECT_PRINCIPLES.md` 一致：**脚本与 config 不缩水**；训练在 Kaggle 跑，权重回本机走同一套 `infer` / `export` 流程。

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

### 1.1 打包数据集（必须用 Python，勿用 Compress-Archive）

Windows 的 `Compress-Archive` 会在 zip 内写入反斜杠 `\`，Kaggle 上传会报 **forbidden character `\`**。

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python station_a_defect\scripts\verify_dataset.py

python -c "
import zipfile
from pathlib import Path
src = Path('data/processed/neu_det')
out = Path('neu_det_kaggle.zip')
if out.exists(): out.unlink()
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in src.rglob('*'):
        if f.is_file():
            zf.write(f, f.relative_to(src).as_posix())
print('OK:', out.resolve(), 'entries use / not backslash')
"
```

`neu_det_kaggle.zip` 解压后应直接看到 `data.yaml`、`images/`、`labels/`（无外层多余目录）。

### 1.2 打包代码（同样用 Python zip）

```powershell
cd D:\repo\industrial-vision-platform

python -c "
import zipfile
from pathlib import Path
root = Path('.')
include_dirs = ['ivp', 'station_a_defect', 'scripts', 'deploy']
include_files = ['config.yaml', 'requirements.txt', 'requirements-local-full.txt']
skip = {'.venv', '.git', '__pycache__', 'data', 'checkpoints', 'results'}
out = Path('ivp_code.zip')
if out.exists(): out.unlink()
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
    for d in include_dirs:
        p = root / d
        if not p.exists(): continue
        for f in p.rglob('*'):
            if f.is_file() and not any(s in f.parts for s in skip):
                zf.write(f, f.as_posix())
    for name in include_files:
        f = root / name
        if f.exists():
            zf.write(f, f.as_posix())
print('OK:', out.resolve())
"
```

若有 `git archive -o ivp_code.zip HEAD` 也可用，但 **Windows 上仍建议用上面 Python 脚本**，避免路径分隔符问题。

---

## 2. Kaggle：上传 Dataset

1. 打开 https://www.kaggle.com → 登录
2. **Settings** → **Phone Verification**（GPU 必需）
3. **Create** → **New Dataset**：
   - 上传 `neu_det_kaggle.zip`，Dataset 标题/slug 如 **`neu-det-kaggle`**
   - 上传 `ivp_code.zip`，标题/slug 如 **`ivp-code`**
4. Notebook **Add Data** 添加上述两个 Dataset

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
- [ ] 已下载 `best.pt` + `train_metrics.json`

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

---

## 9. 相关文档

- AutoDL 主路径（付费、更快）：[`STATION_A_NEU_DET_CLOUD.md`](STATION_A_NEU_DET_CLOUD.md)
- Roboflow（仅当数据不在本机时）：[`STATION_A_NEU_DET_ROBOFLOW.md`](STATION_A_NEU_DET_ROBOFLOW.md) §7B
