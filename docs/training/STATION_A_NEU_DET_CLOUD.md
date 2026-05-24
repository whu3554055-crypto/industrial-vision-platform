# 工位 A：NEU-DET 真实数据 + 线上完整训练

> **默认平台：AutoDL**（国内稳定、按小时计费、支持 DDP 双卡）  
> **备选：Kaggle**（免费 T4，适合首次试跑 50–100 epoch）  
> **备选：Roboflow**（免费 Credits 可云端一键训练；**Public 计划不能下 `.pt`** → 见 [`STATION_A_NEU_DET_ROBOFLOW.md`](STATION_A_NEU_DET_ROBOFLOW.md)）  
> **本机职责**：下载/转换数据 → 上传 → 线上下载权重与指标回本机

---

## 0. 总流程一览

```mermaid
flowchart LR
    A[本机：下载 NEU 原始包] --> B[本机：prepare 转 YOLO]
    B --> C[本机：verify_dataset 通过]
    C --> D[上传代码+数据到 AutoDL]
    D --> E[线上：train.py 100 epoch]
    E --> F[下载 best.pt + metrics 回本机]
    F --> G[本机：infer / export ONNX / threshold_sweep]
```

| 阶段 | 在哪里 | 预计耗时 |
|------|--------|----------|
| 数据准备 | **本机** | 30–60 分钟 |
| 100 epoch 训练 | **AutoDL 4090** | 1–3 小时 |
| 权重回传 + 本机验证 | **本机** | 15 分钟 |

---

## 1. 本机：获取 NEU-DET 并转为 YOLO

### 1.1 下载原始数据

NEU-DET 为公开学术集（6 类表面缺陷，PASCAL VOC 标注）。任选一种来源：

| 来源 | 说明 |
|------|------|
| Kaggle Dataset | 搜索 `NEU Surface Defect Detection` 或 `NEU-DET` |
| 学术镜像 / 论文附录 | 搜索 `NEU surface defect detection dataset` |
| Roboflow Universe | 搜索 NEU defect（若已是 YOLO 格式可跳过 VOC 转换） |

**本机目标路径**（二选一）：

- **方式 A（推荐）**：压缩包放到  
  `D:\repo\industrial-vision-platform\data\raw\neu_det\neu_det.zip`
- **方式 B**：已解压的 VOC 目录放到  
  `D:\repo\industrial-vision-platform\data\raw\neu_det\extracted\`  
  （目录内应含 `*.xml` 与对应图片）

### 1.2 转换为 YOLO 格式

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 从 zip 或 extracted 转换
python station_a_defect\scripts\prepare_neu_det.py --skip-download

# 指定输出目录（默认已是 data\processed\neu_det）
# python station_a_defect\scripts\prepare_neu_det.py --output data\processed\neu_det --skip-download
```

**成功标志**：生成以下结构

```
data/processed/neu_det/
├── data.yaml
├── images/train/   val/   test/
└── labels/train/   val/   test/
```

### 1.3 本机校验（必须通过再上传）

```powershell
python station_a_defect\scripts\verify_dataset.py
```

应看到 `Dataset verification PASSED`，且 train 约 **1260** 张、val/test 各约 **270** 张（NEU-DET 全量大致比例；与合成 mini 的 60 张不同）。

### 1.4 打包上传用文件（你来执行）

在资源管理器或 PowerShell 中确认这两个目录存在且完整：

```
D:\repo\industrial-vision-platform\                 ← 整个项目（或 git clone）
D:\repo\industrial-vision-platform\data\processed\neu_det\   ← 数据集
```

**上传体积参考**：`neu_det` 约 100–200MB；整个项目（不含 `.venv`）约数 MB 代码 + 数据。

---

## 2. AutoDL 线上训练（**主平台，推荐**）

官网：https://www.autodl.com

### 2.1 创建实例

1. 登录 AutoDL → **控制台** → **租用实例**
2. 推荐配置：

| 项 | 推荐值 |
|----|--------|
| GPU | **RTX 4090**（24GB） |
| 镜像 | **PyTorch 2.1.0** / **2.2.0**，Python 3.10，CUDA 12.1 |
| 硬盘 | ≥ 50GB（默认通常够） |
| 计费 | 按量计费，约 **2–3 元/小时** |

3. 点击 **开机** → **JupyterLab** 或 **终端**

### 2.2 上传代码与数据

**方式 A — Git（有远程仓库时）**

```bash
cd /root
git clone <你的仓库地址> industrial-vision-platform
cd industrial-vision-platform
```

**方式 B — 本机压缩上传（无 Git 时）**

1. 本机打包（**不要包含 `.venv`**）：
   - 项目根目录 zip，或
   - 仅 zip `data/processed/neu_det` 若代码已在 AutoDL 克隆
2. AutoDL JupyterLab → 左侧 **Upload** → 传到 `/root/`
3. 终端解压：

```bash
cd /root
unzip industrial-vision-platform.zip -d industrial-vision-platform
# 或仅数据：
mkdir -p industrial-vision-platform/data/processed
unzip neu_det.zip -d industrial-vision-platform/data/processed/neu_det
```

**方式 C — AutoDL 网盘/数据集（二次训练时）**

若之前训过，可将 `data/processed/neu_det` 存为 AutoDL 数据集复用。

### 2.3 安装依赖

在 AutoDL **终端**执行：

```bash
cd /root/industrial-vision-platform

pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics numpy opencv-python PyYAML tqdm matplotlib pandas scikit-learn albumentations
```

> 线上不必装 PaddleOCR / open3d / langchain，工位 A 训练不需要。

### 2.4 训练前校验

```bash
cd /root/industrial-vision-platform
export IVP_ROOT=/root/industrial-vision-platform
export DATA_ROOT=/root/industrial-vision-platform/data/processed/neu_det

python station_a_defect/scripts/verify_dataset.py
```

必须 `PASSED` 后再训练。

### 2.5 开始完整训练（100 epoch）

```bash
cd /root/industrial-vision-platform/station_a_defect

python scripts/train.py --config config.yaml
# 默认 epochs=100, batch=16, yolov8n, 见 config.yaml
```

**可选：自定义 run 名称（便于多组调参对比）**

```bash
python scripts/train.py --config config.yaml --name neu_det_lr001_ep100
python scripts/train.py --config config.yaml --epochs 150 --batch-size 8 --name neu_det_bs8_ep150
```

**训练输出位置（AutoDL 上）**

| 路径 | 内容 |
|------|------|
| `results/station_a/neu_det_v1/weights/best.pt` | 最优权重 |
| `results/station_a/neu_det_v1/weights/last.pt` | 最后一轮 |
| `results/station_a/train_metrics.json` | 验证指标 JSON |
| `results/station_a/neu_det_v1/` | ultralytics 完整日志、曲线图 |

> `config.yaml` 里 `training.name` 默认为 `neu_det_v1`；改 `--name` 会覆盖子目录名。

### 2.6 DDP 双卡（可选，Phase 5）

租用 **2×4090** 实例时：

```bash
cd /root/industrial-vision-platform/station_a_defect
torchrun --nproc_per_node=2 scripts/train.py --config config.yaml --ddp --name neu_det_ddp
```

### 2.7 下载结果到本机

AutoDL JupyterLab 中选中以下文件 → **Download**：

```
results/station_a/neu_det_v1/weights/best.pt
results/station_a/train_metrics.json
results/station_a/neu_det_v1/results.csv          # 可选，每 epoch 曲线
results/station_a/neu_det_v1/confusion_matrix.png # 可选
```

**本机放置路径（固定约定）**

```powershell
# 在 PowerShell 中（下载后手动移动）
# 权重 → 
D:\repo\industrial-vision-platform\checkpoints\station_a\best.pt

# 指标 →
D:\repo\industrial-vision-platform\results\station_a\train_metrics.json
```

### 2.8 关机

AutoDL 控制台 → **关机** 停止计费（磁盘可保留，下次开机继续）。

---

## 3. 本机：训练后验证（权重回传后）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 1. 推理 smoke
python station_a_defect\scripts\infer.py `
  --weights checkpoints\station_a\best.pt `
  --source data\processed\neu_det\images\test

# 2. 阈值扫描（调参核心）
python station_a_defect\scripts\threshold_sweep.py `
  --weights checkpoints\station_a\best.pt

# 3. 导出 ONNX
python station_a_defect\scripts\export_onnx.py `
  --weights checkpoints\station_a\best.pt

# 4. 延迟 benchmark（需先导出 onnx）
python deploy\benchmark.py --model checkpoints\station_a\best.onnx
```

### 3.1 记录踩坑（ROADMAP 要求）

在 `docs/journal/` 新建笔记，记录：

- 最终 mAP50 / mAP50-95（来自 `train_metrics.json`）
- 最优 conf/iou（来自 `threshold_sweep.json`）
- 与 smoke_test（3 epoch 合成数据）的差异

---

## 4. Kaggle 免费 GPU（零预算完整 Phase 1）

适合：**预算为零且不缩水**（全量 NEU + 100 epoch + 本机 ONNX 验收）。

> **逐步操作（推荐）**：见专文 [`STATION_A_NEU_DET_KAGGLE.md`](STATION_A_NEU_DET_KAGGLE.md)（含 `data.yaml` path 修复、可复制 Notebook Cell）。

### 4.1 准备

1. https://www.kaggle.com → Settings → **Phone Verification** → 开启 **GPU**
2. 上传 Dataset：`neu_det`（本机 `data/processed/neu_det` 打 zip）
3. New Notebook → Add Data → 选你的 dataset + 可选代码 dataset

### 4.2 Notebook 示例

Settings → Accelerator → **GPU T4 x2**

```python
# Cell 1 — 安装
!pip install -q ultralytics

# Cell 2 — 路径（按你的 Dataset 挂载名调整）
import os, shutil
from pathlib import Path

WORK = Path("/kaggle/working/ivp")
if not WORK.exists():
    shutil.copytree("/kaggle/input/<你的代码dataset名>", WORK)
    # 或 git clone

DATA = Path("/kaggle/input/<你的neu-det-dataset名>")
shutil.copytree(DATA, WORK / "data/processed/neu_det")

os.environ["IVP_ROOT"] = str(WORK)
os.environ["DATA_ROOT"] = str(WORK / "data/processed/neu_det")
os.chdir(WORK)
!python station_a_defect/scripts/verify_dataset.py
```

```python
# Cell 3 — 训练（注意 9h session 限制）
os.chdir(WORK / "station_a_defect")
!python scripts/train.py --config config.yaml --epochs 100 --name kaggle_run1
```

```python
# Cell 4 — 打包输出
!zip -r /kaggle/working/station_a_output.zip results/station_a checkpoints
```

Output 页下载 `station_a_output.zip`，解压到本机对应目录。

### 4.3 Kaggle 限制

| 限制 | 应对 |
|------|------|
| 单次 ≤9 小时 | 减 epoch 或 `--resume` 续训 |
| T4 较慢 | 100 epoch 约 3–6 小时 |
| 无持久磁盘 | 每次重新上传 Dataset |

---

## 5. 平台选择建议

| 你的目标 | 选哪个 |
|----------|--------|
| **正式 Phase 1 完整训练 + 多组调参** | **AutoDL 4090** |
| **零预算 + 完整 Phase 1（100 epoch + best.pt）** | **Kaggle** → [`STATION_A_NEU_DET_KAGGLE.md`](STATION_A_NEU_DET_KAGGLE.md) |
| **零预算 + 一键云端训练（仅看 mAP/API）** | Roboflow Public → [`STATION_A_NEU_DET_ROBOFLOW.md`](STATION_A_NEU_DET_ROBOFLOW.md) §5 |
| **零预算 + 要本机 best.pt（Roboflow 管数据）** | Roboflow Export + Kaggle `train.py` → 同上文档 §7B |
| 双卡 DDP 实验 | AutoDL 2×4090 |
| 国内下载 HuggingFace 慢 | 魔搭 Notebook（命令同 AutoDL §2.3–2.5） |

---

## 6. 常见问题

| 现象 | 处理 |
|------|------|
| `verify_dataset` 在本机过、线上不过 | 检查 `DATA_ROOT` 与 `data.yaml` 内 `path` 是否为线上绝对路径 |
| `No labels found` | 确认 `labels/train` 与 `images/train` 文件名一一对应 |
| CUDA OOM | `--batch-size 8` 或改 `config.yaml` 中 `yolov8n` 已是最小；仍 OOM 则 `imgsz` 512 |
| 训练中断 | `python scripts/train.py --resume results/station_a/neu_det_v1/weights/last.pt` |
| 指标 JSON 为空 | 训练脚本跑完后检查 `results/station_a/train_metrics.json` 是否生成 |

---

## 7. 检查清单（可打印跟进）

**本机**

- [ ] NEU 原始包已放到 `data/raw/neu_det/`
- [ ] `prepare_neu_det.py --skip-download` 成功
- [ ] `verify_dataset.py` PASSED（全量 ~1800 张，非 synthetic 60 张）
- [ ] 已打包/推送代码与 `data/processed/neu_det`

**AutoDL**

- [ ] 4090 + PyTorch 2.x 实例已开机
- [ ] 代码与数据已在 `/root/industrial-vision-platform`
- [ ] 线上 `verify_dataset.py` PASSED
- [ ] `train.py` 100 epoch 完成
- [ ] 已下载 `best.pt` + `train_metrics.json` 到本机 `checkpoints/station_a/`

**本机后续**

- [ ] `infer.py` / `threshold_sweep.py` / `export_onnx.py` 已跑
- [ ] `docs/journal/` 已记录指标与调参结论
