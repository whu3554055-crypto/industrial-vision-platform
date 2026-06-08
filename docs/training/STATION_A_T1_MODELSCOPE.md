# 工位 A：T1 fine-tune + yolo11n A/B（魔搭 ModelScope 一键）

> **里程碑**：V2-Lite T1-1（8n fine-tune 50ep）+ T1-2（yolo11n A/B）  
> **平台**：[魔搭 ModelScope](https://modelscope.cn) GPU Notebook（国内网络友好，免费额度视活动）  
> **自动化**：`pack_modelscope_upload.py` → 上传 → `bootstrap_modelscope_t1.sh` 一条命令训完  
> **备选**：本机有 NVIDIA GPU 时，命令与魔搭相同（见 §5）

与 Kaggle 手册的关系：训练逻辑同 [`STATION_A_NEU_DET_KAGGLE.md`](STATION_A_NEU_DET_KAGGLE.md) §10；魔搭**无需**分三个 Dataset、无需 Notebook Cell 粘贴。

---

## 0. 总流程

```mermaid
flowchart LR
    A[本机 pack_modelscope_upload] --> B[上传 ivp_t1_modelscope.zip]
    B --> C[魔搭解压 + bootstrap 一条命令]
    C --> D[下载 modelscope_t1_output.zip]
    D --> E[本机 eval_t1_finetune_ab 验收]
```

| 阶段 | 在哪里 | 预计耗时 |
|------|--------|----------|
| 打包 | **本机** | 2–5 分钟 |
| 上传 zip | **魔搭** | 5–15 分钟（视网速） |
| 双路 50ep 训练 | **魔搭 GPU** | 2–5 小时（T4/16G 级） |
| 回本机验收 | **本机** | 10–20 分钟 |

---

## 1. 本机：打包（仅 1 条命令）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 前置：Phase 1 权重 + 全量 NEU 数据
Test-Path checkpoints\station_a\best.pt
Test-Path data\processed\neu_det\data.yaml

python station_a_defect\scripts\pack_modelscope_upload.py
```

产出：**`ivp_t1_modelscope.zip`**（约 150–250MB，含代码 + `neu_det` + `best.pt`）。

> **必做**：每次改脚本后重新打包再上传；zip 内 `data.yaml` 的 `path` 已改为 `.`（跨平台），魔搭启动时 `sync_data_yaml_path.py` 会再写成绝对路径。

> 勿用 Windows `Compress-Archive`（路径反斜杠会导致 Linux 解压异常）。

---

## 2. 魔搭：创建 GPU Notebook

1. 登录 https://modelscope.cn → **我的Notebook** → **创建 Notebook**
2. **镜像**：选带 **PyTorch + CUDA** 的 GPU 环境（Python 3.10+）
3. **GPU**：选可用免费/付费 GPU 实例（建议 ≥16GB 显存）
4. 进入 Notebook **终端**（Terminal）

### 2.1 上传并解压（终端执行）

魔搭工作目录多为 `/mnt/workspace`，以下按此编写（若你的根目录不同，改 `IVP_ROOT` 即可）。

```bash
# 在魔搭 Jupyter 左侧上传 ivp_t1_modelscope.zip 到 /mnt/workspace/ 后：
cd /mnt/workspace
unzip -q ivp_t1_modelscope.zip -d industrial-vision-platform
cd industrial-vision-platform
export IVP_ROOT=/mnt/workspace/industrial-vision-platform
export DATA_ROOT=/mnt/workspace/industrial-vision-platform/data/processed/neu_det
ls -la checkpoints/station_a/best.pt data/processed/neu_det/data.yaml
```

**成功标志**：`best.pt` 与 `data.yaml` 均存在；`images/train` 约 1259 张。

---

## 3. 魔搭：一条命令训完（8n + 11n）

```bash
cd /mnt/workspace/industrial-vision-platform
export IVP_ROOT=/mnt/workspace/industrial-vision-platform
export DATA_ROOT=/mnt/workspace/industrial-vision-platform/data/processed/neu_det

# 推荐：Python 入口（不受 Windows CRLF 影响）
python station_a_defect/scripts/bootstrap_modelscope_t1.py
```

> **若坚持用 bash 报 `$'\r': 未找到命令`**：zip 在 Windows 打出时 `.sh` 可能是 CRLF。  
> 临时修复：`sed -i 's/\r$//' station_a_defect/scripts/bootstrap_modelscope_t1.sh`  
> 或直接用上面的 `python bootstrap_modelscope_t1.py`（无需改换行）。

脚本自动完成：

1. 检测 CUDA
2. `pip install ultralytics PyYAML opencv-python-headless`
3. `verify_dataset.py`
4. `run_t1_finetune_ab.py --pack`（8n `--finetune` → 11n `--weights yolo11n.pt`，**不覆盖**产线 `best.pt`）
5. 生成 **`modelscope_t1_output.zip`**

### 3.1 pip 报 dependency conflicts（红字 ERROR）？

魔搭 DSW **预装** tensorflow、spacy、lmdeploy 等，与 `pip install ultralytics` 全量解析时常出现 **numpy/protobuf 版本冲突** 红字。

| 现象 | 是否阻断训练 |
|------|-------------|
| 末尾 `ERROR: pip's dependency resolver...` | **通常不阻断**（平台已有 torch） |
| `from ultralytics import YOLO` 成功 | 可直接继续训练 |

训前自检：

```bash
python -c "import torch; from ultralytics import YOLO; print('CUDA', torch.cuda.is_available(), 'YOLO OK')"
```

`bootstrap_modelscope_t1.py` 已改为：能 import 则跳过 ultralytics pip；否则 `--no-deps` 只装 ultralytics 本体，避免牵动整环境。

### 3.2 可选参数

| 场景 | 命令 |
|------|------|
| OOM 显存不足 | `BATCH_SIZE=8 python station_a_defect/scripts/bootstrap_modelscope_t1.py` |
| 先验链路（smoke） | `python station_a_defect/scripts/bootstrap_modelscope_t1.py --smoke` |
| 只重跑 11n | `python station_a_defect/scripts/run_t1_finetune_ab.py --skip-8n --pack` |
| 只重跑 8n | `python station_a_defect/scripts/run_t1_finetune_ab.py --skip-11n --pack` |

### 3.3 训练日志期望

| 路 | 命令等价 | run 名 |
|----|----------|--------|
| 8n | `train.py --finetune` | `neu_det_finetune_v2`，50 epoch（或 EarlyStop） |
| 11n | `train.py --weights yolo11n.pt --name neu_det_finetune_11n_v2` | 同左 |

**踩坑**：

- 11n **不能**用 8n 的 `best.pt` 做起点（架构不同）
- `train.py` 会把当轮 best 拷到 `checkpoints/station_a/best.pt`；编排脚本会自动 **备份并恢复** Phase 1 权重
- EarlyStopping @ epoch 1 → val 无增益，见 [`journal/2026-06-07-station-a-l1-finetune-pitfalls.md`](../journal/2026-06-07-station-a-l1-finetune-pitfalls.md)

---

## 4. 下载回本机 + 自动验收

### 4.1 下载

在魔搭 Notebook 文件浏览器中下载：

```
/mnt/workspace/industrial-vision-platform/modelscope_t1_output.zip
```

放到本机仓库根目录，或任意路径。

### 4.2 本机一条命令验收

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 解压 zip 到 ab/ 并跑 8n/11n 各一轮 --compare
python station_a_defect\scripts\eval_t1_finetune_ab.py --zip .\modelscope_t1_output.zip

# 手动读摘要（可选）
(Get-Content results\station_a\hard_cases_8n_finetune_compare.json | ConvertFrom-Json).per_class
(Get-Content results\station_a\hard_cases_11n_finetune_compare.json | ConvertFrom-Json).per_class
```

若已手动解压到 `checkpoints\station_a\ab\`，可省略 `--zip`：

```powershell
python station_a_defect\scripts\eval_t1_finetune_ab.py
```

### 4.3 采纳对照（当前 T0 定版）

| 参照 | per-class FP | per-class FN |
|------|-------------|-------------|
| **T0 产线定版** | 174 | 186 |
| L0 原始 | 197 | 172 |

**采纳条件**：per_class 行 FP/FN 优于 T0，且 `passed_fn=True`；11n 另需 ONNX ms ≤ 9.5×1.2。

```powershell
python station_a_defect\scripts\export_onnx.py --weights checkpoints\station_a\ab\best_11n_finetune_v2.pt `
  --output checkpoints\station_a\ab\best_11n_finetune_v2.onnx
python deploy\benchmark.py --model checkpoints\station_a\ab\best_11n_finetune_v2.onnx
```

**勿直接覆盖** `checkpoints\station_a\best.pt`，确认采纳后再手动替换。

---

## 5. 本机 GPU 直连（与魔搭相同脚本）

有 NVIDIA GPU 时无需上传，在本机仓库根执行：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

python station_a_defect\scripts\run_t1_finetune_ab.py --pack

python station_a_defect\scripts\eval_t1_finetune_ab.py
```

OOM：`python station_a_defect\scripts\run_t1_finetune_ab.py --pack --batch-size 8`

---

## 6. 脚本索引

| 脚本 | 运行位置 | 作用 |
|------|----------|------|
| `pack_modelscope_upload.py` | **本机** | 打 `ivp_t1_modelscope.zip` |
| `bootstrap_modelscope_t1.py` | **魔搭** | **推荐** 依赖 + 校验 + 双路训练 + pack |
| `bootstrap_modelscope_t1.sh` | 魔搭 | 薄封装，内部转调 `.py` |
| `sync_data_yaml_path.py` | 魔搭/本机 | 修正 `data.yaml` path（Windows→Linux） |
| `run_t1_finetune_ab.py` | 魔搭/本机 | 双路训练编排（可单独调参） |
| `eval_t1_finetune_ab.py` | **本机** | 解压 + `--compare` 验收 |

---

## 7. 检查清单

**本机（训前）**

- [ ] `verify_dataset.py` PASSED
- [ ] `pack_modelscope_upload.py` 产出 `ivp_t1_modelscope.zip`
- [ ] zip 已上传到魔搭 `/mnt/workspace/`

**魔搭（训中）**

- [ ] `bootstrap_modelscope_t1.py` 无报错结束
- [ ] 存在 `checkpoints/station_a/ab/best_8n_finetune_v2.pt`
- [ ] 存在 `checkpoints/station_a/ab/best_11n_finetune_v2.pt`
- [ ] 已下载 `modelscope_t1_output.zip`

**本机（训后）**

- [ ] `eval_t1_finetune_ab.py` 完成
- [ ] 两路 `*_compare.json` 的 per_class FN/FP 已记录
- [ ] 11n 已跑 `benchmark.py`（若考虑采纳 11n）

---

## 8. 相关文档

| 文档 | 关系 |
|------|------|
| [`STATION_A_NEU_DET_KAGGLE.md`](STATION_A_NEU_DET_KAGGLE.md) | Kaggle 版 T1（Cell 粘贴） |
| [`STATION_A_NEU_DET_CLOUD.md`](STATION_A_NEU_DET_CLOUD.md) | AutoDL 主平台 |
| [`STATION_A_T0_PER_CLASS_CONF.md`](STATION_A_T0_PER_CLASS_CONF.md) | 验收阈值与 per-class |
| [`journal/2026-06-07-station-a-l1-finetune-pitfalls.md`](../journal/2026-06-07-station-a-l1-finetune-pitfalls.md) | fine-tune 踩坑 |
