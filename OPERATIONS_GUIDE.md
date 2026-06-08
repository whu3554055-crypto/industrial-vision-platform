# 环境与操作指南

> **项目入口**：[`README.md`](README.md) · 愿景 [`PROJECT_VISION.md`](PROJECT_VISION.md) · 验收 [`PROJECT_ACCEPTANCE.md`](PROJECT_ACCEPTANCE.md) · 演示 [`docs/DEMO_AND_REPORTING.md`](docs/DEMO_AND_REPORTING.md)  
> **分工**：本机 = 代码 + `verify_*` + 短推理；线上 = Kaggle 免费 GPU 训练（推荐）。

---

## 1. 本机 venv（Python 3.12.10）

### 一键搭建（你来执行）

```powershell
cd D:\repo\industrial-vision-platform
powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1
```

重建 venv：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1 -Recreate
```

### 装完后验证（你来执行）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python scripts\verify_env.py
python station_a_defect\scripts\verify_dataset.py
python station_b_measure\scripts\verify_calibration.py
python copilot\scripts\run_demo.py
```

### CUDA 修复（若 `torch.cuda.is_available()` 为 False）

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --force-reinstall
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

---

## 2. 数据集准备

> **工位 A 真实 NEU-DET 完整流程（含线上训练）** → 见专门文档：  
> **[`docs/training/STATION_A_NEU_DET_CLOUD.md`](docs/training/STATION_A_NEU_DET_CLOUD.md)**  
> 默认平台：**AutoDL RTX 4090**；备选：**Kaggle 免费 T4**。

### 工位 A — NEU-DET（本机数据准备摘要）

**来源**：东北大学表面缺陷数据集（公开学术集，工业缺陷经典 benchmark）

**你来执行**（约 100MB）：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python station_a_defect\scripts\prepare_neu_det.py --output data\processed\neu_det
```

脚本会：解压 → 转为 YOLO 格式 → 写入 `data/processed/neu_det/data.yaml`。

若下载失败，手动步骤：

1. 搜索 `NEU surface defect detection dataset` 获取官方压缩包
2. 放到 `data/raw/neu_det/` 
3. 再运行上述 `prepare_neu_det.py --skip-download`

### 工位 B — 标定（无硬件 / 实拍二选一）

**路线 A — 合成标定（无打印机/相机，推荐先跑通）**：

```powershell
python station_b_measure\scripts\generate_synthetic_calibration.py
python station_b_measure\scripts\measure.py --image data\raw\calibration_synth\synth_000.png
```

产出：`data/processed/calibration/camera_intrinsics.yaml`（含 `mm_per_pixel`）、`results/station_b/verify_metrics.json`  
踩坑记录：[`docs/journal/2026-06-06-station-b-calibration-pitfalls.md`](docs/journal/2026-06-06-station-b-calibration-pitfalls.md)

**路线 B — 实拍标定（可选，理解真实踩坑）**：

1. 打印 Charuco 板：`station_b_measure/assets/charuco_board.png`（须 **1:1** 打印，方格 30 mm）
2. 手机/工业相机拍 20+ 张（每张尽量 ≥18 角点）→ `data/raw/calibration/`
3. `python station_b_measure/scripts/calibrate.py --input data/raw/calibration`
4. 诊断：`python station_b_measure/scripts/diagnose_calibration.py --input data/raw/calibration`

### 工位 D — OCR 合成

```powershell
python station_d_ocr\scripts\generate_synthetic_labels.py --count 200 --output data\processed\ocr_synth
```

### 工位 E — 深度样本与跟踪

```powershell
python station_e_3d\scripts\prepare_depth_sample.py
python station_e_3d\scripts\measure_height.py
python station_e_3d\scripts\track.py   # BoT-SORT，默认 data/samples/track_seq
```

（depth 为合成样本；track 从 NEU test 复制 8 帧，需 `checkpoints/station_a/best.pt`）

---

## 3. 工位 A 训练（线上执行）

> **详细分步操作（平台选择、上传、命令、下载回本机、检查清单）** →  
> **[`docs/training/STATION_A_NEU_DET_CLOUD.md`](docs/training/STATION_A_NEU_DET_CLOUD.md)**

### 平台结论（直接照做）

| 场景 | 用哪个 |
|------|--------|
| **Phase 1 正式 100 epoch + 调参** | **AutoDL RTX 4090** |
| 零预算试跑 | Kaggle T4 |
| 双卡 DDP | AutoDL 2×4090 |

### 3.1 AutoDL 速查（完整版见专门文档）

**实例**：RTX 4090 24GB，CUDA 12.x，PyTorch 2.x 镜像  
**费用参考**：约 2–3 元/小时

**步骤**：

1. 创建实例，选「PyTorch 2.x + Python 3.10+」镜像
2. 上传代码（git clone 或 zip `industrial-vision-platform`）
3. 上传 `data/processed/neu_det/`（或实例内 wget 后跑 prepare）
4. 终端：

```bash
cd /root/industrial-vision-platform
pip install -r requirements-local-full.txt
pip install ultralytics

export DATA_ROOT=/root/industrial-vision-platform/data/processed/neu_det
cd station_a_defect
python scripts/verify_dataset.py
python scripts/train.py --config config.yaml
```

5. 下载 `runs/` 或 `results/station_a/` 到本机 `checkpoints/station_a/`

**DDP 双卡**（你来执行，需 2 GPU 实例）：

```bash
cd /root/industrial-vision-platform/station_a_defect
torchrun --nproc_per_node=2 scripts/train.py --config config.yaml --ddp
```

### 3.2 Kaggle（免费 GPU，约 30h/周）

1. 新建 Notebook，Settings → **GPU T4 x2**
2. Add Data：上传 `neu_det` 或使用你托管的 Dataset
3. Notebook 单元：

```python
!pip install -q ultralytics
import os
os.chdir("/kaggle/working/industrial-vision-platform")
# 若代码在 Dataset：复制到 working
!python station_a_defect/scripts/verify_dataset.py
!python station_a_defect/scripts/train.py --config config.yaml --epochs 100
```

4. Output → 下载 `results/station_a/` 与 `best.pt`

**注意**：Kaggle 单次 session ≤9h，100 epoch 可能需 **Save & Run All** 续跑或减 batch。

### 3.3 魔搭 ModelScope（备选，非默认）

> **工位 A 当前主路径**：[`STATION_A_V2_OPTIMAL_PATH.md`](docs/planning/STATION_A_V2_OPTIMAL_PATH.md)（WPJO + L4；T1 仅 Phase 3 可选）

**T1 魔搭手册（备选）**：[`docs/training/STATION_A_T1_MODELSCOPE.md`](docs/training/STATION_A_T1_MODELSCOPE.md)  
**本机 T1（Phase 3 可选）**：[`docs/training/STATION_A_T1_LOCAL.md`](docs/training/STATION_A_T1_LOCAL.md)

```powershell
# 本机：打单包 zip
python station_a_defect\scripts\pack_modelscope_upload.py
```

魔搭终端（解压后）：

```bash
export IVP_ROOT=/mnt/workspace/industrial-vision-platform
python station_a_defect/scripts/bootstrap_modelscope_t1.py
```

回本机：`eval_t1_finetune_ab.py --zip modelscope_t1_output.zip`

### 3.4 平台对比

| 平台 | GPU | DDP | 适合 |
|------|-----|-----|------|
| **AutoDL** | 4090/A100 按需 | ✅ | 完整 100–300 epoch、双卡 |
| **Kaggle** | T4 免费 | ⚠️ 有限 | 试跑、50–100 epoch |
| **魔搭 Notebook** | 视实例 | ⚠️ | 国内下载快 |
| **恒源云** | 同 AutoDL | ✅ | AutoDL 备选 |

---

## 4. 本机短训练（可选 smoke test）

```powershell
cd D:\repo\industrial-vision-platform\station_a_defect
python scripts\train.py --config config.yaml --epochs 3 --name smoke_test
```

仅验证 pipeline，**不以 3 epoch 指标论优劣**。

### 4.1 训练回本机后的评估（Phase 1.3）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python station_a_defect\scripts\threshold_sweep.py --weights checkpoints\station_a\best.pt
python station_a_defect\scripts\analyze_hard_cases.py --split test --top-k 20
```

产出：`results/station_a/threshold_sweep.json`、`hard_cases.json`、`hard_cases/*.jpg`  
踩坑记录：[`docs/journal/2026-06-06-station-a-hard-cases.md`](docs/journal/2026-06-06-station-a-hard-cases.md)

---

## 5. 导出与加速（本机可做）

```powershell
cd D:\repo\industrial-vision-platform\station_a_defect
python scripts\export_onnx.py --weights ..\..\checkpoints\station_a\best.pt
python ..\deploy\benchmark.py --model ..\..\checkpoints\station_a\best.onnx
```

日志应出现 `ONNX providers: ['CUDAExecutionProvider', ...]`，延迟参考（YOLOv8n @640，RTX 3060 Laptop）：**mean ~9.5 ms**（GPU）。若只有 `CPUExecutionProvider` 或 ~40 ms+，见 §8。

### 5.1 Windows：ONNX Runtime GPU（benchmark 用）

PyTorch 能跑 CUDA **不保证** ONNX GPU 可用。ORT 1.19+ 需要 **CUDA 12.x + cuDNN 9.x** 运行时 DLL。

**推荐安装（venv 内）**：

```powershell
pip uninstall -y onnxruntime onnxruntime-gpu
pip install "onnxruntime-gpu[cuda,cudnn]>=1.20.0"
pip install msvc-runtime
```

本机已装 **CUDA Toolkit 12.x**（如 12.3.1）通常**不必改版本**；关键是 venv 内 `nvidia-cublas-cu12`、`nvidia-cudnn-cu12` 等 pip 包，且 `deploy/benchmark.py` 会在创建 Session 前调用 `preload_dlls`（Windows 必需）。

踩坑记录：[`docs/journal/2026-06-06-onnxruntime-gpu-windows.md`](docs/journal/2026-06-06-onnxruntime-gpu-windows.md)

OpenVINO（CPU）：

```powershell
pip install openvino
python deploy\export_openvino.py --onnx checkpoints\station_a\best.onnx
python deploy\benchmark.py --model checkpoints\station_a\openvino\best.xml
```

产出：`checkpoints/station_a/openvino/best.xml` + `best.bin`

延迟预算报告（方向 D）：

```powershell
python deploy\latency_report.py
```

产出：`results/deploy/latency_budget.json`、`docs/journal/2026-06-07-latency-budget.md`

### 5.5 Phase 5 队列产线（多件并行 A 工位）

```powershell
python orchestrator\run_queued_line.py
```

配置：`orchestrator/queued_line_manifest.yaml`（OK/NG 混流）  
产出：`results/orchestrator/queued_line.json`

换型与增量训练：[`docs/operations/CHANGEOVER.md`](docs/operations/CHANGEOVER.md)

---

## 5.2 多工位 Orchestrator

并行跑五工位 verify + demo，并写入 `results/orchestrator/last_run.json`：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 默认 mode=all（verify + demo），配置见根 config.yaml orchestrator.mode
python orchestrator\run_pipeline.py

# 仅 smoke
python orchestrator\run_pipeline.py --mode verify

# 仅推理 demo（B 测量 / D OCR / E 段差）
python orchestrator\run_pipeline.py --mode demo
```

| mode | 内容 |
|------|------|
| `verify` | 数据集/标定 smoke、模板匹配、OCR 合成、depth 样本 |
| `demo` | B 合成标定 + measure、D infer_ocr（PaddleOCR 2.x）、E measure_height |
| `all` | 以上全部（默认） |

各工位验收指标 JSON：

| 工位 | 路径 |
|------|------|
| A | `results/station_a/train_metrics.json` |
| B | `results/station_b/verify_metrics.json` |
| D | `results/station_d/verify_metrics.json` |
| E | `results/station_e/verify_metrics.json` |
| 汇总 | `results/orchestrator/last_run.json` |

### 5.3 假产线串联 A→E + 检验日报（Phase 4）

单件工件依次过五工位，输出 JSON + HTML 日报：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 可选：生成无缺陷 OK 样例图（A 工位）
python orchestrator\prepare_ok_part.py

# 串联 A→B→C→D→E（综合 OK）
python orchestrator\run_production_line.py

# NG 演示（A 工位 NEU 缺陷图 → 综合 NG）
python orchestrator\run_production_line.py --config orchestrator\production_line_ng.yaml

# 仅重生成 HTML（已有 production_run.json 时）
python orchestrator\generate_report.py
```

| 产出 | 路径 |
|------|------|
| 串联结果 | `results/orchestrator/production_run.json` |
| HTML 日报 | `results/orchestrator/reports/inspection_*.html` |
| 工位配置 | `orchestrator/production_line.yaml` |

---

### 5.4 Copilot 检验摘要与 RAG 自测

```powershell
# 先跑假产线（若无 production_run.json）
python orchestrator\run_production_line.py

# 模板摘要（无需 API）
python copilot\scripts\summarize_production_run.py

# Full 模式自然语言摘要（需 DASHSCOPE_API_KEY）
python copilot\scripts\summarize_production_run.py --llm

# RAG Top-5 命中率自测（≥80% 为 PASS）
python copilot\scripts\rag_eval.py
```

| 产出 | 路径 |
|------|------|
| RAG 评估 | `results/copilot/rag_eval.json` |

---

## 6. Copilot

> **Full 模式详细说明（在哪执行、前置、API Key）** →  
> **[`docs/copilot/COPILOT_FULL.md`](docs/copilot/COPILOT_FULL.md)**

| 档位 | 在哪执行 | 命令 | 前置 |
|------|----------|------|------|
| **Lite** | 本机项目根 + venv | `python copilot\scripts\run_demo.py` | 步骤 1–3 已完成 ✅ |
| **Full RAG** | 同上 | 同上 + 改 `copilot/config.yaml` | + `pip install -r requirements-full.txt` + API Key |
| **Full Agent** | 同上 | `python copilot\scripts\run_agent.py` | 同上 + 建议有 `results/station_a/train_metrics.json` |

**执行目录（固定）**：

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
# Full 必须先设置 API Key，见 docs/copilot/COPILOT_FULL.md §2.3
python copilot\scripts\run_demo.py
python copilot\scripts\run_agent.py
```

Lite 无需 API Key。Full 需在项目根 `.env` 配置 `DASHSCOPE_API_KEY`；`run_demo.py` / `run_agent.py` 启动时会自动加载 `.env`（亦可用 PowerShell 手动 `Set-Item Env:...`）。

---

## 7. 目录与环境变量

| 变量 | 含义 |
|------|------|
| `DATA_ROOT` | 覆盖工位 A 数据集根 |
| `IVP_ROOT` | 项目根（默认自动检测） |
| `RUNS_DIR` | 训练输出 |
| `CHECKPOINT_DIR` | 本机存放线上下载的权重 |

---

## 8. 故障排查

| 现象 | 处理 |
|------|------|
| `ultralytics` 找不到数据 | 检查 `data/processed/neu_det/data.yaml` 路径 |
| PaddleOCR 首次很慢 | 模型会自动下载，需联网 |
| Open3D import 失败 | `pip install open3d` 单独装 |
| LangChain 版本冲突 | 使用 `requirements-local-full.txt` 锁定版本 |
| ONNX benchmark 报 `cublasLt64_12.dll` missing，仍出 ms 数字 | 装 `onnxruntime-gpu[cuda,cudnn]`；确认日志 `providers` 含 `CUDAExecutionProvider`（见 §5.1） |
