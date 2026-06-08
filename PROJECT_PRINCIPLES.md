# 项目协作原则

> 与 `LLM-Train` 隔离；工程习惯对齐：先决策、config 驱动、本机校验 + 线上长跑。

---

## 1. 最终目标

建成 **可复用、可扩展到真实产线** 的工业视觉软件基线（详见 [`PROJECT_VISION.md`](PROJECT_VISION.md)）：

- **业务**：冲压件（及同类零件）表面质检 — 缺陷、尺寸、定位、OCR、段差/跟踪，输出 OK/NG 与检验记录
- **技术栈**：YOLO + OpenCV + OCR + 3D/跟踪 + LangChain Copilot + 编排与部署
- **工程**：数据→训练→评估→ONNX→假产线→队列节拍→运维文档，指标 JSON + journal 可溯源
- **演进**：当前 NEU/合成验证架构；扩展真机标定、换型、MES 时少改模块边界

核心能力维度：机器学习指标与难例迭代、传统+深度视觉、推理加速与多线程、配置化可复现。

---

## 2. 本机 vs 线上分工（已拍板）

| 操作 | 在哪里做 |
|------|----------|
| 代码开发、单元校验、`verify_*.py` | **本机** `.venv` |
| 小批量试跑（≤5 epoch、单张推理） | 本机 GPU（可选） |
| YOLO 完整训练、DDP 分布式、大模型下载 | **线上** AutoDL / Kaggle / 魔搭 |
| Copilot Lite（BM25 + 小向量） | 本机 |
| Copilot Full（BGE + API / 本地 7B） | 按 OPERATIONS 拍板 |

**原则：代码不缩水。** 分布式训练脚本、完整 config、导出流程都在仓库里；跑不动的步骤给**可复制命令**，由你在线上执行。

---

## 3. 用户执行、AI 只给指令（不代跑）

**原则**：AI 负责改代码/修脚本错误 + 给出**可复制、可执行**的 PowerShell 命令；**不由 AI 在终端代跑**（耗时、浪费 token）。你执行后贴验收数字或报错摘要即可。

### 3.1 一律由你执行

| 类别 | 示例 |
|------|------|
| 环境与安装 | `pip install` 全量、重装 PyTorch |
| 数据与权重 | GB 级下载、Kaggle 拉回 `best.pt` |
| 训练 | >5 epoch、DDP、AD/VLM 长训 |
| **本机评估脚本** | `analyze_hard_cases.py`、`threshold_sweep.py`、`benchmark.py`、`run_pipeline.py` |
| **Kaggle 打包上传** | `pack_kaggle_upload.py`；Notebook Cell 以 `docs/training/STATION_A_NEU_DET_KAGGLE.md` 为准 |
| 大模型 | bge / Qwen 下载、大批量 Copilot API |
| 构建 | Docker、TensorRT 编译 |

### 3.2 AI 仍会做

- 修复脚本 bug（如缺默认参数、import 错误）
- 编写/接入新模块（`ivp/cave/` 等）
- 解读你贴的 FP/FN/mAP/ms 或报错末若干行

---

## 4. 协作节奏

```mermaid
flowchart LR
    A[读 ARCHITECTURE + ALGORITHM_DECISION] --> B[拍板选型]
    B --> C[本机 verify 通过]
    C --> D[线上训练 / 你执行]
    D --> E[指标回填 + 文档更新]
```

- 重大选型变更先更新 `ALGORITHM_DECISION.md`
- **工位 A 检测/后处理/换权重**：必须先读 [`docs/planning/STATION_A_V2_OPTIMAL_PATH.md`](docs/planning/STATION_A_V2_OPTIMAL_PATH.md) 与 [`docs/operations/STATION_A_WORK_RULES.md`](docs/operations/STATION_A_WORK_RULES.md)（WPJO、experiment_card、禁止清单）
- Git：仅你要求时提交；小粒度、中文 message

---

## 5. 环境

| 项 | 要求 |
|----|------|
| Python | **3.12.10** |
| 本机 CUDA | 12.x → `requirements-cuda.txt`（cu121 轮） |
| 工作目录 | `D:\repo\industrial-vision-platform` |

---

## 6. 阶段验收（见 ROADMAP.md）

每个工位必须能独立回答：

1. 数据从哪来、怎么标注、怎么划分？
2. 模型为什么选它、损失/指标是什么？
3. 调参改动了什么、指标变化多少？
4. 怎么部署推理、延迟多少？
---

## 7. Python 脚本与模块注释

**凡新建或实质改动的 `.py` 文件**（含 `scripts/`、`ivp/`、`orchestrator/`、`deploy/`），模块顶部 docstring 须与 [`station_a_defect/scripts/analyze_hard_cases.py`](station_a_defect/scripts/analyze_hard_cases.py) 同风格，便于本人与 AI 快速理解用途。

### 7.1 必备段落（按顺序）

| 段落 | 内容 |
|------|------|
| **标题** | 一行：本文件做什么（可含里程碑如 L1.1） |
| **干什么** | 2–4 行：场景、输入输出、与 config/产线的关系 |
| **通俗类比** | 用日常比喻说明核心概念（如「批改试卷」「灵敏度旋钮」） |
| **大概逻辑** | 编号步骤 1–5 条：主流程，不写实现细节 |
| **产出 / 调用方** | 脚本写产出路径；库模块写「谁 import 它」 |

可执行脚本加 `#!/usr/bin/env python3`；纯库模块可省略。

### 7.2 维护时机

- **新建** Python 文件：写代码同时写齐 docstring，不要事后补一句英文摘要。
- **改动** Python 文件：若行为、CLI、产出路径变了，**同步改** docstring 对应段落（尤其「干什么」「大概逻辑」「产出」）。
- 函数/类内部：仅对非显而易见的业务逻辑加短注释；避免复述代码。

### 7.3 参考样例

- 评估脚本：`station_a_defect/scripts/analyze_hard_cases.py`、`threshold_sweep.py`
- 库模块：`ivp/cave/postprocess.py`、`ivp/inference_backend.py`
- 编排：`orchestrator/production_runners.py`

AI 协作时默认遵守本节；细则亦见本地 `.cursor/rules/`（不入 Git）。
