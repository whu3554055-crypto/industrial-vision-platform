# Industrial Vision Platform

> 端到端多工位工业视觉流水线（涵盖缺陷检测·尺寸测量·定位·光学字符识别（OCR）·三维检测），配备大语言模型（LLM）操作协作者（Copilot）、编排调度功能及 ONNX 部署方案——专为实际生产线打造。

面向工业自动化产线的 **多工位视觉检测 + LLM 运维 Copilot** 实战项目。通过一条完整产线（五个工位 + Copilot + 编排 + 部署）建成**可复用、可扩展到真实工业场景**的软件基线；当前在无真机条件下，用 NEU 公开集与合成工位数据完成端到端验收。

**能力 · 扩展 · 最终目标**（详细说明）：[`PROJECT_VISION.md`](PROJECT_VISION.md)

| | 摘要 |
|---|------|
| **最终目标** | 可交付的工业视觉平台：五工位检测 + 编排 + 部署 + Copilot 运维，能接入真机与 MES |
| **当前能力** | 训练/评估/ONNX 部署、假产线 OK/NG、队列混流、检验日报、RAG 运维（见验收清单） |
| **扩展方向** | 实拍标定、换型 fine-tune、TensorRT、光学选型、PLC/MES — 见 `PROJECT_VISION.md` §3 |

## 产线场景（默认）

**金属冲压件表面质检产线**（可替换为 PCB / 电池顶盖，架构不变）：

| 工位 | 目录 | 核心能力 |
|------|------|----------|
| A 缺陷检测 | `station_a_defect/` | YOLO、难例分析、阈值拍板、ONNX/OpenVINO |
| B 尺寸测量 | `station_b_measure/` | 标定、边缘测量、像素↔mm |
| C 定位引导 | `station_c_locate/` | 旋转模板匹配、手眼验证 |
| D OCR 校验 | `station_d_ocr/` | PaddleOCR、规则校验 |
| E 3D/跟踪 | `station_e_3d/` | 深度段差、BoT-SORT 跟踪 |
| Copilot | `copilot/` | RAG、Agent 工具、检验摘要 |
| 编排 | `orchestrator/` | 假产线 A→E、队列产线、检验日报 |
| 部署 | `deploy/` | 推理服务、延迟预算、多线程队列 |

## 项目状态（2026-06-07）

**✅ 学习目标已达成** — 详见 [`PROJECT_ACCEPTANCE.md`](PROJECT_ACCEPTANCE.md)

| 模块 | 要点 |
|------|------|
| 工位 A | Kaggle 100ep，mAP50≈0.63，ONNX GPU ~10ms |
| 工位 B–E | 合成/公开数据验收通过 |
| 假产线 | OK / NG 双剧本 + HTML 检验日报 |
| Phase 5 | 多件队列混流 + 延迟预算报告 |
| Copilot | RAG 自测 5/5，检验结果摘要 |

**演示一条龙**（命令含义、报告字段释义）：[`docs/DEMO_AND_REPORTING.md`](docs/DEMO_AND_REPORTING.md)

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python orchestrator\run_production_line.py --config orchestrator\production_line_ng.yaml
python orchestrator\run_queued_line.py
python copilot\scripts\summarize_production_run.py
python deploy\latency_report.py
```

## 文档索引

| 文档 | 用途 |
|------|------|
| [`PROJECT_VISION.md`](PROJECT_VISION.md) | **最终目标、当前能力、可扩展方向** |
| [`PROJECT_ACCEPTANCE.md`](PROJECT_ACCEPTANCE.md) | 总验收清单、能力对照、产出路径 |
| [`docs/DEMO_AND_REPORTING.md`](docs/DEMO_AND_REPORTING.md) | **演示命令、报告字段、backlog 扩展步骤** |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 系统架构与模块边界 |
| [`ALGORITHM_DECISION.md`](ALGORITHM_DECISION.md) | 算法选型 |
| [`PROJECT_PRINCIPLES.md`](PROJECT_PRINCIPLES.md) | 协作规则、本机 vs 线上分工 |
| [`OPERATIONS_GUIDE.md`](OPERATIONS_GUIDE.md) | 环境、训练、部署日常操作 |
| [`ROADMAP.md`](ROADMAP.md) | 学习路径与阶段验收 |
| [`docs/operations/CHANGEOVER.md`](docs/operations/CHANGEOVER.md) | 换型与 Kaggle 增量训练 |
| [`docs/training/STATION_A_NEU_DET_KAGGLE.md`](docs/training/STATION_A_NEU_DET_KAGGLE.md) | 工位 A Kaggle 训练（推荐） |
| [`docs/copilot/COPILOT_FULL.md`](docs/copilot/COPILOT_FULL.md) | Copilot Full 配置 |
| [`docs/journal/`](docs/journal/) | 踩坑与指标对比记录 |
| [`docs/optical/OPTICAL_DESIGN.md`](docs/optical/OPTICAL_DESIGN.md) | 光学选型（待扩展） |

## 快速开始（本机）

> 全量 pip、大数据下载、长训练见 [`OPERATIONS_GUIDE.md`](OPERATIONS_GUIDE.md)。

```powershell
cd D:\repo\industrial-vision-platform
powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1
.\.venv\Scripts\Activate.ps1
python scripts\verify_env.py
python orchestrator\run_pipeline.py
```

## 扩展到真实工业场景

演进路径与每项扩展的条件、步骤：[`PROJECT_VISION.md`](PROJECT_VISION.md) §3–§4 · [`docs/DEMO_AND_REPORTING.md`](docs/DEMO_AND_REPORTING.md) §4

| 方向 | 文档 |
|------|------|
| 愿景与能力总览 | [`PROJECT_VISION.md`](PROJECT_VISION.md) |
| 实拍标定、测量精度 | `docs/journal/2026-06-06-station-b-calibration-pitfalls.md` |
| 模型换型 / fine-tune | `docs/operations/CHANGEOVER.md` |
| 节拍与部署选型 | `deploy/latency_report.py`、`docs/journal/2026-06-07-latency-budget.md` |
| 光学与硬件选型 | `docs/optical/OPTICAL_DESIGN.md` |

## 默认数据集

| 工位 | 推荐数据集 | 说明 |
|------|------------|------|
| A | NEU-DET | 六类表面缺陷，已转 YOLO |
| B/C | Charuco 标定板 + 合成/实拍 | 合成标定已验收 |
| D | 合成标签 | PaddleOCR 2.x |
| E | 合成 depth + 跟踪样本 | BoT-SORT 验收 |

## 许可证

本项目采用 **[Apache License 2.0](LICENSE)**。

| | 说明 |
|---|---|
| **你可以** | fork、学习、修改；在个人或商业项目中复用代码（需保留版权与许可声明） |
| **相对 MIT 的额外保障** | 明确授予**专利使用权**；他人不得用你的项目名/商标做背书；修改过的文件需标注变更 |
| **作者保留** | 著作权与署名；代码按「现状」提供，不承担质量或适销担保 |

本项目定位为**研究与工业用途**，欢迎引用与 fork。二次发布或商用时请保留 [`LICENSE`](LICENSE) 全文及附录中的版权声明；若修改源码，请在相应文件中注明改动。
