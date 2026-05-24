# Industrial Vision Platform

面向工业自动化产线的 **多工位视觉检测 + LLM 运维 Copilot** 实战项目。

目标不是面试话术，而是通过一条完整产线（五个工位 + Copilot 层）从新手练到**能独立交付工业视觉项目**的高级水平：数据、标注、训练、调参、评估、部署、运维全链路。

## 产线场景（默认）

**金属冲压件表面质检产线**（可替换为 PCB / 电池顶盖，架构不变）：

| 工位 | 目录 | 核心能力 |
|------|------|----------|
| A 缺陷检测 | `station_a_defect/` | YOLO 目标检测、难例挖掘、类别不平衡 |
| B 尺寸测量 | `station_b_measure/` | 相机标定、亚像素边缘、像素↔mm、CPK |
| C 定位引导 | `station_c_locate/` | 模板匹配、关键点、仿射/手眼标定 |
| D OCR 校验 | `station_d_ocr/` | 字符检测识别、规则校验 |
| E 3D/跟踪 | `station_e_3d/` | 深度/点云、平面度、多目标跟踪 |
| Copilot | `copilot/` | RAG、日志分析 Agent、报告生成 |
| 编排 | `orchestrator/` | 多工位调度、多线程 pipeline |
| 部署 | `deploy/` | ONNX/TensorRT 导出、推理服务 |

## 文档索引

| 文档 | 用途 |
|------|------|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 系统架构与模块边界 |
| [`ALGORITHM_DECISION.md`](ALGORITHM_DECISION.md) | 算法选型（拍板后再大改） |
| [`PROJECT_PRINCIPLES.md`](PROJECT_PRINCIPLES.md) | 协作规则、本机 vs 线上分工 |
| [`OPERATIONS_GUIDE.md`](OPERATIONS_GUIDE.md) | 环境搭建、数据集、线上训练索引 |
| [`docs/training/STATION_A_NEU_DET_CLOUD.md`](docs/training/STATION_A_NEU_DET_CLOUD.md) | **工位 A NEU-DET 本机准备 + AutoDL/Kaggle 完整训练** |
| [`docs/training/STATION_A_NEU_DET_KAGGLE.md`](docs/training/STATION_A_NEU_DET_KAGGLE.md) | **工位 A 零预算完整 Phase 1（Kaggle + train.py）** |
| [`docs/training/STATION_A_NEU_DET_ROBOFLOW.md`](docs/training/STATION_A_NEU_DET_ROBOFLOW.md) | **工位 A Roboflow 备选（数据不在本机时）** |
| [`docs/copilot/COPILOT_FULL.md`](docs/copilot/COPILOT_FULL.md) | **Copilot Full 前置与脚本执行位置** |
| [`ROADMAP.md`](ROADMAP.md) | 学习路径与阶段验收 |
| [`docs/optical/OPTICAL_DESIGN.md`](docs/optical/OPTICAL_DESIGN.md) | 相机/镜头/光源选型 |

## 快速开始（本机）

> **高成本操作**（全量 pip、大数据集下载、长训练）见 [`OPERATIONS_GUIDE.md`](OPERATIONS_GUIDE.md)，由你本地手动执行。

```powershell
cd D:\repo\industrial-vision-platform
powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1
.\.venv\Scripts\Activate.ps1
python scripts\verify_env.py
python station_a_defect\scripts\verify_dataset.py
python station_b_measure\scripts\verify_calibration.py
```

## 当前进度与下一步

- ✅ 本机环境 + smoke（步骤 1–3）
- ▶ **当前：NEU-DET 下载** → [`docs/training/STATION_A_NEU_DET_CLOUD.md`](docs/training/STATION_A_NEU_DET_CLOUD.md) §1
- ⏳ AutoDL 100 epoch 训练 → 同上文档 §2–3
- ⏳ Copilot Full → [`docs/copilot/COPILOT_FULL.md`](docs/copilot/COPILOT_FULL.md)

本项目与 `D:\repo\LLM-Train` **完全隔离**。仅继承工程习惯（config 驱动、先决策后编码、OPERATIONS 分工），不共享代码目录。

## 默认数据集

| 工位 | 推荐数据集 | 说明 |
|------|------------|------|
| A | NEU-DET / Roboflow 工业缺陷 | 六类表面缺陷 |
| B/C | 自建 Charuco 标定板 + 标准件照片 | 见 OPERATIONS_GUIDE |
| D | 合成标签 + ICDAR 子集 | 可先 synthetic |
| E | NYU Depth V2 / 公开 depth 样本 | 仿真 3D 工位 |

## 许可证

Private learning project.
