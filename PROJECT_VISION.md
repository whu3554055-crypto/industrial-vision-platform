# 项目愿景：能力、扩展与最终目标

> **入口**：[`README.md`](README.md) · **验收现状**：[`PROJECT_ACCEPTANCE.md`](PROJECT_ACCEPTANCE.md) · **扩展步骤**：[`docs/DEMO_AND_REPORTING.md`](docs/DEMO_AND_REPORTING.md) §4

---

## 1. 最终目标

本仓库要建成一套 **可复用、可扩展的工业视觉软件基线**，服务于真实产线上的「检测 + 测量 + 识别 + 运维」闭环，而不是一次性 Demo。

| 层级 | 目标 |
|------|------|
| **业务** | 金属冲压件（及同类零件）表面质检：缺陷检出、尺寸/定位、批号 OCR、段差/跟踪，输出 **OK/NG + 可追溯检验记录** |
| **技术** | 深度学习（YOLO）+ 传统视觉（OpenCV）+ OCR + 3D/跟踪 + **LLM Copilot**（SOP 问答、检验摘要、指标查询）统一在同一仓库 |
| **工程** | Config 驱动、指标 JSON、踩坑 journal、本机校验 + 云端训练分工明确，**换型/增量训有文档闭环** |
| **演进** | 当前用 NEU + 合成数据验证架构；接入 **真机相机、标定板、PLC/MES** 时，工位与编排层尽量不改，只替换数据源与部署环境 |

**一句话**：从「能跑通的五工位假产线」演进到「能在现场交付、运维、换型的工业视觉平台」。

---

## 2. 当前已具备的能力

以下能力已在仓库内 **实现并验收**（证据见 `results/` 与各 `verify_*` 脚本）。

### 2.1 算法与数据

| 能力 | 说明 | 关键路径 |
|------|------|----------|
| 缺陷检测训练 | NEU → YOLO，Kaggle 100 epoch | `station_a_defect/`，`train_metrics.json` |
| 评估与迭代 | 阈值扫描、难例 Top20、自动归因 | `analyze_hard_cases.py`，`review_hard_cases.py` |
| 测量标定 | 合成 Charuco，RMS 0.22px | `station_b_measure/` |
| 定位 | 旋转金字塔模板匹配、手眼矩阵 | `station_c_locate/` |
| OCR | PaddleOCR 2.x + 规则校验 | `station_d_ocr/` |
| 3D / 跟踪 | 深度段差、BoT-SORT | `station_e_3d/` |

### 2.2 部署与性能

| 能力 | 说明 | 关键路径 |
|------|------|----------|
| 多后端推理 | PyTorch / ONNX GPU / OpenVINO CPU | `ivp/inference_backend.py` |
| 推理服务 | FastAPI 上传检测 | `deploy/inference_server.py` |
| 延迟预算 | 单帧 ~10ms GPU，预算报告 | `deploy/latency_report.py` |
| 多线程队列 | 模拟采集 + 多 worker 并行 A 工位 | `orchestrator/run_queued_line.py` |

### 2.3 产线编排与运维

| 能力 | 说明 | 关键路径 |
|------|------|----------|
| 多工位 smoke | 五工位 verify + demo 调度 | `orchestrator/run_pipeline.py` |
| 假产线 | 单件 A→E 顺序，OK/NG 双剧本 | `run_production_line.py`，`production_line_ng.yaml` |
| 检验日报 | HTML 自动生成 | `orchestrator/generate_report.py` |
| Copilot | RAG SOP、检验摘要、Agent 读指标 | `copilot/` |
| 换型文档 | 增量训练与验收步骤 | `docs/operations/CHANGEOVER.md` |

### 2.4 工程规范

- 统一配置：根 `config.yaml` + 各工位 `config.yaml`
- 指标落盘：`ivp/metrics_io.py` → `results/<模块>/*.json`
- 踩坑记录：`docs/journal/`（ONNX GPU、标定、PaddleOCR 等）

---

## 3. 可扩展方向

扩展时 **优先换数据与硬件接入，少改架构**。详细步骤见 [`docs/DEMO_AND_REPORTING.md` §4](docs/DEMO_AND_REPORTING.md#4-backlog-详解真实工业场景扩展)。

### 3.1 接入真实产线硬件

| 扩展项 | 用途 | 条件 | 文档 |
|--------|------|------|------|
| 工业相机 + 光源 | 替代合成图，真实成像 | 相机 SDK、触发方式 | `OPTICAL_DESIGN.md` |
| 实拍 Charuco 标定 | B 工位 mm 级可信测量 | 全板打印、固定安装 | journal B 标定踩坑 |
| PLC / 触发 | 与节拍同步采图 | 现场总线或 IO 卡 | 待增 `deploy/` 采集模块 |

### 3.2 模型与精度

| 扩展项 | 用途 | 条件 | 文档 |
|--------|------|------|------|
| Kaggle fine-tune | 降过杀、新缺陷类 | `best.pt` + 标注 | `CHANGEOVER.md` |
| 增类换型 | 新产品导入 | 新类样本 ≥50 张/类 | `CHANGEOVER.md`，`vision_sop.md` |
| TensorRT | 进一步压低延迟 | NVIDIA 工控机 | DEMO §4.4 |

### 3.3 系统与交付

| 扩展项 | 用途 | 条件 | 文档 |
|--------|------|------|------|
| 检验 PDF | MES/客户归档 | HTML 模板已有 | DEMO §4.3 |
| MES 对接 | 上传 `production_run.json` | 客户接口规范 | 待增 adapter |
| DDP 多卡训练 | 大数据集加速 | 2×GPU 云主机 | `train.py --ddp` |
| 光学选型表 | 方案设计阶段 | FOV/精度需求 | `OPTICAL_DESIGN.md` |

### 3.4 场景迁移（架构不变）

同一套 **五工位 + orchestrator + copilot + deploy** 可替换为：

- PCB 外观检（A 缺陷类重标，B/C 尺寸孔位）
- 电池顶盖检（D OCR 批号规则、E 段差）

做法：更新各工位 `config.yaml`、`data.yaml`、Copilot `knowledge/`，编排与部署层复用。

---

## 4. 演进路径（建议顺序）

```
当前基线（公开集 + 合成 + 假产线）✅
        ↓
┌───────────────────────────────────────────────────┐
│  Platform V2-Lite（默认，feature/platform-v2-tva）     │
│  去重 + fine-tune/yolo11n A/B + PatchCore + Policy   │
│  详见 docs/planning/PLATFORM_V2_LITE_ROADMAP.md     │
└───────────────────────────────────────────────────┘
        ↓
IVP-CAVE 完整版（L6+：双 AD + VLM + 记忆库，PLATFORM_PHASE_II_CAVE.md）
        ↓
真机标定 + 现场采图（B/C 精度可信）
        ↓
换型 / ok_bank 更新（L1 fine-tune 已并入 V2-Lite）
        ↓
部署固化（TensorRT / 工控机 + 队列节拍对齐）
        ↓
MES / 运维大屏 / Copilot 知识库按厂内 SOP 扩充
```

### 4.1 Platform V2 定位

| 项 | 说明 |
|----|------|
| **第一里程碑** | **V2-Lite**（L0–L5）：去重 + AD 融合 + Preset，先验收 FP/FN |
| **最终目标** | **完整 IVP-CAVE**（L6+）：双 AD + VLM + 记忆库，懂工艺、可审计 |
| **架构** | 里程碑：YOLO → 去重 → PatchCore → Policy；最终：+ EfficientAD + VLM |
| **默认场景** | 里程碑用 `mass_complex_lite`；最终用 `mass_complex` |
| **与 Phase 1** | 复用 YOLO/Copilot/Orchestrator/Deploy，增量在 `ivp/cave/` |

---

## 5. 相关文档

| 文档 | 内容 |
|------|------|
| [`PROJECT_PRINCIPLES.md`](PROJECT_PRINCIPLES.md) | 协作原则、本机 vs 线上 |
| [`ALGORITHM_DECISION.md`](ALGORITHM_DECISION.md) | 算法拍板 |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 模块边界与数据流 |
| [`ROADMAP.md`](ROADMAP.md) | 分阶段学习与验收 |
| [`docs/planning/PLATFORM_V2_LITE_ROADMAP.md`](docs/planning/PLATFORM_V2_LITE_ROADMAP.md) | **V2 默认落地路线图** |
| [`docs/planning/PLATFORM_PHASE_II_CAVE.md`](docs/planning/PLATFORM_PHASE_II_CAVE.md) | V2 完整版 IVP-CAVE（L6+） |
