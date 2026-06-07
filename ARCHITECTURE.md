# 系统架构

> **项目目标与扩展**：[`PROJECT_VISION.md`](PROJECT_VISION.md) — 本架构服务于「五工位 + Copilot + 部署」可接入真机的演进基线。

## 1. 总览

```
                    ┌──────────────────────────────────────┐
                    │  copilot/  Vision Copilot            │
                    │  RAG │ Agent Tools │ Report Gen      │
                    └─────────────────┬────────────────────┘
                                      │ HTTP / 内部 API
                    ┌─────────────────▼────────────────────┐
                    │  orchestrator/                       │
                    │  任务调度 │ 多线程 │ 结果聚合 │ 日志   │
                    └─┬───────┬───────┬───────┬───────┬────┘
                      │       │       │       │       │
              station_a  station_b  station_c  station_d  station_e
              defect     measure    locate     ocr        3d_track
                      │       │       │       │       │
                      └───────┴───────┴── deploy/ ──────┘
                              ONNX / OpenVINO / 推理服务
```

## 2. 共享层 `ivp/`

| 模块 | 职责 |
|------|------|
| `config_loader.py` | 加载根 `config.yaml` + 各工位 config，解析相对路径 |
| `logging_utils.py` | 统一日志格式 |
| `paths.py` | 数据/模型/结果目录约定 |
| `metrics_io.py` | JSON 指标读写（训练报告） |

## 3. 工位 A：缺陷检测（YOLO）

**输入**：产线相机 RGB 图  
**输出**：缺陷 bbox、类别、置信度、NG/OK

```
data → verify_dataset → train (ultralytics) → eval → export ONNX → infer
```

关键文件：

- `station_a_defect/config.yaml` — 数据路径、模型、超参
- `station_a_defect/scripts/train.py` — 封装 ultralytics，支持 DDP 环境变量
- `station_a_defect/scripts/export_onnx.py`
- `station_a_defect/scripts/infer.py`

## 4. 工位 B：尺寸测量（OpenCV）

**输入**：标定板 + 标准件图  
**输出**：物理尺寸 mm、公差判定、CPK 样本

```
capture → calibrate (Charuco) → measure (sub-pixel edge) → tolerance
```

## 5. 工位 C：定位引导

**输入**：模板 / 关键点标注  
**输出**：工件位姿 (x, y, θ)、机器人坐标（手眼标定矩阵）

组合：**OpenCV 模板匹配** + **YOLO-Pose 或关键点模型**（可选升级路径）

## 6. 工位 D：OCR

**输入**：标签 ROI 图  
**输出**：文本、规则校验（正则 / 校验位）

默认：**PaddleOCR**（工业 OCR 常用）；备选 EasyOCR。

## 7. 工位 E：3D + 跟踪

**3D**：深度图 → 平面拟合 → 高度差/段差  
**跟踪**：BoT-SORT / Ultralytics track 模式（工位 A 模型复用）

## 8. Copilot 层

| 模块 | 技术 |
|------|------|
| 规范 RAG | LangChain + BM25 + FAISS（与 LLM-Train task2 同思路，换知识库） |
| Agent | LangChain Tools：查日志、查指标、改 config 建议 |
| 报告 | Jinja2 模板 + 可选 LLM 润色 |

## 9. 部署层 `deploy/`

- `inference_server.py` — FastAPI，统一 `/inspect` 入口
- `benchmark.py` — batch size vs latency
- TensorRT / OpenVINO 脚本（Windows 上 OpenVINO 优先）

## 10. 配置约定

- 根 `config.yaml`：全局路径、Copilot、Orchestrator
- 各工位 `config.yaml`：仅本工位参数
- 环境变量覆盖：`DATA_ROOT`、`MODEL_PATH`、`RUNS_DIR`

## 11. 文档与演示

| 文档 | 用途 |
|------|------|
| [`PROJECT_VISION.md`](PROJECT_VISION.md) | 最终目标、能力、可扩展方向 |
| [`README.md`](README.md) | 项目入口、状态、快速演示 |
| [`PROJECT_ACCEPTANCE.md`](PROJECT_ACCEPTANCE.md) | 总验收与能力对照 |
| [`docs/DEMO_AND_REPORTING.md`](docs/DEMO_AND_REPORTING.md) | 演示命令、报告字段、工业扩展 backlog |
| [`docs/operations/CHANGEOVER.md`](docs/operations/CHANGEOVER.md) | 换型与增量训练 |
| [`docs/planning/PLATFORM_V2_LITE_ROADMAP.md`](docs/planning/PLATFORM_V2_LITE_ROADMAP.md) | **V2 默认落地**（L0–L6） |
| [`docs/planning/PLATFORM_PHASE_II_CAVE.md`](docs/planning/PLATFORM_PHASE_II_CAVE.md) | V2 完整版 IVP-CAVE（L6+） |

## 12. 数据目录

```
data/
├── raw/           # 原始下载（gitignore）
├── processed/     # YOLO 格式、标定结果
├── samples/       # 小样本，用于本机 verify（可入库）
└── README.md
```

## 13. Platform V2 规划架构（V2-Lite 默认，待实现）

分支 `feature/platform-v2-tva`。在 Phase 1 部署层之上增加检后融合层，**不替换**五工位与 Copilot 骨架。

**V2-Lite（默认实现）**：

```
station_a YOLO + postprocess ── ivp/cave/ad_roi (PatchCore)
         └── ivp/cave/fusion ── ivp/cave/policy (Preset) → orchestrator / Copilot
```

**IVP-CAVE 完整版（L6+ 增量）**：+ `ad_global` (EfficientAD)、`memory_bank`、`vlm_verdict` (+ RAG)。

详见 [`docs/planning/PLATFORM_V2_LITE_ROADMAP.md`](docs/planning/PLATFORM_V2_LITE_ROADMAP.md) · 完整版 [`PLATFORM_PHASE_II_CAVE.md`](docs/planning/PLATFORM_PHASE_II_CAVE.md)。
