# 学习路线图

从新手到高级：**每阶段必须产出指标 JSON + 踩坑记录**（`docs/journal/` 自建笔记）。

> **收尾状态（2026-06-07）**：见 [`PROJECT_ACCEPTANCE.md`](PROJECT_ACCEPTANCE.md)。**目标与扩展**：[`PROJECT_VISION.md`](PROJECT_VISION.md)。真机标定、DDP、PDF 为 backlog。

---

## Phase 0 — 环境与本机校验（1–3 天）

- [x] `setup_venv.ps1` 成功
- [x] `verify_env.py` 全绿
- [x] 理解 `ARCHITECTURE.md` 五工位 + Copilot

**验收**：五个 `verify_*.py` 中至少 A、B、Copilot Lite 通过。 ✅

---

## Phase 1 — 工位 A 缺陷检测（核心，2–4 周）

### 1.1 训练（Kaggle 免费 GPU，等价 Cloud）

见 [`docs/training/STATION_A_NEU_DET_KAGGLE.md`](docs/training/STATION_A_NEU_DET_KAGGLE.md)。

- [x] 本机 NEU 转 YOLO + verify 通过
- [x] Kaggle 100 epoch
- [x] 下载 `best.pt` → `checkpoints/station_a/`
- [x] 本机 threshold_sweep + export ONNX

### 1.3 评估与迭代

- [x] conf/iou 阈值扫描
- [x] 分析漏检/过杀样例图（`analyze_hard_cases.py`）
- [x] 难例自动 verdict（`review_hard_cases.py`；人工逐张可选）

### 1.4 部署

- [x] ONNX 导出
- [x] `deploy/benchmark.py` 记录 FPS
- [x] OpenVINO CPU 导出
- [ ] TensorRT（可选 backlog）

**高级标准**：能解释 PR 曲线、能独立改 `data.yaml` 增类并重训。 → 见 `docs/operations/CHANGEOVER.md`

---

## Phase 2 — 工位 B 测量 + C 定位（2–3 周）

- [x] 合成 Charuco 标定 RMS 0.22px（实拍 <0.5px 为 backlog）
- [x] 标准件测量（合成标定条件下）
- [x] 模板匹配：旋转金字塔
- [x] 手眼标定矩阵验证

**高级标准**：光学选型表 → `docs/optical/OPTICAL_DESIGN.md`（骨架，待填）

---

## Phase 3 — 工位 D OCR + E 3D/跟踪（2 周）

- [x] 合成标签 OCR 规则验收
- [x] 深度图段差测量
- [x] BoT-SORT 跟踪验收

---

## Phase 4 — Copilot + Orchestrator（2–3 周）

- [x] LangChain RAG Top-5 自测（`copilot/scripts/rag_eval.py`）
- [x] Agent Tool 读 `train_metrics.json` + 检验摘要
- [x] 检验日报 HTML（PDF 可选 backlog）
- [x] 假产线 A→E OK + NG

---

## Phase 5 — 系统级（高级）

- [x] 多线程采集+推理队列（`orchestrator/run_queued_line.py`）
- [ ] DDP 双卡（可选；Kaggle 单卡可跳过）
- [x] 端到端延迟预算（`deploy/latency_report.py`）
- [x] 换型与增量训练（`docs/operations/CHANGEOVER.md`）

---

## 能力对照（工业视觉核心）

| 能力 | 主要阶段 | 收尾 |
|------|----------|------|
| Python + 深度学习训练 | Phase 1 | ✅ |
| OpenCV 定位/测量 | Phase 2 | ✅ 合成 |
| 缺陷检测 / 目标检测 | Phase 1 | ✅ |
| OCR | Phase 3 | ✅ |
| 3D / 跟踪 | Phase 3 | ✅ |
| LangChain / RAG / Agent | Phase 4 | ✅ |
| 模型加速 | Phase 1.4 | ✅ |
| 软件架构 / 多线程 | Phase 4–5 | ✅ |
| 光学选型 | Phase 2 文档 | ⏳ |
| 分布式训练 | DDP 可选 | ⏳ |

---

## 踩坑日志

见 `docs/journal/`（ONNX GPU、B 标定、PaddleOCR、Phase1 Kaggle、假产线、延迟预算、Phase5 队列等）。
