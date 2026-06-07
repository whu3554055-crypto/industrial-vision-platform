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

---

## Platform V2 — IVP-CAVE（第二期，独立分支）

> 与学习路线 Phase 1–5 **并行演进**：Phase 1 基线已收尾；V2 在 `feature/platform-v2-tva` 上实现「异常检测 + VLM + RAG」认知升级。  
> **完整规划**：[`docs/planning/PLATFORM_PHASE_II_CAVE.md`](docs/planning/PLATFORM_PHASE_II_CAVE.md)

### V2.1 AD 基座（P0）

- [ ] `ok_bank` 数据集与 `train_ad.py`
- [ ] T0 EfficientAD 全图热力图
- [ ] T1 PatchCore ROI 分数
- [ ] 离线验收：FP 较 Phase 1 ↓30%

### V2.2 AD × YOLO 融合（P0）

- [ ] 融合分与灰区路由
- [ ] 全图 AD 补漏（无框高异常）
- [ ] `config/cave_presets.yaml` 默认 `mass_complex`

### V2.3 VLM 结构化判定（P0）

- [ ] Qwen2.5-VL + `defect_verdict_v1` schema
- [ ] 工艺 RAG 在线检索（T2）
- [ ] golden_set ≥92% 专家一致率

### V2.4–V2.5 闭环与集成（P1）

- [ ] 人机复核 → 三级记忆库更新
- [ ] `/inspect/v2`、orchestrator v2、日报含 AD 热力图与 VLM 依据
- [ ] Copilot Tools：`ad_score`、`vlm_verdict`、`explain_verdict`

### V2.6 前沿实验（P2）

- [ ] UniAD / LoRA 小 VLM / TensorRT AD benchmark
