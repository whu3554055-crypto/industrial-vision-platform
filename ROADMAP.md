# 学习路线图

从新手到高级：**每阶段必须产出指标 JSON + 踩坑记录**（`docs/journal/` 自建笔记）。

---

## Phase 0 — 环境与本机校验（1–3 天）

- [ ] `setup_venv.ps1` 成功
- [ ] `verify_env.py` 全绿
- [ ] 理解 `ARCHITECTURE.md` 五工位 + Copilot

**验收**：五个 `verify_*.py` 中至少 A、B、Copilot Lite 通过。

---

## Phase 1 — 工位 A 缺陷检测（核心，2–4 周）

### 1.1 训练（线上）

**默认平台：AutoDL**。逐步操作见 [`docs/training/STATION_A_NEU_DET_CLOUD.md`](../docs/training/STATION_A_NEU_DET_CLOUD.md) §2–3。

- [ ] 本机 NEU 转 YOLO + verify 通过
- [ ] AutoDL 4090 实例 100 epoch
- [ ] 下载 `best.pt` → `checkpoints/station_a/`
- [ ] 本机 threshold_sweep + export ONNX

### 1.3 评估与迭代

- [ ] conf/iou 阈值扫描
- [ ] 分析漏检/过杀样例图
- [ ] 难例：误检最多的 20 张重新检查标注

### 1.4 部署

- [ ] ONNX 导出
- [ ] `deploy/benchmark.py` 记录 FPS
- [ ] （可选）OpenVINO / TensorRT

**高级标准**：能解释 PR 曲线、能独立改 `data.yaml` 增类并重训。

---

## Phase 2 — 工位 B 测量 + C 定位（2–3 周）

- [ ] Charuco 标定重投影误差 < 0.5 pixel
- [ ] 标准件测量误差 < ±0.05mm（视标定质量）
- [ ] 模板匹配：旋转/缩放鲁棒性测试
- [ ] 手眼标定矩阵推导与验证

**高级标准**：能写光学选型表（见 `docs/optical/OPTICAL_DESIGN.md`）。

---

## Phase 3 — 工位 D OCR + E 3D/跟踪（2 周）

- [ ] 合成标签 95%+ 字符准确率
- [ ] 深度图平面拟合 + 段差测量
- [ ] BoT-SORT 在视频/序列图上稳定 ID

---

## Phase 4 — Copilot + Orchestrator（2–3 周）

- [x] LangChain RAG：SOP 问答 Top-5 命中率自测（`copilot/scripts/rag_eval.py`）
- [ ] Agent Tool：读取 `results/station_a/metrics.json` 回答「上周 mAP」
- [x] 自动生成检验日报 HTML（`orchestrator/generate_report.py`；PDF 可选）
- [x] Orchestrator 串联 A→E 假产线（`orchestrator/run_production_line.py`）

---

## Phase 5 — 系统级（高级）

- [x] 多线程采集+推理队列（`orchestrator/run_queued_line.py` + `ivp/pipeline_queue.py`）
- [ ] DDP 双卡训练对比单卡 speedup（可选；Kaggle 免费单卡可跳过）
- [x] 端到端延迟预算（`deploy/latency_report.py`，工位 A GPU ≈10ms）
- [x] 维护文档：换型与增量训练（`docs/operations/CHANGEOVER.md`）

---

## 能力对照（JD 核心）

| 能力 | 主要阶段 |
|------|----------|
| Python + 深度学习训练 | Phase 1 |
| OpenCV 定位/测量 | Phase 2 |
| 缺陷检测 / 目标检测 | Phase 1 |
| OCR | Phase 3 |
| 3D / 跟踪 | Phase 3 |
| LangChain / RAG / Agent | Phase 4 |
| 模型加速 | Phase 1.4 |
| 软件架构 / 多线程 | Phase 4–5 |
| 光学选型 | Phase 2 文档 |
| 分布式训练 | Phase 1 线上 DDP |

---

## 踩坑日志模板

在 `docs/journal/YYYY-MM-DD.md` 记录：

```markdown
## 现象
## 根因
## 改动
## 指标前后对比
```
