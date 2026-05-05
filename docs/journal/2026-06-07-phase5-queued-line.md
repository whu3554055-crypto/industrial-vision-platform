# Phase 5 队列产线 + 换型文档

**日期**：2026-06-07

## 队列产线

- 入口：`orchestrator/run_queued_line.py`
- 配置：`queued_line_manifest.yaml`（6 件 OK/NG 混流）
- 每 worker 独立 ONNX 后端，避免多线程争用

**验收**：OK=3 NG=3，吞吐 ~1.77 fps，dropped=0  
产出：`results/orchestrator/queued_line.json`

## 换型文档

`docs/operations/CHANGEOVER.md` — Kaggle fine-tune 闭环，DDP 标为可选跳过。
