# 工位 A Phase 1 验收（Kaggle 零预算完整训练）

**日期**：2026-06-06  
**平台**：Kaggle T4，100 epoch，`train.py` + `config.yaml`（yolov8n）  
**数据**：NEU-DET 全量（verify train ~1259 / val ~269 / test ~271）

---

## 训练回本机

- 权重：`checkpoints/station_a/best.pt`
- 指标：`results/station_a/train_metrics.json`（mAP 见该文件）

---

## 本机验收（均已执行）

| 步骤 | 命令 | 结果 |
|------|------|------|
| 推理 | `infer.py --weights ... --source images/test` | ✅ |
| 阈值扫描 | `threshold_sweep.py` | ✅ |
| ONNX 导出 | `export_onnx.py` | ✅ → `checkpoints/station_a/best.onnx` |
| 延迟 benchmark | `deploy/benchmark.py` | ✅ GPU CUDA EP |

### ONNX GPU benchmark（RTX 3060 Laptop，修复 ORT 后）

```
ONNX providers: ['CUDAExecutionProvider', 'CPUExecutionProvider']
ONNX best.onnx [CUDAExecutionProvider] — mean 9.54 ms, p50 9.27 ms, p95 10.87 ms
```

（修复前 CPU 静默回退 ~42–53 ms，见 [`2026-06-06-onnxruntime-gpu-windows.md`](2026-06-06-onnxruntime-gpu-windows.md)）

---

## Kaggle 打包踩坑（摘要）

- zip 勿用 `Compress-Archive`（路径含 `\`）→ 用 Python `zipfile` + `.as_posix()`
- 挂载路径：`/kaggle/input/datasets/<用户名>/neu-det-kaggle/neu_det/`
- Notebook 内须重写 `data.yaml` 的 `path`
- pip RAPIDS 冲突警告可忽略

详见 [`docs/training/STATION_A_NEU_DET_KAGGLE.md`](../training/STATION_A_NEU_DET_KAGGLE.md)

---

## Phase 1 ROADMAP 对照

- [x] 本机 NEU 转 YOLO + verify
- [x] 线上 100 epoch（Kaggle）
- [x] `best.pt` 回本机
- [x] threshold_sweep + export ONNX + benchmark
- [x] 漏检/过杀 20 张难例复盘 → [`2026-06-06-station-a-hard-cases.md`](2026-06-06-station-a-hard-cases.md)
- [ ] （可选）OpenVINO / TensorRT

---

## 下一步建议

1. **Copilot Full**（步骤 5）→ `docs/copilot/COPILOT_FULL.md`（需 API Key + `train_metrics.json` 供 Agent 读 mAP）
2. **工位 B** 真实 Charuco 标定图 → `OPERATIONS_GUIDE.md` §2
