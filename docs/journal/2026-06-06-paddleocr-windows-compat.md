# PaddleOCR Windows 兼容踩坑

**日期**：2026-06-06  
**阶段**：工位 D Orchestrator demo — `infer_ocr.py`

---

## 现象

- PaddleOCR **3.6** + Paddle **3.3** 调用 `predict()` 崩溃：
  `NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support ... onednn_instruction.cc`
- 新版 API 移除 `show_log`、`ocr()` 的 `cls` 参数

Orchestrator demo 被迫使用 `--fallback-labels`，未走真实 OCR 引擎。

---

## 根因

Paddle 3.x 默认 oneDNN 路径在 Windows 上与部分检测模型不兼容；PaddleOCR 3.x 改用 PaddleX pipeline，API 与 2.x 不兼容。

---

## 改动

1. **锁定版本**（`requirements-stations.txt`）：
   - `paddlepaddle>=2.6,<3.0`
   - `paddleocr>=2.8,<3.0`
2. **封装引擎** `station_d_ocr/ocr_engine.py`：统一 `create_ocr` / `run_ocr`，禁用 mkldnn
3. **Orchestrator demo** 去掉 `--fallback-labels`，要求 PaddleOCR 规则校验 5/5 通过

---

## 指标对比

| 项 | 修复前 | 修复后 |
|----|--------|--------|
| 引擎 | labels_txt_fallback | **paddleocr** |
| 规则通过率 | 100%（读标签文件） | **5/5 100%**（真实识别） |
| demo exit | 0（非真实 OCR） | **0** |

---

## 相关文件

- `station_d_ocr/ocr_engine.py`
- `station_d_ocr/scripts/infer_ocr.py`
- `requirements-stations.txt`
