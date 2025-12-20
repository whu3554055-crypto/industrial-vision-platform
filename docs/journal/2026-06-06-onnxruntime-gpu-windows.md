# ONNX Runtime GPU benchmark 踩坑（Windows）

**日期**：2026-06-06  
**阶段**：工位 A Phase 1 — `export_onnx` 后 `deploy/benchmark.py`  
**环境**：Windows 10、Python 3.12.10、RTX 3060 Laptop、CUDA Toolkit **12.3.1**（nvcc 12.3）、驱动 546.30

---

## 现象

```powershell
python deploy\benchmark.py --model checkpoints\station_a\best.onnx
```

- 日志报 `Error loading onnxruntime_providers_cuda.dll`，依赖 `cublasLt64_12.dll` **missing**（Error 126）
- 警告 `Failed to create CUDAExecutionProvider. Require cuDNN 9.* and CUDA 12.*`
- benchmark 仍能跑完，但延迟 ~**42–53 ms**（实为 **CPU** 回退）
- 同期 `torch.cuda.is_available()` 为 **True**（PyTorch 2.5.1+cu121 正常）

---

## 根因

1. **`onnxruntime-gpu` 裸安装**未带 NVIDIA 运行时 pip 包时，或即使已装 `nvidia-cublas-cu12` 等，**Windows 也不会自动**把 `site-packages/nvidia/*/bin` 加入 DLL 搜索路径。
2. 本机已装 **CUDA Toolkit 12.3.1** 并不自动解决：ORT 1.19+ 需要 **cuDNN 9.x** 与 ORT wheel 匹配；仅靠 Toolkit 路径不一定被 `onnxruntime_providers_cuda.dll` 加载到。
3. `deploy/benchmark.py` 创建 `InferenceSession` 前**未调用** `onnxruntime.preload_dlls()`，而手动 `-c` 测试在 `preload_dlls` 后 CUDA EP 正常。

验证对比：

| 方式 | session providers |
|------|-------------------|
| 直接 `InferenceSession` | `['CPUExecutionProvider']` |
| 先 `ort.preload_dlls(cuda=True, cudnn=True, msvc=True)` | `['CUDAExecutionProvider', 'CPUExecutionProvider']` |

---

## 改动

### 依赖（venv 内，本机已执行）

```powershell
pip uninstall -y onnxruntime onnxruntime-gpu
pip install "onnxruntime-gpu[cuda,cudnn]==1.26.0"
pip install msvc-runtime   # 若仍 Error 126
```

安装后应存在例如：

- `.venv/Lib/site-packages/nvidia/cublas/bin/cublasLt64_12.dll`
- `.venv/Lib/site-packages/nvidia/cudnn/bin/cudnn64_9.dll`

**无需**为此次问题降级/重装 CUDA Toolkit 12.3.1；PyTorch cu121 与 Toolkit 12.3 在 CUDA 12 次版本兼容下可共存。

### 代码

`deploy/benchmark.py`：在 `InferenceSession` 前调用 `preload_dlls`，并日志输出实际 `providers`。

### 文档

`OPERATIONS_GUIDE.md` §5 / §8 补充 Windows ONNX GPU 说明。

---

## 指标前后对比

| 后端 | mean latency（YOLOv8n @640, 50 runs） | 说明 |
|------|----------------------------------------|------|
| CPU（修复前，静默回退） | ~42–53 ms | 误以为 benchmark 成功 |
| CUDA（`preload_dlls` + benchmark.py 修复后） | **mean 9.54 ms**, p50 9.27 ms, p95 10.87 ms | RTX 3060 Laptop，2026-06-06 用户验收 |

修复后验收命令：

```powershell
python deploy\benchmark.py --model checkpoints\station_a\best.onnx
```

日志应含 `ONNX providers: ['CUDAExecutionProvider', ...]`，且无 CUDA 加载 ERROR。

---

## 经验

- Windows 上 **PyTorch CUDA 可用 ≠ ONNX Runtime CUDA 可用**，两套 DLL 加载机制不同。
- `get_available_providers()` 列出 CUDA **不代表** Session 一定能用上 CUDA。
- 工业项目 benchmark 脚本应 **显式打印 session providers**，避免 CPU 回退被当成 GPU 成绩。
