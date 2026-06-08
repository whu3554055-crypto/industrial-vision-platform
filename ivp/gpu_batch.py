"""按 GPU 显存推荐 YOLO 训练 batch（本机 T1 防 OOM）。

干什么：
  读取 torch.cuda 设备总显存，映射到 yolov8n/yolo11n @640 的安全 batch。

通俗类比：
  看油箱容量决定一次加多少油，避免溢出来（OOM）。

大概逻辑：
  1. detect_cuda_vram_gb() → 总显存 GB 或 None
  2. recommend_yolo_batch() → 保守整数 batch（留 ~1GB 给驱动/CUDA 上下文）

产出：库模块
调用方：station_a_defect/scripts/run_t1_local.py
"""

from __future__ import annotations


def detect_cuda_vram_gb(device: int = 0) -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(device)
        return float(props.total_memory) / (1024**3)
    except Exception:
        return None


def recommend_yolo_batch(vram_gb: float | None, *, imgsz: int = 640) -> int:
    """保守 batch 表（nano 模型、finetune、AMP 开启）。"""
    if vram_gb is None:
        return 4
    # 640 基准；更大 imgsz 线性缩 batch
    scale = 640 / max(imgsz, 320)
    if vram_gb <= 6.5:
        base = 4
    elif vram_gb <= 8.5:
        base = 6
    elif vram_gb <= 12.5:
        base = 8
    elif vram_gb <= 16.5:
        base = 12
    else:
        base = 16
    return max(2, int(base * scale))
