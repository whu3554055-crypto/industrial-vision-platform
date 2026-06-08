# 工位 A T1：本机执行（8n fine-tune + 11n A/B）

> **默认路径**（V2-Lite T1-1 / T1-2）  
> **环境**：Windows、Python 3.12、根目录 `.venv`、**RTX 3060 Laptop 6GB**  
> **为何改本机**：[`docs/journal/2026-06-08-station-a-t1-modelscope-pitfalls.md`](../journal/2026-06-08-station-a-t1-modelscope-pitfalls.md)  
> **验收解读**：[`explain/station_a_t1_explanation.md`](../../explain/station_a_t1_explanation.md)  
> 魔搭备选：[`STATION_A_T1_MODELSCOPE.md`](STATION_A_T1_MODELSCOPE.md)

---

## 0. 为什么从魔搭改回本机

魔搭 DSW 预装 Python **栈过杂**（numpy2、opencv4.13、tensorflow、lmdeploy…），与 T1 需要的 **ultralytics 8.3 + numpy 1.26** 冲突。在系统里 `pip` 会出现：

- numpy 1.26 ↔ opencv 4.13 互拉版本  
- `np.trapz` 缺失导致训练中断  
- 满屏依赖红字、`.venv-ms` 仍要额外下载  

**本机**已有 Phase1 同款 `.venv`，`run_t1_local.py` 自动 **batch=4** 防 OOM，无需二次搭环境。

完整踩坑时间线见 journal 文档（CRLF、AMP/yolo26n、bootstrap bug、终端假死判断等）。

---

## 1. 一次性准备

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

python station_a_defect\scripts\verify_dataset.py
```

**yolo11n.pt**（11n A/B 必需）：

```powershell
curl.exe -L --ssl-no-revoke -o checkpoints\station_a\cache\yolo11n.pt "https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
```

---

## 2. 本机训练

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
$env:PYTHONUNBUFFERED = "1"

python station_a_defect\scripts\run_t1_local.py --dry-run   # 看 batch
python station_a_defect\scripts\run_t1_local.py --smoke      # 3 epoch 验 OOM
python station_a_defect\scripts\run_t1_local.py              # 正式 50+50 epoch
```

### 注意事项

| 项 | 说明 |
|----|------|
| **显存** | 6GB → batch **4**；OOM 用 `--batch-size 2` |
| **workers** | config 已设 `0`（Windows 多进程安全） |
| **amp / cache** | `amp: true` 省显存；`cache: false` 省内存 |
| **产线权重** | `best.pt` **不会被覆盖**，产出在 `ab/` |
| **耗时** | 正式约 **2～4 小时**；终端久无输出时用 `nvidia-smi` 看 GPU |
| **中断续跑** | 8n 完成只跑 11n：`--skip-8n` |

产出：

- `checkpoints/station_a/ab/best_8n_finetune_v2.pt`  
- `checkpoints/station_a/ab/best_11n_finetune_v2.pt`  
- `checkpoints/station_a/ab/t1_finetune_ab_manifest.json`

训练 loss 含义：[`explain/yolo_training_losses.md`](../../explain/yolo_training_losses.md)

---

## 3. 验收（训练后必做）

```powershell
python station_a_defect\scripts\eval_t1_finetune_ab.py
```

**T0 定版参照**（Phase1 + per-class + dedupe）：**FN=186, FP=174**

**2026-06-08 本机结果**（已跑）：

| 权重 | FN | FP | 结论 |
|------|-----|-----|------|
| T0 定版 | 186 | 174 | **继续产线** |
| 8n fine-tune | 194 | 197 | 不采纳 |
| 11n fine-tune | 226 | 144 | FP 低但 FN 差，不采纳 |

详见 [`explain/station_a_t1_explanation.md`](../../explain/station_a_t1_explanation.md)。

---

## 4. 训练完成后下一步

1. **不要**替换 `checkpoints/station_a/best.pt`（本次 T1 未全面优于 T0）  
2. **（可选）** 对 11n 重标定 per-class：`eval_per_class_conf.py --weights ab/best_11n_finetune_v2.pt`  
3. **目视** `results/station_a/hard_cases_*_finetune_per_class/` 难例图  
4. **进入 L2** PatchCore AD（[`docs/journal/2026-06-08-station-a-l2-patchcore-pitfalls.md`](../journal/2026-06-08-station-a-l2-patchcore-pitfalls.md)）  
5. 是否换 RTMDet/DINO：见 [`explain/detector_family_yolo_rtmdet_dino.md`](../../explain/detector_family_yolo_rtmdet_dino.md) — **当前不建议**

---

## 5. OOM / 故障

| 现象 | 处理 |
|------|------|
| CUDA OOM | `--batch-size 2` 或改 config `finetune.batch_size` |
| 8n OK、11n 失败 | `--skip-8n` 只重跑 11n |
| 缺 yolo11n | 见 §1 curl |

---

## 6. 与魔搭对比

| | 本机 | 魔搭 |
|--|------|------|
| 环境 | `.venv` 即用 | `.venv-ms` + pip |
| 默认 | ✅ | 无 GPU 时备选 |

---

## 7. 底层命令

```powershell
python station_a_defect\scripts\run_t1_finetune_ab.py --batch-size 4
```
