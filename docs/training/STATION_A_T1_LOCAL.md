# 工位 A T1：本机执行（8n fine-tune + 11n A/B）

> **默认路径**（V2-Lite T1-1 / T1-2）  
> **环境**：Windows、Python 3.12、根目录 `.venv`、**RTX 3060 Laptop 6GB** 已验证可跑  
> 魔搭备选见 [`STATION_A_T1_MODELSCOPE.md`](STATION_A_T1_MODELSCOPE.md)

---

## 1. 一次性准备

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 数据 + Phase1 权重应已存在
python station_a_defect\scripts\verify_dataset.py
```

**yolo11n.pt**（11n A/B 必需，约 5MB）：

```powershell
# 任选其一
python station_a_defect\scripts\pack_modelscope_upload.py --skip-verify
# 或手动：
curl.exe -L --ssl-no-revoke -o checkpoints\station_a\cache\yolo11n.pt "https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
```

---

## 2. 本机训练（推荐入口）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
$env:PYTHONUNBUFFERED = "1"

# 先看自动 batch（不训练）
python station_a_defect\scripts\run_t1_local.py --dry-run

# 冒烟 3 epoch（约 15–30 分钟，验 OOM）
python station_a_defect\scripts\run_t1_local.py --smoke

# 正式：8n 50ep + 11n 50ep（约 2–4 小时，3060 6GB）
python station_a_defect\scripts\run_t1_local.py
```

### 脚本做什么

| 步骤 | 说明 |
|------|------|
| 显存检测 | `ivp/gpu_batch.py`：6GB → batch **4**，8GB → 6，12GB → 8 … |
| 上限 | `config.yaml` → `training.finetune.batch_size: 4`（可改，作硬顶） |
| 防 OOM | `amp: true`、`workers: 0`、`cache: false`（Windows 友好） |
| 产线安全 | 训练前后 **不覆盖** `checkpoints/station_a/best.pt` |

产出：

- `checkpoints/station_a/ab/best_8n_finetune_v2.pt`
- `checkpoints/station_a/ab/best_11n_finetune_v2.pt`
- `checkpoints/station_a/ab/t1_finetune_ab_manifest.json`

---

## 3. 验收（对照 T0）

```powershell
python station_a_defect\scripts\eval_t1_finetune_ab.py
```

T0 参考（per-class + dedupe）：**FN=186, FP=174, passed_fn=True**  
仅当 8n/11n **改善 FP/FN 且 passed_fn 仍 True** 时再考虑替换产线权重。

---

## 4. OOM / 中断

| 现象 | 处理 |
|------|------|
| `CUDA out of memory` | `python station_a_defect\scripts\run_t1_local.py --batch-size 2` |
| 8n 已完成、11n 失败 | `python station_a_defect\scripts\run_t1_local.py --skip-8n` |
| 只想重跑 8n | `--skip-11n` |
| 关闭其他占 GPU 程序 | 浏览器硬解、游戏、第二个 Notebook |

可在 `station_a_defect/config.yaml` 永久改：

```yaml
training:
  finetune:
    batch_size: 2   # 更保守
    amp: true
    workers: 0
    cache: false
```

---

## 5. 与魔搭方案对比

| | 本机 `run_t1_local.py` | 魔搭 `bootstrap_modelscope_t1.py` |
|--|------------------------|----------------------------------|
| 环境 | 根 `.venv`（已有） | 需建 `.venv-ms` + pip |
| batch | 按 3060 6GB 自动 | 手动 `BATCH_SIZE=8` |
| 适用 | **日常 T1 默认** | 无本地 GPU 时的备选 |

---

## 6. 底层等价命令

无需 `run_t1_local.py` 时：

```powershell
python station_a_defect\scripts\run_t1_finetune_ab.py --batch-size 4
```
