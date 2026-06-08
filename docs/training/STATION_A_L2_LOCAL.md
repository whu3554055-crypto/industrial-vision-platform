# 工位 A：L2 PatchCore AD 本机一次性训练

> **场景**：网络不稳定，不用 Kaggle；RTX 3060 本机约 10–20 分钟。  
> **脚本**：`verify_ad_ready.py` → `train_ad.py`  
> **Kaggle 备选**：[`STATION_A_NEU_DET_KAGGLE.md`](STATION_A_NEU_DET_KAGGLE.md) §11  
> **踩坑**：[`2026-06-08-station-a-l2-patchcore-pitfalls.md`](../journal/2026-06-08-station-a-l2-patchcore-pitfalls.md)

---

## 1. 一次性命令（复制整段）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# ① 依赖（只需一次）
pip install "anomalib>=2.0.0,<3.0"

# ② 前置检查
python station_a_defect\scripts\verify_ad_ready.py

# ③ 训练 + 导出 model.pt + pseudo 验收（默认离线 backbone，不访问 HuggingFace）
python station_a_defect\scripts\train_ad.py --device 0

# ④ 读验收
$m = Get-Content results\station_a\ad_train_metrics.json | ConvertFrom-Json
$m.ok_count
$m.pseudo_false_positive_rate
$m.passed
Test-Path checkpoints\station_a\patchcore\model.pt
```

**成功标志**（流水线跑通）：

- 终端末尾 `Preflight PASSED` → `Exported Torch model` → `Metrics: ...\ad_train_metrics.json`
- `exit code 0`（**即使 `passed: false` 也正常结束**——表示 pseudo 误报未达 5%，可进 L3）
- `Test-Path checkpoints\station_a\patchcore\model.pt` → `True`

**指标说明**：`pseudo_false_positive_rate` 目标 < 0.05；本机首跑常见 0.3–0.7（合成 pseudo 偏「显眼」），看 `ok_score_mean` << `pseudo_score_mean` 即可确认 AD 有效。

---

## 2. 前置条件

| 检查 | 命令 | 期望 |
|------|------|------|
| ok_bank | `(Get-ChildItem data\processed\ad\ok_bank\*.jpg).Count` | ≥200 |
| pseudo | `(Get-ChildItem data\processed\ad\pseudo_defect\*.jpg).Count` | ≥50 |
| backbone | `verify_ad_ready.py` | PASSED |

缺数据：

```powershell
python station_a_defect\scripts\prepare_ad_datasets.py
```

缺 backbone（**网络可用时跑一次**；或浏览器手动下载）：

```powershell
python station_a_defect\scripts\download_ad_backbone.py
```

手动下载 URL（写入 config `ad.model.weights_path`）：

`https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/wide_resnet50_racm-8234f177.pth`

---

## 3. 弱网 / 完全离线

config 默认 `ad.train.offline_backbone: true`：

- timm 缓存 **或** `checkpoints/station_a/backbones/*.pth` 存在 → **不联网**
- 强制尝试下载：加 `--online`
- 强制离线：加 `--offline`

```powershell
python station_a_defect\scripts\train_ad.py --device 0 --offline
```

---

## 4. 仅复验（已有 model.pt）

```powershell
python station_a_defect\scripts\train_ad.py --eval-only --device 0
```

---

## 5. 产出

| 文件 | 用途 |
|------|------|
| `checkpoints/station_a/patchcore/model.pt` | L3 融合 / `ad_roi` 推理 |
| `checkpoints/station_a/patchcore/last.ckpt` | 备份 |
| `results/station_a/ad_train_metrics.json` | 阈值标定、pseudo_fp、passed |

---

## 6. 常见失败

| 现象 | 处理 |
|------|------|
| Preflight：anomalib | `pip install "anomalib>=2.0.0,<3.0"` |
| Preflight：backbone | `download_ad_backbone.py` 或手动 .pth |
| CUDA OOM | config `ad.train.batch_size` 改为 `8` |
| `passed: false` | 看 `ok_score_mean` vs `pseudo_score_mean`；可进 L3 |
| HuggingFace 超时 | 确保有本地 .pth + `--offline` |

---

## 7. 相关文档

- V2-Lite L2 路线图：[`PLATFORM_V2_LITE_ROADMAP.md`](../planning/PLATFORM_V2_LITE_ROADMAP.md)
- 本机 vs Kaggle：本机优先；Kaggle 见 [`STATION_A_NEU_DET_KAGGLE.md`](STATION_A_NEU_DET_KAGGLE.md) §11
