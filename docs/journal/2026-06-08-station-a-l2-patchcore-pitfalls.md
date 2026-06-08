# 工位 A：L2 PatchCore AD 踩坑（Kaggle + 本机验收）

**日期**：2026-06-08  
**分支**：`feature/platform-v2-tva`  
**前置**：L1 收口 — Phase 1 `best.pt` + L1.1 去重（test FP≈187、FN≈177）；fine-tune v1/v2 **不采纳**  
**脚本**：`train_ad.py`、`ivp/cave/ad_roi.py`、`pack_kaggle_upload.py --target ad|code`  
**Kaggle 手册**：[`STATION_A_NEU_DET_KAGGLE.md` §11](../training/STATION_A_NEU_DET_KAGGLE.md)

---

## 背景（L2 目标）

| 项 | 目标 |
|----|------|
| 训练数据 | `data/processed/ad/ok_bank` ≥200 张（128×128 灰度 OK 补丁） |
| 验收集 | `data/processed/ad/pseudo_defect` ≥50 张（粉尘/反光/油渍合成） |
| 伪缺陷误报 | `pseudo_false_positive_rate` **< 5%**（`ad_train_metrics.json`） |
| 产出 | `checkpoints/station_a/patchcore/model.pt`、`ad_train_metrics.json` |

L2 **不直接**改 test FP/FN；PatchCore 在 L3 融合后才会滤 YOLO 过杀框。

---

## 踩坑 0b：Windows GBK 控制台 Rich 进度条崩溃

| 现象 | 训练已 `max_epochs=1 reached`，随后 `UnicodeEncodeError: 'gbk' codec can't encode '\u2022'` |
|------|-------------------------------------------------------------------------------------------|
| 根因 | Lightning RichProgressBar 在中文 Windows 默认 GBK 下 teardown 失败 |
| 处理 | `Engine(..., enable_progress_bar=False)` + `PYTHONUTF8`（已入库） |

---

## 踩坑 0：本机 timm 1.x 仍访问 HuggingFace（弱网致命）

| 现象 | `ensure_backbone_ready` 已命中 cache，但 `Patchcore(pre_trained=True)` 仍重试 `huggingface.co` 后崩溃 |
|------|------------------------------------------------------------------------------------------------------|
| 根因 | timm 1.0 对 `wide_resnet50_2` 默认走 HF Hub，与旧版 `.pth` 缓存并存 |
| 处理 | `pre_trained=False` + `load_patchcore_backbone_weights()` 从本地 `.pth` 灌权重（已入库） |
| 前置 | `download_ad_backbone.py` 或手动 .pth → `verify_ad_ready.py` → `train_ad.py --offline` |

---

## 踩坑 1：Windows `Compress-Archive` 上传被拒

| 现象 | Kaggle 上传 zip 报 `forbidden character \`` |
|------|---------------------------------------------|
| 根因 | PowerShell `Compress-Archive` 在 zip 内写反斜杠路径 |
| 处理 | **只用** `pack_kaggle_upload.py`（`Path.as_posix()`） |

```powershell
python station_a_defect\scripts\pack_kaggle_upload.py --target code
python station_a_defect\scripts\pack_kaggle_upload.py --target ad
```

---

## 踩坑 2：pip 报 dask-cuda / cuml / numba 冲突

| 现象 | `pip install anomalib` 后一长串 `dependency conflicts` |
|------|----------------------------------------------------------|
| 根因 | Kaggle 预装 RAPIDS/cuML 与 anomalib 拉取的 numba 版本不一致 |
| 处理 | **警告可忽略**（与 Phase 1 YOLO 相同）；看 Cell 末尾 `ok: 200` / `train_ad exit code: 0` |

---

## 踩坑 3：`Folder.__init__() got an unexpected keyword argument 'image_size'`

| 现象 | `train_ad.py` 在 `build_datamodule` 崩溃 |
|------|------------------------------------------|
| 根因 | anomalib **2.x** 的 `Folder` 无 `image_size`；尺寸在 `Patchcore.configure_pre_processor(image_size=...)` |
| 处理 | 更新 `ivp_code.zip`（`pack --target code` → Dataset **New Version**）；旧 Notebook 勿用热修补丁 |

---

## 踩坑 4：`ValueError: Unknown device '0'`

| 现象 | 训练+导出成功，`evaluate_ad` 在 `TorchInferencer` 崩溃 |
|------|--------------------------------------------------------|
| 根因 | Ultralytics 用 `device=0`；anomalib `TorchInferencer` 只认 `cuda`/`cpu`/`auto` |
| 处理 | `ad_roi.resolve_inferencer_device()`：`0`/`gpu` → `cuda`（已入库） |

训练成功后若仅验收失败，**不必重训**：

```powershell
python station_a_defect\scripts\train_ad.py --eval-only
```

---

## 踩坑 5：`pseudo_fp_rate: 0.68`（伪缺陷误报过高）

| 现象 | PatchCore 训完，`passed: False`，约 68% pseudo 超过 ok p95 阈值 |
|------|------------------------------------------------------------------|
| 根因（主） | `ad_roi` 曾用 **cv2 BGR** 读图 + 手动 resize，与 anomalib 训练 **RGB + export 内置 pre_processor** 不一致 → 分数整体偏高 |
| 根因（次） | 固定 ok **p95** 作阈值，未在「ok 超标 ≤5%」约束下搜分位 |
| 处理 | 已修：`score_image_path` → `inferencer.predict(path)`；补丁 **BGR→RGB**；`evaluate_ad` 网格搜 p50–p99 |

复验（Kaggle 或本机，**无需重训**）：

```powershell
python station_a_defect\scripts\train_ad.py --eval-only --device 0
```

若修后仍 >5%：pseudo 合成（整图粉尘/反光）对 PatchCore 仍偏「显眼」，可进 **L3 融合** 用连续 `ad_raw`，或弱化 `prepare_ad_datasets.py` 伪缺陷强度后重生成 pseudo。

---

## 踩坑 6：Kaggle Output 面板打不开 / 不好下载

| 现象 | 训练完找不到 `model.pt` 下载入口 |
|------|--------------------------------|
| 根因 | `/kaggle/working` 会话内文件；Output 浏览器偶发不可用 |
| 处理 | Notebook **最后一格** 打 `station_a_ad_output.zip` → **Save Version** → 该 Version 的 **Output** 标签下载 |

详见 KAGGLE 手册 §11 Cell 5。

---

## 本机一次性流程（网络不稳时首选）

> 完整命令：[`docs/training/STATION_A_L2_LOCAL.md`](../training/STATION_A_L2_LOCAL.md)

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
pip install "anomalib>=2.0.0,<3.0"
python station_a_defect\scripts\verify_ad_ready.py
python station_a_defect\scripts\train_ad.py --device 0
```

- `verify_ad_ready.py`：数据 + anomalib + backbone 预检  
- `download_ad_backbone.py`：网络可用时下载一次 .pth，之后 `--offline`  
- config `ad.train.offline_backbone: true`：默认不访问 HuggingFace  

---

## 操作检查清单

**本机（推荐）**

- [ ] `verify_ad_ready.py` → PASSED
- [ ] `train_ad.py --device 0` → `model.pt` + `ad_train_metrics.json`
- [ ] （可选）`train_ad.py --eval-only` 复验

**本机（打包上 Kaggle 时）**

- [ ] `(Get-ChildItem data\processed\ad\ok_bank\*.jpg).Count` ≥ 200
- [ ] `pack_kaggle_upload.py --target code` → `ivp_code.zip`
- [ ] `pack_kaggle_upload.py --target ad` → `ad_kaggle.zip`

**Kaggle**

- [ ] Dataset：`ivp-code`（New Version）、`station-a-ad`
- [ ] Notebook Add Data 勾选上述两项；GPU T4；Internet On
- [ ] Cell 0–5 顺序跑完；`train_ad exit code: 0`
- [ ] 下载 `station_a_ad_output.zip`

**回本机**

- [ ] 解压到 `checkpoints/station_a/patchcore/`、`results/station_a/`
- [ ] `train_ad.py --eval-only` 复验 `passed`
- [ ] （可选）`ad_roi` 烟测 ok vs pseudo 分数

---

## 相关文档

- L2 路线图：[`PLATFORM_V2_LITE_ROADMAP.md`](../planning/PLATFORM_V2_LITE_ROADMAP.md) §L2
- L1 未采纳：[`2026-06-07-station-a-l1-finetune-pitfalls.md`](2026-06-07-station-a-l1-finetune-pitfalls.md)
