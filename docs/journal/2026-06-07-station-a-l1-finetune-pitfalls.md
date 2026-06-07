# 工位 A：L1.2 YOLO fine-tune 踩坑（v1 / v2 均未采纳）

**日期**：2026-06-07  
**分支**：`feature/platform-v2-tva`  
**起点权重**：Phase 1 Kaggle 100 epoch `checkpoints/station_a/best.pt`（yolov8n）  
**产线阈值**：conf=**0.25**、iou=**0.45**；L1.1 后处理去重 dedupe_iou=**0.4**（默认开启，无需手操）  
**脚本**：`station_a_defect/scripts/train.py --finetune`、`analyze_hard_cases.py`  
**Kaggle 手册**：[`STATION_A_NEU_DET_KAGGLE.md` §10–§11](../training/STATION_A_NEU_DET_KAGGLE.md)

---

## 背景（L0 / L1.1 基线）

| 阶段 | test FP | test FN | 说明 |
|------|---------|---------|------|
| L0 基线 | **197** | **172** | Phase 1 旧权重，`--no-dedupe` |
| L1.1 去重 | **187** | **177** | 同上权重，默认 `dedupe=True`（τ=0.4） |

难例根因见 [`2026-06-06-station-a-hard-cases.md`](2026-06-06-station-a-hard-cases.md)：过杀多为**同类重复框** + 少量纹理漏检；路线图 L1.2 期望 fine-tune 再压 FP。

**L1 总验收目标**（相对 L0 FP=197）：FP ↓≥25%（≤148）；FN 恶化 ≤10%（≤189）。

---

## 实验 v1（失败 — FP 暴涨）

| 项 | 设置 |
|----|------|
| 超参 | `finetune`: epochs=50, lr0=**0.001**, 仍用全量 **mosaic=1.0 / mixup=0.1** |
| Kaggle | Cell 2 从 `station-a-best-pt` 拷 Phase 1 `best.pt` → `WORK/checkpoints/station_a/best.pt` |
| 命令 | `train.py --finetune` |

| 指标 | val | test（dedupe=True） | test（--no-dedupe） |
|------|-----|---------------------|---------------------|
| mAP50 | **0.614** | — | — |
| FP / FN | — | **210 / 173** | 216 / 172 |
| 预测框 | — | 641（去重删 7） | 648 |

**现象**：预测框总数 629→648，模型更「爱报」；val mAP50 从 Phase 1 ~0.625 **下降**。

**根因归纳**：

1. **lr0=0.001 偏大**，50 epoch 把检测头推「过活」。
2. **fine-tune 仍走全量增强**（mosaic/mixup），分布漂移，易多框。
3. **未 freeze backbone**，破坏已收敛特征。
4. val mAP 与 test FP **不同向** — 不能只看 val 采纳权重。

---

## 实验 v2（保守超参 — 仍不采纳）

| 项 | 设置 |
|----|------|
| 超参 | epochs=**30**, lr0=**0.0003**, mosaic=**0**, mixup=**0**, **freeze=10**, patience=**10** |
| run name | `neu_det_finetune_v2`（config + `train.py` 读 `training.finetune.*`） |
| Kaggle | 重传 `ivp_code.zip`；Cell 0–4 重跑；`WEIGHTS_SRC` 仍为 Phase 1 旧 best.pt |

**Kaggle 训练日志（关键）**：

```
EarlyStopping: Best results observed at epoch 1, best model saved as best.pt.
11 epochs completed ...
```

含义：**第 1 epoch 在 val 上最好**，后续训练无改善；保存权重≈起点附近。

| 指标 | val（train_metrics.json） | test（dedupe=True） |
|------|---------------------------|---------------------|
| mAP50 | **0.604** | — |
| precision / recall | 0.692 / 0.670 | — |
| FP / FN | — | **200 / 180** |
| 预测框 | — | 624（去重删 10） |

**对比 L1.1 最优（旧权重+去重 FP=187）**：v2 **FP 多 13、FN 多 3** — 仍劣于不 fine-tune。

---

## 操作层面踩坑（Notebook / 权重 / 指标）

### 1. 「保留 L1.1 去重」无需手操

去重写在 `config.yaml` → `evaluation.postprocess` 与 `ivp/cave/postprocess.py`。  
跑 `analyze_hard_cases.py` **不要加** `--no-dedupe` 即为产线口径。

### 2. 起点权重来自 Dataset，不是 ivp_code.zip

Cell 2 必须：

```python
shutil.copy2(WEIGHTS_SRC, WORK / "checkpoints/station_a/best.pt")
```

`ivp_code.zip` 打包**跳过** `checkpoints/`。若误把 v1 失败权重上传覆盖 `station-a-best-pt`，全程在错权重上训。  
**核实**：本机与 Kaggle 对 `best.pt` 做 **MD5** 一致。

### 3. Cell 4 命令

```python
os.chdir(WORK)
!python station_a_defect/scripts/train.py --finetune
```

`--config station_a_defect/config.yaml` **可省略**（默认即该路径）。  
日志应出现 `neu_det_finetune_v2`、`lr0: 0.0003`、`mosaic: 0.0`、`freeze: 10`。

### 4. mAP50 不在 hard_cases.json

| 指标 | 来源 |
|------|------|
| test FP / FN | `results/station_a/hard_cases.json`（`analyze_hard_cases.py`） |
| val mAP50 | Kaggle 输出 **`train_metrics.json`** → `"metrics/mAP50(B)"`；或本机 `YOLO(...).val(...)` |

### 5. 训完勿直接覆盖产线 best.pt

先拷到 `best_finetune_v2.pt`，跑 L1.4 对比 Phase 1 旧权重，**通过再替换**。

### 6. EarlyStopping @ epoch 1

说明 **NEU 上从 Phase 1 权重继续 fine-tune 很难提升 val**；再调 lr/epoch ROI 低，应转 **L2 PatchCore AD** 滤伪。

---

## 拍板结论

| 决策 | 内容 |
|------|------|
| **产线 YOLO 权重** | 维持 **Phase 1 旧 best.pt**（已回滚确认） |
| **后处理** | 维持 **L1.1 同类 IoU 去重**（τ=0.4） |
| **fine-tune v1/v2** | **不采纳**；权重可留 `best_finetune_v*_reject.pt` 作对照 |
| **L1.3 yolo11n A/B** | **暂停**（同数据 fine-tune 已两次无效，换 backbone ROI 低） |
| **下一步** | **L2 PatchCore AD**（在 YOLO+去重之上再压 FP） |

当前产线最优 test（271 张，conf=0.25，dedupe=True）：**FP≈187，FN≈177**。

---

## 改动记录（仓库）

| 提交 / 文件 | 说明 |
|-------------|------|
| `bbbec1b` | `training.finetune` v2 超参；`train.py` 独立读 finetune mosaic/freeze |
| `9e41bdf` | L1.1 `ivp/cave/postprocess.py` + 产线接入 |

---

## 相关文档

- 难例与阈值：[`2026-06-06-station-a-hard-cases.md`](2026-06-06-station-a-hard-cases.md)
- Kaggle 操作：[`STATION_A_NEU_DET_KAGGLE.md` §10–§11](../training/STATION_A_NEU_DET_KAGGLE.md)
- V2 路线：[`PLATFORM_V2_LITE_ROADMAP.md`](../planning/PLATFORM_V2_LITE_ROADMAP.md) L1–L2
