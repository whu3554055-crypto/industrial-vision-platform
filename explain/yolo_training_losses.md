# YOLO 训练三项损失：box_loss / cls_loss / dfl_loss

**适用**：本项目 Ultralytics YOLOv8n / YOLO11n（`station_a_defect/scripts/train.py`）  
**场景**：NEU 表面缺陷六类检测，终端 epoch 行常见 `box_loss  cls_loss  dfl_loss`

---

## 一句话

| 损失 | 字面 | 训练在学什么 |
|------|------|-------------|
| **box_loss** | 框损失 | 框 **位置、大小** 准不准 |
| **cls_loss** | 分类损失 | **哪一类** 缺陷（crazing / inclusion …） |
| **dfl_loss** | 分布焦点损失 | 框边界的 **精细定位**（比传统 IoU 更稳） |

三者加权和为总损失；**数值越小通常越好**，但要在 **val mAP** 和 **test FN/FP** 上看部署价值。

---

## 通俗类比（质检车间）

把每张图想成「找缺陷并贴标签」：

| 损失 | 类比 |
|------|------|
| **box_loss** | 红框是否 **框在缺陷上**、大小是否合适 —— 「框歪了 / 框太大太小」 |
| **cls_loss** | 标签是否贴对 —— 「把划痕标成麻点」 |
| **dfl_loss** | 用 **尺子细调** 框的四条边 —— 「框大致对了，但边缘还要对齐 1～2 像素」 |

T1 fine-tune 时 **freeze backbone 10 层**：先少动「眼睛」（特征），多调 **cls + box 头**，避免 FP 暴涨。

---

## 技术含义（本项目 YOLO 检测头）

### box_loss（CIoU / 类似边界回归）

- 预测框与 GT 框的几何误差（中心、宽高、重叠）。  
- **高**：框偏、漏对齐 → test 上 **FN↑** 或 **FP↑**（框到背景上）。  
- **T1 观察**：fine-tune 若 box_loss 降但 FP 升，常见是 **重复框 / 类间混淆**，不全是 box 问题（T0 去重仍需要）。

### cls_loss（BCE / 多类分类）

- 每个 anchor/网格点对六类 + 背景的分类误差。  
- **高**：类标不准 → **inclusion↔patches** 等混淆，journal 难例里常见。  
- **与 conf 关系**：cls 学的是「像哪类」；部署时 **per-class conf** 是后处理门槛，两层配合。

### dfl_loss（Distribution Focal Loss，DFL）

- YOLOv8+ 用 **分布** 表示框每条边到参考点的距离，比直接回归 4 个数更稳。  
- **高**：边界模糊、小目标、低对比度缺陷（如 **crazing 细纹**）定位抖。  
- **低**：框边更 crisp；对 **小缺陷、mAP50-95** 帮助通常比 mAP50 明显。

---

## 训练日志里怎么读

典型 epoch 行（Ultralytics）：

```text
Epoch  gpu_mem  box_loss  cls_loss  dfl_loss  Instances  Size
 25/50    2.1G    0.82      0.45      1.12       128     640
```

| 现象 | 可能含义 | 建议 |
|------|----------|------|
| 三项 **平稳下降** 后平台 | 正常收敛 | 看 val mAP50、test FN/FP |
| **cls_loss 不降** | 类间难例、标注噪声 | T1-4 人工复核边界样本 |
| **box/dfl 降、cls 升** | 框更 aggressive、类乱 | 检查 FP 是否涨（重复框） |
| 训练 loss 低、**test FP 仍高** | 过拟合或后处理不匹配 | T0 去重 + 重标定 per-class conf |
| **OOM** | batch 过大 | `run_t1_local.py --batch-size 2` |

**不要**单独用 loss 数值替代 `analyze_hard_cases --compare`：部署验收是 **FN/FP @ test**，不是 loss 最小。

---

## 8n vs 11n 本次 T1（参考）

|  Run | val mAP50 | 说明 |
|------|-----------|------|
| 8n fine-tune | ~0.608 | 与 Phase1 接近 |
| 11n fine-tune | ~0.622 | val 略高，但 test FN 更差（权重分布/标定未对齐） |

val mAP 升 ≠ test FN/FP 必然改善 —— 须走 **同一套 T0 后处理** 验收。

---

## 相关文档

- [`station_a_t1_explanation.md`](station_a_t1_explanation.md) — T1 验收结论  
- [`detector_family_yolo_rtmdet_dino.md`](detector_family_yolo_rtmdet_dino.md) — 换检测器是否更优  
- [`docs/journal/2026-06-07-station-a-l1-finetune-pitfalls.md`](../docs/journal/2026-06-07-station-a-l1-finetune-pitfalls.md) — L1 fine-tune 历史踩坑
