# 工位 A — T1 fine-tune / yolo11n A/B 详解与验收结论

**日期**：2026-06-08  
**训练**：本机 `run_t1_local.py`（RTX 3060 6GB，batch=4，50+50 epoch）  
**操作手册**：[`docs/training/STATION_A_T1_LOCAL.md`](../docs/training/STATION_A_T1_LOCAL.md)  
**魔搭踩坑**：[`docs/journal/2026-06-08-station-a-t1-modelscope-pitfalls.md`](../docs/journal/2026-06-08-station-a-t1-modelscope-pitfalls.md)

---

## T1 是什么？

| 代号 | 做什么 | 通俗类比 |
|------|--------|----------|
| **T1-1** | Phase1 `best.pt` 上 **fine-tune 50 epoch** | 老质检员加训，专门减少错题 |
| **T1-2** | **yolo11n** 从 COCO 预训练同规加训 50 epoch | 换一位新人同试卷 A/B 对比 |

**产线安全**：训练全程 **不覆盖** `checkpoints/station_a/best.pt`（Phase1 正式权重），产出在 `checkpoints/station_a/ab/`。

---

## 本机验收结果（2026-06-08）

对比基准：**T0 定版**（Phase1 权重 + per-class conf + dedupe）→ **FN=186, FP=174, passed_fn=True**

| 候选权重 | per-class FN | per-class FP | vs T0 | 是否替换产线 |
|----------|-------------|-------------|-------|-------------|
| **T0 定版**（Phase1） | **186** | **174** | — | **当前产线** ✅ |
| **8n fine-tune v2** | 194 (+8) | 197 (+23) | FN/FP 均变差 | ❌ 不采纳 |
| **11n fine-tune v2** | 226 (+40) | **144 (−30)** | FP 最好但 FN 恶化 | ❌ 不采纳 |

说明：

- 8n 相对 **自身** global conf 基线：FP 216→197（↓8.8%），但 **仍差于 T0 定版**。  
- 11n **误报最低**（144），但 **漏检 +40**，超出 T0 可接受范围。  
- 两者 **均未达到** FP↓40% 北极星；**per-class 阈值仍按 Phase1 标定**，未对新权重重标定。

验收 JSON：

- `results/station_a/hard_cases_8n_finetune_compare.json`  
- `results/station_a/hard_cases_11n_finetune_compare.json`  

---

## 训练完成后你要做什么（清单）

### ✅ 已完成

1. `run_t1_local.py` 正式训练  
2. `eval_t1_finetune_ab.py` 难例对比验收  

### ▶ 建议下一步（按优先级）

| # | 动作 | 命令 / 文档 | 目的 |
|---|------|-------------|------|
| 1 | **保持产线权重不变** | 继续用 Phase1 `best.pt` + T0 后处理 | 当前 T1 未全面优于 T0 |
| 2 | **（可选）对新权重重标定 per-class conf** | `eval_per_class_conf.py --weights checkpoints/station_a/ab/best_11n_finetune_v2.pt` | 11n FP 低，重标定后可能 FN 回落 |
| 3 | **目视难例图** | `results/station_a/hard_cases_*_finetune_per_class/` | 确认 FP/FN 类型（重复框 vs 类间混淆） |
| 4 | **进入 L2 PatchCore** | `docs/journal/2026-06-08-station-a-l2-patchcore-pitfalls.md` | 路线图 Tier2，用 Phase1 YOLO + AD 滤伪 |
| 5 | **T1-3 数据侧**（后续） | crazing / rolled-in_scale 过采样 | 针对纹理类 FN |

### ❌ 现在不要做

- **不要**把 `ab/` 权重直接拷成 `best.pt` 上产线  
- **不要**为 T1 再开魔搭（除非本机 GPU 不可用）

---

## 与 T0 的关系

```text
Phase1 best.pt
    → T0 后处理（dedupe + per-class conf）→ 产线默认
    → T1 fine-tune / 11n A/B → ab/ 候选（本次未采纳）
    → L2 PatchCore 融合 → 在 YOLO 框上滤伪（下一步）
```

---

## 相关文件

| 路径 | 用途 |
|------|------|
| `checkpoints/station_a/ab/best_8n_finetune_v2.pt` | 8n 候选 |
| `checkpoints/station_a/ab/best_11n_finetune_v2.pt` | 11n 候选 |
| `checkpoints/station_a/ab/t1_finetune_ab_manifest.json` | 训练 manifest |
| `explain/yolo_training_losses.md` | box/cls/dfl 损失解释 |
| `explain/detector_family_yolo_rtmdet_dino.md` | 检测器家族对比 |

---

**维护**：若重跑 T1 或重标定 conf，更新「验收结果」表。
