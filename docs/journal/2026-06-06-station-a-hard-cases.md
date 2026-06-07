# 工位 A 难例复盘（test 集 Top 20）

**日期**：2026-06-06  
**权重**：`checkpoints/station_a/best.pt`（Kaggle 100 epoch YOLOv8n）  
**脚本**：`station_a_defect/scripts/analyze_hard_cases.py`  
**产线默认阈值**（已写入 `station_a_defect/config.yaml`）：conf=**0.25**、iou=**0.45**

---

## 阈值对比（test 集 271 张）

| 指标 | A：扫阈最优 mAP50<br>conf=0.15, iou=0.55 | B：产线默认<br>conf=0.25, iou=0.45 | 变化 |
|------|------------------------------------------|-------------------------------------|------|
| val mAP50（扫阈） | **0.656** | 0.625 | −0.031 |
| 预测框总数 | 890 | **629** | −29% |
| 漏检 FN | **128** | 172 | +44 |
| 过杀 FP | 414 | **197** | **−52%** |
| 有错图 / 总图 | 202 / 271 | **171 / 271** | −31 张 |

匹配规则：同类 + IoU≥0.5 算命中；未命中 GT→漏检，未命中预测→过杀。

**结论**：A 偏**召回**（漏检少、mAP 高），但过杀多为同一缺陷的**重复框**；B 偏**过杀控制**，有错图更少，适合人工复检成本高的产线。  
**拍板**：产线部署采用 **B（0.25 / 0.45）**；若现场反馈漏检多，可降至 conf **0.20** 并加后处理去重框。

### 命令

```powershell
# A — 扫阈最优 mAP50（分析用，非部署默认）
python station_a_defect\scripts\analyze_hard_cases.py --use-sweep-best --top-k 20

# B — 产线默认（读 config.yaml：0.25 / 0.45）
python station_a_defect\scripts\analyze_hard_cases.py --top-k 20
```

### Top 难例变化（摘要）

| 现象 | A（0.15） | B（0.25） |
|------|-----------|-----------|
| 榜首 | crazing_20（FN3+FP7） | inclusion_27（FN3+FP7） |
| crazing_20 过杀 | FP **7** | FP **4** |
| 纯漏检样例 | 较少 | 增多，如 inclusion_287（**FN4, FP0**） |

B 下难例更多暴露**真漏检**（crazing / inclusion 密集区），而非重复框。

---

## Top 3 难例（详见可视化）

| 排名 | 图片 | 漏检 | 过杀 | 说明 |
|------|------|------|------|------|
| 1 | `crazing_20_...jpg` | 3 | 7 | crazing 多框重复 + 1 处 patches 漏检 |
| 2 | `inclusion_27_...jpg` | 2 | 7 | inclusion 密集小目标，重复检测为主 |
| 3 | `scratches_228_...jpg` | 2 | 6 | **类间混淆**：GT 为 pitted_surface/patches，预测 inclusion |

可视化目录：`results/station_a/hard_cases/`（绿=GT，橙=命中，红=过杀，橙红=漏检）

---

## 根因归纳

### 1. 过杀多为「重复框」，不是背景误检

Top 20 中大量 FP 类别与 GT **相同**（如 7 个 crazing FP 对 3 个 crazing GT）。  
原因：**conf=0.15 偏低** → 同一缺陷被多个框覆盖；NEU 标注常为一区域一框，与 YOLO 多 proposal 不对齐。

**产线建议**：部署 conf 用 **0.25–0.35**（`threshold_sweep` 中 mAP50 仍 ≥0.62），可显著压重复框。

### 2. 漏检集中在纹理类

- **crazing**（龟裂）：纹理细、对比度低，Top 20 中占 **8 张**
- **rolled-in_scale** / **inclusion**：次之
- 部分 **patches / pitted_surface** 与 scratches/inclusion 混淆（见 #3）

### 3. 类间混淆（真难例）

`scratches_228`：GT 为 pitted_surface + patches，模型预测 inclusion/scratches → 需增样或 fine-tune 边界样本。

---

## 改动与产出

```powershell
python station_a_defect\scripts\analyze_hard_cases.py --split test --top-k 20
```

| 产出 | 路径 |
|------|------|
| 指标 JSON | `results/station_a/hard_cases.json` |
| 标注对比图 ×20 | `results/station_a/hard_cases/01_*.jpg` … |

---

## 后续迭代建议

1. ~~部署阈值拍板~~ → 已采用 **conf=0.25, iou=0.45**（见 `config.yaml`）
2. **重标/复核**：Top 20 图中 patches↔inclusion 边界样本人工看一遍
3. **训练**：对 crazing/rolled-in_scale 过采样或单独加数据增强（低对比度）
4. ~~**后处理**：同类框 IoU 去重~~ → 已完成 L1.1（[`2026-06-07-station-a-l1-finetune-pitfalls.md`](2026-06-07-station-a-l1-finetune-pitfalls.md) 含 L1 收口）
5. **L2 AD**：YOLO fine-tune v1/v2 均未采纳产线；下一步 PatchCore 滤伪（见 V2-Lite L2）

---

## Phase 1 ROADMAP

- [x] 漏检/过杀样例分析
- [x] 难例 Top 20 可视化 + JSON
