# 工位 A V2 最优路径（2026-06-08 拍板）

**状态**：✅ **当前执行权威**（优先于旧 Tier1「fine-tune 优先」叙述）  
**分支**：`feature/platform-v2-tva`  
**关联**：[`ALGORITHM_DECISION.md`](../../ALGORITHM_DECISION.md) §10 · [`STATION_A_WORK_RULES.md`](../operations/STATION_A_WORK_RULES.md) · [`PLATFORM_V2_LITE_ROADMAP.md`](PLATFORM_V2_LITE_ROADMAP.md)

---

## 1. 为何改道（T1 / 魔搭 / L3 合订结论）

| 日期 | 尝试 | 结果 | 教训 |
|------|------|------|------|
| 2026-06-07 | L1 fine-tune v1/v2 | test FP↑ | NEU 上 blind fine-tune 易过杀 |
| 2026-06-08 | 魔搭 T1 + `.venv-ms` | 环境成本高 | DSW 系统 Python 与 YOLO 栈冲突；**本机 `.venv` 为默认** |
| 2026-06-08 | 本机 T1 8n/11n 50ep | 8n FN194 FP197；11n FN226 FP144 | **未 beat T0**；11n 冷启动伤 FN；**旧 per-class 评新权重无效** |
| 2026-06-09 | L3 PatchCore 融合 | FP 187→184 | ROI AD **分不开** TP 与 FP（框均在缺陷纹理上） |

**根因（NEU test）**：FP 主因 = **同类重复框 + 类间混淆**，不是背景误检、不是缺假缺陷图。

**行业对齐**：成熟产线 MVI / Anomalib 工业案例 / 2026 制造 CV 实践 → **两阶段（检测 + ROI 复核）+ val 联合标定 + shadow 换权重**，而非反复 blind fine-tune。

---

## 2. 北极星与基线（统一口径）

| 项 | 值 |
|----|-----|
| **验收集** | NEU test 271 张，604 GT 框 |
| **产线基线（T0 定版）** | Phase1 `best.pt` + dedupe + per-class conf → **FN=186, FP=174, passed_fn=True** |
| **FP 目标** | ≤ **104**（较 T0 FP174 ↓40%）；阶段性闸门 FP≤130（↓25%） |
| **FN 硬 cap** | ≤ **196**（186 + `max_fn_increase` 10） |
| **节拍** | YOLO ONNX ~10ms；YOLO+AD P95 **<80ms** |
| **检测器** | **锁定 YOLOv8n Phase1**（`checkpoints/station_a/best.pt`） |

---

## 3. 架构拍板（A～E）

| ID | 决策 | 状态 |
|----|------|------|
| **A** | 产线检测器锁定 **v8n Phase1**；11n/RTMDet/DINO **不进入主路径** | ✅ |
| **B** | 北极星基线用 **T0（174/186）**，非裸 Phase1（197/177） | ✅ |
| **C** | 主杠杆：**后处理 WPJO → L4 ROI 分类**；fine-tune 降为 Phase 3 **可选** | ✅ |
| **D** | **WPJO** 为换权重/后处理的 **硬流程** | ✅ |
| **E** | L2/L3：**REVIEW + 架构 + B 工位实拍**；**不绑** NEU FP↓40% | ✅ |

---

## 4. WPJO（Weight × Postprocess Joint Optimization）

**任何**新权重或后处理变更，必须：

```text
1. val：联合搜索 dedupe_iou × per_class conf[6 类]
       约束 FN ≤ baseline_FN + max_fn_increase
       目标 min FP
2. 写入 preset / experiment_card.json（阈值与权重绑定）
3. test：analyze_hard_cases --compare 仅跑一次（禁止 test 调参）
4. passed_fn && FP 改善 → 方可进 shadow；shadow 通过 → 方可换 best.pt
```

详见 [`STATION_A_WORK_RULES.md`](../operations/STATION_A_WORK_RULES.md) §2。

---

## 5. 执行阶段（有闸门）

```mermaid
flowchart TD
    P0[Phase 0 FP 分型] --> P1[Phase 1 WPJO 后处理]
    P1 --> G1{FP ≤ 130?}
    G1 -->|是| P5[Phase 5 L5 集成]
    G1 -->|否| P2[Phase 2 L4 ROI 分类]
    P2 --> G2{FP ≤ 104 且 passed_fn?}
    G2 -->|是| P5
    G2 -->|否| P3[Phase 3 靶向数据 + 8n 微调可选]
    P3 --> WPJO[必须 WPJO 重标定]
    WPJO --> G2
    PAR[Phase 4 L2/L3 并行] -.-> P5
```

### Phase 0 — FP 分型（~0.5 天）

- 从 `hard_cases` 可视化将 FP 分为：**重复框 / 类间混淆 / 其他**
- 产出：`results/station_a/fp_taxonomy.json` 或 journal 表
- **闸门**：重复+错类 >70% → 确认不走「再训大模型」主线

### Phase 1 — 后处理联合优化（1～2 天，P0 最高 ROI）

- **权重不变**（Phase1 best.pt）
- 联合扫 `dedupe_iou` × per-class conf；可选 T0-3 soft-NMS/WBF
- 脚本目标：`eval_postprocess_joint.py`（待实现）
- **闸门**：test FP≤130 → 可部分收口；否则 Phase 2

### Phase 2 — L4 ROI 检后分类（2～3 天）

- YOLO 高召回（predict min_conf=0.01）+ dedupe 后，对 ROI 训 **EfficientNet-B0**
- 训练样本：**val** 上 FP/FN 错例（禁 test 泄漏）
- 仍走 WPJO（分类器阈值纳入 val 搜索）
- **闸门**：FP≤104 且 passed_fn → **L1 检测层收口**，进 L5

### Phase 3 — 可选：靶向数据 + 8n 微调

- **仅** Phase 1+2 闸门未过时考虑
- T1-3 Copy-Paste（crazing / rolled-in_scale）；**禁止** 11n COCO 冷启动
- 8n from Phase1；`grad_accum=4` 等效 batch16；训完 **必须 WPJO 全量重标定**
- **闸门**：全面优于 T0 才替换权重；否则 **永久放弃 NEU fine-tune 主线**

### Phase 4 — 并行：L2 PatchCore + L3 Fusion

- **角色**：OK-bank AD、三分决策 **REVIEW**、B 工位粉尘/反光
- **不是** NEU 重复框 FP 的主药（见 L3 journal）
- 不以 NEU FP↓40% 作为 L3 唯一通过条件

### Phase 5 — L5 产线集成

- shadow 双路 ≥2 周（或本机模拟：双 manifest 对比 override 率）
- 更新 `inference_backend` / orchestrator preset
- ONNX benchmark 回归

---

## 6. 借鉴的开源 / 工业实践

| 来源 | 借鉴点 | IVP 落地 |
|------|--------|----------|
| 产线 MVI 部署 | 两阶段检测+复核、shadow mode | Phase 2 L4；WORK_RULES §4 |
| Anomalib 工业案例 | OK-bank AD、灰区 REVIEW | L2/L3 定位调整 |
| Roboflow / MLOps | experiment_card 绑定权重+阈+指标 | WORK_RULES §3 |
| AGSSP / TAO | 域预训练再检测 | ** backlog**；非当前 Phase |
| NVIDIA DeepStream | 固定镜像、模型版本化 | 本机 `.venv`；云上用 Docker 非 pip 补丁 |

---

## 7. 暂停 / 禁止清单

| 禁止 | 原因 |
|------|------|
| 无 WPJO 换 `best.pt` | T1 过失 |
| 用 Phase1 per-class 评新权重 | 验收无效 |
| 11n / RTMDet / DINO 主路径 | 不碰重复框；成本高 |
| 指望 ROI PatchCore 压 NEU 重复框 FP | L3 实测 ad_score 饱和 |
| L3 纯 min FP 无 FN cap | FN 288 教训 |
| 魔搭系统 pip numpy/opencv | 环境踩坑 journal |
| 只看 val mAP 采纳 | L1 journal |
| GAN / 大改 pseudo 救 NEU FP | 不对症 |

---

## 8. 文档索引

| 文档 | 用途 |
|------|------|
| [`STATION_A_WORK_RULES.md`](../operations/STATION_A_WORK_RULES.md) | **日常必遵守规则** |
| [`STATION_A_T1_LOCAL.md`](../training/STATION_A_T1_LOCAL.md) | T1 本机（Phase 3 可选时） |
| [`explain/station_a_t1_explanation.md`](../../explain/station_a_t1_explanation.md) | T1 验收数字 |
| [`2026-06-08-station-a-t1-modelscope-pitfalls.md`](../journal/2026-06-08-station-a-t1-modelscope-pitfalls.md) | 魔搭踩坑 |
| [`2026-06-09-station-a-l3-fusion-pitfalls.md`](../journal/2026-06-09-station-a-l3-fusion-pitfalls.md) | L3 踩坑 |

---

**维护**：Phase 闸门通过或策略变更时，更新 §5 状态并同步 `ALGORITHM_DECISION.md` §10。
