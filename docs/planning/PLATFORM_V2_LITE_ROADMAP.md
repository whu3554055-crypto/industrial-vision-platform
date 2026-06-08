# Platform V2-Lite 落地路线图

**版本**: 1.1  
**日期**: 2026-06-08（工位 A 路径拍板）  
**分支**: `feature/platform-v2-tva`（自 `main` 拉出）  
**状态**: ✅ **Platform V2 第一里程碑**（完整 IVP-CAVE 为 **最终目标**）  
**前置**: Phase 1 收尾（[`PROJECT_ACCEPTANCE.md`](../../PROJECT_ACCEPTANCE.md)）

> ⚠️ **工位 A 执行权威**：[`STATION_A_V2_OPTIMAL_PATH.md`](STATION_A_V2_OPTIMAL_PATH.md) · 日常规则 [`STATION_A_WORK_RULES.md`](../operations/STATION_A_WORK_RULES.md)

> **V2 两阶段拍板**  
> - **第一里程碑**：**V2-Lite**（本文，L0–L5，约 6–8 周）— 先验收 FP/FN、Preset 融合、产线集成。  
> - **最终目标**：**完整 IVP-CAVE**（[`PLATFORM_PHASE_II_CAVE.md`](PLATFORM_PHASE_II_CAVE.md)，L6+）— 双 AD、VLM 结构化判定、记忆库闭环。  
> V2-Lite L5 通过后，再按痛点决定是否启动 L6；两阶段共用 `feature/platform-v2-tva` 分支演进，不另起炉灶。

---

## 1. 定位与关系

| 阶段 | 文档 | 角色 |
|------|------|------|
| **第一里程碑** | **本文 V2-Lite** | L0–L5：去重 + fine-tune/yolo11n + PatchCore + Policy，FP/FN 可验收 |
| **最终目标** | [`PLATFORM_PHASE_II_CAVE.md`](PLATFORM_PHASE_II_CAVE.md) | L6+：双 AD + VLM + 记忆库，对标 TVA 完整能力 |
| [`ALGORITHM_DECISION.md`](../../ALGORITHM_DECISION.md) §10 | 算法拍板（含 YOLOv11 A/B、anomalib） |
| Phase 1 backlog | B 实拍标定、TensorRT、PDF 等，不阻断 V2-Lite |

### 1.1 为什么 V2-Lite

Phase 1 难例根因（[`docs/journal/2026-06-06-station-a-hard-cases.md`](../../docs/journal/2026-06-06-station-a-hard-cases.md)）：

| 痛点 | 主因 | V2-Lite 对策 | 完整 CAVE 增量 |
|------|------|--------------|----------------|
| 过杀 FP=197 | **同类重复框**，非背景误检 | 后处理去重 + PatchCore 滤伪 | + EfficientAD 全图 |
| 漏检 FN=172 | crazing 纹理、类间混淆 | 融合 Policy + 略偏召回 conf Preset | + 全图 AD 补漏 |
| conf 两难 | 0.25 降 FP 但 FN+44 | **融合分 + 三分决策**（OK/NG/REVIEW） | + VLM 工艺语义 |
| 无工艺上下文 | 单一检测分数 | `fusion_trace` + Copilot | + VLM schema + RAG |

**北极星不变**（Pareto：漏检、过杀、换型、可解释、节拍）— 削减双 AD、VLM、三级记忆库的首版实现。

---

## 2. 验收基线与目标

对齐 Phase 1：`conf=0.25`、`iou=0.45`，NEU **test 271 张**。

| 指标 | Phase 1 基线 | V2-Lite 目标 |
|------|-------------|--------------|
| FP（过杀框） | 197 | ↓≥**40%** |
| FN（漏检） | 172 | ↓≥**20%**（或持平 + REVIEW 覆盖） |
| 伪缺陷误报 | 未测 | <5%（`data/processed/ad/pseudo_defect/`） |
| 在线 P95 | YOLO ~10ms | **<80ms**（YOLO + 单 AD） |
| 现场手调 conf | 需要理解扫阈 | **不需要**（Preset 固化，见 §8） |
| 可解释 | 无 | `fusion_metrics.json` + 每框 `fusion_trace` |

证据：`results/station_a/hard_cases.json`、`train_metrics.json`（mAP50≈0.63）

---

## 3. 技术选型（V2-Lite 拍板）

| 层级 | 首选 | 备选 / 不采用 |
|------|------|----------------|
| 检测 | **YOLOv8n**（L1 末 **yolo11n A/B**） | 单独换大模型不解决重复框；RT-DETR 仅实验 |
| 后处理 | 同类 IoU 去重 + 可选 per-class conf | 纯拧 conf 不治本 |
| AD | **anomalib PatchCore**（单级，ROI 优先） | EfficientAD 双跑留完整 CAVE |
| 融合 | `S = w1·S_yolo + w2·S_ad` + Policy | 端到端 VLM 替代全链路 |
| 检后分类（L4 可选） | EfficientNet ROI 二分类 | 与 PatchCore A/B 取优 |
| 配置 | `config/cave_presets.yaml` → `mass_complex_lite` | 现场散落 conf |
| 框架收敛 | **AD 层 all-in anomalib** | 自研 PatchCore 训练逻辑 |
| VLM | **L6 可选**（灰区异步） | L1–L5 不依赖 |

---

## 4. 高 ROI 优化清单（执行顺序）

与里程碑交叉引用；**Tier 0–1 并入 L1**，不必等 AD。

### Tier 0 — 零/近零训练成本（L1 优先）

| # | 项 | 对症 | 预期 | 工作量 |
|---|-----|------|------|--------|
| T0-1 | **同类框 IoU 去重** | 重复框 FP | FP ↓10–20% | 0.5–1 天 |
| T0-2 | **按类 conf 阈值** | FN/FP 类间差异 | 优于全局 conf | 扩展扫阈 |
| T0-3 | soft-NMS / WBF 试验 | inclusion 密集区 | 减漏检/重复框 | 1 天 |
| T0-4 | 复跑 `threshold_sweep.py` | 部署有据 | 标定 Preset 输入 | 已有脚本 |

### Tier 1 — 一次 Kaggle 跑（L1）

| # | 项 | 对症 | 预期 | 工作量 |
|---|-----|------|------|--------|
| T1-1 | **best.pt fine-tune 50ep** | model_fp 为主 | FP ↓20–35% | [`CHANGEOVER.md`](../../docs/operations/CHANGEOVER.md) |
| T1-2 | **yolo11n A/B**（与 T1-1 同批） | 检测力整体提升 | mAP +1–3pt 可能 | 改 `config.yaml` 一行 |
| T1-3 | crazing / rolled-in_scale **过采样或 Copy-Paste** | 纹理 FN | crazing 漏检降 | 数据脚本小改 |
| T1-4 | Top20 **边界样本人工复核** | patches↔inclusion | 减标注噪声 | journal 已列 |

### Tier 2 — V2-Lite 核心（L2–L5）

| # | 项 | 里程碑 |
|---|-----|--------|
| T2-1 | anomalib PatchCore + ok_bank | L2 |
| T2-2 | 融合 Policy + Preset | L3 |
| T2-3 | ROI EfficientNet 二分类（与 PatchCore A/B） | L4 可选 |

### Tier 3 — 有硬件/交付需求再做

B 实拍标定 <0.5px、TensorRT、检验 PDF、DDP、光学选型表 — 见 [`PROJECT_VISION.md`](../../PROJECT_VISION.md) §3。

### 推荐最小三件事（2026-06-08 修订）

1. **WPJO 后处理联合优化**（dedupe × per-class conf，val 搜、test 一次）  
2. **L4 ROI 二阶段分类**（EfficientNet 复核，工业 MVI 标准做法）  
3. **PatchCore + Preset**（REVIEW / B 工位实拍，**非** NEU 重复框主药）

~~fine-tune 50ep 作为「最小三件事」~~ → 降至 **Phase 3 可选**（L1/T1 多次证伪）。详见 [`STATION_A_V2_OPTIMAL_PATH.md`](STATION_A_V2_OPTIMAL_PATH.md)。

---

## 5. YOLOv8 → YOLOv11

### 5.1 结论

- **理论上** YOLO11n 在同参数量下 COCO 指标优于 YOLOv8n，Ultralytics API 一致，`train.py` 读 `config.yaml` 的 `architecture` 字段，**改动成本极低**。
- **实践上** Phase 1 主痛点是重复框与纹理类漏检，**换 backbone 不能替代**去重、fine-tune、AD；但 11n 作为 L1 的 **并行 A/B 实验** ROI 高。
- **默认策略**：L1 保持 `yolov8n` 基线；同数据同 epoch 跑 **yolo11n fine-tune**；回本机后 `analyze_hard_cases.py` + `benchmark.py` 对比 FP/FN/mAP50/ONNX ms，**优胜者写入 Preset**。

### 5.2 A/B 验收表

| 指标 | 8n fine-tune | 11n fine-tune | 采纳条件 |
|------|--------------|---------------|----------|
| FP | 记录 | 记录 | 更低或持平 |
| FN | 记录 | 记录 | 不恶化 >10% |
| mAP50 | 记录 | 记录 | — |
| ONNX mean ms | ~9.5 基线 | 实测 | ≤ Phase1×**1.2** |

### 5.3 配置切换

```yaml
# station_a_defect/config.yaml
model:
  architecture: yolo11n   # A/B 时改为 yolo11n，其余不变
```

```python
# Kaggle fine-tune（与 8n 对照）— 完整 Cell 见 STATION_A_NEU_DET_KAGGLE.md §10
# 本机先：python station_a_defect/scripts/pack_kaggle_upload.py --target all
# Notebook Cell 4：
# !python station_a_defect/scripts/train.py --finetune --config station_a_defect/config.yaml
```

### 5.4 是否上 11s / 11m

3060 有余量可试 **11s**，但 NEU 数据量有限，过拟合风险高于 nano；工业推荐 **11n + AD 检后**，而非单独堆大检测器。

---

## 6. 里程碑（L0–L6）

```mermaid
flowchart TD
    L0[L0 基线锁定 T0] --> P0[Phase0 FP分型]
    P0 --> P1[Phase1 WPJO后处理]
    P1 --> G1{FP≤130?}
    G1 -->|否| P2[Phase2 L4 ROI分类]
    G1 -->|是| L5[L5 产线集成]
    P2 --> G2{FP≤104?}
    G2 -->|是| L5
    G2 -->|否| P3[Phase3 靶向微调可选]
    P3 --> L5
    L2[L2 PatchCore 并行] -.-> L3[L3 REVIEW]
    L3 -.-> L5
    L5 --> L6[L6 VLM 可选 → 完整 CAVE]
```

> 详图与闸门：[`STATION_A_V2_OPTIMAL_PATH.md`](STATION_A_V2_OPTIMAL_PATH.md) §5。

### L0 — 基线锁定（第 1 周，本机）

| 步骤 | 命令 / 动作 | 产出 |
|------|-------------|------|
| L0.1 | `python station_a_defect\scripts\analyze_hard_cases.py --top-k 20` | `hard_cases.json` |
| L0.2 | `python station_a_defect\scripts\threshold_sweep.py` | `threshold_sweep.json` |
| L0.3–L0.4 | `python station_a_defect\scripts\prepare_ad_datasets.py` | ok_bank≥200 + pseudo≥50 |

**验收**：FP=197、FN=172 可复现。

---

### L1 — 检测器迭代（第 1–2 周）

| 步骤 | 执行方 | 说明 |
|------|--------|------|
| L1.1 后处理去重 | AI + 你验收 | `ivp/cave/postprocess.py`：同类 IoU>τ 保留最高 conf |
| L1.2 fine-tune | **你** Kaggle | 已实验 v1/v2 **均未采纳产线** → [`journal/2026-06-07-station-a-l1-finetune-pitfalls.md`](../journal/2026-06-07-station-a-l1-finetune-pitfalls.md)；操作见 [`STATION_A_NEU_DET_KAGGLE.md` §10](../training/STATION_A_NEU_DET_KAGGLE.md) |
| L1.3 yolo11n A/B | **暂停** | fine-tune 两次无效后再试 ROI 低 |
| L1.4 回本机验证 | **你** | [`STATION_A_NEU_DET_KAGGLE.md` §11](../training/STATION_A_NEU_DET_KAGGLE.md)：export ONNX → benchmark → analyze_hard_cases |

**验收**：FP ↓≥25%；FN 恶化 ≤10%；ONNX ms ≤ 基线×1.2。  
**2026-06-07 实测**：L1.1 去重后 FP=187；fine-tune **未达标**，产线保持 Phase 1 权重。

**2026-06-09 实测（L2+L3）**：PatchCore **跑通**；L3 在 FN 约束下 test FP **187→184** → **累计 FP↓40% 改由 T0（per-class conf + 去重扫参）主攻**；L3 代码/Preset **保留**用于 L5 与 B 工位。见 [`journal/2026-06-09-station-a-l3-fusion-pitfalls.md`](../journal/2026-06-09-station-a-l3-fusion-pitfalls.md)。

**▶ 当前执行焦点（P0）**：T0.1–T0.2（`dedupe_iou` 网格 + **per-class conf val 标定**）→ 再视数字决定是否 L4/L5。

---

### L2 — 单 AD（第 3–4 周）

| 步骤 | 说明 |
|------|------|
| L2.1 | `station_a_defect/scripts/train_ad.py`（anomalib PatchCore，ok_bank） |
| L2.2 | `ivp/cave/ad_roi.py`：YOLO crop → AD 分数 |
| L2.3 | 伪缺陷集误报率 |

**验收**：训练链路与 `model.pt` 跑通；伪缺陷阶段指标参考（不阻断 L3/L5）。**FP 压降不以 L2 单模块验收为唯一依据**（见 2026-06-09 结论）。

**本机操作（默认）**：[`docs/training/STATION_A_L2_LOCAL.md`](../training/STATION_A_L2_LOCAL.md)  
**Kaggle 备选**：[`STATION_A_NEU_DET_KAGGLE.md`](../training/STATION_A_NEU_DET_KAGGLE.md) §11  
**踩坑**：[`docs/journal/2026-06-08-station-a-l2-patchcore-pitfalls.md`](../journal/2026-06-08-station-a-l2-patchcore-pitfalls.md)

---

### L3 — 融合与 Policy（第 5 周）

融合规则：

```
S_yolo  = 去重后检测 conf
S_ad    = PatchCore 归一化异常分（越高越异常）
S_final = w1·S_yolo + w2·S_ad

S_final ≥ T_ng  → NG
S_final ≤ T_ok  → OK（含「YOLO 有框 + AD 正常」滤伪）
否则            → REVIEW（复核队列）
```

| 步骤 | 产出 |
|------|------|
| L3.1 | `ivp/cave/fusion.py` |
| L3.2 | `ivp/cave/policy.py` |
| L3.3 | `config/cave_presets.yaml`（`mass_complex_lite`） |
| L3.4 | `station_a_defect/scripts/eval_fusion.py`（val 网格搜 w1/w2/T_ok/T_ng） |

**验收**：累计 FP ↓≥40%；FN ≤ 基线 +15；`results/station_a/fusion_metrics.json`（**先看 `summary`**）。

**本机操作**：[`docs/training/STATION_A_L3_FUSION.md`](../training/STATION_A_L3_FUSION.md)  
**踩坑**：[`docs/journal/2026-06-09-station-a-l3-fusion-pitfalls.md`](../journal/2026-06-09-station-a-l3-fusion-pitfalls.md)

---

### L4 — ROI 二分类（第 6 周，可选）

EfficientNet 真/伪二分类，与 PatchCore **A/B** 比 FP 与 ms，优者写入 Preset。

---

### L5 — 产线集成（第 7–8 周）

| 步骤 | 说明 |
|------|------|
| L5.1 | `orchestrator/production_runners.py` 读 Preset |
| L5.2 | `deploy/inference_server.py` `/inspect/v2` |
| L5.3 | Copilot Tools：`ad_score`、`fusion_trace` |
| L5.4 | 日报 HTML：AD 分 / 融合依据 |

**验收**：`run_pipeline.py` + 假产线 OK/NG 通过；P95 <80ms。

---

### L6 — 升级完整 CAVE（第 9 周+，可选）

| V2-Lite 已有 | 完整 CAVE 增量 |
|-------------|----------------|
| PatchCore ROI | + EfficientAD 全图（T0） |
| Policy 三分 | + Qwen2.5-VL `defect_verdict_v1`（T2） |
| 静态 ok_bank | + 三级记忆库 + 复核闭环（V2.4） |
| `mass_complex_lite` | → `mass_complex` Preset |

详见 [`PLATFORM_PHASE_II_CAVE.md`](PLATFORM_PHASE_II_CAVE.md) §10 里程碑。

---

## 7. 计划新增模块

```
ivp/cave/
├── __init__.py
├── postprocess.py     # 去重、per-class conf
├── ad_roi.py          # anomalib PatchCore 封装
├── fusion.py
└── policy.py

config/cave_presets.yaml
station_a_defect/scripts/train_ad.py
station_a_defect/scripts/eval_fusion.py
```

---

## 8. conf 与 Preset（现场是否还要手调？）

| 阶段 | conf 角色 | 谁设置 |
|------|-----------|--------|
| Phase 1 | 唯一 OK/NG 旋钮 | 人工扫阈拍板 0.25 |
| V2-Lite L1 | 检测输出；可 per-class **val 标定** | `eval_fusion.py` / 扫阈脚本 |
| V2-Lite L3 | 融合项 `S_yolo`；可 **偏低保召回** | `cave_presets.yaml` |
| **现场运维** | 操作员**不拧 conf** | 选 Preset；处理 REVIEW 队列 |

**仍需重标定的时机**（脚本化，非手拧）：换型/SKU、光照漂移、节拍策略变更（调 Policy 阈值）。

闭源商用 AOI 同样内部有 operating point，差异在 **Auto-tune 向导**；V2-Lite 用 **Preset + 周期性 val 标定** 达到同等工程化。

---

## 9. 与商用闭源 TVA 的对照（预期管理）

| 维度 | 商用闭源 TVA/AOI | V2-Lite 完成后 | 完整 CAVE |
|------|-----------------|----------------|-----------|
| 粉尘/重复框过杀 | 成熟 AD + 检后 | ✅ 可接近 | ✅ |
| 纹理漏检 | 多年调参 + 全图 AD | ⚠️ 部分改善 | ✅ |
| 工艺语义 / 审计 | 规则 + 有时 VLM | ⚠️ fusion_trace | ✅ VLM+RAG |
| 换型 UX | 「拍 OK 即可」 | ⚠️ ok_bank + 标定 SOP | ✅ 记忆库 |
| 硬件一体 / SLA | 有 | ❌ 软件基线 | ❌ |
| 节拍 P95<200ms | 视型号 | ✅（无在线 VLM） | ✅ 灰区异步 |

**结论**：固定场景 + 充分 OK 样本 + 定期维护下，**FP/FN 可接近中端商用可用区间**；替代高端 Keyence/Cognex **全场景开箱**不现实。V2-Lite ≈ TVA 范式 **60–70%** 能力；L6 完整 CAVE 缩小工艺语义差距。

---

## 10. Git 分支

```
main
 └── feature/platform-v2-tva
      └── feature/v2-lite-l1
           └── feature/v2-lite-ad-fusion
                └── feature/v2-lite-integrate
```

---

## 11. 协作分工

| 类型 | 执行方 |
|------|--------|
| `ivp/cave/`、Preset、eval 脚本 | Cursor Agent |
| Kaggle 训练、权重回传、benchmark | **用户** |
| ok_bank / pseudo_defect / golden_set | **用户**（AI 给命令） |
| 算法大改 | 先更新 `ALGORITHM_DECISION.md` §10 |

---

## 12. 风险

| 风险 | 缓解 |
|------|------|
| AD 域外泛化差 | pseudo_defect 集 + 换型重训 ok_bank |
| 融合权重难调 | val 网格搜，写入 Preset |
| yolo11n ONNX 兼容性 | A/B 必跑 benchmark，不达标保留 8n |
| 与完整 CAVE 文档混淆 | 本文 = **V2-Lite 默认**；CAVE = L6+ |

---

## 13. 相关文档

| 文档 | 关系 |
|------|------|
| [`PLATFORM_PHASE_II_CAVE.md`](PLATFORM_PHASE_II_CAVE.md) | 完整版上位规划 |
| [`ALGORITHM_DECISION.md`](../../ALGORITHM_DECISION.md) §10 | 算法拍板 |
| [`ROADMAP.md`](../../ROADMAP.md) | 里程碑勾选 |
| [`CHANGEOVER.md`](../../docs/operations/CHANGEOVER.md) | L1 fine-tune |
| [`docs/journal/2026-06-06-station-a-hard-cases.md`](../../docs/journal/2026-06-06-station-a-hard-cases.md) | 痛点证据 |
| 本地 `CURSOR_START.md` §6.1 / §8 | **L0 可执行命令**、新对话模板（不入 Git） |

---

## 14. Cursor 协作与 L0 可执行步骤（省 token）

> 本地副本与阶段首条消息模板见 **`CURSOR_START.md` §6.1、§8**（`.gitignore`，换机需自行维护或从本文复制）。

### 14.1 协作原则

- **一个对话 = 一个里程碑**；验收后再开新对话。
- 首条消息：`读 CURSOR_START + L[X] 节 + 一句话任务`。
- **AI 不代跑脚本**：只修代码 + 给 PowerShell 命令；你本机/线上执行（见 `PROJECT_PRINCIPLES.md` §3）。
- 回话只贴 **FP、FN、mAP50、ONNX ms** 四元组，或报错末 15 行。
- 每完成一阶段：更新 `CURSOR_START.md` §3「当前焦点」。

### 14.2 L0 本机命令（完整可复制）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# --- 前置检查（缺则先补）---
Test-Path checkpoints\station_a\best.pt          # 须 True
Test-Path data\processed\neu_det\data.yaml       # 须 True
# 数据缺失：python station_a_defect\scripts\prepare_neu_det.py --skip-download
#           python station_a_defect\scripts\verify_dataset.py

# --- L0 主流程 ---
python station_a_defect\scripts\analyze_hard_cases.py --split test --top-k 20
python station_a_defect\scripts\threshold_sweep.py

# --- 验收读数 ---
(Get-Content results\station_a\hard_cases.json | ConvertFrom-Json).total_fp   # 目标 197
(Get-Content results\station_a\hard_cases.json | ConvertFrom-Json).total_fn   # 目标 172
```

| 产出 | 路径 |
|------|------|
| 难例指标 | `results/station_a/hard_cases.json` |
| Top20 图 | `results/station_a/hard_cases/` |
| 扫阈网格 | `results/station_a/threshold_sweep.json` |

### 14.3 各阶段新对话首条（摘要）

| 阶段 | 首条要点 |
|------|----------|
| L0 | 基线已复现 → 要 ok_bank 抽样脚本 |
| L1.1 | 实现 `postprocess.py` 去重 |
| L1 训完 | 贴 8n/11n 四元组，问是否采纳 11n |
| L2 | `train_ad.py` + `ad_roi.py` |
| L3 | `fusion` + `policy` + `eval_fusion` |
| L5 | orchestrator + `/inspect/v2` |
| L6+ | 读 CAVE 文档，单项启动 |

完整模板见 `CURSOR_START.md` §8.3。
