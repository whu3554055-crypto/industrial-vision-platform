# 工位 A（Station A）— T0 后处理与验收指标详解

**分支**：`feature/platform-v2-tva`  
**里程碑**：V2-Lite T0（L1 后处理，零/近零训练成本）  
**相关 commit**：`7d9a1cb`（标定 + 难例对比）、`682ccb9`（产线接入 per-class conf）  
**详细操作手册**：[`docs/training/STATION_A_T0_PER_CLASS_CONF.md`](../docs/training/STATION_A_T0_PER_CLASS_CONF.md)

---

## 概述

**产线 A** 是五工位质检线里的第一个岗位：**看金属冲压件表面有没有缺陷**。

通俗类比：流水线上第一位质检员，拿着「缺陷识别手册」（YOLO 模型）逐张看图——发现划痕、麻点、夹杂等就判 **NG（不合格）**，没有就 **OK**。

产线代码入口：

| 场景 | 入口 |
|------|------|
| 五工位串联 | `orchestrator/run_production_line.py` → `production_runners.run_station_a` |
| 队列 / ONNX 服务 | `ivp/inference_backend.py` → `create_backend` |
| 本机单图推理 | `station_a_defect/scripts/infer.py` |
| 难例统计与验收 | `station_a_defect/scripts/analyze_hard_cases.py --compare` |

---

## T0 是什么？

**T0** = V2-Lite 里**几乎不重新训练**就能做的后处理优化，当前工位 A 已落地两项：

| 代号 | 做什么 | 通俗类比 |
|------|--------|----------|
| **T0-1** | 同类框 IoU 去重（`dedupe_iou=0.4`） | 同一道划痕报了两次警 → 只记一次，留最确信的那条 |
| **T0-2** | 按类 conf 阈值（per-class conf） | 划痕、麻点、夹杂各设不同「报警灵敏度」，不再一刀切 |

**核心思路**：不靠把全局 conf 拧来拧去，而是用规则压误报，同时尽量别多漏检。

推理顺序（标定、难例分析、产线三者一致）：

1. YOLO `predict(min_conf=0.01)` — 先尽量多捞候选框  
2. **T0-1** 同类 IoU 去重  
3. **T0-2** 按类阈值过滤 — 每类只保留 conf ≥ 该类门槛的框  

配置见 `station_a_defect/config.yaml` → `evaluation.postprocess` / `evaluation.per_class_conf`。

---

## T0 预期（验收标准）

在 NEU **test 集（271 张图）**上，与「全局 conf=0.25 + 去重」**基线**对比。

| 验收项 | 含义 | 通俗类比 |
|--------|------|----------|
| **passed_fn** | 漏检 FN ≤ 基线 FN + `max_fn_increase`（当前 +10） | 该抓的错题不能明显变多 |
| **passed_fp_40pct** | FP ≤ 基线 × 60%（误报至少降 **40%**） | 乱扣分要砍掉接近一半 |
| **passed_fp_any** | FP 至少低于基线 | 至少要有改善 |

**北极星**（见 [`PLATFORM_V2_LITE_ROADMAP.md`](../docs/planning/PLATFORM_V2_LITE_ROADMAP.md)）：在 FN 可控的前提下尽量压 FP。

文档也明确：**单靠 T0 后处理很难达到 FP↓40%**；T0 收口后通常进入 **T1 fine-tune / yolo11n A/B** 等训练杠杆。

---

## 你跑出来的指标（2026-06 本机验收）

整次对比在 **604 个真实缺陷框（GT）** 上统计（`analyze_hard_cases.py --compare`）。

### 基线（老办法：全局 conf=0.25 + 去重）

| 指标 | 值 | 什么意思 |
|------|-----|----------|
| **FN** | **177** | 漏检：有缺陷但模型没框出来 |
| **FP** | **187** | 误报：多框了、框错了，或重复框（去重后仍算误报） |

### Per-class（新办法：按类阈值 + 去重，产线默认）

| 指标 | 值 | 什么意思 |
|------|-----|----------|
| **GT** | **604** | 测试集上标注的真实缺陷框总数 |
| **Pred** | **592** | 后处理完成后保留下来的预测框总数 |
| **FN** | **186** | 漏检，比基线 **+9** |
| **FP** | **174** | 误报，比基线 **−13**（约 **↓7.0%**） |

### 对比摘要（`hard_cases_compare.json`）

| 字段 | 结果 | 解读 |
|------|------|------|
| **fn_cap** | **187** | 允许 FN 上限 ≈ 基线 177 + 10 |
| **passed_fn** | **True** ✅ | 186 ≤ 187，漏检在可接受范围内 |
| **passed_fp_40pct** | **False** ❌ | FP 只降 7%，远未到「砍 40%」 |
| **delta** | FN+9 / FP−13 | 少 13 个误报，多 9 个漏检 — 典型权衡 |

终端一行示例：

```text
COMPARE: baseline FN=177 FP=187 | per_class FN=186 FP=174 | delta FN+9 FP-13 (FP↓7.0%) | fn_cap=187 passed_fn=True passed_fp_40pct=False
```

### 当前定版阈值（config）

| 类 | conf 阈值 |
|----|-----------|
| crazing | 0.30 |
| scratches | 0.35 |
| pitted_surface | 0.20 |
| inclusion / patches / rolled-in_scale | 0.25 |

---

## 一句话总结

| 概念 | 说明 |
|------|------|
| **产线 A** | 表面缺陷检测岗，YOLO + 后处理判 OK/NG |
| **T0** | 去重 + 按类设门槛，不重训就调报警规则 |
| **T0 预期** | 少误报、漏检不能恶化太多；理想是 FP 大降 |
| **本次结果** | 误报 187→174 ✅ 有改善；漏检 177→186 ✅ 在上限内；**FP↓40% 未达成** → 下一步 **T1 训练**（见 [`station_a_t1_explanation.md`](station_a_t1_explanation.md)） |

T1 已于 2026-06-08 本机完成；**产线仍用 Phase1 best.pt + T0**，T1 权重未采纳。

---

## 与工位 B 的对比

| 工位 | 功能 | 类比 | 技术手段 |
|------|------|------|----------|
| **工位 A**（缺陷检测） | 表面有没有瑕疵 | 用眼睛看划痕、麻点 | YOLO + T0 后处理 |
| **工位 B**（尺寸测量） | 尺寸对不对 | 用卡尺量长宽高 | 相机标定 + 边缘测量 |

详见 [`explain/station_b_explanation.md`](station_b_explanation.md)。

---

## 相关文件

| 文件 | 用途 |
|------|------|
| [`docs/planning/STATION_A_V2_OPTIMAL_PATH.md`](../docs/planning/STATION_A_V2_OPTIMAL_PATH.md) | **工位 A 当前执行路线（权威）** |
| [`docs/operations/STATION_A_WORK_RULES.md`](../docs/operations/STATION_A_WORK_RULES.md) | WPJO 规则与禁止清单 |
| `station_a_defect/config.yaml` | 产线默认 conf、去重、per-class 阈值 |
| `results/station_a/hard_cases_compare.json` | `--compare` 验收摘要 |
| `results/station_a/per_class_conf.json` | val 标定明细（备份） |
| `ivp/cave/postprocess.py` | 去重 / 按类过滤公共逻辑 |
| `ivp/inference_backend.py` | 队列与推理服务后端 |
| `explain/station_a_t1_explanation.md` | T1 验收与后续步骤 |
| `explain/yolo_training_losses.md` | box/cls/dfl 损失 |
| `explain/detector_family_yolo_rtmdet_dino.md` | YOLO vs RTMDet vs DINO |

---

**文档创建时间**：2026-06-08  
**维护**：T0 阈值或验收数字变更时，同步更新本文「定版阈值」与「本机验收」两节。
