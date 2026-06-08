# 工位 A 后续工作规则（必遵守）

**权威路径**：[`STATION_A_V2_OPTIMAL_PATH.md`](../planning/STATION_A_V2_OPTIMAL_PATH.md)  
**算法拍板**：[`ALGORITHM_DECISION.md`](../../ALGORITHM_DECISION.md) §10  
**更新**：2026-06-08

> 本文是 **可提交 Git 的协作规则**（与本地 `.cursor/rules/` 互补）。新对话、新脚本、换权重前 **先读本文**。

---

## 1. 当前产线真理源

| 项 | 固定值 |
|----|--------|
| 检测权重 | `checkpoints/station_a/best.pt`（Phase1 YOLOv8n） |
| 后处理 | T0：dedupe_iou=0.4 + per-class conf（见 `config.yaml`） |
| 验收脚本 | `analyze_hard_cases.py --compare` |
| 基线指标 | **FN=186, FP=174**（T0 定版，test） |
| FP 目标 | ≤104（↓40%）；FN cap ≤196 |

**禁止**在未完成 WPJO + test 验收前替换 `best.pt`。

---

## 2. WPJO 硬流程（Weight × Postprocess Joint Optimization）

适用于：**任何**新 `.pt`、dedupe 变更、per-class 变更、L4 分类器阈值。

### 2.1 步骤

1. **val only**：联合搜索 `dedupe_iou` × 六类 `conf`（+ L4 阈值若已有）  
2. 约束：`FN ≤ 186 + max_fn_increase`（默认 10）  
3. 目标：最小化 FP  
4. 产出：`experiment_card.json`（见 §3）  
5. **test 一次**：`analyze_hard_cases --compare`  
6. 通过 → shadow / 不通过 → **不采纳**

### 2.2 禁止

- 用 **旧权重标定的 per-class** 评 **新权重**  
- 在 **test** 上调阈值「刷分」  
- 仅用 **val mAP** 决定是否上产线  

---

## 3. Experiment Card（每次实验必产出）

路径建议：`results/station_a/experiments/<run_id>/experiment_card.json`

```json
{
  "run_id": "20260608_wpjo_v1",
  "weights": "checkpoints/station_a/best.pt",
  "data_version": "neu_det_v1",
  "postprocess": {
    "dedupe_iou": 0.4,
    "per_class_conf": { "crazing": 0.30 }
  },
  "val_selection": { "fn": 0, "fp": 0, "policy": "feasible_min_fp" },
  "test_acceptance": {
    "fn": 186,
    "fp": 174,
    "passed_fn": true,
    "passed_fp_40pct": false
  },
  "notes": "val 调参，test 只跑一次"
}
```

新脚本（如 `eval_postprocess_joint.py`）应 **默认写出** 此结构。

---

## 4. Shadow 换权重（产线纪律）

借鉴商用 MVI：**新 preset 并排跑**，不立刻切流。

| 阶段 | 动作 |
|------|------|
| 实验通过 | 写入 `ab/` 或 experiment_card，**不动** `best.pt` |
| Shadow | orchestrator / infer 双路对比，记录 override 率 |
| 采纳 | 拷贝权重 + 更新 config preset + ONNX 导出 + benchmark |

NEU 阶段可用「双 manifest JSON 对比」模拟 shadow。

---

## 5. 杠杆选型（按 FP 类型）

| FP 类型 | 优先杠杆 | 不用 |
|---------|----------|------|
| 同类重复框 | dedupe τ、soft-NMS/WBF（T0-3） | PatchCore ROI |
| 类间混淆 | per-class conf、**L4 ROI 分类** | 11n 重训 |
| 背景/粉尘 | L3 AD + REVIEW | GAN pseudo 大改 |

**FN（crazing 等）**：Copy-Paste / 过采样（T1-3）→ 可选 8n 微调 → **必须 WPJO**。

---

## 6. 训练与环境

| 规则 | 说明 |
|------|------|
| 本机默认 | 根 `.venv` + `run_t1_local.py`（**Phase 3 可选**，非默认入口） |
| 魔搭 | 仅无本机 GPU；`.venv-ms` + bootstrap；见 journal |
| 禁止 | DSW / 系统 Python 上 `pip install` numpy/opencv/ultralytics |
| batch 小 | 可 `grad_accum` 模拟大 batch；**不是** T1 失败主因 |
| 11n 冷启动 | **暂停**主路径；ab/ 权重归档 |

---

## 7. L2 / L3 定位（避免再踩坑）

| 模块 | NEU 角色 | 实拍/B 工位角色 |
|------|----------|-----------------|
| PatchCore L2 | 训通、导出；**不指望压重复框 FP** | 粉尘、反光「有框无纹理」 |
| Fusion L3 | conf 腿 + **REVIEW 灰区** | Policy 三分决策 |
| L3 网格 | 必须 `feasible_min_fp` + FN cap | 禁止纯 min FP |

详见 [`2026-06-09-station-a-l3-fusion-pitfalls.md`](../journal/2026-06-09-station-a-l3-fusion-pitfalls.md)。

---

## 8. 要避免的坑（速查）

| # | 坑 | 后果 |
|---|-----|------|
| 1 | 新权重 + 旧 per-class | 假「变差/变好」 |
| 2 | blind fine-tune 期望压 FP | L1/T1 多次 FP↑ |
| 3 | PatchCore 当 NEU FP 主药 | FP 187→184，饱和 |
| 4 | 魔搭系统 pip | numpy/opencv 地狱 |
| 5 | 11n COCO 冷启动 | FN +40 |
| 6 | test 调参 | 过拟合 test |
| 7 | 只看 mAP 不看 FN/FP | val/test 反向 |
| 8 | 跳过 FP 分型直接训 | 杠杆用错 |

---

## 9. 下一步工作优先级（2026-06-08 起）

| 优先级 | 工作 | 产出 |
|--------|------|------|
| **P0** | Phase 0 FP 分型 | fp_taxonomy |
| **P0** | Phase 1 WPJO 脚本 + val 联合扫 | experiment_card + test 报告 |
| **P1** | Phase 2 L4 ROI EfficientNet | Stage2 verifier |
| **P2** | Phase 4 L2/L3 产线能力（并行） | REVIEW preset |
| **P3** | Phase 3 靶向 fine-tune | 仅 P0+P1 闸门不过 |
| **冻结** | 11n 主路径、魔搭默认、RTMDet/DINO | — |

---

## 10. AI / 协作者检查清单

开始工位 A 任务前：

- [ ] 读 `STATION_A_V2_OPTIMAL_PATH.md` 当前 Phase  
- [ ] 是否动权重？→ 必须 WPJO  
- [ ] 是否动 test 阈值？→ **禁止**（仅 val）  
- [ ] 杠杆是否对准 FP 类型？  
- [ ] 产出是否含 experiment_card？  
- [ ] 重大变更是否更新 `ALGORITHM_DECISION.md`？

---

**维护**：Phase 完成或规则变更时同步更新 §8～§9。
