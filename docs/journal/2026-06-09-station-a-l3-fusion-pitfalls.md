# 工位 A：L3 融合 Policy 踩坑与决策（NEU test）

**日期**：2026-06-09  
**分支**：`feature/platform-v2-tva`  
**脚本**：`eval_fusion.py`、`ivp/cave/fusion.py`、`ivp/cave/policy.py`、`config/cave_presets.yaml`  
**操作手册**：[`STATION_A_L3_FUSION.md`](../training/STATION_A_L3_FUSION.md)

---

## 背景（L3 目标）

| 项 | 目标 |
|----|------|
| 融合 | `S_yolo` + `S_ad` → Policy → OK / NG / REVIEW |
| 验收 | test FP 较 Phase1（197）↓≥40%；FN 增幅 ≤ `max_fn_increase`（默认 +15） |
| 产出 | `results/station_a/fusion_metrics.json`（**先看 `summary` 段**） |

---

## 经验 1：pseudo / GAN 不是当前瓶颈

| 误区 | 事实 |
|------|------|
| 改 pseudo 能提升 PatchCore 检测力 | PatchCore **只训 ok_bank**，pseudo 不参与训练 |
| 应用 GAN 造缺陷救 FP | NEU FP 主因是**重复框 + 类间混淆**，不是缺假缺陷图 |
| L2 `pseudo_fp<5%` 不过就不能做 L3 | L3 用**连续分 + Policy**；`passed:false` 不阻断融合标定 |

**决策**：不做 pseudo 大改；L3 在**真实 val/test 框**上调 Policy。

---

## 经验 2：`ad_score` 饱和 → 加权融合无效

| 现象 | `ok_suppressed=0`，全部框 `ng_count=614` |
|------|------------------------------------------|
| 根因 | 归一化 `(raw−ok_p50)/(ok_p95−ok_p50)`；检测 ROI 的 raw 普遍 > ok_p95 → **ad_score 全 1.0** |
| 后果 | `weighted_sum` / `ad_gate`（看 ad_score）**无法滤伪** |

**处理**（已入库）：

- 归一化上界改为 **ok_p99**
- Policy 增加 **`ad_raw_gate` / `hybrid_gate` / `yolo_conf_gate`**（用 conf 或 ad_raw）

---

## 经验 3：NEU 上能分开的是 conf，不是 AD

**test 诊断（实测）**：

| 信号 | TP mean | FP mean | 分离度 |
|------|---------|---------|--------|
| **conf** | 0.66 | 0.44 | **+0.22** |
| ad_score | ~1.0 | ~1.0 | ≈0 |
| ad_raw | 0.98 | 0.96 | +0.02 |

**含义**：

- ROI PatchCore 在「YOLO 框住的缺陷纹理」上，**分不清 TP 与 FP**（FP 也在缺陷区域）
- L3 在 NEU 上实际起作用的是 **「低 conf 滤伪」**（hybrid / yolo_conf_gate 的 conf 腿）
- AD 仍保留：未来 B 工位实拍、粉尘反光等 **「YOLO 报、纹理正常」** 的过杀

---

## 经验 4：纯追最小 FP 会把 FN 打爆

| 策略 | test FP | test FN | passed |
|------|---------|---------|--------|
| 仅 YOLO+去重 | 187 | 177 | — |
| val 上 **min FP**（`t_ok=0.54`） | **43** | **288** | false |

`hybrid_gate` 把 `conf≤0.54` 的框全标 OK → 大量**低 conf 真缺陷**被滤掉。

**根因**：72 组网格 **`feasible_count=0`**（val 上无一组 FN≤基线+15），旧逻辑回退为 **纯 min FP**。

**处理**（已入库）：

1. **优先** `feasible_min_fp`：只在 `FN ≤ baseline + max_fn_increase` 内最小化 FP  
2. 若无可行解 → `penalized_fallback`：`FP + fn_penalty_weight × max(0, FN−cap)`  
3. JSON 增加 **`summary`** + **`selection.best_unconstrained_min_fp`** 对照

---

## 经验 5：「压 FP 又控 FN」怎么操作

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python station_a_defect\scripts\eval_fusion.py --device 0
```

**读结果顺序**：

1. `fusion_metrics.json` → **`summary`**（FP/FN delta、passed、`selection_policy`）
2. `selection.feasible_count`：若为 0，考虑 `max_fn_increase` 略增或缩小 `grid.t_ok` 上界
3. `score_diagnostics.test.conf_mean_separation`：conf 能否分 TP/FP
4. 将 `recommended_preset` 抄回 `config/cave_presets.yaml`

**调参旋钮**（`station_a_defect/config.yaml` → `fusion.eval`）：

| 参数 | 作用 |
|------|------|
| `max_fn_increase` | FN 硬上限（默认 +15） |
| `fn_penalty_weight` | 无可行解时 FN 超标惩罚（默认 5） |
| `grid.t_ok` | conf 滤伪阈值搜索范围；**过高 → FN↑** |

**验收口诀**：`summary.passed=true` 需同时满足 FP≤目标 且 FN≤基线+cap；不要只看 FP。

---

## 经验 6：AD 在 V2-Lite 中的正确定位

| 能做 | 不能做 |
|------|--------|
| 滤「YOLO 有框 + 纹理正常」的 FP | 滤「框在真缺陷上的重复框/类间 FP」 |
| 与 conf 组成 hybrid，灰区 REVIEW | 替代 T0 去重 / per-class conf |
| B 工位换型后 ok_bank 重训 + 重标定 | 靠 NEU pseudo 调到 5% 再上线 |

**完整 CAVE（L6+）**：全图 EfficientAD + VLM 补纹理漏检；V2-Lite 先验收 **可解释 Policy + Preset**。

---

## 相关文档

- L3 手册：[`STATION_A_L3_FUSION.md`](../training/STATION_A_L3_FUSION.md)
- L2 踩坑：[`2026-06-08-station-a-l2-patchcore-pitfalls.md`](2026-06-08-station-a-l2-patchcore-pitfalls.md)
- 路线图 §L3：[`PLATFORM_V2_LITE_ROADMAP.md`](../planning/PLATFORM_V2_LITE_ROADMAP.md)
