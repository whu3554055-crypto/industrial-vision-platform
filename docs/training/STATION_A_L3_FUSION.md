# 工位 A：L3 融合与 Policy（本机）

**里程碑**：V2-Lite L3  
**前置**：`checkpoints/station_a/best.pt`、`checkpoints/station_a/patchcore/model.pt`、`results/station_a/ad_train_metrics.json`  
**踩坑**：[`docs/journal/2026-06-09-station-a-l3-fusion-pitfalls.md`](../journal/2026-06-09-station-a-l3-fusion-pitfalls.md)

---

## 1. 做什么

YOLO 检测框 → PatchCore ROI 打分 → **Policy**（`hybrid_gate` 等）→ 去掉 OK 框 → 在 test 上统计 FP/FN。

**目标**：在 **FN 不超过基线 +15** 的前提下，FP 较 Phase1（197）下降 ≥40%。

---

## 2. 本机命令

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
pip install "anomalib>=2.0.0,<3.0"

# 完整网格（AD 打分较慢，约数十分钟）
python station_a_defect\scripts\eval_fusion.py --device 0

# 快速试跑
python station_a_defect\scripts\eval_fusion.py --device 0 --fast-grid

# 仅用当前 Preset，不搜网格（不推荐）
python station_a_defect\scripts\eval_fusion.py --device 0 --no-grid
```

产出：`results/station_a/fusion_metrics.json`

---

## 3. 如何读结果（只看 summary）

打开 JSON 顶部 **`summary`**：

```json
{
  "selection_policy": "feasible_min_fp",
  "feasible_count_val": 12,
  "test_fp": { "baseline_dedupe": 187, "fusion": 120, "delta": -67 },
  "test_fn": { "baseline_dedupe": 177, "fusion": 190, "delta": 13, "fn_cap_max": 192 },
  "ok_suppressed": 85,
  "passed": true
}
```

| 字段 | 含义 |
|------|------|
| `selection_policy` | `feasible_min_fp` = 在 FN 约束内最优；`penalized_fallback` = 无可行解时的折中 |
| `passed` | FP≤118 且 FN≤192（默认 cap） |
| `ok_suppressed` | 被 Policy 滤掉的框数（应 >0 才说明融合生效） |

详细诊断：`score_diagnostics.test`（conf / ad_raw 分离度）。

---

## 4. 标定后写回 Preset

将 `recommended_preset` 抄到 `config/cave_presets.yaml` → `mass_complex_lite`。

关键字段：

```yaml
policy:
  mode: hybrid_gate    # 或 yolo_conf_gate
  t_ok: 0.46           # conf≤此值 → 滤伪（过高会 FN↑）
  t_ng: 0.62
  t_ad_ok: 0.55        # ad_raw 腿
  t_ad_ng: 0.72
```

---

## 5. 调参（压 FP 又控 FN）

编辑 `station_a_defect/config.yaml` → `fusion.eval`：

| 参数 | 默认 | 说明 |
|------|------|------|
| `max_fn_increase` | 15 | val 选参时 FN 上限 = 基线 FN + 此值 |
| `fn_penalty_weight` | 5.0 | 无可行解时，每多 1 个 FN 等价于 5 个 FP |
| `grid.t_ok` | 0.38–0.58 | **降低上界**可减 FN 风险；提高可减 FP |

若 `feasible_count_val=0`：

1. 略增 `max_fn_increase`（如 20），或  
2. 缩小 `grid.t_ok`（去掉 0.54、0.58），或  
3. 增大 `fn_penalty_weight` 让回退更保守  

**不要**在未看 `summary.test_fn` 的情况下，单独追求 `test_fp` 最小。

---

## 6. Policy 模式速查

| mode | 适用 |
|------|------|
| `hybrid_gate` | **默认**；低 conf 或低 ad_raw → OK |
| `yolo_conf_gate` | AD 饱和、仅靠 conf 分 TP/FP |
| `ad_raw_gate` | ad_raw 有分离时 |
| `weighted_sum` | 一般不用（NEU 上 ad_score 易饱和） |

---

## 7. 下一步（L3 通过后）

- L5：`orchestrator` / `/inspect/v2` 读 `cave_presets.yaml`
- 仍不达标：T0 加强去重、per-class conf（见路线图 Tier 0）
