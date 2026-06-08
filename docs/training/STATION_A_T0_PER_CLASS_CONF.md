# 工位 A：T0-2 按类 conf 标定（本机）

**里程碑**：V2-Lite T0 / L1 后处理  
**前置**：`checkpoints/station_a/best.pt`、L1.1 去重已开启（`evaluation.postprocess`）  
**背景**：L3 融合在 NEU 上 FP 仅 187→184；**压 FP↓40% 的主杠杆改回 T0**（per-class conf + 去重扫参）。见 [`journal/2026-06-09-station-a-l3-fusion-pitfalls.md`](../journal/2026-06-09-station-a-l3-fusion-pitfalls.md)。

---

## 1. 做什么

全局 conf=0.25 对六类缺陷「一刀切」；按类 conf 允许：

- 易误报类（如 inclusion）→ 阈值调高，压 FP  
- 易漏检类（如 crazing）→ 阈值调低，保召回  

**标定规则（与 L3 一致）**：在 **val** 上搜参，**FN ≤ 基线 + `max_fn_increase`** 内 **最小化 FP**；**test** 上验收（不拿 test 调参）。

---

## 2. 本机命令（推荐一条龙）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# Step 0 — 收紧 FN 上限（上次 test FN 超标时建议 15→10）
# 编辑 station_a_defect/config.yaml → evaluation.per_class_conf.max_fn_increase: 10

# Step 1 — val 标定（约 2–5 分钟）
python station_a_defect\scripts\eval_per_class_conf.py

# Step 2 — 把 selection.thresholds 抄进 config（勿在行尾加逗号），保持 enabled: true

# Step 3 — test 一次跑完基线 + per-class，互不覆盖
python station_a_defect\scripts\analyze_hard_cases.py --compare --top-k 20
```

`--compare` 自动产出三份 JSON，无需手动 `Copy-Item`：

| 文件 | 说明 |
|------|------|
| `results/station_a/per_class_conf.json` | val 标定（Step 1） |
| `results/station_a/hard_cases_baseline.json` | test 全局 conf=0.25 + 去重 |
| `results/station_a/hard_cases_per_class.json` | test 按类阈值（**config 优先**，其次 JSON） |
| `results/station_a/hard_cases_compare.json` | 对比摘要 + `acceptance.passed_fn` 等 |

可视化分别落在 `results/station_a/hard_cases_baseline/` 与 `hard_cases_per_class/`。

### 拆开跑（可选）

```powershell
# 仅基线
python station_a_defect\scripts\analyze_hard_cases.py --top-k 20

# 仅 per-class
python station_a_defect\scripts\analyze_hard_cases.py --use-per-class-conf --top-k 20

# 快速标定试跑
python station_a_defect\scripts\eval_per_class_conf.py --fast
```

旧行为（写 `hard_cases.json`）：加 `--legacy-hard-cases`。

---

## 3. 如何读 `per_class_conf.json`

重点看 **`selection`**：

```json
{
  "baseline": { "total_fn": 42, "total_fp": 98 },
  "selection": {
    "fn_cap": 57,
    "feasible": true,
    "selection_policy": "coordinate_descent_feasible_min_fp",
    "thresholds": {
      "crazing": 0.20,
      "inclusion": 0.35,
      "patches": 0.25,
      "pitted_surface": 0.25,
      "rolled-in_scale": 0.25,
      "scratches": 0.30
    },
    "total_fn": 55,
    "total_fp": 72,
    "fp_reduction_vs_baseline": 0.2653
  }
}
```

| 字段 | 含义 |
|------|------|
| `selection_policy` | `coordinate_descent_feasible_min_fp` = FN≤cap 内最优；`penalized_fallback` = 无可行解时折中 |
| `feasible` | val 上是否满足 FN≤cap |
| `fp_reduction_vs_baseline` | 相对全局 conf 基线的 FP 降幅 |
| `grid_by_class` | 每类单独扫 conf 的 FN/FP 曲线（调参参考） |

---

## 4. 标定后写回 config

将 `selection.thresholds` 抄入 `station_a_defect/config.yaml`：

```yaml
evaluation:
  per_class_conf:
    enabled: true
    thresholds:
      crazing: 0.20
      inclusion: 0.35
      # ... 其余类
```

`enabled: true` 且 `thresholds` 非空时，`--use-per-class-conf` / `--compare` **优先读 config**；JSON 作备份。

---

## 5. 验收目标

打开 **`hard_cases_compare.json`** → `acceptance`：

| 字段 | 含义 |
|------|------|
| `passed_fn` | per-class test FN ≤ 基线 FN + `max_fn_increase` |
| `passed_fp_40pct` | FP ≤ 基线×60%（↓40%） |
| `passed_fp_any_improvement` | FP 至少低于基线 |

终端也会打一行 `COMPARE: baseline FN=... FP=... | per_class ... | passed_fn=...`。

历史基线参考（全局 conf）：FN≈177、FP≈187；以本次 `hard_cases_baseline.json` 为准。

---

## 6. 配置说明（`evaluation.per_class_conf`）

| 键 | 默认 | 说明 |
|----|------|------|
| `min_conf` | 0.01 | YOLO predict 下限（标定与 `--use-per-class-conf` 推理用） |
| `calibrate_split` | val | 标定集（勿用 test） |
| `max_fn_increase` | 15 | FN 上限 = val 基线 FN + 此值 |
| `fn_penalty_weight` | 5.0 | 无可行解时的 FN 惩罚权重 |
| `conf_grid` | 0.15–0.45 | 每类候选阈值 |
| `coordinate_descent_rounds` | 3 | 坐标下降轮数 |

---

## 7. 与 L3 / 全局扫阈的关系

| 手段 | 角色 |
|------|------|
| `threshold_sweep.py` | 全局 conf×iou → mAP 参考，**非** FP/FN 产线拍板 |
| **T0 per-class conf** | **当前 P0**：val 标定、test 压 FP |
| `eval_fusion.py` | L5 Preset / B 工位；NEU 上 AD 饱和，不单独冲刺 FP↓40% |

推荐顺序：**T0-2 标定 → test 验收 → 仍不达标再扫 `dedupe_iou`（T0-1）**。
