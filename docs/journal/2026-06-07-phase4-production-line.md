# Phase 4 假产线串联 + 检验日报

**日期**：2026-06-07  
**阶段**：Orchestrator A→E 顺序推理 + HTML 检验日报

---

## 实现

| 模块 | 路径 |
|------|------|
| 产线配置 | `orchestrator/production_line.yaml` |
| 工位执行器 | `orchestrator/production_runners.py` |
| 串联入口 | `orchestrator/run_production_line.py` |
| 日报生成 | `orchestrator/generate_report.py` |
| OK 样例图 | `orchestrator/prepare_ok_part.py` |

流程：`A 缺陷 → B 尺寸 → C 定位 → D OCR → E 段差`，每站输出 `OK/NG/SKIP` + 明细 JSON。

---

## 验收（DEMO-001）

```powershell
python orchestrator\prepare_ok_part.py
python orchestrator\run_production_line.py
```

| 工位 | 判定 | 摘要 |
|------|------|------|
| A | OK | 0 defect（灰底无缺陷样例） |
| B | OK | width≈140 mm |
| C | OK | match score 0.985 |
| D | OK | OCR 规则通过 |
| E | OK | step 5.0 mm |
| **综合** | **OK** | |

产出：`results/orchestrator/production_run.json`、`reports/inspection_*.html`

---

## 说明

- NG 演示配置：`orchestrator/production_line_ng.yaml`（`DEMO-NG-001`，A 检出 4 处 crazing → 综合 **NG**）
- `run_production_line.py` exit 0 = 各工位流程跑通；工件 OK/NG 见 `overall_verdict`
- 修改样例路径：编辑 `production_line.yaml`

---

## Phase 4 ROADMAP

- [x] Orchestrator 串联 A→E 假产线
- [x] 自动生成检验日报 HTML
- [ ] PDF 导出（可选）
- [ ] Copilot RAG 命中率自测清单
