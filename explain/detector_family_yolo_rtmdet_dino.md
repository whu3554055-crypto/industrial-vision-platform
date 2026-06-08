# 检测器家族对比：YOLO（本项目） vs RTMDet vs DINO

**场景**：工位 A — NEU 金属表面 **六类缺陷、小目标、纹理混淆**  
**问题**：换 RTMDet 或 DINO 会不会比当前 YOLOv8n/11n **明显更好**？

---

## 字面直译与定位

| 名称 | 字面 / 来源 | 一句话 |
|------|-------------|--------|
| **YOLO** | *You Only Look Once* — 只看一次 | 单阶段、快：一张图 **一遍前向** 出框+类 |
| **RTMDet** | *Real-Time Detection*（OpenMMLab） | 面向 **实时** 的单阶段检测，偏工业部署与 MM 生态 |
| **DINO** | *DETR with Improved deNoising*（非 DINO 自监督） | **Transformer 检测**：集合预测、无 NMS 传统锚框流程 |

类比：

- **YOLO**：流水线快检员，扫一眼整张图，同时报「哪儿、什么缺陷」。  
- **RTMDet**：换了一套更现代的「快检 SOP」，仍是一眼扫，工具链在 OpenMMLab。  
- **DINO**：慢工细活的专家组，先列出「图上有哪些物体」再逐个对齐，**不依赖大量 hand-crafted NMS**。

---

## 架构对比（简表）

| 维度 | YOLO（Ultralytics 8/11） | RTMDet | DINO（检测版） |
|------|-------------------------|--------|----------------|
| 阶段 | 单阶段 | 单阶段 | 两阶段式 Transformer（encoder-decoder） |
| 锚框 | anchor-free（v8+） | anchor-free | 无锚，learned queries |
| NMS | 需要（部署可融合） | 需要 | 训练端到端，推理常仍后处理 |
| 速度 | **极快**（本项目 ONNX ~9.5ms） | 快，略重于 YOLOn | 慢，显存大 |
| 小数据微调 | 成熟（本项目已跑通） | 可行，MM 配置重 | 需更多数据/算力才稳 |
| 与本项目集成 | **已全链路** train/export/orchestrator | 需新训练+导出+后端 | 改动最大 |

---

## 对本项目痛点的匹配度

Phase1 / T0 / journal 归纳的 **真实痛点**：

| 痛点 | 主因 | YOLO | RTMDet | DINO |
|------|------|------|--------|------|
| FP=174（重复框为主） | 后处理 / 同类多框 | T0 去重已做；换模型 **不根治** | 类似，需同样后处理 | NMS 依赖弱，**可能略减重复**，但引入新 FP 模式 |
| FN（crazing 纹理） | 类间混淆、弱纹理 | T1/A/B 已试；提升有限 | 略好 mAP 有可能 | 大模型+数据够 **可能** 更好 |
| 节拍 <80ms | 产线约束 | **已达标** | 需实测 | 通常 **不达标** |
| 可维护 / Copilot | 五工位统一栈 | **统一 Ultralytics** | 引入 MMEngine 第二栈 | 第三栈，成本高 |

**结论（推理）**：

1. **换 RTMDet**：val mAP 可能有 **1～3pt** 量级波动，但 **FP 重复框、per-class conf、PatchCore 融合** 都要重做；对「FP↓40%」**无保证**，ROI **中等偏低**。  
2. **换 DINO**：学术上小目标/密集场景有优势，但 **3060 6GB 训练/推理成本高**，与 Phase1「nano + 10ms 级」路线 **冲突**；除非放弃节拍或上云端大训，否则 **不推荐作 V2-Lite 默认**。  
3. **继续 YOLO + T0/L2/L3**：与 [`PLATFORM_V2_LITE_ROADMAP.md`](../docs/planning/PLATFORM_V2_LITE_ROADMAP.md) 一致 —— **检测器不是 FP 主杠杆**，**后处理 + AD 融合 + 数据** 才是。

---

## 何时才值得试 RTMDet / DINO

| 条件 | 建议 |
|------|------|
| YOLO + T0 + PatchCore + Preset **仍远未达 FP/FN 目标** | 可做 **小规模 A/B**（同 NEU split，同验收脚本） |
| 实拍 B 工位数据量大、算力充足 | DINO / 更大 YOLO **值得实验** |
| 产线节拍硬指标、Windows ONNX 部署 | ** stick YOLO** |
| 团队已 all-in OpenMMLab | RTMDet 迁移成本相对低 |

实验若做，应 **固定验收**：`analyze_hard_cases --compare` + FN cap + FP↓40%，而非只看 COCO 式 mAP。

---

## 与本项目代码的关系

| 能力 | 当前 YOLO 路径 |
|------|----------------|
| 训练 | `station_a_defect/scripts/train.py` |
| 导出 | `export_onnx.py` → `best.onnx` |
| 产线 | `ivp/inference_backend.py`、`orchestrator/` |
| 后处理 | `ivp/cave/postprocess.py`（dedupe + per-class conf） |

换 RTMDet/DINO = 重做 **训练脚本、导出、benchmark、orchestrator 适配** —— 至少 **1～2 周** 量级，且不影响「重复框」主因 unless 专门改后处理。

---

## 推荐路线（2026-06-08）

```text
保持 YOLOv8n 产线
  → L2 PatchCore（滤伪 FP）
  → L3 Preset 融合
  → 若仍不达标：11n + 重标定 per-class / T1-3 过采样
  → 最后才考虑 RTMDet 小实验；DINO 仅作研究分支
```

---

## 相关文档

- [`ALGORITHM_DECISION.md`](../ALGORITHM_DECISION.md) — YOLOv11 A/B 拍板  
- [`station_a_t1_explanation.md`](station_a_t1_explanation.md) — T1 8n/11n 实测  
- [`PLATFORM_V2_LITE_ROADMAP.md`](../docs/planning/PLATFORM_V2_LITE_ROADMAP.md) — Tier 0–2 优先级
