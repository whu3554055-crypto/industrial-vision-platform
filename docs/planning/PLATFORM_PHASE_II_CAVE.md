# Platform Phase II — IVP-CAVE 规划

**版本**: 1.0  
**日期**: 2026-06-07  
**分支**: `feature/platform-v2-tva`  
**状态**: **Platform V2 最终目标**（第一里程碑见 V2-Lite，L5 通过后再进 L6+）  
**前置**: Phase 1 完成（五工位 + Copilot Full + 假产线 + 队列延迟预算）

> **V2 两阶段**  
> - **第一里程碑**：[`PLATFORM_V2_LITE_ROADMAP.md`](PLATFORM_V2_LITE_ROADMAP.md)（L0–L5）  
> - **最终目标**：**本文 IVP-CAVE**（L6+：EfficientAD 全图、VLM、三级记忆库）  
> 不在 V2-Lite 未验收前并行铺开完整 CAVE 模块。

> **IVP-CAVE** = **C**ascade **A**nomaly-**V**LM **E**ngine（瀑布式异常检测 + 视觉语言模型引擎）

---

## 1. 北极星

在典型工业表面质检（金属冲压、3C 外壳、电池顶盖等）中，「最好」指 **Pareto 最优**，而非单一 mAP 最高：

| 维度 | 现场诉求 |
|------|----------|
| 漏检 | 功能面致命缺陷零容忍 |
| 过杀 | 伪缺陷（粉尘、水渍、纹理、反光）不能拖垮产能 |
| 换型 | 新产品不能等数月全量缺陷标注 |
| 可解释 | 质检员 / MES / 审计需知「为何 NG、依据哪条标准」 |
| 节拍 | 100% 在线检 P95 ≤200ms；复杂件走异步复核 |
| 可运维 | 开源可复现，工程师可迭代，不绑定单一闭源厂商 |

**拍板方向**：采用 **IVP-CAVE** — YOLO 快路径 + **双级异常检测（AD）** + **VLM 结构化认知** + Copilot RAG 工艺联动 + 记忆库反馈闭环。AD 与 VLM 为 **标准模块**，非可选插件。

---

## 2. Phase 1 基线与痛点证据

### 2.1 已有能力（V2 不动地基）

| 模块 | 现状 | 关键产物 |
|------|------|----------|
| 工位 A | YOLOv8n, NEU 100ep | mAP50≈0.63；ONNX GPU ~9.5ms |
| 工位 B–E | 合成/规则链路 | verify 通过 |
| Copilot | RAG + Agent Tools | 指标查询、产线摘要、SOP 问答 |
| Orchestrator | 假产线 A→E + 队列 | `production_run.json`、HTML 日报 |
| Deploy | ONNX / OpenVINO | `ivp/inference_backend.py` |

### 2.2 工位 A 难例根因

来源：`docs/journal/2026-06-06-station-a-hard-cases.md`、`results/station_a/hard_cases.json`

| 问题 | 现象 | YOLO 局限 |
|------|------|-----------|
| 重复框过杀 | Top 难例 FP 多与 GT 同类 | conf/NMS 无法区分「一缺陷多框」与「伪缺陷」 |
| 纹理类漏检 | crazing 占 Top20 ~40% | 局部感受野 + 低对比度 |
| 类间混淆 | patches ↔ inclusion ↔ pitted | 缺乏工艺语义与区域上下文 |
| 阈值权衡 | conf 0.25 降 FP 但 FN+44 | 单一分数无法表达「可复核 / 可放行」 |

**结论**：V2 主攻 **检后 AD 融合层** 与 **VLM 工艺认知层**，而非单纯换更大 YOLO。

---

## 3. IVP-CAVE 总架构

```
┌─────────────────────────────────────────────────────────────┐
│  T0 感知 · 每帧必跑                                          │
│    YOLO bbox (~10ms ONNX) + 全图 AD 热力图 (EfficientAD)     │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  T1 异常融合 · 每框必跑                                       │
│    ROI 裁剪 → 局部 PatchCore(DINOv2) → 三级记忆库对比          │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  T2 认知 · 灰区 / NG（≤20% 样本）                             │
│    工艺 RAG 检索 → Qwen2.5-VL 结构化判定 (JSON schema)        │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  T3 决策与反馈                                                │
│    Policy 引擎 (NG 等级 / 放行 / 复核) → 人机复核 → 记忆库更新   │
└─────────────────────────────────────────────────────────────┘
```

### 3.1 与 TVA 范式对齐

| TVA 能力 | V2 实现 |
|----------|---------|
| 感知 | YOLO + AD 热力图 |
| 推理 | PatchCore 流形距离 + 记忆库 |
| 决策 | VLM + RAG + Policy |
| 行动 | orchestrator NG/OK/复核路由 |
| 反馈 | review UI → 记忆库增量 |

---

## 4. 异常检测（AD）— 做足

### 4.1 双级 AD 分工

| 级别 | 检测对象 | 算法 | 对应痛点 |
|------|----------|------|----------|
| **T0 全图** | 未知缺陷、漂移、整体纹理异常 | EfficientAD | crazing 类漏检 |
| **T1 局部** | YOLO 框是真缺陷还是伪缺陷 | PatchCore + DINOv2-ViT-S | 重复框、粉尘误检 |

### 4.2 算法拍板

| 模块 | 首选 | 备选 |
|------|------|------|
| T0 全图 AD | EfficientAD（`anomalib` 封装） | PaDiM |
| T1 ROI AD | PatchCore(DINOv2-ViT-S/14) | 自研 ViT+MoCo |
| 记忆库 | FAISS 三级库 | — |
| 零样本实验 | UniAD / AnomalyGPT | 论文向分支 |

### 4.3 YOLO × AD 融合规则

对每个检测框计算融合分 `S_final = w1·S_yolo + w2·S_ad_roi + w3·S_ad_global`：

| 条件 | 动作 |
|------|------|
| YOLO 高 conf + AD 低距离 | 直通 OK（过滤重复框） |
| YOLO 无框 + 全图 AD 超阈 | 整图 NG 或定点复检（补漏） |
| YOLO 有框 + AD 强异常 | 升权 NG |
| 中间灰区 | 进 T2 VLM + 复核队列 |

### 4.4 AD 数据集（V2 必建）

| 集合 | 用途 |
|------|------|
| `data/processed/ad/ok_bank/` | 仅 OK 图，训练 AD |
| `data/processed/ad/pseudo_defect/` | 合成粉尘/油污/反光，测误报 |
| `results/station_a/hard_cases/` | 记忆库种子 |
| `data/samples/golden_set/` | 50 张专家金标准 + 工艺等级 |

---

## 5. VLM — 做足

### 5.1 职责边界

| ✅ VLM 负责 | ❌ VLM 不负责 |
|------------|--------------|
| 伪缺陷 vs 真缺陷语义判别 | 100% 在线每帧 |
| 缺陷分级 NG-A/B/C、可否放行 | 亚像素测量（工位 B） |
| RAG 引用工艺条款的可审计报告 | 无结构化约束的自由对话 |
| 少样本新缺陷 → 规则/检索更新 | 无复核闭环的「AI 说了算」 |

### 5.2 模型拍板

| 场景 | 选型 |
|------|------|
| T2 默认（可离线） | Qwen2.5-VL-7B INT4 本地 |
| 复核队列 / 日报增强 | Qwen-VL-Max / Plus API（DashScope，与 Copilot 统一） |
| 备选 benchmark | InternVL2.5-8B |
| V2.4 增量 | LoRA 微调（≥500 张场景图） |

### 5.3 结构化输出（MES 可对接）

VLM 强制输出 `defect_verdict_v1` schema，示例：

```json
{
  "verdict": "NG-B",
  "is_true_defect": true,
  "false_defect_reason": null,
  "functional_zone": "non_critical",
  "sop_refs": ["SOP-4.2.1"],
  "recommended_action": "rework",
  "confidence": 0.87,
  "one_line_summary": "非功能面轻微夹杂，符合二级限收可放行"
}
```

### 5.4 AD + RAG + VLM 三联推理

1. **AD**：ROI 偏离 OK 流形 0.38（灰区）  
2. **RAG**：检索「非功能面 inclusion 二级限收 ≤0.5mm」  
3. **VLM**：形态符合夹杂，估计可放行 → NG-B  

证据链写入 `verdict_trace`，Copilot 可追问判定依据。

---

## 6. 工业场景 Preset（开箱即用）

| Preset | 场景 | YOLO | AD | VLM | 节拍 |
|--------|------|------|-----|-----|------|
| `mass_general` | 大批量一般外观 | 全跑 | 仅 ROI | 关 | <50ms |
| **`mass_complex`** ⭐ | 冲压表面（**默认**） | 全跑 | 全图+ROI | 灰区 15% | P95 <200ms |
| `low_volume_custom` | 多品种小批量 | 轻量 | AD 为主 | 30% | 异步为主 |
| `high_end_critical` | 功能面零容忍 | 全跑 | AD 升权 | 全 NG 复核 | 双轨 |
| `zero_shot_new_product` | 新品无缺陷样本 | 可选关 | 仅 AD | VLM 辅助 | 先 AD 后 YOLO |

---

## 7. 五维选型矩阵（参考）

| 维度 | 简单端 | 复杂端 | IVP 策略 |
|------|--------|--------|----------|
| 批量 | >10万/月 | <1万/月多品种 | Preset 切换 |
| 定制化 | 标准件 | 每单图纸不同 | AD 零样本 + VLM 规则 |
| 制造档次 | 普通外观 | μm 级功能面分区 | Policy 分区 config |
| 检测复杂度 | 有无/计数 | 分级/根因/溯源 | VLM + RAG |
| 产品形态 | 开源可接受 | 闭源 Halcon 等 | 开源实现 + 文档对照 |

---

## 8. 模块清单（计划新增/扩展）

| 路径 | 说明 |
|------|------|
| `ivp/cave/` | verify、memory_bank、policy、fusion |
| `ivp/cave/ad_global.py` | T0 EfficientAD |
| `ivp/cave/ad_roi.py` | T1 PatchCore |
| `ivp/cave/vlm_verdict.py` | T2 结构化 VLM |
| `ivp/cave/policy.py` | T3 判定与路由 |
| `station_a_defect/scripts/train_ad.py` | OK 样本 AD 训练 |
| `copilot/agent/tools.py` | 扩展 ad_score、vlm_verdict、explain_verdict |
| `deploy/inference_server.py` | `/inspect/v2` |
| `config/cave_presets.yaml` | Preset 配置 |

---

## 9. 验收指标

相对 Phase 1 基线（conf=0.25，test 271 张）：

| 指标 | Phase 1 | V2 目标 | 主模块 |
|------|---------|---------|--------|
| FP（过杀） | 197 | ↓≥50% | T1 AD |
| FN（漏检） | 172 | ↓≥30% | T0 AD |
| 伪缺陷误报率 | 未测 | <3% | T1 AD + T2 VLM |
| 未知缺陷 AUROC | N/A | ≥0.95 | T0 AD |
| 工艺判定一致率 | N/A | ≥92% | T2 VLM+RAG |
| 判定可解释率 | 0% | 100% sop_refs | VLM schema |
| 在线 P95 | ~10ms | <200ms（含 AD） | 队列 |
| VLM 复核 P95 | — | <3s/框 | 异步 worker |

---

## 10. 里程碑（12–16 周）

| 阶段 | 周期 | 交付 | 优先级 |
|------|------|------|--------|
| V2.1 AD 基座 | 3–4 周 | T0+T1 AD；ok_bank；FP ↓30% | P0 |
| V2.2 AD×YOLO 融合 | 2 周 | 融合分 + 灰区路由 | P0 |
| V2.3 VLM 结构化判定 | 3–4 周 | schema + RAG；golden 92% | P0 |
| V2.4 复核闭环 | 2 周 | review → 记忆库 | P1 |
| V2.5 产线集成 | 2 周 | orchestrator v2、日报 v2 | P1 |
| V2.6 前沿实验 | 持续 | UniAD、LoRA VLM、TensorRT AD | P2 |

---

## 11. Git 分支策略

```text
main
 └── feature/platform-v2-tva
      ├── feature/v2-cave-ad
      ├── feature/v2-cave-vlm
      └── feature/v2-feedback-loop
```

---

## 12. 风险与缓解

| 风险 | 缓解 |
|------|------|
| VLM 成本 / 延迟 | 仅灰区；默认本地 7B INT4 |
| 记忆库污染 | confirmed 双人复核；版本化 |
| 模块过多难验收 | T0–T3 每段独立 JSON 指标 |
| 与 ROADMAP Phase 2–5 混淆 | 称 **Platform V2 / IVP-CAVE** |

---

## 13. 相关文档

| 文档 | 更新内容 |
|------|----------|
| [`ALGORITHM_DECISION.md`](../../ALGORITHM_DECISION.md) §10 | IVP-CAVE 算法拍板 |
| [`ROADMAP.md`](../../ROADMAP.md) | Platform V2 章节 |
| [`PROJECT_VISION.md`](../../PROJECT_VISION.md) | 演进路径 V2 分叉 |
| [`ARCHITECTURE.md`](../../ARCHITECTURE.md) | CAVE 架构图 |

---

## 附录：术语

| 术语 | 含义 |
|------|------|
| IVP-CAVE | Cascade Anomaly-VLM Engine |
| TVA | Transformer-based Vision Agent（行业范式，CAVE 为其开源可落地实现） |
| 灰区 | conf 或融合分介于放行与必检之间 |
| 三级记忆库 | 正常典型 / 难负样本 / 已确认 NG |
