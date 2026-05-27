# 演示与交付手册

> **读者**：项目演示、GitHub 浏览者、协作方复现  
> **项目**：Industrial Vision Platform — 五工位视觉 + Copilot  
> **配套**：[`PROJECT_VISION.md`](../PROJECT_VISION.md)（目标与扩展）· [`PROJECT_ACCEPTANCE.md`](../PROJECT_ACCEPTANCE.md)（总验收）· [`README.md`](../README.md)（入口）

---

## 1. 项目达成了什么（交付概览）

在无真实产线硬件条件下，用 **NEU 公开缺陷集 + 合成工位数据**，跑通工业视觉项目常见闭环：

| 链路环节 | 做了什么 | 可展示的证据 |
|----------|----------|--------------|
| 数据与训练 | NEU → YOLO 格式，Kaggle 免费 GPU 100 epoch | `train_metrics.json` mAP50≈0.63 |
| 模型评估 | 阈值扫描、难例 Top20、自动归因 | `hard_cases.json`、`hard_cases_review.json` |
| 部署加速 | ONNX GPU ~10ms；OpenVINO CPU ~37ms | `latency_budget.json` |
| 五工位算法 | A 缺陷 / B 测量 / C 定位 / D OCR / E 3D+跟踪 | 各工位 `verify_*` + 假产线 |
| 产线编排 | 单件顺序 A→E；OK 与 NG 两种剧本 | `production_run.json` + HTML 日报 |
| 系统级 | 多件队列并行检测（模拟传送带） | `queued_line.json` |
| 智能运维 | RAG 答 SOP、检验摘要、Agent 读指标 | `rag_eval.json`、Copilot 脚本 |

**一句话摘要**：

> 训练并部署了 YOLO 缺陷模型，把五个视觉工位和 Copilot 编排成可演示的假产线；能出 OK/NG 检验日报，并用多线程队列模拟节拍与混流检测。

---

## 2. 演示一条龙

### 2.0 前置（演示前 1 分钟）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
```

| 含义 |
|------|
| 进入项目根目录，激活 Python 3.12 虚拟环境，保证依赖与训练权重路径一致 |

**必备文件**（演示前确认存在）：

- `checkpoints/station_a/best.pt`、`best.onnx`
- `data/processed/neu_det/`（NEU 数据）
- `data/samples/production_line/ok_part.jpg`（若无：`python orchestrator\prepare_ok_part.py`）

---

### 2.1 环境自检（可选，证明工程规范）

```powershell
python scripts\verify_env.py
```

| 项 | 含义 |
|----|------|
| **作用** | 检查 Python、PyTorch、OpenCV、ONNX Runtime 等核心依赖是否可用 |
| **说明要点** | 「上线前有统一环境校验脚本，不是手工装包」 |
| **产出** | 终端 PASS/FAIL，无 JSON 文件 |

---

### 2.2 五工位冒烟（可选，证明五工位均能独立运行）

```powershell
python orchestrator\run_pipeline.py
```

| 项 | 含义 |
|----|------|
| **作用** | 并行/顺序执行五工位 `verify` + `demo` 脚本 |
| **说明要点** | 「每个工位有独立验收，编排层统一调度」 |
| **产出** | `results/orchestrator/last_run.json`（各工位脚本是否成功） |

---

### 2.3 假产线 — 合格件（核心演示 ①）

```powershell
python orchestrator\run_production_line.py
```

| 项 | 含义 |
|----|------|
| **作用** | 模拟 **一件工件** 依次经过 A→B→C→D→E；A 用无缺陷灰底图 |
| **配置** | 默认 `orchestrator/production_line.yaml`，工件号 `DEMO-001` |
| **说明要点** | 「单件全流程质检，多工位结果汇总为一个结论」 |
| **产出** | `results/orchestrator/production_run.json` |
| **日报** | `results/orchestrator/reports/inspection_*.html`（浏览器打开） |

**预期结论**：`overall_verdict: OK`（五工位均通过）

---

### 2.4 假产线 — 不合格件（核心演示 ②）

```powershell
python orchestrator\run_production_line.py --config orchestrator\production_line_ng.yaml
```

| 项 | 含义 |
|----|------|
| **作用** | 同一流程，但 A 工位换 NEU **crazing 缺陷 test 图** |
| **配置** | `production_line_ng.yaml`，工件号 `DEMO-NG-001` |
| **说明要点** | 「任一工位 NG 即整件 NG，符合产线拦截逻辑」 |
| **产出** | 覆盖写入 `production_run.json` + 新 HTML 日报 |

**预期结论**：`overall_verdict: NG`，`ng_stations: ["station_a_defect"]`

---

### 2.5 Copilot 检验摘要（核心演示 ③）

```powershell
python copilot\scripts\summarize_production_run.py
```

| 项 | 含义 |
|----|------|
| **作用** | 读取上一步 `production_run.json`，生成操作员可读中文摘要 |
| **说明要点** | 「大模型不替代检测，而是读懂检验结果做运维说明」 |
| **产出** | 终端打印；无新文件 |

加 `--llm` 可接通义生成更自然语句（需 `.env` 中 `DASHSCOPE_API_KEY`）。

---

### 2.6 队列产线 — 混流节拍（核心演示 ④）

```powershell
python orchestrator\run_queued_line.py
```

| 项 | 含义 |
|----|------|
| **作用** | 模拟传送带：**6 件工件** 按 10fps 进队列，**2 个推理 worker** 并行做 A 工位检测 |
| **配置** | `orchestrator/queued_line_manifest.yaml`（3 OK + 3 NG） |
| **说明要点** | 「产线瓶颈常在节拍与并行，不是单张图推理慢」 |
| **产出** | `results/orchestrator/queued_line.json` |

**预期**：`ok_count: 3`，`ng_count: 3`，`dropped: 0`

---

### 2.7 延迟预算报告（核心演示 ⑤）

```powershell
python deploy\latency_report.py
```

| 项 | 含义 |
|----|------|
| **作用** | 实测 ONNX GPU / OpenVINO CPU 单帧延迟，并汇总队列与产线上下文 |
| **说明要点** | 「部署选型有数据：GPU 工控机 vs 无 GPU 边缘机」 |
| **产出** | `results/deploy/latency_budget.json` |
| **可读版** | `docs/journal/2026-06-07-latency-budget.md` |

---

### 2.8 RAG 自测（可选，证明 Copilot 知识库可用）

```powershell
python copilot\scripts\rag_eval.py
```

| 项 | 含义 |
|----|------|
| **作用** | 用 5 道金标 SOP 问题测 Top-5 检索命中率 |
| **说明要点** | 「运维问答不是瞎编，有检索命中率验收」 |
| **产出** | `results/copilot/rag_eval.json` |

**预期**：`hit_rate: 1.0`，`passed: true`

---

### 2.9 推荐演示顺序（约 8–12 分钟）

```
NG 假产线 → 打开 HTML 日报 → Copilot 摘要 → OK 假产线对比
    → 队列混流 JSON → latency_report 结论
```

---

## 3. 最终报告与字段含义

### 3.1 `production_run.json` — 单件检验结果

路径：`results/orchestrator/production_run.json`

| 字段 | 含义 | 演示时如何说明 |
|------|------|------------|
| `part_id` | 工件编号 | 「每件可追溯」 |
| `description` | 本剧本说明 | OK 样例 / NG 样例 |
| `overall_verdict` | **综合结论** `OK` / `NG` / `SKIP` | 「MES 最终放行依据」 |
| `ng_stations` | 导致 NG 的工位列表 | 「缺陷出在哪个工位」 |
| `stations[]` | 各工位明细 | 下表 |
| `stations[].ok` | 流程是否跑通（非工件好坏） | `false` 表示脚本/文件异常 |
| `stations[].verdict` | 该工位判定 `OK`/`NG`/`SKIP` | 工位级结果 |
| `stations[].message` | 人类可读摘要 | 如 `4 defect(s) detected` |
| `stations[].details` | 结构化明细 | 见分站 |

**A 工位 `details`（缺陷检测）**

| 字段 | 含义 |
|------|------|
| `defects[]` | 检出框列表 |
| `defects[].class` | 缺陷类别（crazing、inclusion 等） |
| `defects[].conf` | 置信度，高于产线阈值 `conf` 才报 |
| `conf` / `iou` | 当前使用的推理阈值 |

**B 工位 `details`（尺寸）**

| 字段 | 含义 |
|------|------|
| `width_mm` | 工件宽度（毫米） |
| `mm_per_pixel` | 标定换算系数 |
| `width_px` | 像素宽度 |

**C 工位 `details`（定位）**

| 字段 | 含义 |
|------|------|
| `score` | 模板匹配得分，越高越可靠 |
| `angle_deg` | 旋转角（度） |
| `x`, `y` | 匹配位置 |

**D 工位 `details`（OCR）**

| 字段 | 含义 |
|------|------|
| `text` | 识别批号 |
| `valid` | 是否通过正则规则 |
| `engine` | `paddleocr` |

**E 工位 `details`（3D 段差）**

| 字段 | 含义 |
|------|------|
| `step_mm` | 基准面与凸起区域高度差 |
| `base_mean_mm` / `bump_mean_mm` | 两区域平均深度 |
| 阈值 0.5mm | 段差合格线 |

---

### 3.2 `inspection_*.html` — 检验日报

路径：`results/orchestrator/reports/inspection_YYYYMMDD_HHMMSS.html`

| 内容 | 含义 |
|------|------|
| 页眉工件号 | 同 `part_id` |
| 综合判定色块 | 绿 OK / 红 NG |
| 表格四列 | 工位 / 判定 / 摘要 / JSON 明细 |
| **用途** | 给质量/生产看的「一页纸」，演示时直接浏览器展示 |

---

### 3.3 `queued_line.json` — 队列产线（多件并行）

路径：`results/orchestrator/queued_line.json`

| 字段 | 含义 | 演示时如何说明 |
|------|------|------------|
| `parts_total` | _manifest 中有效工件数 | 本演示 6 件 |
| `ok_count` / `ng_count` | 自动分拣统计 | 「混流场景下的良率快照」 |
| `capture_fps` | 模拟相机推帧频率 | 演示用 10fps |
| `workers` | 并行推理线程数 | 演示用 2 |
| `throughput_fps` | **实际完成件/秒** | 受采集限速 + 推理影响 |
| `latency_mean_ms` | 平均单件推理耗时 | 含首帧预热会偏大 |
| `dropped` | 队列满丢弃数 | **0 表示无背压丢件** |
| `parts[].part_id` | 工件 ID | 如 `PART-NG-001` |
| `parts[].verdict` | 该件 OK/NG | 仅 A 工位逻辑 |
| `parts[].detections` | 检出缺陷个数 | 0 即 OK |
| `parts[].latency_ms` | 该件推理耗时 | 首件常 >1s（加载模型） |

---

### 3.4 `latency_budget.json` — 延迟预算

路径：`results/deploy/latency_budget.json`

| 字段 | 含义 |
|------|------|
| `target_station_a_ms` | 工位 A 参考目标 **200ms**（ROADMAP） |
| `single_frame_inference.onnx_gpu` | 纯模型 GPU 延迟 mean/p50/p95 |
| `single_frame_inference.openvino_cpu` | 无 GPU 工控机兜底方案 |
| `pipeline_queue.steady_infer_mean_ms` | 队列稳态推理（去掉 >500ms 预热） |
| `budget_table[]` | 环节预算 vs 实测/状态 |
| `production_line_last` | 最近一次假产线工件与结论 |

**结论模板**：

- GPU 单帧 **~10ms ≪ 200ms** → 模型不是节拍瓶颈  
- 假产线 **十几秒/件** → 含 OCR 冷启动与五工位顺序，不代表上线节拍  
- 队列 **~1.7–2.8 fps** → 演示采集限速下的吞吐，真机需按目标节拍反推 worker 数  

---

### 3.5 `train_metrics.json` — 训练结果

路径：`results/station_a/train_metrics.json`

| 字段 | 含义 |
|------|------|
| `model` | `yolov8n` |
| `epochs` | 100 |
| `val.metrics/mAP50(B)` | **主指标**，IoU=0.5 时平均精度，当前约 **0.63** |
| `val.metrics/mAP50-95(B)` | 更严格 mAP |
| `val.metrics/precision(B)` | 精确率（过杀倾向） |
| `val.metrics/recall(B)` | 召回率（漏检倾向） |
| `best_weights` | 最佳权重路径 |

---

### 3.6 `hard_cases.json` — 难例统计

路径：`results/station_a/hard_cases.json`

| 字段 | 含义 |
|------|------|
| `conf` / `iou_nms` | 产线使用的阈值 0.25 / 0.45 |
| `total_fn` / `total_fp` | 全 test 集漏检 / 过杀框数 |
| `images_with_errors` | 有误差的图片张数 |
| `cases[]` | Top20 最难图片 |
| `cases[].fn` / `fp` | 该图漏检数 / 过杀数 |
| `visualization` | 可视化图路径（绿 GT、红 FP、橙漏检） |

配套：`review_hard_cases.py` → `hard_cases_review.json`（自动 `user_verdict` 与是否建议重训）

---

### 3.7 `rag_eval.json` — RAG 命中率

路径：`results/copilot/rag_eval.json`

| 字段 | 含义 |
|------|------|
| `top_k` | 检索条数，默认 5 |
| `hit_rate` | 金标问题命中率，**1.0 = 5/5** |
| `pass_threshold` | 及格线 0.8 |
| `results[].question` | 测试问题 |
| `results[].hit` | 是否命中关键词 |

---

## 4. Backlog 详解（真实工业场景扩展）

> 与 [`PROJECT_VISION.md`](../PROJECT_VISION.md) §3 对应；本节侧重**具体操作步骤**。

### 4.1 B 工位实拍标定（重投影 < 0.5px）

| 项 | 说明 |
|----|------|
| **定位** | Phase 2 真实精度闭环，当前用 **合成标定 RMS 0.22px** 代替 |
| **用途** | 让 `width_mm` 等测量结果有「可溯源物理精度」，而非仅演示算法 |
| **适用场景** | 产线需 **测量工位物理精度**；已具备 Charuco 板与固定相机 |
| **条件** | 打印全尺寸标定板、整板入镜、稳定光照；手机半板实拍已证伪（见 journal） |
| **步骤** | 1) 按 `docs/journal/2026-06-06-station-b-calibration-pitfalls.md` 避坑<br>2) 拍 20+ 张 → `data/raw/calibration/`<br>3) `python station_b_measure\scripts\calibrate.py`<br>4) 验收 RMS < 0.5px → 写入 `camera_intrinsics.yaml` |

---

### 4.2 Kaggle fine-tune 降 FP（模型迭代）

| 项 | 说明 |
|----|------|
| **定位** | Phase 1 质量提升；难例已归因 **model_fp 为主**，非标注大修 |
| **用途** | 降低过杀、提升产线可信度；比单纯调 conf 更治本 |
| **适用场景** | 产线过杀率偏高、需提升模型可信度；有 Kaggle GPU 额度 |
| **条件** | 现有 `best.pt`；`data/processed/neu_det` 完整；见 `docs/operations/CHANGEOVER.md` |
| **步骤** | 1) 打包数据上传 Kaggle Dataset<br>2) Notebook 内 `YOLO('best.pt').train(..., epochs=50)`<br>3) 下载新 `best.pt` → 本机<br>4) `export_onnx.py` → `benchmark.py` → `analyze_hard_cases.py` 对比 FN/FP |

---

### 4.3 检验日报 PDF

| 项 | 说明 |
|----|------|
| **定位** | Phase 4 交付物增强；当前 **HTML 已满足演示** |
| **用途** | 归档、邮件附件、客户签收；MES 对接常见 PDF |
| **适用场景** | MES/客户归档需要 PDF 签收单时 |
| **条件** | HTML 模板已有；可加 `weasyprint` 或 `reportlab` |
| **步骤** | 1) 在 `generate_report.py` 增加 `--pdf`<br>2) 由 `production_run.json` 渲染<br>3) 产出 `reports/inspection_*.pdf` |

---

### 4.4 TensorRT 导出

| 项 | 说明 |
|----|------|
| **定位** | Phase 1.4 NVIDIA 部署深化；已有 ONNX + OpenVINO |
| **用途** | 在 NVIDIA 工控机上进一步压低延迟、提高吞吐 |
| **适用场景** | 现场为 Jetson / RTX 工控机，需进一步压低推理延迟 |
| **条件** | 本机或目标机安装 TensorRT、与 CUDA 版本匹配；从 `best.onnx` 转换 |
| **步骤** | 1) `trtexec` 或 `ultralytics export format=engine`<br>2) 扩展 `deploy/benchmark.py` 支持 `.engine`<br>3) 对比 ONNX vs TRT ms |

---

### 4.5 DDP 双卡训练加速比

| 项 | 说明 |
|----|------|
| **定位** | Phase 5 / 分布式训练经验；**Kaggle 免费单卡无法做** |
| **用途** | 证明多卡线性加速、大规模训练工程能力 |
| **适用场景** | 大规模数据集训练、需评估多卡加速比；自有 2×GPU 云主机 |
| **条件** | 2×GPU 机器、`torchrun`；见 `station_a_defect/scripts/train.py --ddp` |
| **步骤** | 1) `torchrun --nproc_per_node=2 station_a_defect/scripts/train.py --ddp`<br>2) 记录 wall time vs 单卡<br>3) journal 写 speedup 比 |

---

### 4.6 光学选型表（`OPTICAL_DESIGN.md`）

| 项 | 说明 |
|----|------|
| **定位** | Phase 2 高级标准；文档骨架已有 |
| **用途** | 展示「相机 + 镜头 + 光源 + 工作距离」选型能力，衔接 B/C 测量精度 |
| **适用场景** | 新产线方案设计、相机/光源/镜头选型阶段 |
| **条件** | 目标 FOV、精度 mm/pixel、景深要求 |
| **步骤** | 1) 按工件幅面算分辨率<br>2) 选相机像素与镜头焦距<br>3) 条光/穹顶光方案<br>4) 填入 `docs/optical/OPTICAL_DESIGN.md` |

---

## 5. 项目说明参考

### 完整介绍（约 3 分钟）

1. **背景**：金属冲压件五工位质检 + Copilot；当前用 NEU + 合成数据验证架构。  
2. **模型**：Kaggle 训 YOLOv8n，mAP50 0.63，GPU 推理 10ms。  
3. **演示**：NG 假产线 → HTML 日报 → Copilot 检验摘要。  
4. **系统**：队列 6 件混流；延迟预算表明单帧推理非节拍瓶颈。  
5. **扩展**：实拍标定、fine-tune、TensorRT 见 §4 backlog。

### 无真机条件下的工程边界

> 算法、编排、部署、运维文档分项验收。公开缺陷集保证 **检测与训练链路** 可复现；合成标定与假产线保证 **产线软件架构** 可扩展。真机标定与现场节拍对齐为 backlog，`docs/journal/` 记录实拍标定踩坑，便于接入真实产线时少走弯路。

---

## 6. 相关文档

| 文档 | 用途 |
|------|------|
| [`PROJECT_ACCEPTANCE.md`](../PROJECT_ACCEPTANCE.md) | 总验收勾选 |
| [`OPERATIONS_GUIDE.md`](../OPERATIONS_GUIDE.md) | 日常命令索引 |
| [`docs/operations/CHANGEOVER.md`](operations/CHANGEOVER.md) | 换型 / fine-tune |
| [`docs/journal/`](../journal/) | 踩坑与指标对比 |
