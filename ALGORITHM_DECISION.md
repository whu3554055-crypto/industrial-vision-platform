# 算法选型决策书

**日期**: 2026-06-05  
**场景**: 金属冲压件表面质检产线（五工位 + Copilot）  
**状态**: ✅ 初版拍板，大改前先更新本文档

---

## 1. 工位 A — 缺陷检测

### 结论

> **YOLOv8（ultralytics）为主检测器**；数据格式 YOLO bbox；损失与增删由框架内置；本工位重点是**数据质量、难例迭代、mAP/混淆矩阵分析**。

### 候选对比

| 方案 | 工业匹配 | 结论 |
|------|----------|------|
| **YOLOv8/v11** | 高 | ✅ 采用：Python 生态、HR 现栈对齐、train/export/track 一体 |
| Faster R-CNN | 中 | 精度略高但部署重；不作为首选 |
| 语义分割 | 中 | 需像素级标注；工位 A 以框检为主，分割放 E/A 增强版 |
| 传统 blob+特征 | 低 | 仅作 baseline 对比脚本 |

### 必做增强

| 项 | 原因 |
|----|------|
| 分层划分 train/val/test | 防止同源泄漏 |
| Mosaic / MixUp（YOLO 默认） | 小缺陷增强 |
| 混淆矩阵 + PR 曲线 | 找「易混淆缺陷类」 |
| conf/iou 阈值扫描 | 平衡漏检 vs 过杀 |
| 导出 ONNX + 本机 benchmark | 部署与加速经验 |

### 默认数据集

**NEU surface defect detection**（6 类：crazing, inclusion, patches, pitted, rolled, scratches）

---

## 2. 工位 B — 尺寸测量

### 结论

> **OpenCV Charuco 标定 + 亚像素边缘（cv2.cornerSubPix / Canny + fitLine）+ 像素比例尺**。

| 模块 | 选型 |
|------|------|
| 标定 | Charuco（比纯棋盘格更鲁棒） |
| 边缘 | Gaussian blur → Canny → 轮廓/直线拟合 |
| 判定 | 公差带 + 可选 CPK（≥30 样本） |

Halcon/VisionPro：**用 OpenCV 实现同等流程**，文档中维护「算子对照表」（见 `docs/optical/`）。

---

## 3. 工位 C — 定位引导

### 结论

> **Phase 1：OpenCV 模板匹配（matchTemplate + NMS）**  
> **Phase 2：YOLO-Pose 或关键点**，与工位 A 共用 ultralytics 栈。

手眼标定：Eye-to-Hand 4×4 齐次矩阵，`station_c_locate/calib/hand_eye.yaml` 存储。

---

## 4. 工位 D — OCR

### 结论

> **PaddleOCR**（检测+识别 pipeline）；规则层用 Python `re` + 校验位算法。

备选 EasyOCR（依赖轻但中文工业字体略弱）。

---

## 5. 工位 E — 3D + 跟踪

| 子任务 | 选型 |
|--------|------|
| 深度/点云 | Open3D 平面分割 + 高度差 |
| 多目标跟踪 | Ultralytics `model.track()` BoT-SORT |

无 3D 相机阶段：用 **NYU Depth V2** 或 **合成 depth PNG** 练算法。

---

## 6. Copilot 层

| 模块 | 选型 | 理由 |
|------|------|------|
| RAG 框架 | **LangChain** | 运维问答与 Tool 生态成熟 |
| 向量库 | FAISS | 轻量、本机可跑 |
| 嵌入 Lite | sentence-transformers `paraphrase-multilingual-MiniLM-L12-v2` | 小、快 |
| 嵌入 Full | bge-large-zh-v1.5 | 中文规范/SOP |
| LLM Full | 通义 Qwen API 或本地 Ollama Qwen2.5 | 可切换 |
| Agent | LangChain `AgentExecutor` + 自定义 Tools | 查 metrics JSON、读日志 |

---

## 7. 训练与分布式

| 场景 | 平台 | 脚本 |
|------|------|------|
| YOLO 单机 100+ epoch | AutoDL RTX 4090 | `station_a_defect/scripts/train.py` |
| YOLO DDP 多卡 | AutoDL 2×4090 | `train.py --ddp` + `torchrun` |
| 免费试跑 | Kaggle 30h/week GPU | 同脚本，改 paths |
| 国内备选 | 魔搭 Notebook / 恒源云 | 见 OPERATIONS_GUIDE |

---

## 8. 推理加速

优先级：**PyTorch → ONNX → OpenVINO（Windows CPU/iGPU）→ TensorRT（Linux+NV）**

---

## 9. 暂不引入

- Halcon/VisionPro 商用授权（仅文档对照）
- C# WinForms 大 UI（Phase 3 可选薄壳）
- 自研 Transformer 检测头（分散精力）

---

## 10. Platform V2 — IVP-CAVE（2026-06-07 拍板）

**场景**：Phase 1 难例暴露的过杀/漏检/无工艺上下文；金属冲压表面质检。  
**详细规划**：[`docs/planning/PLATFORM_PHASE_II_CAVE.md`](docs/planning/PLATFORM_PHASE_II_CAVE.md)

### 结论

> **IVP-CAVE 瀑布架构**：T0 YOLO + 双级异常检测 → T1 融合路由 → T2 VLM 结构化判定 + 工艺 RAG → T3 Policy 与记忆库反馈。异常检测与 VLM 为 **标准模块**。

### 子模块选型

| 层级 | 模块 | 选型 | 备选 |
|------|------|------|------|
| T0 感知 | 目标检测 | YOLOv8/v11（保持 Phase 1） | RT-DETR 实验分支 |
| T0 感知 | 全图 AD | **EfficientAD**（anomalib） | PaDiM |
| T1 融合 | ROI AD | **PatchCore + DINOv2-ViT-S** | ViT+MoCo |
| T1 融合 | 记忆库 | FAISS 三级库（normal / hard / confirmed） | — |
| T2 认知 | VLM | **Qwen2.5-VL-7B** 本地 INT4 | Qwen-VL API |
| T2 认知 | 工艺 RAG | 现有 FAISS + bge-large-zh | — |
| T3 决策 | Policy | YAML Preset + JSON schema 输出 | — |
| T3 反馈 | 增量 | 记忆库更新 + 可选 LoRA | 全量 YOLO 重训 |

### 默认 Preset

`mass_complex`：全图+ROI AD，灰区 ~15% 进 VLM，在线 P95 <200ms。

### V2 暂不引入

- 100% 在线全图 VLM（成本与节拍不可接受）
- Halcon Deep Learning 闭源栈（文档对照即可）
- 端到端单一 VLM 替代全链路（不可验收）
