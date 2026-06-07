# 项目协作原则

> 与 `LLM-Train` 隔离；工程习惯对齐：先决策、config 驱动、本机校验 + 线上长跑。

---

## 1. 最终目标

建成 **可复用、可扩展到真实产线** 的工业视觉软件基线（详见 [`PROJECT_VISION.md`](PROJECT_VISION.md)）：

- **业务**：冲压件（及同类零件）表面质检 — 缺陷、尺寸、定位、OCR、段差/跟踪，输出 OK/NG 与检验记录
- **技术栈**：YOLO + OpenCV + OCR + 3D/跟踪 + LangChain Copilot + 编排与部署
- **工程**：数据→训练→评估→ONNX→假产线→队列节拍→运维文档，指标 JSON + journal 可溯源
- **演进**：当前 NEU/合成验证架构；扩展真机标定、换型、MES 时少改模块边界

核心能力维度：机器学习指标与难例迭代、传统+深度视觉、推理加速与多线程、配置化可复现。

---

## 2. 本机 vs 线上分工（已拍板）

| 操作 | 在哪里做 |
|------|----------|
| 代码开发、单元校验、`verify_*.py` | **本机** `.venv` |
| 小批量试跑（≤5 epoch、单张推理） | 本机 GPU（可选） |
| YOLO 完整训练、DDP 分布式、大模型下载 | **线上** AutoDL / Kaggle / 魔搭 |
| Copilot Lite（BM25 + 小向量） | 本机 |
| Copilot Full（BGE + API / 本地 7B） | 按 OPERATIONS 拍板 |

**原则：代码不缩水。** 分布式训练脚本、完整 config、导出流程都在仓库里；跑不动的步骤给**可复制命令**，由你在线上执行。

---

## 3. 高成本操作（AI 只给指令，你来执行）

以下操作 **AI 不自动执行**，只输出具体命令：

- `pip install` 全量依赖 / 重装 PyTorch
- 下载 GB 级数据集或预训练权重
- 训练 >30 分钟或 >5 epoch
- 下载 bge / Qwen 等大模型
- Docker 镜像构建、TensorRT 编译

---

## 4. 协作节奏

```mermaid
flowchart LR
    A[读 ARCHITECTURE + ALGORITHM_DECISION] --> B[拍板选型]
    B --> C[本机 verify 通过]
    C --> D[线上训练 / 你执行]
    D --> E[指标回填 + 文档更新]
```

- 重大选型变更先更新 `ALGORITHM_DECISION.md`
- Git：仅你要求时提交；小粒度、中文 message

---

## 5. 环境

| 项 | 要求 |
|----|------|
| Python | **3.12.10** |
| 本机 CUDA | 12.x → `requirements-cuda.txt`（cu121 轮） |
| 工作目录 | `D:\repo\industrial-vision-platform` |

---

## 6. 阶段验收（见 ROADMAP.md）

每个工位必须能独立回答：

1. 数据从哪来、怎么标注、怎么划分？
2. 模型为什么选它、损失/指标是什么？
3. 调参改动了什么、指标变化多少？
4. 怎么部署推理、延迟多少？
5. 失败案例/N G 怎么分析与迭代？
