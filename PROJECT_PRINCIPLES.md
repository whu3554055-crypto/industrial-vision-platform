# 项目协作原则

> 与 `LLM-Train` 隔离；工程习惯对齐：先决策、config 驱动、本机校验 + 线上长跑。

---

## 1. 最终目标

通过 **一条产线、五个工位 + Copilot** 获得工业视觉 + 大模型应用的**真实踩坑经验**，核心能力：

- 机器学习：数据划分、增强、损失、指标、过拟合/欠拟合诊断
- 视觉：OpenCV 传统算法 + YOLO 深度学习 + OCR + 3D 基础
- 调参 / 训练：超参、阈值、学习率、早停、难例迭代
- 算法优化：推理加速（ONNX/TensorRT）、多线程 pipeline
- 工程化：配置化、可复现、日志、版本化模型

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
