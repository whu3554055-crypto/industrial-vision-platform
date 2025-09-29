# Copilot Full 模式操作指南

> **执行位置**：始终在 **本机** 项目根目录 `D:\repo\industrial-vision-platform`  
> **不在 AutoDL 上跑**（Copilot 是运维/问答层，与 GPU 训练分工不同）

---

## 1. Lite vs Full 区别

| 档位 | 脚本 | LLM | 依赖 | 你已完成的步骤 |
|------|------|-----|------|----------------|
| **Lite** | `copilot/scripts/run_demo.py` | 无生成，仅检索+模板拼接 | `requirements-local-full.txt` | ✅ 步骤 1–3 已覆盖 |
| **Full RAG** | 同上 + 改 config | 通义 Qwen API 生成回答 | + `requirements-full.txt` + API Key | 需本节前置 |
| **Full Agent** | `copilot/scripts/run_agent.py` | Qwen + Tool 调用 | 同上 + 最好有训练指标 JSON | 需本节前置 |

---

## 2. 前置条件（按顺序）

### 2.1 基础环境（你已完成 ✅）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
python scripts\verify_env.py
python copilot\scripts\run_demo.py "漏检增多应该怎么调参？"
```

Lite 能正常输出检索上下文即通过。

### 2.2 安装 Full 额外依赖（你来执行，高成本）

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
pip install -r requirements-full.txt
```

会安装 `dashscope`（通义 SDK）。**不会**自动安装大体积 embedding 模型（Lite 已用的 MiniLM 足够 RAG）。

### 2.3 配置 API Key（你来执行）

1. 复制环境变量模板：

```powershell
copy .env.example .env
notepad .env
```

2. 填入通义 DashScope Key（阿里云控制台 → 模型服务灵积 → API-KEY）：

```
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxx
```

3. **PowerShell 当前会话加载 Key**（脚本读环境变量，不自动读 `.env` 文件）：

```powershell
# 方式 A — 手动设置（每次新开终端需重做）
$env:DASHSCOPE_API_KEY = "sk-xxxxxxxxxxxxxxxx"

# 方式 B — 从 .env 加载到当前会话
Get-Content .env | ForEach-Object {
  if ($_ -match '^\s*([^#=]+)=(.+)$') {
    Set-Item -Path "Env:$($matches[1].Trim())" -Value $matches[2].Trim()
  }
}

# 验证
python -c "import os; print('OK' if os.environ.get('DASHSCOPE_API_KEY') else 'MISSING')"
```

### 2.4 启用 RAG 生成式回答（改 config）

编辑 `copilot/config.yaml`：

```yaml
llm:
  provider: dashscope   # 从 template 改为 dashscope
  model: qwen2.5-7b-instruct   # 或 qwen-max（更强、更贵）
```

保存后运行 Full RAG Demo。

### 2.5 Agent 有意义的回答（可选但推荐）

Agent 工具会读取工位 A 训练指标。若尚未完成 NEU 线上训练，Agent 只能返回「No metrics」——**不算失败**，但建议完成 [`STATION_A_NEU_DET_CLOUD.md`](training/STATION_A_NEU_DET_CLOUD.md) 后再测 Agent：

```
本机路径：results/station_a/train_metrics.json
来源：线上下载或本机 smoke 训练生成
```

---

## 3. 脚本在哪里执行、执行什么

**所有命令均在：**

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1
# 确保 DASHSCOPE_API_KEY 已设置（见 §2.3）
```

### 3.1 Full RAG 问答 — `copilot/scripts/run_demo.py`

```powershell
# 默认问题
python copilot\scripts\run_demo.py

# 自定义问题
python copilot\scripts\run_demo.py "换型新增缺陷类要怎么做？"
python copilot\scripts\run_demo.py "conf 阈值怎么平衡漏检和过杀？"
```

**前置**：§2.2 + §2.3 + §2.4（`provider: dashscope`）  
**首次运行**：会下载 embedding 模型（Lite 若已跑过则已缓存），并构建 FAISS 索引到 `data/cache/`。

### 3.2 Full Agent — `copilot/scripts/run_agent.py`

```powershell
python copilot\scripts\run_agent.py
```

**前置**：§2.2 + §2.3 + **必须**有 `DASHSCOPE_API_KEY  
**行为**：

- **无 API Key**：降级为直接打印 Tools 结果（checkpoint 列表、metrics JSON），用于调试
- **有 API Key**：LangChain Agent 调用 Tools 回答「工位 A 最新训练指标是什么？」

**自定义 Agent 问题**：目前脚本写死一句中文问句；后续可改 `run_agent.py` 末尾或加 CLI 参数。

---

## 4. 知识库维护

规范文档路径：

```
copilot/knowledge/
└── vision_sop.md    ← 可增删改，改后删 cache 重建索引
```

改完知识库后 **删除缓存** 强制重建：

```powershell
Remove-Item -Recurse -Force data\cache\copilot_index_*
python copilot\scripts\run_demo.py "测试新问题"
```

---

## 5. 费用与网络说明

| 项 | 说明 |
|----|------|
| DashScope API | 按 token 计费；`qwen2.5-7b-instruct` 较便宜 |
| embedding | Lite 用本地 MiniLM，无 API 费用 |
| 网络 | 需能访问阿里云 DashScope |

---

## 6. 故障排查

| 现象 | 处理 |
|------|------|
| 仍输出「Lite 模式…模板」 | 检查 `copilot/config.yaml` 中 `llm.provider` 是否为 `dashscope` |
| `DASHSCOPE_API_KEY not set` | 按 §2.3 设置环境变量（仅 .env 不够） |
| Agent 报 LangChain 版本错 | `pip install -r requirements-local-full.txt` 重装 |
| 回答与规范无关 | 检查 `copilot/knowledge/` 内容；增大 `retrieval.top_k` |

---

## 7. 检查清单

- [ ] Lite Demo 已通过（步骤 3）
- [ ] `pip install -r requirements-full.txt`
- [ ] `.env` 已创建且 Key 有效
- [ ] 当前 PowerShell 会话已 `Set-Item Env:DASHSCOPE_API_KEY`
- [ ] `copilot/config.yaml` → `llm.provider: dashscope`
- [ ] `python copilot\scripts\run_demo.py` 返回生成式中文回答
- [ ] （可选）`train_metrics.json` 存在 → `python copilot\scripts\run_agent.py`
