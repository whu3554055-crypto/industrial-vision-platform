# 工位 A T1：魔搭 DSW 踩坑与改本机决策

**日期**：2026-06-08  
**里程碑**：V2-Lite T1-1 / T1-2（8n fine-tune + yolo11n A/B）  
**结论**：T1 **改在 Windows 本机**（`run_t1_local.py`）执行；魔搭流程保留为 [`STATION_A_T1_MODELSCOPE.md`](../training/STATION_A_T1_MODELSCOPE.md) 备选。

---

## 为什么放弃魔搭作为主路径

| 期望（魔搭初衷） | 实际 |
|------------------|------|
| GPU + PyTorch 开箱即用 | DSW 预装 **tensorflow / spacy / lmdeploy / numpy2 / opencv4.13** 等大杂烩 |
| 上传 zip → 一条命令训练 | 系统 `pip` 与 YOLO 栈 **版本互斥**，修一个坏一个 |
| 环境稳定可复现 | 每次 pip 一片红 ERROR，且行为随镜像漂移 |

**根因**：不是 YOLO 脚本写错，而是 **托管 Notebook 的「全局 Python」与 T1 钉死依赖（ultralytics 8.3 + numpy 1.26 + opencv 4.10）不兼容**。在系统里硬装等于和整个 DSW 栈打架。

**`.venv-ms` 为何仍别扭**：虽能隔离 numpy/opencv，但仍需额外 pip、继承 torch 的配置心智成本高，与「开箱即用」叙事不一致——是 **战术 workaround**，不是战略方案。

---

## 踩坑清单（按出现顺序）

### 1. Shell CRLF（`$'\r'` / `pipefail` invalid）

- **现象**：`.sh` 在 Linux 报 `$'\r'`、选项解析失败  
- **原因**：Windows 检出 CRLF  
- **处理**：改 Python 入口 `bootstrap_modelscope_t1.py`；`.gitattributes` 钉 `*.sh` LF  

### 2. 系统 pip 依赖地狱

- **现象**：`pip install numpy==1.26.4` 成功但满屏红 ERROR（opencv 要 numpy≥2、lmdeploy 与 peft 冲突等）  
- **原因**：动的是 **系统 site-packages**  
- **教训**：**不要**在 DSW 系统 Python 里 pip numpy/opencv/ultralytics  

### 3. numpy 2.x ↔ ultralytics 8.3

- **现象**：`AttributeError: numpy has no attribute 'trapz'`（`metrics.py` 算 AP）  
- **原因**：numpy 2 移除 `np.trapz`；或 opencv 4.13 把 numpy 拉回 2.x  
- **处理**：venv 内钉 numpy 1.26 + opencv 4.10  

### 4. ultralytics 8.4+ / AMP → yolo26n.pt

- **现象**：`OSError` 加载残缺权重  
- **原因**：AMP 检查下载 yolo26n，弱网/镜像失败  
- **处理**：`finetune.amp: false` + 钉 ultralytics 8.3.79  

### 5. 清华 pip `from versions: none`

- **现象**：魔搭上清华源偶发无包  
- **处理**：bootstrap 多源轮询（阿里 / 清华 / USTC / pypi.org）  

### 6. bootstrap 逻辑 bug

- **现象**：`FileNotFoundError: venv python missing`（首次必挂）  
- **原因**：venv 未创建就调 `venv_python()`  
- **处理**：`_venv_python_path()` 先判断再创建  

### 7. 训练长时间无终端输出

- **现象**：像假死  
- **原因**：`pip -q` 静默 + epoch 日志缓冲 + 50ep×2 本就要 1～3h  
- **判断**：另开终端 `nvidia-smi` + `tail results/.../results.csv`  

---

## 改本机的理由（2026-06-08 拍板）

| 维度 | 本机（RTX 3060 Laptop 6GB） | 魔搭 DSW |
|------|----------------------------|----------|
| 环境 | 根目录 `.venv` 已验证，无二次 pip 大战 | 需 `.venv-ms` + 锁定 requirements |
| 显存 | `gpu_batch.py` 自动 batch=4，OOM 可控 | 24G 但环境成本高 |
| 迭代 | 冒烟 / 正式 / 验收一条链 | 打包上传解压 + 排障 |
| 复现 | 与 Phase1 本机 ONNX/推理同栈 | 镜像漂移风险 |

本机 T1 已于 **2026-06-08** 跑通并完成验收，见 [`explain/station_a_t1_explanation.md`](../../explain/station_a_t1_explanation.md)。

---

## 魔搭何时仍可用

- 本机 GPU 不可用、仅临时借 GPU 24G  
- 已接受「先建 `.venv-ms`、preflight-only 再长跑」  
- 流程：[`STATION_A_T1_MODELSCOPE.md`](../training/STATION_A_T1_MODELSCOPE.md)

---

## 相关 commit / 文件

| 文件 | 用途 |
|------|------|
| `run_t1_local.py` | **T1 默认入口** |
| `bootstrap_modelscope_t1.py` | 魔搭备选 |
| `requirements-modelscope.txt` | 魔搭 venv 锁定 |
| `docs/training/STATION_A_T1_LOCAL.md` | 本机操作手册 |
