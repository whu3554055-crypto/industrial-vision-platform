# 工位 A T1：魔搭备选流程（无本地 GPU 时用）

> **默认请用本机**：[`STATION_A_T1_LOCAL.md`](STATION_A_T1_LOCAL.md)  
> GPU 镜像：`ubuntu22.04-cuda12.1.0-py311-torch2.3.1`  
> **关键**：用仓库内 **`.venv-ms` 独立环境**，不要往 DSW 系统 Python 里 pip

---

## ① 本机：打包

```powershell
cd D:\repo\industrial-vision-platform
.\.venv\Scripts\Activate.ps1

# 可选：先冒烟确认脚本无语法错误
python station_a_defect\scripts\bootstrap_modelscope_t1.py --help

# 打包（含 verify_dataset + yolo11n.pt + 便携 data.yaml）
python station_a_defect\scripts\pack_modelscope_upload.py
```

成功标志：根目录出现 **`ivp_t1_modelscope.zip`**（约 80MB+），日志含 `Wrote ... ivp_t1_modelscope.zip`。

若 yolo11n 下载失败，手动：

```powershell
curl.exe -L --ssl-no-revoke -o checkpoints\station_a\cache\yolo11n.pt "https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
python station_a_defect\scripts\pack_modelscope_upload.py
```

---

## ② 魔搭：上传

1. 打开 DSW Notebook（GPU 实例）
2. 文件管理器 → **`/mnt/workspace/`** → 上传 **`ivp_t1_modelscope.zip`**
3. 等待上传完成（约 80MB）

---

## ③ 魔搭：解压（终端）

**建议清空旧目录再解压**，避免混用旧脚本：

```bash
cd /mnt/workspace

# 若之前跑失败过，删掉旧代码和坏 venv（数据在 zip 里，可安全删）
rm -rf industrial-vision-platform

mkdir -p industrial-vision-platform
unzip -q /mnt/workspace/ivp_t1_modelscope.zip -d industrial-vision-platform

# 确认关键文件存在
ls -la industrial-vision-platform/station_a_defect/scripts/bootstrap_modelscope_t1.py
ls -la industrial-vision-platform/station_a_defect/requirements-modelscope.txt
ls -la industrial-vision-platform/checkpoints/station_a/best.pt
ls -la industrial-vision-platform/checkpoints/station_a/cache/yolo11n.pt
ls industrial-vision-platform/data/processed/neu_det/images/train | head
```

---

## ④ 魔搭：环境自检（推荐，约 2 分钟）

```bash
cd /mnt/workspace/industrial-vision-platform
export IVP_ROOT=/mnt/workspace/industrial-vision-platform
export DATA_ROOT=/mnt/workspace/industrial-vision-platform/data/processed/neu_det

# 清掉可能污染 cwd 的残缺权重
rm -f yolo26n.pt yolo11n.pt yolov8n.pt

# 只建 venv + 装依赖 + 验 CUDA，不训练
python station_a_defect/scripts/bootstrap_modelscope_t1.py --preflight-only
```

成功标志：

- `Preflight OK: data + weights + scripts`
- `Creating venv ...` 或 `venv exists`
- `venv OK: numpy/cv2/ultralytics 1.26.4 4.10.0 ...`
- `CUDA NVIDIA ...`
- `=== Preflight-only OK ===`

若失败：加 `--recreate-venv` 重建 venv：

```bash
python station_a_defect/scripts/bootstrap_modelscope_t1.py --recreate-venv --preflight-only
```

---

## ⑤ 魔搭：正式训练（8n 50ep + 11n 50ep）

```bash
cd /mnt/workspace/industrial-vision-platform
export IVP_ROOT=/mnt/workspace/industrial-vision-platform
export DATA_ROOT=/mnt/workspace/industrial-vision-platform/data/processed/neu_det

python station_a_defect/scripts/bootstrap_modelscope_t1.py
```

**OOM（显存不足）**：

```bash
BATCH_SIZE=8 python station_a_defect/scripts/bootstrap_modelscope_t1.py
```

**快速冒烟（3 epoch，验流程）**：

```bash
python station_a_defect/scripts/bootstrap_modelscope_t1.py --smoke
```

训练完成后下载：**`/mnt/workspace/industrial-vision-platform/modelscope_t1_output.zip`**

---

## ⑥ 本机：验收

```powershell
cd D:\repo\industrial-vision-platform
# 把 modelscope_t1_output.zip 放到仓库根目录
python station_a_defect\scripts\eval_t1_finetune_ab.py --zip .\modelscope_t1_output.zip
```

对比 T0 基线 FN/FP，再决定是否替换产线 `best.pt`。

---

## 不要做的事

| 不要 | 原因 |
|------|------|
| 系统 `pip install numpy/opencv/ultralytics` | 与 DSW 预装包冲突 |
| 解压到错误目录不设 `IVP_ROOT` | preflight 找不到 data/weights |
| 只用清华 pip 源 | 魔搭上常 `from versions: none`（bootstrap 会自动换源） |
| 手动升 ultralytics 8.4+ | AMP 会拉 yolo26n.pt 导致失败 |

---

## 故障速查

| 现象 | 处理 |
|------|------|
| `venv python missing`（首次） | 已修复；重新打包上传最新 bootstrap |
| `Preflight failed` | 检查解压路径、`IVP_ROOT`、zip 是否完整 |
| pip 一片红 ERROR | venv 内可忽略 DSW 系统包冲突 |
| `np.trapz` / numpy ABI | `--recreate-venv` 重建 `.venv-ms` |
| 训练 OOM | `BATCH_SIZE=8` 或 `--smoke` 先验流程 |

只跑 8n（跳过 11n）：

```bash
.venv-ms/bin/python station_a_defect/scripts/run_t1_finetune_ab.py --pack --skip-11n
```
