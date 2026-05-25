# 工位 B Charuco 标定踩坑（实拍 vs 合成）

**日期**：2026-06-06  
**阶段**：Phase 2 工位 B — 无工业相机条件下标定与测量链路  
**环境**：Windows 10、Python 3.12.10、OpenCV 4.x、手机相机 4160×1860

---

## 背景

工位 B 需要 `camera_intrinsics.yaml` + `mm_per_pixel` 才能跑 `measure.py`。无工业相机时有两条路：

| 路径 | 做法 | 目的 |
|------|------|------|
| **实拍** | 打印 Charuco → 手机拍 20+ 张 → `calibrate.py` | 理解真实标定踩坑 |
| **合成（路线 A）** | `generate_synthetic_calibration.py` | 无硬件跑通全流程 |

---

## 实拍标定

### 命令

```powershell
python station_b_measure\scripts\calibrate.py --input data\raw\calibration
python station_b_measure\scripts\diagnose_calibration.py --input data\raw\calibration
```

### 指标

| 项 | 结果 | 目标 |
|----|------|------|
| 图片总数 | 21 | — |
| 有效参与标定（≥4 角点） | **20** | ≥15 |
| 满板角点（24/24） | **1 张** | 建议多数 ≥18 |
| 半板以下（<12 角点） | **11 张** | 尽量少 |
| **RMS 重投影误差** | **3.98 px** | **<0.5 px** ❌ |

```yaml
# data/processed/calibration/camera_intrinsics.yaml（实拍，已被合成覆盖前）
num_images: 20
rms_error_px: 3.976738374231557
image_size: [4160, 1860]
```

### 逐张诊断摘要

- 最好 5 张单张误差约 **0.8–1.3 px**（算法与相机并非完全不可用）
- 最差 5 张约 **4.4–6.8 px**（大角度、角点少、模糊）
- 唯一满板 24 角点图 `IMG20260606201216.jpg` 仍有 **4.4 px** → 指向**系统性误差**（打印比例），而非单纯「张数不够」

---

## 根因分析

### 1. 半板拍摄过多（数据质量）

- 配置满板应有 `(5-1)×(7-1)=24` 个 Charuco 角点
- 20 张有效图中 **11 张 <12 角点**，多为远距离或大倾角，只露出板子一角
- 角点过少时位姿约束弱，联合标定噪声大

**教训**：标定照不是「凑张数」，而是「每张尽量看到整板大部分」。目标：每张 **≥18** 角点，15–25 张即可。

### 2. 打印比例未验证（系统性误差）

- `config.yaml` 假定方格 **30 mm**，`marker_length_mm: 22`
- 若打印时「适应页面」缩放，物理尺寸与配置不一致 → 即使检测成功，RMS 也会系统性偏高
- 满板图仍 4+ px 是典型信号

**教训**：打印后用尺子量 2–3 块方格边长；与配置不符则改 `square_length_mm` / `marker_length_mm` 后重跑，而不是继续加拍。

### 3. 离群图拉高整体 RMS

- 删掉角点 <10 或单张 reproj >3 px 的图，RMS 仅从 ~3.98 降到 ~3.9，**不能**达到 <0.5
- 说明问题在采集规范 + 比例，不在个别坏图

### 4. 手机相机局限（可接受的学习成本）

- 自动对焦/曝光帧间变化、JPEG 压缩、手持抖动
- 无统一光源，反光会影响 ArUco 检测
- 工业现场会换工业相机 + 固定焦距 + 面光源；学习阶段用手机可接受，但指标不要与合成/工业标定直接对比

---

## 改动：合成标定（路线 A）

### 命令

```powershell
python station_b_measure\scripts\generate_synthetic_calibration.py
python station_b_measure\scripts\measure.py --image data\raw\calibration_synth\synth_000.png
```

### 指标对比

| 项 | 实拍（手机） | 合成 |
|----|-------------|------|
| RMS | 3.98 px ❌ | **0.22 px** ✅ |
| num_images | 20 | 30 |
| mm_per_pixel | 未写入 | **0.200307**（Z=600 mm） |
| fx 恢复误差 | — | vs ground truth **0.93%** |

```yaml
# data/processed/calibration/camera_intrinsics.yaml（当前使用）
synthetic: true
rms_error_px: 0.2188
mm_per_pixel: 0.200307
working_distance_mm: 600.0
source_images: data/raw/calibration_synth
```

---

## 结论与建议

1. **无硬件学全流程**：用 `generate_synthetic_calibration.py`，Orchestrator 工位 B verify 可通过。
2. **实拍的价值**：理解「半板 / 打印比例 / 离群图」为何让 RMS 不合格；简历/面试可讲真实踩坑。
3. **若重试实拍**：量方格 → 改 config → 每张 ≥18 角点 → 删差图 → 目标 RMS <0.5 px。
4. **测量链**：实拍标定通过后还需标准件图 + `mm_per_pixel`；合成脚本已自动写入后者。

---

## 相关文件

| 文件 | 说明 |
|------|------|
| `station_b_measure/scripts/calibrate.py` | 实拍标定 |
| `station_b_measure/scripts/diagnose_calibration.py` | 逐张诊断 |
| `station_b_measure/scripts/generate_synthetic_calibration.py` | 合成标定（无硬件） |
| `station_b_measure/config.yaml` | 板尺寸与路径 |
| `data/raw/calibration/` | 手机实拍原图（21 张，保留作对比） |
| `data/raw/calibration_synth/` | 合成标定图（30 张） |
