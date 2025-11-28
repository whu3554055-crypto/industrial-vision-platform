# 数据目录说明

| 路径 | 内容 | Git |
|------|------|-----|
| `raw/` | 原始下载（NEU 压缩包、标定照片） | ignore |
| `processed/` | YOLO 格式、标定 yaml | ignore |
| `samples/` | 小样本，本机 verify 用 | 可入库 |
| `cache/` | 临时缓存 | ignore |

环境变量 `DATA_ROOT` 可覆盖工位 A 数据集根路径。

准备 NEU-DET：

```powershell
python station_a_defect\scripts\prepare_neu_det.py
```
