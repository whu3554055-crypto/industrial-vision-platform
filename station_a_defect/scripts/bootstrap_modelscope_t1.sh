#!/usr/bin/env bash
# T1 魔搭一键：装依赖 → 校验 → 8n+11n 双路训练 → 打 zip
# 用法（在解压后的仓库根目录）：
#   export IVP_ROOT=/mnt/workspace/industrial-vision-platform
#   python station_a_defect/scripts/bootstrap_modelscope_t1.py
# 或：bash station_a_defect/scripts/bootstrap_modelscope_t1.sh
# 文档：docs/training/STATION_A_T1_MODELSCOPE.md

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT}"

export IVP_ROOT="${IVP_ROOT:-${ROOT}}"
export DATA_ROOT="${DATA_ROOT:-${IVP_ROOT}/data/processed/neu_det}"

echo "IVP_ROOT=${IVP_ROOT}"
echo "DATA_ROOT=${DATA_ROOT}"

# 薄封装：优先 Python 入口，避免 Windows CRLF 导致 bash 报错
exec python station_a_defect/scripts/bootstrap_modelscope_t1.py "$@"
