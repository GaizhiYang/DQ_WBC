#!/usr/bin/env bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/../../../DQ_high-level"
P="${PYTHON_BIN:-/home/hehui/miniconda3/envs/dqwbc/bin/python}"
export PATH="$(dirname "$P"):$PATH"
export LD_LIBRARY_PATH="$("$P" -c 'import sys;print(sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
"$P" -u "$D/grid_probe.py" --run_dir DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_multi30_s44 --checkpoint "${STEP:-25000}" --seed 2026 --episodes_per_object 34 --envs_per_object 34 --output_dir "$1"
