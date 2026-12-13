#!/usr/bin/env bash
set -eu
folder="$(cd "$(dirname "$0")" && pwd)"
cd "$folder/../../../DQ_high-level"
python_bin="${PYTHON_BIN:-/home/hehui/miniconda3/envs/dqwbc/bin/python}"
export PATH="$(dirname "$python_bin"):$PATH"
export LD_LIBRARY_PATH="$("$python_bin" -c 'import sys;print(sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
"$python_bin" -u "$folder/lag_probe.py" --run_dir DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_multi30_s44 \
    --checkpoint 25000 --seed 39067 --envs_per_object 32 --episodes_per_object 128 --output_dir "$1"

