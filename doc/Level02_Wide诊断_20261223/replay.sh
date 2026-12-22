#!/usr/bin/env bash
# Run from repository root with the dqwbc environment. One independent process per condition.
set -euo pipefail
out=$(realpath -m "$1")
mkdir -p "$out"
here=$(cd "$(dirname "$0")" && pwd)
f=DQ_high-level/DQ_teacher/d1-piper-pick-shapes45-ekf/hybrid_wide_feedback_limit_v4_current_time_level02_shapes45_s44
export WANDB_MODE=disabled CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$HOME/miniconda3/envs/dqwbc/bin:$PATH"
export LD_LIBRARY_PATH="$(python -c 'import sys,sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
shift
for v in "$@"; do
 echo "Start $v $(date +%T)"
 WIDE_PROBE="$v" python -Bu doc/assets/hybrid_grasp_20261219/ablation.py _launch standard "$here/probe.py" \
   --run_dir "$f" --checkpoint 25000 --seed "${SEED:-42201}" --envs_per_object 40 --episodes_per_object 40 \
   --device cuda:0 --motion_level Level02 --output_dir "$out/$v" >"$out/$v.log" 2>&1 || { tail -16 "$out/$v.log" |cut -c1-210;exit 1; }
 grep -E '^Saved 1800' "$out/$v.log"
done
