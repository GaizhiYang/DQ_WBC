#!/usr/bin/env bash
# From DQ_WBC root. Each run is deterministic, with one episode per environment.
set -euo pipefail
out=$(realpath -m "$1"); shift; mkdir -p "$out"
here=$(cd "$(dirname "$0")" && pwd)
d=DQ_high-level/DQ_teacher/d1-piper-pick-shapes45-ekf
export WANDB_MODE=disabled MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$HOME/miniconda3/envs/dqwbc/bin:$PATH"
export LD_LIBRARY_PATH="$(python -c 'import sys,sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for key in "$@"; do
 ck=25000
 case "$key" in
 W) run=hybrid_wide_limit_v4;;
 F|NoJ|NoR|Zero|F20) run=hybrid_wide_feedback_limit_v4; if [[ "$key" = F20 ]]; then ck=20000; fi;;
 *) echo "unknown model $key";exit 1;;
 esac
 echo "Start $key $(date +%T)"
 TEST_KEY="$key" python -Bu doc/assets/hybrid_grasp_20261219/ablation.py _launch standard "$here/probe.py" --run_dir "$d/${run}_current_time_level02_shapes45_s44" --checkpoint "$ck" --seed "${SEED:-42201}" --envs_per_object 40 --episodes_per_object 40 --device cuda:0 --motion_level Level02 --output_dir "$out/$key" >"$out/$key.log" 2>&1 || { tail -20 "$out/$key.log";exit 1; }
 grep -Ei 'Saved [0-9]+ episodes|macro success' "$out/$key.log"|tail -2 || true
done
