#!/usr/bin/env bash
# Run from the repository root in the dqwbc environment.
set -euo pipefail
: "${OUT:?Set OUT to an empty scratch directory}"
mkdir -p "$OUT"
export WANDB_MODE=disabled MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$(python -c 'import sys,sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
run=DQ_high-level/DQ_teacher/d1-piper-pick-shapes45-ekf/hybrid_wide_v3_xdown_current_time_level02_shapes45_s44
for step in 15000 30000; do
    path="$OUT/$step"
    [[ ! -e "$path" && ! -e "$path.log" ]] || exit 2
    SHIFT_DEG=0 SWEEP=random python -Bu doc/assets/wide_twist_20261221/probe.py \
        --run_dir "$run" --checkpoint "$step" --seed 62101 \
        --envs_per_object 20 --episodes_per_object 20 --device cuda:0 --motion_level Level02 \
        --output_dir "$path" > "$path.log" 2>&1 || { tail -12 "$path.log"; exit 1; }
    grep 'Saved .* episodes' "$path.log"
done
