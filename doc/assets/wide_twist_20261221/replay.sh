#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export WANDB_MODE=disabled MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$(python -c 'import sys,sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
run=DQ_high-level/DQ_teacher/d1-piper-pick-shapes45-ekf/hybrid_wide_v3_xdown_current_time_level02_shapes45_s44
: "${OUT:?Set OUT to an empty scratch directory}"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
for tag in "$@"; do
  dest="$OUT/$tag"
  [[ ! -e "$dest" ]] || exit 2
  echo "$tag" "$(date)"
  SHIFT_DEG=$tag SWEEP=random python -Bu "$root/probe.py" --run_dir "$run" --checkpoint 30000 --seed "${SEED:-32500}" \
    --envs_per_object "${N:-20}" --episodes_per_object "${N:-20}" --device cuda:0 --motion_level Level02 \
    --output_dir "$dest" > "$dest.log" 2>&1 || { tail -12 "$dest.log"; exit 1; }
  grep 'Saved .* episodes' "$dest.log"
done
