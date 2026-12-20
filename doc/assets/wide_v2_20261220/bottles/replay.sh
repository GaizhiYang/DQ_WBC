#!/usr/bin/env bash
# Run with the dqwbc environment active. Use a new scratch directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:?Pass an empty scratch directory}"
out=$(cd "$1" && pwd)
cd "$here/../../../.."
export LD_LIBRARY_PATH="$(python -c 'import sysconfig,sys; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SWEEP=random WANDB_MODE=disabled CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
model=DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/hybrid_wide_v2_current_time_level02_shapes26_s44
for key in full exclude_top top side; do
    [[ ! -e "$out/$key" && ! -e "$out/$key.log" ]] || exit 2
    python -Bu "$here/measure.py" --run_dir "$model" --checkpoint 15000 \
        --objects bleach_cleanser,blue_moon,magic_clean,potato_chip_1 --seed 41419 \
        --envs_per_object 180 --episodes_per_object 180 --device cuda:0 --motion_level Level02 \
        --output_dir "$out/$key" > "$out/$key.log" 2>&1 || { tail -26 "$out/$key.log";exit 1; }
    grep -e 'Saved 720' -e 'Frame count' "$out/$key.log"
done
