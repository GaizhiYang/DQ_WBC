#!/usr/bin/env bash
# Reproduce the fixed-weight diagnostics. Pass an empty temporary working directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
mkdir -p "${1:?Pass a scratch directory}"
out=$(cd "$1" && pwd)
model=DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/hybrid_wide_current_time_level02_shapes26_s44
export LD_LIBRARY_PATH="$(python -c 'import sysconfig,sys; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export WANDB_MODE=disabled CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for key in w15 unlock demo front no_rot no_pos current; do
    export CASE=$key SWEEP=random OFFSET=0 HEADING=0
    objects=all
    seed=32001
    n=60
    case "$key" in
        w15) export CASE=full ;;
        unlock) export CASE=no_lock ;;
        front) export CASE=full SWEEP=front
            objects=sugar_box,plastic_banana,power_drill,pitcher,blue_tea_box,lipton_tea,book_holder_3,phillips_screwdriver,clear_box
            seed=33101
            n=144 ;;
    esac
    [[ ! -d "$out/$key" ]] || exit 2
    python -Bu "$here/probe.py" --run_dir "$model" --checkpoint 15000 --objects "$objects" --seed "$seed" \
        --envs_per_object "$n" --episodes_per_object "$n" --device cuda:0 --motion_level Level02 \
        --output_dir "$out/$key" > "$out/$key.log" 2>&1 || { tail -18 "$out/$key.log"; exit 1; }
    python "$here/reduce.py" "$out/$key"
done
python "$here/coverage.py"
python "$here/analysis.py"
python "$here/plot.py"
