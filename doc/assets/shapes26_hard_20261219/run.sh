#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../.."
out="${1:?Use a new scratch directory}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
p="${PYTHON_BIN:-/home/hehui/miniconda3/envs/dqwbc/bin/python}"
export PATH="$(dirname "$p"):$PATH"
export LD_LIBRARY_PATH="$("$p" -c 'import sysconfig,sys; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run_sweep(){
    local name="$1" heading="$2" offset="$3" seed="$4" per=144
    local model="DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/esra_current_time_level02_shapes26_s44"
    local objects=sugar_box,plastic_banana,power_drill,pitcher,blue_tea_box,lipton_tea,book_holder_3,phillips_screwdriver,clear_box
    if [[ $name == random ]];then per=60; objects=all; fi
    [[ ! -e "$out/$name" ]] || return 2
    echo "$(date -Iseconds) $name"
    OFFSET="$offset" HEADING="$heading" SWEEP="$name" "$p" -Bu "$here/sweep.py" --run_dir "$model" --checkpoint 30000 --objects "$objects" --seed "$seed" --envs_per_object "$per" --episodes_per_object "$per" --device cuda:0 --motion_level Level02 --output_dir "$out/$name" > "$out/$name.log" 2>&1 || { tail -26 "$out/$name.log"; return 1; }
    if grep -iE 'overflow|out of memory|illegal memory|dropped contacts|buffer too small|lost contacts|increase.*buffer|cuda error|physx error' "$out/$name.log"; then return 2; fi
    grep -E 'macro success|Frame count' "$out/$name.log"
}
shift
if (( $# )); then run_sweep "$@"; exit; fi
run_sweep front 0 0 33101
run_sweep random 0 0 32001
run_sweep left 12 0 33101
run_sweep right -12 0 33101
run_sweep offset 0 15 33101
