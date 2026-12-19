#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
out="${1:?Choose a scratch directory}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
cd "$root"
p="${PYTHON_BIN:-/home/hehui/miniconda3/envs/dqwbc/bin/python}"
export PATH="$(dirname "$p"):$PATH"
export LD_LIBRARY_PATH="$("$p" -c 'import sysconfig,sys; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run_replay(){
    local code="$1" step="$2" count="$3" seed="$4" model
    case "$code" in
        N) model=no_margin ;;
        D) model=current_distance ;;
        I) model=itg_pos ;;
        T) model=current_time ;;
        *) return 1 ;;
    esac
    local dest="$out/$code$step" folder="$root/DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/esra_${model}_level02_shapes26_s44"
    [[ ! -e "$dest" ]] || return 2
    echo "$(date -Iseconds) $dest"
    "$p" -Bu "$here/paired.py" --run_dir "$folder" --checkpoint "$step" --seed "$seed" --envs_per_object "$count" --episodes_per_object "$count" --device cuda:0 --motion_level Level02 --output_dir "$dest" > "$dest.log" 2>&1 || { tail -32 "$dest.log"; return 1; }
    if grep -iE 'overflow|out of memory|illegal memory|dropped contacts|buffer too small|lost contacts|increase.*buffer|cuda error|physx error' "$dest.log"; then return 2; fi
    test "$(wc -l <"$dest/episodes.csv")" -eq "$((26*count+1))"
    grep 'macro success' "$dest.log"
}
shift
if (( $# )); then run_replay "$@"; exit; fi
for m in T I; do run_replay "$m" 30000 60 32001; done
for m in T I; do run_replay "$m" 25000 40 32002; done
