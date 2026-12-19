#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../.."
out="${1:?choose an empty output root}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
p="${PYTHON_BIN:-/home/hehui/miniconda3/envs/dqwbc/bin/python}"
export PATH="$(dirname "$p"):$PATH"
export LD_LIBRARY_PATH="$("$p" -c 'import sysconfig,sys; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
model=DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/esra_current_time_level02_shapes26_s44
shift
if (( $#==0 )); then set -- native order unpair quarter half unpair2; fi
for mode in "$@"; do
    [[ ! -e "$out/$mode" ]] || exit 2
    echo "$(date -Iseconds) $mode"
    MODE="$mode" SWEEP=random "$p" -Bu "$here/probe.py" --run_dir "$model" --checkpoint 30000 --objects all --seed 32001 --envs_per_object 60 --episodes_per_object 60 --device cuda:0 --motion_level Level02 --output_dir "$out/$mode" > "$out/$mode.log" 2>&1 || { tail -25 "$out/$mode.log"; exit 1; }
    if grep -iE 'overflow|out of memory|illegal memory|dropped contacts|buffer too small|lost contacts|increase.*buffer|cuda error|physx error' "$out/$mode.log"; then exit 2; fi
    grep -E 'macro success|Frame count|intervention mode' "$out/$mode.log"
done
