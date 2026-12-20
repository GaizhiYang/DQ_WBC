#!/usr/bin/env bash
# From the repo root with dqwbc active. Each case gets a fresh scratch directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
mkdir -p "${1:?Pass a scratch directory}"
out=$(cd "$1" && pwd)
shift
export LD_LIBRARY_PATH="$(python -c 'import sysconfig,sys; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export WANDB_MODE=disabled CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root=DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf
for key in "$@"; do
    export CASE=$key SWEEP=random OFFSET=0 HEADING=0
    ck=15000
    n=60
    seed=32001
    model=$root/hybrid_wide_v2_current_time_level02_shapes26_s44
    launcher=("$here/probe.py")
    if [[ $key == aligned* ]]; then
        model=$root/esra_aligned_v2_current_time_level02_shapes26_s44
        launcher=("$here/../hybrid_grasp_20261219/ablation.py" _launch aligned_t "$here/../shapes26_hard_20261219/sweep.py")
        if [[ $key == aligned30 ]]; then ck=30000; fi
    fi
    [[ ! -d "$out/$key" ]] || exit 2
    echo "$(date '+%T') $key"
    python -Bu "${launcher[@]}" --run_dir "$model" --checkpoint "$ck" --objects all --seed "$seed" \
        --envs_per_object "$n" --episodes_per_object "$n" --device cuda:0 --motion_level Level02 \
        --output_dir "$out/$key" > "$out/$key.log" 2>&1 || { tail -24 "$out/$key.log"; exit 1; }
    grep -E "Saved [0-9]+ episodes|Frame count" "$out/$key.log"
done
