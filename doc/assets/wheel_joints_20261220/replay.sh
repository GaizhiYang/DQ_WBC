#!/usr/bin/env bash
# Run at the repository root with dqwbc active.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:?Pass a new directory for the raw wheel and joint records}"
scratch=$(cd "$1" && pwd)
cd "$here/../../.."
export SWEEP=random WANDB_MODE=disabled MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$(python -c 'import sys,sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
parent=DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf
legacy=DQ_high-level/DQ_teacher/d1-piper-pick-shapes-ekf
for key in wide itg aligned t w2 i45; do
    ck=15000
    names=all
    launcher=("$here/sense.py")
    case "$key" in
        wide) run="$parent/hybrid_wide_v2_current_time_level02_shapes26_s44";;
        aligned) run="$parent/esra_aligned_v2_current_time_level02_shapes26_s44"
                 launcher=(doc/assets/hybrid_grasp_20261219/ablation.py _launch aligned_t "$here/sense.py");;
        itg) run="$parent/esra_itg_pos_level02_shapes26_s44"; ck=30000;;
        t) run="$parent/esra_current_time_level02_shapes26_s44"; ck=30000;;
        w2) run="$legacy/esra_itg_w2_level02_shapes45_s44_1"; ck=30000;;
        i45) run="$legacy/esra_itg_pos_level02_shapes45_s44_2";;
    esac
    if [[ "$key" == w2 || "$key" == i45 ]]; then
        names=$(python -c 'import sys, numpy as np;print(",".join(np.load(sys.argv[1])["names"]))' "$scratch/wide/traces.npz")
    fi
    [[ ! -e "$scratch/$key" && ! -e "$scratch/$key.log" ]] || exit 2
    python -Bu "${launcher[@]}" --run_dir "$run" --checkpoint "$ck" --objects "$names" \
        --seed 32001 --envs_per_object 60 --episodes_per_object 60 --device cuda:0 --motion_level Level02 \
        --output_dir "$scratch/$key" > "$scratch/$key.log" 2>&1 || { tail -24 "$scratch/$key.log"; exit 1; }
    grep -E 'MONITOR|Saved 1560|Frame count' "$scratch/$key.log"
done
