#!/usr/bin/env bash
set -euo pipefail
work=$1; shift; w=$(cd "$(dirname "$0")" && pwd)
d=DQ_high-level/DQ_teacher/d1-piper-pick-shapes45-ekf
export WANDB_MODE=disabled MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$HOME/miniconda3/envs/dqwbc/bin:$PATH"
export LD_LIBRARY_PATH="$(python -c 'import sys,sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for key in "$@"; do
 var=standard; ck=25000
 case ${key%%_*} in
 W|D|R) r=("$d"/hybrid_wide_limit_v4_current_time_level02_shapes45_s44);;
 A) r=("$d"/esra_aligned_v4_current_time_level02_shapes45_s44); var=aligned_t;;
 N) r=("$d"/hybrid_wide_nearest_limit_v4_current_time_level02_shapes45_s44); var=nearest;;
 T) r=("$d"/hybrid_wide_no_margin_limit_v4_level02_shapes45_s44);;
 P) r=("$d"/hybrid_wide_no_pose_limit_v4_current_time_level02_shapes45_s44);var=no_pose;ck=15000;;
 esac
 seed=${SEED:-42201}
 slots=${SLOTS:-40}
 echo "Start $key $(date +%T)"
 TEST_KEY="$key" python -Bu doc/assets/hybrid_grasp_20261219/ablation.py _launch "$var" "$w/probe.py" --run_dir "${r[0]}" --checkpoint "$ck" --seed "$seed" --envs_per_object "$slots" --episodes_per_object "$slots" --device cuda:0 --motion_level Level02 --output_dir "$work/$key" >"$work/$key.log" 2>&1 || { tail -16 "$work/$key.log";exit 1; }
 grep -Ei 'Saved [0-9]+ episodes|macro success' "$work/$key.log"|tail -2 || true
done
