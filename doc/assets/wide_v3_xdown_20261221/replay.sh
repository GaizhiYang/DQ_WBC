#!/usr/bin/env bash
# From the repository root in dqwbc. Each slot runs one measured episode.
set -euo pipefail
output=${1:?Provide a scratch directory}
mkdir -p "$output"
scratch=$(cd "$output" && pwd)
shift
cd "$(dirname "$0")/../../.."
export SWEEP=random WANDB_MODE=disabled MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$(python -c 'import sys,sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
base=DQ_high-level/DQ_teacher/d1-piper-pick-shapes
sensor=doc/assets/wheel_joints_20261220/sense.py
if (( $# == 0 )); then
    set -- w3_30_26 a3_30_26 w3_30_19 a3_30_19 w3_15_26 a3_15_26 w2_15_26 a2_15_26
fi
for key in "$@"; do
    IFS=_ read -r model ck group <<< "$key"
    ver=v3_xdown; trained=45
    if [[ $model == ?2 ]]; then ver=v2; trained=26; fi
    prefix=hybrid_wide
    launcher=("$sensor")
    if [[ $model == a? ]]; then
        launcher=(doc/assets/hybrid_grasp_20261219/ablation.py _launch aligned_t "$sensor")
        prefix=esra_aligned
    fi
    run="${base}${trained}-ekf/${prefix}_${ver}_current_time_level02_shapes${trained}_s44"
    names=$(python - "$run" "$group" <<'PY'
import sys,yaml
from pathlib import Path
cfg=yaml.safe_load(next(Path(sys.argv[1]).glob('DQ_teacher*.yaml')).read_text())
objects=list(cfg['env']['asset']['asset_multi'])
names=objects[:26] if sys.argv[2]=='26' else objects[26:]
assert len(names)==int(sys.argv[2])
print(','.join(names))
PY
)
    seed=32001
    if [[ $group == 19 ]]; then seed=32002; fi
    [[ ! -e "$scratch/$key" && ! -e "$scratch/$key.log" ]] || exit 2
    echo "$key start $(date +%T)"
    python -Bu "${launcher[@]}" --run_dir "$run" --checkpoint "$((ck*1000))" --objects "$names" \
        --seed "$seed" --envs_per_object 60 --episodes_per_object 60 --device cuda:0 --motion_level Level02 \
        --output_dir "$scratch/$key" > "$scratch/$key.log" 2>&1 || { tail -25 "$scratch/$key.log"; exit 1; }
    grep -E 'MONITOR|Saved [0-9]+ episodes|Frame count|macro success' "$scratch/$key.log"
done
