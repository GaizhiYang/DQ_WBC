#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${1:?Pass an empty scratch directory}"
scratch=$(cd "$1" && pwd)
cd "$(dirname "$0")/../../.."
export SWEEP=random WANDB_MODE=disabled MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$(python -c 'import sys,sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
run=DQ_high-level/DQ_teacher/d1-piper-pick-shapes45-ekf/hybrid_wide_v3_xdown_current_time_level02_shapes45_s44
checkpoint=${CHECKPOINT:-30000}
for group in ${GROUP_LIST:-26 19}; do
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
    [[ ! -e "$scratch/$group" ]] || exit 2
    python -Bu doc/assets/xdown_reach_20261221/record.py --run_dir "$run" --checkpoint "$checkpoint" --objects "$names" \
        --seed "$seed" --envs_per_object 60 --episodes_per_object 60 --device cuda:0 --motion_level Level02 \
        --output_dir "$scratch/$group" > "$scratch/$group.log" 2>&1 || { tail -10 "$scratch/$group.log"; exit 1; }
    grep 'Saved .* episodes' "$scratch/$group.log"
done
