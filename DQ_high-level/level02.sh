#!/usr/bin/env bash
# Level02, Shapes26. One named training run, or evaluate completed runs.
set -euo pipefail
cd "$(dirname "$0")"
helper=../doc/assets/hybrid_grasp_20261219/ablation.py
export OBJECTS=shapes26 SEED=${SEED:-44} TIMESTEPS=120000 NUM_ENVS=${NUM_ENVS:-8192}
base=DQ_teacher/d1-piper-pick-shapes26
suffix=level02_shapes26_s$SEED
export EXPERIMENT_DIR=$base-ekf
group=${1:?Usage: bash level02.sh wide|wide_v1|wide_v2|aligned_t|nearest|no_pose|no_rot|no_pos|current|no_lock|no_margin|gfm_t|gfm|dqnet|eval|angles. Append _v2 for the new bank.}
shift
ablations=(aligned_t nearest no_pose no_rot no_pos current no_lock)
for key in "${ablations[@]}"; do ablations+=("${key}_v2"); done
declare -A names=(
    [wide]=hybrid_wide_current_time [wide_v1]=hybrid_wide_v1_current_time [wide_v2]=hybrid_wide_v2_current_time
    [t]=esra_current_time [itg]=esra_itg_pos
    [gfm_t]=gfm_current_time [gfm]=gfm_ekf [dqnet]=dqnet [no_margin]=hybrid_wide_no_margin
    [gfm_t_v2]=gfm_v2_current_time [gfm_v2]=gfm_ekf_v2 [dqnet_v2]=dqnet_v2 [no_margin_v2]=hybrid_wide_no_margin_v2
)

if [[ $group == angles ]]; then
    exec python "$helper" angles "${1:-wide}" --seed "$SEED" "${@:2}"
fi

if [[ $group == eval ]]; then
    has_standard_result() {
        python - "$1" <<'PY'
import csv, json, sys
from collections import Counter
from pathlib import Path
for path in Path(sys.argv[1]).glob("eval/level02_agent_30000_seed2026_*/episodes.csv"):
    meta = json.loads(path.with_name("summary.json").read_text())
    settings = meta["settings"]
    if meta["checkpoint_step"] != 30000 or meta["environment"]["task_level"] != "Level02":
        continue
    if (settings["seed"], settings["envs_per_object"], settings["episodes_per_object"]) != (2026, 20, 100):
        continue
    with path.open() as stream:
        counts = Counter(r["object"] for r in csv.DictReader(stream))
    if len(counts) == 26 and set(counts.values()) == {100}:
        sys.exit(0)
sys.exit(1)
PY
    }
    for key in wide wide_v1 wide_v2 t itg "${ablations[@]}" gfm_t gfm dqnet no_margin gfm_t_v2 gfm_v2 dqnet_v2 no_margin_v2; do
        parent=$base-ekf
        if [[ ${key%_v2} == dqnet ]]; then parent=$base-dqnet; fi
        prefix=${names[$key]:-hybrid_wide_${key}_current_time}
        if [[ ${key%_v2} == aligned_t ]]; then prefix=esra_aligned${key#aligned_t}_current_time; fi
        run=$parent/${prefix}_$suffix
        [[ -f "$run/checkpoints/agent_30000.pt" ]] || continue
        if has_standard_result "$run"; then
            echo "复用已有评估 $run"
            continue
        fi
        if [[ -n ${names[$key]:-} ]]; then
            bash eval_level03_multi.sh --run_dir "$run" --motion_level Level02 --checkpoint 30000 \
                --seed 2026 --envs_per_object 20 --episodes_per_object 100 "$@"
        else
            python "$helper" eval "$key" --seed "$SEED" "$@"
        fi
    done
    if [[ " $* " != *" --dry-run "* ]]; then (cd .. && python doc/assets/hybrid_grasp_20261219/ablation.py summarize); fi
    exit 0
fi

for key in "${ablations[@]}"; do
    if [[ $group == "$key" ]]; then exec python "$helper" train "$group" --seed "$SEED" "$@"; fi
done

launcher=train_teacher_d1_piper_ekf.sh
args=(--motion_level Level02 --stop_after 30000)
forecast=(--future_pose_horizons 0.30 0.60 0.90)
reach=(--reach_model new:mlp --reach_online --reach_goal position --esra_privileged_critic)
if [[ $group == *_v2 ]]; then args+=(--shape_bank data/asset/d1_shapes/inputs_v2.npz); fi
case "${group%_v2}" in
    wide|wide_v1|no_margin)
        reward=--margin_reward
        if [[ ${group%_v2} == no_margin ]]; then reward=--no_margin_reward; fi
        args+=(--esra "${forecast[@]}" "${reach[@]}" "$reward" --margin_potential current_time
               --hybrid_grasp wide --esra_checkpoint_tokens) ;;
    gfm_t) args+=(--no_esra --hybrid_grasp off "${forecast[@]}" "${reach[@]}" --margin_reward --margin_potential current_time) ;;
    gfm) args+=("${forecast[@]}") ;;
    dqnet) launcher=train_teacher_d1_piper_baseline.sh; export EXPERIMENT_DIR=$base-dqnet ;;
    *) echo "Unknown training group: $group" >&2; exit 2 ;;
esac
export RUN_NAME=${names[$group]}_$suffix
if [[ -d "$EXPERIMENT_DIR/$RUN_NAME" && " $* " != *" --dry-run "* ]]; then
    echo "已存在 $EXPERIMENT_DIR/$RUN_NAME，跳过训练。" >&2
    exit 1
fi
exec bash "$launcher" "${args[@]}" "$@"
