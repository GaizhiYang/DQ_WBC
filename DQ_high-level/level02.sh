#!/usr/bin/env bash
# Level02 v4 defaults to shapes28. OBJECTS=shapes selects all 45 for training and eval.
# Feedback and single-head runs default to 45 objects. Other groups default to 26.
set -euo pipefail
cd "$(dirname "$0")"
# Stable-grip V4 comparisons use the same single-head recipe as Levels 01 and 03.
# Keep the existing group names, defaults and saved-run lookup below intact.
if [[ ${1:-} == v4 ]]; then
    shift
    exec bash train_table_grasp.sh Level02 "$@"
fi
helper="$PWD/tools/level02/ablation.py"
group=${1:?Usage: bash level02.sh wide|wide_v1|wide_limit_v4|wide_feedback_limit_v4|wide_single_feedback_limit_v4|wide_single_limit_v4|wide_single_feedback_wheel_limit_v4|wide_single_wheel_limit_v4|wide_speed_v4|wide_speed_off_v4|wide_speed_shared_v4|wide_speed_pos_v4|wide_speed_rot_v4|wide_rotfb_limit_v4|wide_j5fb_limit_v4|wide_limit_v3_xdown|wide_local_v4|aligned_t|nearest|no_pose|no_rot|no_pos|current|no_lock|no_margin|gfm_t|gfm|dqnet|eval|angles. Append _v2, _v3, _v3_tcp, _v3_xdown or _v4 to select a bank. Use _limit_v4 for V4 ablations with the arm penalty.}
shift
# Keep the old and new tasks in separate directories, including ablations and eval.
grip=()
forward=()
for arg in "$@"; do
    if [[ $arg == --stable_grip ]]; then grip=(--stable_grip)
    else forward+=("$arg"); fi
done
set -- "${forward[@]}"
declare -A feedback_modes=(
    [wide_feedback_limit_v4]=both [wide_rotfb_limit_v4]=rotation [wide_j5fb_limit_v4]=j5
    [wide_single_feedback_limit_v4]=both [wide_single_limit_v4]=''
    [wide_single_feedback_wheel_limit_v4]=both [wide_single_wheel_limit_v4]=''
)
# Every speed experiment inherits the same single-head V4 recipe. Even the
# disabled control gets a fresh run name so earlier seed-44 runs stay intact.
declare -A speed_modes=(
    [wide_speed_v4]=independent [wide_speed_off_v4]=off [wide_speed_shared_v4]=shared
    [wide_speed_pos_v4]=position [wide_speed_rot_v4]=rotation
)
speed=${speed_modes[$group]:-}
profile=$group
if [[ -n $speed ]]; then profile=wide_single_feedback_wheel_limit_v4; fi
feedback=${feedback_modes[$profile]:-}
recipe=$profile
if [[ -v 'feedback_modes[$profile]' ]]; then
    recipe=wide_limit_v4
    OBJECTS=${OBJECTS:-shapes}
fi
case "${OBJECTS:-shapes26}" in
    shapes26) export OBJECTS=shapes26; count=26; bank_v2=inputs_v2.npz ;;
    shapes|shapes45) export OBJECTS=shapes; count=45; bank_v2=inputs_v2_45.npz ;;
    *) echo 'Level02 expects OBJECTS=shapes26 or OBJECTS=shapes (45 objects).' >&2; exit 2 ;;
esac
export SEED=${SEED:-44} TIMESTEPS=120000 NUM_ENVS=${NUM_ENVS:-8192}
base=DQ_teacher/d1-piper-pick-shapes$count
suffix=level02_shapes${count}_s$SEED
if (( ${#grip[@]} )); then suffix=stable_grip_$suffix; fi
export EXPERIMENT_DIR=$base-ekf
versions=(v2 v3 v3_tcp v3_xdown v4)
ablations=(aligned_t nearest no_pose no_rot no_pos current no_lock)
for key in "${ablations[@]}"; do ablations+=("${versions[@]/#/${key}_}" "${key}_limit_v4"); done
declare -A names=(
    [wide]=hybrid_wide_current_time [wide_v1]=hybrid_wide_v1_current_time
    [wide_limit_v4]=hybrid_wide_limit_v4_current_time
    [no_margin_limit_v4]=hybrid_wide_no_margin_limit_v4
    [wide_limit_v3_xdown]=hybrid_wide_limit_v3_xdown_current_time
    [wide_local_v4]=hybrid_wide_local_v4_current_time
    [t]=esra_current_time [itg]=esra_itg_pos
    [gfm_t]=gfm_current_time [gfm]=gfm_ekf [dqnet]=dqnet [no_margin]=hybrid_wide_no_margin
)
for key in "${!feedback_modes[@]}" "${!speed_modes[@]}"; do names[$key]=hybrid_${key}_current_time; done
for version in "${versions[@]}"; do
    names[wide_$version]=hybrid_wide_${version}_current_time
    names[gfm_t_$version]=gfm_${version}_current_time
    names[gfm_$version]=gfm_ekf_$version
    names[dqnet_$version]=dqnet_$version
    names[no_margin_$version]=hybrid_wide_no_margin_$version
done

if [[ $group == angles ]]; then
    exec python "$helper" angles "${1:-wide}" --seed "$SEED" "${grip[@]}" "${@:2}"
fi

if [[ $group == eval ]]; then
    has_standard_result() {
        python - "$1" "$count" <<'PY'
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
    if len(counts) == int(sys.argv[2]) and set(counts.values()) == {100}:
        sys.exit(0)
sys.exit(1)
PY
    }
    eval_keys=(wide wide_v1 "${versions[@]/#/wide_}" wide_limit_v4 "${!feedback_modes[@]}" "${!speed_modes[@]}" no_margin_limit_v4 wide_limit_v3_xdown wide_local_v4 t itg "${ablations[@]}")
    for key in gfm_t gfm dqnet no_margin; do eval_keys+=("$key" "${versions[@]/#/${key}_}"); done
    for key in "${eval_keys[@]}"; do
        parent=$base-ekf
        if [[ ${key%%_v[0-9]*} == dqnet ]]; then parent=$base-dqnet; fi
        prefix=${names[$key]:-hybrid_wide_${key}_current_time}
        if [[ $key == aligned_t || $key == aligned_t_* ]]; then prefix=esra_aligned${key#aligned_t}_current_time; fi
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
            python "$helper" eval "$key" --seed "$SEED" "${grip[@]}" "$@"
        fi
    done
    if [[ " $* " != *" --dry-run "* ]]; then (cd .. && python "$helper" summarize "${grip[@]}"); fi
    exit 0
fi

for key in "${ablations[@]}"; do
    if [[ $group == "$key" ]]; then exec python "$helper" train "$group" --seed "$SEED" "${grip[@]}" "$@"; fi
done

launcher=train_teacher_d1_piper_ekf.sh
args=(--motion_level Level02 --stop_after 30000 "${grip[@]}")
forecast=(--future_pose_horizons 0.30 0.60 0.90)
reach=(--reach_model new:mlp --reach_online --reach_goal position --esra_privileged_critic)
case "$recipe" in
    *_v4) bank=inputs_v4_45.npz ;;
    *_v3_xdown) bank=inputs_v3_45_xdown.npz ;;
    *_v3_tcp) bank=inputs_v3_45_tcp.npz ;;
    *_v3) bank=inputs_v3_45.npz ;;
    *_v2) bank=$bank_v2 ;;
    *) bank= ;;
esac
method=$recipe
if [[ -n $bank ]]; then
    args+=(--shape_bank "data/asset/d1_shapes/$bank")
    method=${recipe%%_v[0-9]*}
fi
case "$recipe" in
    wide_limit_v4|wide_limit_v3_xdown|no_margin_limit_v4)
        method=${recipe%_limit_*}
        args+=(--arm_limit_penalty 0.1 --arm_limit_start_deg 10) ;;
    wide_local_v4) method=wide; args+=(--swing_limit_deg 15) ;;
esac
case "$method" in
    wide|wide_v1|no_margin)
        reward=--margin_reward
        if [[ $method == no_margin ]]; then reward=--no_margin_reward; fi
        args+=(--esra "${forecast[@]}" "${reach[@]}" "$reward" --margin_potential current_time
               --hybrid_grasp wide --esra_checkpoint_tokens) ;;
    gfm_t) args+=(--no_esra --hybrid_grasp off "${forecast[@]}" "${reach[@]}" --margin_reward --margin_potential current_time) ;;
    gfm) args+=("${forecast[@]}") ;;
    dqnet) launcher=train_teacher_d1_piper_baseline.sh; export EXPERIMENT_DIR=$base-dqnet ;;
    *) echo "Unknown training group: $group" >&2; exit 2 ;;
esac
if [[ $profile == wide_single_* ]]; then
    args+=(--hybrid_action_head single)
fi
if [[ $profile == *_wheel_limit_v4 ]]; then
    args+=(--wheel_table_penalty 0.05)
fi
if [[ -n $feedback ]]; then
    args+=(--execution_feedback "$feedback")
fi
if [[ -n $speed ]]; then
    args+=(--hybrid_speed_mode "$speed")
fi
export RUN_NAME=${names[$group]}_$suffix
if [[ -d "$EXPERIMENT_DIR/$RUN_NAME" && " $* " != *" --dry-run "* ]]; then
    echo "已存在 $EXPERIMENT_DIR/$RUN_NAME，跳过训练。" >&2
    exit 1
fi
exec bash "$launcher" "${args[@]}" "$@"
