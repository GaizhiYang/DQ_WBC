#!/usr/bin/env bash
# D1/Piper moving table. Usage: bash DQ_high-level/level01.sh [eval] [group] [flags]
set -euo pipefail
cd "$(dirname "$0")"
action=train
if [[ ${1:-} == eval ]]; then action=eval; shift; fi
group=wide
if (( $# )) && [[ $1 != -* ]]; then group=$1; shift; fi
case "${OBJECTS:-shapes}" in
    shapes|shapes45) export OBJECTS=shapes; count=45 ;;
    shapes26) export OBJECTS=shapes26; count=26 ;;
    *) echo 'Expected OBJECTS=shapes or shapes26.' >&2; exit 2 ;;
esac
export SEED=${SEED:-44} TIMESTEPS=120000
export EXPERIMENT_DIR=${EXPERIMENT_DIR:-DQ_teacher/d1-piper-pick-shapes$count-ekf}
# Start each ablation from the same single-head Wide recipe. No learned speed scales.
prefix=hybrid_wide_${group}
hybrid=wide
head=single
feedback=both
margin=--margin_reward
limit=0.1
variant=()
case "$group" in
    wide) prefix=hybrid_wide_single_feedback_limit ;;
    esra|aligned_t)
        prefix=esra_aligned_limit
        hybrid=off
        variant=(--grasp_ablation aligned_t) ;;
    nearest|current|no_lock|no_pose|no_pos|no_rot) variant=(--grasp_ablation "$group") ;;
    no_feedback) feedback=off ;;
    rot_feedback) feedback=rotation ;;
    j5_feedback) feedback=j5 ;;
    no_margin) margin=--no_margin_reward ;;
    no_limit) limit=0 ;;
    dual) head=dual ;;
    *) echo 'Level01 groups: wide esra nearest current no_lock no_pose no_pos no_rot no_feedback rot_feedback j5_feedback no_margin no_limit dual' >&2; exit 2 ;;
esac
policy=(--hybrid_grasp "$hybrid" --hybrid_speed_mode off)
if [[ $hybrid == wide ]]; then
    policy+=(--hybrid_action_head "$head" --execution_feedback "$feedback")
fi
export RUN_NAME=${RUN_NAME:-${prefix}_v4_current_time_stable_grip_level01_shapes${count}_s$SEED}
run=$EXPERIMENT_DIR/$RUN_NAME
if [[ $action == eval ]]; then
    exec bash eval_level03_multi.sh --run_dir "$run" --motion_level Level01 --checkpoint 30000 \
        --seed 2026 --envs_per_object 20 --episodes_per_object 100 "$@"
fi
if [[ -d $run && " $* " != *" --dry-run "* ]]; then
    echo "已存在 $run，请更换 RUN_NAME 或 SEED。" >&2
    exit 1
fi
exec bash train_teacher_d1_piper_ekf.sh \
    --motion_level Level01 --stop_after 30000 --stable_grip \
    --shape_bank data/asset/d1_shapes/inputs_v4_45.npz \
    --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online \
    --reach_goal position --esra_privileged_critic "$margin" --margin_potential current_time \
    --esra_checkpoint_tokens "${policy[@]}" "${variant[@]}" \
    --arm_limit_penalty "$limit" --arm_limit_start_deg 10 "$@"
