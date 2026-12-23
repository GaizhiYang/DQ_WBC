#!/usr/bin/env bash
# D1/Piper moving-table baseline. Usage: bash DQ_high-level/level01.sh [wide|eval]
set -euo pipefail
cd "$(dirname "$0")"
action=${1:-wide}
if (( $# )); then shift; fi
case "${OBJECTS:-shapes}" in
    shapes|shapes45) export OBJECTS=shapes; count=45 ;;
    shapes26) export OBJECTS=shapes26; count=26 ;;
    *) echo 'Expected OBJECTS=shapes or shapes26.' >&2; exit 2 ;;
esac
export SEED=${SEED:-44} TIMESTEPS=120000
export EXPERIMENT_DIR=${EXPERIMENT_DIR:-DQ_teacher/d1-piper-pick-shapes$count-ekf}
export RUN_NAME=${RUN_NAME:-hybrid_wide_single_feedback_limit_v4_current_time_stable_grip_level01_shapes${count}_s$SEED}
run=$EXPERIMENT_DIR/$RUN_NAME
case "$action" in
    eval)
        exec bash eval_level03_multi.sh --run_dir "$run" --motion_level Level01 --checkpoint 30000 \
            --seed 2026 --envs_per_object 20 --episodes_per_object 100 "$@" ;;
    wide) ;;
    *) echo 'Usage: bash DQ_high-level/level01.sh [wide|eval]' >&2; exit 2 ;;
esac
if [[ -d $run && " $* " != *" --dry-run "* ]]; then
    echo "已存在 $run，请更换 RUN_NAME 或 SEED。" >&2
    exit 1
fi
exec bash train_teacher_d1_piper_ekf.sh \
    --motion_level Level01 --stop_after 30000 --stable_grip \
    --shape_bank data/asset/d1_shapes/inputs_v4_45.npz \
    --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online \
    --reach_goal position --esra_privileged_critic --margin_reward --margin_potential current_time \
    --hybrid_grasp wide --esra_checkpoint_tokens --hybrid_action_head single \
    --execution_feedback both --hybrid_speed_mode off \
    --arm_limit_penalty 0.1 --arm_limit_start_deg 10 "$@"
