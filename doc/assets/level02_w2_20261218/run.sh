#!/usr/bin/env bash
# Preview by default, one fresh 45-object run with --train.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mode="${1:-B}"
seed="${2:-44}"
[[ "$seed" =~ ^[0-9]+$ ]] || exit 2
base=(--no-wandb --motion_level Level02 --future_pose_horizons 0.30 0.60 0.90 --stop_after 30000)
same=(--esra --reach_model new:mlp --reach_online --reach_goal position --esra_privileged_critic --margin_keep_tracking)
case "$mode" in
    G) exp=() ;;
    E) exp=(--esra --no_esra_privileged_critic --no_margin_reward) ;;
    B) exp=("${same[@]}" --no_margin_reward) ;;
    W1) exp=("${same[@]}" --margin_reward --margin_potential intercept --margin_reward_scale 1) ;;
    W2) exp=("${same[@]}" --margin_reward --margin_potential intercept --margin_reward_scale 2) ;;
    NOW) exp=("${same[@]}" --margin_reward --margin_potential current_time --margin_reward_scale 2) ;;
    DIST) exp=("${same[@]}" --margin_reward --margin_potential current_distance --margin_reward_scale 2) ;;
    *) echo 'Choose G, E, B, W1, W2, NOW or DIST' >&2; exit 2 ;;
esac
export OBJECTS=shapes SEED="$seed" NUM_ENVS=8192 TIMESTEPS=120000
export RUN_NAME="l02_compare_${mode}_shapes45_s${seed}"
export EXPERIMENT_DIR="DQ_teacher/d1-piper-pick-shapes-ekf"
case "${3:---dry-run}" in
    --train) [[ ! -e "DQ_high-level/$EXPERIMENT_DIR/$RUN_NAME" ]] || { echo "Existing run $RUN_NAME" >&2; exit 1; }
        launch=() ;;
    --dry-run) launch=(--dry-run) ;;
    *) exit 2 ;;
esac
exec bash DQ_high-level/train_teacher_d1_piper_ekf.sh "${launch[@]}" "${base[@]}" "${exp[@]}"

