#!/usr/bin/env bash
# A fixed-weight control, with the reward background pinned to an actual run.
# By default only print the resolved command. Use --train to start a fresh run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../DQ_high-level"
recipe="${RECIPE:-rew}"
scale="${SCALE:-0.5}"
seed="${SEED:-44}"
src="DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_compact_multi30_s44"
case "$recipe" in
    original) ;;
    rew) src="${src}_rew" ;;
    *) echo 'RECIPE must be original or rew' >&2; exit 2 ;;
esac
cfg="$src/DQ_teacher_d1_piper.yaml"
test -s "$cfg" || { echo "Missing $cfg" >&2; exit 2; }
case "$scale" in
    0) reward=(--no_margin_reward) ;;
    0.25|0.5|1|2) reward=(--margin_reward --margin_reward_scale "$scale") ;;
    *) echo 'SCALE must be 0, 0.25, 0.5, 1 or 2' >&2; exit 2 ;;
esac
preview=(--dry-run)
other=()
for flag in "$@"; do
    case "$flag" in
        --train) preview=() ;;
        --no-wandb) other+=("$flag") ;;
        *) echo "Unknown option $flag" >&2; exit 2 ;;
    esac
done
export RUN_NAME="esra_pos_compact_${recipe}_pbrs${scale}_multi30_s${seed}"
run="${EXPERIMENT_DIR:-DQ_teacher/d1-piper-pick-multi-ekf}/$RUN_NAME"
if [[ ${#preview[@]} -eq 0 && -e "$run" ]]; then
    echo "Run directory exists: $run" >&2
    exit 1
fi
OBJECTS=all SEED="$seed" TIMESTEPS=120000 NUM_ENVS=8192 \
bash train_teacher_d1_piper_ekf.sh "${preview[@]}" "${other[@]}" \
    --cfg_file "$cfg" --esra --future_pose_horizons 0.30 0.60 0.90 \
    --reach_model new:mlp --reach_online --reach_goal position \
    --esra_privileged_critic --margin_keep_tracking "${reward[@]}" --stop_after 30000
