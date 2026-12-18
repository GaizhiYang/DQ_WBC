#!/usr/bin/env bash
# Default prints one resolved launch, use --train explicitly to start it.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$root"
mode="${1:-B}"
seed="${2:-44}"
[[ "$seed" =~ ^[0-9]+$ ]] || exit 2
base=(--no-wandb --motion_level Level02 --future_pose_horizons 0.30 0.60 0.90 --stop_after 30000)
matched=(--esra --reach_model new:mlp --reach_online --reach_goal position --esra_privileged_critic)
case "$mode" in
  GFM) flags=() ;;
  E) flags=(--esra) ;;
  A) flags=(--no_esra --reach_model new:mlp --reach_online --reach_goal position --esra_privileged_critic --margin_reward --margin_potential intercept) ;;
  N) flags=(--esra --reach_model new:mlp --reach_online --reach_goal position --no_esra_privileged_critic --no_margin_reward) ;;
  R) flags=(--esra --reach_model new:mlp --reach_online --reach_goal position --no_esra_privileged_critic --margin_reward --margin_potential intercept) ;;
  B) flags=("${matched[@]}" --no_margin_reward) ;;
  ITG) flags=("${matched[@]}" --margin_reward --margin_potential intercept) ;;
  NS) flags=("${matched[@]}" --margin_reward --margin_potential current_time) ;;
  DIST) flags=("${matched[@]}" --margin_reward --margin_potential current_distance) ;;
  ONE|D43|FIX)
    if ! grep -q '"one_step"' DQ_high-level/utils/config.py; then
      echo 'ONE, FIX and D43 need the optional reward_controls.patch. See README.md in this directory.' >&2
      exit 2
    fi
    kind=one_step
    if [[ "$mode" == D43 ]]; then kind=distance_043; fi
    if [[ "$mode" == FIX ]]; then kind=fixed_09; fi
    flags=("${matched[@]}" --margin_reward --margin_potential "$kind") ;;
  SLOPE) flags=("${matched[@]}" --margin_reward --margin_potential current_distance --margin_reward_scale 1.8642) ;;
  ANALYTIC) flags=(--esra --reach_model analytic --no_reach_online --reach_goal position --esra_privileged_critic --margin_reward --margin_potential intercept) ;;
  *) echo 'Usage: bash next.sh {B|ITG|NS|DIST|SLOPE|ONE|D43|FIX|GFM|ANALYTIC|A|E|N|R} [44] [--train]' >&2; exit 2 ;;
esac
export OBJECTS=shapes SEED="$seed" NUM_ENVS=8192 TIMESTEPS=120000
export EXPERIMENT_DIR=DQ_teacher/d1-piper-pick-shapes-ekf
export RUN_NAME="l02_recheck_${mode}_s${seed}"
case "${3:---dry-run}" in
  --train)
    [[ ! -e "DQ_high-level/$EXPERIMENT_DIR/$RUN_NAME" ]] || { echo "Existing output: $RUN_NAME" >&2; exit 1; }
    launch=() ;;
  --dry-run) launch=(--dry-run) ;;
  *) echo 'Use --dry-run or --train' >&2; exit 2 ;;
esac
exec bash DQ_high-level/train_teacher_d1_piper_ekf.sh "${launch[@]}" "${base[@]}" "${flags[@]}"
