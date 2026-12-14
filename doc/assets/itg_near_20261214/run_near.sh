#!/usr/bin/env bash
# Same number of tokens, original reward mix. No training unless --train is explicit.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../DQ_high-level"
base=DQ_teacher/d1-piper-pick-multi-ekf
cfg="$base/esra_pos_nosup_compact_multi30_s44/DQ_teacher_d1_piper.yaml"
test -s "$cfg" || { echo "Missing original reward configuration $cfg" >&2; exit 2; }
flags=(--dry-run)
log=()
for item in "$@"; do
    case $item in
        --train) flags=() ;;
        --no-wandb) log=("$item") ;;
        *) echo "Unknown option $item" >&2; exit 2 ;;
    esac
done
export SEED="${SEED:-44}"
export RUN_NAME="esra_pos_nosup_compact_h015_060_090_multi30_s$SEED"
run="${EXPERIMENT_DIR:-$base}/$RUN_NAME"
if [[ ${#flags[@]} -eq 0 && -e "$run" ]]; then
    echo "Run already exists: $run" >&2
    exit 1
fi
OBJECTS=all NUM_ENVS=8192 TIMESTEPS=120000 \
bash train_teacher_d1_piper_ekf.sh "${flags[@]}" "${log[@]}" \
    --cfg_file "$cfg" --esra --future_pose_horizons 0.15 0.60 0.90 \
    --reach_model new:mlp --reach_online --reach_goal position \
    --esra_privileged_critic --margin_reward --margin_reward_scale 1.0 \
    --margin_keep_tracking --stop_after 30000
