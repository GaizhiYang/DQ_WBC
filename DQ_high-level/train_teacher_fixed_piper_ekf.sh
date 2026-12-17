#!/usr/bin/env bash
# Tabletop Piper-L + straight conveyor. ITG settings live in the YAML so a
# saved run and a fresh run share the same defaults.
set -euo pipefail

dry_run=false
use_wandb=true
objects="${OBJECTS:-all}"
teacher_args=()
while (($#)); do
    case "$1" in
        --help|-h)
            cat <<'EOF'
Usage: bash DQ_high-level/train_teacher_fixed_piper_ekf.sh [--dry-run] [--no-wandb] [teacher arguments...]

Fixed Piper-L on a workbench. Conveyor speed starts at 0.15–0.25 m/s.
The upper limit rises to 0.50 m/s over the first 20% of planned training.
One wrist D435, hold arm and jaws on missing pose. Adjust the estimated
mount in env.perception.wristCamera in data/cfg/DQ_teacher_fixed_piper.yaml.
TCP starts 0.42 m above the mount. Goal limits are 0.28 m/s and 0.50 rad/s.
Defaults: all 30 objects, seed 44, 8192 environments, 120000 planned steps,
ESRA with 0.30/0.60/0.90 s EKF forecasts, online position MLP, privileged
critic with reward state, unclipped value loss and interception shaping.
Use --value_clip or --no_critic_reward_state for individual ablations.
Use a fresh RUN_NAME for a new run. No locomotion export is needed.

Override OBJECTS (all, one name, or a comma-separated list), SEED, RUN_NAME,
NUM_ENVS, TIMESTEPS, RL_DEVICE, SIM_DEVICE, EXPERIMENT_DIR, WANDB_PROJECT or PYTHON_BIN.
For a short check use NUM_ENVS=60 and --no-wandb --stop_after 24.
EOF
            exit 0 ;;
        --dry-run) dry_run=true ;;
        --no-wandb) use_wandb=false ;;
        --object_name)
            if (($# < 2)); then
                echo "--object_name needs a name, a list or all" >&2
                exit 2
            fi
            shift
            objects="$1" ;;
        --object_name=*) objects="${1#*=}" ;;
        *) teacher_args+=("$1") ;;
    esac
    shift
done
if [[ -z "${objects//[[:space:],]/}" ]]; then
    echo "Specify a name, comma-separated list or all for OBJECTS/--object_name" >&2
    exit 2
fi
case "$objects" in
    all|*,*) group=multi ;;
    *) group="${objects//_/-}" ;;
esac
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-python}"
seed="${SEED:-44}"
rl_device="${RL_DEVICE:-cuda:0}"
run_name="${RUN_NAME:-fixed_piper_itg_${group}_s${seed}_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
cmd=(
    "$python_bin" train_multistate_DQ_teacher.py
    --cfg_file data/cfg/DQ_teacher_fixed_piper.yaml
    --motion_level Conveyor --task B1Z1PickMulti --object_name "$objects"
    --rl_device "$rl_device" --sim_device "${SIM_DEVICE:-$rl_device}"
    --num_envs "${NUM_ENVS:-8192}" --timesteps "${TIMESTEPS:-120000}"
    --roboinfo --rand_control --seed "$seed" --headless
    --experiment_dir "${EXPERIMENT_DIR:-DQ_teacher/fixed-piper-conveyor-${group}-ekf}"
    --wandb_project "${WANDB_PROJECT:-isaacgym}" --wandb_name "$run_name"
)
if "$use_wandb"; then
    cmd+=(--wandb)
fi
cmd+=("${teacher_args[@]}" --robot_profile fixed_piper_l)
printf 'Working directory: %s\nCommand: ' "$PWD"
printf '%q ' "${cmd[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi
python_prefix="$("$python_bin" -c 'import sys; print(sys.prefix)')"
export PATH="${python_prefix}/bin:$PATH"
export LD_LIBRARY_PATH="${python_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${cmd[@]}"
