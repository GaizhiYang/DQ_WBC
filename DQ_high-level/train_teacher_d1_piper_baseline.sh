#!/usr/bin/env bash
# Run from any directory after activating the dqwbc environment.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash DQ_high-level/train_teacher_d1_piper_baseline.sh [--dry-run] [--no-wandb] [teacher arguments...]

Baseline for experiment comparisons: the DQ-Net teacher (doc/papers/DQ-NET.pdf) on
D1 + Piper-L. Its actor reads the object features, the object pose, the velocity
observations (robot local linear velocity 3 + object planar velocity relative to
the robot 2), proprioception and the GFM output: attention over the 30 grasp
candidates with a query from the object features and the current pose only.

It differs from train_teacher_d1_piper_ekf.sh only in what the teacher observes and
which methods run; the YAML, robot, Level03 task, rewards, PPO settings, normalized
action scaling, hold success rule, 4+4 history frames and every default are shared:
  velocity observations                 on   (--velocity_obs; that launcher passes --no_velocity_obs)
  EKF future object poses               off  (--no_future_pose_obs)
  critic episode-progress input         off  (--no_critic_time_obs)
  R-online, ESRA-v2, HITS, SGS, TSIL    off  (their flags are rejected here)
Differences from the paper that remain: the robot and its rotation6d EE actions,
this repository's Level03 task and rewards, 4+4 history frames (the paper's teacher
reads one frame: add --actor_history_frames 1 --critic_history_frames 1), and
8192 environments x 120000 steps (the paper: 6000 x 80000).

Objects, as in train_teacher_d1_piper_ekf.sh: the D1 YAML lists 30.
  OBJECTS=sugar_box (default) | OBJECTS=all | OBJECTS=green_bowl,mug,... (or --object_name ...)
One object writes to DQ_teacher/d1-piper-pick-<object>-dqnet by default; all or a
list writes to DQ_teacher/d1-piper-pick-multi-dqnet. Compare with the method runs
in DQ_teacher/d1-piper-pick-*-ekf at the same OBJECTS and SEED.
Record videos with play_teacher_sgs_ekf.sh --task-mode saved (it restores the
run's velocity, EKF and critic settings); one object per call with --object_name.

Environment overrides:
  PYTHON_BIN       Python from the activated dqwbc environment (default: python)
  LOW_POLICY_PATH  Alternative D1/Piper exported policy.onnx (default: path in YAML)
  OBJECTS          Objects: one name, a comma-separated list, or all (default: sugar_box)
  NUM_ENVS         Parallel environments (default: 8192)
  TIMESTEPS        Planned training steps (default: 120000)
  SEED             Random seed (default: 44)
  RL_DEVICE        Policy device (default: cuda:0)
  SIM_DEVICE       Simulation device (default: same as RL_DEVICE)
  EXPERIMENT_DIR   Output directory (default: from OBJECTS, see above)
  RUN_NAME         Run directory name (default: timestamped name)
  WANDB_PROJECT    W&B project (default: isaacgym)

Examples:
  bash DQ_high-level/train_teacher_d1_piper_baseline.sh --dry-run --no-wandb
  SEED=44 RUN_NAME=dqnet_d1piper_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh
  OBJECTS=all SEED=44 RUN_NAME=dqnet_multi30_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh
  NUM_ENVS=60 OBJECTS=all RUN_NAME=dqnet_multi_smoke bash DQ_high-level/train_teacher_d1_piper_baseline.sh --no-wandb --stop_after 24
EOF
}

dry_run=false
use_wandb=true
objects="${OBJECTS:-sugar_box}"
teacher_args=()
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    arg="${args[i]}"
    case "$arg" in
        --help|-h) usage; exit 0 ;;
        --dry-run) dry_run=true ;;
        --no-wandb) use_wandb=false ;;
        # The object choice also sets the default output directory below.
        --object_name) i=$((i + 1)); objects="${args[i]:-}" ;;
        --object_name=*) objects="${arg#*=}" ;;
        # Inputs and methods that the DQ-Net teacher does not have.
        --reach_*|--no_reach_*|--margin_*|--no_margin_*|--esra*|--no_esra*|--hits*|\
        --future_pose*|--no_future_pose*|--ekf_*|--critic_time_obs|--critic_reward_state|\
        --no_velocity_obs|--sgs_*|--tsil*|--no_tsil)
            echo "${arg%%=*} is not part of the DQ-Net baseline; use train_teacher_d1_piper_ekf.sh for EKF, R-online and ESRA runs" >&2
            exit 2 ;;
        *) teacher_args+=("$arg") ;;
    esac
done
if [[ -z "${objects//[[:space:],]/}" ]]; then
    echo "OBJECTS/--object_name needs an object name, a comma-separated list, or all" >&2
    exit 2
fi
case "$objects" in
    all|*,*) default_experiment_dir=DQ_teacher/d1-piper-pick-multi-dqnet ;;
    *) default_experiment_dir="DQ_teacher/d1-piper-pick-${objects//_/-}-dqnet" ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir"
python_bin="${PYTHON_BIN:-python}"
seed="${SEED:-44}"
rl_device="${RL_DEVICE:-cuda:0}"
run_name="${RUN_NAME:-d1_piper_dqnet_seed${seed}_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"

# Same base command as train_teacher_d1_piper_ekf.sh without its observation choices
# (--no_velocity_obs, --critic_time_obs and the EKF settings).
cmd=(
    "$python_bin" train_multistate_DQ_teacher.py
    --cfg_file data/cfg/DQ_teacher_d1_piper.yaml
    --motion_level Level03 --task B1Z1PickMulti --object_name "$objects"
    --rl_device "$rl_device" --sim_device "${SIM_DEVICE:-$rl_device}"
    --num_envs "${NUM_ENVS:-8192}" --timesteps "${TIMESTEPS:-120000}"
    --roboinfo --small_value_set_zero --rand_control
    --action_scaling normalized --success_mode hold
    --experiment_dir "${EXPERIMENT_DIR:-$default_experiment_dir}"
    --wandb_project "${WANDB_PROJECT:-isaacgym}" --wandb_name "$run_name"
    --seed "$seed" --headless
)
if [[ -n "${LOW_POLICY_PATH:-}" ]]; then
    cmd+=(--low_policy_path "$LOW_POLICY_PATH")
fi
if "$use_wandb"; then
    cmd+=(--wandb)
fi
cmd+=("${teacher_args[@]}")
# The baseline's definition, last so that it holds even with a custom --cfg_file:
# the D1 port, DQ-Net's inputs, and every method of this repository switched off.
cmd+=(--robot_profile d1_piper_l --sgs_mode disabled --no_tsil
      --velocity_obs --no_future_pose_obs --no_critic_time_obs --no_critic_reward_state
      --reach_model "" --no_reach_online --no_margin_reward --no_margin_tokens
      --margin_curriculum disabled --hits off
      --no_esra --no_esra_supervision --no_esra_privileged_critic --no_esra_privileged_actor)

printf 'Working directory: %s\nCommand: ' "$script_dir"
printf '%q ' "${cmd[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi
python_lib_dir="$("$python_bin" -c 'import sys; print(sys.prefix + "/lib")')"
python_executable="$("$python_bin" -c 'import sys; print(sys.executable)')"
export PATH="$(dirname -- "$python_executable"):$PATH"
export LD_LIBRARY_PATH="${python_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${cmd[@]}"
