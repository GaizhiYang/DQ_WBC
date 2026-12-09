#!/usr/bin/env bash
# Run from any directory after activating the dqwbc environment.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash DQ_high-level/train_teacher_d1_piper_baseline.sh [--dry-run] [--wandb|--no-wandb] [--velocity_obs] [teacher arguments...]

Level03 teacher aligned with /root/gpufree-data/DQ_WBC on D1 + Piper-L.
The dedicated data/cfg/DQ_teacher_d1_piper_baseline.yaml restores the reference
motion, resets, rewards, termination, legacy RPY actions and PPO settings.
Piper uses its original body-attached EE goal and caches one complete IK solve
per teacher action (env.armTargetFrame=body), as requested for training speed.
This controller behavior differs from the reference's fixed world target.
The default actor and critic read one frame without the five robot/object
linear-velocity observation channels. D1's ONNX controller has no B1 gait inputs.
  --velocity_obs   adds the velocity observations, robot local linear velocity 3 +
                   object planar velocity relative to the robot 2: the full DQ-Net
                   teacher input. (The paper's w/o vel. drops the object velocity;
                   the default here also drops the robot's linear velocity.)
  --actor_history_frames 4 --critic_history_frames 4
                   an explicit history ablation (not the reference default).

Defaults match the reference YAML/README, not the paper: 5000 environments,
120000 steps, pick_up=3.5, lift threshold=0.35 m and holdSteps=25. Level03 is
selected explicitly (the reference YAML currently says Level04). SEED is honored
instead of copying the reference entrypoint's hardcoded seed 43.
The reference pays pick_up on counter >=15. SuccessRate keeps this repository's
completed-episode rolling window and strict continuous-hold success criterion;
its passive metric counter does not alter the reference reward counter.
Terrain stays plane, as requested, rather than the reference trimesh + plane.
EKF forecasts, extra critic inputs, R-online, ESRA, HITS, SGS and TSIL are off.
W&B upload is on by default; use --no-wandb to disable it.
Local TensorBoard logs are written in either case.

Objects, as in train_teacher_d1_piper_ekf.sh: the D1 YAML lists 30.
  OBJECTS=sugar_box (default) | OBJECTS=all | OBJECTS=green_bowl,mug,... (or --object_name ...)
One object writes to DQ_teacher/d1-piper-pick-<object>-dqnet by default; all or a
list writes to DQ_teacher/d1-piper-pick-multi-dqnet. Compare with the method runs
in DQ_teacher/d1-piper-pick-*-ekf at the same OBJECTS and SEED.
Record videos with play_teacher_sgs_ekf.sh --task-mode saved (it restores the
run's frames, velocity, EKF and critic settings); one object per call with --object_name.

Environment overrides:
  PYTHON_BIN       Python from the activated dqwbc environment (default: python)
  LOW_POLICY_PATH  Alternative D1/Piper exported policy.onnx (default: path in YAML)
  OBJECTS          Objects: one name, a comma-separated list, or all (default: sugar_box)
  NUM_ENVS         Parallel environments (default: 5000)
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
  SEED=44 RUN_NAME=dqnet_vel_d1piper_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh --velocity_obs
  OBJECTS=all SEED=44 RUN_NAME=dqnet_multi30_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh
  NUM_ENVS=60 OBJECTS=all RUN_NAME=dqnet_multi_smoke bash DQ_high-level/train_teacher_d1_piper_baseline.sh --no-wandb --stop_after 24
EOF
}

dry_run=false
use_wandb=true
velocity_obs=false
resume_requested=false
objects="${OBJECTS:-sugar_box}"
teacher_args=()
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    arg="${args[i]}"
    case "$arg" in
        --help|-h) usage; exit 0 ;;
        --dry-run) dry_run=true ;;
        --wandb) use_wandb=true ;;
        --no-wandb) use_wandb=false ;;
        --resume) resume_requested=true; teacher_args+=("$arg") ;;
        # Replaces the default --no_velocity_obs below (the two contradict each other).
        --velocity_obs) velocity_obs=true ;;
        # The object choice also sets the default output directory below.
        --object_name) i=$((i + 1)); objects="${args[i]:-}" ;;
        --object_name=*) objects="${arg#*=}" ;;
        # Inputs and methods that the DQ-Net teacher does not have.
        --reach_*|--no_reach_*|--margin_*|--no_margin_*|--esra*|--no_esra*|--hits*|\
        --future_pose*|--no_future_pose*|--ekf_*|--critic_time_obs|--critic_reward_state|\
        --sgs_*|--tsil*|--no_tsil)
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

# Explicit overrides are useful for smoke checks and labeled ablations.
# The command without overrides follows the reference Level03 configuration.
cmd=(
    "$python_bin" train_multistate_DQ_teacher.py
    --cfg_file data/cfg/DQ_teacher_d1_piper_baseline.yaml
    --motion_level Level03 --task B1Z1PickMulti --object_name "$objects"
    --rl_device "$rl_device" --sim_device "${SIM_DEVICE:-$rl_device}"
    --num_envs "${NUM_ENVS:-5000}" --timesteps "${TIMESTEPS:-120000}"
    --roboinfo --small_value_set_zero --rand_control
    --action_scaling legacy --success_mode hold
    --actor_history_frames 1 --critic_history_frames 1
    --experiment_dir "${EXPERIMENT_DIR:-$default_experiment_dir}"
    --wandb_project "${WANDB_PROJECT:-isaacgym}" --wandb_name "$run_name"
    --seed "$seed" --headless
)
if "$velocity_obs"; then
    cmd+=(--velocity_obs)
else
    cmd+=(--no_velocity_obs)
fi
if [[ -n "${LOW_POLICY_PATH:-}" ]]; then
    cmd+=(--low_policy_path "$LOW_POLICY_PATH")
fi
if "$use_wandb"; then
    cmd+=(--wandb)
fi
cmd+=("${teacher_args[@]}")
# The baseline's definition, last so that it holds even with a custom --cfg_file:
# the D1 port, no EKF forecasts or critic-only inputs, and every method of this
# repository switched off.
cmd+=(--robot_profile d1_piper_l --sgs_mode disabled --no_tsil
      --no_future_pose_obs --no_critic_time_obs --no_critic_reward_state
      --reach_model "" --no_reach_online --no_margin_reward --no_margin_tokens
      --margin_curriculum disabled --hits off
      --no_esra --no_esra_supervision --no_esra_privileged_critic --no_esra_privileged_actor)

printf 'Working directory: %s\nCommand: ' "$script_dir"
printf '%q ' "${cmd[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi
run_directory="${EXPERIMENT_DIR:-$default_experiment_dir}/$run_name"
if ! "$resume_requested" && [[ -f "$run_directory/teacher_run.json" || -d "$run_directory/checkpoints" ]]; then
    echo "Run directory already contains training data: $run_directory" >&2
    echo "Choose a new RUN_NAME to keep the reference-aligned experiment separate from existing logs/checkpoints." >&2
    exit 2
fi
python_lib_dir="$("$python_bin" -c 'import sys; print(sys.prefix + "/lib")')"
python_executable="$("$python_bin" -c 'import sys; print(sys.executable)')"
torch_lib_dir="$("$python_bin" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "lib")')"
export PATH="$(dirname -- "$python_executable"):$PATH"
# CUDA linear algebra is lazily dlopened when Piper's IK uses its fallback.
export LD_LIBRARY_PATH="${python_lib_dir}:${torch_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${cmd[@]}"
