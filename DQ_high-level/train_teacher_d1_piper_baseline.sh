#!/usr/bin/env bash
# Run from any directory after activating the dqwbc environment.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash DQ_high-level/train_teacher_d1_piper_baseline.sh [--dry-run] [--no-wandb] [--velocity_obs] [teacher arguments...]

Baseline for experiment comparisons: the DQ-Net teacher (doc/papers/DQ-NET.pdf) on
D1 + Piper-L. By default its actor reads one frame without velocity observations,
like the paper's "DQ-Net w/o vel." variant: the object features, the object pose,
proprioception and the GFM output (attention over the 30 grasp candidates with a
query from the object features and the current pose only).
  --velocity_obs   adds the velocity observations, robot local linear velocity 3 +
                   object planar velocity relative to the robot 2: the full DQ-Net
                   teacher input. (The paper's w/o vel. drops the object velocity;
                   the default here also drops the robot's linear velocity.)
  --actor_history_frames 4 --critic_history_frames 4
                   the method launcher's frames, for a control with equal history.

Compared with train_teacher_d1_piper_ekf.sh only the teacher inputs and the methods
differ; the YAML, robot, Level03 task, rewards, PPO settings, normalized action
scaling, hold success rule and every other default are shared:
                                        here   train_teacher_d1_piper_ekf.sh
  history frames, actor + critic        1+1    4+4 (from the YAML)
  velocity observations                 off    off (--velocity_obs turns them on in both)
  EKF future object poses               off    on
  critic episode-progress input         off    on
  R-online, ESRA-v2                     off    by flag
  HITS, SGS, TSIL                       off    off
Flags for EKF forecasts, critic inputs and these methods are rejected here.
--motion_level Level02 selects the same straight conveyor as the EKF launcher
(constant +/-Y, 0.30-0.50 m/s per episode).
--perception (and --perception_lost_timeout, --perception_invisible_penalty) applies
the same simulated cameras as in train_teacher_d1_piper_ekf.sh; without an EKF the
actor keeps the last measured pose during a dropout. Pass it to both launchers.
--level03_preset hard (Level03-H, see train_teacher_d1_piper_ekf.sh) passes through as
well; its default output directory gets a -l03h suffix.
Differences from the paper that remain: the robot and its rotation6d EE actions,
this repository's Level03 task and rewards, and 8192 environments x 120000 steps
(the paper: 6000 x 80000).

Objects, as in train_teacher_d1_piper_ekf.sh: the D1 YAML lists 30.
  OBJECTS=shapes26 selects the 26 original Contact-GraspNet objects in the shape bank.
  OBJECTS=shapes selects all 45, including the 19 geometric additions.
  Both use the same PointNet features and object-frame grasps for the original 26.
  OBJECTS=sugar_box (default) | OBJECTS=all (original 30) | OBJECTS=green_bowl,mug,... (or --object_name ...)
The two shape sets write to DQ_teacher/d1-piper-pick-<shapes26|shapes>-dqnet.
One object writes to DQ_teacher/d1-piper-pick-<object>-dqnet by default; all or a
list writes to DQ_teacher/d1-piper-pick-multi-dqnet. Compare with the method runs
in DQ_teacher/d1-piper-pick-*-ekf at the same OBJECTS and SEED.
Record videos with play_teacher_sgs_ekf.sh --task-mode saved (it restores the
run's frames, velocity, EKF and critic settings); one object per call with --object_name.

Environment overrides:
  PYTHON_BIN       Python from the activated dqwbc environment (default: python)
  LOW_POLICY_PATH  Alternative D1/Piper exported policy.onnx (default: path in YAML)
  OBJECTS          Objects: one name, a comma-separated list, all, shapes26 or shapes (default: sugar_box)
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
  SEED=44 RUN_NAME=dqnet_vel_d1piper_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh --velocity_obs
  OBJECTS=all SEED=44 RUN_NAME=dqnet_multi30_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh
  NUM_ENVS=60 OBJECTS=all RUN_NAME=dqnet_multi_smoke bash DQ_high-level/train_teacher_d1_piper_baseline.sh --no-wandb --stop_after 24
EOF
}

dry_run=false
use_wandb=true
velocity_obs=false
objects="${OBJECTS:-sugar_box}"
motion_level=Level03
teacher_args=()
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    arg="${args[i]}"
    case "$arg" in
        --help|-h) usage; exit 0 ;;
        --dry-run) dry_run=true ;;
        --no-wandb) use_wandb=false ;;
        # Replaces the default --no_velocity_obs below (the two contradict each other).
        --velocity_obs) velocity_obs=true ;;
        # The object choice also sets the default output directory below.
        --object_name) i=$((i + 1)); objects="${args[i]:-}" ;;
        --object_name=*) objects="${arg#*=}" ;;
        --motion_level) i=$((i + 1)); motion_level="${args[i]:-}" ;;
        --motion_level=*) motion_level="${arg#*=}" ;;
        # Inputs and methods that the DQ-Net teacher does not have.
        --reach_*|--no_reach_*|--margin_*|--no_margin_*|--esra*|--no_esra*|--hits*|\
        --future_pose*|--no_future_pose*|--ekf_*|--critic_time_obs|--critic_reward_state|\
        --sgs_*|--tsil*|--no_tsil)
            echo "${arg%%=*} is not part of the DQ-Net baseline; use train_teacher_d1_piper_ekf.sh for EKF, R-online and ESRA runs" >&2
            exit 2 ;;
        # Passed on to the teacher; Level03-H runs also get their own default directory.
        --level03_preset) i=$((i + 1)); level03_preset="${args[i]:-}"
            teacher_args+=("$arg" "$level03_preset") ;;
        --level03_preset=*) level03_preset="${arg#*=}"; teacher_args+=("$arg") ;;
        *) teacher_args+=("$arg") ;;
    esac
done
if [[ -z "${objects//[[:space:],]/}" ]]; then
    echo "OBJECTS/--object_name needs an object name, a comma-separated list, all, shapes26 or shapes" >&2
    exit 2
fi
case "${level03_preset-}" in
    "") preset_suffix="" ;;
    hard) preset_suffix="-l03h" ;;
    *) echo "--level03_preset must be hard (got '${level03_preset}')" >&2; exit 2 ;;
esac
cfg_file=data/cfg/DQ_teacher_d1_piper.yaml
case "$objects" in
    shapes|shapes26)
        cfg_file="data/cfg/DQ_teacher_d1_piper_${objects}.yaml"
        default_experiment_dir="DQ_teacher/d1-piper-pick-${objects}-dqnet${preset_suffix}"
        objects=all ;;
    all|*,*) default_experiment_dir="DQ_teacher/d1-piper-pick-multi-dqnet${preset_suffix}" ;;
    *) default_experiment_dir="DQ_teacher/d1-piper-pick-${objects//_/-}-dqnet${preset_suffix}" ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir"
python_bin="${PYTHON_BIN:-python}"
seed="${SEED:-44}"
rl_device="${RL_DEVICE:-cuda:0}"
run_name="${RUN_NAME:-d1_piper_dqnet_seed${seed}_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"

# Same base command as train_teacher_d1_piper_ekf.sh without its observation choices
# (--critic_time_obs and the EKF settings), plus DQ-Net's single frame; frame
# counts passed as teacher arguments come later and replace it.
cmd=(
    "$python_bin" train_multistate_DQ_teacher.py
    --cfg_file "$cfg_file"
    --motion_level "$motion_level" --task B1Z1PickMulti --object_name "$objects"
    --rl_device "$rl_device" --sim_device "${SIM_DEVICE:-$rl_device}"
    --num_envs "${NUM_ENVS:-8192}" --timesteps "${TIMESTEPS:-120000}"
    --roboinfo --small_value_set_zero --rand_control
    --action_scaling normalized --success_mode hold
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
python_lib_dir="$("$python_bin" -c 'import sys; print(sys.prefix + "/lib")')"
python_executable="$("$python_bin" -c 'import sys; print(sys.executable)')"
export PATH="$(dirname -- "$python_executable"):$PATH"
export LD_LIBRARY_PATH="${python_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${cmd[@]}"
