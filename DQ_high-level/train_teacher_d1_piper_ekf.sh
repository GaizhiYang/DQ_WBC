#!/usr/bin/env bash
# Run from any directory after activating the dqwbc environment.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash DQ_high-level/train_teacher_d1_piper_ekf.sh [--dry-run] [--no-wandb] [teacher arguments...]

Train the D1 + Piper-L pose/EKF teacher with the exported ONNX low policy, on
sugar_box (default) or on several objects.
Defaults: 8192 environments, Level03, 120000 steps, seed 44, CUDA 0, headless.
  --motion_level Level01   small moving table, constant +/-Y, 0.30-0.50 m/s per episode
  --motion_level Level02   straight conveyor, constant +/-Y, 0.30-0.50 m/s per episode
                          0.20 x 4 m belt, 0.02 m gaps and 0.03 m fixed side tables, open ends
                          Side tables sit 0.05 m below the belt. The power drill starts on its side.
                          Contact between either side table and a chassis body, end panel
                          or connector ends the episode as a failure.

Objects: the D1 YAML lists 30, each with 30 Contact-GraspNet grasp candidates.
  OBJECTS=shapes26 selects the 26 original Contact-GraspNet objects in the shape bank.
  OBJECTS=shapes28 selects the ordered Level02 subset from the 45-object V4 bank.
  OBJECTS=shapes selects all 45, including the 19 geometric additions.
  Both use the same PointNet features and object-frame grasps for the original 26.
  OBJECTS=sugar_box (default) | OBJECTS=all (original 30) | OBJECTS=green_bowl,mug,... (or --object_name ...)
Environment i gets object i % N (315 or 316 environments per object for shapes26 at 8192).
The shape sets write to DQ_teacher/d1-piper-pick-<shapes26|shapes28|shapes>-ekf.
One object keeps DQ_teacher/d1-piper-pick-<object>-ekf as the default output;
all or a list uses DQ_teacher/d1-piper-pick-multi-ekf. TensorBoard then shows
"SuccessRate / total" and "SuccessRate / <object>" (window: about 100 episodes per object).
Resume a run with the same OBJECTS; record videos per object with
play_teacher_sgs_ekf.sh --task-mode saved --object_name <object>.
Without method flags this trains the EKF teacher with ordinary PPO. The DQ-Net
baseline for comparisons is train_teacher_d1_piper_baseline.sh (one frame, no
velocity observations, no EKF forecasts, no critic progress input, every method
off). --velocity_obs keeps the velocity observations, here and there (default: removed).
SGS, TSIL, margin tokens, the margin curriculum
and HITS are disabled. R-online (online time-to-reach T plus interception
shaping, all off by default) is enabled with:
  --reach_model new:mlp --reach_online --margin_reward
Reward-only ablations: --margin_potential current_time (T to current grasps),
  --margin_potential current_distance (current grasp distance / 0.8 m/s), or --margin_potential slack.
Other ablations: --no_margin_keep_tracking, --reach_model analytic.
6D T (ESRA-v2 doc 4.1, second stage): add --reach_goal pose. T then targets the
EE pose, its floor adds the turning time, and the interception search (shaping
and ESRA labels) uses each candidate's TCP rotation, either way about its approach axis.

ESRA-v2 (doc/ESRA-v2_具身拦截监督的动态抓取选择_顶会构思方案.md, all off by default).
The 2x2 design shares one actor/critic setup; T is learned online in every cell
so that the privileged critic is the same:
  common="--esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --esra_privileged_critic"
  baseline (ESRA, no supervision, no shaping):  $common
  supervision only:                             $common --esra_supervision
  shaping only:                                 $common --margin_reward
  full method:                                  $common --esra_supervision --margin_reward
  upper bound (simulation only, T in actor):    full method + --esra_privileged_actor
Loss weights: --esra_aux_weight, --esra_sel_weight, --esra_tau_weight,
--esra_pos_weight, --esra_cons_weight (0 removes a term); --esra_gate_mae.
If the PPO update runs out of GPU memory, add --esra_checkpoint_tokens.

Training-only pose prior (direct ESRA with --stable_grip and --hybrid_grasp off).
  --pose_prior full          object-conditioned discriminator on position and rotation
  --pose_prior position      omit rotation from the discriminator
  --pose_prior unconditional omit object features from the discriminator
  --pose_prior geometry      fixed geometric comparison without a discriminator
  --pose_prior axis          score distance to the approach segment and both TCP axes
  --pose_prior axis_no_lateral   omit segment distance, retaining the distance gate
  --pose_prior axis_no_approach  omit the approach-axis alignment term
  --pose_prior axis_no_closing   omit the closing-axis alignment term
  --pose_prior axis_endpoint     use distance to the grasp center instead of the segment
  --pose_prior_axis_sigma M  distance scale for axis modes in metres (default 0.05)
  --pose_prior off           original ESRA (default)
  --pose_prior_mapping amp      original AMP reward mapping
  --pose_prior_mapping sigmoid  sigmoid(10 * D - ln(4)) for the same discriminator
  --pose_prior_reward_mode absolute        original scores (default, AMP weight 0.5)
  --pose_prior_reward_mode rotation_delta  compare two rotations at the current TCP position
                                           (full or unconditional, sigmoid weight 4.0)
  --pose_prior_reward_mode stepwise        online successful poses and screened V4 examples
                                           (--pose_prior full, centered sigmoid at full weight within 40 cm)
  --joint_approach                         replace center approach and pointing with candidate pose progress
  --no_pose_backoff                        stepwise with success examples only
  --pose_prior_step_reward_clip R          clamp signed per-step rewards to [-R, R] (default 0.3)
Mapping applies only to full, position and unconditional. For separate run directories
use level02.sh v4 esra_pose_sigmoid, esra_pose_pos_sigmoid or esra_pose_uncond_sigmoid.
For Level02 rotation deltas use OBJECTS=shapes SEED=44 bash DQ_high-level/level02.sh v4 esra_pose_delta.
The groups esra_pose_delta_amp, esra_pose_delta_uncond and esra_pose_delta_w05 respectively
switch to AMP, omit object features or reduce the weight to 0.5.
Resume with the same reward mode and mapping. Older configs default to absolute scores.
Except for stepwise, the reward ramps from 0 to full weight as the TCP approaches a candidate from
0.20 m to 0.10 m. The sum of positive rewards is capped at 5 per episode.
Axis modes use --pose_prior_start_distance for segment length as well (default 0.20 m).
Run with OBJECTS=shapes SEED=44 bash DQ_high-level/level02.sh v4 esra_axis.
Stepwise Level02: OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_step.
Controls: esra_joint, esra_step_no_joint, esra_step_no_backoff and esra_base.

Level02 wheel contact (off by default).
  --wheel_table_penalty 0.05  deduct 0.05 once per control step with wheel-to-side-table contact
  --wheel_prediction         predict 0.60 s of straight travel, deduct up to 0.10 per control step
  --no_wheel_prediction      switch off prediction only, keeping the contact setting
  --wheel_prediction_penalty P  set a nonnegative prediction penalty magnitude (0 disables it)

Hybrid grasp (off by default, env.hybridGrasp in the D1 YAML).
  --hybrid_grasp wide  6 cm / 60 deg, lock at 30 cm
  --hybrid_grasp on    sample a grasp and horizon, then adjust the selected pose
  --hybrid_grasp off   keep the original actor and PPO
  --hybrid_action_head dual    switch to a separate control head on closing within 20 cm (Wide default)
  --hybrid_action_head single  keep one action head throughout the episode
  --hybrid_speed_mode off          original arm step sizes (default)
  --hybrid_speed_mode independent  learn separate translation and rotation scales
  --hybrid_speed_mode shared       learn one scale for both
  --hybrid_speed_mode position     scale translation only
  --hybrid_speed_mode rotation     scale rotation only
Use with --esra, without --esra_supervision or --esra_privileged_actor.
Example for the Level02 shape bank with the current-time reward:
  OBJECTS=shapes26 SEED=44 RUN_NAME=hybrid_wide_current_time_level02_shapes26_s44 \
    bash DQ_high-level/train_teacher_d1_piper_ekf.sh --motion_level Level02 --stop_after 30000 \
    --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online \
    --reach_goal position --esra_privileged_critic --margin_reward --margin_potential current_time \
    --hybrid_grasp wide --esra_checkpoint_tokens

Level01/02/03 grip task (optional):
  --stable_grip  Both fingers exert opposing forces above 0.5 N and the bottom of
                 the object stays at least 2 cm above the table or belt for 1.5 s.

Camera perception (off by default: the actor sees the true object pose at every step).
  --perception    two simulated D435s, on the chassis front face and beside the gripper
                  (env.perception in data/cfg/DQ_teacher_d1_piper.yaml): the actor's object
                  pose is measured only while a camera sees the object or the gripper holds
                  it; the EKF bridges dropouts from the current time; the actor also reads the
                  time since the last measurement (clipped at 1.5 s); the critic keeps the true
                  pose; 1.5 s without a measurement fails the episode; Level03 starts keep the
                  object inside the front camera's view.
  --perception_lost_timeout SECONDS    that failure time (0: never)
  --perception_invisible_penalty P     optional reward -P per step without a measurement
eval_level03_multi.sh evaluates such a run with its own cameras (outcome lost_track).

Level03-H (harder carrier dynamics; Level03 itself is unchanged):
  --level03_preset hard   the carrier already cruises at reset in a random direction, up to
                          0.5 m/s per axis (Level03: 0.45) and 0.7 rad/s (0.4) with more frequent
                          turns, the robot starts 2-3 m from the table (1.5-2.5 m), no stops or
                          reversals. Default output: the directory above with a -l03h suffix.
  Pass it to train_teacher_d1_piper_baseline.sh as well for a matching baseline;
  eval_level03_multi.sh --level03_preset hard evaluates Level03 checkpoints on it (zero-shot).

Environment overrides:
  PYTHON_BIN       Python from the activated dqwbc environment (default: python)
  LOW_POLICY_PATH  Alternative D1/Piper exported policy.onnx (default: path in YAML)
  OBJECTS          Objects: one name, a comma-separated list, all, shapes26, shapes28 or shapes (default: sugar_box)
  NUM_ENVS         Parallel environments (default: 8192)
  TIMESTEPS        Planned training steps (default: 120000)
  SEED             Random seed (default: 44)
  RL_DEVICE        Policy device (default: cuda:0)
  SIM_DEVICE       Simulation device (default: same as RL_DEVICE)
  EXPERIMENT_DIR   Output directory (default: from OBJECTS, see Objects above)
  RUN_NAME         Run directory name (default: timestamped name)
  WANDB_PROJECT    W&B project (default: isaacgym)

Examples:
  bash DQ_high-level/train_teacher_d1_piper_ekf.sh --dry-run --no-wandb
  NUM_ENVS=4 RUN_NAME=d1_smoke bash DQ_high-level/train_teacher_d1_piper_ekf.sh --no-wandb --motion_level Level00 --stop_after 24
  SEED=44 RUN_NAME=ronline_d1piper_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --reach_model new:mlp --reach_online --margin_reward
  SEED=44 RUN_NAME=esra_full_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --esra_privileged_critic --esra_supervision --margin_reward
  OBJECTS=all SEED=44 RUN_NAME=esra_full_6d_multi30_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --reach_goal pose --esra_privileged_critic --esra_supervision --margin_reward
  NUM_ENVS=60 OBJECTS=all RUN_NAME=d1_multi_smoke bash DQ_high-level/train_teacher_d1_piper_ekf.sh --no-wandb --stop_after 24 --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --reach_goal pose --esra_privileged_critic --esra_supervision --margin_reward
  NUM_ENVS=60 OBJECTS=all RUN_NAME=d1_perception_smoke bash DQ_high-level/train_teacher_d1_piper_ekf.sh --no-wandb --stop_after 24 --perception --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --reach_goal pose --esra_privileged_critic --margin_reward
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
        # Passed on to the teacher; Level03-H runs also get their own default directory.
        --level03_preset) i=$((i + 1)); level03_preset="${args[i]:-}"
            teacher_args+=("$arg" "$level03_preset") ;;
        --level03_preset=*) level03_preset="${arg#*=}"; teacher_args+=("$arg") ;;
        *) teacher_args+=("$arg") ;;
    esac
done
if [[ -z "${objects//[[:space:],]/}" ]]; then
    echo "OBJECTS/--object_name needs an object name, a comma-separated list, all, shapes26, shapes28 or shapes" >&2
    exit 2
fi
case "${level03_preset-}" in
    "") preset_suffix="" ;;
    hard) preset_suffix="-l03h" ;;
    *) echo "--level03_preset must be hard (got '${level03_preset}')" >&2; exit 2 ;;
esac
cfg_file=data/cfg/DQ_teacher_d1_piper.yaml
case "$objects" in
    shapes|shapes26|shapes28)
        cfg_file="data/cfg/DQ_teacher_d1_piper_${objects}.yaml"
        default_experiment_dir="DQ_teacher/d1-piper-pick-${objects}-ekf${preset_suffix}"
        objects=all ;;
    all|*,*) default_experiment_dir="DQ_teacher/d1-piper-pick-multi-ekf${preset_suffix}" ;;
    *) default_experiment_dir="DQ_teacher/d1-piper-pick-${objects//_/-}-ekf${preset_suffix}" ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir"
python_bin="${PYTHON_BIN:-python}"
seed="${SEED:-44}"
rl_device="${RL_DEVICE:-cuda:0}"
run_name="${RUN_NAME:-d1_piper_ekf_seed${seed}_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"

cmd=(
    "$python_bin" train_multistate_DQ_teacher.py
    --cfg_file "$cfg_file"
    --motion_level "$motion_level" --task B1Z1PickMulti --object_name "$objects"
    --rl_device "$rl_device" --sim_device "${SIM_DEVICE:-$rl_device}"
    --num_envs "${NUM_ENVS:-8192}" --timesteps "${TIMESTEPS:-120000}"
    --roboinfo --small_value_set_zero --rand_control
    --action_scaling normalized --critic_time_obs --success_mode hold
    --future_pose_horizons 0.60 0.90
    --ekf_history 5 --ekf_q_scale 10.0 --ekf_r_scale 0.0001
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
# These define the supported D1 port even with a custom configuration.
# R-online flags (--reach_model, --reach_online, --margin_reward) and the ESRA-v2
# flags (--esra*, with --future_pose_horizons overriding the default above) pass through.
cmd+=(--robot_profile d1_piper_l --sgs_mode disabled --no_tsil --future_pose_obs
      --no_margin_tokens --margin_curriculum disabled --hits off)

printf 'Working directory: %s\nCommand: ' "$script_dir"
printf '%q ' "${cmd[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi
python_lib_dir="$("$python_bin" -c 'import sys; print(sys.prefix + "/lib")')"
torch_lib_dir="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/torch/lib")')"
python_executable="$("$python_bin" -c 'import sys; print(sys.executable)')"
export PATH="$(dirname -- "$python_executable"):$PATH"
# The EKF calls solve_ex, which loads the CUDA linear algebra backend on demand.
if [[ -f "$torch_lib_dir/libtorch_cuda_linalg.so" ]]; then
    python_lib_dir="$python_lib_dir:$torch_lib_dir"
fi
export LD_LIBRARY_PATH="${python_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${cmd[@]}"
