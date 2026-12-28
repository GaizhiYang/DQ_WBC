#!/usr/bin/env bash
# Shared D1/Piper stable-grip experiment groups, including level02.sh v4.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    Level01|Level02|Level03) level=$1; shift ;;
    *) echo 'Expected Level01, Level02 or Level03.' >&2; exit 2 ;;
esac
action=train
if [[ ${1:-} == eval ]]; then action=eval; shift; fi
group=wide
if (( $# )) && [[ $1 != -* ]]; then group=$1; shift; fi
default_objects=shapes
if [[ $level == Level02 ]]; then default_objects=shapes28; fi
case "${OBJECTS:-$default_objects}" in
    shapes|shapes45) export OBJECTS=shapes; count=45 ;;
    shapes28) export OBJECTS=shapes28; count=28 ;;
    shapes26) export OBJECTS=shapes26; count=26 ;;
    *) echo 'Expected OBJECTS=shapes28, shapes26, shapes or shapes45.' >&2; exit 2 ;;
esac
export SEED=${SEED:-44} TIMESTEPS=120000
export EXPERIMENT_DIR=${EXPERIMENT_DIR:-DQ_teacher/d1-piper-pick-shapes$count-ekf}
# Use the original Four2 schedule from step zero, with separate output directories.
eval_seed=2026
short_group=
guidance_timing=
case "$group" in
    esra_step_v2_four2_timed_ray2)
        group=esra_step_v2_four2_ray2
        guidance_timing=adaptive ;;
    four2_30k_adaptive|four2_30k_repeat|four2_30k_control)
        if [[ $level != Level02 || $OBJECTS != shapes28 || $SEED != 44 ]]; then
            echo "$group requires Level02, OBJECTS=shapes28 and SEED=44." >&2
            exit 2
        fi
        mode=${group#four2_30k_}
        if [[ $mode == control ]]; then mode=off; fi
        short_group=$group
        group=esra_step_v2_four2_ray2
        eval_seed=$SEED
        if [[ $action == train ]]; then
            for arg in "$@"; do
                case "${arg%%=*}" in
                    --resume|--checkpoint|--timesteps|--stop_after|--yaw_curriculum|--wandb_name|--experiment_dir)
                        echo "Four2 30k starts from scratch with a fixed duration and mode. Remove $arg." >&2
                        exit 2 ;;
                esac
            done
            set -- --yaw_curriculum "$mode" --yaw_curriculum_metrics "$@"
        fi ;;
esac
# Start each ablation from the same single-head Wide recipe. No learned speed scales.
prefix=hybrid_wide_${group}
hybrid=wide
head=single
feedback=both
margin=--margin_reward
limit=0.1
variant=()
wheel=()
# The ray variants reuse the original training recipes, with separate run directories.
run_group=$group
ray_version=
guidance_version=
# Strip just the actor version before resolving the shared Ray recipe.
if [[ $group =~ ^(esra_step_v2_(four|geom|pos|rot))(2|3(_static|_gated|_wrist)?)_ray2$ ]]; then
    group=${BASH_REMATCH[1]}_ray2
    guidance_version=v${BASH_REMATCH[3]}
fi
case "$group" in
    esra_step_v2_four_ray2|esra_step_v2_geom_ray2|esra_step_v2_pos_ray2|esra_step_v2_rot_ray2|esra_step_v2_ray2|esra_joint_ray2)
        group=${group%_ray2}
        ray_version=v2 ;;
    esra_joint_ray|esra_step_v2_ray|esra_step_v2_four_ray|esra_step_v2_geom_ray|esra_step_v2_pos_ray|esra_step_v2_rot_ray)
        group=${group%_ray} ;;
esac
if [[ $run_group != "$group" ]]; then
    # Resolve both CLI spellings before looking up a run for training, resume or eval.
    forward=()
    guidance_mode=
    while (( $# )); do
        case "$1" in
            --ray_version) ray_version=${2:?Expected --ray_version v1 or v2}; shift ;;
            --ray_version=) echo 'Expected --ray_version v1 or v2.' >&2; exit 2 ;;
            --ray_version=*) ray_version=${1#*=} ;;
            --pose_guidance_version) guidance_version=${2:?Expected an actor guidance version}; shift ;;
            --pose_guidance_version=) echo 'Expected an actor guidance version.' >&2; exit 2 ;;
            --pose_guidance_version=*) guidance_version=${1#*=} ;;
            --pose_guidance_timing)
                if [[ -z ${2:-} || $2 == -* ]]; then echo 'Expected a --pose_guidance_timing value.' >&2; exit 2; fi
                guidance_timing=$2; shift ;;
            --pose_guidance_timing=) echo 'Expected a --pose_guidance_timing value.' >&2; exit 2 ;;
            --pose_guidance_timing=*) guidance_timing=${1#*=} ;;
            --pose_guidance) guidance_mode=${2:?Expected an actor guidance mode}; shift ;;
            --pose_guidance=) echo 'Expected an actor guidance mode.' >&2; exit 2 ;;
            --pose_guidance=*) guidance_mode=${1#*=} ;;
            *) forward+=("$1") ;;
        esac
        shift
    done
    set -- "${forward[@]}"
    # Explicit modes on the plain Step Ray v2 group use the matching preset directory.
    if [[ -n $guidance_mode ]]; then
        case "$guidance_version:$group:$guidance_mode" in
            v[23]*:esra_step_v2*:four) group=esra_step_v2_four ;;
            v[23]*:esra_step_v2*:geometry) group=esra_step_v2_geom ;;
            v[23]*:esra_step_v2*:position) group=esra_step_v2_pos ;;
            v[23]*:esra_step_v2*:rotation) group=esra_step_v2_rot ;;
            *) set -- "$@" --pose_guidance "$guidance_mode" ;;
        esac
    fi
    case "$guidance_version" in
        ""|v1) run_group=$group ;;
        v2|v3|v3_static|v3_gated|v3_wrist) run_group=${group}${guidance_version#v} ;;
        *) echo 'Expected --pose_guidance_version v1, v2, v3, v3_static, v3_gated or v3_wrist.' >&2; exit 2 ;;
    esac
    case "$guidance_timing" in
        ""|off) timing_tag= ;;
        adaptive) timing_tag=_timed ;;
        selected|always) timing_tag=_timed_${guidance_timing} ;;
        *) echo 'Expected --pose_guidance_timing off, adaptive, selected or always.' >&2; exit 2 ;;
    esac
    run_group+=${timing_tag}
    if [[ -n $short_group ]]; then
        export RUN_NAME=${RUN_NAME:-${short_group}${timing_tag}_level02_shapes28_s44}
    fi
    case "$ray_version" in
        ""|v1) run_group=${run_group}_ray ;;
        v2) run_group=${run_group}_ray2 ;;
        *) echo 'Expected --ray_version v1 or v2.' >&2; exit 2 ;;
    esac
fi
method=$group
# Preserve the original ESRA run names. These comparisons share all task,
# observation and action settings, and differ in rewards or actor supervision.
declare -A prior_modes=(
    [esra_base]=off [esra_pose]=full [esra_pose_pos]=position
    [esra_pose_uncond]=unconditional [esra_geo]=geometry
    [esra_pose_sigmoid]=full [esra_pose_pos_sigmoid]=position [esra_pose_uncond_sigmoid]=unconditional
    [esra_pose_delta]=full [esra_pose_delta_amp]=full [esra_pose_delta_w05]=full
    [esra_pose_delta_uncond]=unconditional
    [esra_step]=full [esra_joint]=off [esra_step_no_joint]=full [esra_step_no_backoff]=full
    [esra_step_v2]=full [esra_step_v2_no_cold]=full [esra_step_v2_no_joint]=full [esra_step_v2_no_backoff]=full
    [esra_step_v2_four]=full [esra_step_v2_geom]=full [esra_step_v2_pos]=full [esra_step_v2_rot]=full
    [esra_axis]=axis [esra_axis_no_lateral]=axis_no_lateral [esra_axis_no_approach]=axis_no_approach
    [esra_axis_no_closing]=axis_no_closing [esra_axis_endpoint]=axis_endpoint
)
prior=${prior_modes[$group]:-}
if [[ -n $prior ]]; then
    method=esra
    # Keep training and eval on the same bundled skrl (including track_data_latest).
    export PYTHONPATH="$PWD/../third_party/skrl${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ $level == Level02 ]]; then
    contact=0.05
    prediction=--wheel_prediction
    case "$group" in
        no_prediction) method=wide; prediction=--no_wheel_prediction ;;
        esra_no_prediction) method=esra; prediction=--no_wheel_prediction ;;
        no_contact) method=wide; contact=0 ;;
    esac
    # Make the two explicit switches select the same directory during training and evaluation.
    forward=()
    for arg in "$@"; do
        case "$arg" in
            --wheel_prediction|--no_wheel_prediction) prediction=$arg ;;
            *) forward+=("$arg") ;;
        esac
    done
    set -- "${forward[@]}"
    wheel=(--wheel_table_penalty "$contact" "$prediction")
fi
case "$method" in
    wide) prefix=hybrid_wide_single_feedback_limit ;;
    esra|aligned_t)
        prefix=esra_aligned_limit
        hybrid=off
        variant=(--grasp_ablation aligned_t)
        if [[ -n $prior ]]; then
            prefix=${run_group}_aligned_limit
            variant+=(--pose_prior "$prior")
            if [[ $run_group != "$group" ]]; then variant+=(--ray_approach); fi
            if [[ -n $ray_version ]]; then variant+=(--ray_version "$ray_version"); fi
            if [[ -n $guidance_version ]]; then variant+=(--pose_guidance_version "$guidance_version"); fi
            if [[ -n $guidance_timing ]]; then variant+=(--pose_guidance_timing "$guidance_timing"); fi
            if [[ $group == esra_joint ]]; then
                variant+=(--joint_approach)
            elif [[ $group == esra_step* ]]; then
                variant+=(--pose_prior_reward_mode stepwise)
                if [[ $group == *_no_joint ]]; then variant+=(--no_joint_approach)
                else variant+=(--joint_approach); fi
                if [[ $group == *_no_backoff ]]; then variant+=(--no_pose_backoff)
                else variant+=(--pose_backoff); fi
                if [[ $group == esra_step_v2* ]]; then
                    variant+=(--guarded_step)
                    case "$group" in
                        esra_step_v2_no_cold) variant+=(--no_cold_start_v4) ;;
                        esra_step_v2_four) variant+=(--pose_guidance four) ;;
                        esra_step_v2_geom) variant+=(--pose_guidance geometry) ;;
                        esra_step_v2_pos) variant+=(--pose_guidance position) ;;
                        esra_step_v2_rot) variant+=(--pose_guidance rotation) ;;
                    esac
                fi
            fi
            if [[ $group == esra_pose_delta* ]]; then
                mapping=sigmoid
                weight=4.0
                if [[ $group == esra_pose_delta_amp ]]; then mapping=amp; fi
                if [[ $group == esra_pose_delta_w05 ]]; then weight=0.5; fi
                variant+=(--pose_prior_reward_mode rotation_delta --pose_prior_mapping "$mapping"
                          --pose_prior_weight "$weight")
            fi
            # The original groups continue to accept the YAML or an explicit CLI mapping.
            if [[ $group == *_sigmoid ]]; then variant+=(--pose_prior_mapping sigmoid); fi
        fi ;;
    nearest|current|no_lock|no_pose|no_pos|no_rot) variant=(--grasp_ablation "$group") ;;
    no_feedback) feedback=off ;;
    rot_feedback) feedback=rotation ;;
    j5_feedback) feedback=j5 ;;
    no_margin) margin=--no_margin_reward ;;
    no_limit) limit=0 ;;
    dual) head=dual ;;
    *)
        echo "$level groups: wide esra nearest current no_lock no_pose no_pos no_rot no_feedback rot_feedback j5_feedback no_margin no_limit dual" >&2
        echo "ESRA pose comparisons: esra_base esra_pose esra_pose_pos esra_pose_uncond esra_geo" >&2
        echo "Sigmoid rewards: esra_pose_sigmoid esra_pose_pos_sigmoid esra_pose_uncond_sigmoid" >&2
        echo "Rotation deltas: esra_pose_delta esra_pose_delta_amp esra_pose_delta_uncond esra_pose_delta_w05" >&2
        echo "Stepwise ESRA: esra_step esra_joint esra_step_no_joint esra_step_no_backoff" >&2
        echo "Guarded stepwise ESRA: esra_step_v2 esra_step_v2_no_cold esra_step_v2_no_joint esra_step_v2_no_backoff" >&2
        echo "Step V2 actor guidance: esra_step_v2_four esra_step_v2_geom esra_step_v2_pos esra_step_v2_rot" >&2
        echo "Ray approach: esra_joint_ray esra_step_v2_ray esra_step_v2_four_ray esra_step_v2_geom_ray esra_step_v2_pos_ray esra_step_v2_rot_ray" >&2
        echo "Ray v2: esra_step_v2_four_ray2 esra_step_v2_ray2 esra_joint_ray2 or append --ray_version v2 to a Ray group" >&2
        echo "Actor guidance v2: esra_step_v2_four2_ray2 esra_step_v2_geom2_ray2 esra_step_v2_pos2_ray2 esra_step_v2_rot2_ray2" >&2
        echo "Wrist timing: esra_step_v2_four2_timed_ray2 or --pose_guidance_timing off|adaptive|selected|always" >&2
        echo "Level02 Four2 from scratch: four2_30k_adaptive four2_30k_repeat four2_30k_control" >&2
        echo "Actor guidance v3: esra_step_v2_four3_ray2 esra_step_v2_geom3_ray2 esra_step_v2_pos3_ray2 esra_step_v2_rot3_ray2" >&2
        echo "Jaw ablations: esra_step_v2_four3_static_ray2 esra_step_v2_four3_gated_ray2 esra_step_v2_four3_wrist_ray2" >&2
        echo "Approach scoring: esra_axis esra_axis_no_lateral esra_axis_no_approach esra_axis_no_closing esra_axis_endpoint" >&2
        if [[ $level == Level02 ]]; then echo "Level02 also supports no_prediction esra_no_prediction no_contact" >&2; fi
        exit 2 ;;
esac
if [[ $hybrid == off ]]; then
    # These flags identify the run on both paths. Evaluation restores control
    # from that run, and never constructs the training-only guidance module.
    arm_step=
    free_axes=
    yaw_mode=
    forward=()
    while (( $# )); do
        case "$1" in
            --arm_step_control) arm_step=${2:?Expected an arm step control mode}; shift ;;
            --arm_step_control=) echo 'Expected an arm step control mode.' >&2; exit 2 ;;
            --arm_step_control=*) arm_step=${1#*=} ;;
            --pose_guidance_free_axes|--no_pose_guidance_free_axes) free_axes=$1 ;;
            --yaw_curriculum) yaw_mode=${2:?Expected a yaw curriculum mode}; shift ;;
            --yaw_curriculum=) echo 'Expected a yaw curriculum mode.' >&2; exit 2 ;;
            --yaw_curriculum=*) yaw_mode=${1#*=} ;;
            *) forward+=("$1") ;;
        esac
        shift
    done
    set -- "${forward[@]}"
    case "$arm_step" in
        ""|legacy) ;;
        rebase|bounded) prefix=${prefix}_arm_${arm_step} ;;
        *) echo 'Expected --arm_step_control legacy, rebase or bounded.' >&2; exit 2 ;;
    esac
    if [[ $free_axes == --pose_guidance_free_axes ]]; then prefix=${prefix}_free_axes; fi
    if [[ -n $arm_step ]]; then variant+=(--arm_step_control "$arm_step"); fi
    if [[ -n $free_axes ]]; then variant+=("$free_axes"); fi
    if [[ -n $yaw_mode ]]; then
        if [[ $yaw_mode != off ]]; then prefix=${prefix}_yaw_${yaw_mode}; fi
        variant+=(--yaw_curriculum "$yaw_mode")
    fi
fi
if [[ $level == Level02 ]]; then
    # New belt and command limit. Do not reuse legacy Level02 checkpoints.
    prefix=${prefix}_belt20_vx08
    if [[ $prediction == --wheel_prediction ]]; then prefix=${prefix}_pred; fi
    if [[ $contact == 0 ]]; then prefix=${prefix}_no_contact; fi
fi
policy=(--hybrid_grasp "$hybrid" --hybrid_speed_mode off)
if [[ $hybrid == wide ]]; then
    policy+=(--hybrid_action_head "$head" --execution_feedback "$feedback")
fi
export RUN_NAME=${RUN_NAME:-${prefix}_v4_current_time_stable_grip_${level,,}_shapes${count}_s$SEED}
run=$EXPERIMENT_DIR/$RUN_NAME
if [[ $action == eval ]]; then
    exec bash eval_level03_multi.sh --run_dir "$run" --motion_level "$level" --checkpoint 30000 \
        --seed "$eval_seed" --envs_per_object 20 --episodes_per_object 100 "$@"
fi
if [[ " $* " != *" --dry-run "* ]]; then
    if [[ $hybrid == off && " $* " == *" --resume "* ]]; then
        if [[ ! -f $run/teacher_run.json ]] || ! compgen -G "$run/checkpoints/agent_[0-9]*.pt" >/dev/null; then
            echo "未找到可续训的实验和检查点 $run" >&2
            exit 1
        fi
    elif [[ -d $run ]]; then
        echo "已存在 $run，请更换 RUN_NAME 或 SEED。" >&2
        exit 1
    fi
fi
exec bash train_teacher_d1_piper_ekf.sh \
    --motion_level "$level" --stop_after 30000 --stable_grip \
    --shape_bank data/asset/d1_shapes/inputs_v4_45.npz \
    --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online \
    --reach_goal position --esra_privileged_critic "$margin" --margin_potential current_time \
    --esra_checkpoint_tokens "${policy[@]}" "${variant[@]}" \
    --arm_limit_penalty "$limit" --arm_limit_start_deg 10 "${wheel[@]}" "$@"
