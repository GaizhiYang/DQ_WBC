#!/usr/bin/env bash
# Check the archived evidence or regenerate summaries. Simulation is opt-in.
set -euo pipefail
folder="$(cd -- "$(dirname -- "$0")" && pwd)"
cd -- "$folder/../../.."
root="$PWD"
python_bin="${PYTHON_BIN:-python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_MODE=disabled
action="${1:-check}"
case "$action" in
check)
    (cd "$folder"; sha256sum --quiet -c SHA256SUMS)
    "$python_bin" "$folder/verify.py" --tables
    ;;
offline|all)
    out="${2:-$(mktemp -d -t itg-recompute.XXXXXXXX)}"
    mkdir -p -- "$out"
    out="$(cd "$out" && pwd)"
    if [[ "$out" == "$folder" || "$out" == "$root" ]]; then
        echo "Use a new output directory" >&2
        exit 1
    fi
    if [[ -n "$(ls -A -- "$out")" ]]; then
        echo "Please choose an empty output directory" >&2
        exit 1
    fi
    echo "Recomputed outputs in $out"
    jobs=(windows paired heterogeneity shadow_metrics calibrate direction regimes tails transfer_metrics trial_metrics trial_value fixture_metrics branch_metrics envelope protocol)
    if [[ "$action" == all ]]; then
        "$python_bin" "$folder/verify.py" --sources
        jobs+=(logs recipes assets clearance information test_variants plots)
    fi
    for job in "${jobs[@]}"; do
        "$python_bin" "$folder/$job.py" "$out" >"$out/$job.log"
        echo "$job OK"
    done
    "$python_bin" "$folder/verify.py" --compare "$out"
    ;;
simulate)
    if [[ $# -ne 2 || -e "$2" ]]; then
        echo "simulate requires a new output directory" >&2
        exit 1
    fi
    mkdir -p -- "$2"
    out="$(cd "$2" && pwd)"
    lib="$("$python_bin" -c 'import sys; print(sys.prefix+"/lib")')"
    torchlib="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib")')"
    export LD_LIBRARY_PATH="$torchlib:$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY
    unset ITG_TRANSFER
    do_probe () {
        local tag="$1" ckpt="$2" seed="$3" envs="$4" run="$5" prog=probe waves=2
        shift 5
        if [[ "$tag" == transfer ]]; then prog=transfer; fi
        if [[ "$tag" == branch ]]; then prog=branch; fi
        if [[ "$tag" == trial_* ]]; then prog=trial; waves=6; fi
        if [[ "$tag" == fixture_* ]]; then prog=fixture; waves=3; fi
        echo "Running $tag"
        /usr/bin/time -v "$python_bin" -u "$folder/$prog.py" --run_dir "$run" --checkpoint "$ckpt" \
            --seed "$seed" --envs_per_object "$envs" --episodes_per_object "$((waves*envs))" \
            --output_dir "$out/$tag" "$@" >"$out/$tag.log" 2>&1
        if grep -Ei 'Traceback|contact.*overflow|buffer.*overflow|out of memory|illegal memory access|dropped contacts|CUDA error' "$out/$tag.log"; then
            echo "Invalid run, check $out/$tag.log" >&2
            exit 1
        fi
        grep '^COMPLETE' "$out/$tag.log"
    }
    src30=DQ_high-level/DQ_teacher/d1-piper-pick-multi-ekf
    src45=DQ_high-level/DQ_teacher/d1-piper-pick-shapes-ekf
    i30="$src30/esra_pos_nosup_compact_multi30_s44"
    i45="$src45/esra_itg_pos_shapes45_s44"
    export ITG_MODES=still,cross18,cross43,away18,away43,toward43,standard
    unset ITG_FORECAST
    do_probe on 20000 7311 24 "$i30"
    do_probe off 20000 7311 24 "$src30/esra_pos_nosup_noshape_compact_multi30_s44"
    export ITG_MODES=standard,still,cross18,cross43,away18,away43,toward43
    export ITG_FORECAST=standard,still,cross43,away43,toward43
    do_probe itg45 25000 7311 16 "$i45"
    unset ITG_FORECAST
    do_probe gfm45 25000 7311 16 "$src45/gfm_ekf_shapes45_s44"
    export ITG_MODES=standard ITG_FORECAST=standard
    do_probe fresh 25000 9473 16 "$i45"
    do_probe hard 25000 9473 16 "$i45" --level03_preset hard
    do_probe early 15000 9473 16 "$i45"
    unset ITG_FORECAST
    do_probe transfer 20000 11621 24 "$i30"
    do_probe trial_I30 20000 23171 24 "$i30"
    do_probe trial_B30 20000 24171 24 "$src30/esra_pos_nosup_noshape_compact_multi30_s44"
    list=conditioner,repellent,pudding_box,soap
    export ITG_MODES=standard,still
    do_probe fixture_I45 25000 28361 168 "$i45" --objects "$list"
    do_probe fixture_C45 25000 28361 168 "$src45/gfm_ekf_shapes45_s44" --objects "$list"
    export ITG_MODES=standard ITG_FORECAST=standard
    do_probe branch 20000 31871 16 "$i45"
    echo "New simulation logs and uncompressed episodes in $out"
    ;;
*)
    echo "Usage: bash $0 [check | offline [new_dir] | all [new_dir] | simulate new_dir]" >&2
    exit 1
    ;;
esac
