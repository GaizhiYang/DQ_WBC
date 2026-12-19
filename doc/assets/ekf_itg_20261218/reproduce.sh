#!/usr/bin/env bash
# Default demonstration only needs CPU and the saved W2 checkpoint.
# "full" starts 31 serial simulator evaluations unless a pass file exists.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON_BIN:-/home/hehui/miniconda3/envs/dqwbc/bin/python}"
mode="${1:-demo}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "$mode" == demo ]]; then
    "$py" "$here/borrow.py"
    "$py" "$here/auxiliary.py"
    exit
fi
case "$mode" in
    full|replay|tables) ;;
    *) echo 'bash reproduce.sh [demo | (full | replay | tables) SCRATCH [RESULTS]]' >&2;exit 2;;
esac
out="${2:?Specify the experiment scratch directory}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
dest="${3:-$out/tables}"
mkdir -p "$dest"
dest="$(cd "$dest" && pwd)"
export SRC="$out/src-ed992c5030391ae921779e98139ae46025d24cb3"
cases=(cart-cart cart-hard w2-belt w2-switch)
dev=();test=();extra=()
for pair in "${cases[@]}";do
    dev+=("$out/$pair-38101-12-read")
    test+=("$out/$pair-38137-12-read")
    extra+=("$out/$pair-38189-12-read")
done
if [[ "$mode" == full ]];then
    for seed in 38101 38137 38189;do
        for pair in "${cases[@]}";do
            for branch in read pause;do
                bash "$here/run.sh" "$out" "${pair%-*}" "${pair#*-}" "$seed" 12 "$branch"
            done
        done
    done
    bash "$here/run.sh" "$out" old belt 38101 12 read
fi
test -f "$SRC/DQ_high-level/modules/reachability.py"
for path in "${dev[@]}" "${test[@]}" "${extra[@]}" "$out/old-belt-38101-12-read";do
    test -e "$path/pass" || { echo "Missing $path" >&2;exit 1; }
    if [[ "$mode" != tables && ! -f "$path/diag.npz" ]];then "$py" "$here/replay.py" "$path";fi
    if [[ "$mode" != tables && "$path" != *38189-12-read && ! -f "$path/f005.npz" ]];then
        NOISE="0 5" "$py" "$here/fuse.py" "$path"
    fi
done
if [[ "$mode" != tables ]];then
    "$py" "$here/gate.py" "$out" --fit --test "${test[@]}" --save "$dest/mixture.csv"
    "$py" "$here/window.py" "$out" --make "${dev[@]}" "${test[@]}" "${extra[@]}" \
       --train --measure "${test[@]}" --save "$dest/window.csv"
    if [[ "$mode" == full ]];then
        for pair in cart-cart w2-switch;do
            for ctl in time_0 xyz_0 fast_0;do
                bash "$here/run.sh" "$out" "${pair%-*}" "${pair#*-}" 38137 12 "$ctl"
            done
        done
    fi
fi
for x in "${dev[@]}" "${test[@]}" "${extra[@]}";do test -e "${x%read}pause/pass";done
for pair in cart-cart w2-switch;do
    for ctl in time_0 xyz_0 fast_0;do test -e "$out/$pair-38137-12-$ctl/pass";done
done
"$py" "$here/pause.py" "$out" "${dev[@]}" --save "$dest/pause_dev.csv"
"$py" "$here/pause.py" "$out" "${test[@]}" --save "$dest/pause_holdout.csv" --table "$dest/priority.csv"
"$py" "$here/pause.py" "$out" "${extra[@]}" --save "$dest/pause_second.csv" --table "$dest/priority_second.csv"
"$py" "$here/audit.py" "$out" "$dest"
"$py" "$here/borrow.py" "$out" "$dest"
"$py" "$here/auxiliary.py" "${test[@]}" "${extra[@]}"
"$py" "$here/evidence.py" "$out" "$dest"
"$py" "$here/figure.py" "$out" "$dest"
if [[ "$mode" != tables ]];then
    "$py" "$here/physical.py" "$out" --save "$dest/physical.csv"
    "$py" "$here/student.py" "$out" "$dest/student.csv"
    "$py" "$here/controls.py" "$out" "$dest"
    "$py" "$here/passage.py" "$out" "$dest"
    "$py" "$here/transfer.py" "$out" "$dest"
    "$py" "$here/settle.py" "$out" "$dest"
    "$py" "$here/stay.py" "$out" "$dest"
fi
echo "Wrote $dest"

