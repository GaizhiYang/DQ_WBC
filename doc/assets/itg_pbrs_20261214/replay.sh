#!/usr/bin/env bash
# Frozen, one wave per checkpoint. Use the same environment count for both runs.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$(mktemp -d)"
printf 'Replay directory %s\n' "$out"
cd "$here/../../../DQ_high-level"
p="${PYTHON_BIN:-python}"
export PATH="$("$p" -c 'import os,sys;print(os.path.dirname(sys.executable))'):$PATH"
export LD_LIBRARY_PATH="$("$p" -c 'import sys;print(sys.prefix + "/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
for label in off on; do
    name=esra_pos_nosup_noshape_compact_multi30_s44
    if [[ "$label" == on ]]; then name=esra_pos_nosup_compact_multi30_s44; fi
    "$p" -u "$here/../itg_weights_20261214/probe.py" \
        --run_dir "DQ_teacher/d1-piper-pick-multi-ekf/$name" --checkpoint 20000 --seed 2026 \
        --episodes_per_object 34 --envs_per_object 34 --output_dir "$out/$label" \
        > "$out/$label.log" 2>&1 || { tail -n 20 "$out/$label.log"; exit 1; }
done
"$p" "$here/../itg_weights_20261214/stats.py" "$out/off" "$out/on" -o "$out/summary.txt"
"$p" "$here/study.py" "$out" | tee "$out/measurements.txt"
