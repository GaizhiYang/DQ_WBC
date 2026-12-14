#!/usr/bin/env bash
# Frozen diagnostic. The per-object cutoffs are from the earlier, standard Level03 replay.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$(mktemp -d)"
echo "Replay directory $out"
cd "$here/../../../DQ_high-level"
p="${PYTHON_BIN:-python}"
export PATH="$("$p" -c 'import os,sys;print(os.path.dirname(sys.executable))'):$PATH"
export LD_LIBRARY_PATH="$("$p" -c 'import sys;print(sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
for mode in on off defer; do
    name=esra_pos_nosup_compact_multi30_s44
    probe="$here/../itg_weights_20261214/probe.py"
    if [[ "$mode" == off ]]; then name=esra_pos_nosup_noshape_compact_multi30_s44; fi
    if [[ "$mode" == defer ]]; then probe="$here/gate.py"; fi
    "$p" -Bu "$probe" --run_dir "DQ_teacher/d1-piper-pick-multi-ekf/$name" \
        --checkpoint 20000 --level03_preset hard --seed 2026 --episodes_per_object 34 \
        --envs_per_object 34 --output_dir "$out/$mode" > "$out/$mode.log" 2>&1 || {
        tail -n 15 "$out/$mode.log"; exit 1; }
done
"$p" -B "$here/diagnose.py" "$out"
