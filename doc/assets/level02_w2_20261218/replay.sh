#!/usr/bin/env bash
# Run from this checkout. Only writes to the specified scratch directory.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
out="${1:?Supply a new scratch path with enough disk space}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
p="${PYTHON_BIN:-/home/hehui/miniconda3/envs/dqwbc/bin/python}"
export PATH="$(dirname "$p"):$PATH"
export LD_LIBRARY_PATH="$("$p" -c 'import sys; print(sys.prefix + "/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH="$("$p" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"] + "/torch/lib")'):$LD_LIBRARY_PATH"
export EXTENDED_TRACE=1 CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
R="$root/DQ_high-level/DQ_teacher/d1-piper-pick-shapes-ekf"
G="$R/gfm_ekf_level02_shapes45_s44_new"
I="$R/esra_itg_w2_level02_shapes45_s44_1"
run_replay() {
  local rev="$1" model="$2" k="$3" seed="$4" per="$5" total="$6" mode="$7"
  local tree="$out/src-$rev" run outdir
  outdir="$out/${rev}-${model}${k}-${seed}-${mode}"
  if [[ ! -d "$tree" ]]; then
    mkdir -p "$tree"
    git -C "$root" archive "$rev" -- 'DQ_high-level/*.py' | tar -xf - -C "$tree"
    ln -s "$root/third_party" "$tree/third_party"
    ln -s "$root/DQ_low-level" "$tree/DQ_low-level"
    ln -s "$root/DQ_high-level/data" "$tree/DQ_high-level/data"
    ln -s "$root/DQ_high-level/PredictPiontTransform/transform_info" "$tree/DQ_high-level/PredictPiontTransform/transform_info"
  fi
  if [[ "$model" == I ]]; then run="$I"; else run="$G"; fi
  if [[ -f "$outdir/pass" ]]; then echo "cached $outdir"; return; fi
  test ! -e "$outdir" || { echo "Incomplete run at $outdir" >&2; return 2; }
  echo "$(date -Iseconds)  $outdir"
  (cd "$tree"
   MODE="$mode" "$p" -u "$here/../itg_approach_20261218/trace.py" --run_dir "$run" --checkpoint "$k" --motion_level Level02 \
    --envs_per_object "$per" --episodes_per_object "$total" --seed "$seed" --output_dir "$outdir" \
    >"$outdir.log" 2>&1) || { tail -32 "$outdir.log"; return 1; }
  if grep -iE 'overflow|out of memory|illegal memory|dropped contacts|buffer too small|lost contacts|increase.*buffer|cuda error|physx error' "$outdir.log"; then return 2; fi
  test "$(wc -l <"$outdir/episodes.csv")" -eq "$((45*total+1))"
  touch "$outdir/pass"
}
shift
if (( $# )); then run_replay "$@"; exit; fi
for m in G I; do run_replay ed992c5 "$m" 30000 31001 40 40 natural; done
for m in G I; do run_replay ed992c5 "$m" 25000 31002 20 20 natural; done
for mode in slow fast; do
  for m in G I; do run_replay ed992c5 "$m" 30000 31003 12 12 "$mode"; done
done
for model in I G; do
  for mode in early near; do run_replay ed992c5 "$model" 30000 31001 40 40 "$mode"; done
done
