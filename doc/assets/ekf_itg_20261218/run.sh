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
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
R="$root/DQ_high-level/DQ_teacher/d1-piper-pick-shapes-ekf"
run_capture() {
  local rev=ed992c5030391ae921779e98139ae46025d24cb3
  local model="$1" mode="$2" seed="$3" per="$4" control="${5:-read}"
  local tree="$out/src-$rev" run outdir k
  local -a level
  outdir="$out/${model}-${mode}-${seed}-${per}-${control}"
  if [[ ! -d "$tree" ]]; then
    mkdir -p "$tree"
    git -C "$root" archive "$rev" -- 'DQ_high-level/*.py' | tar -xf - -C "$tree"
    ln -s "$root/third_party" "$tree/third_party"
    ln -s "$root/DQ_low-level" "$tree/DQ_low-level"
    ln -s "$root/DQ_high-level/data" "$tree/DQ_high-level/data"
    ln -s "$root/DQ_high-level/PredictPiontTransform/transform_info" "$tree/DQ_high-level/PredictPiontTransform/transform_info"
  fi
  case "$model" in
    old)  run="$R/esra_itg_pos_level02_shapes45_s44_2"; k=20000;;
    w2)   run="$R/esra_itg_w2_level02_shapes45_s44_1"; k=30000;;
    cart) run="$R/esra_itg_pos_shapes45_s44"; k=25000;;
    *) return 2;;
  esac
  case "$mode" in
    switch|belt) level=(--motion_level Level02);;
    cart) level=(--motion_level Level03);;
    hard) level=(--level03_preset hard);;
    *) return 2;;
  esac
  if [[ -f "$outdir/pass" ]]; then echo "cached $outdir"; return; fi
  test ! -e "$outdir" || { echo "Incomplete run at $outdir" >&2; return 2; }
  echo "$(date -Iseconds)  $outdir"
  (cd "$tree"
   WEIGHTS="$out" TEST_SEED="$seed" MOTION="$mode" CONTROL="$control" "$p" -u "$here/capture.py" --run_dir "$run" --checkpoint "$k" "${level[@]}" \
    --envs_per_object "$per" --episodes_per_object "$per" --seed "$seed" --output_dir "$outdir" \
    >"$outdir.log" 2>&1) || { tail -32 "$outdir.log"; return 1; }
  if grep -iE 'overflow|out of memory|illegal memory|dropped contacts|buffer too small|lost contacts|increase.*buffer|cuda error|physx error' "$outdir.log"; then return 2; fi
  test "$(wc -l <"$outdir/episodes.csv")" -eq "$((45*per+1))"
  touch "$outdir/pass"
}
shift
run_capture "$@"
