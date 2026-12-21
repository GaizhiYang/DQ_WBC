#!/usr/bin/env bash
# Run with the same dqwbc environment as the Level02 teacher.
set -euo pipefail
python_bin="${PYTHON_BIN:-python}"
python_lib="$("$python_bin" -c 'import sys; print(sys.prefix + "/lib")')"
export LD_LIBRARY_PATH="${python_lib}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
builder=build_piper_bank.py
if [[ ${1:-} == --mixed ]]; then
    builder=build_mixed_bank.py
    shift
elif [[ ${1:-} == --oblique ]]; then
    builder=build_oblique_bank.py
    shift
fi
exec "$python_bin" -u "$(dirname "$0")/$builder" "$@"
