#!/usr/bin/env bash
# Run from any directory after activating the dqwbc environment.
# Use the saved task, or add --motion_level Level01 for the moving table or Level02 for the conveyor.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python}"
# Isaac Gym dynamically loads libpython, which conda does not always expose.
python_lib_dir="$("$python_bin" -c 'import sys; print(sys.prefix + "/lib")')"
# Match training: the EKF uses torch.linalg.solve_ex, whose CUDA backend is loaded lazily.
torch_lib_dir="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/torch/lib")')"
if [[ -f "$torch_lib_dir/libtorch_cuda_linalg.so" ]]; then
    python_lib_dir="$python_lib_dir:$torch_lib_dir"
fi
export LD_LIBRARY_PATH="${python_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "$python_bin" "$script_dir/eval_level03_multi.py" "$@"
