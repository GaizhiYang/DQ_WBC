#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
p="${PYTHON_BIN:-/home/hehui/miniconda3/envs/dqwbc/bin/python}"
export PATH="$(dirname "$p"):$PATH"
export LD_LIBRARY_PATH="$("$p" -c 'import sysconfig,sys; print(sysconfig.get_paths()["purelib"]+"/torch/lib:"+sys.prefix+"/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export WANDB_MODE=disabled OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_MODULE_LOADING=LAZY
"$p" -Bu "$here/sim_check.py"
