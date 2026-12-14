#!/usr/bin/env bash
# Invoke in the dqwbc environment. Preview only unless --train is given.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../../../DQ_high-level"
p="${PYTHON_BIN:-python}"
export PATH="$("$p" -c 'import os,sys;print(os.path.dirname(sys.executable))'):$PATH"
export ITG_SHELL_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$("$p" -c 'import sys;print(sys.prefix + "/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$p" -Bu "$here/decay.py" "$@"
