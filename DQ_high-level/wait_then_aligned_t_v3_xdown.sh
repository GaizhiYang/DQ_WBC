#!/usr/bin/env bash
# Usage: bash DQ_high-level/wait_then_aligned_t_v3_xdown.sh <training-pid>
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ $# != 1 || ! ${1-} =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: $0 <training-pid>" >&2
    exit 2
fi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
variants=(aligned_t_v3_xdown no_pose_v3_xdown)
echo "$(date -Is) GPU 0 queue after PID $1: ${variants[*]}"

# Use the system Python for pidfd_open. The training environment uses Python 3.8.
/usr/bin/python3 - "$1" <<'PY'
import os
import select
import sys
import time

pid = int(sys.argv[1])
try:
    fd = os.pidfd_open(pid)
except ProcessLookupError:
    sys.exit(f"PID {pid} does not exist. No training scheduled.")
poller = select.poll()
poller.register(fd, select.POLLIN)
print(time.strftime("%F %T"), f"Waiting for PID {pid} to exit", flush=True)
poller.poll()
PY

echo "$(date -Is) PID $1 exited."
queue_status=0
for variant in "${variants[@]}"; do
    echo "$(date -Is) Waiting 300 seconds before $variant."
    sleep 300
    conda activate dqwbc
    echo "$(date -Is) Starting $variant on GPU 0 with $CONDA_PREFIX/bin/python."
    # Wait for the foreground trainer. Keep the next job queued even on failure.
    status=0
    CUDA_VISIBLE_DEVICES=0 OBJECTS=shapes bash DQ_high-level/level02.sh "$variant" || status=$?
    echo "$(date -Is) $variant exited with status $status."
    if (( status != 0 )); then
        queue_status=$status
    fi
done
exit "$queue_status"
