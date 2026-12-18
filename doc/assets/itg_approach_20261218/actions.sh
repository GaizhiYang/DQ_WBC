#!/usr/bin/env bash
# Single high-level action, then the saved deterministic policy resumes.
# Use the scratch path passed to replay.sh. Each group is one matched wave.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$1"
test -f "$out/4d6083a-I20000-28181-natural/pass"
for k in 8 16; do
  for axis in vx wz arm; do
    for s in p m; do
      bash "$here/replay.sh" "$out/actions" 4d6083a I 20000 28181 20 20 "k$k$axis$s"
    done
  done
done
# 3 offsets (zero and +/-1 cm) x two actuator lags (0, 80 ms).
# The natural run is the unmodified control. Also measure pure lag on GFM.
for tag in z4 p0 m0 p4 m4; do
  bash "$here/replay.sh" "$out/actions" 4d6083a I 20000 28181 20 20 "close$tag"
done
bash "$here/replay.sh" "$out/actions" 4d6083a G 20000 28181 20 20 closez4

