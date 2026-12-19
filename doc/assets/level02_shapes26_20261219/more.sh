#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:?Use the same output folder as replay.sh}"
for m in T I; do PROBE26=repeat bash "$here/replay.sh" "$out/repeat" "$m" 30000 60 32001; done
bash "$here/replay.sh" "$out" N 20000 60 32001
bash "$here/replay.sh" "$out" D 15000 60 32001
