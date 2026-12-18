#!/usr/bin/env bash
# Extra diagnostics. Supply the same scratch path as for replay.sh.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$1"
for mode in mid near grip; do
  for m in I G; do bash "$here/replay.sh" "$out" 4d6083a "$m" 20000 28181 20 20 "$mode"; done
done
for spec in "26517 40 natural" "28181 20 natural" "28181 20 slow" "28181 20 fast"; do
  read -r seed n mode <<<"$spec"
  EXTENDED_TRACE=1 bash "$here/replay.sh" "$out/zoom" 4d6083a I 20000 "$seed" "$n" "$n" "$mode"
done
# Fresh evaluation seed, reserved for the timing rule comparison.
for m in I G; do
  bash "$here/replay.sh" "$out" 4d6083a "$m" 20000 31907 20 20 natural
done
