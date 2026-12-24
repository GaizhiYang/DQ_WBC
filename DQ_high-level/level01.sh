#!/usr/bin/env bash
# Usage: bash DQ_high-level/level01.sh [eval] [group] [flags]
exec bash "$(dirname "$0")/train_table_grasp.sh" Level01 "$@"
