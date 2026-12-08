#!/bin/bash
# Launch a transcript replay in the background.
# Usage: launch_replay.sh <run_name> [--shadow|--active] [extra replay.py args]
NAME=${1:?run name}; shift
MODE=${1:---shadow}; shift
ROOT=/mnt/e/Kaggle/arc3-gold
TR=/mnt/e/Kaggle/.research/public_nb_2026-09-09/out_wuliao0/transcripts
cd $ROOT/testbed || exit 1
rm -rf "$ROOT/runs/$NAME"
nohup bash run.sh replay.py --transcripts "$TR" --out "$ROOT/runs/$NAME" $MODE --concurrency 6 --max-runtime-minutes 45 "$@" \
  > "$ROOT/runs/$NAME.log" 2>&1 &
echo "pid $! -> $ROOT/runs/$NAME.log"
