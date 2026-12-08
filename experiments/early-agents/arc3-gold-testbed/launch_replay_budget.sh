#!/bin/bash
# Launch a transcript replay under the request-budget scheduler (small grants
# so that parking / re-granting is exercised end-to-end on CPU).
# Usage: launch_replay_budget.sh <run_name> [--shadow|--active] [extra replay.py args]
NAME=${1:?run name}; shift
MODE=${1:---shadow}; shift
ROOT=/mnt/e/Kaggle/arc3-gold
TR=/mnt/e/Kaggle/.research/public_nb_2026-09-09/out_wuliao0/transcripts
cd $ROOT/testbed || exit 1
rm -rf "$ROOT/runs/$NAME"
export ARC3_SCHEDULE_MODE=budget
export ARC3_BASE_REQUESTS_PER_GAME=${ARC3_BASE_REQUESTS_PER_GAME:-12}
export ARC3_GRANT_REQUESTS=${ARC3_GRANT_REQUESTS:-6}
export ARC3_MAX_REQUESTS_PER_GAME=${ARC3_MAX_REQUESTS_PER_GAME:-400}
export ARC3_END_BUFFER_S=${ARC3_END_BUFFER_S:-60}
# setsid: survive the end of the launching `wsl -e bash` session
setsid nohup bash run.sh replay.py --transcripts "$TR" --out "$ROOT/runs/$NAME" $MODE --concurrency 6 --max-runtime-minutes 45 "$@" \
  > "$ROOT/runs/$NAME.log" 2>&1 < /dev/null &
disown
sleep 3
echo "pid $! -> $ROOT/runs/$NAME.log"; head -c 400 "$ROOT/runs/$NAME.log"
