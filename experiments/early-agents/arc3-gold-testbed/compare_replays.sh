#!/bin/bash
# Compare replay fidelity totals between two replay runs.
# Usage: compare_replays.sh runA runB
cd /mnt/e/Kaggle/arc3-gold || exit 1
for n in "$@"; do
  echo "== $n"
  grep -E 'replayed' "runs/$n.log" | awk '{gsub("/","",$3); r+=$3; split($7,a,"="); m+=a[2]} END {print "  replayed_total", r, "mismatch_total", m}'
  grep -E 'elapsed_seconds' "runs/$n.log" | tail -1
  bash testbed/run.sh testbed/shadow_stats.py "runs/$n" 2>&1 | sed -n '/TOTAL counters/,/}/p' | tr -d '\n' | sed 's/  */ /g'
  echo
done
