#!/bin/bash
# progress of a replay run dir: $1
RUN=${1:-/mnt/e/Kaggle/arc3-gold/runs/replay25_shadow}
echo "transcripts: $(ls $RUN/transcripts 2>/dev/null | wc -l)"
ls -la $RUN/transcripts 2>/dev/null | awk '{print $5, $9}' | sort -k2 | column -c 160
echo "--- stdout tail"
grep -v 'benchmark.solver' $RUN/stdout.log 2>/dev/null | tail -n 30 | cut -c1-220
echo "--- solver_analysis"
ls $RUN/solver_analysis 2>/dev/null | head
