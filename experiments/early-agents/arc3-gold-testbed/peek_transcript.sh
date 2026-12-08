#!/bin/bash
# Show the distinct section headers and first level mentions of a recorded transcript.
f=/mnt/e/Kaggle/.research/public_nb_2026-09-09/out_wuliao0/transcripts/${1:-lp85-305b61c3}_p0.txt
grep -E '^\[[^]]+\]\s*$' "$f" | sed 's/[0-9]\+/N/g' | sort | uniq -c | sort -rn | head -20
echo ---
grep -n -m12 -E -i 'level' "$f" | cut -c1-200
