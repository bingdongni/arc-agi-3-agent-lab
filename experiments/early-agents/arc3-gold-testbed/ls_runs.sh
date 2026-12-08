#!/bin/bash
cd /mnt/e/Kaggle/arc3-gold/runs || exit 1
ls -la
for d in */; do
  echo "== $d"
  ls "$d" | head -40
done
ls /mnt/e/Kaggle/arc3-gold/runs/*/replay_report.json 2>/dev/null
echo "--- processes"
ps aux | grep '[r]eplay.py' | head -3
echo "--- logs"
ls -la /mnt/e/Kaggle/arc3-gold/runs/*.log 2>/dev/null
for f in /mnt/e/Kaggle/arc3-gold/runs/*.log; do echo "== $f"; tail -20 "$f"; done
