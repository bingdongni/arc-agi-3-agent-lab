#!/bin/bash
# Show the N-th rendered observation digest in a replay transcript.
# Usage: show_digest.sh RUN GAME [N] [LINES]
RUN=${1:?run}; GAME=${2:?game}; N=${3:-2}; L=${4:-45}
f=/mnt/e/Kaggle/arc3-gold/runs/$RUN/transcripts/${GAME}_p0.txt
echo "digests in transcript: $(grep -c 'Host-rendered observation digest' "$f")"
n=$(grep -n -m"$N" 'Host-rendered observation digest' "$f" | tail -1 | cut -d: -f1)
sed -n "${n},$((n + L))p" "$f" | cut -c1-180
