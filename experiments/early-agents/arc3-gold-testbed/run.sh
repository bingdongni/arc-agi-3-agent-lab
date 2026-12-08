#!/bin/bash
# Run a python file/module inside the arc3-gold venv with the harness on sys.path.
# Usage: run.sh <script.py> [args...]     (from any cwd)
ROOT=/mnt/e/Kaggle/arc3-gold
export PYTHONPATH="$ROOT/src/tufa-arc-agi-framework/src:$ROOT/src/ARC3-Inference:$ROOT/testbed:$ROOT/ood/pylib"
export PYTHONDONTWRITEBYTECODE=1
export ARC_AGI3_ENV_FILES="${ARC_AGI3_ENV_FILES:-/mnt/e/Kaggle/arc-prize-2026-arc-agi-3/environment_files}"
exec "$ROOT/.venv/bin/python" "$@"
