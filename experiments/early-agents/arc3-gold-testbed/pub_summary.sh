#!/bin/bash
cd /mnt/e/Kaggle/.research/public_nb_2026-09-09/out_wuliao0 || exit 1
echo "--- score.json"; head -c 1500 score.json; echo
echo "--- finished lines"; grep -h '\[finished\]' duck-qwen3-8-anim-base.log | sed 's/note=.*//' | head -40
echo "--- identity"; head -c 1200 vllm-server-identity.json; echo
echo "--- setup env"; head -c 1500 taaf_setup_env.json; echo
