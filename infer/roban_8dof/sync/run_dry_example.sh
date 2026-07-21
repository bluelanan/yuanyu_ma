#!/usr/bin/env bash
set -euo pipefail

cd /home/roban/yzy_ws/infer/roban_8dof/sync

python3 yzy_nero_control_process.py \
  --config sync_inference_config.yml \
  --fps 5 \
  --num-chunks 1 \
  --lookahead 1 \
  --dry-run
