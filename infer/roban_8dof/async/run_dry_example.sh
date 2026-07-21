#!/bin/sh
set -eu

cd /home/roban/yzy_ws/infer/roban_8dof/async

# 先在一个终端启动模型服务；所有默认参数都来自 async_inference_config.yml。
# python3 yzy_model_inference_process.py --config async_inference_config.yml

# 另一个终端启动控制端 dry-run；这里仅覆盖 dry-run 调试相关参数。
python3 yzy_nero_control_process.py \
  --config async_inference_config.yml \
  --fps 5 \
  --inference-check-hz 10 \
  --num-chunks 3 \
  --dry-run
