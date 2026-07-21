#!/bin/bash

# 启动 collect_data_se.py（在后台运行）
python collect_data_se_compress.py --dataset_dir ~/data --frame_rate 15 &
COLLECT_PID=$!

# 等待 collect_data_se.py 启动
sleep 2

# 启动 keyboard.py（前台运行）
python keyboard.py

# 当 keyboard.py 退出，杀掉后台的 collect_data_se.py
kill $COLLECT_PID
