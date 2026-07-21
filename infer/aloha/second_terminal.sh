#!/bin/bash
# enter_ws.sh
# 进入工作空间并加载 ROS 环境

set -e  # 出错时立即退出

cd ~/cobot_magic/Piper_ros_private-ros-noetic/ || {
  echo "❌ 目录不存在: ~/cobot_magic/Piper_ros_private-ros-noetic/"
  exit 1
}

# 加载 ROS 环境
source devel/setup.bash

echo "✅ 已进入工作空间: $(pwd)"
