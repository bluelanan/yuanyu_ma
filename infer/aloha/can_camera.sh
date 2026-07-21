#!/bin/bash
# start_robot.sh
# 一键启动 CAN 和相机

set -e  # 出错时退出
set -u  # 使用未定义变量时报错

# 进入目录
cd ~/cobot_magic/Piper_ros_private-ros-noetic/ || {
  echo "目录不存在: ~/cobot_magic/Piper_ros_private-ros-noetic/"
  exit 1
}

# 使能 CAN（自动输入密码 agx）
echo "配置 CAN..."
echo "agx" | sudo -S bash can_config.sh

# 加载 ROS 环境
echo "加载 ROS 环境..."
source devel/setup.bash

# 启动相机
echo "启动 Astra 多相机..."
roslaunch astra_camera multi_camera.launch
