# -- coding: UTF-8
# action要使用主臂的，status要使用从臂的
# 队列最多只保存最近的2000条消息，意味着在 15Hz 采样率下， 最多只能录制约133秒的数据

# python record.py --task_name mooncake

import os
import time
import numpy as np
import h5py
import argparse
import dm_env

import collections
from collections import deque

import rospy
from std_msgs.msg import String
from sensor_msgs.msg import JointState
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped

from cv_bridge import CvBridge
import sys
import cv2

# 保存数据函数
def save_data(args, timesteps, actions, dataset_path):
    """
    仅修改存储部分：
    1. 使用 JPEG 编码图像以减小体积（不再存储原始 numpy 数组）
    2. 移除深度图存储分支
    3. 关闭 HDF5 级别的 Gzip 压缩
    """
    data_size = len(actions)

    # 变长数据类型，用于存储 JPEG 字节流
    vlen_type = h5py.special_dtype(vlen=np.dtype('uint8'))

    t0 = time.time()
    with h5py.File(dataset_path + '.hdf5', 'w', rdcc_nbytes=1024**2*2) as root:
        root.attrs['sim'] = False
        root.attrs['compress'] = False
        root.attrs['jpeg'] = True # 标记此文件图像为 JPEG 格式

        obs = root.create_group('observations')
        image_group = obs.create_group('images')

        # 创建图像数据集 (使用变长类型存储 JPEG 数据)
        for cam_name in args.camera_names:
            image_group.create_dataset(cam_name, (data_size,), dtype=vlen_type)

        # 创建数值型数据集
        qpos_ds = obs.create_dataset('qpos', (data_size, 14))
        qvel_ds = obs.create_dataset('qvel', (data_size, 14))
        effo_ds = obs.create_dataset('effort', (data_size, 14))
        epl_ds = obs.create_dataset('end_pose_left', (data_size, 7))
        epr_ds = obs.create_dataset('end_pose_right', (data_size, 7))
        act_ds = root.create_dataset('action', (data_size, 14))
        base_ds = root.create_dataset('base_action', (data_size, 2))

        # 逐帧处理并存储
        for idx in range(data_size):
            action = actions[idx]
            ts = timesteps[idx]

            # 存储数值
            qpos_ds[idx] = ts.observation['qpos']
            qvel_ds[idx] = ts.observation['qvel']
            effo_ds[idx] = ts.observation['effort']
            epl_ds[idx] = ts.observation['end_pose_left']
            epr_ds[idx] = ts.observation['end_pose_right']
            act_ds[idx] = action
            base_ds[idx] = ts.observation['base_vel']

            # 核心存储逻辑：JPEG 编码
            for cam_name in args.camera_names:
                raw_img = ts.observation['images'][cam_name]
                # RGB 转 BGR 后进行 JPEG 编码 (质量 95)
                success, encoded_img = cv2.imencode('.jpg', cv2.cvtColor(raw_img, cv2.COLOR_RGB2BGR), 
                                                  [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if success:
                    image_group[cam_name][idx] = encoded_img

    print(f'\033[32m\nSaving (JPEG Only): {time.time() - t0:.1f} secs. %s \033[0m\n'%dataset_path)






class RosOperator:
    def __init__(self, args):
        self.robot_base_deque = None
        self.puppet_arm_right_deque = None
        self.puppet_arm_left_deque = None
        self.master_arm_right_deque = None
        self.master_arm_left_deque = None
        self.img_front_deque = None
        self.img_right_deque = None
        self.img_left_deque = None
        self.img_front_depth_deque = None
        self.img_right_depth_deque = None
        self.img_left_depth_deque = None
        self.end_pose_left_deque = None
        self.end_pose_right_deque = None
        self.bridge = None
        self.args = args
        self.recording = False  # 添加录制状态标志
        self.should_reset = False  # 添加重置标志
        self.episode_idx = args.episode_idx  # 当前录制索引
        self.init()
        self.init_ros()

    def init(self):
        self.bridge = CvBridge()
        self.img_left_deque = deque()
        self.img_right_deque = deque()
        self.img_front_deque = deque()
        self.img_left_depth_deque = deque()
        self.img_right_depth_deque = deque()
        self.img_front_depth_deque = deque()
        self.master_arm_left_deque = deque()
        self.master_arm_right_deque = deque()
        self.puppet_arm_left_deque = deque()
        self.puppet_arm_right_deque = deque()
        self.robot_base_deque = deque()
        self.end_pose_left_deque = deque()
        self.end_pose_right_deque = deque()

    def keyboard_callback(self, msg):
        if msg.data == 's':
            if not self.recording:
                print("\033[32mRecording started... Press 'e' to stop or 's' to restart.\033[0m")
                self.recording = True
                self.should_reset = False
            else:
                print("\033[33mRestarting recording... Discarding previous data.\033[0m")
                self.should_reset = True
                # 清空临时存储的数据
                self.timesteps = []
                self.actions = []
        elif msg.data == 'e' and self.recording:
            print("\033[32mRecording stopped. Press 's' to start new recording.\033[0m")
            self.recording = False
            self.should_reset = False

    def get_frame(self):
        """
        	从多个话题的deque中同步获取一帧数据,包括所有相机rgb、(还可能包含 深度图)、机械臂状态和底座状态
        """
        if len(self.img_left_deque) == 0 or len(self.img_right_deque) == 0 or len(self.img_front_deque) == 0 or \
                (self.args.use_depth_image and (len(self.img_left_depth_deque) == 0 or len(self.img_right_depth_deque) == 0 or len(self.img_front_depth_deque) == 0)):
            return False

        if len(self.end_pose_left_deque) == 0 or len(self.end_pose_right_deque) == 0:
            return False

        if self.args.use_depth_image:
            frame_time = min([self.img_left_deque[-1].header.stamp.to_sec(), self.img_right_deque[-1].header.stamp.to_sec(), self.img_front_deque[-1].header.stamp.to_sec(),
                              self.img_left_depth_deque[-1].header.stamp.to_sec(), self.img_right_depth_deque[-1].header.stamp.to_sec(), self.img_front_depth_deque[-1].header.stamp.to_sec()])
        else:
            frame_time = min([self.img_left_deque[-1].header.stamp.to_sec(), self.img_right_deque[-1].header.stamp.to_sec(), self.img_front_deque[-1].header.stamp.to_sec()])
        
        # 添加末端位姿时间戳检查
        frame_time = min(frame_time, 
                        self.end_pose_left_deque[-1].header.stamp.to_sec(),
                        self.end_pose_right_deque[-1].header.stamp.to_sec())

        if len(self.img_left_deque) == 0 or self.img_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.img_right_deque) == 0 or self.img_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.img_front_deque) == 0 or self.img_front_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.master_arm_left_deque) == 0 or self.master_arm_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.master_arm_right_deque) == 0 or self.master_arm_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.puppet_arm_left_deque) == 0 or self.puppet_arm_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.puppet_arm_right_deque) == 0 or self.puppet_arm_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if self.args.use_depth_image and (len(self.img_left_depth_deque) == 0 or self.img_left_depth_deque[-1].header.stamp.to_sec() < frame_time):
            return False
        if self.args.use_depth_image and (len(self.img_right_depth_deque) == 0 or self.img_right_depth_deque[-1].header.stamp.to_sec() < frame_time):
            return False
        if self.args.use_depth_image and (len(self.img_front_depth_deque) == 0 or self.img_front_depth_deque[-1].header.stamp.to_sec() < frame_time):
            return False
        if self.args.use_robot_base and (len(self.robot_base_deque) == 0 or self.robot_base_deque[-1].header.stamp.to_sec() < frame_time):
            return False
        if len(self.end_pose_left_deque) == 0 or self.end_pose_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.end_pose_right_deque) == 0 or self.end_pose_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False

        while self.img_left_deque[0].header.stamp.to_sec() < frame_time:
            self.img_left_deque.popleft()
        img_left = self.bridge.imgmsg_to_cv2(self.img_left_deque.popleft(), 'passthrough')

        while self.img_right_deque[0].header.stamp.to_sec() < frame_time:
            self.img_right_deque.popleft()
        img_right = self.bridge.imgmsg_to_cv2(self.img_right_deque.popleft(), 'passthrough')

        while self.img_front_deque[0].header.stamp.to_sec() < frame_time:
            self.img_front_deque.popleft()
        img_front = self.bridge.imgmsg_to_cv2(self.img_front_deque.popleft(), 'passthrough')

        while self.master_arm_left_deque[0].header.stamp.to_sec() < frame_time:
            self.master_arm_left_deque.popleft()
        master_arm_left = self.master_arm_left_deque.popleft()

        while self.master_arm_right_deque[0].header.stamp.to_sec() < frame_time:
            self.master_arm_right_deque.popleft()
        master_arm_right = self.master_arm_right_deque.popleft()

        while self.puppet_arm_left_deque[0].header.stamp.to_sec() < frame_time:
            self.puppet_arm_left_deque.popleft()
        puppet_arm_left = self.puppet_arm_left_deque.popleft()

        while self.puppet_arm_right_deque[0].header.stamp.to_sec() < frame_time:
            self.puppet_arm_right_deque.popleft()
        puppet_arm_right = self.puppet_arm_right_deque.popleft()

        img_left_depth = None
        if self.args.use_depth_image:
            while self.img_left_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_left_depth_deque.popleft()
            img_left_depth = self.bridge.imgmsg_to_cv2(self.img_left_depth_deque.popleft(), 'passthrough')
            top, bottom, left, right = 40, 40, 0, 0
            img_left_depth = cv2.copyMakeBorder(img_left_depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        img_right_depth = None
        if self.args.use_depth_image:
            while self.img_right_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_right_depth_deque.popleft()
            img_right_depth = self.bridge.imgmsg_to_cv2(self.img_right_depth_deque.popleft(), 'passthrough')
            top, bottom, left, right = 40, 40, 0, 0
            img_right_depth = cv2.copyMakeBorder(img_right_depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        img_front_depth = None
        if self.args.use_depth_image:
            while self.img_front_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_front_depth_deque.popleft()
            img_front_depth = self.bridge.imgmsg_to_cv2(self.img_front_depth_deque.popleft(), 'passthrough')
            top, bottom, left, right = 40, 40, 0, 0
            img_front_depth = cv2.copyMakeBorder(img_front_depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        robot_base = None
        if self.args.use_robot_base:
            while self.robot_base_deque[0].header.stamp.to_sec() < frame_time:
                self.robot_base_deque.popleft()
            robot_base = self.robot_base_deque.popleft()

        # 获取末端位姿数据
        while self.end_pose_left_deque[0].header.stamp.to_sec() < frame_time:
            self.end_pose_left_deque.popleft()
        end_pose_left = self.end_pose_left_deque.popleft()
        
        while self.end_pose_right_deque[0].header.stamp.to_sec() < frame_time:
            self.end_pose_right_deque.popleft()
        end_pose_right = self.end_pose_right_deque.popleft()

        return (img_front, img_left, img_right, img_front_depth, img_left_depth, img_right_depth,
                puppet_arm_left, puppet_arm_right, master_arm_left, master_arm_right, robot_base,
                end_pose_left, end_pose_right)

    def img_left_callback(self, msg):
        if len(self.img_left_deque) >= 2000:
            self.img_left_deque.popleft()
        self.img_left_deque.append(msg)

    def img_right_callback(self, msg):
        if len(self.img_right_deque) >= 2000:
            self.img_right_deque.popleft()
        self.img_right_deque.append(msg)

    def img_front_callback(self, msg):
        if len(self.img_front_deque) >= 2000:
            self.img_front_deque.popleft()
        self.img_front_deque.append(msg)

    def img_left_depth_callback(self, msg):
        if len(self.img_left_depth_deque) >= 2000:
            self.img_left_depth_deque.popleft()
        self.img_left_depth_deque.append(msg)

    def img_right_depth_callback(self, msg):
        if len(self.img_right_depth_deque) >= 2000:
            self.img_right_depth_deque.popleft()
        self.img_right_depth_deque.append(msg)

    def img_front_depth_callback(self, msg):
        if len(self.img_front_depth_deque) >= 2000:
            self.img_front_depth_deque.popleft()
        self.img_front_depth_deque.append(msg)

    def master_arm_left_callback(self, msg):
        if len(self.master_arm_left_deque) >= 2000:
            self.master_arm_left_deque.popleft()
        self.master_arm_left_deque.append(msg)

    def master_arm_right_callback(self, msg):
        if len(self.master_arm_right_deque) >= 2000:
            self.master_arm_right_deque.popleft()
        self.master_arm_right_deque.append(msg)

    def puppet_arm_left_callback(self, msg):
        if len(self.puppet_arm_left_deque) >= 2000:
            self.puppet_arm_left_deque.popleft()
        self.puppet_arm_left_deque.append(msg)

    def puppet_arm_right_callback(self, msg):
        if len(self.puppet_arm_right_deque) >= 2000:
            self.puppet_arm_right_deque.popleft()
        self.puppet_arm_right_deque.append(msg)

    def robot_base_callback(self, msg):
        if len(self.robot_base_deque) >= 2000:
            self.robot_base_deque.popleft()
        self.robot_base_deque.append(msg)

    def end_pose_left_callback(self, msg):
        """左臂末端位姿回调函数"""
        if len(self.end_pose_left_deque) >= 2000:
            self.end_pose_left_deque.popleft()
        self.end_pose_left_deque.append(msg)

    def end_pose_right_callback(self, msg):
        """右臂末端位姿回调函数"""
        if len(self.end_pose_right_deque) >= 2000:
            self.end_pose_right_deque.popleft()
        self.end_pose_right_deque.append(msg)

    def init_ros(self):
        rospy.init_node('record_episodes', anonymous=True)
        rospy.Subscriber(self.args.img_left_topic, Image, self.img_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_right_topic, Image, self.img_right_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_front_topic, Image, self.img_front_callback, queue_size=1000, tcp_nodelay=True)
        if self.args.use_depth_image:
            rospy.Subscriber(self.args.img_left_depth_topic, Image, self.img_left_depth_callback, queue_size=1000, tcp_nodelay=True)
            rospy.Subscriber(self.args.img_right_depth_topic, Image, self.img_right_depth_callback, queue_size=1000, tcp_nodelay=True)
            rospy.Subscriber(self.args.img_front_depth_topic, Image, self.img_front_depth_callback, queue_size=1000, tcp_nodelay=True)
        
        # 保存机械臂状态（注意区别 主臂和从臂作用：主臂动作作为训练的action、从臂动作作为训练的state）
        rospy.Subscriber(self.args.master_arm_left_topic, JointState, self.master_arm_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.master_arm_right_topic, JointState, self.master_arm_right_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.puppet_arm_left_topic, JointState, self.puppet_arm_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.puppet_arm_right_topic, JointState, self.puppet_arm_right_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.robot_base_topic, Odometry, self.robot_base_callback, queue_size=1000, tcp_nodelay=True)
        
        # 添加末端位姿订阅
        rospy.Subscriber("/puppet/end_pose_left", PoseStamped, self.end_pose_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber("/puppet/end_pose_right", PoseStamped, self.end_pose_right_callback, queue_size=1000, tcp_nodelay=True)

        # 添加键盘事件订阅
        rospy.Subscriber('/keyboard_input', String, self.keyboard_callback, queue_size=1)

    def process(self):
        while not rospy.is_shutdown():
            # 等待开始录制
            while not self.recording and not rospy.is_shutdown():
                rospy.sleep(0.1)
            
            if rospy.is_shutdown():
                break
                
            print(f"\033[32mStarting recording episode {self.episode_idx}...\033[0m")
            
            # 使用实例变量存储数据，以便可以在回调中清空
            self.timesteps = []
            self.actions = []
            image = np.random.randint(0, 255, size=(480, 640, 3), dtype=np.uint8)
            image_dict = dict()
            for cam_name in self.args.camera_names:
                image_dict[cam_name] = image
            
            rate = rospy.Rate(self.args.frame_rate)
            print_flag = True
            count = 0

            while not rospy.is_shutdown() and self.recording and not self.should_reset:
                # 检查是否需要重置
                if self.should_reset:
                    print("\033[33mResetting recording...\033[0m")
                    break
                
                # 录制数据
                result = self.get_frame()
                if not result:
                    if print_flag:
                        print("syn fail")
                        print_flag = False
                    rate.sleep()
                    continue
                
                print_flag = True
                count += 1
                
                (img_front, img_left, img_right, img_front_depth, img_left_depth, img_right_depth,
                puppet_arm_left, puppet_arm_right, master_arm_left, master_arm_right, robot_base, 
                end_pose_left, end_pose_right) = result
                
                image_dict = dict()
                image_dict[self.args.camera_names[0]] = img_front
                image_dict[self.args.camera_names[1]] = img_left
                image_dict[self.args.camera_names[2]] = img_right

                obs = collections.OrderedDict()
                obs['images'] = image_dict
                if self.args.use_depth_image:
                    image_dict_depth = dict()
                    image_dict_depth[self.args.camera_names[0]] = img_front_depth
                    image_dict_depth[self.args.camera_names[1]] = img_left_depth
                    image_dict_depth[self.args.camera_names[2]] = img_right_depth
                    obs['images_depth'] = image_dict_depth
                
                obs['qpos'] = np.concatenate((np.array(puppet_arm_left.position), np.array(puppet_arm_right.position)), axis=0) # 从臂状态
                obs['qvel'] = np.concatenate((np.array(master_arm_left.velocity), np.array(master_arm_left.velocity)), axis=0)  # 从臂速度 改为 主臂速度
                obs['effort'] = np.concatenate((np.array(puppet_arm_right.effort), np.array(puppet_arm_right.effort)), axis=0)  # 从臂力矩
                
                # 添加末端位姿到观测
                obs['end_pose_left'] = np.array([
                    end_pose_left.pose.position.x,
                    end_pose_left.pose.position.y,
                    end_pose_left.pose.position.z,
                    end_pose_left.pose.orientation.x,
                    end_pose_left.pose.orientation.y,
                    end_pose_left.pose.orientation.z,
                    end_pose_left.pose.orientation.w
                ])
                
                obs['end_pose_right'] = np.array([
                    end_pose_right.pose.position.x,
                    end_pose_right.pose.position.y,
                    end_pose_right.pose.position.z,
                    end_pose_right.pose.orientation.x,
                    end_pose_right.pose.orientation.y,
                    end_pose_right.pose.orientation.z,
                    end_pose_right.pose.orientation.w
                ])


                if self.args.use_robot_base:
                    obs['base_vel'] = [robot_base.twist.twist.linear.x, robot_base.twist.twist.angular.z]
                else:
                    obs['base_vel'] = [0.0, 0.0]

                if count == 1:
                    ts = dm_env.TimeStep(
                        step_type=dm_env.StepType.FIRST,
                        reward=None,
                        discount=None,
                        observation=obs)
                    self.timesteps.append(ts)
                    continue

                ts = dm_env.TimeStep(
                    step_type=dm_env.StepType.MID,
                    reward=None,
                    discount=None,
                    observation=obs)

                action = np.concatenate((np.array(master_arm_left.position), np.array(master_arm_right.position)), axis=0) # 主臂数据单独保存 为 action
                self.actions.append(action)
                self.timesteps.append(ts)
                
                # 每15帧打印一次
                if count % 15 == 0:
                    print(f"Recording frame: {count}\n", end='', flush=True)  # 明确添加换行符
                    
                rate.sleep()

            # 保存数据（只有在不是重置的情况下）
            if len(self.actions) > 0 and not self.should_reset:
                dataset_dir = os.path.join(self.args.dataset_dir, self.args.task_name)
                if not os.path.exists(dataset_dir):
                    os.makedirs(dataset_dir)
                dataset_path = os.path.join(dataset_dir, "episode_" + str(self.episode_idx))
                # dataset_path = os.path.join(dataset_dir, f"{args.task_name}_episode_{args.episode_idx}")
                save_data(self.args, self.timesteps, self.actions, dataset_path)
                self.episode_idx += 1  # 自动增加索引
            
            # 如果是重置操作，则继续循环
            if self.should_reset:
                self.should_reset = False
                continue
                
            # 如果不是重置操作，则等待下一次录制
            self.recording = False


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', action='store', type=str, help='Dataset_dir.',
                        default="./data", required=False)
    parser.add_argument('--task_name', action='store', type=str, help='Task name.',
                        default="aloha_mobile_dummy", required=False)
    parser.add_argument('--episode_idx', action='store', type=int, help='Episode index.',
                        default=0, required=False)
    
    parser.add_argument('--max_timesteps', action='store', type=int, help='Max_timesteps.',
                        default=500, required=False)

    parser.add_argument('--camera_names', action='store', type=str, help='camera_names',
                        default=['cam_high', 'cam_left_wrist', 'cam_right_wrist'], required=False)
    # topic name of color image
    parser.add_argument('--img_front_topic', action='store', type=str, help='img_front_topic',
                        default='/camera_f/color/image_raw', required=False)
    parser.add_argument('--img_left_topic', action='store', type=str, help='img_left_topic',
                        default='/camera_l/color/image_raw', required=False)
    parser.add_argument('--img_right_topic', action='store', type=str, help='img_right_topic',
                        default='/camera_r/color/image_raw', required=False)
    
    # topic name of depth image
    parser.add_argument('--img_front_depth_topic', action='store', type=str, help='img_front_depth_topic',
                        default='/camera_f/depth/image_raw', required=False)
    parser.add_argument('--img_left_depth_topic', action='store', type=str, help='img_left_depth_topic',
                        default='/camera_l/depth/image_raw', required=False)
    parser.add_argument('--img_right_depth_topic', action='store', type=str, help='img_right_depth_topic',
                        default='/camera_r/depth/image_raw', required=False)
    
    # topic name of arm
    parser.add_argument('--master_arm_left_topic', action='store', type=str, help='master_arm_left_topic',
                        default='/master/joint_left', required=False)  # 之前是 /puppet/joint_left
    parser.add_argument('--master_arm_right_topic', action='store', type=str, help='master_arm_right_topic',
                        default='/master/joint_right', required=False)  # 之前是 /puppet/joint_right
    parser.add_argument('--puppet_arm_left_topic', action='store', type=str, help='puppet_arm_left_topic',
                        default='/puppet/joint_left', required=False)
    parser.add_argument('--puppet_arm_right_topic', action='store', type=str, help='puppet_arm_right_topic',
                        default='/puppet/joint_right', required=False)
    
    # topic name of robot_base
    parser.add_argument('--robot_base_topic', action='store', type=str, help='robot_base_topic',
                        default='/odom', required=False)
    
    parser.add_argument('--use_robot_base', action='store', type=bool, help='use_robot_base',
                        default=False, required=False)
    # collect depth image
    parser.add_argument('--use_depth_image', action='store', type=bool, help='use_depth_image',
                        default=False, required=False)
    
    parser.add_argument('--frame_rate', action='store', type=int, help='frame_rate',
                        default=15, required=False)
    
    args = parser.parse_args()
    return args


def main():
    args = get_arguments()
    ros_operator = RosOperator(args)
    ros_operator.process()  # 进入主循环


if __name__ == '__main__':
    main()
