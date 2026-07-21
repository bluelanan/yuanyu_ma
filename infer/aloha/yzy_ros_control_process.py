#!/usr/bin/env python3
# ros_control_process.py

import rospy
import numpy as np
import asyncio
import websockets
import json
from std_msgs.msg import Header
from sensor_msgs.msg import JointState, Image
from cv_bridge import CvBridge
from collections import deque
import threading
import time
import logging
from yzy_websocket_interface import WebSocketInterface
# from image_tools import convert_to_uint8, resize_with_pad
import image_tools

import os
from datetime import datetime
import h5py
import argparse

import sys
import select
import termios
import tty

# 配置日志
logger = logging.getLogger('ros_control')
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

class ROSControlProcess:
    def __init__(self, save_dir="inference_episodes"):
        self.bridge = CvBridge()
        self.img_left_deque = deque(maxlen=5) # 2000
        self.img_right_deque = deque(maxlen=5) #
        self.img_front_deque = deque(maxlen=5) #
        self.puppet_arm_left_deque = deque(maxlen=5) #
        self.puppet_arm_right_deque = deque(maxlen=5) #

        # box 9.0203_120000
        # self.left_arm_home = [-0.533, 1.097, -0.909, 
        #                      -0.364, 0.849, 0.305, 
        #                      0.000]
        # self.right_arm_home = [0.615, 0.992, -0.903, 
        #                       0.0793, 0.864, 0.0418, 
        #                       0.000]
        
        # recovery home
        self.left_arm_home = [-0.533, 1.097, -0.909, 
                             -0.364, 0.849, 0.305, 
                             0.04]
        self.right_arm_home = [0.615, 0.992, -0.903, 
                              0.0793, 0.864, 0.0418, 
                              0.04]
        
        # 控制参数
        self.arm_steps_length = [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.2]  # 每个关节的步长
        self.publish_rate = 15  # 下发动作的控制频率(Hz)

        # 动作缓冲区
        self.action_buffer = []
        self.current_step = 0
        
        self.ws_interface = WebSocketInterface()
        self.loop = asyncio.new_event_loop()  # 创建一个新的异步事件循环对象，用于调度和运行异步任务
        self.puppet_arm_publish_lock = threading.Lock()  # 线程锁
        self.stop_event = threading.Event()  # 用于线程间通信

        # pause 控制：按 r 键触发回 home（暂停下发），回 home 完成后自动恢复
        self.pause_event = threading.Event()
        # 仅在交互终端启动键盘监听
        try:
            if sys.stdin and os.isatty(sys.stdin.fileno()):
                self._keyboard_thread = threading.Thread(target=self._keyboard_listener, daemon=True)
                self._keyboard_thread.start()
            else:
                logger.info("stdin is not a tty -> keyboard pause disabled")
        except Exception as e:
            logger.error(f"启动键盘监听失败: {e}")

        self.init_ros()  # 创建节点 并创建 订阅/发布话题
        self.move_to_home_position_continuous()  # 启动时自动回到初始位置

    def _keyboard_listener(self):
        """后台线程监听单字节按键，按 'r' 触发回 home（暂停），回 home 完成后自动恢复。"""
        fd = sys.stdin.fileno()
        try:
            old_settings = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception as e:
            logger.error(f"键盘监听初始化失败: {e}")
            return

        try:
            while not rospy.is_shutdown() and not self.stop_event.is_set():
                rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
                if rlist:
                    ch = sys.stdin.read(1)
                    if ch == 'r':
                        # 如果未处于 pause，触发暂停并回 home；若已在 pause，忽略
                        if not self.pause_event.is_set():
                            logger.info("检测到按键 'r'：暂停下发并回到 home")
                            self.pause_event.set()
                            
                            # 清空 action_buffer
                            with self.puppet_arm_publish_lock:  # 使用锁确保线程安全
                                self.action_buffer = []
                                self.current_step = 0
                                logger.info("已清空 action_buffer")
                            
                            # 在监听线程中执行回 home（阻塞直到完成），之后自动恢复
                            try:
                                self.puppet_arm_publish_continuous(self.left_arm_home, self.right_arm_home)
                                logger.info("回 home 完成，恢复下发动作")
                            except Exception as e:
                                logger.error(f"回 home 过程出错: {e}")
                            finally:
                                # 自动恢复下发动作
                                self.pause_event.clear()
                        else:
                            logger.info("按键 'r'：已处于暂停，等待回 home 完成")
                if self.stop_event.is_set():
                    break
        except Exception as e:
            logger.error(f"键盘监听运行错误: {e}")
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except Exception:
                pass

            # # 记录推理过程数据
            # self.recorded_images = {
            #     "cam_high": [],
            #     "cam_left_wrist": [],
            #     "cam_right_wrist": []
            # }
            # self.recorded_qpos = []
            # self.recorded_actions = []

            # self.save_dir = save_dir

    def init_ros(self):
        rospy.init_node('ros_control_process', anonymous=True)
        
        # 订阅者
        rospy.Subscriber('/camera_l/color/image_raw', Image, self.img_left_callback)
        rospy.Subscriber('/camera_r/color/image_raw', Image, self.img_right_callback)
        rospy.Subscriber('/camera_f/color/image_raw', Image, self.img_front_callback)
        rospy.Subscriber('/puppet/joint_left', JointState, self.puppet_arm_left_callback)
        rospy.Subscriber('/puppet/joint_right', JointState, self.puppet_arm_right_callback)
        
        # 发布者
        self.left_arm_pub = rospy.Publisher('/master/joint_left', JointState, queue_size=100)
        self.right_arm_pub = rospy.Publisher('/master/joint_right', JointState, queue_size=100)
    
    def move_to_home_position_continuous(self):
        """使用连续控制方法移动机械臂到初始位置"""
        logger.info("Moving arms to home position using continuous control...")
        self.puppet_arm_publish_continuous(self.left_arm_home, self.right_arm_home)
        logger.info("Arms reached home position")
        input("Press Enter to start inference...")  # 等待用户确认
    
    def puppet_arm_publish_continuous(self, left_target, right_target):
        """
        连续控制机械臂移动到目标位置
        参数:
            left_target: 左臂目标位置(7个关节角度)
            right_target: 右臂目标位置(7个关节角度)
        """
        rate = rospy.Rate(20) # self.publish_rate
        left_current = None
        right_current = None

        logger.info("1. Starting continuous control")
        
        # 等待获取当前关节状态
        start_time = time.time()
        while not rospy.is_shutdown() and not self.stop_event.is_set():  # 检查stop_event事件对象的状态是否被设置为True，设置为True时 返回为True
            if len(self.puppet_arm_left_deque) != 0:
                left_current = list(self.puppet_arm_left_deque[-1].position)
            if len(self.puppet_arm_right_deque) != 0:
                right_current = list(self.puppet_arm_right_deque[-1].position)
            
            if left_current is not None and right_current is not None:
                break
                
            if time.time() - start_time > 5.0:  # 5秒超时
                logger.error("Timeout waiting for arm positions")
                return
                
            rate.sleep()
        
        logger.info(f"2. Current positions - Left: {left_current}, Right: {right_current}")
        
        # 计算移动方向(1表示正向，-1表示反向)
        left_direction = [1 if left_target[i] - left_current[i] > 0 else -1 
                        for i in range(len(left_target))]
        right_direction = [1 if right_target[i] - right_current[i] > 0 else -1 
                        for i in range(len(right_target))]
        
        moving = True
        step = 0

        logger.info("3. Starting movement loop")
        
        try:
            while moving and not rospy.is_shutdown() and not self.stop_event.is_set():
                # 计算当前位置与目标的距离
                left_diff = [abs(left_target[i] - left_current[i]) for i in range(len(left_target))]
                right_diff = [abs(right_target[i] - right_current[i]) for i in range(len(right_target))]
                
                moving = False
                
                # 更新左臂位置
                for i in range(len(left_target)):
                    if left_diff[i] < self.arm_steps_length[i]:
                        left_current[i] = left_target[i]
                    else:
                        left_current[i] += left_direction[i] * self.arm_steps_length[i]
                        moving = True
                
                # 更新右臂位置
                for i in range(len(right_target)):
                    if right_diff[i] < self.arm_steps_length[i]:
                        right_current[i] = right_target[i]
                    else:
                        right_current[i] += right_direction[i] * self.arm_steps_length[i]
                        moving = True
                
                # 发布关节命令
                self.publish_arm_command(left_current, right_current)
                step += 1
                if step % 10 == 0:  # 每10步记录一次
                    logger.info(f"Movement step {step}: Left={left_current}, Right={right_current}")
                
                rate.sleep()
                
            logger.info("5. Movement completed")
        except Exception as e:
            logger.error(f"Error during movement: {str(e)}")
        finally:
            # 确保最终位置准确
            self.publish_arm_command(left_target, right_target)
            logger.info("Final positions set")
    
    def img_left_callback(self, msg):
        self.img_left_deque.append(msg)
    
    def img_right_callback(self, msg):
        self.img_right_deque.append(msg)
    
    def img_front_callback(self, msg):
        self.img_front_deque.append(msg)
    
    def puppet_arm_left_callback(self, msg):
        self.puppet_arm_left_deque.append(msg)
    
    def puppet_arm_right_callback(self, msg):
        self.puppet_arm_right_deque.append(msg)
    
    def get_latest_frame(self):
        """获取同步的传感器数据"""
        if not all([self.img_left_deque, self.img_right_deque, self.img_front_deque, 
                   self.puppet_arm_left_deque, self.puppet_arm_right_deque]):
            return None
            
        # 获取 最近获取的各队列数据中 最小的那个时间戳（越近获取的数据时间戳越大）
        frame_time = min([
            self.img_left_deque[-1].header.stamp.to_sec(),
            self.img_right_deque[-1].header.stamp.to_sec(),
            self.img_front_deque[-1].header.stamp.to_sec(),
            self.puppet_arm_left_deque[-1].header.stamp.to_sec(),
            self.puppet_arm_right_deque[-1].header.stamp.to_sec()
        ])
        
        # 若 任一的订阅数据最旧时间戳（对应各自的最小时间戳）出现大于等于 frame_time，说明不同步
        if (self.img_left_deque[0].header.stamp.to_sec() > frame_time or
            self.img_right_deque[0].header.stamp.to_sec() > frame_time or
            self.img_front_deque[0].header.stamp.to_sec() > frame_time or
            self.puppet_arm_left_deque[0].header.stamp.to_sec() > frame_time or
            self.puppet_arm_right_deque[0].header.stamp.to_sec() > frame_time):
            return None
            
        # 获取同步数据(返回第一个大于等于frame_time时间戳对应的数据)
        def get_sync_data(deque, frame_time):
            while deque[0].header.stamp.to_sec() < frame_time:
                deque.popleft()
            return deque.popleft()
            
        img_left = get_sync_data(self.img_left_deque, frame_time)
        img_right = get_sync_data(self.img_right_deque, frame_time)
        img_front = get_sync_data(self.img_front_deque, frame_time)
        puppet_arm_left = get_sync_data(self.puppet_arm_left_deque, frame_time)
        puppet_arm_right = get_sync_data(self.puppet_arm_right_deque, frame_time)
        
        return {
            "img_front": self.bridge.imgmsg_to_cv2(img_front, 'passthrough'),
            "img_left": self.bridge.imgmsg_to_cv2(img_left, 'passthrough'),
            "img_right": self.bridge.imgmsg_to_cv2(img_right, 'passthrough'),
            "puppet_arm_left": puppet_arm_left,
            "puppet_arm_right": puppet_arm_right
        }
    
    def get_last_frame(self):
        """直接取每个 deque 中的最新一帧，不做时间同步"""
        # 检查是否都有数据
        if not all([
            self.img_left_deque,
            self.img_right_deque,
            self.img_front_deque,
            self.puppet_arm_left_deque,
            self.puppet_arm_right_deque
        ]):
            return None

        # 直接取最新一帧（末尾）
        img_left_msg = self.img_left_deque[-1]
        img_right_msg = self.img_right_deque[-1]
        img_front_msg = self.img_front_deque[-1]
        puppet_arm_left = self.puppet_arm_left_deque[-1]
        puppet_arm_right = self.puppet_arm_right_deque[-1]

        # 转换图像
        return {
            "img_front": self.bridge.imgmsg_to_cv2(img_front_msg, 'passthrough'),
            "img_left": self.bridge.imgmsg_to_cv2(img_left_msg, 'passthrough'),
            "img_right": self.bridge.imgmsg_to_cv2(img_right_msg, 'passthrough'),
            "puppet_arm_left": puppet_arm_left,
            "puppet_arm_right": puppet_arm_right
        }

    def publish_arm_command(self, left_action, right_action):
        if all(x == 0.0 for x in left_action) and all(x == 0.0 for x in right_action):
            return

        msg_left = JointState()
        msg_left.header = Header()
        msg_left.header.stamp = rospy.Time.now()
        msg_left.name = [f"joint{i}" for i in range(7)]
        msg_left.position = left_action
        self.left_arm_pub.publish(msg_left)

        msg_right = JointState()
        msg_right.header = Header()
        msg_right.header.stamp = rospy.Time.now()
        msg_right.name = [f"joint{i}" for i in range(7)]
        msg_right.position = right_action
        self.right_arm_pub.publish(msg_right)
    
    async def run_control_loop(self):  # 控制双臂移动的异步函数，这样才能wait
        """异步控制循环"""
        interval = 1.0 / self.publish_rate
        lookahead = 10  # 动作前瞻步数
        
        # 只要ROS未关闭 且 未设置停止事件，就持续运行
        while not rospy.is_shutdown() and not self.stop_event.is_set():
            # 如果处于 pause（按 r），则暂停下发动作并等待回 home 完成（pause_event 在回 home 完成后会被清除）
            if self.pause_event.is_set():
                await asyncio.sleep(0.05)
                continue
            if self.current_step % lookahead == 0 or not self.action_buffer:  # 如果动作块执行完 或 action_buffer为空
                
                # 2. 获取最新观测
                frame = self.get_last_frame()
                
                if frame is None:
                    await asyncio.sleep(interval)  # 如果没有获取到同步数据，等待一段时间再重试。 异步非阻塞式，只暂停当前协程，不会卡住整个事件循环
                    continue

                try:
                    obs = {
                        "images": {
                            "cam_high": image_tools.convert_to_uint8(
                                image_tools.resize_with_pad(frame["img_front"], 224, 224)
                            ).transpose(2, 0, 1),  # HWC to CHW
                            "cam_left_wrist": image_tools.convert_to_uint8(
                                image_tools.resize_with_pad(frame["img_left"], 224, 224)
                            ).transpose(2, 0, 1),
                            "cam_right_wrist": image_tools.convert_to_uint8(
                                image_tools.resize_with_pad(frame["img_right"], 224, 224)
                            ).transpose(2, 0, 1)
                        },
                        "state": np.concatenate([
                            frame["puppet_arm_left"].position,
                            frame["puppet_arm_right"].position
                        ]),
                        "prompt": "Fold the box and place mooncakes, chains, or any items inside."
                        # "prompt": "Fold the box then put the watch into the box."
                        # "prompt": "Fold the box then put the eggpalnt into the box."
                        # "prompt": "Take the coca cola out of the white box and place it on the pink plate."
                        # "prompt": "Take out the chain from the pepper and place them on the table."
                        # "prompt": "Put the carrot on the plate."
# 

                    }
        
                    # # 保存图像数据
                    # self.recorded_images["cam_high"].append(frame["img_front"])
                    # self.recorded_images["cam_left_wrist"].append(frame["img_left"])
                    # self.recorded_images["cam_right_wrist"].append(frame["img_right"])

                    # # 保存关节位置
                    # self.recorded_qpos.append(obs["state"])
                    start_time = time.time()
                    new_actions = await self.ws_interface.send_observation(obs)  # 发送观测并得到推理动作
                    logger.info(f"send_infer_get completed in {time.time()-start_time:.3f}s")
                    if new_actions is not None:
                        start_time = time.time()
                        self.action_buffer = new_actions.tolist()  # 转换为列表存储
                        self.current_step = 0
                        # logger.info(f"action to list {time.time()-start_time:.3f}s")
                        # logger.info(f"接受了 {len(action_buffer)} 步动作")
                except Exception as e:
                    logger.error(f"WebSocket: {e}")
                    action_buffer = []
                    
            # 4. 执行当前动作
            if self.action_buffer:
                if self.current_step < len(self.action_buffer):
                    action = self.action_buffer[self.current_step]
                    left_action = action[:7]
                    right_action = action[7:14]
                    # 再次检查 pause，确保在极短时差内不会下发动作
                    if self.pause_event.is_set():
                        await asyncio.sleep(0.01)
                        continue
                    self.publish_arm_command(left_action, right_action)

                    # # 保存当前动作
                    # self.recorded_actions.append(action)

                    self.current_step += 1
                else:
                    # 已经执行完所有动作，可以选择清空 action_buffer 或等待新动作
                    self.action_buffer = []
                    self.current_step = 0
                
            await asyncio.sleep(interval)  # 暂停时间，等待下一次循环，控制频率为publish_rate

    def save_hdf5(self, filename=None):
        try:
            images = self.recorded_images
            qpos = np.array(self.recorded_qpos, dtype=np.float32)
            actions = np.array(self.recorded_actions, dtype=np.float32)
            n = len(actions)

            if n == 0:
                logger.warning("No data to save.")
                return

            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"episode_{timestamp}.hdf5"

            os.makedirs(self.save_dir, exist_ok=True)
            full_path = os.path.join(self.save_dir, filename)

            with h5py.File(full_path, "w") as f:
                f.create_dataset("action", data=actions)
                f.create_dataset("observations/qpos", data=qpos)

                img_grp = f.create_group("observations/images")
                img_grp.create_dataset("cam_high", data=np.stack(images["cam_high"]), dtype=np.uint8)
                img_grp.create_dataset("cam_left_wrist", data=np.stack(images["cam_left_wrist"]), dtype=np.uint8)
                img_grp.create_dataset("cam_right_wrist", data=np.stack(images["cam_right_wrist"]), dtype=np.uint8)

            logger.info(f"Saved inference data to {full_path}")

        except Exception as e:
            logger.error(f"Failed to save hdf5: {e}")

    def run(self):
        """主运行方法"""
        # 在单独线程中运行asyncio事件循环
        def run_async():
            asyncio.set_event_loop(self.loop)
            try:
                self.loop.run_until_complete(self.run_control_loop())
            except asyncio.CancelledError:
                logger.info("Control loop cancelled")
            except Exception as e:
                logger.error(f"Error in control loop: {e}")
            finally:
                self.loop.close()
            
        thread = threading.Thread(target=run_async, daemon=True)
        thread.start()
        
        # 主线程运行ROS spin
        try:
            rospy.spin()
        except rospy.ROSInterruptException:
            logger.info("ROS interrupted")
        # finally:
        #     # 保存这次的推理结果(ctrl+c)的函数以准备给rl
        #     self.save_hdf5()

        #     # 清理
        #     self.stop_event.set()
        #     self.loop.call_soon_threadsafe(self.loop.stop)

        #     thread.join(timeout=1.0)
        #     if thread.is_alive():
        #         logger.warning("Control thread did not exit cleanly")
        #     logger.info("ROS control process shutdown complete")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", type=str, default="inference_episodes", help="Directory to save HDF5 files")
    args = parser.parse_args()

    try:
        controller = ROSControlProcess(save_dir=args.save_dir)
        controller.run()
    except Exception as e:
        import traceback
        logger.error(f"Unhandled exception: {e}\n{traceback.format_exc()}")

