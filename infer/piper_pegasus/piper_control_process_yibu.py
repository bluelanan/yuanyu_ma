#!/usr/bin/env python3
"""Async Piper (6DoF+gripper) control process for OpenPI websocket inference — Pegasus 适配版.

改编自 ../roban_8dof/async/yzy_nero_control_process.py（余镇杨, Nero 8D 版, 保持原样未动）。
核心机制逐行保留: TimedTrajectory 墙钟索引 / prefix_context_from 取未来 steps 步绝对动作作前缀 /
延迟自适应 prefix(ceil(elapsed*fps)+1) / trigger_remaining_steps 触发重推理 / r 键平滑归位(reset generation 防串块)。

与 Nero 版的全部差异（只做"机械臂/推理机不同"的适配）:
  1. 维度: ACTION_DIM=7 (6 关节 + 1 夹爪), 单位=piper raw 0.001°计数; 夹爪也是计数(数据集如此), 直通驱动无单位换算。
  2. 驱动: pyAgxArm → roban_robot/vlapipe 的 SimplePiperRobot(piper_sdk 直连, 含非对称关节限位/使能/归零, 与采集端一致)。
  3. 图像: 控制端**不再本地 resize**, 直接发 640x480 HWC RGB 原图; 服务端 policy 管线自带训练同款
     AlohaInputs+ResizeImages(openpi image_tools.resize_with_pad) → 与训练**像素级同路径**, 且控制端环境不需要 jax/openpi。
     (Nero 版控制端 resize 到 224 是因为他的控制机本来就有 openpi env; 我们 py3.8 控制 env 不装 jax。)
  4. home = 全零(数据集 400 集首帧均值≈0, 采集从归零位开始), 平滑插值回零后发精确零位。
  5. 夹爪范围: 硬件 [0, 99000] 计数; 复位张开默认 72000(≈数据集张开值), home 夹爪=0(闭合, 同数据集首帧)。
  6. 轻量 trace 落盘(纯观测性, 机制行未动): 每 tick 记 (t, 限幅前action, 下发cmd, version, step),
     每次换块记事件(latency/prefix/seam_jump), 退出时写 ~/vlapipe_trace/trace_openpi_*.json —
     口径与 vlapipe trace 对齐, 供真臂 A/B 定量(J2翻转/HF RMS/J3散布)。--no-trace 关闭。

用法(Pegasus, 与 Nero 版同构的双进程):
  终端1: python3 piper_model_inference_process.py --config piper_inference_config.yml   # openpi env(py3.11+jax)
  终端2: python3 piper_control_process.py --config piper_inference_config.yml           # 控制 env(py3.8, piper_sdk+realsense+websockets+msgpack)
按键: r=暂停+张爪+平滑归零后继续; q=退出。默认 dry_run(见 yml), 确认观测/动作合理后再改 dry_run:false 上臂。
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import os
import pathlib
import select
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass
from typing import Any

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
_YZY_ASYNC_DIR = THIS_DIR.parent / "roban_8dof" / "async"
if str(_YZY_ASYNC_DIR) not in sys.path:
    sys.path.insert(0, str(_YZY_ASYNC_DIR))

from yzy_websocket_interface import WebSocketInterface  # 复用他的 msgpack-ws 协议(原文件未动)


ACTION_DIM = 7
ARM_JOINT_DIM = 6
DEFAULT_ACTION_PREFIX_STEPS = 10
DEFAULT_CONFIG_PATH = THIS_DIR / "piper_inference_config.yml"
DEFAULT_HOME_ACTION = [0.0] * ACTION_DIM   # 数据集首帧均值≈全零(采集从归零位开始)
DEFAULT_PROMPT = "pick up a bowel and place it on plate."   # 数据集 tasks.jsonl 原文(拼写勿"修")
logger = logging.getLogger("AsyncPiperControl")


# ---------------- yml 极简解析(照抄 Nero 版) ----------------
def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return ""
    if value.startswith(("'", '"')) and value.endswith(("'", '"')):
        return value[1:-1]
    lowered = value.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "none"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        return [] if not inner else [_parse_scalar(v) for v in inner.split(",")]
    try:
        if any(ch in value for ch in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def load_simple_yaml(path: pathlib.Path) -> dict:
    if not path.exists():
        return {}
    config = {}
    for lineno, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Invalid config line {lineno} in {path}: {raw_line!r}")
        key, value = line.split(":", 1)
        key = key.strip().replace("-", "_")
        value = value.split(" #", 1)[0].strip()
        config[key] = _parse_scalar(value)
    return config


def _arg_default(config: dict, name: str, fallback: Any) -> Any:
    return config.get(name.replace("-", "_"), fallback)


def _config_path_from_argv() -> pathlib.Path:
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--config" and i + 1 < len(argv):
            return pathlib.Path(argv[i + 1])
        if arg.startswith("--config="):
            return pathlib.Path(arg.split("=", 1)[1])
    return DEFAULT_CONFIG_PATH


# ---------------- 轨迹与前缀(逐行照抄 Nero 版) ----------------
@dataclass
class PrefixContext:
    actions: np.ndarray
    start_index: int
    end_index: int
    start_time: float
    steps: int


@dataclass
class TimedTrajectory:
    actions: np.ndarray
    start_time: float
    dt: float
    version: int

    @property
    def end_time(self) -> float:
        return self.start_time + max(len(self.actions) - 1, 0) * self.dt

    def progress_index(self, now: float) -> int:
        if len(self.actions) == 0:
            return 0
        return int(np.clip(np.floor((now - self.start_time) / self.dt), 0, len(self.actions) - 1))

    def remaining_steps(self, now: float) -> int:
        return max(0, len(self.actions) - self.progress_index(now) - 1)

    def sample(self, now: float) -> np.ndarray | None:
        if len(self.actions) == 0:
            return None
        return self.actions[self.progress_index(now)].astype(np.float32)

    def prefix_context_from(self, now: float, steps: int) -> PrefixContext | None:
        if steps <= 0 or len(self.actions) == 0:
            return None
        start = self.progress_index(now)
        end = min(start + steps, len(self.actions))
        prefix = self.actions[start:end, :ACTION_DIM]
        if len(prefix) == 0:
            return None
        if len(prefix) < steps:
            pad = np.repeat(prefix[-1:, :], steps - len(prefix), axis=0)
            prefix = np.concatenate([prefix, pad], axis=0)
        return PrefixContext(
            actions=prefix.astype(np.float32),
            start_index=start,
            end_index=end,
            start_time=self.start_time + start * self.dt,
            steps=len(prefix),
        )


# ---------------- Piper 机器人适配器(替代 NeroRobotAdapter) ----------------
class PiperRobotAdapter:
    """SimplePiperRobot(roban_robot/vlapipe) 之上的薄适配, 暴露本运行时期望的小 API。

    capture_observation() 直接返回 SimplePiperRobot 的 dict(键/格式完全一致):
      {observation.images.top|wrist: HWC uint8 RGB 640x480, observation.state: f32[7] raw 0.001°(含夹爪读数)}
    send_action(7 维计数): SimplePiperRobot 内部做非对称关节限位 + 夹爪 [0,99000] 夹取。
    """

    def __init__(self, vlapipe_dir: str, can_name: str = "can0",
                 top_camera_serial: str | None = None, wrist_camera_serial: str | None = None):
        vp = pathlib.Path(vlapipe_dir).expanduser()
        if str(vp) not in sys.path:
            sys.path.insert(0, str(vp))
        from simple_robot import SimplePiperRobot, DEFAULT_CAM_SERIALS  # noqa: PLC0415
        serials = dict(DEFAULT_CAM_SERIALS)
        if top_camera_serial:
            serials["top"] = str(top_camera_serial)
        if wrist_camera_serial:
            serials["wrist"] = str(wrist_camera_serial)
        self._robot = SimplePiperRobot(can_name=can_name, cam_serials=serials)
        self.is_connected = False

    def connect(self) -> None:
        self._robot.connect()          # ConnectPort→使能(5s重试)→起相机→归零
        self.is_connected = True

    def disconnect(self) -> None:
        self._robot.disconnect()
        self.is_connected = False

    def read_joint_positions(self) -> np.ndarray:
        state = self._robot.capture_observation()["observation.state"]
        return np.asarray(state[:ARM_JOINT_DIM], dtype=np.float32)

    def capture_observation(self) -> dict:
        return self._robot.capture_observation()

    def send_action(self, action: Any) -> None:
        self._robot.send_action(validate_action(action))

    def open_gripper(self, width: float) -> None:
        """保持当前关节、只动夹爪到 width(计数)。"""
        joints = self.read_joint_positions()
        self._robot.send_action(np.concatenate([joints, np.asarray([width], dtype=np.float32)]))

    def arms_go_zero(self) -> None:
        self._robot.arms_go_zero()


# ---------------- 观测/动作工具(照抄 Nero 版, 去掉 torch/resize 依赖) ----------------
def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def prepare_openpi_observation(raw_observation: dict, prompt: str) -> dict:
    """★与 Nero 版的关键差异: 不在客户端 resize, 直接发 HWC 640x480 原图 →
    服务端 policy 管线(AlohaInputs._parse_image + ResizeImages=训练同款 resize_with_pad)处理, 像素级对齐训练。"""
    state = _to_numpy(raw_observation["observation.state"]).astype(np.float32).reshape(-1)
    top = np.ascontiguousarray(_to_numpy(raw_observation["observation.images.top"]).astype(np.uint8))
    wrist_key = "observation.images.wrist"
    if wrist_key in raw_observation:
        wrist = np.ascontiguousarray(_to_numpy(raw_observation[wrist_key]).astype(np.uint8))
    else:
        logger.warning("Missing %s; using a zero wrist image.", wrist_key)
        wrist = np.zeros_like(top)
    return {
        "images": {
            "cam_high": top,
            "cam_left_wrist": wrist,
        },
        "state": state,
        "prompt": prompt,
    }


def validate_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.size < ACTION_DIM:
        raise ValueError(f"Expected at least {ACTION_DIM} action dims, got {action.shape}")
    action = action[:ACTION_DIM]
    if not np.isfinite(action).all():
        raise ValueError(f"Action contains NaN/Inf: {action}")
    return action


def validate_action_chunk(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2:
        raise ValueError(f"Expected action chunk [T,D], got {actions.shape}")
    if actions.shape[1] < ACTION_DIM:
        raise ValueError(f"Expected action chunk dim >= {ACTION_DIM}, got {actions.shape}")
    actions = actions[:, :ACTION_DIM]
    if not np.isfinite(actions).all():
        raise ValueError("Action chunk contains NaN/Inf")
    return np.ascontiguousarray(actions)


def clip_action_delta(action: np.ndarray, anchor: np.ndarray, max_delta: float | None) -> np.ndarray:
    if max_delta is None or max_delta <= 0:
        return action
    anchor = np.asarray(anchor, dtype=np.float32).reshape(-1)[:ACTION_DIM]
    return np.clip(action, anchor - max_delta, anchor + max_delta).astype(np.float32)


async def request_action_chunk(ws_interface: WebSocketInterface, obs: dict) -> np.ndarray:
    actions = await ws_interface.send_observation(obs)
    if actions is None:
        raise RuntimeError("Model service returned no action.")
    return validate_action_chunk(actions)


# ---------------- 参数 ----------------
def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG_PATH)
    config_args, remaining = bootstrap.parse_known_args()
    config = load_simple_yaml(config_args.config)

    parser = argparse.ArgumentParser(description="Async Piper control for OpenPI websocket inference.", parents=[bootstrap])
    parser.add_argument("--host", default=_arg_default(config, "host", "localhost"))
    parser.add_argument("--port", type=int, default=_arg_default(config, "port", 8765))
    parser.add_argument("--prompt", default=_arg_default(config, "prompt", DEFAULT_PROMPT))
    parser.add_argument("--fps", type=float, default=_arg_default(config, "fps", 20.0))
    parser.add_argument("--inference-check-hz", type=float, default=_arg_default(config, "inference_check_hz", 20.0))
    parser.add_argument("--trigger-remaining-steps", type=int, default=_arg_default(config, "trigger_remaining_steps", 12))
    parser.add_argument("--action-prefix-steps", type=int,
                        default=_arg_default(config, "action_prefix_steps", DEFAULT_ACTION_PREFIX_STEPS))
    parser.add_argument("--num-chunks", type=int, default=_arg_default(config, "num_chunks", None))
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=_arg_default(config, "dry_run", True))
    parser.add_argument("--max-action-delta", type=float, default=_arg_default(config, "max_action_delta", None))
    parser.add_argument("--start-prompt", action=argparse.BooleanOptionalAction,
                        default=_arg_default(config, "start_prompt", True))
    # 机器人/相机
    parser.add_argument("--vlapipe-dir", default=_arg_default(config, "vlapipe_dir", "/home/pegasus/vla_std/roban_robot/vlapipe"))
    parser.add_argument("--can-name", default=_arg_default(config, "can_name", "can0"))
    parser.add_argument("--top-camera-serial", default=_arg_default(config, "top_camera_serial", None))
    parser.add_argument("--wrist-camera-serial", default=_arg_default(config, "wrist_camera_serial", None))
    # 归位
    parser.add_argument("--auto-home-on-start", action=argparse.BooleanOptionalAction,
                        default=_arg_default(config, "auto_home_on_start", True))
    parser.add_argument("--home-joint-positions", default=_arg_default(config, "home_joint_positions", DEFAULT_HOME_ACTION[:ARM_JOINT_DIM]))
    parser.add_argument("--home-gripper", type=float, default=_arg_default(config, "home_gripper", 0.0))
    parser.add_argument("--reset-open-gripper", type=float, default=_arg_default(config, "reset_open_gripper", 72000.0))
    parser.add_argument("--gripper-min", type=float, default=_arg_default(config, "gripper_min", 0.0))
    parser.add_argument("--gripper-max", type=float, default=_arg_default(config, "gripper_max", 99000.0))
    parser.add_argument("--home-duration-sec", type=float, default=_arg_default(config, "home_duration_sec", 3.0))
    parser.add_argument("--home-state-wait-timeout-sec", type=float, default=_arg_default(config, "home_state_wait_timeout_sec", 5.0))
    parser.add_argument("--home-state-wait-interval-sec", type=float, default=_arg_default(config, "home_state_wait_interval_sec", 0.05))
    # 调试
    parser.add_argument("--debug-save-first-observation", action=argparse.BooleanOptionalAction,
                        default=_arg_default(config, "debug_save_first_observation", True))
    parser.add_argument("--debug-observation-dir",
                        default=_arg_default(config, "debug_observation_dir", str(THIS_DIR / "debug_observations")))
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=_arg_default(config, "trace", True))
    parser.add_argument("--trace-dir", default=_arg_default(config, "trace_dir", str(pathlib.Path.home() / "vlapipe_trace")))
    args = parser.parse_args(remaining)
    args.config = config_args.config
    if isinstance(args.home_joint_positions, str):
        args.home_joint_positions = [float(v) for v in args.home_joint_positions.strip("[]").split(",")]
    args.home_joint_positions = [float(v) for v in args.home_joint_positions]
    return args


# ---------------- 主进程(结构逐行对齐 Nero 版 AsyncNeroControlProcess) ----------------
class AsyncPiperControlProcess:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.robot = PiperRobotAdapter(
            vlapipe_dir=args.vlapipe_dir,
            can_name=args.can_name,
            top_camera_serial=args.top_camera_serial,
            wrist_camera_serial=args.wrist_camera_serial,
        )
        self.robot_connected = False
        self.ws_interface = WebSocketInterface(host=args.host, port=args.port)
        self.lock = threading.Lock()
        self.active: TimedTrajectory | None = None
        self.version = 0
        self.inference_count = 0
        self.previous_command: np.ndarray | None = None
        self.inference_inflight = False
        self.reset_generation = 0
        self.last_prefix_request_steps: int | None = None
        self.robot_command_lock = threading.Lock()
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.keyboard_thread: threading.Thread | None = None
        self._last_model_connection_warning_t = 0.0
        self._saved_debug_observation = False
        # 轻量 trace(观测性): frames=[t, act7限幅前, cmd7下发, version, step_i]; events=换块/重置
        self._trace_t0 = time.perf_counter()
        self._trace_frames: list = []
        self._trace_events: list = []
        # Only commands that successfully reached robot.send_action() are put
        # here. Inference outputs, dry-run actions and reset-discarded actions
        # are intentionally excluded.
        self._sent_action_frames: list = []
        self._record_sent_actions = True

    @property
    def action_dt(self) -> float:
        if self.args.fps <= 0:
            raise ValueError("--fps must be positive.")
        return 1.0 / float(self.args.fps)

    # ---- 键盘: r=平滑归零, q=退出 ----
    def start_keyboard_listener(self) -> None:
        try:
            if not (sys.stdin and os.isatty(sys.stdin.fileno())):
                logger.info("stdin is not a tty -> keyboard reset disabled")
                return
        except Exception as exc:
            logger.warning("Could not inspect stdin; keyboard reset disabled: %s", exc)
            return
        self.keyboard_thread = threading.Thread(target=self._keyboard_listener, daemon=True)
        self.keyboard_thread.start()

    def _keyboard_listener(self) -> None:
        fd = sys.stdin.fileno()
        try:
            old_settings = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception as exc:
            logger.error("Keyboard listener init failed: %s", exc)
            return
        try:
            while not self.stop_event.is_set():
                rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not rlist:
                    continue
                ch = sys.stdin.read(1)
                if ch == "q":
                    logger.info("Pressed 'q': stopping async control.")
                    self.stop_event.set()
                    break
                if ch != "r":
                    continue
                if self.pause_event.is_set():
                    logger.info("Pressed 'r' while reset is already running; ignored.")
                    continue
                reset_request_t = time.perf_counter()
                with self.lock:
                    self._record_sent_actions = False
                logger.info("Actual-action recording stopped at first 'r'.")
                logger.info("Pressed 'r': pause, open gripper, and smoothly return Piper to home(zero).")
                try:
                    self._smooth_home(reset_request_t=reset_request_t)
                    logger.info("Piper returned to home; resume inference.")
                except Exception as exc:
                    logger.error("Return-to-home failed: %s", exc)
        except Exception as exc:
            logger.error("Keyboard listener failed: %s", exc)
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except Exception:
                pass

    def _clear_runtime_for_reset(self) -> int:
        self.pause_event.set()
        with self.lock:
            self.reset_generation += 1
            cleared_shape = None if self.active is None else self.active.actions.shape
            self.active = None
            self.previous_command = None
            self.inference_inflight = False
            self.last_prefix_request_steps = None
            generation = self.reset_generation
            if self.args.trace:
                self._trace_events.append({"t": round(time.perf_counter() - self._trace_t0, 4),
                                           "type": "reset", "generation": generation})
        logger.info("R键响应 已暂停控制/推理并清空动作buffer generation=%s cleared=%s", generation, cleared_shape)
        return generation

    # ---- 发送(带锁; pause 时丢弃) ----
    def _send_robot_action_locked(self, action: np.ndarray) -> float:
        t0 = time.perf_counter()
        with self.robot_command_lock:
            wait_ms = (time.perf_counter() - t0) * 1000.0
            self.robot.send_action(action)
        return wait_ms

    def _send_control_action_locked(self, action: np.ndarray) -> tuple:
        t0 = time.perf_counter()
        with self.robot_command_lock:
            wait_ms = (time.perf_counter() - t0) * 1000.0
            if self.pause_event.is_set():
                return False, wait_ms
            self.robot.send_action(action)
        return True, wait_ms

    def _hold_current_position_and_open_gripper_locked(self, open_width: float) -> np.ndarray:
        with self.robot_command_lock:
            current_joints = self.robot.read_joint_positions()
            hold_action = np.concatenate([current_joints, np.asarray([open_width], dtype=np.float32)])
            if self.args.dry_run:
                logger.info("hold current action=%s [dry-run]", np.round(hold_action, 1))
            else:
                self.robot.send_action(hold_action)
        return current_joints

    def _wait_for_joint_state_ready(self) -> np.ndarray:
        timeout = max(0.0, float(self.args.home_state_wait_timeout_sec))
        interval = max(0.001, float(self.args.home_state_wait_interval_sec))
        start_t = time.perf_counter()
        last_exc: Exception | None = None
        while True:
            try:
                joints = self.robot.read_joint_positions()
                if np.isfinite(joints).all():
                    return joints
                last_exc = ValueError("joint state contains NaN/Inf")
            except Exception as exc:
                last_exc = exc
            if time.perf_counter() - start_t >= timeout:
                raise TimeoutError(f"Piper joint state not ready after {timeout:.2f}s: {last_exc}") from last_exc
            time.sleep(interval)

    def _send_home_action(self, action: np.ndarray) -> None:
        action = validate_action(action)
        if self.args.dry_run:
            logger.info("home action=%s [dry-run]", np.round(action, 1))
            return
        self._send_robot_action_locked(action)

    def _smooth_home(self, reset_request_t: float | None = None) -> None:
        generation = self._clear_runtime_for_reset()
        try:
            home_joints = np.asarray(self.args.home_joint_positions, dtype=np.float32).reshape(-1)
            if home_joints.size != ARM_JOINT_DIM:
                raise ValueError(f"home_joint_positions must have {ARM_JOINT_DIM} values")
            home_gripper = float(np.clip(self.args.home_gripper, self.args.gripper_min, self.args.gripper_max))
            open_width = float(np.clip(self.args.reset_open_gripper, self.args.gripper_min, self.args.gripper_max))

            current_joints = self._hold_current_position_and_open_gripper_locked(open_width)

            duration = max(0.0, float(self.args.home_duration_sec))
            steps = max(2, int(math.ceil(duration / self.action_dt)) + 1)
            logger.info("Smooth home generation=%s steps=%s duration=%.2fs open=%.0f final_gripper=%.0f",
                        generation, steps, duration, open_width, home_gripper)
            start_t = time.perf_counter()
            for i in range(steps):
                t = i / float(steps - 1)
                alpha = 3.0 * t ** 2 - 2.0 * t ** 3
                joints = ((1.0 - alpha) * current_joints + alpha * home_joints).astype(np.float32)
                gripper = float((1.0 - alpha) * open_width + alpha * home_gripper)
                self._send_home_action(np.concatenate([joints, np.asarray([gripper], dtype=np.float32)]))
                next_t = start_t + (i + 1) * self.action_dt
                if i + 1 < steps:
                    time.sleep(max(0.0, next_t - time.perf_counter()))

            final_action = np.concatenate([home_joints, np.asarray([home_gripper], dtype=np.float32)])
            self._send_home_action(final_action)
            with self.lock:
                if self.reset_generation == generation:
                    self.previous_command = final_action
        finally:
            self.pause_event.clear()

    # ---- 首帧观测落盘(便于核对与训练视角一致) ----
    def _save_ppm(self, path: pathlib.Path, image: np.ndarray) -> None:
        image = np.asarray(image, dtype=np.uint8)
        if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
            image = np.transpose(image[:3], (1, 2, 0))
        height, width = image.shape[:2]
        with path.open("wb") as f:
            f.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
            f.write(np.ascontiguousarray(image).tobytes())

    def _maybe_save_debug_observation(self, obs: dict) -> None:
        if self._saved_debug_observation or not self.args.debug_save_first_observation:
            return
        out_dir = pathlib.Path(self.args.debug_observation_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for name, image in obs["images"].items():
            self._save_ppm(out_dir / f"{stamp}_{name}.ppm", np.asarray(image))
        np.save(out_dir / f"{stamp}_state.npy", np.asarray(obs["state"], dtype=np.float32))
        self._saved_debug_observation = True
        logger.info("观测检查 已保存首帧图像/state到 %s", out_dir)

    # ---- 前缀估计(照抄: ceil(上次请求耗时*fps)+1, clip [1, max]) ----
    def _estimate_prefix_steps(self) -> int:
        max_prefix_steps = max(0, int(self.args.action_prefix_steps))
        if max_prefix_steps <= 0:
            return 0
        with self.lock:
            request_steps = self.last_prefix_request_steps
        if request_steps is None:
            return max_prefix_steps
        return int(np.clip(request_steps, 1, max_prefix_steps))

    def _record_prefix_request_latency(self, elapsed_s: float) -> int:
        max_prefix_steps = max(1, int(self.args.action_prefix_steps))
        request_steps = int(np.clip(math.ceil(max(0.0, elapsed_s) * float(self.args.fps)) + 1, 1, max_prefix_steps))
        with self.lock:
            self.last_prefix_request_steps = request_steps
        return request_steps

    def _build_action_prefix_fields(self, now: float) -> tuple:
        fields: dict = {}
        prefix_steps = self._estimate_prefix_steps()
        if prefix_steps <= 0:
            return fields, None
        with self.lock:
            active = self.active
            context = active.prefix_context_from(now, prefix_steps) if active is not None else None
        if context is None:
            return fields, None
        fields["action_prefix"] = context.actions.astype(np.float32)
        return fields, context

    def _needs_inference(self, now: float) -> bool:
        with self.lock:
            if self.inference_inflight:
                return False
            if self.args.num_chunks is not None and self.inference_count >= self.args.num_chunks:
                return False
            if self.active is None:
                return True
            return self.active.remaining_steps(now) <= int(self.args.trigger_remaining_steps)

    def _install_actions(self, actions: np.ndarray, now: float, prefix_context: PrefixContext | None,
                         request_generation: int | None = None,
                         no_prefix_start_time: float | None = None) -> bool:
        actions = validate_action_chunk(actions)
        if prefix_context is not None:
            new_start_time = prefix_context.start_time
            alignment_mode = "action_prefix"
        elif no_prefix_start_time is not None:
            # No-RTC async refresh: the returned trajectory belongs to the
            # request-time observation. Keeping that time origin makes
            # TimedTrajectory.progress_index() skip the actions that elapsed
            # while inference was in flight.
            new_start_time = no_prefix_start_time
            alignment_mode = "no_prefix_latency"
        else:
            # First inference has no active trajectory executing in parallel,
            # so its first action must not be skipped.
            new_start_time = now
            alignment_mode = "first_chunk"
        with self.lock:
            if request_generation is not None and request_generation != self.reset_generation:
                logger.info("Discarding stale inference result generation=%s current=%s",
                            request_generation, self.reset_generation)
                return False
            self.version += 1
            self.active = TimedTrajectory(actions=actions, start_time=new_start_time, dt=self.action_dt, version=self.version)
            self.inference_count += 1
            if self.previous_command is None:
                self.previous_command = actions[0]
            remaining = self.active.remaining_steps(now)
            exec_index = self.active.progress_index(now)
            if self.args.trace:
                prev_cmd = self.previous_command
                seam = 0.0 if prev_cmd is None else float(
                    np.max(np.abs(actions[exec_index, :ARM_JOINT_DIM] - prev_cmd[:ARM_JOINT_DIM])))
                self._trace_events.append({
                    "t": round(now - self._trace_t0, 4), "type": "install", "version": self.version,
                    "exec_index": exec_index, "remaining": remaining, "seam_jump": round(seam, 2),
                    "alignment": alignment_mode,
                    "prefix": None if prefix_context is None else
                    [prefix_context.start_index, prefix_context.end_index, prefix_context.steps],
                })
        logger.info("Installed trajectory version=%s actions=%s exec_index=%s remaining=%s alignment=%s prefix=%s",
                    self.version, actions.shape, exec_index, remaining, alignment_mode,
                    None if prefix_context is None else f"{prefix_context.start_index}:{prefix_context.end_index}/{prefix_context.steps}")
        return True

    async def inference_loop(self) -> None:
        period = 1.0 / max(float(self.args.inference_check_hz), 1e-6)
        while not self.stop_event.is_set():
            if self.pause_event.is_set():
                await asyncio.sleep(0.05)
                continue
            now = time.perf_counter()
            if not self._needs_inference(now):
                await asyncio.sleep(period)
                continue
            with self.lock:
                self.inference_inflight = True
                request_generation = self.reset_generation
            try:
                raw_observation = await asyncio.to_thread(self.robot.capture_observation)
                if self.pause_event.is_set() or request_generation != self.reset_generation:
                    continue
                obs = prepare_openpi_observation(raw_observation, self.args.prompt)
                self._maybe_save_debug_observation(obs)
                prefix_request_start = time.perf_counter()
                with self.lock:
                    had_active_at_request = self.active is not None
                prefix_fields, prefix_context = self._build_action_prefix_fields(prefix_request_start)
                obs.update(prefix_fields)
                if self.pause_event.is_set() or request_generation != self.reset_generation:
                    continue
                start = time.perf_counter()
                actions = await request_action_chunk(self.ws_interface, obs)
                latency = time.perf_counter() - start
                if self.pause_event.is_set() or request_generation != self.reset_generation:
                    continue
                no_prefix_start_time = (
                    prefix_request_start
                    if prefix_context is None and had_active_at_request
                    else None
                )
                install_time = time.perf_counter()
                request_elapsed = install_time - prefix_request_start
                installed = self._install_actions(
                    actions,
                    install_time,
                    prefix_context,
                    request_generation,
                    no_prefix_start_time,
                )
                if installed and prefix_context is not None:
                    self._record_prefix_request_latency(request_elapsed)
                if installed:
                    next_prefix = self._estimate_prefix_steps()
                    if self.args.trace:
                        self._trace_events.append({"t": round(time.perf_counter() - self._trace_t0, 4),
                                                   "type": "latency", "latency_s": round(latency, 4),
                                                   "request_elapsed_s": round(request_elapsed, 4),
                                                   "next_prefix": next_prefix})
                    logger.info("Async inference latency=%.3fs request_elapsed=%.3fs next_prefix=%s actions=%s",
                                latency, request_elapsed, next_prefix, actions.shape)
            except ConnectionRefusedError as exc:
                now = time.perf_counter()
                if now - self._last_model_connection_warning_t >= 5.0:
                    logger.warning("Model websocket not available at %s: %s. Start piper_model_inference_process.py first.",
                                   self.ws_interface.uri, exc)
                    self._last_model_connection_warning_t = now
                await asyncio.sleep(1.0)
            except Exception as exc:
                logger.exception("Async inference failed: %s", exc)
                await asyncio.sleep(0.5)
            finally:
                with self.lock:
                    if request_generation == self.reset_generation:
                        self.inference_inflight = False

    def _sample_action(self, now: float):
        with self.lock:
            active = self.active
        if active is None:
            return None, None, None, None
        action = active.sample(now)
        if action is None:
            return None, active.version, None, len(active.actions)
        return action, active.version, active.progress_index(now), len(active.actions)

    async def control_loop(self) -> None:
        while not self.stop_event.is_set():
            loop_start_t = time.perf_counter()
            if self.pause_event.is_set():
                await asyncio.sleep(0.05)
                continue
            action, version, step_i, total_steps = self._sample_action(loop_start_t)
            if action is None:
                await asyncio.sleep(min(self.action_dt, 0.05))
                continue
            action = validate_action(action)
            pre_clip = action
            anchor = self.previous_command if self.previous_command is not None else action
            action = clip_action_delta(action, anchor, self.args.max_action_delta)
            if self.args.trace:
                self._trace_frames.append([round(loop_start_t - self._trace_t0, 4),
                                           [round(float(v), 3) for v in pre_clip],
                                           [round(float(v), 3) for v in action],
                                           version, step_i])
            logger.info("version=%s step=%s/%s%s", version,
                        None if step_i is None else step_i + 1, total_steps,
                        " [dry-run]" if self.args.dry_run else "")
            if not self.args.dry_run:
                sent, wait_ms = await asyncio.to_thread(self._send_control_action_locked, action)
                if not sent:
                    logger.info("Skipped stale control action after reset pause. wait_ms=%.2f", wait_ms)
                    continue
                if self.args.trace:
                    with self.lock:
                        if self._record_sent_actions:
                            self._sent_action_frames.append([float(v) for v in action])
            self.previous_command = action
            if self.args.num_chunks is not None:
                with self.lock:
                    no_more = self.inference_count >= self.args.num_chunks and not self.inference_inflight
                    active = self.active
                if no_more and active is not None and active.remaining_steps(loop_start_t) <= 0:
                    logger.info("Reached --num-chunks=%s and chunk ended; stopping.", self.args.num_chunks)
                    self.stop_event.set()
            elapsed = time.perf_counter() - loop_start_t
            await asyncio.sleep(max(0.0, self.action_dt - elapsed))

    async def run_async(self) -> None:
        inference_task = asyncio.create_task(self.inference_loop())
        control_task = asyncio.create_task(self.control_loop())
        try:
            await asyncio.gather(inference_task, control_task)
        finally:
            self.stop_event.set()
            for task in (inference_task, control_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(inference_task, control_task, return_exceptions=True)

    def run(self) -> None:
        try:
            if self.args.num_chunks is not None and self.args.num_chunks <= 0:
                raise ValueError("--num-chunks must be positive when provided.")
            if int(self.args.action_prefix_steps) < 0:
                raise ValueError("--action-prefix-steps must be >= 0")
            if len(self.args.home_joint_positions) != ARM_JOINT_DIM:
                raise ValueError(f"--home-joint-positions must contain {ARM_JOINT_DIM} values")
            logger.info("Connecting Piper. Action layout: 7D = 6 arm joints + 1 gripper (raw 0.001°/counts).")
            self.robot.connect()
            self.robot_connected = True
            if self.args.auto_home_on_start:
                self._wait_for_joint_state_ready()
                self._smooth_home()
                logger.info("Auto home on start completed.")
            if self.args.start_prompt:
                input("Robot connected. Press Enter to start async inference...")
            self.start_keyboard_listener()
            asyncio.run(self.run_async())
        except KeyboardInterrupt:
            logger.warning("Interrupted by user.")
        finally:
            self.stop_event.set()
            self._write_trace()
            if self.robot_connected or getattr(self.robot, "is_connected", False):
                logger.info("Disconnecting Piper.")
                self.robot.disconnect()
                self.robot_connected = False

    def _write_trace(self) -> None:
        if not self.args.trace or (not self._trace_frames and not self._sent_action_frames):
            return
        try:
            out_dir = pathlib.Path(self.args.trace_dir).expanduser()
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime('%Y%m%d_%H%M%S')
            path = out_dir / f"trace_openpi_async_{stamp}.json"
            meta = {
                "ptype": "openpi_pi05", "mode": "async_prefix", "fps": float(self.args.fps),
                "trigger_remaining_steps": int(self.args.trigger_remaining_steps),
                "action_prefix_steps": int(self.args.action_prefix_steps),
                "max_action_delta": self.args.max_action_delta, "dry_run": bool(self.args.dry_run),
                "prompt": self.args.prompt, "config": str(self.args.config),
                "checkpoint_dir": load_simple_yaml(self.args.config).get("checkpoint_dir"),
                "frames": len(self._trace_frames), "inferences": self.inference_count,
                "cols": ["t", "act7", "cmd7", "version", "step_i"],
            }
            path.write_text(json.dumps({"meta": meta, "frames": self._trace_frames, "events": self._trace_events}))
            logger.info("Trace 已落盘 %s (frames=%s events=%s)", path, len(self._trace_frames), len(self._trace_events))

            if self._sent_action_frames:
                csv_path = out_dir / f"sent_actions_{stamp}.csv"
                with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
                    writer = csv.writer(csv_file)
                    names = [f"joint_{i}" for i in range(1, ARM_JOINT_DIM + 1)] + ["gripper"]
                    writer.writerow(names)
                    for values in self._sent_action_frames:
                        writer.writerow(f"{value:.9g}" for value in values)
                logger.info("实际下发动作CSV已落盘 %s (commands=%s)", csv_path, len(self._sent_action_frames))
        except Exception as exc:
            logger.error("Trace 落盘失败: %s", exc)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()
    AsyncPiperControlProcess(args).run()


if __name__ == "__main__":
    main()
