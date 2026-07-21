#!/usr/bin/env python3
"""Real Nero pure-position control process for OpenPI websocket inference.

Compared with roban/infer/yzy_ros_control_process.py, this version keeps the
same online-control shape but replaces ROS topics with a pyAgxArm Nero adapter:

    robot.capture_observation() -> websocket policy inference -> robot.send_action()

Runtime behavior:
- images are resized with padding to 224x224 before being sent to the model service;
- actions are kept in an action_buffer and refreshed every --lookahead steps;
- pressing "r" pauses action sending, clears the buffer, moves Nero to zero/home,
  then resumes inference.

Action layout is always 8D: 7 Nero arm joints + 1 AGX gripper width.
"""

from __future__ import annotations

import argparse
import asyncio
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
import ast
from typing import Any

import numpy as np
import torch


THIS_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = THIS_DIR / "sync_inference_config.yml"


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return ""
    if value.startswith("[") and value.endswith("]"):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid inline list value: {value!r}") from exc
    if value.startswith(("'", '"')) and value.endswith(("'", '"')):
        return value[1:-1]
    lowered = value.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "none"}:
        return None
    try:
        if any(ch in value for ch in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def load_simple_yaml(path: pathlib.Path) -> dict[str, Any]:
    """Load a small flat YAML file without adding a runtime dependency."""
    if not path.exists():
        return {}
    config: dict[str, Any] = {}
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


def _arg_default(config: dict[str, Any], name: str, fallback: Any) -> Any:
    return config.get(name.replace("-", "_"), fallback)


def _config_path_from_argv() -> pathlib.Path:
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--config" and i + 2 <= len(sys.argv[1:]):
            return pathlib.Path(sys.argv[i + 2])
        if arg.startswith("--config="):
            return pathlib.Path(arg.split("=", 1)[1])
    return DEFAULT_CONFIG_PATH


def _openpi_root_from_config(path: pathlib.Path) -> pathlib.Path:
    config = load_simple_yaml(path)
    default_root = "/mnt/data/yuzhenyang/pi0_adapt_cobot_magic/roban/model/openpi_action_prefix"
    return pathlib.Path(os.environ.get("OPENPI_ROOT", str(_arg_default(config, "openpi_root", default_root))))


OPENPI_ROOT = pathlib.Path(
    _openpi_root_from_config(_config_path_from_argv())
)
for import_root in (OPENPI_ROOT / "src", OPENPI_ROOT / "packages" / "openpi-client" / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config
from openpi_client import image_tools

from yzy_websocket_interface import WebSocketInterface


ACTION_DIM = 8
ARM_JOINT_DIM = 7
IMAGE_SIZE = 224
DEFAULT_HOME_ACTION = [
    -1.2950292,
    -1.5950526,
    -1.5766486,
    2.1473236,
    -0.023338636,
    -0.029063459,
    0.59505463,
    0.00090728619,
]
logger = logging.getLogger("NeroSyncControl")


def _parse_float_list(value: Any, name: str, expected_len: int) -> list[float]:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    values = [float(item) for item in value]
    if len(values) != expected_len:
        raise ValueError(f"{name} must have {expected_len} values, got {len(values)}")
    return values


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG_PATH)
    config_args, remaining = bootstrap.parse_known_args()
    config = load_simple_yaml(config_args.config)

    parser = argparse.ArgumentParser(
        description="Run sync OpenPI roban_bowl_nero policy on a real Nero robot.",
        parents=[bootstrap],
    )
    parser.add_argument("--host", default=_arg_default(config, "host", "localhost"))
    parser.add_argument("--port", type=int, default=_arg_default(config, "port", 8765))
    parser.add_argument(
        "--prompt",
        default=_arg_default(config, "prompt", "Put the bowls and plates on the table onto the shelf."),
    )
    parser.add_argument("--fps", type=float, default=_arg_default(config, "fps", 30.0), help="Action send frequency.")
    parser.add_argument(
        "--num-chunks",
        type=int,
        default=_arg_default(config, "num_chunks", None),
        help="Optional inference chunk limit. Default: run forever.",
    )
    parser.add_argument(
        "--lookahead",
        type=int,
        default=_arg_default(config, "lookahead", 10),
        help="Refresh policy action chunk every N executed steps, like roban/infer.",
    )
    parser.add_argument(
        "--execute-steps-per-infer",
        type=int,
        default=_arg_default(config, "execute_steps_per_infer", None),
        help="Deprecated alias for --lookahead. If set, overrides --lookahead.",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "dry_run", False),
        help="Infer and print actions without sending to robot.",
    )
    parser.add_argument(
        "--max-action-delta",
        type=float,
        default=_arg_default(config, "max_action_delta", None),
        help="Optional per-step clipping around current/previous command. Disabled by default.",
    )
    parser.add_argument(
        "--nero-can-channel",
        default=_arg_default(config, "nero_can_channel", "can0"),
        help="CAN channel used by pyAgxArm Nero driver.",
    )
    parser.add_argument(
        "--nero-motion-api",
        choices=("move_j", "move_js"),
        default=_arg_default(config, "nero_motion_api", "move_j"),
        help="pyAgxArm Nero API used to send 7 joint targets.",
    )
    parser.add_argument(
        "--nero-enable-timeout",
        type=float,
        default=_arg_default(config, "nero_enable_timeout", 5.0),
        help="Seconds to wait for Nero enable() during startup.",
    )
    parser.add_argument(
        "--nero-speed-percent",
        type=int,
        default=_arg_default(config, "nero_speed_percent", 100),
        help="Nero speed percentage for move_j pure position control.",
    )
    parser.add_argument(
        "--camera-enabled",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "camera_enabled", True),
        help="Connect RealSense top/wrist cameras for OpenPI observations.",
    )
    parser.add_argument("--top-camera-serial", type=str, default=_arg_default(config, "top_camera_serial", "213622075943"))
    parser.add_argument("--wrist-camera-serial", type=str, default=_arg_default(config, "wrist_camera_serial", "213622078726"))
    parser.add_argument("--camera-fps", type=int, default=_arg_default(config, "camera_fps", 30))
    parser.add_argument("--camera-width", type=int, default=_arg_default(config, "camera_width", 640))
    parser.add_argument("--camera-height", type=int, default=_arg_default(config, "camera_height", 480))
    parser.add_argument(
        "--gripper-enabled",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "gripper_enabled", True),
        help="Initialize and control the AGX gripper with action dim 8.",
    )
    parser.add_argument(
        "--gripper-min-width",
        type=float,
        default=_arg_default(config, "gripper_min_width", 0.0),
        help="Minimum AGX gripper width in meters.",
    )
    parser.add_argument(
        "--gripper-max-width",
        type=float,
        default=_arg_default(config, "gripper_max_width", 0.10),
        help="Maximum AGX gripper width in meters.",
    )
    parser.add_argument(
        "--gripper-force",
        type=float,
        default=_arg_default(config, "gripper_force", 2.0),
        help="AGX gripper target force in newtons.",
    )
    parser.add_argument(
        "--gripper-command-threshold",
        type=float,
        default=_arg_default(config, "gripper_command_threshold", 0.001),
        help="Only send a gripper command when target width changes by at least this many meters.",
    )
    parser.add_argument(
        "--home-joint-positions",
        type=lambda value: _parse_float_list(value, "home_joint_positions", ARM_JOINT_DIM),
        default=_parse_float_list(
            _arg_default(config, "home_joint_positions", DEFAULT_HOME_ACTION[:ARM_JOINT_DIM]),
            "home_joint_positions",
            ARM_JOINT_DIM,
        ),
        help="7D Nero joint target used by startup auto-home and keyboard reset.",
    )
    parser.add_argument(
        "--home-gripper-width",
        type=float,
        default=_arg_default(config, "home_gripper_width", DEFAULT_HOME_ACTION[ARM_JOINT_DIM]),
        help="AGX gripper width used in the final home action.",
    )
    parser.add_argument(
        "--reset-open-gripper-width",
        type=float,
        default=_arg_default(config, "reset_open_gripper_width", None),
        help="Open gripper to this width before homing. Default/null uses --gripper-max-width.",
    )
    parser.add_argument(
        "--home-duration-sec",
        type=float,
        default=_arg_default(config, "home_duration_sec", 3.0),
        help="Duration in seconds for smooth home interpolation.",
    )
    parser.add_argument(
        "--auto-home-on-start",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "auto_home_on_start", True),
        help="Smoothly return to configured home right after robot connection and before Enter prompt.",
    )
    parser.add_argument(
        "--home-state-wait-timeout-sec",
        type=float,
        default=_arg_default(config, "home_state_wait_timeout_sec", 5.0),
        help="Seconds to wait for Nero joint feedback before startup auto-home.",
    )
    parser.add_argument(
        "--home-state-wait-interval-sec",
        type=float,
        default=_arg_default(config, "home_state_wait_interval_sec", 0.05),
        help="Polling interval while waiting for Nero joint feedback before startup auto-home.",
    )
    parser.add_argument(
        "--start-prompt",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "start_prompt", True),
        help="Wait for Enter after connecting the robot before starting inference.",
    )
    parser.add_argument(
        "--debug-save-first-observation",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "debug_save_first_observation", False),
        help="Save the first prepared OpenPI observation images/state for camera alignment checks.",
    )
    parser.add_argument(
        "--debug-observation-dir",
        type=pathlib.Path,
        default=pathlib.Path(_arg_default(config, "debug_observation_dir", str(THIS_DIR / "debug_observations"))),
        help="Directory for --debug-save-first-observation outputs.",
    )
    args = parser.parse_args(remaining)
    args.config = config_args.config
    return args


class RealSenseColorCamera:
    def __init__(self, serial_number: str | int, width: int = 640, height: int = 480, fps: int = 30):
        self.serial_number = str(serial_number)
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None

    def connect(self) -> None:
        import pyrealsense2 as rs

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(self.serial_number)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        pipeline.start(config)
        self.pipeline = pipeline

    def read(self) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError(f"RealSense camera {self.serial_number} is not connected")
        frames = self.pipeline.wait_for_frames(timeout_ms=5000)
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError(f"RealSense camera {self.serial_number} returned no color frame")
        return np.ascontiguousarray(np.asarray(color_frame.get_data()))

    def async_read(self) -> np.ndarray:
        return self.read()

    def disconnect(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None


class NeroRobotAdapter:
    """Small sync-runtime robot API on top of pyAgxArm Nero pure position control."""

    def __init__(
        self,
        can_channel: str = "can0",
        motion_api: str = "move_j",
        enable_timeout: float = 5.0,
        speed_percent: int = 100,
        camera_enabled: bool = True,
        top_camera_serial: str | int = 213622075943,
        wrist_camera_serial: str | int = 213622078726,
        camera_fps: int = 30,
        camera_width: int = 640,
        camera_height: int = 480,
        gripper_enabled: bool = True,
        gripper_min_width: float = 0.0,
        gripper_max_width: float = 0.10,
        gripper_force: float = 2.0,
        gripper_command_threshold: float = 0.001,
    ):
        cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112, channel=can_channel)
        self.arm = AgxArmFactory.create_arm(cfg)
        self.gripper = self.arm.init_effector(self.arm.OPTIONS.EFFECTOR.AGX_GRIPPER) if gripper_enabled else None
        self.motion_api = motion_api
        self.enable_timeout = max(0.0, float(enable_timeout))
        self.speed_percent = int(np.clip(speed_percent, 0, 100))
        self.gripper_min_width = float(gripper_min_width)
        self.gripper_max_width = float(gripper_max_width)
        if self.gripper_max_width < self.gripper_min_width:
            raise ValueError("gripper_max_width must be >= gripper_min_width")
        self.gripper_force = float(np.clip(gripper_force, 0.0, 3.0))
        self.gripper_command_threshold = max(0.0, float(gripper_command_threshold))
        self.camera_enabled = bool(camera_enabled)
        self.cameras: dict[str, RealSenseColorCamera] = {}
        if self.camera_enabled:
            self.cameras = {
                "top": RealSenseColorCamera(top_camera_serial, camera_width, camera_height, camera_fps),
                "wrist": RealSenseColorCamera(wrist_camera_serial, camera_width, camera_height, camera_fps),
            }
        self.is_connected = False
        self.last_gripper = 0.0
        self.last_gripper_command: float | None = None
        self._warned_missing_cameras = False

    def connect(self) -> None:
        self.arm.connect()
        self.is_connected = True
        self._enable_arm()
        if hasattr(self.arm, "set_speed_percent"):
            self.arm.set_speed_percent(self.speed_percent)
        if self.gripper is not None:
            logger.info("AGX gripper initialized ok=%s fps=%.2f", self.gripper.is_ok(), self.gripper.get_fps())
        for name, camera in self.cameras.items():
            camera.connect()
            logger.info("Connected RealSense camera %s serial=%s", name, camera.serial_number)

    def disconnect(self) -> None:
        for name, camera in self.cameras.items():
            try:
                camera.disconnect()
            except Exception as exc:
                logger.warning("Failed to disconnect camera %s: %s", name, exc)
        self.arm.disconnect()
        self.is_connected = False

    def _enable_arm(self) -> None:
        start_t = time.monotonic()
        while True:
            if self.arm.enable():
                return
            if time.monotonic() - start_t > self.enable_timeout:
                raise TimeoutError(f"Nero enable() timed out after {self.enable_timeout:.1f}s")
            time.sleep(0.01)

    @staticmethod
    def _message_payload(message: Any, name: str) -> Any:
        if message is None:
            raise RuntimeError(f"Nero {name} returned no feedback")
        return getattr(message, "msg", message)

    def read_joint_positions(self) -> np.ndarray:
        joint_msg = self.arm.get_joint_angles()
        joints = np.asarray(self._message_payload(joint_msg, "get_joint_angles()"), dtype=np.float32).reshape(-1)
        if joints.size != ARM_JOINT_DIM:
            raise ValueError(f"Expected {ARM_JOINT_DIM} Nero joint angles, got {joints.shape}")
        return joints

    def _read_image(self, name: str) -> np.ndarray | None:
        camera = self.cameras.get(name)
        if camera is None:
            return None
        return camera.async_read()

    def capture_observation(self) -> dict[str, Any]:
        joints = self.read_joint_positions()

        state = np.zeros(ACTION_DIM, dtype=np.float32)
        state[:ARM_JOINT_DIM] = joints
        state[ARM_JOINT_DIM] = self.last_gripper

        top = self._read_image("top")
        wrist = self._read_image("wrist")
        if top is None:
            if not self._warned_missing_cameras:
                logger.warning("No top camera frame available; using zero images")
                self._warned_missing_cameras = True
            top = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        if wrist is None:
            wrist = np.zeros_like(top)

        return {
            "observation.images.top": top,
            "observation.images.wrist": wrist,
            "observation.state": state,
        }

    def send_action(self, action: Any) -> None:
        action = validate_action(action)
        joints = action[:ARM_JOINT_DIM].astype(float).tolist()
        gripper_width = self._action_to_gripper_width(float(action[ARM_JOINT_DIM]))
        if self.motion_api == "move_js":
            self.arm.move_js(joints)
        else:
            self.arm.move_j(joints)
        self._send_gripper_width(gripper_width)

    def open_gripper(self, width: float | None = None) -> None:
        target = self.gripper_max_width if width is None else float(width)
        self._send_gripper_width(self._action_to_gripper_width(target))

    def _action_to_gripper_width(self, value: float) -> float:
        return float(np.clip(value, self.gripper_min_width, self.gripper_max_width))

    def _send_gripper_width(self, width: float) -> None:
        self.last_gripper = width
        if self.gripper is None:
            return
        if (
            self.last_gripper_command is not None
            and abs(width - self.last_gripper_command) < self.gripper_command_threshold
        ):
            return
        self.gripper.move_gripper_m(value=width, force=self.gripper_force)
        self.last_gripper_command = width

    def arms_go_zero(self) -> None:
        self.arm.move_j([0.0] * ARM_JOINT_DIM)
        self._send_gripper_width(self.gripper_min_width)


def make_nero_robot(args: argparse.Namespace | None = None):
    if args is None:
        return NeroRobotAdapter()
    return NeroRobotAdapter(
        can_channel=args.nero_can_channel,
        motion_api=args.nero_motion_api,
        enable_timeout=args.nero_enable_timeout,
        speed_percent=args.nero_speed_percent,
        camera_enabled=args.camera_enabled,
        top_camera_serial=args.top_camera_serial,
        wrist_camera_serial=args.wrist_camera_serial,
        camera_fps=args.camera_fps,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        gripper_enabled=args.gripper_enabled,
        gripper_min_width=args.gripper_min_width,
        gripper_max_width=args.gripper_max_width,
        gripper_force=args.gripper_force,
        gripper_command_threshold=args.gripper_command_threshold,
    )


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _as_hwc_uint8(image: Any) -> np.ndarray:
    image = _to_numpy(image)
    if image.ndim != 3:
        raise ValueError(f"Expected image shape [H,W,C] or [C,H,W], got {image.shape}")
    if image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
        image = np.transpose(image[:3], (1, 2, 0))
    elif image.shape[-1] == 4:
        image = image[..., :3]

    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255.0 if image.max(initial=0) <= 1.0 else image, 0, 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8, copy=False)
    return np.ascontiguousarray(image)


def resize_with_pad(image: Any, height: int = IMAGE_SIZE, width: int = IMAGE_SIZE) -> np.ndarray:
    """Resize an HWC/CHW image with OpenPI image_tools, returning HWC uint8."""
    image = _as_hwc_uint8(image)
    resized = image_tools.resize_with_pad(image, height, width)
    return np.asarray(resized, dtype=np.uint8)


def to_chw_uint8_224(image: Any) -> np.ndarray:
    image = resize_with_pad(image, IMAGE_SIZE, IMAGE_SIZE)
    return np.ascontiguousarray(np.transpose(image, (2, 0, 1)))


def prepare_openpi_observation(raw_observation: dict[str, Any], prompt: str) -> dict[str, Any]:
    state = _to_numpy(raw_observation["observation.state"]).astype(np.float32).reshape(-1)
    top = to_chw_uint8_224(raw_observation["observation.images.top"])

    wrist_key = "observation.images.wrist"
    if wrist_key in raw_observation:
        wrist = to_chw_uint8_224(raw_observation[wrist_key])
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


def sleep_to_keep_fps(loop_start_t: float, fps: float) -> None:
    if fps <= 0:
        return
    remaining_s = (1.0 / fps) - (time.perf_counter() - loop_start_t)
    if remaining_s > 0:
        time.sleep(remaining_s)


async def request_action_chunk(ws_interface: WebSocketInterface, obs: dict[str, Any]) -> np.ndarray:
    actions = await ws_interface.send_observation(obs)
    if actions is None:
        raise RuntimeError("Model service returned no action.")
    return validate_action_chunk(actions)


class NeroSyncControlProcess:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.robot = make_nero_robot(args)
        self.ws_interface = WebSocketInterface(host=args.host, port=args.port)
        self.action_buffer: list[list[float]] = []
        self.current_step = 0
        self.inference_count = 0
        self.previous_command: np.ndarray | None = None
        self.buffer_lock = threading.Lock()
        self.robot_command_lock = threading.Lock()
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.keyboard_thread: threading.Thread | None = None
        self._saved_debug_observation = False

    @property
    def lookahead(self) -> int:
        value = self.args.execute_steps_per_infer if self.args.execute_steps_per_infer is not None else self.args.lookahead
        if value <= 0:
            raise ValueError("--lookahead / --execute-steps-per-infer must be positive.")
        return int(value)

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

    @property
    def action_dt(self) -> float:
        if self.args.fps <= 0:
            return 0.02
        return 1.0 / float(self.args.fps)

    def _validate_home_config(self) -> None:
        _parse_float_list(self.args.home_joint_positions, "home_joint_positions", ARM_JOINT_DIM)
        if self.args.home_duration_sec < 0:
            raise ValueError("--home-duration-sec must be non-negative.")
        if not self.args.gripper_min_width <= self.args.home_gripper_width <= self.args.gripper_max_width:
            raise ValueError("--home-gripper-width must be within gripper min/max width.")
        if self.args.reset_open_gripper_width is not None and not (
            self.args.gripper_min_width <= self.args.reset_open_gripper_width <= self.args.gripper_max_width
        ):
            raise ValueError("--reset-open-gripper-width must be null or within gripper min/max width.")
        if self.args.home_state_wait_timeout_sec < 0:
            raise ValueError("--home-state-wait-timeout-sec must be non-negative.")
        if self.args.home_state_wait_interval_sec <= 0:
            raise ValueError("--home-state-wait-interval-sec must be positive.")

    def _clear_action_state_for_home(self) -> None:
        with self.buffer_lock:
            self.action_buffer = []
            self.current_step = 0
            self.previous_command = None

    def _smoothstep(self, x: float) -> float:
        x = float(np.clip(x, 0.0, 1.0))
        return x * x * (3.0 - 2.0 * x)

    def _send_home_action(self, action: np.ndarray) -> None:
        action = validate_action(action)
        if self.args.dry_run:
            logger.info("home action=%s [dry-run]", np.array2string(action, precision=4, suppress_small=False))
            return
        self._send_robot_action_locked(action)

    def _send_robot_action_locked(self, action: np.ndarray) -> float:
        lock_wait_start = time.perf_counter()
        with self.robot_command_lock:
            wait_ms = (time.perf_counter() - lock_wait_start) * 1000.0
            self.robot.send_action(torch.as_tensor(action, dtype=torch.float32))
        return wait_ms

    def _send_control_action_locked(self, action: np.ndarray) -> tuple[bool, float]:
        lock_wait_start = time.perf_counter()
        with self.robot_command_lock:
            wait_ms = (time.perf_counter() - lock_wait_start) * 1000.0
            if self.pause_event.is_set():
                return False, wait_ms
            self.robot.send_action(torch.as_tensor(action, dtype=torch.float32))
        return True, wait_ms

    def _open_gripper_locked(self, width: float) -> float:
        lock_wait_start = time.perf_counter()
        with self.robot_command_lock:
            wait_ms = (time.perf_counter() - lock_wait_start) * 1000.0
            self.robot.open_gripper(width)
        return wait_ms

    def _wait_for_joint_state_ready(self) -> np.ndarray:
        timeout = max(0.0, float(self.args.home_state_wait_timeout_sec))
        interval = max(0.001, float(self.args.home_state_wait_interval_sec))
        start_t = time.perf_counter()
        last_exc: Exception | None = None
        while True:
            try:
                joints = np.asarray(self.robot.read_joint_positions(), dtype=np.float32).reshape(ARM_JOINT_DIM)
                if np.isfinite(joints).all():
                    logger.info("Nero joint state ready for home: joints_shape=%s", joints.shape)
                    return joints
                last_exc = ValueError("joint state contains NaN/Inf")
            except Exception as exc:
                last_exc = exc
            if time.perf_counter() - start_t >= timeout:
                raise TimeoutError(f"Nero joint state not ready after {timeout:.2f}s: {last_exc}") from last_exc
            time.sleep(interval)

    def _smooth_home(self, reset_request_t: float | None = None) -> None:
        if self.pause_event.is_set():
            logger.info("Smooth home requested while another home/reset is running; ignored.")
            return

        home_start_t = time.perf_counter()
        self.pause_event.set()
        pause_set_t = time.perf_counter()
        if reset_request_t is not None:
            logger.info("R键响应 r_pressed_to_pause_ms=%.2f", (pause_set_t - reset_request_t) * 1000.0)
        self._clear_action_state_for_home()
        try:
            home_joints = np.asarray(self.args.home_joint_positions, dtype=np.float32).reshape(ARM_JOINT_DIM)
            home_gripper_width = float(
                np.clip(self.args.home_gripper_width, self.args.gripper_min_width, self.args.gripper_max_width)
            )
            reset_open_width = self.args.reset_open_gripper_width
            if reset_open_width is None:
                reset_open_width = self.args.gripper_max_width
            reset_open_width = float(np.clip(reset_open_width, self.args.gripper_min_width, self.args.gripper_max_width))

            logger.info("Opening gripper before smooth home: width=%.6f", reset_open_width)
            wait_current_robot_command_ms = 0.0
            if self.args.dry_run:
                logger.info("open gripper width=%.6f [dry-run]", reset_open_width)
            else:
                wait_current_robot_command_ms = self._open_gripper_locked(reset_open_width)
            logger.info("R键响应 wait_current_robot_command_ms=%.2f", wait_current_robot_command_ms)

            start_joints = np.asarray(self.robot.read_joint_positions(), dtype=np.float32).reshape(ARM_JOINT_DIM)
            duration_sec = max(0.0, float(self.args.home_duration_sec))
            steps = max(2, int(math.ceil(duration_sec / self.action_dt)) + 1)
            sleep_sec = duration_sec / max(1, steps - 1) if duration_sec > 0 else 0.0

            logger.info(
                "Smooth home start: duration=%.2fs steps=%s target_joints=%s home_gripper_width=%.6f",
                duration_sec,
                steps,
                np.array2string(home_joints, precision=4, suppress_small=False),
                home_gripper_width,
            )
            for step in range(steps):
                ratio = 1.0 if steps == 1 else step / float(steps - 1)
                alpha = self._smoothstep(ratio)
                joints = (1.0 - alpha) * start_joints + alpha * home_joints
                action = np.concatenate([joints, np.asarray([home_gripper_width], dtype=np.float32)]).astype(np.float32)
                loop_t = time.perf_counter()
                self._send_home_action(action)
                if step < steps - 1 and sleep_sec > 0:
                    remaining = sleep_sec - (time.perf_counter() - loop_t)
                    if remaining > 0:
                        time.sleep(remaining)

            final_action = np.concatenate(
                [home_joints, np.asarray([home_gripper_width], dtype=np.float32)]
            ).astype(np.float32)
            self._send_home_action(final_action)
            with self.buffer_lock:
                self.previous_command = final_action
            logger.info("Smooth home completed.")
            logger.info(
                "R键响应 smooth_home_ms=%.2f%s",
                (time.perf_counter() - home_start_t) * 1000.0,
                "" if reset_request_t is None else f" total_since_r_ms={(time.perf_counter() - reset_request_t) * 1000.0:.2f}",
            )
        except Exception:
            raise
        finally:
            self.pause_event.clear()

    def _save_ppm(self, path: pathlib.Path, image: np.ndarray) -> None:
        image = np.asarray(image, dtype=np.uint8)
        if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
            image = np.transpose(image[:3], (1, 2, 0))
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB image for debug save, got {image.shape}")
        height, width = image.shape[:2]
        with path.open("wb") as f:
            f.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
            f.write(np.ascontiguousarray(image).tobytes())

    def _maybe_save_debug_observation(self, obs: dict[str, Any]) -> None:
        if self._saved_debug_observation or not self.args.debug_save_first_observation:
            return
        out_dir = pathlib.Path(self.args.debug_observation_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for name, image in obs["images"].items():
            self._save_ppm(out_dir / f"{stamp}_{name}.ppm", np.asarray(image))
            np.save(out_dir / f"{stamp}_{name}.npy", np.asarray(image))
        np.save(out_dir / f"{stamp}_state.npy", np.asarray(obs["state"], dtype=np.float32))
        meta_path = out_dir / f"{stamp}_meta.txt"
        meta_lines = [
            f"prompt={obs.get('prompt', '')}",
            f"state_shape={tuple(np.asarray(obs['state']).shape)} state_dtype={np.asarray(obs['state']).dtype}",
        ]
        for name, image in obs["images"].items():
            arr = np.asarray(image)
            meta_lines.append(
                f"{name}: shape={arr.shape} dtype={arr.dtype} min={arr.min(initial=0)} max={arr.max(initial=0)}"
            )
        meta_path.write_text("\n".join(meta_lines) + "\n")
        self._saved_debug_observation = True
        logger.info("观测检查 已保存首帧图像/state到 %s", out_dir)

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
                if ch != "r":
                    continue
                if self.pause_event.is_set():
                    logger.info("Pressed 'r' while reset is already running; ignored.")
                    continue

                reset_request_t = time.perf_counter()
                logger.info("Pressed 'r': pause action sending, clear buffer, and smoothly return Nero to home.")
                try:
                    self._smooth_home(reset_request_t=reset_request_t)
                    logger.info("Nero returned to smooth home; resume inference.")
                except Exception as exc:
                    logger.error("Return-to-home failed: %s", exc)
        except Exception as exc:
            logger.error("Keyboard listener failed: %s", exc)
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except Exception:
                pass

    async def refresh_action_buffer(self) -> bool:
        if self.args.num_chunks is not None and self.inference_count >= self.args.num_chunks:
            return False

        chunk_total = "inf" if self.args.num_chunks is None else str(self.args.num_chunks)
        logger.info("Capturing observation for inference chunk %s/%s", self.inference_count + 1, chunk_total)
        raw_observation = self.robot.capture_observation()
        obs = prepare_openpi_observation(raw_observation, self.args.prompt)
        self._maybe_save_debug_observation(obs)
        logger.info(
            "观测检查 state形状=%s top图像形状=%s wrist图像形状=%s",
            np.asarray(obs["state"]).shape,
            np.asarray(obs["images"]["cam_high"]).shape,
            np.asarray(obs["images"]["cam_left_wrist"]).shape,
        )

        logger.info("Requesting policy action chunk.")
        actions = await request_action_chunk(self.ws_interface, obs)
        logger.info("Received actions=%s; lookahead=%s.", actions.shape, self.lookahead)

        with self.buffer_lock:
            self.action_buffer = actions.tolist()
            self.current_step = 0
            if self.previous_command is None:
                self.previous_command = obs["state"][:ACTION_DIM]
        self.inference_count += 1
        return True

    async def run_control_loop(self) -> None:
        if self.args.num_chunks is not None and self.args.num_chunks <= 0:
            raise ValueError("--num-chunks must be positive when provided.")

        while not self.stop_event.is_set():
            if self.pause_event.is_set():
                await asyncio.sleep(0.05)
                continue

            with self.buffer_lock:
                needs_refresh = not self.action_buffer or self.current_step % self.lookahead == 0

            if needs_refresh:
                refreshed = await self.refresh_action_buffer()
                if not refreshed:
                    logger.info("Reached --num-chunks=%s; stopping control loop.", self.args.num_chunks)
                    break

            with self.buffer_lock:
                if not self.action_buffer or self.current_step >= len(self.action_buffer):
                    self.action_buffer = []
                    self.current_step = 0
                    continue
                step_i = self.current_step
                action = self.action_buffer[step_i]

            loop_start_t = time.perf_counter()
            action = validate_action(np.asarray(action, dtype=np.float32))
            anchor = self.previous_command if self.previous_command is not None else action
            action = clip_action_delta(action, anchor, self.args.max_action_delta)

            if self.pause_event.is_set():
                await asyncio.sleep(0.01)
                continue

            logger.info(
                "chunk=%s step=%s/%s action形状=%s%s",
                self.inference_count,
                step_i + 1,
                len(self.action_buffer),
                action.shape,
                " [dry-run]" if self.args.dry_run else "",
            )
            if not self.args.dry_run:
                sent, wait_ms = await asyncio.to_thread(self._send_control_action_locked, action)
                if not sent:
                    logger.info("Skipped stale control action after reset pause. wait_robot_command_ms=%.2f", wait_ms)
                    continue

            with self.buffer_lock:
                self.previous_command = action
                self.current_step += 1
            sleep_to_keep_fps(loop_start_t, self.args.fps)

    def run(self) -> None:
        try:
            self._validate_home_config()
            logger.info("Connecting Nero robot.")
            self.robot.connect()
            if self.args.auto_home_on_start:
                logger.info("Auto home on start enabled; smoothly returning Nero to configured home.")
                self._wait_for_joint_state_ready()
                self._smooth_home()
                logger.info("Auto home on start completed.")
            if self.args.start_prompt:
                input("Robot connected. Press Enter to start inference...")
            self.start_keyboard_listener()
            asyncio.run(self.run_control_loop())
        except KeyboardInterrupt:
            logger.warning("Interrupted by user.")
        finally:
            self.stop_event.set()
            if getattr(self.robot, "is_connected", False):
                logger.info("Disconnecting Nero robot.")
                self.robot.disconnect()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()
    NeroSyncControlProcess(args).run()


if __name__ == "__main__":
    main()
