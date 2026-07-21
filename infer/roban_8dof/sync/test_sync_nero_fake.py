#!/usr/bin/env python3
"""Fake-data smoke checks for the sync Nero pure-position control path."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import pathlib
import sys
import types

import numpy as np


THIS_DIR = pathlib.Path(__file__).resolve().parent
CONTROL_PATH = THIS_DIR / "yzy_nero_control_process.py"


class FakeMessage:
    def __init__(self, msg):
        self.msg = msg


class FakeGripper:
    def __init__(self):
        self.commands: list[dict[str, float]] = []

    def is_ok(self):
        return True

    def get_fps(self):
        return 30.0

    def move_gripper_m(self, value, force):
        self.commands.append({"value": float(value), "force": float(force)})


class FakeArm:
    class OPTIONS:
        class EFFECTOR:
            AGX_GRIPPER = object()

    def __init__(self):
        self.connected = False
        self.enabled = False
        self.speed_percent = None
        self.move_j_commands: list[list[float]] = []
        self.move_js_commands: list[list[float]] = []
        self.gripper = FakeGripper()
        self.joint_positions = np.linspace(-0.3, 0.3, 7, dtype=np.float32)

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def enable(self):
        self.enabled = True
        return True

    def set_speed_percent(self, value):
        self.speed_percent = int(value)

    def init_effector(self, _effector):
        return self.gripper

    def get_joint_angles(self):
        return FakeMessage(self.joint_positions.copy())

    def move_j(self, joints):
        self.move_j_commands.append([float(item) for item in joints])

    def move_js(self, joints):
        self.move_js_commands.append([float(item) for item in joints])


class FakeFactory:
    last_arm: FakeArm | None = None

    @classmethod
    def create_arm(cls, _cfg):
        cls.last_arm = FakeArm()
        return cls.last_arm


class FakeWebSocket:
    def __init__(self, actions):
        self.actions = np.asarray(actions, dtype=np.float32)

    async def send_observation(self, _obs):
        return self.actions


def install_fake_modules():
    agx_mod = types.ModuleType("pyAgxArm")
    agx_mod.AgxArmFactory = FakeFactory
    agx_mod.ArmModel = types.SimpleNamespace(NERO="NERO")
    agx_mod.NeroFW = types.SimpleNamespace(V112="V112")
    agx_mod.create_agx_arm_config = lambda **kwargs: kwargs
    sys.modules["pyAgxArm"] = agx_mod

    ws_mod = types.ModuleType("yzy_websocket_interface")
    ws_mod.WebSocketInterface = lambda host, port: FakeWebSocket(np.zeros((1, 8), dtype=np.float32))
    sys.modules["yzy_websocket_interface"] = ws_mod

    client_mod = types.ModuleType("openpi_client")
    image_tools_mod = types.ModuleType("openpi_client.image_tools")
    image_tools_mod.calls = []

    def resize_with_pad(image, height, width):
        image = np.asarray(image, dtype=np.uint8)
        image_tools_mod.calls.append((image.shape, height, width))
        return np.zeros((height, width, image.shape[-1]), dtype=np.uint8)

    image_tools_mod.resize_with_pad = resize_with_pad
    client_mod.image_tools = image_tools_mod
    sys.modules["openpi_client"] = client_mod
    sys.modules["openpi_client.image_tools"] = image_tools_mod


def load_control_module():
    install_fake_modules()
    spec = importlib.util.spec_from_file_location("sync_nero_control_under_test", CONTROL_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def make_args(**overrides):
    values = dict(
        host="localhost",
        port=8765,
        prompt="Put the bowls and plates on the table onto the shelf.",
        fps=1000.0,
        num_chunks=1,
        lookahead=1,
        execute_steps_per_infer=None,
        dry_run=False,
        max_action_delta=None,
        nero_can_channel="can0",
        nero_motion_api="move_j",
        nero_enable_timeout=5.0,
        nero_speed_percent=100,
        camera_enabled=False,
        top_camera_serial="top",
        wrist_camera_serial="wrist",
        camera_fps=30,
        camera_width=640,
        camera_height=480,
        gripper_enabled=True,
        gripper_min_width=0.0,
        gripper_max_width=0.10,
        gripper_force=2.0,
        gripper_command_threshold=0.0,
        auto_home_on_start=True,
        home_joint_positions=[
            -1.2950292,
            -1.5950526,
            -1.5766486,
            2.1473236,
            -0.023338636,
            -0.029063459,
            0.59505463,
        ],
        home_gripper_width=0.00090728619,
        reset_open_gripper_width=None,
        home_duration_sec=3.0,
        home_state_wait_timeout_sec=5.0,
        home_state_wait_interval_sec=0.05,
        debug_save_first_observation=False,
        debug_observation_dir=THIS_DIR / "debug_observations",
        start_prompt=False,
        config=THIS_DIR / "sync_inference_config.yml",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_adapter_uses_pure_position_move_j(control):
    robot = control.NeroRobotAdapter(camera_enabled=False, gripper_force=2.0)
    robot.connect()
    action = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.08], dtype=np.float32)
    robot.send_action(action)

    arm = robot.arm
    assert arm.speed_percent == 100
    np.testing.assert_allclose(arm.move_j_commands, [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]], rtol=0, atol=1e-6)
    assert arm.move_js_commands == []
    assert len(arm.gripper.commands) == 1
    np.testing.assert_allclose(arm.gripper.commands[0]["value"], 0.08, rtol=0, atol=1e-6)
    assert arm.gripper.commands[0]["force"] == 2.0


async def test_dry_run_does_not_send(control):
    args = make_args(dry_run=True)
    process = control.NeroSyncControlProcess(args)
    process.robot.connect()
    process.ws_interface = FakeWebSocket(np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.08]], dtype=np.float32))
    await process.run_control_loop()

    arm = process.robot.arm
    assert arm.speed_percent == 100
    assert arm.move_j_commands == []
    assert arm.move_js_commands == []
    assert arm.gripper.commands == []


def test_prepare_observation_uses_openpi_image_tools(control):
    raw = {
        "observation.images.top": np.ones((480, 640, 3), dtype=np.uint8),
        "observation.images.wrist": np.ones((480, 640, 3), dtype=np.uint8) * 2,
        "observation.state": np.zeros(8, dtype=np.float32),
    }
    obs = control.prepare_openpi_observation(raw, "prompt")
    assert obs["images"]["cam_high"].shape == (3, 224, 224)
    assert obs["images"]["cam_left_wrist"].shape == (3, 224, 224)
    assert control.image_tools.calls == [((480, 640, 3), 224, 224), ((480, 640, 3), 224, 224)]


async def main():
    control = load_control_module()
    test_adapter_uses_pure_position_move_j(control)
    test_prepare_observation_uses_openpi_image_tools(control)
    await test_dry_run_does_not_send(control)
    print("sync Nero fake smoke tests passed")


if __name__ == "__main__":
    asyncio.run(main())
