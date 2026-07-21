#!/usr/bin/env python3
"""Fake-data smoke tests for Roban 8DoF async action-prefix inference.

This test does not connect to a real Nero robot, start a real WebSocket server,
or load an OpenPI checkpoint. It validates the control-side async action-prefix data flow:
observation preprocessing, 8D action validation, action-prefix construction,
chunk time alignment, dynamic prefix sizing, and smooth home reset.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
CONTROL_PATH = THIS_DIR / "yzy_nero_control_process.py"


def _install_dependency_stubs() -> None:
    """Stub hardware/WebSocket imports before loading the control module."""
    torch_mod = types.ModuleType("torch")

    class Tensor:
        pass

    torch_mod.Tensor = Tensor
    sys.modules.setdefault("torch", torch_mod)

    agx_mod = types.ModuleType("pyAgxArm")

    class ArmModel:
        NERO = "nero"

    class NeroFW:
        DEFAULT = "default"
        V112 = "v112"

    class AgxArmFactory:
        @staticmethod
        def create_arm(cfg):
            return None

    agx_mod.ArmModel = ArmModel
    agx_mod.NeroFW = NeroFW
    agx_mod.AgxArmFactory = AgxArmFactory
    agx_mod.create_agx_arm_config = lambda **kwargs: kwargs
    sys.modules["pyAgxArm"] = agx_mod

    ws_mod = types.ModuleType("yzy_websocket_interface")

    class DummyWebSocketInterface:
        def __init__(self, *args, **kwargs):
            pass

    ws_mod.WebSocketInterface = DummyWebSocketInterface
    sys.modules["yzy_websocket_interface"] = ws_mod

    openpi_mod = types.ModuleType("openpi_client")
    image_tools_mod = types.ModuleType("openpi_client.image_tools")

    def resize_with_pad(image, height, width):
        output = np.zeros((height, width, image.shape[2]), dtype=image.dtype)
        h = min(height, image.shape[0])
        w = min(width, image.shape[1])
        output[:h, :w] = image[:h, :w]
        return output

    image_tools_mod.resize_with_pad = resize_with_pad
    openpi_mod.image_tools = image_tools_mod
    sys.modules["openpi_client"] = openpi_mod
    sys.modules["openpi_client.image_tools"] = image_tools_mod


def _load_control_module():
    _install_dependency_stubs()
    spec = importlib.util.spec_from_file_location("async_control_under_test", CONTROL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeRobot:
    def __init__(self):
        self.sent_actions: list[np.ndarray] = []
        self.joint_positions = np.linspace(-0.7, 0.7, 7, dtype=np.float32)
        self.open_gripper_widths: list[float] = []
        self.is_connected = False

    def capture_observation(self):
        top = np.zeros((240, 320, 3), dtype=np.uint8)
        top[..., 0] = 48
        wrist = np.zeros((180, 260, 3), dtype=np.uint8)
        wrist[..., 1] = 96
        state = np.zeros(8, dtype=np.float32)
        state[:7] = self.joint_positions
        state[7] = self.sent_actions[-1][7] if self.sent_actions else 0.0
        return {
            "observation.images.top": top,
            "observation.images.wrist": wrist,
            "observation.state": state,
        }

    def read_joint_positions(self):
        return self.joint_positions.copy()

    def send_action(self, action):
        action = np.asarray(action, dtype=np.float32)
        assert action.shape == (8,), action.shape
        self.sent_actions.append(action)
        self.joint_positions = action[:7].copy()

    def open_gripper(self, width=None):
        self.open_gripper_widths.append(float(width))

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def arms_go_zero(self):
        pass


class FakeWebSocket:
    def __init__(self):
        self.calls: list[dict] = []

    async def send_observation(self, obs: dict):
        assert obs["images"]["cam_high"].shape == (3, 224, 224)
        assert obs["images"]["cam_left_wrist"].shape == (3, 224, 224)
        assert obs["state"].shape == (8,)
        assert isinstance(obs["prompt"], str)

        call_idx = len(self.calls)
        record = {"has_prefix": "action_prefix" in obs, "keys": sorted(obs.keys())}
        if "action_prefix" in obs:
            prefix = np.asarray(obs["action_prefix"], dtype=np.float32)
            assert prefix.ndim == 2, prefix.shape
            assert prefix.shape[1] == 8, prefix.shape
            assert "rtc_overlap_steps" not in obs
            assert "rtc_frozen_steps" not in obs
            assert "rtc_ramp_rate" not in obs
            assert "action_horizon_before_padding" not in obs
            record.update(
                {
                    "prefix_shape": prefix.shape,
                }
            )
        self.calls.append(record)

        # Return >=8 dims to verify the control path clips to the 8D Nero layout.
        base = float(call_idx * 10)
        return base + np.arange(24 * 10, dtype=np.float32).reshape(24, 10) / 100.0


def _make_args(**overrides):
    defaults = dict(
        host="localhost",
        port=8765,
        prompt="Put the bowls and plates on the table onto the shelf.",
        fps=30.0,
        inference_check_hz=20.0,
        trigger_remaining_steps=12,
        action_prefix_steps=6,
        num_chunks=3,
        dry_run=True,
        max_action_delta=None,
        nero_can_channel="can0",
        nero_motion_api="move_j",
        nero_enable_timeout=5.0,
        nero_speed_percent=100,
        gripper_min_width=0.0,
        gripper_max_width=0.07,
        gripper_force=1.0,
        gripper_command_threshold=0.001,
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
        camera_enabled=False,
        top_camera_serial=213622075943,
        wrist_camera_serial=213622078726,
        camera_fps=30,
        camera_width=640,
        camera_height=480,
    )
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


async def _test_async_action_prefix_step_flow(control) -> None:
    control.make_nero_robot = lambda args=None: FakeRobot()
    process = control.AsyncNeroControlProcess(_make_args())
    fake_ws = FakeWebSocket()
    process.ws_interface = fake_ws

    obs = control.prepare_openpi_observation(process.robot.capture_observation(), process.args.prompt)
    actions0 = await control.request_action_chunk(fake_ws, obs)
    assert actions0.shape == (24, 8), actions0.shape

    t0 = 1000.0
    process._install_actions(actions0, t0, None)
    assert process.active is not None
    assert abs(process.active.start_time - t0) < 1e-6

    # No latency estimate yet: action prefix uses the maximum configured prefix length.
    now = t0 + 12 / process.args.fps + 1e-6
    prefix_fields, prefix_context = process._build_action_prefix_fields(now)
    assert prefix_context is not None
    assert prefix_fields["action_prefix"].shape == (6, 8)
    assert set(prefix_fields) == {"action_prefix"}
    np.testing.assert_allclose(prefix_fields["action_prefix"], actions0[12:18])
    np.testing.assert_allclose(process.active.sample(t0 + 12.5 / process.args.fps), actions0[12])

    obs2 = dict(obs)
    obs2.update(prefix_fields)
    actions1 = await control.request_action_chunk(fake_ws, obs2)
    assert actions1.shape == (24, 8), actions1.shape
    process._install_actions(actions1, now + 0.05, prefix_context)
    assert abs(process.active.start_time - prefix_context.start_time) < 1e-6

    sampled_action, version, step_i, total_steps = process._sample_action(now + 0.06)
    assert sampled_action is not None
    assert sampled_action.shape == (8,)
    assert version == 2
    assert total_steps == 24
    assert step_i is not None
    process.robot.send_action(sampled_action)
    assert len(process.robot.sent_actions) == 1

    assert len(fake_ws.calls) == 2
    assert fake_ws.calls[0]["has_prefix"] is False
    assert fake_ws.calls[1]["has_prefix"] is True
    print("FAKE_ASYNC_ACTION_PREFIX_STEP_TEST_OK")


def _test_dynamic_prefix_steps(control) -> None:
    control.make_nero_robot = lambda args=None: FakeRobot()
    process = control.AsyncNeroControlProcess(_make_args())
    process.active = control.TimedTrajectory(
        actions=np.arange(24 * 8, dtype=np.float32).reshape(24, 8),
        start_time=100.0,
        dt=1.0 / process.args.fps,
        version=1,
    )
    now = 100.0 + 10 / process.args.fps + 1e-6

    fields, context = process._build_action_prefix_fields(now)
    assert context is not None
    assert context.start_index == 10
    assert fields["action_prefix"].shape == (6, 8)
    assert set(fields) == {"action_prefix"}

    # 0.05s at 30Hz is 1.5 action steps -> ceil(1.5) + 1 = 3.
    assert process._record_prefix_request_latency(0.05) == 3
    fields, _ = process._build_action_prefix_fields(now)
    assert fields["action_prefix"].shape == (3, 8)

    # 0.08s at 30Hz is 2.4 action steps -> ceil(2.4) + 1 = 4.
    assert process._record_prefix_request_latency(0.08) == 4
    fields, _ = process._build_action_prefix_fields(now)
    assert fields["action_prefix"].shape == (4, 8)
    print("DYNAMIC_PREFIX_STEPS_TEST_OK")


def _test_smooth_home_reset(control) -> None:
    fake_robot = FakeRobot()
    control.make_nero_robot = lambda args=None: fake_robot
    args = _make_args(dry_run=False, fps=10.0, home_duration_sec=0.2)
    process = control.AsyncNeroControlProcess(args)
    stale_generation = process.reset_generation
    process.active = control.TimedTrajectory(
        actions=np.ones((4, 8), dtype=np.float32),
        start_time=10.0,
        dt=1.0 / args.fps,
        version=1,
    )
    process.inference_inflight = True
    process.last_prefix_request_steps = 3

    process._smooth_home()

    assert process.pause_event.is_set() is False
    assert process.active is None
    assert process.inference_inflight is False
    assert process.last_prefix_request_steps is None
    assert process.reset_generation == stale_generation + 1
    assert len(fake_robot.sent_actions) > 2

    first_action = fake_robot.sent_actions[0]
    final_action = fake_robot.sent_actions[-1]
    np.testing.assert_allclose(first_action[:7], np.linspace(-0.7, 0.7, 7, dtype=np.float32))
    assert abs(float(first_action[7]) - args.gripper_max_width) < 1e-6

    expected_home = np.asarray(args.home_joint_positions + [args.home_gripper_width], dtype=np.float32)
    np.testing.assert_allclose(final_action, expected_home, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(process.previous_command, expected_home, rtol=1e-6, atol=1e-6)

    stale_actions = np.arange(6 * 8, dtype=np.float32).reshape(6, 8)
    installed = process._install_actions(stale_actions, 20.0, None, request_generation=stale_generation)
    assert installed is False
    assert process.active is None
    print("SMOOTH_HOME_RESET_TEST_OK")


async def main() -> None:
    control = _load_control_module()
    await _test_async_action_prefix_step_flow(control)
    _test_dynamic_prefix_steps(control)
    _test_smooth_home_reset(control)


if __name__ == "__main__":
    asyncio.run(main())
