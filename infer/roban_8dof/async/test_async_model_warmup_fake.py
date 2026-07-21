#!/usr/bin/env python3
"""Fake-data smoke test for async model-service action-prefix warmup."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
MODEL_PATH = THIS_DIR / "yzy_model_inference_process.py"


class FakePolicy:
    def __init__(self):
        self.calls: list[dict | None] = []

    def infer(self, obs: dict, *, sample_kwargs: dict | None = None):
        assert obs["state"].shape == (8,)
        assert obs["images"]["cam_high"].shape == (3, 224, 224)
        assert obs["images"]["cam_left_wrist"].shape == (3, 224, 224)
        self.calls.append(sample_kwargs)
        return {"actions": np.zeros((24, 8), dtype=np.float32)}


FAKE_POLICY = FakePolicy()


def _install_dependency_stubs() -> None:
    torch_mod = types.ModuleType("torch")

    class NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    torch_mod.no_grad = lambda: NoGrad()
    sys.modules.setdefault("torch", torch_mod)

    openpi_mod = types.ModuleType("openpi")
    transforms_mod = types.ModuleType("openpi.transforms")
    transforms_mod.make_bool_mask = lambda *args: tuple(bool(x) for x in args)

    policies_mod = types.ModuleType("openpi.policies")
    policy_config_mod = types.ModuleType("openpi.policies.policy_config")
    policy_config_mod.create_trained_policy = lambda *args, **kwargs: FAKE_POLICY

    shared_mod = types.ModuleType("openpi.shared")
    download_mod = types.ModuleType("openpi.shared.download")
    download_mod.maybe_download = lambda path: path

    training_mod = types.ModuleType("openpi.training")
    config_mod = types.ModuleType("openpi.training.config")

    class FakeData:
        use_delta_joint_actions = False

        def create(self, assets_dirs, model):
            return types.SimpleNamespace(repack_transforms=None)

    class FakeTrainConfig:
        data = FakeData()
        assets_dirs = []
        model = object()

    config_mod.get_config = lambda name: FakeTrainConfig()

    openpi_mod.transforms = transforms_mod
    openpi_mod.policies = policies_mod
    openpi_mod.shared = shared_mod
    openpi_mod.training = training_mod
    policies_mod.policy_config = policy_config_mod
    shared_mod.download = download_mod
    training_mod.config = config_mod

    sys.modules["openpi"] = openpi_mod
    sys.modules["openpi.transforms"] = transforms_mod
    sys.modules["openpi.policies"] = policies_mod
    sys.modules["openpi.policies.policy_config"] = policy_config_mod
    sys.modules["openpi.shared"] = shared_mod
    sys.modules["openpi.shared.download"] = download_mod
    sys.modules["openpi.training"] = training_mod
    sys.modules["openpi.training.config"] = config_mod

    ws_mod = types.ModuleType("yzy_websocket_interface")

    class DummyWebSocketInterface:
        def __init__(self, *args, **kwargs):
            pass

    ws_mod.WebSocketInterface = DummyWebSocketInterface
    sys.modules["yzy_websocket_interface"] = ws_mod


def _load_model_module():
    _install_dependency_stubs()
    spec = importlib.util.spec_from_file_location("async_model_under_test", MODEL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    module = _load_model_module()
    args = types.SimpleNamespace(
        host="localhost",
        port=8765,
        xla_mem_fraction="0.1",
        config_name="fake_config",
        checkpoint_dir=str(THIS_DIR),
        use_repack_transforms=False,
        default_prompt="Put the bowls and plates on the table onto the shelf.",
        action_prefix_steps=3,
    )

    module.ModelInferenceProcess(args)

    assert len(FAKE_POLICY.calls) == 4
    assert FAKE_POLICY.calls[0] is None
    for prefix_steps, sample_kwargs in enumerate(FAKE_POLICY.calls[1:], start=1):
        assert sample_kwargs is not None
        assert sample_kwargs["action_prefix"].shape == (prefix_steps, 8)
        assert set(sample_kwargs) == {"action_prefix"}
    print("ASYNC_MODEL_WARMUP_TEST_OK")


if __name__ == "__main__":
    main()
