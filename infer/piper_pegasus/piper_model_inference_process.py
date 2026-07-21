#!/usr/bin/env python3
"""OpenPI websocket inference service for the roban_bowl_xuwei (Piper 7D) policy — Pegasus 适配版.

改编自 ../roban_8dof/async/yzy_model_inference_process.py（余镇杨, 原样未动）。差异仅三处:
  1. 维度 8→7: warmup 的 state/(T,)action_prefix 用 7 维(delta mask 由 train config 自动读出=(6,-1))。
  2. warmup 图像用 (3,480,640): 我们的控制端发 640x480 原图(服务端管线做训练同款 resize),
     预编译真实签名, 避免首个真实请求触发 JIT 重编。
  3. 默认 config-name=roban_bowl_xuwei, 路径/显存比例从本目录 yml 读(A5000 16G 与 GR00T 共卡, 默认 0.55)。
跑在 openpi env(py3.11 + jax[cuda12]), 与控制进程(py3.8)分离。
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import pathlib
import sys
import time

import numpy as np

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("PiperModelInference")

THIS_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = THIS_DIR / "piper_inference_config.yml"

ACTION_DIM = 7
IMAGE_H, IMAGE_W = 480, 640   # 控制端发原图; 服务端 policy 管线(AlohaInputs+ResizeImages)缩放到 224


def _parse_scalar(value: str):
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
        config[key.strip().replace("-", "_")] = _parse_scalar(value.split(" #", 1)[0].strip())
    return config


def _arg_default(config: dict, name: str, fallback):
    return config.get(name.replace("-", "_"), fallback)


def _config_path_from_argv() -> pathlib.Path:
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--config" and i + 1 < len(argv):
            return pathlib.Path(argv[i + 1])
        if arg.startswith("--config="):
            return pathlib.Path(arg.split("=", 1)[1])
    return DEFAULT_CONFIG_PATH


_BOOTSTRAP_CONFIG_PATH = _config_path_from_argv()
_BOOTSTRAP_CONFIG = load_simple_yaml(_BOOTSTRAP_CONFIG_PATH)
logger.info("Starting model service bootstrap. config=%s", _BOOTSTRAP_CONFIG_PATH)
OPENPI_ROOT = pathlib.Path(
    os.environ.get("OPENPI_ROOT", str(_arg_default(_BOOTSTRAP_CONFIG, "openpi_root", str(THIS_DIR.parent.parent / "model" / "openpi"))))
)
if str(OPENPI_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(OPENPI_ROOT / "src"))
# XLA 显存比例必须在 jax 初始化前设好(与 GR00T 共卡, 默认收敛到 0.55)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(_arg_default(_BOOTSTRAP_CONFIG, "xla_mem_fraction", "0.55")))
logger.info("XLA_PYTHON_CLIENT_MEM_FRACTION=%s", os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"])

logger.info("Importing OpenPI from %s", OPENPI_ROOT)
from openpi import transforms as _transforms
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config
logger.info("OpenPI imports complete")

_YZY_ASYNC_DIR = THIS_DIR.parent / "roban_8dof" / "async"
if str(_YZY_ASYNC_DIR) not in sys.path:
    sys.path.insert(0, str(_YZY_ASYNC_DIR))
from yzy_websocket_interface import WebSocketInterface  # 复用协议(原文件未动)


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG_PATH)
    config_args, remaining = bootstrap.parse_known_args()
    config = load_simple_yaml(config_args.config)

    parser = argparse.ArgumentParser(description="Serve OpenPI roban_bowl_xuwei Piper 7D policy over websocket.", parents=[bootstrap])
    parser.add_argument("--config-name", default=_arg_default(config, "model_config_name", "roban_bowl_xuwei"))
    parser.add_argument("--checkpoint-dir", default=str(_arg_default(config, "checkpoint_dir", "")))
    parser.add_argument("--host", default=_arg_default(config, "host", "localhost"))
    parser.add_argument("--port", type=int, default=_arg_default(config, "port", 8765))
    parser.add_argument("--default-prompt", default=_arg_default(config, "default_prompt", _arg_default(config, "prompt", None)))
    parser.add_argument("--action-prefix-steps", type=int, default=_arg_default(config, "action_prefix_steps", 10))
    parser.add_argument("--use-repack-transforms", action=argparse.BooleanOptionalAction,
                        default=_arg_default(config, "use_repack_transforms", False))
    args = parser.parse_args(remaining)
    args.config = config_args.config
    if not args.checkpoint_dir:
        raise SystemExit("checkpoint_dir 未配置(yml 或 --checkpoint-dir)")
    return args


def _ensure_float32_state(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    if state.ndim != 1:
        state = state.reshape(-1)
    return state


def _ensure_uint8_chw(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got shape={image.shape}")
    original_shape = image.shape
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255.0 if image.max(initial=0) <= 1.0 else image, 0, 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8, copy=False)
    if image.shape[-1] in (1, 3, 4) and image.shape[0] not in (1, 3, 4):
        image = np.transpose(image[..., :3], (2, 0, 1))
    elif image.shape[0] == 4:
        image = image[:3]
    if image.shape[0] not in (1, 3):
        raise ValueError(f"Expected CHW RGB image, got original_shape={original_shape} converted_shape={image.shape}")
    return np.ascontiguousarray(image)


def _as_sample_action_prefix(prefix):
    if prefix is None:
        return None
    prefix = np.asarray(prefix, dtype=np.float32)
    if prefix.ndim != 2:
        raise ValueError(f"action_prefix must be [T,D], got {prefix.shape}")
    return prefix


def build_sample_kwargs(observation: dict, *, action_prefix_delta_mask=None) -> dict:
    sample_kwargs = {}
    action_prefix = _as_sample_action_prefix(observation.get("action_prefix"))
    if action_prefix is not None:
        sample_kwargs["action_prefix"] = action_prefix
        if action_prefix_delta_mask is not None:
            sample_kwargs["action_prefix_delta_mask"] = np.asarray(action_prefix_delta_mask, dtype=bool)
    return sample_kwargs


class ModelInferenceProcess:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.ws_interface = WebSocketInterface(host=args.host, port=args.port)
        self.action_prefix_delta_mask = None
        self.policy = self._load_model()
        logger.info("Model loaded successfully")
        self._warmup_policy()

    def _load_model(self):
        logger.info("Resolving train config: %s", self.args.config_name)
        train_config = _config.get_config(self.args.config_name)
        checkpoint_dir = pathlib.Path(download.maybe_download(self.args.checkpoint_dir))
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint dir does not exist: {checkpoint_dir}")
        if getattr(train_config.data, "use_delta_joint_actions", False):
            self.action_prefix_delta_mask = getattr(train_config.data, "delta_action_mask", None)
            if self.action_prefix_delta_mask is None:
                self.action_prefix_delta_mask = _transforms.make_bool_mask(ACTION_DIM - 1, -1)
        data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
        repack = data_config.repack_transforms if self.args.use_repack_transforms else None
        logger.info("Loading config=%s checkpoint=%s delta_mask=%s", self.args.config_name, checkpoint_dir, self.action_prefix_delta_mask)
        return _policy_config.create_trained_policy(
            train_config, checkpoint_dir, repack_transforms=repack, default_prompt=self.args.default_prompt,
        )

    def _warmup_policy(self) -> None:
        prompt = self.args.default_prompt or ""

        def make_model_input() -> dict:
            return {
                "state": np.zeros((ACTION_DIM,), dtype=np.float32),
                "images": {
                    "cam_high": np.zeros((3, IMAGE_H, IMAGE_W), dtype=np.uint8),
                    "cam_left_wrist": np.zeros((3, IMAGE_H, IMAGE_W), dtype=np.uint8),
                },
                "prompt": prompt,
            }

        logger.info("Warming up policy without action prefix (image %sx%s)", IMAGE_H, IMAGE_W)
        self.policy.infer(make_model_input())
        max_prefix_steps = max(0, int(self.args.action_prefix_steps))
        for prefix_steps in range(1, max_prefix_steps + 1):
            sample_kwargs = {"action_prefix": np.zeros((prefix_steps, ACTION_DIM), dtype=np.float32)}
            if self.action_prefix_delta_mask is not None:
                sample_kwargs["action_prefix_delta_mask"] = np.asarray(self.action_prefix_delta_mask, dtype=bool)
            logger.info("Warming up policy action_prefix_steps=%s", prefix_steps)
            self.policy.infer(make_model_input(), sample_kwargs=sample_kwargs)
        logger.info("Policy warmup complete. action_prefix_signatures=0..%s", max_prefix_steps)

    async def inference_callback(self, observation: dict) -> np.ndarray:
        start_time = time.perf_counter()
        model_input = {
            "state": _ensure_float32_state(observation["state"]),
            "images": {name: _ensure_uint8_chw(value) for name, value in observation["images"].items()},
            "prompt": observation.get("prompt") or self.args.default_prompt or "",
        }
        sample_kwargs = build_sample_kwargs(observation, action_prefix_delta_mask=self.action_prefix_delta_mask)
        result = self.policy.infer(model_input, sample_kwargs=sample_kwargs or None)
        if not isinstance(result, dict) or "actions" not in result:
            raise TypeError(f"Unexpected policy result type: {type(result)}")
        actions = np.asarray(result["actions"], dtype=np.float32)
        logger.info("模型推理 观测到动作_ms=%.2f prefix=%s actions=%s",
                    (time.perf_counter() - start_time) * 1000.0,
                    None if "action_prefix" not in sample_kwargs else sample_kwargs["action_prefix"].shape,
                    actions.shape)
        return actions

    async def run(self) -> None:
        logger.info("Starting websocket server on ws://%s:%s", self.args.host, self.args.port)
        await self.ws_interface.start_server(self.inference_callback)


def main() -> None:
    args = parse_args()
    logger.info("OPENPI_ROOT=%s", OPENPI_ROOT)
    process = ModelInferenceProcess(args)
    asyncio.run(process.run())


if __name__ == "__main__":
    main()
