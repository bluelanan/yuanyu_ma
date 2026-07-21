#!/usr/bin/env python3
"""OpenPI websocket inference service for the roban_bowl_nero 8D policy."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import pathlib
import sys
import time

import numpy as np
import torch


logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("NeroModelInference")

THIS_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = THIS_DIR / "async_inference_config.yml"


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
        key = key.strip().replace("-", "_")
        value = value.split(" #", 1)[0].strip()
        config[key] = _parse_scalar(value)
    return config


def _arg_default(config: dict, name: str, fallback):
    return config.get(name.replace("-", "_"), fallback)


def _config_path_from_argv() -> pathlib.Path:
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--config" and i + 2 <= len(sys.argv[1:]):
            return pathlib.Path(sys.argv[i + 2])
        if arg.startswith("--config="):
            return pathlib.Path(arg.split("=", 1)[1])
    return DEFAULT_CONFIG_PATH


_BOOTSTRAP_CONFIG_PATH = _config_path_from_argv()
_BOOTSTRAP_CONFIG = load_simple_yaml(_BOOTSTRAP_CONFIG_PATH)
logger.info("Starting model service bootstrap. config=%s", _BOOTSTRAP_CONFIG_PATH)
OPENPI_ROOT = pathlib.Path(
    os.environ.get(
        "OPENPI_ROOT",
        str(_arg_default(_BOOTSTRAP_CONFIG, "openpi_root", "/mnt/data/yuzhenyang/pi0_adapt_cobot_magic/roban/model/openpi")),
    )
)
if str(OPENPI_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(OPENPI_ROOT / "src"))

logger.info("Importing OpenPI from %s", OPENPI_ROOT)
from openpi import transforms as _transforms
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config
logger.info("OpenPI imports complete")

from yzy_websocket_interface import WebSocketInterface


DEFAULT_CHECKPOINT = str(_arg_default(_BOOTSTRAP_CONFIG, "checkpoint_dir", "/mnt/data/yuzhenyang/pi0_adapt_cobot_magic/roban/model/openpi/checkpoints/roban_bowl_nero/roban_bowl_nero_0623_ppu_4gpu_bs64/10000"))

def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG_PATH)
    config_args, remaining = bootstrap.parse_known_args()
    config = load_simple_yaml(config_args.config)

    parser = argparse.ArgumentParser(
        description="Serve OpenPI roban_bowl_nero 8D policy over websocket.",
        parents=[bootstrap],
    )
    parser.add_argument("--config-name", default=_arg_default(config, "model_config_name", "roban_bowl_nero"))
    parser.add_argument("--checkpoint-dir", default=str(_arg_default(config, "checkpoint_dir", DEFAULT_CHECKPOINT)))
    parser.add_argument("--host", default=_arg_default(config, "host", "localhost"))
    parser.add_argument("--port", type=int, default=_arg_default(config, "port", 8765))
    parser.add_argument("--default-prompt", default=_arg_default(config, "default_prompt", _arg_default(config, "prompt", None)))
    parser.add_argument(
        "--action-prefix-steps",
        "--rtc-overlap-steps",
        dest="action_prefix_steps",
        type=int,
        default=_arg_default(config, "action_prefix_steps", _arg_default(config, "rtc_overlap_steps", 6)),
        help="Maximum action-prefix steps to warm up at startup.",
    )
    parser.add_argument(
        "--use-repack-transforms",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "use_repack_transforms", False),
        help="Use dataset repack transforms. Leave off for already prepared real-robot observations.",
    )
    parser.add_argument(
        "--xla-mem-fraction",
        default=str(_arg_default(config, "xla_mem_fraction", "0.85")),
        help="Sets XLA_PYTHON_CLIENT_MEM_FRACTION if it is not already set.",
    )
    args = parser.parse_args(remaining)
    args.config = config_args.config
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


def _as_sample_action_prefix(prefix: np.ndarray | None) -> np.ndarray | None:
    if prefix is None:
        return None
    prefix = np.asarray(prefix, dtype=np.float32)
    if prefix.ndim != 2:
        raise ValueError(f"action_prefix must be [T,D], got {prefix.shape}")
    return prefix


def build_sample_kwargs(observation: dict, *, action_prefix_delta_mask: tuple[bool, ...] | None = None) -> dict:
    sample_kwargs = {}
    action_prefix = _as_sample_action_prefix(observation.get("action_prefix"))
    if action_prefix is not None:
        sample_kwargs["action_prefix"] = action_prefix
        if action_prefix_delta_mask is not None:
            sample_kwargs["action_prefix_delta_mask"] = np.asarray(action_prefix_delta_mask, dtype=bool)
    return sample_kwargs


class ModelInferenceProcess:
    def __init__(self, args: argparse.Namespace):
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", args.xla_mem_fraction)
        logger.info("XLA_PYTHON_CLIENT_MEM_FRACTION=%s", os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"))
        self.args = args
        self.ws_interface = WebSocketInterface(host=args.host, port=args.port)
        self.action_prefix_delta_mask: tuple[bool, ...] | None = None
        self.policy = self._load_model()
        logger.info("Model loaded successfully")
        self._warmup_policy()

    def _load_model(self):
        logger.info("Resolving train config: %s", self.args.config_name)
        train_config = _config.get_config(self.args.config_name)
        logger.info("Resolving checkpoint: %s", self.args.checkpoint_dir)
        checkpoint_dir = pathlib.Path(download.maybe_download(self.args.checkpoint_dir))
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint dir does not exist: {checkpoint_dir}")

        if getattr(train_config.data, "use_delta_joint_actions", False):
            self.action_prefix_delta_mask = getattr(train_config.data, "delta_action_mask", None)
            if self.action_prefix_delta_mask is None:
                self.action_prefix_delta_mask = _transforms.make_bool_mask(7, -1)
        data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
        repack = data_config.repack_transforms if self.args.use_repack_transforms else None
        logger.info("Loading config=%s checkpoint=%s", self.args.config_name, checkpoint_dir)
        logger.info("Using repack_transforms=%s", bool(repack))
        logger.info("Using action_prefix_delta_mask=%s", self.action_prefix_delta_mask)
        return _policy_config.create_trained_policy(
            train_config,
            checkpoint_dir,
            repack_transforms=repack,
            default_prompt=self.args.default_prompt,
        )

    def _warmup_policy(self) -> None:
        prompt = self.args.default_prompt or ""

        def make_model_input() -> dict:
            return {
                "state": np.zeros((8,), dtype=np.float32),
                "images": {
                    "cam_high": np.zeros((3, 224, 224), dtype=np.uint8),
                    "cam_left_wrist": np.zeros((3, 224, 224), dtype=np.uint8),
                },
                "prompt": prompt,
            }

        logger.info("Warming up policy without action prefix")
        with torch.no_grad():
            self.policy.infer(make_model_input())

        max_prefix_steps = max(0, int(self.args.action_prefix_steps))
        for prefix_steps in range(1, max_prefix_steps + 1):
            sample_kwargs = {
                "action_prefix": np.zeros((prefix_steps, 8), dtype=np.float32),
            }
            if self.action_prefix_delta_mask is not None:
                sample_kwargs["action_prefix_delta_mask"] = np.asarray(self.action_prefix_delta_mask, dtype=bool)
            logger.info("Warming up policy action_prefix_steps=%s", prefix_steps)
            with torch.no_grad():
                self.policy.infer(make_model_input(), sample_kwargs=sample_kwargs)
        logger.info("Policy warmup complete. action_prefix_signatures=0..%s", max_prefix_steps)

    async def inference_callback(self, observation: dict) -> np.ndarray:
        start_time = time.perf_counter()
        raw_image_shapes = {name: np.asarray(value).shape for name, value in observation["images"].items()}
        model_input = {
            "state": _ensure_float32_state(observation["state"]),
            "images": {name: _ensure_uint8_chw(value) for name, value in observation["images"].items()},
            "prompt": observation.get("prompt") or self.args.default_prompt or "",
        }
        logger.info(
            "模型输入检查 state形状=%s 原始图像形状=%s Aloha前图像形状=%s",
            model_input["state"].shape,
            raw_image_shapes,
            {name: value.shape for name, value in model_input["images"].items()},
        )

        sample_kwargs = build_sample_kwargs(observation, action_prefix_delta_mask=self.action_prefix_delta_mask)
        if sample_kwargs:
            logger.info(
                "Using action-prefix sample kwargs: %s",
                {k: (v.shape if isinstance(v, np.ndarray) else v) for k, v in sample_kwargs.items()},
            )

        with torch.no_grad():
            result = self.policy.infer(model_input, sample_kwargs=sample_kwargs or None)

        if not isinstance(result, dict) or "actions" not in result:
            raise TypeError(f"Unexpected policy result type: {type(result)}")

        actions = np.asarray(result["actions"], dtype=np.float32)
        model_inference_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info(
            "模型推理 观测到动作_ms=%.2f state形状=%s Aloha前图像形状=%s actions形状=%s",
            model_inference_ms,
            model_input["state"].shape,
            {name: value.shape for name, value in model_input["images"].items()},
            actions.shape,
        )
        return actions

    async def run(self) -> None:
        logger.info("Starting websocket server on ws://%s:%s", self.args.host, self.args.port)
        await self.ws_interface.start_server(self.inference_callback)


def main() -> None:
    args = parse_args()
    logger.info("OPENPI_ROOT=%s", OPENPI_ROOT)
    logger.info("config file=%s", args.config)
    process = ModelInferenceProcess(args)
    asyncio.run(process.run())


if __name__ == "__main__":
    main()
