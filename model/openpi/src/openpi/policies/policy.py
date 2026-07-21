from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        action_norm_stats: _transforms.NormStats | None = None,
        use_quantile_norm: bool = False,
        model_action_dim: int | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._action_norm_stats = action_norm_stats
        self._use_quantile_norm = use_quantile_norm
        self._model_action_dim = model_action_dim or model.action_dim
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(
                model.sample_actions,
                static_argnames=(
                    "num_steps",
                    "rtc_overlap_steps",
                    "rtc_frozen_steps",
                    "rtc_ramp_rate",
                    "action_horizon_before_padding",
                ),
            )
            self._rng = rng or jax.random.key(0)

    def _normalize_action_prefix(
        self,
        action_prefix: np.ndarray,
        *,
        state: np.ndarray | None = None,
        delta_mask: np.ndarray | None = None,
    ):
        action_prefix = np.asarray(action_prefix, dtype=np.float32)
        if action_prefix.ndim != 2:
            raise ValueError(f"action_prefix must be [T,D], got {action_prefix.shape}")
        if delta_mask is not None:
            if state is None:
                raise ValueError("state is required when action_prefix_delta_mask is provided")
            state = np.asarray(state, dtype=np.float32).reshape(-1)
            delta_mask = np.asarray(delta_mask, dtype=bool).reshape(-1)
            dims = min(delta_mask.shape[-1], action_prefix.shape[-1], state.shape[-1])
            action_prefix = action_prefix.copy()
            action_prefix[..., :dims] -= np.where(delta_mask[:dims], state[:dims], 0.0)
        if self._action_norm_stats is None:
            raise ValueError("action_prefix was provided but action norm stats are unavailable")

        stats = self._action_norm_stats
        if self._use_quantile_norm:
            if stats.q01 is None or stats.q99 is None:
                raise ValueError("Quantile norm requested but action q01/q99 stats are missing")
            q01 = stats.q01[..., : action_prefix.shape[-1]]
            q99 = stats.q99[..., : action_prefix.shape[-1]]
            action_prefix = (action_prefix - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        else:
            mean = stats.mean[..., : action_prefix.shape[-1]]
            std = stats.std[..., : action_prefix.shape[-1]]
            action_prefix = (action_prefix - mean) / (std + 1e-6)

        action_prefix = _transforms.pad_to_dim(action_prefix, self._model_action_dim, axis=-1)
        if self._is_pytorch_model:
            action_prefix = torch.from_numpy(np.array(action_prefix)).to(self._pytorch_device)
        else:
            action_prefix = jnp.asarray(action_prefix)
        return action_prefix[None, ...]

    @override
    def infer(
        self,
        obs: dict,
        *,
        noise: np.ndarray | None = None,
        sample_kwargs: dict[str, Any] | None = None,
    ) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        pending_sample_kwargs = dict(sample_kwargs or {})
        raw_action_prefix = pending_sample_kwargs.pop("action_prefix", None)
        action_prefix_delta_mask = pending_sample_kwargs.pop("action_prefix_delta_mask", None)
        transformed_action_prefix = (
            self._normalize_action_prefix(
                raw_action_prefix,
                state=obs.get("state"),
                delta_mask=action_prefix_delta_mask,
            )
            if raw_action_prefix is not None
            else None
        )

        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        effective_sample_kwargs = dict(self._sample_kwargs)
        effective_sample_kwargs.update(pending_sample_kwargs)
        if transformed_action_prefix is not None:
            effective_sample_kwargs["action_prefix"] = transformed_action_prefix
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            effective_sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **effective_sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
