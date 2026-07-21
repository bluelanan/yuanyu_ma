#!/usr/bin/env python3
"""Msgpack websocket bridge for observation -> action chunk inference."""

from __future__ import annotations

import logging
import time
from typing import Any, Awaitable, Callable

import msgpack
import numpy as np
import torch
import websockets


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("WebSocketInterface")


class WebSocketInterface:
    def __init__(self, host: str = "localhost", port: int = 8765, max_size: int = 50 * 1024 * 1024):
        self.host = host
        self.port = port
        self.max_size = max_size
        self.uri = f"ws://{self.host}:{self.port}"
        logger.info("WebSocketInterface initialized: %s", self.uri)

    @staticmethod
    def _pack_optional_fields(obs: dict[str, Any]) -> tuple[dict[str, bytes], dict[str, Any], dict[str, Any]]:
        arrays: dict[str, bytes] = {}
        array_meta: dict[str, Any] = {}
        extras: dict[str, Any] = {}
        for key, value in obs.items():
            if key in {"images", "state", "prompt"} or value is None:
                continue
            if isinstance(value, np.ndarray):
                value = np.ascontiguousarray(value)
                arrays[key] = value.tobytes()
                array_meta[key] = {"shape": tuple(value.shape), "dtype": str(value.dtype)}
            elif isinstance(value, (int, float, str, bool)):
                extras[key] = value
            else:
                arr = np.asarray(value)
                if arr.ndim > 0:
                    arr = np.ascontiguousarray(arr)
                    arrays[key] = arr.tobytes()
                    array_meta[key] = {"shape": tuple(arr.shape), "dtype": str(arr.dtype)}
                else:
                    extras[key] = arr.item()
        return arrays, array_meta, extras

    async def send_observation(self, obs: dict[str, Any]) -> np.ndarray | None:
        arrays, array_meta, extras = self._pack_optional_fields(obs)
        start_time = time.perf_counter()
        async with websockets.connect(self.uri, max_size=self.max_size) as websocket:
            prepare_start = time.perf_counter()
            image_payloads = {k: np.ascontiguousarray(v).tobytes() for k, v in obs["images"].items()}
            state_payload = np.ascontiguousarray(obs["state"]).tobytes()
            image_prepare_ms = (time.perf_counter() - prepare_start) * 1000.0
            image_bytes = sum(len(value) for value in image_payloads.values())

            pack_start = time.perf_counter()
            payload = msgpack.packb(
                {
                    "type": "observation",
                    "data": {
                        "images": image_payloads,
                        "state": state_payload,
                        "prompt": obs["prompt"],
                        "arrays": arrays,
                        "extras": extras,
                        "meta": {
                            "image_shapes": {k: tuple(v.shape) for k, v in obs["images"].items()},
                            "image_dtypes": {k: str(v.dtype) for k, v in obs["images"].items()},
                            "state_shape": tuple(obs["state"].shape),
                            "state_dtype": str(obs["state"].dtype),
                            "array_meta": array_meta,
                        },
                    },
                },
                use_bin_type=True,
            )
            pack_ms = (time.perf_counter() - pack_start) * 1000.0
            upload_start = time.perf_counter()
            await websocket.send(payload)
            image_upload_ms = (time.perf_counter() - upload_start) * 1000.0

            response_wait_start = time.perf_counter()
            response = await websocket.recv()
            response_wait_ms = (time.perf_counter() - response_wait_start) * 1000.0
            roundtrip_ms = (time.perf_counter() - start_time) * 1000.0
            data = msgpack.unpackb(response, raw=False)
            if data.get("type") != "action":
                logger.info(
                    "WebSocket客户端耗时 图片上传_ms=%.2f 图片准备_ms=%.2f 打包_ms=%.2f 等待响应_ms=%.2f "
                    "总往返_ms=%.2f 图片字节=%s 请求字节=%s 响应类型=%s",
                    image_upload_ms,
                    image_prepare_ms,
                    pack_ms,
                    response_wait_ms,
                    roundtrip_ms,
                    image_bytes,
                    len(payload),
                    data.get("type"),
                )
                return None

            meta = data["meta"]
            action = np.frombuffer(data["data"], dtype=meta["dtype"]).reshape(meta["shape"]).copy()
            logger.info(
                "WebSocket客户端耗时 图片上传_ms=%.2f 图片准备_ms=%.2f 打包_ms=%.2f 等待响应_ms=%.2f "
                "总往返_ms=%.2f 图片字节=%s 请求字节=%s action形状=%s",
                image_upload_ms,
                image_prepare_ms,
                pack_ms,
                response_wait_ms,
                roundtrip_ms,
                image_bytes,
                len(payload),
                action.shape,
            )
            return action

    async def start_server(self, callback: Callable[[dict[str, Any]], Awaitable[np.ndarray]]):
        async def handler(websocket):
            logger.info("New connection from %s", websocket.remote_address)
            async for message in websocket:
                unpack_start = time.perf_counter()
                data = msgpack.unpackb(message, raw=False)
                unpack_ms = (time.perf_counter() - unpack_start) * 1000.0
                if data.get("type") != "observation":
                    continue

                deserialize_start = time.perf_counter()
                raw = data["data"]
                meta = raw["meta"]
                obs = {
                    "images": {
                        k: np.frombuffer(v, dtype=meta["image_dtypes"][k]).reshape(meta["image_shapes"][k]).copy()
                        for k, v in raw["images"].items()
                    },
                    "state": np.frombuffer(raw["state"], dtype=meta["state_dtype"]).reshape(meta["state_shape"]).copy(),
                    "prompt": raw["prompt"],
                }
                for key, value in raw.get("extras", {}).items():
                    obs[key] = value
                for key, value in raw.get("arrays", {}).items():
                    arr_meta = meta.get("array_meta", {})[key]
                    obs[key] = np.frombuffer(value, dtype=arr_meta["dtype"]).reshape(arr_meta["shape"]).copy()
                deserialize_ms = (time.perf_counter() - deserialize_start) * 1000.0
                image_bytes = sum(len(value) for value in raw["images"].values())
                logger.info(
                    "WebSocket服务端收包 解包_ms=%.2f 反序列化_ms=%.2f 请求字节=%s 图片字节=%s",
                    unpack_ms,
                    deserialize_ms,
                    len(message),
                    image_bytes,
                )

                callback_start = time.perf_counter()
                action = await callback(obs)
                inference_callback_ms = (time.perf_counter() - callback_start) * 1000.0
                if isinstance(action, torch.Tensor):
                    action = action.detach().cpu().numpy()
                if not isinstance(action, np.ndarray):
                    raise TypeError(f"Action must be ndarray or Tensor, got {type(action)}")

                action = np.ascontiguousarray(action)
                pack_start = time.perf_counter()
                response = msgpack.packb(
                    {
                        "type": "action",
                        "data": action.tobytes(),
                        "meta": {"shape": tuple(action.shape), "dtype": str(action.dtype)},
                    },
                    use_bin_type=True,
                )
                response_pack_ms = (time.perf_counter() - pack_start) * 1000.0
                send_start = time.perf_counter()
                await websocket.send(response)
                response_send_ms = (time.perf_counter() - send_start) * 1000.0
                logger.info(
                    "WebSocket服务端回包 推理回调_ms=%.2f 回包打包_ms=%.2f "
                    "回包发送_ms=%.2f action形状=%s",
                    inference_callback_ms,
                    response_pack_ms,
                    response_send_ms,
                    action.shape,
                )

        server = await websockets.serve(handler, self.host, self.port, max_size=self.max_size)
        logger.info("WebSocket server started at %s", self.uri)
        await server.wait_closed()
