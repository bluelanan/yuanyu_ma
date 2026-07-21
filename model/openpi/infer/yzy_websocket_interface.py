# websocket_interface_fast.py
import asyncio
import logging
from typing import Optional, Dict, Any, Callable
import numpy as np
import torch
import msgpack
import websockets
import cv2
import lz4.frame  # pip install lz4

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("WebSocketInterfaceFast")


class WebSocketInterface:
    def __init__(self, host: str = "localhost", port: int = 8765,
                 max_size: int = 200 * 1024 * 1024, use_lz4: bool = False):
        self.host = host
        self.port = port
        self.max_size = max_size
        self.use_lz4 = use_lz4
        self.uri = f"ws://{self.host}:{self.port}"
        logger.info(f"WebSocketInterface initialized: {self.uri} (max_size={max_size/1024/1024:.1f}MB, lz4={self.use_lz4})")

    async def send_observation(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        """极速发送: meta 用 msgpack, 数据用 raw memoryview + 可选 LZ4"""
        try:
            async with websockets.connect(self.uri, max_size=self.max_size) as websocket:
                # ---- 拼接图像 ----
                flat_buffers = []
                offsets = {}
                start = 0
                for k, v in obs["images"].items():
                    arr = np.ascontiguousarray(v)
                    buf = arr.tobytes()
                    flat_buffers.append(buf)
                    end = start + len(buf)
                    offsets[k] = {"shape": v.shape, "dtype": str(v.dtype), "offset": (start, end)}
                    start = end
                big_buffer = b"".join(flat_buffers)

                # ---- 拼接 state ----
                state_arr = np.ascontiguousarray(obs["state"])
                state_buf = state_arr.tobytes()
                state_meta = {"shape": obs["state"].shape, "dtype": str(obs["state"].dtype)}

                # ---- 压缩可选 ----
                if self.use_lz4:
                    big_buffer = lz4.frame.compress(big_buffer)
                    state_buf = lz4.frame.compress(state_buf)

                # ---- meta ----
                meta = {
                    "images": {"offsets": offsets, "format": "raw"},
                    "state": state_meta,
                    "use_lz4": self.use_lz4,
                    "prompt": obs["prompt"],
                }

                # 先发 meta
                await websocket.send(msgpack.packb({"type": "observation_meta", "meta": meta}, use_bin_type=True))
                # 再发数据 (images + state)
                await websocket.send(big_buffer)
                await websocket.send(state_buf)

                # ---- 接收动作 ----
                response_meta = await websocket.recv()
                meta_msg = msgpack.unpackb(response_meta, raw=False)
                if meta_msg["type"] == "action_meta":
                    action_meta = meta_msg["meta"]
                    # 再收动作 buffer
                    action_buf = await websocket.recv()
                    if self.use_lz4:
                        action_buf = lz4.frame.decompress(action_buf)
                    action_array = np.frombuffer(action_buf, dtype=action_meta["dtype"]).reshape(action_meta["shape"])
                    return action_array
                return None

        except Exception as e:
            logger.exception(f"Error in send_observation: {e}")
            raise

    async def start_server(self, callback: Callable):
        """极速接收: meta + raw buffer"""
        async def handler(websocket):
            logger.info(f"New connection from {websocket.remote_address}")
            try:
                async for message in websocket:
                    meta_msg = msgpack.unpackb(message, raw=False)
                    if meta_msg["type"] == "observation_meta":
                        meta = meta_msg["meta"]
                        use_lz4 = meta.get("use_lz4", False)

                        # 收图像 buffer
                        big_buffer = await websocket.recv()
                        # 收 state buffer
                        state_buf = await websocket.recv()

                        if use_lz4:
                            big_buffer = lz4.frame.decompress(big_buffer)
                            state_buf = lz4.frame.decompress(state_buf)

                        # ---- 重建图像 ----
                        images = {}
                        for k, m in meta["images"]["offsets"].items():
                            start, end = m["offset"]
                            arr = np.frombuffer(big_buffer[start:end], dtype=m["dtype"]).reshape(m["shape"])
                            images[k] = arr

                        # ---- 重建 state ----
                        s_meta = meta["state"]
                        state = np.frombuffer(state_buf, dtype=s_meta["dtype"]).reshape(s_meta["shape"])

                        obs = {"images": images, "state": state, "prompt": meta["prompt"]}
                        action = await callback(obs)

                        if isinstance(action, torch.Tensor):
                            action = action.cpu().numpy()
                        elif not isinstance(action, np.ndarray):
                            raise TypeError(f"动作必须是数组类型, got {type(action)}")

                        # ---- 返回动作 ----
                        action_buf = action.tobytes()
                        if use_lz4:
                            action_buf = lz4.frame.compress(action_buf)

                        await websocket.send(msgpack.packb(
                            {"type": "action_meta", "meta": {"shape": action.shape, "dtype": str(action.dtype)}},
                            use_bin_type=True
                        ))
                        await websocket.send(action_buf)

            except websockets.exceptions.ConnectionClosedOK:
                logger.info(f"Connection closed normally: {websocket.remote_address}")
            except Exception as e:
                logger.exception(f"Error in connection handler: {e}")

        server = await websockets.serve(handler, self.host, self.port, max_size=self.max_size)
        logger.info(f"WebSocket server started at {self.uri}")
        await server.wait_closed()