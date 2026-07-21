#!/usr/bin/env python3
# model_inference_process.py

import numpy as np
import torch
import asyncio
import websockets
import json
import time
from openpi.training import config as _config
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from yzy_websocket_interface import WebSocketInterface

class ModelInferenceProcess:
    def __init__(self):
        self.policy = None
        self.ws_interface = WebSocketInterface()
        self.load_model()
        print("Model loaded successfully")
        
    def load_model(self):
        checkpoint_dir = download.maybe_download("/home/agilex/checkpoints/0312/30000")  # 模型加载路径
        config = _config.get_config("pi05_dual_box_full")
        # checkpoint_dir = download.maybe_download("/home/agilex/checkpoints/multi_task/1210/120000")  # 模型加载路径
        # checkpoint_dir = download.maybe_download("/home/agilex/checkpoints/multi_task/1217/220000")  # 模型加载路径

        # config = _config.get_config("pi05_pickplace")

        self.policy = _policy_config.create_trained_policy(config, checkpoint_dir)
        
    async def inference_callback(self, observation):
        """处理观测数据并返回动作"""
        start_time = time.time()
        
        # 准备输入数据（ndarray格式）
        input = {
            "state": observation["state"],
            "images": {
                k: v
                for k, v in observation["images"].items()
            },
            "prompt": observation["prompt"]
        }
        
        # 模型推理
        with torch.no_grad():
            result = self.policy.infer(input)
        
        # 提取动作数据
        if isinstance(result, dict) and 'actions' in result:
            actions = result['actions']  # 直接使用 NumPy 数组
        else:
            # 如果返回格式意外，尝试其他处理方式
            if isinstance(result, torch.Tensor):
                actions = result.cpu().numpy()
                print("actions type torch.Tensor")
            elif isinstance(result, np.ndarray):
                actions = result
                print("actions type np.ndarray")
            else:
                raise TypeError(f"无法处理模型返回类型: {type(result)}")
        
        # 记录推理时间
        inference_time = time.time() - start_time
        print(f"Inference completed in {inference_time:.3f}s")
        return actions
    
    async def run(self):
        """启动WebSocket服务器并处理请求"""
        print("Starting WebSocket server...")
        try:
            await self.ws_interface.start_server(self.inference_callback)
            print("WebSocket server started and running")
        except Exception as e:
            print(f"Error starting server: {e}")
            raise

if __name__ == '__main__':
    print("=" * 50)
    print("PI Model Inference Service")
    print("=" * 50)
    
    inference_process = ModelInferenceProcess()
    
    print("\nService is now running. Press Ctrl+C to stop.\n")
    
    try:
        asyncio.run(inference_process.run())
    except KeyboardInterrupt:
        print("\nService stopped by user")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
