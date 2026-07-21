import time
import jax
import jax.numpy as jnp
import numpy as np
import h5py
from openpi.models import model as _model
from openpi.policies import droid_policy
from openpi.policies import aloha_policy
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


def print_gpu_memory():
    if jax.default_backend() == 'gpu':
        gpu_device = jax.devices('gpu')[0]
        stats = gpu_device.memory_stats()
        used = stats['bytes_in_use'] / (1024 ** 2)
        total = stats['bytes_limit'] / (1024 ** 2)
        print(f"GPU Memory: {used:.2f} MB / {total:.2f} MB ({used / total * 100:.1f}%)")
    else:
        print("Not running on GPU, memory stats not available")


def convert_to_jax(data):
    if isinstance(data, dict):
        return {k: convert_to_jax(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(convert_to_jax(x) for x in data)
    elif isinstance(data, (str, bool)):
        return data
    else:
        try:
            return jnp.array(data)
        except:
            return data


def benchmark_inference(policy, example, warmup=3, trials=10):
    print("\nRunning warmup...")
    for _ in range(warmup):
        _ = policy.infer(example)

    print("\nRunning benchmark...")
    latencies = []
    for _ in range(trials):
        start_time = time.perf_counter()
        result = policy.infer(example)
        end_time = time.perf_counter()
        latencies.append((end_time - start_time) * 1000)

    avg_latency = sum(latencies) / trials
    min_latency = min(latencies)
    max_latency = max(latencies)
    print(f"\nInference latency (ms) - Avg: {avg_latency:.2f}, Min: {min_latency:.2f}, Max: {max_latency:.2f}")
    return result


def load_example_from_hdf5(hdf5_path, t=0, prompt="fold the clothes on the table") -> dict:
    """从 hdf5 文件中提取第 t 帧 observation 构造 policy 输入"""
    with h5py.File(hdf5_path, "r") as f:
        obs = f["observations"]
        qpos = obs["qpos"][t]  # shape: (14,)
        img_high = obs["images"]["cam_high"][t]  # (480, 640, 3)
        img_left = obs["images"]["cam_left_wrist"][t]
        img_right = obs["images"]["cam_right_wrist"][t]

        # 转换为 channel-first 格式，uint8
        def to_chw(image):
            return np.transpose(image, (2, 0, 1))

        example = {
            "state": qpos.astype(np.float32),
            "images": {
                "cam_high": to_chw(img_high),
                "cam_left_wrist": to_chw(img_left),
                "cam_right_wrist": to_chw(img_right),
            },
            "prompt": prompt,
        }
        return example

def load_ground_truth_actions(hdf5_path):
    with h5py.File(hdf5_path, "r") as f:
        # 这里以 qpos 为真值，取前50帧对比
        qpos = f["observations"]["qpos"][:]  # (N,14)
    return qpos

import matplotlib.pyplot as plt
import os

def plot_combined_qpos(pred_all, gt_all, save_dir, infer_points=None):
    """将多个时间段的预测和真值拼接后，每个 joint 单独画图保存，并标记每次推理点"""
    os.makedirs(save_dir, exist_ok=True)

    # Plot joint 0~5 individually
    for j in range(6):
        plt.figure(figsize=(10, 4))
        plt.plot(pred_all[:, j], '--', label=f'Pi_full_horizon20_joint {j}')
        plt.plot(gt_all[:, j], '-', label=f'Ground truth joint {j}')
        if infer_points is not None:
            for idx, t in enumerate(infer_points):
                plt.axvline(x=t, color='red', linestyle=':', alpha=0.7, label='Inference point' if idx == 0 else None)
        plt.title(f"Predicted vs Ground Truth - Joint {j}")
        plt.xlabel("Timestep")
        plt.ylabel("Joint value")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"qpos_combined_joint_{j}.png"))
        plt.close()

    # Plot gripper (joint 6)
    plt.figure(figsize=(10, 4))
    plt.plot(pred_all[:, 6], '--', label='Pi_full_horizon20 gripper')
    plt.plot(gt_all[:, 6], '-', label='Ground truth gripper')
    if infer_points is not None:
        for idx, t in enumerate(infer_points):
            plt.axvline(x=t, color='red', linestyle=':', alpha=0.7, label='Inference point' if idx == 0 else None)
    plt.title("Predicted vs Ground Truth - Gripper (Joint 6)")
    plt.xlabel("Timestep")
    plt.ylabel("Gripper value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "qpos_combined_gripper.png"))
    plt.close()


def run_combined_inference_and_plot(policy, hdf5_path, timesteps, horizon, save_dir=None, model_name=None):
    all_preds = []
    all_gts = []

    # 自动生成保存目录：同目录下，使用 HDF5 文件名 + "_qpos_plots" + 模型名称（如果提供）
    if save_dir is None:
        base_dir = os.path.dirname(hdf5_path)
        episode_name = os.path.splitext(os.path.basename(hdf5_path))[0]  # "episode_0"
        suffix = f"_qpos_plots"
        if model_name:
            suffix += f"_{model_name}"
        save_dir = os.path.join(base_dir, episode_name + suffix)

    gt_qpos = load_ground_truth_actions(hdf5_path)

    for t in timesteps:
        example = load_example_from_hdf5(hdf5_path, t=t)
        result = policy.infer(example)
        pred_qpos = result["actions"][:horizon]
        gt_slice = gt_qpos[t:t+horizon]
        all_preds.append(pred_qpos)
        all_gts.append(gt_slice)

    pred_all = jnp.concatenate(all_preds, axis=0)
    gt_all = jnp.concatenate(all_gts, axis=0)

    # 计算每次推理点在拼接后的全局索引
    infer_points = [i * horizon for i in range(len(timesteps))]
    plot_combined_qpos(pred_all, gt_all, save_dir, infer_points=infer_points)
    print(f"\nSaved combined qpos plots to directory: {save_dir}")

    # 保存预测动作为 HDF5
    pred_save_path = os.path.join(save_dir, "predicted_qpos.hdf5")
    save_predicted_actions_hdf5(pred_all, pred_save_path)

def save_predicted_actions_hdf5(pred_all, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with h5py.File(save_path, "w") as f:
        obs_group = f.create_group("observations")
        obs_group.create_dataset("qpos", data=np.array(pred_all), compression="gzip")
    print(f"Saved predicted actions to: {save_path}")

# ==== 主流程 ====
# 配置与检查点
config = _config.get_config("pi05_dual_box_full")
# checkpoint_dir = download.maybe_download("/home/lenovo/checkpoints/fuyue_39999")
checkpoint_dir = download.maybe_download("/dev/shm/yzy_20255/openpi/checkpoints/pi05_dual_box_full/chain_1205/40000")

print("Initial memory state:")
print_gpu_memory()

print("\nCreating policy...")
start_create = time.time()
policy = _policy_config.create_trained_policy(config, checkpoint_dir)
create_time = time.time() - start_create
print(f"Policy created in {create_time:.2f} seconds")
print("Memory after policy creation:")
print_gpu_memory()

# === 测试推理时间 ===
example = aloha_policy.make_aloha_example()
result = benchmark_inference(policy, example)

# === 使用HDF5构造输入，得到并比较推理结果 ===
horizon = 20  # 每次推理的步长
timesteps = list(range(0, 300, horizon))

model_name = 'debug_test'

hdf5_path = "/dev/shm/yzy_20255/openpi/offline_infer_hdf5/episode_4801.hdf5"  # 请替换为实际路径
run_combined_inference_and_plot(policy, hdf5_path, timesteps, horizon, model_name)

# 清理
del policy
print("\nMemory after policy deletion:")
print_gpu_memory()
