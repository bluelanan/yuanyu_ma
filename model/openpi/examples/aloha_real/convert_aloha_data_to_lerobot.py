"""
Script to convert Aloha hdf5 data to the LeRobot dataset v2.0 format,
支持同一文件夹内多条不同任务数据，根据 prompt.txt(优先) 和 特殊任务映射表 自动分配 task。
支持断点续传：已处理的 episode 会记录，下次运行自动跳过。
"""

import dataclasses
from pathlib import Path
import shutil
from typing import Literal

import h5py
from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

import numpy as np
import torch
import tqdm
import tyro

# ================== 配置 ==================
@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True  # True将每个episode的图像序列编码为mp4;False将每个episode的图像帧保存为PNG图像
    tolerance_s: float = 0.0001
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None

DEFAULT_DATASET_CONFIG = DatasetConfig()
BAD_EPISODES_FILE = "bad_episodes.txt"

# ================== 特殊任务映射表 ==================
EPISODE_TASK_MAP = [
    (3457, 3462, "Fold the box, then place the eggplant inside."),
    (3540, 3544, "First fold the box, then add the eggplant to it."),

    (3510, 3514, "Fold the box and put the yellow block inside."),
    (3530, 3534, "Fold the box and place the orange block inside."),
    (3469, 3474, "Fold the box and put the orange block inside."),
    (3475, 3480, "Fold the box and place the green block inside."),
    (3535, 3539, "Fold the box and add the green block into it."),
    (3675, 3678, "Fold the box and put the green block inside."),

    (3481, 3486, "Fold the box and place the lantern inside."),

    (3487, 3491, "Fold the box and put the apple inside."),
    (3560, 3565, "Fold the box and place the apple inside."),
    (3667, 3670, "Fold the box, then put the apple into it."),
    (3715, 3724, "Fold the box and place the apple inside."),

    (3498, 3503, "Fold the box and put the mango inside."),
    (3520, 3524, "Fold the box and add the mango into it."),
    (3679, 3682, "Fold the box and place the mango inside."),
    (3693, 3698, "Fold the box and put the mango into it."),
    (3705, 3714, "Fold the box and place the mango inside."),

    (3504, 3509, "Fold the box and put the tomato inside."),

    (3515, 3519, "Fold the box and place the pepper inside."),
    (3581, 3585, "Fold the box and put the pepper inside."),

    (3525, 3529, "Fold the box and add the baozi into it."),
    (3671, 3674, "Fold the box and place the baozi inside."),

    (3545, 3549, "Fold the box and put the sandbag inside."),
    (3463, 3468, "Fold the box and add the sandbag into it."),

    (3555, 3559, "Fold the box and put the banana inside."),
    (3586, 3591, "Fold the box and place the banana inside."),

    (3632, 3637, "Fold the box and put the phone inside."),
    (3638, 3646, "Fold the box and place the phone inside."),
    (3566, 3580, "Fold the box and put the phone into it."),
    (3657, 3666, "Fold the box and add the phone into it."),
    (3683, 3686, "Fold the box and put the phone inside."),
    (3725, 3734, "Fold the box and place the phone inside."),

    (3647, 3656, "Fold the box and put the earbuds case inside."),
    (3687, 3692, "Fold the box and add the earbuds case into it."),
    (3699, 3704, "Fold the box and place the earbuds case inside."),

    (3492, 3497, "Fold the box and put the onion inside."),
    (3735, 3744, "Fold the box and place the onion inside."),

    (3865, 3884, "Pick up the yellow block."),
    (3885, 3904, "Lift the tomato."),
    (3905, 3924, "Pick up the orange block."),
    (3925, 3944, "Grab the banana."),
    (3945, 3964, "Pick up the mango."),
    (3965, 3984, "Lift the lantern."),
    (3985, 4004, "Pick up the apple."),
    (4005, 4024, "Lift the earbuds."),
    (4025, 4044, "Pick up the eggplant."),

    (4919, 4928, "Fold the box and put the earbuds case inside."),
    (4929, 4938, "Fold the box and put the orange into the box."),
    (4939, 4948, "Fold the box and put the green block into the box."),
    (4949, 4958, "Fold the box and put the mango into the box."),
    (4959, 4968, "Fold the box and put the apple into the box."),
    (4969, 4978, "Fold the box and put the eggplant into the box."),
    (4979, 4988, "Fold the box and put the watch into the box."),
    (4989, 4998, "Fold the box and put the phone into the box."),
    (4999, 5008, "Fold the box and put the yellow block into the box."),
    (5009, 5018, "Fold the box and put the orange into the box."),
    (5019, 5028, "Fold the box and put the green block into the box."),
    (5029, 5038, "Fold the box and put the mango into the box."),
    (5039, 5048, "Fold the box and put the apple into the box."),
    (5049, 5058, "Fold the box and put the watch into the box."),
    (5059, 5068, "Fold the box and put the phone into the box."),
    (5069, 5078, "Fold the box and put the yellow block into the box."),
    (5079, 5088, "Fold the box and put the green block into the box."),
    (5089, 5098, "Fold the box and put the mango into the box."),
    (5099, 5108, "Fold the box and put the apple into the box."),
    (5109, 5118, "Fold the box and put the eggplant into the box."),
    (5119, 5128, "Fold the box and put the watch into the box."),
    (5129, 5138, "Fold the box and put the phone into the box."),

    (5139, 5149, "Fold the box and put the apple inside."),
    (5150, 5159, "Fold the box and put the mango inside."),
    (5160, 5169, "Fold the box and put the earbuds inside."),
    (5170, 5179, "Fold the box and put the green block inside."),
    (5180, 5189, "Fold the box and put the apple into the box."),

    (5190, 5201, "Fold the box and put the earbuds into the box."),
    (5202, 5211, "Fold the box and add the watch into it."),

    (5212, 5231, "Fold the box and put the mango inside."),
    (5232, 5251, "Fold the box and add the apple into it."),
    (5252, 5261, "Fold the box and place the phone inside."),

    (5262, 5277, "Fold the box and put the watch inside."),
    (5278, 5293, "Fold the box and add the earbuds into it."),
    (5294, 5311, "Fold the box and put the yellow into it."),

    (5312, 5331, "Fold the box and place the green block inside."),
    (5332, 5351, "Fold the box and place the phone into it."),
    (5352, 5371, "Fold the box and put the earbuds inside."),
    (5372, 5383, "Fold the box and grasp the phone inside."),
    (5384, 5403, "Fold the box and pick the apple inside."),
    (5404, 5423, "Fold the box and grasp the mango inside."),
    (5424, 5443, "Fold the box and grasp the phone inside."),
    (5444, 5463, "Fold the box and put the yellow block inside."),
]

def get_task_by_episode(ep_index: int) -> str:
    for start, end, task_name in EPISODE_TASK_MAP:
        if start <= ep_index <= end:
            return task_name
    return "Fold the box and place mooncakes, chains, or any items inside."

# ================== 读取 prompt.txt 映射 ==================
def load_prompt_mapping(raw_dir: Path) -> dict[int, str]:
    prompt_file = raw_dir / "prompt.txt"
    mapping = {}
    if not prompt_file.exists():
        print(f"[警告] 未找到 {prompt_file}，将全部使用特殊任务映射表。")
        return mapping
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                idx_str, task = line.split(" ", 1)
                mapping[int(idx_str)] = task.strip()
            except ValueError:
                print(f"[警告] prompt.txt 中存在格式错误行: {line}")
    print(f"[信息] 从 prompt.txt 中读取 {len(mapping)} 条任务映射。")
    return mapping

# ================== 辅助函数 ==================
def has_velocity(hdf5_files: list[Path]) -> bool:
    return True  # Dataset 永远包含 velocity

def has_effort(hdf5_files: list[Path]) -> bool:
    return True  # Dataset 永远包含 effort

def get_cameras(hdf5_files: list[Path]) -> list[str]:
    if not hdf5_files: return []
    try:
        with h5py.File(hdf5_files[0], "r") as ep:
            return [key for key in ep["/observations/images"].keys() if "depth" not in key]
    except:
        return ["cam_high", "cam_left_wrist", "cam_right_wrist"]

def record_bad_episode(repo_path: Path, ep_number: int, reason: str):
    record_file = repo_path / BAD_EPISODES_FILE
    with open(record_file, "a") as f:
        f.write(f"{ep_number}: {reason}\n")

# ================== 创建空 dataset ==================
def create_empty_dataset(
    repo_id: str,
    robot_type: str,
    mode: Literal["video","image"]="image",
    *,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> LeRobotDataset:
    motors = [
        "right_waist","right_shoulder","right_elbow","right_forearm_roll","right_wrist_angle","right_wrist_rotate","right_gripper",
        "left_waist","left_shoulder","left_elbow","left_forearm_roll","left_wrist_angle","left_wrist_rotate","left_gripper",
    ]
    cameras = ["cam_high","cam_left_wrist","cam_right_wrist"]
    features = {
        "observation.state":{"dtype":"float32","shape":(len(motors),),"names":[motors]},
        "action":{"dtype":"float32","shape":(len(motors),),"names":[motors]},
        "observation.velocity":{"dtype":"float32","shape":(len(motors),),"names":[motors]},
        "observation.effort":{"dtype":"float32","shape":(len(motors),),"names":[motors]},
    }
    for cam in cameras:
        features[f"observation.images.{cam}"] = {"dtype":mode,"shape":(3,480,640),"names":["channels","height","width"]}
    if Path(HF_LEROBOT_HOME / repo_id).exists():
        shutil.rmtree(HF_LEROBOT_HOME / repo_id)
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=15,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )

# ================== 加载原始 hdf5 ==================
def load_raw_images_per_camera(ep: h5py.File, cameras: list[str]) -> dict[str,np.ndarray]:
    imgs_per_cam = {}
    for camera in cameras:
        uncompressed = ep[f"/observations/images/{camera}"].ndim == 4
        if uncompressed:
            imgs_array = ep[f"/observations/images/{camera}"][:]
        else:
            import cv2
            imgs_array = [cv2.cvtColor(cv2.imdecode(data,1),cv2.COLOR_BGR2RGB) for data in ep[f"/observations/images/{camera}"]]
            imgs_array = np.array(imgs_array)
        imgs_per_cam[camera] = imgs_array
    return imgs_per_cam

def load_raw_episode_data(ep_path: Path):
    with h5py.File(ep_path,"r") as ep:
        if "/observations/qvel" not in ep:
            raise ValueError("缺少 qvel")
        if "/observations/effort" not in ep:
            raise ValueError("缺少 effort")
        state = torch.from_numpy(ep["/observations/qpos"][:])
        action = torch.from_numpy(ep["/action"][:])
        velocity = torch.from_numpy(ep["/observations/qvel"][:])
        effort = torch.from_numpy(ep["/observations/effort"][:])
        ep_index = int(ep_path.stem.split("_")[1])
        imgs_per_cam = load_raw_images_per_camera(ep, ["cam_high","cam_left_wrist","cam_right_wrist"])
    return imgs_per_cam, state, action, velocity, effort, ep_index

# ================== 断点续传记录 ==================
def load_processed_episodes(repo_path: Path) -> set[int]:
    record_file = repo_path / "processed_episodes.txt"
    if not record_file.exists(): return set()
    with open(record_file,"r") as f:
        return set(int(line.strip()) for line in f if line.strip())

def save_processed_episode(repo_path: Path, ep_number: int):
    record_file = repo_path / "processed_episodes.txt"
    with open(record_file,"a") as f:
        f.write(f"{ep_number}\n")

# ================== 分批处理 + 断点续传 ==================
def populate_dataset_batch_resume(
    dataset: LeRobotDataset,
    hdf5_files: list[Path],
    prompt_mapping: dict[int,str],
    repo_path: Path,
    batch_size: int = 100,
):  
    processed_episodes = load_processed_episodes(repo_path)
    total_files = len(hdf5_files)
    for start in range(0, total_files, batch_size):
        end = min(start + batch_size, total_files)
        batch_files = hdf5_files[start:end]
        print(f"\n[INFO] 处理 batch {start}-{end-1}")
        for ep_path in batch_files:
            try:
                ep_number = int(ep_path.stem.split("_")[1])
            except Exception as e:
                print(f"[警告] 文件名解析失败 {ep_path.name}: {e}")
                continue

            if ep_number in processed_episodes:
                print(f"[跳过] episode_{ep_number} 已处理")
                continue

            print(f"[INFO] 正在处理文件: {ep_path.name}  (episode {ep_number})")  

            try:
                imgs_per_cam, state, action, velocity, effort, _ = load_raw_episode_data(ep_path)
            except Exception as e:
                print(f"[跳过] episode_{ep_number} 无效: {e}")
                record_bad_episode(repo_path, ep_number, str(e))
                continue

            task = prompt_mapping.get(ep_number, get_task_by_episode(ep_number))

            for i in range(state.shape[0]):
                frame = {
                    "observation.state": state[i],
                    "action": action[i],
                    "task": task,
                    "observation.velocity": velocity[i],
                    "observation.effort": effort[i],
                }
                for cam, imgs in imgs_per_cam.items():
                    frame[f"observation.images.{cam}"] = imgs[i]

                try:
                    dataset.add_frame(frame)
                except Exception as e:
                    print(f"[跳过] episode_{ep_number} 第{i}帧错误: {e}")
                    record_bad_episode(repo_path, ep_number, f"frame {i} error: {e}")
                    break

            dataset.save_episode()
            save_processed_episode(repo_path, ep_number)

        print(f"[INFO] 完成 batch {start}-{end-1}")

# ================== 主函数 ==================
def port_aloha(
    raw_dir: Path,
    repo_id: str,
    *,
    push_to_hub: bool=False,
    is_mobile: bool=False,
    mode: Literal["video","image"]="image",
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    batch_size: int=100,
):
    if not raw_dir.exists():
        raise ValueError(f"{raw_dir} 不存在")
    hdf5_files = sorted(raw_dir.glob("episode_*.hdf5"))
    if not hdf5_files:
        raise ValueError("未找到任何 episode_*.hdf5 文件")
    
    prompt_mapping = load_prompt_mapping(raw_dir)
    print(f"数据特性: velocity=True, effort=True")

    repo_path = HF_LEROBOT_HOME / repo_id

    # Dataset 创建或 resume
    if repo_path.exists():
        print(f"[INFO] Dataset {repo_id} 已存在，启用 resume 模式。")
        dataset = LeRobotDataset(repo_id)
    else:
        print(f"[INFO] Dataset {repo_id} 不存在，创建新 dataset。")
        dataset = create_empty_dataset(
            repo_id,
            robot_type="mobile_aloha" if is_mobile else "aloha",
            mode=mode,
            dataset_config=dataset_config,
        )

    populate_dataset_batch_resume(
        dataset,
        hdf5_files,
        prompt_mapping,
        repo_path,
        batch_size=batch_size
    )
    
    if push_to_hub:
        dataset.push_to_hub()

if __name__ == "__main__":
    tyro.cli(port_aloha)
