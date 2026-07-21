import argparse
import json
import os
import pathlib
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from yzy_roban_piper_fk import actions_to_ee_positions
from yzy_roban_piper_fk import plot_ee_trajectory_3d
from yzy_roban_piper_fk import save_interactive_ee_trajectory_html

from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


CONFIG_NAME = "roban_bowl_nero"
DATASET_DIR = pathlib.Path("/mnt/data/7_axis_Lerobot_collected_data/nero_leader_follower_task1_20260617_v1")
CHECKPOINT_DIR = pathlib.Path(
    "/mnt/data/yuzhenyang/pi0_adapt_cobot_magic/roban/model/openpi/checkpoints/"
    "roban_bowl_nero/roban_bowl_nero_0623_ppu_4gpu_bs64/10000"
)
OUTPUT_DIR = pathlib.Path(__file__).resolve().parent / "result"
ACTION_DIM = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-index", type=int, default=0, help="Episode index in the 100-episode LeRobot dataset.")
    parser.add_argument("--infer-stride", type=int, default=24, help="Timestep stride between inference triggers.")
    parser.add_argument("--max-inference-points", type=int, default=None, help="Optional cap for quick debugging.")
    return parser.parse_args()


def load_episode_info(dataset_dir: pathlib.Path) -> list[dict]:
    episodes_path = dataset_dir / "meta" / "episodes.jsonl"
    with episodes_path.open() as f:
        return [json.loads(line) for line in f]


def episode_start_index(episodes: list[dict], episode_index: int) -> int:
    return sum(int(ep["length"]) for ep in episodes[:episode_index])


def load_episode_actions(dataset_dir: pathlib.Path, episode_index: int) -> np.ndarray:
    parquet_path = dataset_dir / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet"
    df = pd.read_parquet(parquet_path, columns=["action"])
    return np.stack(df["action"].to_numpy()).astype(np.float32)


def make_trigger_timesteps(episode_len: int, horizon: int, stride: int, max_points: int | None) -> list[int]:
    last_start = max(0, episode_len - horizon)
    triggers = list(range(0, last_start + 1, stride))
    if triggers[-1] != last_start:
        triggers.append(last_start)
    if max_points is not None:
        triggers = triggers[:max_points]
    return triggers


def _scale_points(
    x_values: np.ndarray,
    y_values: np.ndarray,
    box: tuple[int, int, int, int],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> list[tuple[int, int] | None]:
    left, top, right, bottom = box
    x_denom = max(x_max - x_min, 1e-6)
    y_denom = max(y_max - y_min, 1e-6)
    points = []
    for x_value, y_value in zip(x_values, y_values):
        if not np.isfinite(y_value):
            points.append(None)
            continue
        x = left + ((x_value - x_min) / x_denom) * (right - left)
        y = bottom - ((y_value - y_min) / y_denom) * (bottom - top)
        points.append((int(x), int(y)))
    return points


def _draw_polyline(draw: ImageDraw.ImageDraw, points: list[tuple[int, int] | None], fill: tuple[int, int, int]) -> None:
    segment = []
    for point in points + [None]:
        if point is None:
            if len(segment) >= 2:
                draw.line(segment, fill=fill, width=3)
            segment = []
        else:
            segment.append(point)


def _draw_dashed_polyline(draw: ImageDraw.ImageDraw, points: list[tuple[int, int] | None], fill: tuple[int, int, int]) -> None:
    for i in range(len(points) - 1):
        p0, p1 = points[i], points[i + 1]
        if p0 is None or p1 is None:
            continue
        if i % 2 == 0:
            draw.line([p0, p1], fill=fill, width=3)


def _draw_vertical_dotted_line(draw: ImageDraw.ImageDraw, x: int, top: int, bottom: int, fill: tuple[int, int, int]) -> None:
    y = top
    while y < bottom:
        draw.line([(x, y), (x, min(y + 8, bottom))], fill=fill, width=2)
        y += 16


def _draw_rotated_text(img: Image.Image, text: str, position: tuple[int, int], font: ImageFont.ImageFont) -> None:
    text_bbox = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    layer = Image.new("RGBA", (text_w + 8, text_h + 8), (255, 255, 255, 0))
    layer_draw = ImageDraw.Draw(layer)
    layer_draw.text((4, 4), text, fill=(35, 35, 35), font=font)
    rotated = layer.rotate(90, expand=True)
    img.paste(rotated, position, rotated)


def save_line_plot(
    pred: np.ndarray,
    gt: np.ndarray,
    inference_timesteps: list[int],
    title: str,
    y_label: str,
    save_path: pathlib.Path,
) -> None:
    width, height = 1280, 560
    left, top, right, bottom = 110, 72, width - 44, height - 92
    plot_box = (left, top, right, bottom)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    x_values = np.arange(len(gt))
    finite_pred = pred[np.isfinite(pred)]
    y_candidates = [np.min(gt), np.max(gt)]
    if finite_pred.size:
        y_candidates.extend([np.min(finite_pred), np.max(finite_pred)])
    y_min = float(min(y_candidates))
    y_max = float(max(y_candidates))
    y_pad = max((y_max - y_min) * 0.08, 1e-3)
    y_min -= y_pad
    y_max += y_pad
    x_min = -max(len(gt) * 0.02, 1.0)
    x_max = len(gt) - 1 + max(len(gt) * 0.02, 1.0)

    draw.rectangle(plot_box, outline=(185, 185, 185), width=1)

    for i in range(5):
        frac = i / 4
        y = int(top + frac * (bottom - top))
        value = y_max - frac * (y_max - y_min)
        draw.line([(left, y), (right, y)], fill=(230, 230, 230), width=1)
        draw.text((12, y - 7), f"{value:.3f}", fill=(80, 80, 80), font=font)

    for value in np.linspace(0, len(gt) - 1, 7):
        x = int(left + ((value - x_min) / max(x_max - x_min, 1e-6)) * (right - left))
        draw.line([(x, top), (x, bottom)], fill=(232, 232, 232), width=1)
        draw.text((x - 12, bottom + 10), f"{int(round(value))}", fill=(80, 80, 80), font=font)

    for timestep in inference_timesteps:
        x = int(left + ((timestep - x_min) / max(x_max - x_min, 1e-6)) * (right - left))
        _draw_vertical_dotted_line(draw, x, top, bottom, (255, 72, 72))

    pred_points = _scale_points(x_values, pred, plot_box, x_min, x_max, y_min, y_max)
    gt_points = _scale_points(x_values, gt, plot_box, x_min, x_max, y_min, y_max)
    _draw_dashed_polyline(draw, pred_points, (31, 119, 180))
    _draw_polyline(draw, gt_points, (255, 127, 14))

    title_w = draw.textlength(title, font=font)
    draw.text(((width - title_w) // 2, 24), title, fill=(20, 20, 20), font=font)
    draw.text(((width - 56) // 2, height - 36), "Timestep", fill=(35, 35, 35), font=font)
    _draw_rotated_text(img, y_label, (36, top + (bottom - top) // 2 - 52), font)

    legend_x, legend_y = left + 430, top + 150
    _draw_dashed_polyline(draw, [(legend_x, legend_y), (legend_x + 56, legend_y)], (31, 119, 180))
    draw.text((legend_x + 68, legend_y - 7), "Prediction", fill=(35, 35, 35), font=font)
    draw.line([(legend_x, legend_y + 28), (legend_x + 56, legend_y + 28)], fill=(255, 127, 14), width=3)
    draw.text((legend_x + 68, legend_y + 21), "Ground truth", fill=(35, 35, 35), font=font)
    _draw_vertical_dotted_line(draw, legend_x + 28, legend_y + 48, legend_y + 78, (255, 72, 72))
    draw.text((legend_x + 68, legend_y + 52), "Inference point", fill=(35, 35, 35), font=font)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(save_path)


def plot_actions(pred_actions: np.ndarray, gt_actions: np.ndarray, inference_timesteps: list[int], save_dir: pathlib.Path) -> None:
    for joint_idx in range(ACTION_DIM):
        name = f"Gripper (Joint {joint_idx})" if joint_idx == ACTION_DIM - 1 else f"Joint {joint_idx}"
        title = f"Predicted vs Ground Truth - {name}"
        y_label = "Gripper value" if joint_idx == ACTION_DIM - 1 else f"Joint {joint_idx} value"
        filename = "qpos_combined_gripper.png" if joint_idx == ACTION_DIM - 1 else f"qpos_combined_joint_{joint_idx}.png"
        save_line_plot(pred_actions[:, joint_idx], gt_actions[:, joint_idx], inference_timesteps, title, y_label, save_dir / filename)


def plot_endpose_trajectory(pred_actions: np.ndarray, gt_actions: np.ndarray, save_dir: pathlib.Path) -> None:
    pred_positions = actions_to_ee_positions(pred_actions)
    gt_positions = actions_to_ee_positions(gt_actions)
    plot_ee_trajectory_3d(
        pred_positions,
        gt_positions,
        save_dir / "endpose_3d_trajectory.png",
        title="End-Effector 3D Trajectory - Prediction vs Ground Truth",
    )
    save_interactive_ee_trajectory_html(
        pred_positions,
        gt_positions,
        save_dir / "endpose_3d_trajectory.html",
        title="End-Effector 3D Trajectory - Prediction vs Ground Truth",
    )


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    config = _config.get_config(CONFIG_NAME)
    data_config = config.data.create(config.assets_dirs, config.model)
    episodes = load_episode_info(DATASET_DIR)

    if args.sample_index < 0 or args.sample_index >= len(episodes):
        raise ValueError(f"--sample-index must be in [0, {len(episodes) - 1}], got {args.sample_index}")

    horizon = config.model.action_horizon
    infer_stride = args.infer_stride or horizon
    episode = episodes[args.sample_index]
    episode_len = int(episode["length"])
    global_start = episode_start_index(episodes, args.sample_index)
    gt_actions = load_episode_actions(DATASET_DIR, args.sample_index)[:, :ACTION_DIM]
    trigger_timesteps = make_trigger_timesteps(episode_len, horizon, infer_stride, args.max_inference_points)

    print(f"config={CONFIG_NAME}")
    print(f"checkpoint={CHECKPOINT_DIR}")
    print(f"dataset={data_config.repo_id_list or data_config.repo_id}")
    print(f"action_horizon={horizon}")
    print(f"episode_index={args.sample_index}")
    print(f"episode_len={episode_len}")
    print(f"global_start_frame={global_start}")
    print(f"infer_stride={infer_stride}")
    print(f"inference_points={trigger_timesteps}")
    print(f"gt_actions_shape={gt_actions.shape}")

    raw_dataset = _data_loader.create_torch_dataset(data_config, horizon, config.model)
    print(f"dataset_len={len(raw_dataset)}")

    policy = _policy_config.create_trained_policy(
        config,
        CHECKPOINT_DIR,
        repack_transforms=data_config.repack_transforms,
    )

    pred_actions = np.full((episode_len, ACTION_DIM), np.nan, dtype=np.float32)
    for local_t in trigger_timesteps:
        sample = raw_dataset[global_start + local_t]
        start = time.perf_counter()
        result = policy.infer(sample)
        elapsed = time.perf_counter() - start
        chunk = np.asarray(result["actions"])[:, :ACTION_DIM]
        end = min(local_t + len(chunk), episode_len)
        pred_actions[local_t:end] = chunk[: end - local_t]
        print(f"infer_timestep={local_t} global_frame={global_start + local_t} infer_seconds={elapsed:.3f}")

    plot_actions(pred_actions, gt_actions, trigger_timesteps, OUTPUT_DIR)
    plot_endpose_trajectory(pred_actions, gt_actions, OUTPUT_DIR)
    print(f"saved_plots={OUTPUT_DIR}")


if __name__ == "__main__":
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
    main()
