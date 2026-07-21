# Roban Nero 8DoF 同步推理

这套代码是 `roban_bowl_nero` 的同步真机推理运行时，不使用动作前缀/RTC。所有默认配置集中在 `sync_inference_config.yml`，命令行参数仍可以覆盖 yml 中的同名配置。

控制链路：

```text
yzy_nero_control_process.py
  -> NeroRobotAdapter.capture_observation()
  -> WebSocket
  -> yzy_model_inference_process.py
  -> OpenPI policy.infer()
  -> WebSocket
  -> NeroRobotAdapter.send_action()
  -> arm.move_j(joints) + gripper.move_gripper_m(...)
```

动作布局保持 8D：

- 前 7 维：Nero 7 轴关节角，单位 rad，通过 `move_j(joints)` 纯位控下发。
- 第 8 维：AGX gripper 夹爪宽度，单位 m，通过 `move_gripper_m(value=width, force=...)` 下发。

## 1. 配置文件

默认配置文件：

```bash
/home/roban/yzy_ws/infer/roban_8dof/sync/sync_inference_config.yml
```

关键配置：

- `openpi_root`：OpenPI 工程根目录，控制端和模型服务都会用它导入 `openpi` / `openpi_client`。
- `model_config_name`：训练配置名，例如 `roban_bowl_nero`。
- `checkpoint_dir`：加载的 checkpoint 路径。
- `host` / `port`：模型 WebSocket 服务地址。
- `nero_can_channel`：Nero CAN 通道，默认 `can0`。
- `nero_speed_percent`：`move_j` 纯位控速度百分比，默认 `100`。
- `gripper_force`：夹爪目标力，默认 `2.0`。
- `camera_enabled`：是否连接 top/wrist RealSense 相机。
- `top_camera_serial` / `wrist_camera_serial`：top 和 wrist 相机序列号。
- `prompt` / `default_prompt`：发送给 OpenPI policy 的语言指令。
- `fps`：控制端动作发送频率。
- `lookahead`：同步推理中执行多少步后重新采集观测并请求下一段 action chunk。
- `dry_run`：是否只打印动作，不下发真机。
- `start_prompt`：连接机器人后是否等待按 Enter 再开始推理。

当前默认验证配置：

```text
openpi_root: /home/roban/yzy_ws/openpi
checkpoint_dir: /home/roban/yzy_ws/checkpoints/wortc/20000
```

## 2. 启动模型服务

```bash
cd /home/roban/yzy_ws/infer/roban_8dof/sync

python3 yzy_model_inference_process.py --config sync_inference_config.yml
```

## 3. 先 dry-run 控制端

dry-run 会真实读取 Nero 关节和相机观测、请求模型推理，但不会下发 `move_j` 或夹爪命令。

```bash
cd /home/roban/yzy_ws/infer/roban_8dof/sync

python3 yzy_nero_control_process.py \
  --config sync_inference_config.yml \
  --fps 5 \
  --num-chunks 1 \
  --lookahead 1 \
  --dry-run
```

也可以直接运行：

```bash
./run_dry_example.sh
```

## 4. 小步真实下发

确认 dry-run 的 observation/action shape 都正常后，再去掉 `--dry-run`。同步版固定使用 Nero 纯位控 `move_j`，不会调用 `move_js`。

```bash
python3 yzy_nero_control_process.py \
  --config sync_inference_config.yml \
  --fps 5 \
  --num-chunks 1 \
  --lookahead 1
```

稳定后可以只使用 yml 默认值持续运行：

```bash
python3 yzy_nero_control_process.py --config sync_inference_config.yml
```

## 关键映射

- `observation.images.top` -> `image_tools.resize_with_pad(...)` -> OpenPI `images.cam_high`
- `observation.images.wrist` -> `image_tools.resize_with_pad(...)` -> OpenPI `images.cam_left_wrist`
- `observation.state` -> OpenPI `state`
- OpenPI `actions[:, :7]` -> `arm.move_j(joints)`
- OpenPI `actions[:, 7]` -> `gripper.move_gripper_m(value=width, force=2.0)`

运行中按 `r` 会暂停下发、清空 action buffer、调用 `arm.move_j([0]*7)` 回零，并发送安全夹爪宽度，然后自动恢复。
