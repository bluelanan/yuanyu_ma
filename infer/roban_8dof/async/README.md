# Roban Nero 8DoF 异步推理

这个目录是 `roban_bowl_nero` 的异步真机推理运行时。机械臂是 8 维动作布局：

- 前 7 维：Nero 7 轴关节角
- 第 8 维：AGX gripper 夹爪宽度

异步版本把模型推理和真机控制解耦：模型服务通过 WebSocket 返回 action chunk，控制端按固定 `fps` 从当前轨迹中采样并发送给 Nero。

## 环境准备

进入 async 目录：

```bash
cd /home/roban/yzy_ws/infer/roban_8dof/async
```

安装 Nero 第三方库：

```bash
pip install -e ~/yp_ws/src/roban_robot/third_party/pyAgxArm/
```

确认 OpenPI 相关依赖、`pyrealsense2`、`numpy`、`torch` 等运行环境已经可用。模型服务和控制端的默认配置都来自 `async_inference_config.yml`，命令行参数可以覆盖 yml 中的同名配置。

## 启动方式

先启动模型 WebSocket 服务：

```bash
python3 yzy_model_inference_process.py --config async_inference_config.yml
```

再启动 Nero 控制端：

```bash
python3 yzy_nero_control_process.py --config async_inference_config.yml
```

真机前建议先 dry-run，只推理和打印动作，不发送给 Nero：

```bash
python3 yzy_nero_control_process.py \
  --config async_inference_config.yml \
  --fps 5 \
  --inference-check-hz 10 \
  --num-chunks 3 \
  --dry-run
```

也可以直接运行示例脚本：

```bash
./run_dry_example.sh
```

## 关键配置

`async_inference_config.yml` 中常用项：

- `openpi_root`：OpenPI 工程根目录，用于导入模型代码和 client。
- `model_config_name`：训练配置名，例如 `roban_bowl_nero`。
- `checkpoint_dir`：加载的 checkpoint 路径。
- `host` / `port`：模型 WebSocket 服务地址。
- `nero_can_channel`：Nero CAN 通道，默认 `can0`。
- `nero_motion_api`：Nero 发送关节目标的 API，可选 `move_j` 或 `move_js`。
- `nero_enable_timeout`：启动时等待 Nero `enable()` 的超时时间。
- `nero_speed_percent`：Nero 运动速度百分比。
- `gripper_enabled`：是否启用 AGX gripper。
- `gripper_min_width` / `gripper_max_width`：第 8 维 action 映射到夹爪宽度后的限幅。
- `home_joint_positions`：按 `r` 平滑归位时的 7 轴目标位置，当前来自 20260623/24/25 三个数据集共 515 条 episode 首帧 `observation.state` 的加权均值。
- `home_gripper_width`：按 `r` 归位结束时的夹爪宽度，同样来自首帧均值。
- `reset_open_gripper_width`：按 `r` 后最开始先打开夹爪的宽度；设为 `null` 时使用 `gripper_max_width`。
- `home_duration_sec`：按 `r` 平滑归位的插值耗时。
- `camera_enabled`：是否直接连接 RealSense 相机。
- `top_camera_serial` / `wrist_camera_serial`：top 和 wrist 相机序列号。
- `prompt`：发送给 OpenPI policy 的语言指令。
- `fps`：控制端动作发送频率。
- `trigger_remaining_steps`：当前 action chunk 剩余多少步时触发后台推理刷新。
- `action_prefix_steps`：发送给模型的 action prefix 最大步数，不要超过训练时的 `action_prefix_len`；模型服务启动时会预热 `0..action_prefix_steps` 的编译签名。

当前默认验证配置：

```text
openpi_root: /home/roban/yzy_ws/openpi_action_prefix
checkpoint_dir: /home/roban/yzy_ws/checkpoints/rtc/20000
```

## 运行行为

- 控制端启动后会连接 Nero、启用机械臂、初始化夹爪和相机。
- 如果 `start_prompt` 为 `true`，连接完成后需要按 Enter 才会开始推理。
- 控制循环按 `fps` 直接执行当前 action buffer 对应的离散 step，不做 chunk 内线性插值。
- 推理循环在后台刷新下一段 action chunk，并用普通 action prefix 把即将执行的旧轨迹片段传给模型。
- action prefix 步数会根据上一轮完整 prefix 请求耗时估算：`ceil(elapsed_s * fps) + 1`，再限制到 `1..action_prefix_steps`。
- `r`：暂停发送、清空当前轨迹、先打开夹爪，再让 Nero 平滑归位，然后恢复推理。
- `q`：停止控制端。

## R 键平滑归位

按下 `r` 后，控制端会执行 `_smooth_home()`：

1. 设置 `pause_event`，暂停正常控制循环。
2. 清空当前 active trajectory、action prefix context、上一条命令和上一轮 prefix 耗时估计。
3. 递增内部的 `reset_generation`，让已经发出去但还没有返回的旧推理结果失效。
4. 先把夹爪打开到 `reset_open_gripper_width`；如果该值为 `null`，就打开到 `gripper_max_width`。
5. 读取 Nero 当前 7 轴关节角。
6. 用 smoothstep 插值从当前关节角移动到 `home_joint_positions`：

```python
alpha = 3.0 * t**2 - 2.0 * t**3
```

7. 夹爪宽度从打开值平滑回到 `home_gripper_width`。
8. 最后一帧精确发送完整 home action，并把 `previous_command` 更新为该 home action。
9. 清除 `pause_event`，恢复后台推理和控制循环。

当前配置中的 home action 为：

```text
[-1.2950292, -1.5950526, -1.5766486, 2.1473236,
 -0.023338636, -0.029063459, 0.59505463, 0.00090728619]
```

其中前 7 维是 Nero 关节目标，第 8 维是归位结束时的夹爪宽度。`gripper_max_width` 目前按三个数据集的 `action` 第 8 维最大值设置为 `0.100907996297`，因此 `reset_open_gripper_width: null` 时，按 `r` 会先打开到这个宽度。

## 旧推理结果保护

异步推理里，WebSocket 请求可能在按 `r` 之前已经发出，但在归位过程中或归位之后才返回。为了避免旧动作覆盖归位后的状态，控制端使用内部计数器 `reset_generation`：

- 发起推理请求时，`inference_loop()` 记录当前 `reset_generation`。
- 每次按 `r` 开始归位时，`reset_generation += 1`。
- 推理结果返回后，`_install_actions()` 会比较请求发出时的 generation 和当前 generation。
- 如果两者不一致，说明这是按 `r` 之前的旧推理结果，直接丢弃，不安装到 active trajectory。

示例时间线：

```text
reset_generation = 0
推理 A 发出

按 r
reset_generation = 1
清空旧轨迹，夹爪先打开，平滑归位

推理 A 返回
A 的 generation 是 0，当前 generation 是 1
不一致，丢弃 A

推理 B 发出并返回
B 的 generation 是 1，当前 generation 是 1
一致，可以安装 B 的 action chunk
```

## Action Prefix 生效条件

普通 action prefix 不是只靠控制端传字段就能生效，链路上有三个位置需要同时正确：

1. 控制端 `yzy_nero_control_process.py` 构造：
   - `action_prefix`
2. 服务端 `yzy_model_inference_process.py` 的 `build_sample_kwargs()` 把它转成 `policy.infer(..., sample_kwargs=...)`。
3. OpenPI 的 `openpi/models/pi0.py` 在 `sample_actions()` 中走普通 action prefix 分支：

```python
prefix_len = min(self.action_prefix_len, action_prefix.shape[1], self.action_horizon)
noise = noise.at[:, :prefix_len, :].set(action_prefix[:, :prefix_len, :])
vel_strength = vel_strength.at[:, :prefix_len, :].set(0.0)
```

这条路径和训练里的 `action_prefix_len` 逻辑更一致：训练时随机选择 `0..action_prefix_len` 步真实动作作为 prefix，推理时也只给模型普通 `action_prefix`，不额外传 `rtc_overlap_steps / rtc_frozen_steps / rtc_ramp_rate`。由于 `action_prefix.shape[0]` 变化仍会触发 JAX 编译，模型服务启动时会先跑一次无 prefix warmup，再预热 `prefix_steps=1..action_prefix_steps` 的普通 prefix 签名。

## Fake Smoke Test

不连接真机、不加载 checkpoint 的快速测试：

```bash
python3 test_async_rtc_fake.py
python3 test_async_model_warmup_fake.py
```

期望输出：

```text
FAKE_ASYNC_ACTION_PREFIX_STEP_TEST_OK
DYNAMIC_PREFIX_STEPS_TEST_OK
SMOOTH_HOME_RESET_TEST_OK
ASYNC_MODEL_WARMUP_TEST_OK
```

这些测试会验证 observation 预处理、8D action 裁剪、普通 action prefix 构造、chunk 时间对齐、动态 prefix 步数估计、`r` 键平滑归位、旧推理结果丢弃逻辑，以及模型服务 warmup 覆盖无 prefix 和 `1..action_prefix_steps` 的普通 prefix 签名。
