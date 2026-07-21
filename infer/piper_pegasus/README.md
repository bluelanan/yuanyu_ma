# Piper × Pegasus 异步推理（xuwei 分支移植版）

改编自 `../roban_8dof/async/`（余镇杨 Nero 8D 版，**原目录零改动**，msgpack-websocket 协议文件直接跨目录复用）。
机制完全同构：双进程异步 + `TimedTrajectory` 墙钟索引 + 绝对动作前缀（服务端按当次 state 重锚）+ 延迟自适应前缀长度。
与 Nero 版的全部差异见 `piper_control_process.py` 头注（7 维/夹爪计数直通/发原图服务端缩放/home=零位/SimplePiperRobot 驱动）。

## 环境（Pegasus）

- **服务端**：openpi env（python 3.11 + jax[cuda12]，A5000）。deps 以 `model/openpi/pyproject.toml` 为准。
- **控制端**：现有 `act_infer_v7` conda env 即可（piper_sdk + pyrealsense2 + numpy + websockets + msgpack + torch，py3.8 兼容已保证——不需要 jax/openpi）。
- 模型：从 1018 训练产物经 OSS 搬 `checkpoints/roban_bowl_xuwei/piper_bowl_k10_20260703/<step>/`（自带 assets/norm stats），落到 yml 的 `checkpoint_dir`。

## 运行（两个终端）

```bash
# 终端1 模型服务（openpi env；首次 warmup 会预热 0..10 前缀 + 640x480 签名，几分钟）
cd /home/pegasus/vla_std/yzy_piper/infer/piper_pegasus
python3 piper_model_inference_process.py --config piper_inference_config.yml

# 终端2 控制进程（act_infer_v7 env；默认 dry_run=true 只打印不上臂）
python3 piper_control_process.py --config piper_inference_config.yml
```

按键：`r` = 暂停+张爪+3s 平滑归零后恢复；`q` = 退出。

## 上臂前检查单

1. dry_run 下核对：`debug_observations/` 首帧图像视角与训练数据一致（top/wrist 没接反）、state 7 维数值合理；
2. 日志里 `Installed trajectory ... prefix=a:b/n` 正常滚动、`Async inference latency` ≈0.4s、next_prefix≈9；
3. ACT 探针先确认臂健康（vlapipe 流程）；
4. 改 `dry_run: false` 上臂，第一轮建议 `max_action_delta: 4000` 保守限幅，顺了再放开（对齐他的 null）。

## 验收口径

与 vlapipe pi05/2026070300 同口径 trace 三指标：操作段(臂举起) 2-5Hz HF RMS / 抓取时刻 J3 深度散布 / 夹爪开合时序；
多轮固定碗位统计抓取成功率。对照模型：10000 步（8h 档）vs 25000 步（他 demo 配比）。
