# Go2 MoE 学生策略真机部署

本目录参考 `/home/llw/Extreme-Parkour-Onboard` 的 ROS2 和 RealSense 通信方式，部署本仓库训练的 **CNN + GRU + 4 专家 Dense MoE 学生策略**。这里不部署原始 CNN + GRU Vision 学生策略，也不部署使用扫描点的教师策略。

## 进程与运行频率

| 进程 | 脚本 | 网络 | 频率 | ROS2 数据 |
| --- | --- | --- | --- | --- |
| 视觉进程 | `run_vision.py` | CNN + GRU + MoE JIT | 10 Hz | 接收 53 维本体观测；发布 32 维地形特征和 2 维预测朝向 |
| 动作进程 | `run_go2.py` | 速度估计器 + 历史编码器 + Actor JIT | 50 Hz | 接收最新地形特征；发布 53 维本体观测和 Go2 关节指令 |

视觉进程直接读取 D435i 深度相机，无须另启相机进程。`depth_camera.py` 保留为独立的深度图预处理工具。两个网络进程通过 `/parkour/proprio` 和 `/parkour/vision_latent` 话题通信，消息类型均为 `Float32MultiArray`。每条消息都带有轮次编号 `epoch`：编号变化时，视觉进程清零 GRU 隐状态，动作进程也不会使用上一轮的地形特征。两次视觉更新之间，动作进程复用最近一次的地形特征；如果特征超时，控制器退出策略控制。

## 导出训练好的 MoE 模型

在安装了本仓库、PyTorch 和 `rsl_rl` 的计算机上，从仓库根目录运行：

```bash
python legged_gym/legged_gym/scripts/save_jit_new.py \
  --checkpoint legged_gym/logs/parkour-new/go2-moe-01/model_14000.pt \
  --output legged_gym/deploy_real/artifacts/go2-moe-14000
```

导出脚本会严格加载 checkpoint 中的 `depth_actor_state_dict`、`depth_encoder_state_dict` 和 `estimator_state_dict`。输出目录包含相互独立的 `moe_vision_jit.pt`、`moe_action_jit.pt`，以及 `config.json`、`manifest.json`。视觉 JIT 显式接收 GRU 隐状态并返回更新后的隐状态。导出时会在多组输入上比较 JIT 与原模型的输出，保存后重新加载两个文件并再次校验。

导出的模型文件在本地生成，但已排除在 Git 跟踪之外。在其他计算机上可重新运行上述命令生成，或自行复制整个输出目录。

## 离线冒烟测试

```bash
python legged_gym/deploy_real/smoke_test.py \
  --artifact-dir legged_gym/deploy_real/artifacts/go2-moe-14000
```

该测试不依赖 ROS 或 Isaac Gym，覆盖 12 个动作控制步、在第 0/5/10 步更新视觉、深度图预处理、摇杆方向计算、输出有限值检查，以及两个进程状态的重置。部署运行时需要导出的 JIT 文件、PyTorch、NumPy、ROS2（`rclpy`、`unitree_go`、`unitree_api`）和 `pyrealsense2`；运行时不导入 `rsl_rl` 或 Isaac Gym。

## 在 Go2 计算机上进行 ROS2 空载运行

先加载 ROS2 和宇树消息工作空间的环境变量，再将整个 `deploy_real` 目录（包括 `artifacts/go2-moe-14000`）复制到机载计算机。在仓库根目录打开两个终端，分别运行：

```bash
python legged_gym/deploy_real/run_vision.py \
  --artifact-dir legged_gym/deploy_real/artifacts/go2-moe-14000 \
  --width 640 --height 480 --fps 30 \
  --crop-top 60 --crop-bottom 100 --crop-left 80 --crop-right 36
```

```bash
python legged_gym/deploy_real/run_go2.py \
  --artifact-dir legged_gym/deploy_real/artifacts/go2-moe-14000 \
  --min-command-vx 0.3 --max-command-vx 0.8
```

默认只向 `/lowcmd_dryrun_<pid>` 发布电机模式为零的指令。按 L1 进入关节保持状态；按 Y 后，控制器等待新一轮视觉特征，再启动策略；按 L2 或 R2 退出。

实际发送电机指令时，需要在 `run_go2.py` 命令中加入 `--enable-motors --acknowledge-calibration`。此时按 L1 会请求关闭宇树运动服务并保持当前关节位置，按 Y 开始执行策略；按 L2 或 R2 时，控制器先发送电机关闭指令，再请求恢复运动服务。控制器每个控制步都会检查机器人状态、遥控器消息和视觉特征是否超时。

`native/` 下针对两种处理器架构的 `crc_module.so` 复制自参考部署仓库，用于计算 Go2 底层指令的 CRC；所选文件必须与实际机器架构和 Python 环境兼容。

## 摇杆方向指令与观测含义

遥控器**左摇杆纵向分量**实时给出前进速度指令：向前推超过死区后，按推杆幅度映射到 `--min-command-vx` 至 `--max-command-vx`，默认 0.3～0.8 m/s；回中或向后推时指令为 0。死区由 `--joystick-deadband` 设置，默认 0.1。训练中的前进指令范围是 0.3～0.8 m/s，因此这里不产生倒退指令。

**右摇杆横向分量**用于调整绝对目标朝向。最大调整速率由 `--heading-rate` 指定，默认 `0.8 rad/s`。进入关节保持状态时，目标朝向初始化为当前 IMU 朝向。此后每个 50 Hz 动作控制步计算：

```text
目标朝向 += (-右摇杆横向输入) × 最大调整速率 × 控制周期
delta_yaw = wrap_to_pi(目标朝向 - 当前 IMU 朝向)
```

三个朝向观测槽中，第一个固定为零；由于真机没有独立的下一个目标点，`delta_yaw` 和 `delta_next_yaw` 均填入上述目标朝向误差。误差限制在 ±1.5 rad，这与训练时学生深度朝向输出的范围一致。D435i 和 MoE 编码器提供地形特征；视觉网络输出中的预测朝向仍随消息发布，供诊断使用。**当前 Actor 使用摇杆与 IMU 算出的朝向误差，不使用深度编码器预测的朝向。**这改变了蒸馏训练时的输入来源，需要在真机上评估效果。

动作网络接收当前 53 维本体观测及此前 10 帧经过朝向掩码处理的本体观测。53 维数据依次为：机身角速度（3）、Roll/Pitch（2）、朝向槽（3）、速度指令槽（3）、地形类别（2）、关节位置偏移（12）、关节速度（12）、上一帧策略动作（12）、滤波后的足端接触（4）。关节顺序为 `FR、FL、RR、RL`。与训练一致，历史观测中的对应朝向槽置零。32 维地形特征单独传入动作 JIT，不读取扫描点或特权状态。

关节目标角度按 `默认关节角度 + 0.25 × 截断后的策略动作` 计算，控制参数为 `Kp=20`、`Kd=0.5`。发布前还会按参考 Go2 关节限位截断。左摇杆纵向控制前进速度，右摇杆横向控制目标方向。

## 相机参数与验证范围

训练时相机相对机身的位置为 `[0.32, 0, 0.12] m`，水平视场角为 87°。默认的 640 × 480 裁剪参数来自参考部署代码，实际安装后需要根据相机位置和镜头重新校准。预处理将深度限制在 0～2 m，使用双三次插值缩放至 58 × 87，再按 `(depth_m / 2) - 0.5` 归一化；无效的零深度按 2 m 填充。10 Hz 视觉进程使用上一次采样的深度帧，对应仿真中的 `depth_buffer[-2]` 延迟。

已使用 `model_14000.pt` 完成本地导出校验和离线冒烟测试。ROS2 DDS 通信、RealSense 实际时序、运动服务响应、真机关节顺序和运动效果仍需连接机器人验证。
