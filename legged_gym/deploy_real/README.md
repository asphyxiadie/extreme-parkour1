# Go2 MoE 学生策略真机部署

本目录参考 `/home/llw/Extreme-Parkour-Onboard` 的 ROS2 和 RealSense 通信方式，并对照 `/home/llw/unitree_rl_gym-main/deploy/deploy_real` 的 Go2 底层命令与分阶段接管方法，部署本仓库训练的 **CNN + GRU + 4 专家 Dense MoE 学生策略**。这里不部署原始 CNN + GRU Vision 学生策略，也不部署使用扫描点的教师策略。

**实机状态：仅完成离线和 ROS2 空载检查，未通过吊装条件下的低层接管验证。此前机器人在 L1 后下坐、Y 后翻滚；禁止在无机械支撑的站立机器人上启用本程序。**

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

在已加载 ROS2 Foxy 和 `unitree_go/unitree_api` 工作空间的终端，还可以运行隔离域中的状态机检查：

```bash
ROS_DOMAIN_ID=199 python legged_gym/deploy_real/smoke_ros_dryrun.py \
  legged_gym/deploy_real/artifacts/go2-moe-14000
```

该测试仅创建 `/lowcmd_dryrun_<pid>` 发布者，并在内存中模拟运控服务响应；它不会发布 `/lowcmd`。测试验证 L1、默认站姿过渡、摇杆回中拒绝 Y、视觉等待、策略渐进接入和 L2/R2 退出。通过此测试不代表机器人上的运控服务已经验证。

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

默认只向 `/lowcmd_dryrun_<pid>` 发布电机模式为零的指令。按 L1 后保持测得的关节角，再用 2 s 过渡到策略默认站姿；空载模式不会真实移动关节，因此只模拟这一阶段。按 Y 时要求当前姿态稳定、左摇杆已给出训练范围内的前进指令，并等待新一轮视觉特征；随后用 1.5 s 逐步接入策略。左摇杆回中会暂停策略并保持最近的关节目标；按 L2 或 R2 请求退出。

Go2 的 `/wirelesscontroller` 可能只在操作时发布。动作进程同时从高频 `/lowstate.wireless_remote` 读取遥控器按键和摇杆，并保留遥控器状态超时检查；低状态消息中的遥控器数据若持续无效，仍会退出策略。实际遥控器断联时，`wireless_remote` 的表现需要在机器人上单独验证。

实机模式必须显式提供 `--enable-motors --acknowledge-calibration --confirm-suspended`，其中 `--confirm-suspended` 表示机器人已机械吊装并能在失去电机支撑时安全承重。L1 首先用官方 Go2 格式初始化全部 20 个电机指令槽和 CRC，然后请求关闭运控服务；只有收到匹配请求编号且确认服务关闭的响应才进入 ALIGN。ALIGN 使用参考部署的 `Kp=60/Kd=5`，缓慢到达默认站姿后进入 HOLD，并持续检查姿态与关节偏差。Y 需要稳定保持且非零前进指令，策略目标通过逐步过渡和每控制步 0.04 rad 的目标变化限幅接入。L2/R2 或异常退出时，请求恢复运控服务并继续保持关节，收到确认后才关闭低层输出。服务没有响应时停留在保持状态并发出警告，不能继续运行策略。

此 ROS2 服务响应机制必须先在目标机器人上验证，尤其是当前使用 ROS2 Foxy 的环境；不能把无响应当作切换成功。程序退出、DDS 中断或计算机断电均可能使低层关节保持失效，因此机械支撑和实体急停仍是必要条件。不要用遥控器回中来替代实体急停。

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

训练时相机相对机身的位置为 `[0.32, 0, 0.12] m`，水平视场角为 87°。默认的 640 × 480 裁剪参数来自参考部署代码，实际安装后需要根据相机位置和镜头重新校准。预处理将深度限制在 0～2 m，使用双三次插值缩放至 58 × 87，再按 `(depth_m / 2) - 0.5` 归一化；无效的零深度按 2 m 填充。视觉进程会拒绝裁剪区域中 0.05～2 m 有效深度少于 15% 的帧，可通过 `--min-valid-depth-ratio` 调整；连续无效会触发动作进程的视觉超时。10 Hz 视觉进程使用上一次采样的深度帧，对应仿真中的 `depth_buffer[-2]` 延迟。

已使用 `model_14000.pt` 完成本地导出校验和离线冒烟测试。ROS2 DDS 通信、RealSense 实际时序、运动服务响应、真机关节顺序和运动效果仍需在吊装条件下分阶段验证。模型权重和网络结构未因安全改动而变化。
