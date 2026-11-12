"""50 Hz Go2 MoE action process. Receives 10 Hz vision latent over ROS2.

L1: leave sport mode and hold current joints. Y: start after fresh vision.
L2/R2: stop and return to sport mode. Dry-run is the default.
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from policy import Go2RuntimeState, euler_from_wxyz, wrap_angle


BUTTON_L1 = 2
BUTTON_R2 = 16
BUTTON_L2 = 32
BUTTON_Y = 2048
JOINT_LOW = np.array([-1.0472, -1.5708, -2.7227] * 2 +
                     [-1.0472, -0.5236, -2.7227] * 2, dtype=np.float32)
JOINT_HIGH = np.array([1.0472, 3.4907, -0.83776] * 2 +
                      [1.0472, 4.5379, -0.83776] * 2, dtype=np.float32)


def load_crc_module():
    directory = Path(__file__).resolve().parent / 'native' / platform.machine()
    if not (directory / 'crc_module.so').is_file():
        raise FileNotFoundError(f'Go2 CRC module missing: {directory}')
    sys.path.insert(0, str(directory))
    from crc_module import get_crc
    return get_crc


class ActionWorker:
    def __init__(self, artifact_dir, device='cpu', mode='parkour'):
        directory = Path(artifact_dir).expanduser().resolve()
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['model'] != 'go2-moe-student':
            raise ValueError('The artifact is not a Go2 MoE student')
        self.state = Go2RuntimeState(device=device, mode=mode,
                                     config_path=directory / 'config.json')
        self.device = self.state.device
        self.model = torch.jit.load(
            str(directory / manifest['action_file']), map_location=self.device).eval()

    def reset(self):
        self.state.reset()

    @torch.no_grad()
    def step(self, proprio, terrain_latent):
        if tuple(proprio.shape) != (1, 53) or tuple(terrain_latent.shape) != (1, 32):
            raise ValueError('action needs proprio [1,53] and terrain latent [1,32]')
        action = self.model(proprio.to(self.device),
                            terrain_latent.to(self.device), self.state.history)
        if action.shape != (1, 12) or not torch.isfinite(action).all():
            raise RuntimeError('invalid actor output')
        target = self.state.target_from_action(action)
        self.state.advance(proprio, action)
        return action, target


def joystick_heading_step(desired_yaw, current_yaw, stick_rx,
                          dt, max_rate, deadband):
    """Integrate right-stick horizontal steering into an absolute target yaw."""
    if desired_yaw is None:
        desired_yaw = current_yaw
    steering = -float(np.clip(stick_rx, -1.0, 1.0))
    if abs(steering) <= deadband:
        steering = 0.0
    else:
        steering = np.sign(steering) * (abs(steering) - deadband) / (1 - deadband)
    desired_yaw = wrap_angle(desired_yaw + steering * max_rate * dt)
    delta_yaw = float(np.clip(wrap_angle(desired_yaw - current_yaw), -1.5, 1.5))
    return desired_yaw, delta_yaw


def joystick_forward_command(stick_ly, deadband, min_vx, max_vx):
    """Map forward left-stick travel to the trained forward command range."""
    if not np.isfinite(stick_ly):
        raise ValueError('left-stick Y must be finite')
    forward = float(np.clip(stick_ly, -1.0, 1.0))
    if forward <= deadband:
        return 0.0
    fraction = (forward - deadband) / (1.0 - deadband)
    return min_vx + fraction * (max_vx - min_vx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-dir', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--mode', choices=('parkour', 'flat'), default='parkour')
    parser.add_argument('--min-command-vx', type=float, default=0.3,
                        help='Forward speed just above the joystick deadband, m/s')
    parser.add_argument('--max-command-vx', type=float, default=0.8,
                        help='Forward speed at full left-stick Y, m/s')
    parser.add_argument('--heading-rate', type=float, default=0.8,
                        help='Maximum target heading change in rad/s at full right-stick X')
    parser.add_argument('--joystick-deadband', type=float, default=0.1)
    parser.add_argument('--enable-motors', action='store_true')
    parser.add_argument('--acknowledge-calibration', action='store_true')
    parser.add_argument('--low-state-topic', default='/lowstate')
    parser.add_argument('--joy-topic', default='/wirelesscontroller')
    parser.add_argument('--proprio-topic', default='/parkour/proprio')
    parser.add_argument('--latent-topic', default='/parkour/vision_latent')
    parser.add_argument('--low-cmd-topic', default='/lowcmd')
    parser.add_argument('--sensor-timeout', type=float, default=0.5)
    parser.add_argument('--vision-timeout', type=float, default=0.35)
    parser.add_argument('--vision-start-timeout', type=float, default=1.0)
    parser.add_argument('--arm-delay', type=float, default=1.0)
    args = parser.parse_args()
    if args.enable_motors and not args.acknowledge_calibration:
        parser.error('live motor output requires --acknowledge-calibration')
    if (not 0 <= args.min_command_vx <= args.max_command_vx <= 0.8 or
            args.heading_rate <= 0 or
            not 0 <= args.joystick_deadband < 1 or args.sensor_timeout <= 0 or
            args.vision_timeout <= 0 or args.vision_start_timeout <= 0 or
            args.arm_delay < 0):
        parser.error('invalid speed, heading, timeout or arm-delay setting')

    import rclpy
    from rclpy.node import Node
    from unitree_go.msg import LowCmd, LowState, WirelessController
    from unitree_api.msg import Request
    from std_msgs.msg import Float32MultiArray

    get_crc = load_crc_module()
    worker = ActionWorker(args.artifact_dir, args.device, args.mode)
    # Warm only the 50 Hz actor JIT; the vision JIT lives in another process.
    with torch.no_grad():
        for _ in range(2):
            worker.model(torch.zeros(1, 53, device=worker.device),
                         torch.zeros(1, 32, device=worker.device),
                         torch.zeros(1, 10, 53, device=worker.device))

    class Go2Controller(Node):
        def __init__(self):
            super().__init__('go2_moe_action')
            self.worker = worker
            self.live = args.enable_motors
            self.mode = 'SPORT'
            self.epoch = 0
            self.last_keys = 0
            self.stick_rx = 0.0
            self.stick_ly = 0.0
            self.desired_yaw = None
            self.last_heading_time = None
            self.low_state = None
            self.low_state_time = 0.0
            self.joy_time = 0.0
            self.latent = None
            self.latent_time = 0.0
            self.hold_q = None
            self.hold_since = 0.0
            self.wait_since = 0.0
            self.last_warning_time = 0.0
            cmd_topic = (args.low_cmd_topic if self.live else
                         args.low_cmd_topic + '_dryrun_' + str(os.getpid()))
            self.publisher = self.create_publisher(LowCmd, cmd_topic, 1)
            self.proprio_pub = self.create_publisher(
                Float32MultiArray, args.proprio_topic, 1)
            self.state_pub = self.create_publisher(
                Request, '/api/robot_state/request', 1) if self.live else None
            self.create_subscription(LowState, args.low_state_topic,
                                     self.on_low_state, 1)
            self.create_subscription(WirelessController, args.joy_topic,
                                     self.on_joy, 1)
            self.create_subscription(Float32MultiArray, args.latent_topic,
                                     self.on_vision, 1)
            self.timer = self.create_timer(worker.state.cfg.control.period_s,
                                           self.tick)
            self.get_logger().info(
                f'MoE action JIT at 50 Hz; cmd={cmd_topic}; live={self.live}; '
                'L1 hold, Y active, L2/R2 exit')

        def on_low_state(self, msg):
            self.low_state = msg
            self.low_state_time = time.monotonic()

        def on_vision(self, msg):
            values = np.asarray(msg.data, dtype=np.float32)
            if values.shape != (35,) or not np.all(np.isfinite(values)):
                self.warn('Discarded invalid vision message')
                return
            if values[0] != self.epoch:
                return
            self.latent = torch.from_numpy(values[1:33].copy()).view(1, 32).to(
                worker.device)
            self.latent_time = time.monotonic()

        def on_joy(self, msg):
            self.joy_time = time.monotonic()
            self.stick_rx = float(msg.rx)
            self.stick_ly = float(msg.ly)
            keys = int(msg.keys)
            pressed = keys & ~self.last_keys
            self.last_keys = keys
            if pressed & (BUTTON_L2 | BUTTON_R2):
                self.disarm('remote stop')
            elif pressed & BUTTON_L1 and self.mode == 'SPORT':
                if not self.state_ready():
                    self.warn('Cannot hold before a fresh low-state message')
                    return
                try:
                    self.hold_q = self.joint_positions()
                    yaw = euler_from_wxyz(self.low_state.imu_state.quaternion)[2]
                except ValueError as exc:
                    self.warn(str(exc))
                    return
                self.desired_yaw = yaw
                self.last_heading_time = time.monotonic()
                self.hold_since = self.last_heading_time
                self.new_epoch()
                if self.live:
                    self.set_sport_service(False)
                self.mode = 'HOLD'
                self.get_logger().info('Holding joints; vision is warming; press Y')
            elif pressed & BUTTON_Y and self.mode == 'HOLD':
                if time.monotonic() - self.hold_since < args.arm_delay:
                    self.warn('Wait for the hold period before arming')
                    return
                if not self.state_ready():
                    self.warn('Cannot arm: state or remote is stale')
                    return
                self.new_epoch()  # force a fresh vision GRU sequence
                self.wait_since = time.monotonic()
                self.mode = 'WAIT_VISION'
                self.get_logger().info('Waiting for MoE vision output')

        def warn(self, message):
            now = time.monotonic()
            if now - self.last_warning_time > 1.0:
                self.get_logger().warn(message)
                self.last_warning_time = now

        def new_epoch(self):
            self.epoch = (self.epoch + 1) % 1000000
            self.latent = None
            self.latent_time = 0.0
            self.worker.reset()

        def set_sport_service(self, enabled):
            message = Request()
            message.header.identity.id = 0
            message.header.identity.api_id = 1001
            message.header.lease.id = 0
            message.header.policy.priority = 0
            message.header.policy.noreply = False
            message.parameter = ('{"name":"sport_mode","switch":1}' if enabled else
                                 '{"name":"sport_mode","switch":0}')
            message.binary = []
            self.state_pub.publish(message)

        def disarm(self, reason):
            if self.mode == 'SPORT':
                return
            self.mode = 'SPORT'
            self.new_epoch()
            self.desired_yaw = None
            if self.live:
                self.publish_motor_off()
                self.set_sport_service(True)
            self.get_logger().warn(f'Disarmed: {reason}')

        def state_ready(self):
            now = time.monotonic()
            return (self.low_state is not None and
                    now - self.low_state_time <= args.sensor_timeout and
                    now - self.joy_time <= args.sensor_timeout)

        def joint_positions(self):
            values = np.array([self.low_state.motor_state[i].q
                               for i in range(12)], dtype=np.float32)
            if not np.all(np.isfinite(values)):
                raise ValueError('Nonfinite joint positions')
            return values

        def publish_targets(self, q):
            target = np.asarray(q, dtype=np.float32)
            if target.shape != (12,) or not np.all(np.isfinite(target)):
                raise ValueError('Invalid joint target')
            target = np.clip(target, JOINT_LOW, JOINT_HIGH)
            cmd = LowCmd()
            for index in range(12):
                motor = cmd.motor_cmd[index]
                motor.mode = 0x01 if self.live else 0x00
                motor.q = float(target[index])
                motor.dq = 0.0
                motor.tau = 0.0
                motor.kp = float(worker.state.cfg.control.stiffness)
                motor.kd = float(worker.state.cfg.control.damping)
            cmd.crc = get_crc(cmd)
            self.publisher.publish(cmd)

        def publish_motor_off(self):
            cmd = LowCmd()
            for index in range(12):
                motor = cmd.motor_cmd[index]
                motor.mode = 0x00
                motor.q = 0.0
                motor.dq = 0.0
                motor.tau = 0.0
                motor.kp = 0.0
                motor.kd = 0.0
            cmd.crc = get_crc(cmd)
            self.publisher.publish(cmd)

        def publish_proprio(self, proprio):
            message = Float32MultiArray()
            message.data = [float(self.epoch)] + proprio[0].cpu().tolist()
            self.proprio_pub.publish(message)

        def tick(self):
            if self.mode == 'SPORT':
                return
            if not self.state_ready():
                self.disarm('low-state or remote timeout')
                return
            try:
                now = time.monotonic()
                state = self.low_state
                current_yaw = euler_from_wxyz(state.imu_state.quaternion)[2]
                dt = (worker.state.cfg.control.period_s if self.last_heading_time is None
                      else min(max(now - self.last_heading_time, 0.0), 0.05))
                self.last_heading_time = now
                self.desired_yaw, delta_yaw = joystick_heading_step(
                    self.desired_yaw, current_yaw, self.stick_rx, dt,
                    args.heading_rate, args.joystick_deadband)
                command_vx = joystick_forward_command(
                    self.stick_ly, args.joystick_deadband,
                    args.min_command_vx, args.max_command_vx)
                proprio = self.worker.state.build_proprio(
                    state.imu_state.gyroscope, state.imu_state.quaternion,
                    [state.motor_state[i].q for i in range(12)],
                    [state.motor_state[i].dq for i in range(12)],
                    state.foot_force[:4], command_vx, delta_yaw)
                self.publish_proprio(proprio)

                if self.mode == 'HOLD':
                    self.publish_targets(self.hold_q)
                    return
                fresh_vision = (self.latent is not None and
                                now - self.latent_time <= args.vision_timeout)
                if self.mode == 'WAIT_VISION':
                    if not fresh_vision:
                        self.publish_targets(self.hold_q)
                        if now - self.wait_since > args.vision_start_timeout:
                            self.disarm('vision startup timeout')
                        return
                    self.mode = 'ACTIVE'
                    self.get_logger().info('MoE student active')
                if not fresh_vision:
                    self.disarm('vision latent timeout')
                    return
                _, target = self.worker.step(proprio, self.latent)
                self.publish_targets(target[0].detach().cpu().numpy())
            except Exception as exc:
                self.disarm(f'inference or command error: {exc}')

    rclpy.init()
    node = None
    try:
        node = Go2Controller()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.disarm('shutdown')
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
