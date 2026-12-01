"""50 Hz Go2 MoE action process. Receives 10 Hz vision latent over ROS2.

L1 requests a checked low level handover; Y starts only after a stable hold
and a nonzero trained command. L2/R2 request a checked exit. Dry-run is default.
"""

import argparse
import json
import os
import platform
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

from policy import Go2RuntimeState, euler_from_wxyz, wrap_angle
from control_safety import (checked_hold_pose, hold_is_stable, init_low_cmd,
                            limited_target)


BUTTON_L1 = 2
BUTTON_R2 = 16
BUTTON_L2 = 32
BUTTON_Y = 2048
HOLD_KP = 60.0
HOLD_KD = 5.0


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
        if self.state.step_count == 0:
            # The simulator fills all history slots with the first observation.
            masked = proprio.clone()
            masked[:, 6:8] = 0.0
            self.state.history[:] = masked[:, None, :]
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


def decode_lowstate_remote(raw):
    """Decode the 40-byte Go2 remote payload carried by every LowState."""
    data = bytes(raw)
    if len(data) != 40 or not any(data):
        return None
    keys = data[2] | data[3] << 8
    rx = struct.unpack_from('<f', data, 8)[0]
    ly = struct.unpack_from('<f', data, 20)[0]
    if not np.isfinite(rx) or not np.isfinite(ly) or abs(rx) > 1.1 or abs(ly) > 1.1:
        return None
    return keys, rx, ly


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
    parser.add_argument('--confirm-suspended', action='store_true',
                        help='Required for live mode: robot is mechanically supported')
    parser.add_argument('--low-state-topic', default='/lowstate')
    parser.add_argument('--joy-topic', default='/wirelesscontroller')
    parser.add_argument('--proprio-topic', default='/parkour/proprio')
    parser.add_argument('--latent-topic', default='/parkour/vision_latent')
    parser.add_argument('--low-cmd-topic', default='/lowcmd')
    parser.add_argument('--sensor-timeout', type=float, default=0.5)
    parser.add_argument('--vision-timeout', type=float, default=0.35)
    parser.add_argument('--vision-start-timeout', type=float, default=1.0)
    parser.add_argument('--arm-delay', type=float, default=1.0)
    parser.add_argument('--handover-timeout', type=float, default=2.0)
    parser.add_argument('--ramp-seconds', type=float, default=1.5)
    parser.add_argument('--align-seconds', type=float, default=2.0)
    parser.add_argument('--max-joint-step', type=float, default=0.04,
                        help='Maximum change in a commanded joint angle per 20 ms')
    args = parser.parse_args()
    if args.enable_motors and not (args.acknowledge_calibration and
                                   args.confirm_suspended):
        parser.error('live output requires --acknowledge-calibration and '
                     '--confirm-suspended')
    if (not 0 <= args.min_command_vx <= args.max_command_vx <= 0.8 or
            args.heading_rate <= 0 or
            not 0 <= args.joystick_deadband < 1 or args.sensor_timeout <= 0 or
            args.vision_timeout <= 0 or args.vision_start_timeout <= 0 or
            args.arm_delay < 0 or args.handover_timeout <= 0 or
            args.ramp_seconds <= 0 or args.align_seconds <= 0 or
            args.max_joint_step <= 0):
        parser.error('invalid speed, heading, timeout or arm-delay setting')

    import rclpy
    from rclpy.node import Node
    from unitree_go.msg import LowCmd, LowState, WirelessController
    from unitree_api.msg import Request, Response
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
            self.last_cmd_q = None
            self.hold_since = 0.0
            self.wait_since = 0.0
            self.ramp_since = 0.0
            self.align_since = 0.0
            self.align_start_q = None
            self.switch_since = 0.0
            self.pending_switch = None
            self.switch_id = 0
            self.last_tick_time = None
            self.last_warning_time = 0.0
            cmd_topic = (args.low_cmd_topic if self.live else
                         args.low_cmd_topic + '_dryrun_' + str(os.getpid()))
            self.publisher = self.create_publisher(LowCmd, cmd_topic, 1)
            self.proprio_pub = self.create_publisher(
                Float32MultiArray, args.proprio_topic, 1)
            self.state_pub = self.create_publisher(
                Request, '/api/robot_state/request', 1) if self.live else None
            if self.live:
                self.create_subscription(Response, '/api/robot_state/response',
                                         self.on_service_response, 1)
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
                'L1 checked handover, Y ramp, L2/R2 checked exit')

        def on_low_state(self, msg):
            self.low_state = msg
            self.low_state_time = time.monotonic()
            remote = decode_lowstate_remote(msg.wireless_remote)
            if remote is not None:
                keys, rx, ly = remote
                self.handle_remote(keys, rx, ly)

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
            self.handle_remote(int(msg.keys), float(msg.rx), float(msg.ly))

        def on_service_response(self, msg):
            if self.pending_switch is None:
                return
            expected_id, enabled = self.pending_switch
            if (msg.header.identity.id != expected_id or
                    msg.header.identity.api_id != 1001):
                return
            if msg.header.status.code != 0:
                self.get_logger().error(
                    f'Go2 sport service switch rejected: code={msg.header.status.code}')
                self.pending_switch = None
                return
            try:
                data = json.loads(msg.data)
            except (ValueError, TypeError):
                self.get_logger().error('Go2 sport service response has invalid JSON')
                self.pending_switch = None
                return
            if data.get('name') != 'sport_mode' or data.get('status') != int(enabled):
                self.get_logger().error(f'Go2 sport service returned unexpected state: {data}')
                self.pending_switch = None
                return
            self.pending_switch = None
            if enabled and self.mode == 'EXITING':
                self.publish_motor_off()
                self.mode = 'SPORT'
                self.last_cmd_q = None
                self.get_logger().info('Sport service confirmed active; low level output off')
            elif not enabled and self.mode == 'SWITCHING':
                self.mode = 'ALIGN'
                self.align_since = time.monotonic()
                self.align_start_q = self.hold_q.copy()
                self.get_logger().info('Sport service confirmed off; aligning to policy stance')

        def handle_remote(self, keys, rx, ly):
            if not np.isfinite(rx) or not np.isfinite(ly):
                return
            self.joy_time = time.monotonic()
            self.stick_rx = rx
            self.stick_ly = ly
            pressed = keys & ~self.last_keys
            self.last_keys = keys
            if pressed & (BUTTON_L2 | BUTTON_R2):
                self.disarm('remote stop')
            elif pressed & BUTTON_L1 and self.mode == 'SPORT':
                if not self.state_ready():
                    self.warn('Cannot hold before a fresh low-state message')
                    return
                try:
                    self.hold_q = checked_hold_pose(self.joint_positions())
                    yaw = euler_from_wxyz(self.low_state.imu_state.quaternion)[2]
                except ValueError as exc:
                    self.warn(str(exc))
                    return
                self.desired_yaw = yaw
                self.last_heading_time = time.monotonic()
                self.last_tick_time = None
                self.hold_since = self.last_heading_time
                self.new_epoch()
                self.last_cmd_q = self.hold_q.copy()
                self.publish_targets(self.hold_q, hold=True)
                if self.live:
                    self.mode = 'SWITCHING'
                    self.set_sport_service(False)
                else:
                    self.mode = 'ALIGN'
                    self.align_since = time.monotonic()
                    self.align_start_q = self.hold_q.copy()
                self.get_logger().info('Holding measured joints; preparing policy stance')
            elif pressed & BUTTON_Y and self.mode == 'HOLD':
                if time.monotonic() - self.hold_since < args.arm_delay:
                    self.warn('Wait for the hold period before arming')
                    return
                if not self.state_ready():
                    self.warn('Cannot arm: state or remote is stale')
                    return
                if joystick_forward_command(self.stick_ly, args.joystick_deadband,
                                            args.min_command_vx, args.max_command_vx) == 0:
                    self.warn('Cannot arm: left stick is neutral; policy was not trained to stand')
                    return
                roll, pitch, _ = euler_from_wxyz(self.low_state.imu_state.quaternion)
                if not hold_is_stable(self.joint_positions(), self.hold_q, roll, pitch):
                    self.warn('Cannot arm: hold posture is unstable')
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
            self.switch_id += 1
            message = Request()
            message.header.identity.id = self.switch_id
            message.header.identity.api_id = 1001
            message.header.lease.id = 0
            message.header.policy.priority = 0
            message.header.policy.noreply = False
            message.parameter = ('{"name":"sport_mode","switch":1}' if enabled else
                                 '{"name":"sport_mode","switch":0}')
            message.binary = []
            self.pending_switch = (self.switch_id, enabled)
            self.switch_since = time.monotonic()
            self.state_pub.publish(message)

        def disarm(self, reason):
            if self.mode in ('SPORT', 'EXITING'):
                return
            self.new_epoch()
            self.desired_yaw = None
            if self.live:
                # Keep support until the sport service confirms it has control.
                self.hold_q = (self.last_cmd_q.copy() if self.last_cmd_q is not None
                               else checked_hold_pose(self.joint_positions()))
                self.mode = 'EXITING'
                self.set_sport_service(True)
            else:
                self.mode = 'SPORT'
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

        def publish_targets(self, q, hold=False, ramp_fraction=1.0):
            target = limited_target(self.last_cmd_q, q, args.max_joint_step)
            cmd = init_low_cmd(LowCmd())
            kp = HOLD_KP if hold else (HOLD_KP * (1.0 - ramp_fraction) +
                                       worker.state.cfg.control.stiffness * ramp_fraction)
            kd = HOLD_KD if hold else (HOLD_KD * (1.0 - ramp_fraction) +
                                       worker.state.cfg.control.damping * ramp_fraction)
            for index in range(12):
                motor = cmd.motor_cmd[index]
                motor.mode = 0x01 if self.live else 0x00
                motor.q = float(target[index])
                motor.dq = 0.0
                motor.tau = 0.0
                motor.kp = float(kp)
                motor.kd = float(kd)
            cmd.crc = get_crc(cmd)
            self.publisher.publish(cmd)
            self.last_cmd_q = target.copy()

        def publish_motor_off(self):
            cmd = init_low_cmd(LowCmd())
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
                if self.mode not in ('EXITING',):
                    self.disarm('low-state or remote timeout')
                return
            try:
                now = time.monotonic()
                if self.last_tick_time is not None and now - self.last_tick_time > 0.1:
                    self.warn(f'Control loop gap {now - self.last_tick_time:.3f}s')
                    if self.mode in ('ACTIVE', 'RAMP'):
                        self.disarm('control loop deadline missed')
                        return
                self.last_tick_time = now
                state = self.low_state
                roll, pitch, current_yaw = euler_from_wxyz(state.imu_state.quaternion)
                if self.mode in ('ACTIVE', 'RAMP') and (abs(roll) > 0.6 or abs(pitch) > 0.6):
                    self.disarm('excessive body tilt')
                    return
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

                if self.mode in ('SWITCHING', 'EXITING'):
                    self.publish_targets(self.hold_q, hold=True)
                    if now - self.switch_since > args.handover_timeout:
                        self.warn('Sport service switch unconfirmed; holding joints')
                    return
                if self.mode == 'ALIGN':
                    fraction = min((now - self.align_since) / args.align_seconds, 1.0)
                    default_q = self.worker.state.default_q_np
                    align_q = self.align_start_q * (1.0 - fraction) + default_q * fraction
                    self.publish_targets(align_q, hold=True)
                    if fraction >= 1.0:
                        if (not self.live or
                                np.max(np.abs(self.joint_positions() - default_q)) <= 0.18):
                            self.hold_q = (default_q.copy() if self.live else
                                           self.joint_positions())
                            self.hold_since = now
                            self.mode = 'HOLD'
                            self.get_logger().info(
                                'Policy stance reached; hold stable before Y' if self.live else
                                'Dry-run alignment simulated; hold before Y')
                        else:
                            self.warn('Waiting for joints to reach policy stance')
                    return
                if self.mode == 'HOLD':
                    self.publish_targets(self.hold_q, hold=True)
                    return
                if command_vx == 0:
                    self.hold_q = self.last_cmd_q.copy()
                    self.hold_since = now
                    self.new_epoch()
                    self.mode = 'HOLD'
                    self.publish_targets(self.hold_q, hold=True)
                    self.get_logger().warn('Left stick neutral: policy paused in joint hold')
                    return
                fresh_vision = (self.latent is not None and
                                now - self.latent_time <= args.vision_timeout)
                if self.mode == 'WAIT_VISION':
                    if not fresh_vision:
                        self.publish_targets(self.hold_q, hold=True)
                        if now - self.wait_since > args.vision_start_timeout:
                            self.disarm('vision startup timeout')
                        return
                    self.mode = 'RAMP'
                    self.ramp_since = now
                    self.hold_q = self.last_cmd_q.copy()
                    self.get_logger().info('MoE student ramp started')
                if not fresh_vision:
                    self.disarm('vision latent timeout')
                    return
                _, target = self.worker.step(proprio, self.latent)
                target = target[0].detach().cpu().numpy()
                if self.mode == 'RAMP':
                    fraction = min((now - self.ramp_since) / args.ramp_seconds, 1.0)
                    target = self.hold_q * (1.0 - fraction) + target * fraction
                    self.publish_targets(target, ramp_fraction=fraction)
                    if fraction >= 1.0:
                        self.mode = 'ACTIVE'
                        self.get_logger().info('MoE student active')
                else:
                    self.publish_targets(target)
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
            if node.live and node.mode == 'EXITING' and rclpy.ok():
                deadline = time.monotonic() + args.handover_timeout
                while node.mode == 'EXITING' and time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.02)
                if node.mode == 'EXITING':
                    node.get_logger().error(
                        'Sport service takeover unconfirmed at shutdown; '
                        'the robot must remain mechanically supported')
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
