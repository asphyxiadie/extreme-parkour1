"""Pure helpers for Go2 low level commands and the policy handover."""

import numpy as np


POS_STOP = 2.146e9
VEL_STOP = 16000.0
JOINT_LOW = np.array([-0.8378, -1.5708, -2.7227] * 2 +
                     [-0.8378, -0.5236, -2.7227] * 2, dtype=np.float32)
JOINT_HIGH = np.array([0.8378, 3.4907, -0.83776] * 2 +
                      [0.8378, 4.5379, -0.83776] * 2, dtype=np.float32)


def init_low_cmd(cmd):
    """Initialize all 20 motors as in Unitree's Go2 low level example."""
    if len(cmd.motor_cmd) != 20 or len(cmd.head) != 2:
        raise ValueError('expected Go2 LowCmd with 20 motors and a 2-byte header')
    cmd.head[0], cmd.head[1] = 0xFE, 0xEF
    cmd.level_flag = 0xFF
    cmd.gpio = 0
    for motor in cmd.motor_cmd:
        motor.mode = 0x01
        motor.q = POS_STOP
        motor.dq = VEL_STOP
        motor.kp = 0.0
        motor.kd = 0.0
        motor.tau = 0.0
    return cmd


def checked_target(target):
    target = np.asarray(target, dtype=np.float32)
    if target.shape != (12,) or not np.all(np.isfinite(target)):
        raise ValueError('joint target must contain 12 finite values')
    return np.clip(target, JOINT_LOW, JOINT_HIGH)


def checked_hold_pose(q):
    q = np.asarray(q, dtype=np.float32)
    if q.shape != (12,) or not np.all(np.isfinite(q)):
        raise ValueError('hold pose must contain 12 finite values')
    if np.any(q < JOINT_LOW) or np.any(q > JOINT_HIGH):
        raise ValueError('current joint pose is outside the checked Go2 limits')
    return q.copy()


def limited_target(previous, target, max_step):
    target = checked_target(target)
    if previous is None:
        return target
    previous = checked_target(previous)
    if not np.isfinite(max_step) or max_step <= 0:
        raise ValueError('max_step must be positive and finite')
    return previous + np.clip(target - previous, -max_step, max_step)


def hold_is_stable(q, hold_q, roll, pitch, max_error=0.18, max_tilt=0.35):
    q = np.asarray(q, dtype=np.float32)
    return (q.shape == (12,) and np.all(np.isfinite(q)) and
            np.max(np.abs(q - hold_q)) <= max_error and
            np.isfinite(roll) and np.isfinite(pitch) and
            abs(roll) <= max_tilt and abs(pitch) <= max_tilt)
