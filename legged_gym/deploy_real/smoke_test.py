"""Offline MoE JIT and two-process contract smoke test; no ROS/Isaac Gym."""

import argparse
import struct

import numpy as np
import torch

from depth_camera import preprocess_depth_m, valid_depth_ratio
from control_safety import (JOINT_HIGH, JOINT_LOW, checked_hold_pose,
                            hold_is_stable, init_low_cmd, limited_target)
from run_go2 import (ActionWorker, decode_lowstate_remote,
                     joystick_forward_command, joystick_heading_step)
from run_vision import VisionWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-dir', required=True)
    args = parser.parse_args()
    vision = VisionWorker(args.artifact_dir)
    action = ActionWorker(args.artifact_dir)

    class Motor:
        pass

    class LowCmd:
        def __init__(self):
            self.head = [0, 0]
            self.motor_cmd = [Motor() for _ in range(20)]

    cmd = init_low_cmd(LowCmd())
    assert cmd.head == [0xFE, 0xEF] and cmd.level_flag == 0xFF
    assert all(motor.mode == 1 and motor.q == 2.146e9 and
               motor.dq == 16000.0 for motor in cmd.motor_cmd)
    q = action.state.default_q_np.copy()
    checked_hold_pose(q)
    assert hold_is_stable(q, q, 0.0, 0.0)
    assert not hold_is_stable(q + 0.2, q, 0.0, 0.0)
    assert np.all(limited_target(q, JOINT_HIGH, 0.04) - q <= 0.040001)
    assert np.all(limited_target(q, JOINT_LOW, 0.04) - q >= -0.040001)

    raw_depth = np.full((480, 640), 1.0, dtype=np.float32)
    assert valid_depth_ratio(raw_depth, (60, 100, 80, 36)) == 1.0
    assert valid_depth_ratio(np.zeros_like(raw_depth), (60, 100, 80, 36)) == 0.0
    depth = preprocess_depth_m(raw_depth, (60, 100, 80, 36))
    assert depth.shape == (58, 87) and np.allclose(depth, 0.0, atol=1e-5)
    gradient = np.linspace(0.1, 1.9, 60 * 106, dtype=np.float32).reshape(60, 106)
    actual = preprocess_depth_m(gradient, (0, 2, 4, 4))
    sim_negative = -torch.from_numpy(gradient)
    sim_crop = sim_negative[:-2, 4:-4].clamp(-2, 0)
    sim_resize = torch.nn.functional.interpolate(
        sim_crop[None, None], size=(58, 87), mode='bicubic',
        align_corners=False)[0, 0]
    assert np.allclose(actual, (-sim_resize / 2 - 0.5).numpy(), atol=1e-6)

    desired, delta = joystick_heading_step(None, 0.0, stick_rx=-1.0,
                                           dt=0.1, max_rate=0.8, deadband=0.1)
    assert np.isclose(desired, 0.08) and np.isclose(delta, 0.08)
    desired, delta = joystick_heading_step(desired, 0.03, 0.0, 0.1, 0.8, 0.1)
    assert np.isclose(delta, 0.05)
    assert joystick_forward_command(0.0, 0.1, 0.3, 0.8) == 0.0
    assert joystick_forward_command(-1.0, 0.1, 0.3, 0.8) == 0.0
    assert np.isclose(joystick_forward_command(0.55, 0.1, 0.3, 0.8), 0.55)
    assert joystick_forward_command(1.0, 0.1, 0.3, 0.8) == 0.8
    remote = bytearray(40)
    remote[2:4] = (2048).to_bytes(2, 'little')
    struct.pack_into('<f', remote, 8, -0.25)
    struct.pack_into('<f', remote, 20, 0.6)
    keys, rx, ly = decode_lowstate_remote(remote)
    assert keys == 2048 and np.isclose(rx, -0.25) and np.isclose(ly, 0.6)
    assert decode_lowstate_remote(bytes(40)) is None

    latent = None
    for step in range(12):
        state = action.state
        proprio = state.build_proprio(
            [0, 0, 0], [1, 0, 0, 0], state.default_q_np,
            [0] * 12, [30] * 4,
            joystick_forward_command(0.55, 0.1, 0.3, 0.8), delta)
        assert proprio.shape == (1, 53)
        assert np.isclose(proprio[0, 6].item(), delta)
        assert np.isclose(proprio[0, 7].item(), delta)
        assert np.isclose(proprio[0, 10].item(), 0.55)
        if step % 5 == 0:
            encoded = vision.step(torch.from_numpy(depth)[None], proprio)
            assert encoded.shape == (1, 34)
            latent = encoded[:, :32]
        _, target = action.step(proprio, latent)
        assert target.shape == (1, 12) and torch.isfinite(target).all()
    assert action.state.step_count == 12
    assert torch.any(vision.hidden != 0)
    action.reset()
    vision.reset()
    assert action.state.step_count == 0 and torch.all(vision.hidden == 0)
    print('MoE split JIT, Go2 LowCmd, joint limits and handover helpers OK')


if __name__ == '__main__':
    main()
