"""MoE student modules and the Go2 observation layout, without ROS or Isaac Gym.

This module has no ROS or Isaac Gym dependency, so it can be checked offline.
All joint arrays use the policy / Go2 low-state order FR, FL, RR, RL.
"""

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import torch

JOINT_NAMES = (
    'FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint',
    'FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint',
    'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint',
    'RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint',
)


def _namespace(data):
    return SimpleNamespace(**{
        key: _namespace(value) if isinstance(value, dict) else value
        for key, value in data.items()})


def _array(value, count, name):
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (count,) or not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must contain {count} finite values, got {result.shape}')
    return result


def euler_from_wxyz(quaternion):
    w, x, y, z = _array(quaternion, 4, 'quaternion')
    norm = np.linalg.norm([w, x, y, z])
    if norm < 0.5 or norm > 1.5:
        raise ValueError('IMU quaternion norm is outside [0.5, 1.5]')
    w, x, y, z = np.array([w, x, y, z]) / norm
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


def wrap_angle(angle):
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


class Go2RuntimeState:
    """Observation, action and history state used by the 50 Hz actor process."""

    def __init__(self, device='cpu', mode='parkour', config_path=None):
        if mode not in ('parkour', 'flat'):
            raise ValueError('mode must be parkour or flat')
        self.mode = mode
        self.device = torch.device(device)
        config_file = (Path(config_path) if config_path is not None else
                       Path(__file__).with_name('config.json'))
        self.cfg = _namespace(json.loads(config_file.read_text()))
        env = self.cfg.env
        self.n_proprio = env.n_proprio
        self.n_scan = env.n_scan
        self.n_explicit = env.n_priv
        self.n_priv_latent = env.n_priv_latent
        self.history_len = env.history_len
        self.num_obs = env.num_observations
        self.depth_period = self.cfg.depth.update_interval
        self.action_scale = self.cfg.control.action_scale
        self.clip_actions = self.cfg.normalization.clip_actions
        self.default_q = torch.tensor(
            [getattr(self.cfg.init_state.default_joint_angles, name)
             for name in JOINT_NAMES],
            dtype=torch.float32, device=self.device)
        self.default_q_np = self.default_q.cpu().numpy()
        self.reset()

    def reset(self):
        self.history = torch.zeros((1, self.history_len, self.n_proprio),
                                   device=self.device)
        self.last_action = torch.zeros((1, 12), device=self.device)
        self.step_count = 0
        self.last_contacts = np.zeros(4, dtype=bool)

    def build_proprio(self, gyro, quaternion_wxyz, joint_q, joint_dq,
                      foot_force, command_vx, heading_delta=0.0):
        gyro = _array(gyro, 3, 'gyro')
        q = _array(joint_q, 12, 'joint_q')
        dq = _array(joint_dq, 12, 'joint_dq')
        force = _array(foot_force, 4, 'foot_force')
        if not np.isfinite(command_vx) or not 0 <= command_vx <= 0.8:
            raise ValueError('command_vx must be in [0, 0.8] m/s')
        if not np.isfinite(heading_delta):
            raise ValueError('heading_delta must be finite')
        roll, pitch, _ = euler_from_wxyz(quaternion_wxyz)
        contact = force > 25.0
        filtered = np.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        terrain = [1.0, 0.0] if self.mode == 'parkour' else [0.0, 1.0]
        values = np.concatenate((
            gyro * self.cfg.normalization.obs_scales.ang_vel,
            [roll, pitch],
            [0.0, heading_delta, heading_delta],
            [0.0, 0.0, command_vx],
            terrain,
            (q - self.default_q_np) * self.cfg.normalization.obs_scales.dof_pos,
            dq * self.cfg.normalization.obs_scales.dof_vel,
            self.last_action[0].detach().cpu().numpy(),
            filtered.astype(np.float32) - 0.5,
        )).astype(np.float32)
        if values.shape != (self.n_proprio,):
            raise RuntimeError(f'proprio shape {values.shape}, expected {self.n_proprio}')
        return torch.from_numpy(values).to(self.device).unsqueeze(0)

    def advance(self, proprio, action):
        masked_history = proprio.clone()
        masked_history[:, 6:8] = 0
        if self.step_count == 0:
            self.history[:] = masked_history[:, None, :]
        else:
            self.history = torch.cat((self.history[:, 1:],
                                      masked_history[:, None, :]), dim=1)
        self.last_action = action.detach().clone()
        self.step_count += 1

    def target_from_action(self, action):
        return self.default_q[None, :] + action.clamp(
            -self.clip_actions / self.action_scale,
            self.clip_actions / self.action_scale) * self.action_scale


class Go2StudentPolicy(Go2RuntimeState):
    """Eager MoE reference used only for export and offline parity checks."""

    def __init__(self, checkpoint, device='cpu', mode='parkour'):
        super().__init__(device=device, mode=mode)
        from rsl_rl.modules.actor_critic import Actor, get_activation
        from rsl_rl.modules.depth_backbone import (DepthOnlyFCBackbone58x87,
                                                   RecurrentDepthBackbone)
        from rsl_rl.modules.estimator import Estimator
        train = self.cfg
        policy_cfg = self.cfg.policy
        env = self.cfg.env

        self.actor = Actor(self.n_proprio, self.n_scan, env.num_actions,
                           policy_cfg.scan_encoder_dims, policy_cfg.actor_hidden_dims,
                           policy_cfg.priv_encoder_dims, self.n_priv_latent,
                           self.n_explicit, self.history_len,
                           get_activation(policy_cfg.activation),
                           tanh_encoder_output=policy_cfg.tanh_encoder_output).to(self.device)
        self.estimator = Estimator(self.n_proprio, self.n_explicit,
                                   hidden_dims=train.estimator.hidden_dims).to(self.device)
        backbone = DepthOnlyFCBackbone58x87(
            self.n_proprio, policy_cfg.scan_encoder_dims[-1],
            train.depth_encoder.hidden_dims)
        self.depth_encoder = RecurrentDepthBackbone(backbone, self.cfg).to(self.device)

        path = Path(checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        saved = torch.load(str(path), map_location=self.device)
        for key, module in (
                ('depth_actor_state_dict', self.actor),
                ('depth_encoder_state_dict', self.depth_encoder),
                ('estimator_state_dict', self.estimator)):
            if key not in saved:
                raise KeyError(f'{path} lacks {key}')
            module.load_state_dict(saved[key], strict=True)
            module.eval()
        self.checkpoint = path
        self.reset()

    def reset(self):
        super().reset()
        self.depth_latent = None
        self.predicted_yaw = None
        if hasattr(self, 'depth_encoder'):
            self.depth_encoder.hidden_states = None

    @torch.no_grad()
    def infer(self, proprio, depth=None):
        if tuple(proprio.shape) != (1, self.n_proprio):
            raise ValueError(f'proprio must be [1, {self.n_proprio}]')
        if depth is not None:
            if tuple(depth.shape) == (58, 87):
                depth = depth.unsqueeze(0)
            if tuple(depth.shape) != (1, 58, 87):
                raise ValueError('depth must be [58,87] or [1,58,87]')
            if not torch.isfinite(depth).all():
                raise ValueError('depth contains nonfinite values')
            clean_prop = proprio.clone()
            clean_prop[:, 6:8] = 0
            prediction = self.depth_encoder(depth.to(self.device), clean_prop)
            self.depth_latent = prediction[:, :-2]
            self.predicted_yaw = 1.5 * prediction[:, -2:]
        if self.depth_latent is None or self.predicted_yaw is None:
            raise RuntimeError('a fresh depth image is required before the first action')

        actor_prop = proprio.clone()  # joystick target heading, not vision yaw
        estimated_velocity = self.estimator(actor_prop)
        obs = torch.cat((
            actor_prop,
            torch.zeros((1, self.n_scan), device=self.device),
            estimated_velocity,
            torch.zeros((1, self.n_priv_latent), device=self.device),
            self.history.flatten(1)), dim=1)
        if obs.shape[1] != self.num_obs:
            raise RuntimeError(f'observation shape {obs.shape}, expected {self.num_obs}')
        obs = obs.clamp(-self.cfg.normalization.clip_observations,
                        self.cfg.normalization.clip_observations)
        action = self.actor(obs, hist_encoding=True,
                            scandots_latent=self.depth_latent)
        if not torch.isfinite(action).all():
            raise RuntimeError('policy returned nonfinite actions')
        self.advance(proprio, action)
        target = self.target_from_action(action)
        return action, target
