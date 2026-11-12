"""Export the Go2 MoE student as separate 10 Hz vision and 50 Hz actor JITs.

The vision JIT has explicit GRU state input/output. No teacher or legacy
Vision-only checkpoint is accepted; all checkpoint keys load strictly.

Example:
  python legged_gym/legged_gym/scripts/save_jit_new.py \
    --checkpoint legged_gym/logs/parkour-new/go2-moe-01/model_14000.pt \
    --output legged_gym/deploy_real/artifacts/go2-moe-14000
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from torch import nn


DEPLOY_DIR = Path(__file__).resolve().parents[2] / 'deploy_real'
sys.path.insert(0, str(DEPLOY_DIR))
from policy import Go2StudentPolicy  # noqa: E402


class MoEVisionStep(nn.Module):
    """One recurrent depth update; hidden state belongs to the vision process."""

    def __init__(self, encoder):
        super().__init__()
        self.base_backbone = encoder.base_backbone
        self.combination_mlp = encoder.combination_mlp
        self.rnn = encoder.rnn
        self.output_mlp = encoder.output_mlp
        self.terrain_moe = encoder.terrain_moe

    def forward(self, depth, proprio, hidden):
        masked = proprio.clone()
        masked[:, 6:8] = 0.0
        image_latent = self.base_backbone(depth)
        fused = self.combination_mlp(torch.cat((image_latent, masked), dim=-1))
        recurrent, next_hidden = self.rnn(fused[:, None, :], hidden)
        prediction = self.output_mlp(recurrent.squeeze(1))
        terrain_latent = self.terrain_moe(prediction[:, :32])
        return torch.cat((terrain_latent, prediction[:, 32:34]), dim=-1), next_hidden


class MoEActionStep(nn.Module):
    """Estimator, history encoder and depth actor at a single control tick."""

    def __init__(self, actor, estimator, clip_observations):
        super().__init__()
        self.estimator = estimator
        self.history_encoder = actor.history_encoder
        self.actor_backbone = actor.actor_backbone
        self.clip_observations = float(clip_observations)

    def forward(self, proprio, terrain_latent, history):
        estimated = self.estimator(proprio)
        clipped_proprio = torch.clamp(proprio, -self.clip_observations,
                                      self.clip_observations)
        clipped_estimated = torch.clamp(estimated, -self.clip_observations,
                                       self.clip_observations)
        clipped_history = torch.clamp(history, -self.clip_observations,
                                      self.clip_observations)
        history_latent = self.history_encoder(clipped_history)
        return self.actor_backbone(torch.cat((
            clipped_proprio, terrain_latent, clipped_estimated,
            history_latent), dim=-1))


def compare_outputs(eager, vision, action):
    torch.manual_seed(17)
    for _ in range(3):
        depth = torch.rand(1, 58, 87) - 0.5
        proprio = torch.randn(1, eager.n_proprio) * 0.15
        history = torch.randn(1, eager.history_len, eager.n_proprio) * 0.15
        hidden = torch.randn(1, 1, 512) * 0.1
        with torch.no_grad():
            vision_output, next_hidden = vision(depth, proprio, hidden)
            masked = proprio.clone()
            masked[:, 6:8] = 0
            eager.depth_encoder.hidden_states = hidden.clone()
            expected_vision = eager.depth_encoder(depth, masked)
            torch.testing.assert_allclose(vision_output, expected_vision,
                                          rtol=1e-5, atol=1e-6)
            torch.testing.assert_allclose(next_hidden,
                                          eager.depth_encoder.hidden_states,
                                          rtol=1e-5, atol=1e-6)

            output = action(proprio, vision_output[:, :32], history)
            explicit = eager.estimator(proprio)
            obs = torch.cat((proprio, torch.zeros(1, eager.n_scan),
                             explicit, torch.zeros(1, eager.n_priv_latent),
                             history.flatten(1)), dim=1)
            expected_action = eager.actor(
                obs.clamp(-eager.cfg.normalization.clip_observations,
                          eager.cfg.normalization.clip_observations),
                hist_encoding=True, scandots_latent=vision_output[:, :32])
            torch.testing.assert_allclose(output, expected_action,
                                          rtol=1e-5, atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    output = args.output.expanduser().resolve()
    eager = Go2StudentPolicy(checkpoint, device='cpu')
    vision = MoEVisionStep(eager.depth_encoder).eval()
    action = MoEActionStep(eager.actor, eager.estimator,
                           eager.cfg.normalization.clip_observations).eval()
    compare_outputs(eager, vision, action)

    with torch.no_grad():
        depth = torch.zeros(1, 58, 87)
        proprio = torch.zeros(1, eager.n_proprio)
        hidden = torch.zeros(1, 1, 512)
        history = torch.zeros(1, eager.history_len, eager.n_proprio)
        latent = torch.zeros(1, 32)
        vision_jit = torch.jit.trace(vision, (depth, proprio, hidden))
        action_jit = torch.jit.trace(action, (proprio, latent, history))
        compare_outputs(eager, vision_jit, action_jit)

    output.mkdir(parents=True, exist_ok=True)
    vision_file = output / 'moe_vision_jit.pt'
    action_file = output / 'moe_action_jit.pt'
    vision_jit.save(str(vision_file))
    action_jit.save(str(action_file))
    shutil.copyfile(DEPLOY_DIR / 'config.json', output / 'config.json')
    manifest = {
        'model': 'go2-moe-student',
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'vision_file': vision_file.name,
        'action_file': action_file.name,
        'vision_input': ['depth[1,58,87]', 'proprio[1,53]', 'hidden[1,1,512]'],
        'vision_output': ['terrain_and_yaw[1,34]', 'next_hidden[1,1,512]'],
        'action_input': ['proprio[1,53]', 'terrain_latent[1,32]',
                         'history[1,10,53]'],
        'action_output': 'action[1,12]',
        'vision_frequency_hz': 10,
        'action_frequency_hz': 50,
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    # Test the persisted files, not just the in-memory traces.
    with torch.no_grad():
        reloaded_vision = torch.jit.load(str(vision_file), map_location='cpu')
        reloaded_action = torch.jit.load(str(action_file), map_location='cpu')
        compare_outputs(eager, reloaded_vision, reloaded_action)
    print(f'Wrote {vision_file} and {action_file}; parity checks passed')


if __name__ == '__main__':
    main()
