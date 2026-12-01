"""10 Hz Go2 MoE vision process: D435i -> depth GRU/MoE JIT -> ROS2 latent.

Input /parkour/proprio: Float32MultiArray [epoch, 53 proprio values] at 50 Hz.
Output /parkour/vision_latent: [epoch, 34 encoder values] at 10 Hz.
The actor process owns the epoch; changing it clears the GRU hidden state.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from depth_camera import preprocess_depth_m, valid_depth_ratio


class VisionWorker:
    def __init__(self, artifact_dir, device='cpu'):
        directory = Path(artifact_dir).expanduser().resolve()
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['model'] != 'go2-moe-student':
            raise ValueError('The artifact is not a Go2 MoE student')
        self.device = torch.device(device)
        self.model = torch.jit.load(
            str(directory / manifest['vision_file']), map_location=self.device).eval()
        self.hidden = torch.zeros((1, 1, 512), device=self.device)

    def reset(self):
        self.hidden.zero_()

    @torch.no_grad()
    def step(self, depth, proprio):
        if tuple(depth.shape) != (1, 58, 87) or tuple(proprio.shape) != (1, 53):
            raise ValueError('vision needs depth [1,58,87] and proprio [1,53]')
        output, self.hidden = self.model(
            depth.to(self.device), proprio.to(self.device), self.hidden)
        if output.shape != (1, 34) or not torch.isfinite(output).all():
            raise RuntimeError('invalid vision output')
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-dir', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--crop-top', type=int, default=60)
    parser.add_argument('--crop-bottom', type=int, default=100)
    parser.add_argument('--crop-left', type=int, default=80)
    parser.add_argument('--crop-right', type=int, default=36)
    parser.add_argument('--proprio-topic', default='/parkour/proprio')
    parser.add_argument('--latent-topic', default='/parkour/vision_latent')
    parser.add_argument('--proprio-timeout', type=float, default=0.25)
    parser.add_argument('--min-valid-depth-ratio', type=float, default=0.15,
                        help='Reject depth frames with too few measurements in 0.05-2 m')
    args = parser.parse_args()
    if (args.fps < 10 or args.proprio_timeout <= 0 or
            not 0 <= args.min_valid_depth_ratio <= 1):
        parser.error('camera FPS must be at least 10 and timeout positive')

    import pyrealsense2 as rs
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray

    worker = VisionWorker(args.artifact_dir, args.device)

    class VisionNode(Node):
        def __init__(self):
            super().__init__('go2_moe_vision')
            self.worker = worker
            self.epoch = None
            self.proprio = None
            self.proprio_time = 0.0
            self.previous_depth = None
            self.last_warning_time = 0.0
            self.crop = (args.crop_top, args.crop_bottom,
                         args.crop_left, args.crop_right)
            self.publisher = self.create_publisher(
                Float32MultiArray, args.latent_topic, 1)
            self.create_subscription(Float32MultiArray, args.proprio_topic,
                                     self.on_proprio, 1)
            self.pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.depth, args.width, args.height,
                                 rs.format.z16, args.fps)
            profile = self.pipeline.start(config)
            self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
            self.timer = self.create_timer(0.1, self.tick)
            self.get_logger().info(
                f'MoE vision JIT at 10 Hz; crop={self.crop}, scale={self.scale:g} m/unit')

        def on_proprio(self, msg):
            values = np.asarray(msg.data, dtype=np.float32)
            if values.shape != (54,) or not np.all(np.isfinite(values)):
                self.warn('Discarded invalid proprio message')
                return
            epoch = int(values[0])
            if epoch < 0 or float(epoch) != float(values[0]):
                self.warn('Invalid epoch in proprio message')
                return
            if epoch != self.epoch:
                self.worker.reset()
                self.previous_depth = None
                self.epoch = epoch
            self.proprio = torch.from_numpy(values[1:].copy()).view(1, 53)
            self.proprio_time = time.monotonic()

        def warn(self, message):
            now = time.monotonic()
            if now - self.last_warning_time > 1:
                self.get_logger().warn(message)
                self.last_warning_time = now

        def tick(self):
            if (self.proprio is None or
                    time.monotonic() - self.proprio_time > args.proprio_timeout):
                return
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=500)
                frame = frames.get_depth_frame()
                if not frame:
                    self.warn('No depth frame')
                    return
                raw = np.asanyarray(frame.get_data()).astype(np.float32)
                depth_m = raw * self.scale
                valid_ratio = valid_depth_ratio(depth_m, self.crop)
                if valid_ratio < args.min_valid_depth_ratio:
                    self.warn(f'Depth frame rejected: valid ratio {valid_ratio:.1%}')
                    return
                latest = torch.from_numpy(preprocess_depth_m(
                    depth_m, self.crop)).unsqueeze(0)
                # Simulation provides the preceding sampled depth frame.
                depth = self.previous_depth if self.previous_depth is not None else latest
                self.previous_depth = latest
                output = self.worker.step(depth, self.proprio)
                message = Float32MultiArray()
                message.data = [float(self.epoch)] + output[0].cpu().tolist()
                self.publisher.publish(message)
            except Exception as exc:
                self.warn(f'Vision update failed: {exc}')

        def close(self):
            self.pipeline.stop()

    rclpy.init()
    node = None
    try:
        node = VisionNode()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
