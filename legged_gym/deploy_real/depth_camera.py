"""D435i depth publisher for the Go2 student policy (ROS2, 58 × 87)."""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F


def valid_depth_ratio(depth_m, crop, near_m=0.05, far_m=2.0):
    """Fraction of cropped pixels with a measured depth in the trained range."""
    image = np.asarray(depth_m, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError('depth must be 2-D')
    top, bottom, left, right = crop
    if min(crop) < 0 or top + bottom >= image.shape[0] or left + right >= image.shape[1]:
        raise ValueError(f'invalid crop {crop} for image {image.shape}')
    end_y = image.shape[0] - bottom if bottom else image.shape[0]
    end_x = image.shape[1] - right if right else image.shape[1]
    cropped = image[top:end_y, left:end_x]
    return float(np.mean(np.isfinite(cropped) & (cropped >= near_m) &
                         (cropped <= far_m)))


def preprocess_depth_m(depth_m, crop, far_clip=2.0):
    """Match the simulator's clipped bicubic depth normalization.

    The crop is hardware calibration, expressed as top, bottom, left, right
    pixel counts for the physical camera. Simulator values are negative metres;
    RealSense values are positive metres, so the output is depth/far_clip - 0.5.
    """
    image = np.asarray(depth_m, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError(f'depth must be 2-D, got {image.shape}')
    top, bottom, left, right = crop
    if min(crop) < 0 or top + bottom >= image.shape[0] or left + right >= image.shape[1]:
        raise ValueError(f'invalid crop {crop} for image {image.shape}')
    h_end = image.shape[0] - bottom if bottom else image.shape[0]
    w_end = image.shape[1] - right if right else image.shape[1]
    image = image[top:h_end, left:w_end]
    image = np.nan_to_num(image, nan=far_clip, posinf=far_clip, neginf=0.0)
    # RealSense zero is an invalid measurement; use far distance rather than
    # encoding it as a nearby obstacle.
    image[image <= 0] = far_clip
    tensor = torch.from_numpy(np.clip(image, 0.0, far_clip).copy())[None, None]
    resized = F.interpolate(tensor, size=(58, 87), mode='bicubic',
                            align_corners=False)[0, 0]
    return (resized / far_clip - 0.5).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--crop-top', type=int, default=60)
    parser.add_argument('--crop-bottom', type=int, default=100)
    parser.add_argument('--crop-left', type=int, default=80)
    parser.add_argument('--crop-right', type=int, default=36)
    parser.add_argument('--topic', default='/forward_depth_image')
    args = parser.parse_args()

    import pyrealsense2 as rs
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray

    class DepthCamera(Node):
        def __init__(self):
            super().__init__('go2_parkour_depth')
            self.publisher = self.create_publisher(Float32MultiArray, args.topic, 1)
            self.pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.depth, args.width, args.height,
                                 rs.format.z16, args.fps)
            profile = self.pipeline.start(config)
            self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
            self.crop = (args.crop_top, args.crop_bottom,
                         args.crop_left, args.crop_right)
            self.timer = self.create_timer(1.0 / args.fps, self.capture)
            self.last_notice = 0.0
            self.get_logger().info(
                f'D435i scale={self.scale:g} m/unit; crop={self.crop}; '
                f'publishing normalized [58,87] on {args.topic}')

        def capture(self):
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=1000)
                frame = frames.get_depth_frame()
                if not frame:
                    return
                raw = np.asanyarray(frame.get_data()).astype(np.float32)
                depth = preprocess_depth_m(raw * self.scale, self.crop)
                message = Float32MultiArray()
                message.data = depth.ravel().tolist()
                self.publisher.publish(message)
            except Exception as exc:
                now = time.monotonic()
                if now - self.last_notice > 2:
                    self.get_logger().error(f'Depth capture failed: {exc}')
                    self.last_notice = now

        def close(self):
            self.pipeline.stop()

    rclpy.init()
    node = None
    try:
        node = DepthCamera()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
