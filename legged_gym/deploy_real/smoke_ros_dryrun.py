"""Exercise the ROS2 controller state machine without publishing to /lowcmd."""

import struct
import sys

import rclpy
from std_msgs.msg import Float32MultiArray
from unitree_go.msg import LowState
from unitree_api.msg import Response

from run_go2 import main


def run_sequence(node):
    assert not node.live
    state = LowState()
    state.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
    for i, q in enumerate(node.worker.state.default_q_np):
        state.motor_state[i].q = float(q)

    def remote(keys, ly=0.55):
        raw = bytearray(40)
        raw[2:4] = keys.to_bytes(2, 'little')
        struct.pack_into('<f', raw, 20, ly)
        state.wireless_remote = list(raw)
        node.on_low_state(state)

    remote(2)
    assert node.mode == 'ALIGN', node.mode
    node.align_since -= 3.0
    node.tick()
    assert node.mode == 'HOLD', node.mode
    node.hold_since -= 2.0
    remote(0)
    remote(2048, ly=0.0)
    assert node.mode == 'HOLD', 'neutral stick must not arm the policy'
    remote(0)
    remote(2048)
    assert node.mode == 'WAIT_VISION', node.mode
    latent = Float32MultiArray()
    latent.data = [float(node.epoch)] + [0.0] * 34
    node.on_vision(latent)
    node.tick()
    assert node.mode == 'RAMP', node.mode
    node.ramp_since -= 2.0
    node.tick()
    assert node.mode == 'ACTIVE', node.mode
    remote(0)
    remote(16)
    assert node.mode == 'SPORT', node.mode
    # Exercise the live handover logic while the publisher still points only
    # to the isolated dry-run topic. No /lowcmd publisher is created.
    class FakePublisher:
        def publish(self, message):
            self.last = message

    node.live = True
    node.state_pub = FakePublisher()
    remote(0)
    remote(2)
    assert node.mode == 'SWITCHING', node.mode
    response = Response()
    response.header.identity.api_id = 1001
    response.header.identity.id = node.switch_id + 1
    response.data = '{"name":"sport_mode","status":0}'
    node.on_service_response(response)
    assert node.mode == 'SWITCHING', 'wrong request ID must be ignored'
    response.header.identity.id = node.switch_id
    node.on_service_response(response)
    assert node.mode == 'ALIGN', node.mode
    remote(0)
    remote(16)
    assert node.mode == 'EXITING', node.mode
    response.header.identity.id = node.switch_id
    response.data = '{"name":"sport_mode","status":1}'
    node.on_service_response(response)
    assert node.mode == 'SPORT', node.mode
    node.live = False
    print('ROS dry-run: ALIGN -> HOLD -> WAIT_VISION -> RAMP -> ACTIVE -> SPORT OK')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: smoke_ros_dryrun.py ARTIFACT_DIR')
    artifact_dir = sys.argv[1]
    rclpy.spin = run_sequence
    sys.argv = ['run_go2.py', '--artifact-dir', artifact_dir]
    main()
