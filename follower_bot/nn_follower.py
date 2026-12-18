import math
import os
import time

import numpy as np
import rclpy
import torch
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from follower_bot.nn_model import Net

MIN_AREA = 15.0          # same "ball lost" threshold as hsv_follower
F, R, W = 138.56, 0.15, 160
AREA_RATIO = 0.989       # measured median of (blob area / on-axis-formula area / 1/cos^3)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def to_detection(logit, b30, d4):
    """NN outputs -> (cx, cy, area) as detect_red would report them, or None if lost."""
    if logit <= 0:
        return None
    b = math.radians(clamp(b30 * 30.0, -55.0, 55.0))
    d = clamp(d4 * 4.0, 0.4, 4.0)
    beta = math.asin(R / d)
    cx = W / 2 - 0.5 - F * (math.tan(b + beta) + math.tan(b - beta)) / 2
    area = AREA_RATIO * math.pi * (F * R) ** 2 / (d * d - R * R) / math.cos(b) ** 3
    if area < MIN_AREA:
        return None
    return cx, 59.5, area


class NnFollower(Node):
    def __init__(self):
        super().__init__('nn_follower')
        self.declare_parameter('k_ang', 1.2)
        self.declare_parameter('kd', 1.5e-4)
        self.declare_parameter('target_area', 2500.0)
        self.declare_parameter('max_lin', 0.4)
        self.declare_parameter('max_ang', 1.0)
        self.declare_parameter('search_ang', 0.5)
        self.declare_parameter('model_path', '')
        path = self.get_parameter('model_path').value or os.path.join(
            get_package_share_directory('follower_bot'), 'models', 'model.pt')
        torch.set_num_threads(2)
        self.net = Net()
        self.net.load_state_dict(torch.load(path, map_location='cpu'))
        self.net.eval()
        with torch.no_grad():
            self.net(torch.zeros(1, 3, 120, 160))   # warm-up
        self.get_logger().info('model loaded: %s' % path)
        self.times = []
        self.bridge = CvBridge()
        self.last_err = 1.0
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Image, '/camera/image_raw', self.on_image,
                                 qos_profile_sensor_data)

    def on_image(self, msg):
        p = lambda name: self.get_parameter(name).value
        rgb = self.bridge.imgmsg_to_cv2(msg, 'rgb8')
        if rgb.shape != (120, 160, 3):
            self.get_logger().error('unexpected image shape %s' % (rgb.shape,),
                                    throttle_duration_sec=2.0)
            return
        t0 = time.perf_counter()
        x = torch.tensor(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0)
        with torch.no_grad():
            out = self.net(x)[0].tolist()
        self.times.append((time.perf_counter() - t0) * 1000)
        if len(self.times) >= 150:
            self.get_logger().info('inference ms p50 %.1f p95 %.1f (last 150 frames)'
                                   % (np.percentile(self.times, 50),
                                      np.percentile(self.times, 95)))
            self.times.clear()
        w = rgb.shape[1]
        cmd = Twist()
        det = to_detection(*out)
        if det is None:
            cmd.angular.z = -math.copysign(p('search_ang'), self.last_err)
            self.get_logger().info('ball lost, searching',
                                   throttle_duration_sec=1.0)
        else:
            cx, _, area = det
            err = (cx - w / 2) / (w / 2)
            self.last_err = err
            cmd.angular.z = clamp(-p('k_ang') * err, -p('max_ang'), p('max_ang'))
            cmd.linear.x = clamp(p('kd') * (p('target_area') - area),
                                 -0.15, p('max_lin'))
            self.get_logger().info(
                'nn b %.1f d %.2f | cx %.1f area %.0f -> v %.2f w %.2f'
                % (out[1] * 30, out[2] * 4, cx, area, cmd.linear.x, cmd.angular.z),
                throttle_duration_sec=1.0)
        self.pub.publish(cmd)


def main():
    rclpy.init()
    node = NnFollower()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
