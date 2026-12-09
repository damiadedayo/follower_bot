import math

import cv2
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

MIN_AREA = 15.0  # pixels; fewer red pixels than this counts as "ball lost"


def detect_red(bgr):
    """Return (cx, cy, area) of red pixels in a BGR image, or None."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = (cv2.inRange(hsv, (0, 120, 70), (10, 255, 255))
            | cv2.inRange(hsv, (170, 120, 70), (180, 255, 255)))
    m = cv2.moments(mask, binaryImage=True)
    if m['m00'] < MIN_AREA:
        return None
    return m['m10'] / m['m00'], m['m01'] / m['m00'], m['m00']


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class HsvFollower(Node):
    def __init__(self):
        super().__init__('hsv_follower')
        self.declare_parameter('k_ang', 1.2)
        self.declare_parameter('kd', 1.5e-4)
        self.declare_parameter('target_area', 2500.0)
        self.declare_parameter('max_lin', 0.4)
        self.declare_parameter('max_ang', 1.0)
        self.declare_parameter('search_ang', 0.5)
        self.bridge = CvBridge()
        self.last_err = 1.0
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Image, '/camera/image_raw', self.on_image,
                                 qos_profile_sensor_data)

    def on_image(self, msg):
        p = lambda name: self.get_parameter(name).value
        bgr = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        w = bgr.shape[1]
        cmd = Twist()
        det = detect_red(bgr)
        if det is None:
            # lost: spin toward the side where the ball was last seen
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
                'cx %.1f area %.0f -> v %.2f w %.2f'
                % (cx, area, cmd.linear.x, cmd.angular.z),
                throttle_duration_sec=1.0)
        self.pub.publish(cmd)


def main():
    rclpy.init()
    node = HsvFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
