import subprocess, time
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

# robot at origin, yaw 0; camera sits 0.21 m ahead of the robot origin
POSES = [('A ahead-left 1.86 m', 2.0, 0.5),
         ('B close 0.69 m', 0.9, 0.0),
         ('C far-right 2.96 m', 3.0, -1.0),
         ('D behind (lost)', -2.0, 0.0)]


def place(bx, by):
    req = ('pose: {name: "follower", position: {x: 0, y: 0, z: 0}, orientation: {z: 0, w: 1}} '
           'pose: {name: "ball", position: {x: %.3f, y: %.3f, z: 0.15}}' % (bx, by))
    r = subprocess.run(['ign', 'service', '-s', '/world/follow_world/set_pose_vector',
                        '--reqtype', 'ignition.msgs.Pose_V', '--reptype', 'ignition.msgs.Boolean',
                        '--timeout', '2000', '--req', req], capture_output=True, text=True)
    assert 'true' in r.stdout, r.stdout + r.stderr


def main():
    rclpy.init()
    node = Node('cmp_cmd')
    buf = {'hsv': [], 'nn': []}
    node.create_subscription(Twist, '/cmd_hsv', lambda m: buf['hsv'].append((m.linear.x, m.angular.z)), 10)
    node.create_subscription(Twist, '/cmd_nn', lambda m: buf['nn'].append((m.linear.x, m.angular.z)), 10)

    def spin(sec):
        t = time.time()
        while time.time() - t < sec:
            rclpy.spin_once(node, timeout_sec=0.05)

    spin(1.0)
    dv, dw = [], []
    for name, bx, by in POSES:
        place(bx, by)
        spin(1.5)                      # settle: new frame has reached both nodes
        buf['hsv'].clear(); buf['nn'].clear()
        spin(1.5)                      # collect
        if not buf['hsv'] or not buf['nn']:
            print('%-20s no messages: hsv %d nn %d' % (name, len(buf['hsv']), len(buf['nn'])))
            continue
        h, n = np.mean(buf['hsv'], axis=0), np.mean(buf['nn'], axis=0)
        print('%-20s | HSV v %6.3f w %6.3f | NN v %6.3f w %6.3f | dv %.3f dw %.3f | msgs %d/%d'
              % (name, h[0], h[1], n[0], n[1], abs(h[0] - n[0]), abs(h[1] - n[1]), len(buf['hsv']), len(buf['nn'])))
        if not name.startswith('D'):
            dv.append(abs(h[0] - n[0])); dw.append(abs(h[1] - n[1]))
    if dv:
        print('max |dv| %.3f  max |dw| %.3f  (poses A-C)' % (max(dv), max(dw)))
    node.destroy_node()
    rclpy.shutdown()


main()
