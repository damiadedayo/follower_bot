import sys, time, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

topic = sys.argv[1] if len(sys.argv) > 1 else '/camera/image_raw'
rclpy.init()
node = Node('measure')
sim, wall = [], []

def cb(m):
    sim.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
    wall.append(time.time())

node.create_subscription(Image, topic, cb, qos_profile_sensor_data)
t0 = time.time()
while rclpy.ok() and len(sim) < 60 and time.time() - t0 < 30:
    rclpy.spin_once(node, timeout_sec=1.0)

if len(sim) < 2:
    print('no frames received')
else:
    d = [b - a for a, b in zip(sim, sim[1:])]
    mean = sum(d) / len(d)
    print('sim gap min/mean/max: %.3f %.3f %.3f' % (min(d), mean, max(d)))
    print('sim-time Hz: %.1f' % (1 / mean))
    print('wall-clock Hz: %.1f' % ((len(sim) - 1) / (wall[-1] - wall[0])))
    print('out-of-order stamps:', sum(1 for x in d if x <= 0))
node.destroy_node()
rclpy.shutdown()
