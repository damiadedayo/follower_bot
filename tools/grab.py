import os, sys, time, rclpy, cv2
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

out = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/frame.png')
rclpy.init()
node = rclpy.create_node('grab')
got = []
node.create_subscription(Image, '/camera/image_raw', got.append, qos_profile_sensor_data)
t0 = time.time()
while rclpy.ok() and not got and time.time() - t0 < 10:
    rclpy.spin_once(node, timeout_sec=0.5)
if got:
    img = CvBridge().imgmsg_to_cv2(got[0], 'bgr8')
    cv2.imwrite(out, img)
    print('saved', out, img.shape)
else:
    print('no frame received')
node.destroy_node()
rclpy.shutdown()
