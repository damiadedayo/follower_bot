#!/usr/bin/env python3
"""Stage-1 static-scene collector: place ball+robot, settle, capture ONE frame, label from ground truth."""
import argparse, csv, json, math, os, subprocess, sys, time
import cv2, numpy as np, rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from tf2_msgs.msg import TFMessage
from follower_bot.hsv_follower import detect_red

F, CAM_OFF, R = 138.56, 0.21, 0.15
POSE_TOPIC = '/world/follow_world/dynamic_pose/info'
COLS = ['scene', 'seed', 'robot_x', 'robot_y', 'robot_yaw_deg', 'ball_x', 'ball_y',
        'distance_m', 'bearing_deg', 'vis_geo', 'hsv_cx', 'hsv_cy', 'hsv_area',
        'pred_cx', 'resid_px', 'img_stamp', 't_set', 'wall_s']


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def truth(rx, ry, ryaw, bx, by):
    cx, cy = rx + CAM_OFF * math.cos(ryaw), ry + CAM_OFF * math.sin(ryaw)
    dx, dy = bx - cx, by - cy
    return math.hypot(dx, dy), wrap(math.degrees(math.atan2(dy, dx) - ryaw))


def sample(seed, i):
    rng = np.random.default_rng([seed, i])
    x, y = rng.uniform(-3, 3, 2)
    yaw = rng.uniform(-math.pi, math.pi)
    cx, cy = x + CAM_OFF * math.cos(yaw), y + CAM_OFF * math.sin(yaw)
    if rng.random() < 0.8:
        b = rng.uniform(-33, 33)
    else:
        b = rng.choice([-1, 1]) * rng.uniform(40, 180)
    d = rng.uniform(0.4, 4.0)
    a = yaw + math.radians(b)
    return float(x), float(y), float(yaw), cx + d * math.cos(a), cy + d * math.sin(a)


class Collector:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node('collector')
        self.bridge = CvBridge()
        self.clock, self.img, self.img_n, self.npose, self.poses = 0.0, None, 0, 0, {}
        q = qos_profile_sensor_data
        self.node.create_subscription(Clock, '/clock', self.on_clock, q)
        self.node.create_subscription(Image, '/camera/image_raw', self.on_img, q)
        self.node.create_subscription(TFMessage, POSE_TOPIC, self.on_pose, q)
        self.cmd = self.node.create_publisher(Twist, '/cmd_vel', 10)

    def on_clock(self, m):
        self.clock = m.clock.sec + m.clock.nanosec * 1e-9

    def on_img(self, m):
        self.img, self.img_n = m, self.img_n + 1

    def on_pose(self, m):
        for t in m.transforms:
            if t.child_frame_id in ('ball', 'follower'):
                tr, q = t.transform.translation, t.transform.rotation
                self.poses[t.child_frame_id] = (tr.x, tr.y, tr.z, yaw_of(q))
        self.npose += 1

    def spin(self, sec=0.02):
        rclpy.spin_once(self.node, timeout_sec=sec)

    def spin_for(self, sec):
        t0 = time.time()
        while time.time() - t0 < sec:
            self.spin(0.01)

    def close(self, rx, ry, ryaw, bx, by):
        f, b = self.poses.get('follower'), self.poses.get('ball')
        if f is None or b is None:
            return False
        return (abs(f[0] - rx) < 0.01 and abs(f[1] - ry) < 0.01
                and abs(wrap(math.degrees(f[3] - ryaw))) < 0.5
                and abs(b[0] - bx) < 0.01 and abs(b[1] - by) < 0.01 and abs(b[2] - R) < 0.005)

    def scene(self, i, seed, out):
        t_wall = time.time()
        rx, ry, ryaw, bx, by = sample(seed, i)
        req = ('pose: {name: "follower", position: {x: %.6f, y: %.6f, z: 0}, '
               'orientation: {z: %.6f, w: %.6f}} '
               'pose: {name: "ball", position: {x: %.6f, y: %.6f, z: 0.15}}'
               % (rx, ry, math.sin(ryaw / 2), math.cos(ryaw / 2), bx, by))
        for _try in range(3):
            r = subprocess.run(['ign', 'service', '-s', '/world/follow_world/set_pose_vector',
                                '--reqtype', 'ignition.msgs.Pose_V', '--reptype', 'ignition.msgs.Boolean',
                                '--timeout', '2000', '--req', req], capture_output=True, text=True)
            if 'true' in r.stdout:
                break
        else:
            return None, 'service_fail'
        self.spin_for(0.1)
        t_set = self.clock
        ok, last_n, mark, t0 = 0, self.npose, None, time.time()
        while time.time() - t0 < 15:
            self.spin(0.02)
            if self.npose != last_n:
                last_n = self.npose
                ok = ok + 1 if self.close(rx, ry, ryaw, bx, by) else 0
            if ok >= 5 and mark is None:
                mark = self.img_n
            if mark is not None and self.img_n > mark:
                s = self.img.header.stamp
                if s.sec + s.nanosec * 1e-9 > t_set + 0.2:
                    break
        else:
            return None, 'timeout'
        msg = self.img
        self.spin_for(0.1)
        if not self.close(rx, ry, ryaw, bx, by):
            return None, 'pose_changed'
        f, b = self.poses['follower'], self.poses['ball']
        d, bear = truth(f[0], f[1], f[3], b[0], b[1])
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        cv2.imwrite(os.path.join(out, 'images', '%06d.png' % i), img)
        res = detect_red(img)
        cx, cy, area = res if res else (float('nan'), float('nan'), 0.0)
        pred = 79.5 - F * math.tan(math.radians(bear)) if abs(bear) < 80 else float('nan')
        vis = int(abs(bear) < 30 + math.degrees(math.asin(R / d)))
        st = msg.header.stamp
        return [i, seed, f[0], f[1], math.degrees(f[3]), b[0], b[1], d, bear, vis,
                cx, cy, area, pred, cx - pred, st.sec + st.nanosec * 1e-9, t_set,
                time.time() - t_wall], 'ok'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default='~/dataset_pilot')
    ap.add_argument('--max-new', type=int, default=0)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    commit = subprocess.run(['git', '-C', pkg, 'rev-parse', '--short', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
    mp = os.path.join(out, 'meta.json')
    if not os.path.exists(mp):
        json.dump({'seed': a.seed, 'git': commit, 'f_px': F, 'cam_off': CAM_OFF, 'ball_r': R,
                   'image': [160, 120], 'sampling': 'robot xy U(-3,3), yaw U(-pi,pi); 80% bearing U(-33,33), '
                   '20% |bearing| U(40,180); dist U(0.4,4)', 'spec': 'v1.1'}, open(mp, 'w'), indent=1)
    lp, ep = os.path.join(out, 'labels.csv'), os.path.join(out, 'events.log')
    done = set()
    if os.path.exists(lp):
        done |= {int(r['scene']) for r in csv.DictReader(open(lp))}
    if os.path.exists(ep):
        done |= {int(l.split(',')[0]) for l in open(ep) if l.strip()}
    new = not os.path.exists(lp)
    fh, ev = open(lp, 'a', newline=''), open(ep, 'a')
    w = csv.writer(fh)
    if new:
        w.writerow(COLS)
    c = Collector()
    counts, t_start = {}, time.time()
    try:
        c.cmd.publish(Twist())
        c.spin_for(0.3)
        alltodo = [i for i in range(a.n) if i not in done]
        todo = alltodo[:a.max_new] if a.max_new else alltodo
        for k, i in enumerate(todo):
            row, why = c.scene(i, a.seed, out)
            counts[why] = counts.get(why, 0) + 1
            if row:
                w.writerow(row)
                fh.flush()
            else:
                ev.write('%d,%s\n' % (i, why))
                ev.flush()
            if (k + 1) % 25 == 0:
                el = time.time() - t_start
                print('%d/%d  %s  elapsed %.0fs  eta %.0fs' % (k + 1, len(todo), counts, el,
                                                              el / (k + 1) * (len(todo) - k - 1)))
    finally:
        print('final', counts)
        c.node.destroy_node()
        rclpy.shutdown()
    return 10 if len(alltodo) > len(todo) else 0


if __name__ == '__main__':
    sys.exit(main())
