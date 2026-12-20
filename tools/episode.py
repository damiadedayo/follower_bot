#!/usr/bin/env python3
"""Closed-loop episode runner (Phase 8 spec v2.0). The follower node must already be running."""
import argparse, csv, math, os, random, subprocess, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from tf2_msgs.msg import TFMessage

CAM, BALL_R = 0.21, 0.15
TARGET, D_TOL, B_TOL, DISP_TOL = 0.75, 0.10, 3.0, 0.05


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def place(bx, by):
    req = ('pose: {name: "follower", position: {x: 0, y: 0, z: 0}, orientation: {z: 0, w: 1}} '
           'pose: {name: "ball", position: {x: %.4f, y: %.4f, z: 0.15}}' % (bx, by))
    r = subprocess.run(['ign', 'service', '-s', '/world/follow_world/set_pose_vector',
                        '--reqtype', 'ignition.msgs.Pose_V', '--reptype', 'ignition.msgs.Boolean',
                        '--timeout', '2000', '--req', req], capture_output=True, text=True)
    assert 'true' in r.stdout, r.stdout + r.stderr


class Run(Node):
    def __init__(self):
        super().__init__('episode_runner')
        self.clock, self.t0, self.recording, self.rows = None, None, False, []
        self.last_wall, self.target, self.lag = 0.0, (0.0, 0.0), float('nan')
        be = lambda depth: QoSProfile(depth=depth, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Clock, '/clock', self.on_clock, be(5))
        self.create_subscription(TFMessage, '/world/follow_world/dynamic_pose/info', self.on_pose, be(200))

    def on_clock(self, m):
        self.clock = m.clock.sec + m.clock.nanosec * 1e-9

    def on_pose(self, m):
        now = time.perf_counter()
        gap, self.last_wall = now - self.last_wall, now
        if not self.recording or self.clock is None:
            return
        d = {t.child_frame_id: t.transform for t in m.transforms}
        f, b = d.get('follower'), d.get('ball')
        if f is None or b is None:
            return
        if self.t0 is None:
            if gap < 0.008 or math.hypot(b.translation.x - self.target[0], b.translation.y - self.target[1]) > 0.02:
                return      # still draining old queued messages
            self.t0 = self.clock
            self.lag = math.hypot(f.translation.x, f.translation.y)
        q = f.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        fx, fy = f.translation.x, f.translation.y
        dx = b.translation.x - (fx + CAM * math.cos(yaw))
        dy = b.translation.y - (fy + CAM * math.sin(yaw))
        self.rows.append((self.clock - self.t0, fx, fy, yaw, b.translation.x, b.translation.y,
                          math.hypot(dx, dy), math.degrees(wrap(math.atan2(dy, dx) - yaw))))


def episode(node, seed, T, stem, follower):
    rng = random.Random(seed)
    d0, b0 = rng.uniform(1.0, 3.0), rng.uniform(-25.0, 25.0)
    bx = CAM + d0 * math.cos(math.radians(b0))
    by = d0 * math.sin(math.radians(b0))
    node.rows.clear(); node.t0 = None; node.recording = False; node.target = (bx, by); node.lag = float('nan')
    place(bx, by)
    node.last_wall = time.perf_counter()
    node.recording = True
    wall0 = time.time()
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.02)
        if node.rows and node.rows[-1][0] >= T:
            break
        if time.time() - wall0 > 3 * T + 30:
            break
    wall = time.time() - wall0
    node.recording = False
    if len(node.rows) < 50:
        print('seed %d: only %d pose rows, skipped' % (seed, len(node.rows)))
        return None
    R = np.array(node.rows)
    t, dist, bear = R[:, 0], R[:, 6], R[:, 7]
    k0 = int(np.argmax(t >= 0.3))
    bxy = R[k0, 4:6]
    reset_ok = math.hypot(*(bxy - [bx, by])) < 0.05 and math.hypot(R[k0, 1], R[k0, 2]) < 0.2
    disp = float(np.hypot(R[k0:, 4] - bxy[0], R[k0:, 5] - bxy[1]).max())
    vis = np.abs(bear) < 30 + np.degrees(np.arcsin(BALL_R / np.maximum(dist, BALL_R + 0.01)))
    loss = bool(((t >= 2) & ~vis).any())
    track = float(np.abs(bear[t >= 5]).mean())
    ok = (np.abs(dist - TARGET) <= D_TOL) & (np.abs(bear) <= B_TOL)
    if ok[-1]:
        bad = np.where(~ok)[0]
        t_settle = float(t[bad[-1] + 1]) if len(bad) else 0.0
    else:
        t_settle = float('nan')
    success = bool(ok[-1] and disp <= DISP_TOL)
    with open('%s_steps_%s_%d.csv' % (stem, follower, seed), 'w', newline='') as g:
        w = csv.writer(g)
        w.writerow(['t', 'x', 'y', 'yaw', 'ball_x', 'ball_y', 'dist', 'bearing_deg'])
        w.writerows(R[::6].round(4).tolist())
    print('%-4s seed %4d | start d %.2f b %+5.1f | final d %.3f b %+5.2f | ok %d loss %d disp %.3f | '
          'track %.2f deg | settle %5.1f s | rows %d rtf %.2f%s'
          % (follower, seed, d0, b0, dist[-1], bear[-1], success, loss, disp, track, t_settle,
             len(R), T / wall, '' if reset_ok else '  !RESET'))
    return [follower, seed, round(d0, 3), round(b0, 2), round(dist[-1], 4), round(bear[-1], 3),
            int(success), int(loss), round(disp, 4), round(track, 3), round(t_settle, 2),
            len(R), round(T / wall, 3), int(reset_ok), round(node.lag, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--follower', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--T', type=float, default=40.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rclpy.init()
    node = Run()
    t = time.time()
    while node.clock is None and time.time() - t < 10:
        rclpy.spin_once(node, timeout_sec=0.1)
    assert node.clock is not None, 'no /clock messages'
    new = not os.path.exists(out)
    f = open(out, 'a', newline='')
    w = csv.writer(f)
    if new:
        w.writerow(['follower', 'seed', 'd0', 'b0', 'final_d', 'final_b', 'success', 'loss', 'disp',
                    'track_deg', 't_settle', 'rows', 'rtf', 'reset_ok', 'lag'])
    n = k = 0
    for seed in a.seeds:
        row = episode(node, seed, a.T, os.path.splitext(out)[0], a.follower)
        if row:
            w.writerow(row); f.flush()
            n += 1; k += row[6]
    if n:
        lo, hi = wilson(k, n)
        print('%s: %d/%d success, Wilson 95%% [%.2f, %.2f]' % (a.follower, k, n, lo, hi))
    f.close()
    node.destroy_node()
    rclpy.shutdown()


main()
