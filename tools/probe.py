import sys, os, math, time, subprocess, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect import sample
i = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
rx, ry, ryaw, bx, by = sample(2, i)
req = ('pose: {name: "follower", position: {x: %.6f, y: %.6f, z: 0}, orientation: {z: %.6f, w: %.6f}} '
       'pose: {name: "ball", position: {x: %.6f, y: %.6f, z: 0.15}}' % (rx, ry, math.sin(ryaw / 2), math.cos(ryaw / 2), bx, by))
cmd = ['ign', 'service', '-s', '/world/follow_world/set_pose_vector', '--reqtype', 'ignition.msgs.Pose_V',
       '--reptype', 'ignition.msgs.Boolean', '--timeout', '2000', '--req', req]
c, ts = collections.Counter(), []
for k in range(n):
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True); ts.append(time.time() - t)
    c[(r.stdout + '|' + r.stderr).strip().replace('\n', ' ')[:80]] += 1
print('scene', i, ' mean %.2fs max %.2fs' % (sum(ts) / n, max(ts)))
for k, v in c.most_common():
    print(v, repr(k))
