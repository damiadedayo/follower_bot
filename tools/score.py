import math, re, subprocess, time

def poses():
    out = subprocess.run(
        ['ign', 'topic', '-e', '-t', '/world/follow_world/dynamic_pose/info', '--num', '1'],
        capture_output=True, text=True, timeout=30).stdout
    res, name, sec = {}, None, None
    for line in out.splitlines():
        s = line.strip()
        m = re.match(r'name: "(.*)"', s)
        if m:
            name, sec = m.group(1), None
            res.setdefault(name, {'position': {}, 'orientation': {}})
        elif s.startswith('position'):
            sec = 'position'
        elif s.startswith('orientation'):
            sec = 'orientation'
        elif s.startswith('}'):
            sec = None
        elif name and sec:
            m = re.match(r'([xyzw]): (\S+)', s)
            if m:
                res[name][sec][m.group(1)] = float(m.group(2))
    return res

def state():
    p = poses()
    f, b = p['follower'], p['ball']
    q = f['orientation']
    w = q.get('w', 0.0) if q else 1.0
    x, y, z = q.get('x', 0.0), q.get('y', 0.0), q.get('z', 0.0)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return (f['position'].get('x', 0.0), f['position'].get('y', 0.0), yaw,
            b['position'].get('x', 0.0), b['position'].get('y', 0.0))

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

prev, settled, t0 = None, False, time.time()
while time.time() - t0 < 90:
    s = state()
    if (prev and math.hypot(s[0] - prev[0], s[1] - prev[1]) < 0.003
            and abs(math.degrees(wrap(s[2] - prev[2]))) < 0.3):
        settled = True
        break
    prev = s
    time.sleep(2)

fx, fy, yaw, bx, by = s
cx, cy = fx + 0.21 * math.cos(yaw), fy + 0.21 * math.sin(yaw)
dx, dy = bx - cx, by - cy
print('settled:', settled)
print('robot x %.3f y %.3f yaw %.1f deg' % (fx, fy, math.degrees(yaw)))
print('ball  x %.3f y %.3f' % (bx, by))
print('camera-to-ball distance %.3f m   (target 0.737)' % math.hypot(dx, dy))
print('bearing error %.1f deg   (target 0)' % math.degrees(wrap(math.atan2(dy, dx) - yaw)))
