import csv, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/ros2_ws/src/follower_bot'))
from follower_bot.nn_follower import to_detection

D = os.path.expanduser('~/dataset_v1')
F, R = 138.56, 0.15
lab = {int(r['scene']): r for r in csv.DictReader(open(D + '/labels.csv'))}
dcx, ratio = [], []
for r in csv.DictReader(open(D + '/manifest.csv')):
    if r['visible'] != '1':
        continue
    b, d = float(r['bearing_deg']), float(r['distance_m'])
    L = lab[int(r['scene'])]
    a, cx = float(L['hsv_area']), float(L['hsv_cx'])
    if not (abs(b) < 25 and a > 50):
        continue
    rpx = F * R / math.sqrt(d * d - R * R)
    pc = 79.5 - F * math.tan(math.radians(b))
    if pc - rpx < 0 or pc + rpx > 160:
        continue
    det = to_detection(1.0, b / 30, d / 4)   # ground truth in, no network involved
    dcx.append(abs(det[0] - cx))
    ratio.append(a / det[2])
dcx, ratio = np.array(dcx), np.array(ratio)
print('unclipped n', len(dcx))
print('cx |diff| px   median %.3f  p99 %.3f  max %.2f' % (np.median(dcx), np.percentile(dcx, 99), dcx.max()))
print('area ratio (HSV measured / converted)  median %.3f  p5 %.3f  p95 %.3f'
      % (np.median(ratio), np.percentile(ratio, 5), np.percentile(ratio, 95)))
