import csv, sys, os
import numpy as np
rows = list(csv.DictReader(open(os.path.expanduser(sys.argv[1]) + '/labels.csv')))
f = lambda k: np.array([float(r[k]) for r in rows])
F, R = 138.56, 0.15
b, d, vis, area, cx, pred, wall = (f(k) for k in ['bearing_deg', 'distance_m', 'vis_geo', 'hsv_area', 'hsv_cx', 'pred_cx', 'wall_s'])
print('scenes', len(rows))
print('vis_geo fraction %.3f' % vis.mean())
print('geo/hsv visibility agreement %.3f' % ((area >= 15) == (vis > 0)).mean())
print('geo visible but area<15: %d' % ((vis > 0) & (area < 15)).sum())
rpx = F * R / np.sqrt(d ** 2 - R ** 2)
m = (np.abs(b) < 25) & (area > 50)
clip = m & ((pred - 1.3 * rpx < 0) | (pred + 1.3 * rpx > 160))
u = m & ~clip
corr = 79.5 - F * np.tan(np.radians(b)) * d ** 2 / (d ** 2 - R ** 2)
raw, fix = cx - pred, cx - corr
q = lambda x: (np.median(np.abs(x)), np.percentile(np.abs(x), 99))
print('frames m=%d  clipped=%d  unclipped=%d' % (m.sum(), clip.sum(), u.sum()))
print('unclipped RAW  resid median %.2f  p99 %.2f px' % q(raw[u]))
print('unclipped CORR resid median %.2f  p99 %.2f px' % q(fix[u]))
if clip.sum():
    print('clipped  RAW  resid median %.2f  p99 %.2f px' % q(raw[clip]))
pa = np.pi * rpx ** 2 / np.cos(np.radians(b)) ** 3
print('unclipped area/pred median %.3f' % np.median(area[u] / pa[u]))
print('distance min/max %.2f %.2f' % (d.min(), d.max()))
h = np.histogram(b[np.abs(b) < 30], bins=12, range=(-30, 30))[0]
print('bearing hist 5deg, |b|<30:', h, ' min bin %.2f%%' % (100 * h.min() / h.sum()))
print('wall s/scene mean %.2f  max %.2f' % (wall.mean(), wall.max()))
