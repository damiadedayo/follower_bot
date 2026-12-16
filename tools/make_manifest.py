import csv, os, sys, hashlib
import numpy as np
d = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/dataset_v1')
F, R = 138.56, 0.15
rows = list(csv.DictReader(open(d + '/labels.csv')))
g = lambda k: np.array([float(r[k]) for r in rows])
sc, b, dist, vg, area, cx, pred = (g(k) for k in ['scene', 'bearing_deg', 'distance_m', 'vis_geo', 'hsv_area', 'hsv_cx', 'pred_cx'])
h = [hashlib.md5(open('%s/images/%06d.png' % (d, int(s)), 'rb').read()).hexdigest() for s in sc]
blank = area == 0
print('blank frames', blank.sum(), 'with vis_geo=1:', (blank & (vg > 0)).sum(), ' unique images: vis_geo=0 blank', len({h[i] for i in np.where(blank & (vg == 0))[0]}), ' vis_geo=1 blank', len({h[i] for i in np.where(blank & (vg > 0))[0]}))
rpx = F * R / np.sqrt(dist ** 2 - R ** 2)
m = (np.abs(b) < 25) & (area > 50)
tc = lambda s: m & ((pred - s * rpx < 0) | (pred + s * rpx > 160))
print('truly clipped (edge beyond image): n=%d  mean|resid| %.2f  (loose rule n=%d)' % (tc(1.0).sum(), np.abs(cx - pred)[tc(1.0)].mean(), tc(1.3).sum()))
keep = (area >= 15) == (vg > 0)
vis = (area >= 15).astype(int)
idx = np.where(keep)[0]
perm = np.random.default_rng(0).permutation(len(idx))
n = len(idx); cut = (int(.7 * n), int(.85 * n))
split = np.empty(len(rows), dtype=object)
for j, p in enumerate(perm):
    split[idx[p]] = 'train' if j < cut[0] else ('val' if j < cut[1] else 'test')
with open(d + '/manifest.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['scene', 'path', 'split', 'visible', 'bearing_deg', 'distance_m'])
    for i in idx:
        w.writerow([int(sc[i]), 'images/%06d.png' % sc[i], split[i], vis[i], '%.4f' % b[i], '%.4f' % dist[i]])
print('dropped (geo/hsv disagree):', (~keep).sum(), ' kept', n)
for s in ('train', 'val', 'test'):
    mk = np.array([split[i] == s for i in range(len(rows))])
    print('%5s n=%d visible %.3f' % (s, mk.sum(), vis[mk].mean()))
tr = np.array([split[i] == 'train' for i in range(len(rows))]) & (vis > 0)
va = np.array([split[i] == 'val' for i in range(len(rows))]) & (vis > 0)
print('VAL visible frames n=%d' % va.sum())
print('mean predictor   bearing MAE %.2f deg   distance MAE %.3f m' % (np.abs(b[va] - b[tr].mean()).mean(), np.abs(dist[va] - dist[tr].mean()).mean()))
hb = np.degrees(np.arctan((79.5 - cx[va]) / F))
hd = np.sqrt((F * R) ** 2 / (area[va] / np.pi) + R ** 2)
print('HSV open-loop    bearing MAE %.2f deg   distance MAE %.3f m   (distance median abs err %.3f, clipped frames included)' % (np.abs(hb - b[va]).mean(), np.abs(hd - dist[va]).mean(), np.median(np.abs(hd - dist[va]))))
