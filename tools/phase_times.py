import os, sys
import numpy as np

D = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/runs')
T = np.arange(0.5, 8.01, 0.5)
res = {}
for f in ('hsv', 'nn'):
    dd, tin, tb = [], [], []
    for s in range(30):
        r = np.loadtxt('%s/eval_steps_%s_%d.csv' % (D, f, s), delimiter=',', skiprows=1)
        t, d, b = r[:, 0], r[:, 6], r[:, 7]
        dd.append(np.interp(T, t, d))
        tin.append(t[np.argmax(d <= 0.85)] if (d <= 0.85).any() else np.nan)
        tb.append(t[np.argmax(np.abs(b) <= 3.0)] if (np.abs(b) <= 3.0).any() else np.nan)
    res[f] = (np.array(dd), np.array(tin), np.array(tb))
h, n = res['hsv'], res['nn']
print('first time dist <= 0.85 m : HSV %.2f  NN %.2f  paired diff %+.3f s  (NN earlier in %d/30)'
      % (np.nanmean(h[1]), np.nanmean(n[1]), np.nanmean(n[1] - h[1]), (n[1] < h[1]).sum()))
print('first time |bearing| <= 3 : HSV %.2f  NN %.2f  paired diff %+.3f s'
      % (np.nanmean(h[2]), np.nanmean(n[2]), np.nanmean(n[2] - h[2])))
print('\n  t(s)  HSV dist  NN dist   NN-HSV   (mean over 30 seeds)')
for i, t in enumerate(T):
    a, b = h[0][:, i].mean(), n[0][:, i].mean()
    print('  %4.1f   %.3f    %.3f   %+.3f' % (t, a, b, b - a))
