import csv, math, os, sys
import numpy as np


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


path = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/runs/eval.csv')
by = {}
for r in csv.DictReader(open(path)):
    by.setdefault(r['follower'], {})[int(r['seed'])] = {k: float(v) for k, v in r.items() if k != 'follower'}
seeds = sorted(set(by['hsv']) & set(by['nn']))
print('paired seeds:', len(seeds), '| hsv rows', len(by['hsv']), '| nn rows', len(by['nn']))
col = lambda f, k: np.array([by[f][s][k] for s in seeds])
n = len(seeds)
for f in ('hsv', 'nn'):
    k, lk = int(col(f, 'success').sum()), int(col(f, 'loss').sum())
    lo, hi = wilson(k, n); llo, lhi = wilson(lk, n)
    print('%-3s success %d/%d Wilson [%.3f, %.3f] | loss %d/%d [%.3f, %.3f] | reset_ok %d/%d | max disp %.4f | rtf %.2f-%.2f'
          % (f, k, n, lo, hi, lk, n, llo, lhi, col(f, 'reset_ok').sum(), n, col(f, 'disp').max(), col(f, 'rtf').min(), col(f, 'rtf').max()))
    print('    final_d %.4f +- %.4f | final_b %+.3f | track %.3f +- %.3f | settle median %.1f max %.1f | rows %d-%d'
          % (col(f, 'final_d').mean(), col(f, 'final_d').std(ddof=1), col(f, 'final_b').mean(),
             col(f, 'track_deg').mean(), col(f, 'track_deg').std(ddof=1),
             np.nanmedian(col(f, 't_settle')), np.nanmax(col(f, 't_settle')), col(f, 'rows').min(), col(f, 'rows').max()))
rng = np.random.default_rng(0)
print('\npaired NN - HSV on the same seeds, bootstrap 95% CI over seeds:')
for k, nm in (('final_d', 'final distance (m)'), ('track_deg', 'tracking error (deg)'),
              ('t_settle', 'settle time (s)'), ('final_b', 'final bearing (deg)')):
    d = col('nn', k) - col('hsv', k)
    bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print('%-22s mean %+.4f  CI [%+.4f, %+.4f]  excludes 0: %-5s | NN lower in %d/%d seeds'
          % (nm, d.mean(), lo, hi, bool(lo > 0 or hi < 0), (d < 0).sum(), len(d)))
sh, sn = col('hsv', 'success'), col('nn', 'success')
print('seeds where only HSV succeeded: %d | only NN: %d' % (((sh == 1) & (sn == 0)).sum(), ((sh == 0) & (sn == 1)).sum()))
d0 = col('hsv', 'd0')
e = np.percentile(d0, [0, 33.3, 66.7, 100])
print('\ntracking error by start distance (terciles of the 30 starts):')
for i in range(3):
    m = (d0 >= e[i]) & ((d0 <= e[i + 1]) if i == 2 else (d0 < e[i + 1]))
    print('d0 %.2f-%.2f n=%2d | HSV %.3f  NN %.3f' % (e[i], e[i + 1], m.sum(), col('hsv', 'track_deg')[m].mean(), col('nn', 'track_deg')[m].mean()))
