import csv, os, sys, time
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.expanduser('~/ros2_ws/src/follower_bot'))
from follower_bot.nn_model import Net

D = os.path.expanduser('~/dataset_v1')
rows = list(csv.DictReader(open(D + '/manifest.csv')))
val = [i for i, r in enumerate(rows) if r['split'] == 'val']
pick = [i for i in val if rows[i]['visible'] == '1'][:3] + [i for i in val if rows[i]['visible'] == '0'][:2]
net = Net()
net.load_state_dict(torch.load(os.path.expanduser('~/ros2_ws/src/follower_bot/models/model.pt'), map_location='cpu'))
net.eval()
x = torch.tensor(np.stack([np.array(Image.open(D + '/' + rows[i]['path'])) for i in pick])).permute(0, 3, 1, 2).float().div(255)
with torch.no_grad():
    o = net(x)
print('scenes', [int(rows[i]['scene']) for i in pick])
print(np.round(o.numpy(), 5))
x1 = x[:1]
with torch.no_grad():
    for _ in range(10):
        net(x1)
    ts = []
    for _ in range(200):
        t = time.perf_counter(); net(x1); ts.append((time.perf_counter() - t) * 1000)
print('threads %d  single-frame latency ms  p50 %.1f  p95 %.1f' % (torch.get_num_threads(), np.percentile(ts, 50), np.percentile(ts, 95)))
