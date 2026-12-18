import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self, grid=(3, 4)):
        super().__init__()
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, 120), torch.linspace(-1, 1, 160), indexing='ij')
        self.register_buffer('coords', torch.stack([xs, ys])[None])

        def blk(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blk(5, 16), *blk(16, 32), *blk(32, 64), *blk(64, 64), nn.AdaptiveAvgPool2d(grid))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * grid[0] * grid[1], 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, x):
        x = torch.cat([x, self.coords.expand(len(x), -1, -1, -1)], 1)
        return self.head(self.features(x))
