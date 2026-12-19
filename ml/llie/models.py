"""Low-light enhancement models we compare, in inference-only form.

The network definitions are trimmed copies of the official code (training
parts removed) so we can load the published weights without importing each
repo's training dependencies. Weights are loaded with weights_only=True.

  MobileIE  https://github.com/AVC2-UESTC/MobileIE   Apache-2.0  (ICCV 2025)
  LiteIE    https://github.com/mubaisam/LiteIE       Apache-2.0
  SCI       https://github.com/vis-opt-group/SCI     MIT         (CVPR 2022)

Every model takes an RGB tensor in [0, 1], shape (1, 3, H, W), and returns
the enhanced RGB tensor in [0, 1].
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

THIRD_PARTY = Path(__file__).resolve().parent.parent / 'third_party'


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


# --------------------------------------------------------------------------
# MobileIE: the re-parameterized ("slim") inference network, 12 channels.
# --------------------------------------------------------------------------
class _FSTS(nn.Module):
    def __init__(self, block1, channels):
        super().__init__()
        self.block1 = block1
        self.weight1 = nn.Parameter(torch.zeros(1))
        self.weight2 = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros((1, channels, 1, 1)))

    def forward(self, x):
        x1 = self.block1(x)
        return (self.weight1 * x1) * (self.weight2 * x1) + self.bias


class MobileIE(nn.Module):
    def __init__(self, channels=12):
        super().__init__()
        self.head = _FSTS(
            nn.Sequential(
                nn.Conv2d(3, channels, 5, 1, 2),
                nn.PReLU(channels),
                nn.Conv2d(channels, channels, 3, 1, 1),
            ),
            channels,
        )
        self.body = _FSTS(nn.Conv2d(channels, channels, 3, 1, 1), channels)
        self.att = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.Sigmoid())
        self.att1 = nn.Sequential(nn.Conv2d(1, channels, 1, 1), nn.Sigmoid())
        self.tail = nn.Conv2d(channels, 3, 3, 1, 1)

    def forward(self, x):
        x0 = self.head(x)
        x1 = self.body(x0)
        x2 = self.att(x1)
        max_out, _ = torch.max(x2 * x1, dim=1, keepdim=True)
        x3 = self.att1(max_out)
        x4 = torch.mul(x3, x2) * x1
        return self.tail(x4).clamp(0, 1)

    @classmethod
    def pretrained(cls, name='lolv1'):
        net = cls()
        net.load_state_dict(_load(THIRD_PARTY / 'MobileIE' / 'pretrain' / f'{name}_best_slim.pkl'))
        return net.eval()


# --------------------------------------------------------------------------
# LiteIE: 58 parameters. Predicts per-pixel curves, then applies the curve
# a number of times that depends on how dark the image is.
# --------------------------------------------------------------------------
_LITEIE_COEFFS = [10.6301, -49.3563, 193.9553, -507.2211, 582.7439]


class LiteIE(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.LeakyReLU(0.01)
        self.shared_conv = nn.Sequential(
            nn.Conv2d(3, 1, 3, padding=1, bias=True),
            nn.Conv2d(1, 3, 3, padding=1, bias=True),
        )

    @staticmethod
    def iterations(mean_brightness):
        v = mean_brightness
        if v < 0.1:
            return 8
        c = _LITEIE_COEFFS
        n = c[0] + c[1] * v + c[2] * v**2 + c[3] * v**3 + c[4] * v**4
        return int(np.clip(np.round(n), 1, 15))

    def forward(self, x):
        x1 = self.relu(self.shared_conv(x))
        x2 = self.relu(self.shared_conv(x1))
        curves = torch.tanh(self.shared_conv(x2))
        for _ in range(self.iterations(x.mean().item())):
            x = x + curves * (x * x - x)
        return x.clamp(0, 1)

    @classmethod
    def pretrained(cls):
        net = cls()
        net.load_state_dict(_load(THIRD_PARTY / 'LiteIE' / 'snapshots' / 'epoth_199.pth'))
        return net.eval()


# --------------------------------------------------------------------------
# SCI: at test time only the small illumination-estimation network runs;
# the enhanced image is input / illumination (Retinex).
# --------------------------------------------------------------------------
class _SCIEnhance(nn.Module):
    def __init__(self, layers=1, channels=3):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3, channels, 3, 1, 1), nn.ReLU())
        self.conv = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1), nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.ModuleList([self.conv for _ in range(layers)])
        self.out_conv = nn.Sequential(nn.Conv2d(channels, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, x):
        fea = self.in_conv(x)
        for conv in self.blocks:
            fea = fea + conv(fea)
        illu = self.out_conv(fea) + x
        return torch.clamp(illu, 0.0001, 1)


class SCI(nn.Module):
    def __init__(self):
        super().__init__()
        self.enhance = _SCIEnhance()

    def forward(self, x):
        return torch.clamp(x / self.enhance(x), 0, 1)

    @classmethod
    def pretrained(cls, name='medium'):
        net = cls()
        weights = {k: v for k, v in _load(THIRD_PARTY / 'SCI' / 'CVPR' / 'weights' / f'{name}.pt').items()
                   if k.startswith('enhance.')}
        net.load_state_dict(weights)
        return net.eval()


def count_params(net):
    # SCI shares one conv block across "blocks", so count unique tensors.
    return sum(p.numel() for p in {id(p): p for p in net.parameters()}.values())
