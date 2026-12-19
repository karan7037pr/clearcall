"""Export QuickSRNet-S (2x upscaler) to TFLite for the phone.

Input  NHWC float32 RGB [0,1], (1, H, W, 3)
Output NHWC float32 RGB, (1, 2H, 2W, 3), not clamped (the app clamps).

Rewrites for the GPU delegate (same maths):
  Hardtanh(0,1)  -> relu(x) - relu(x - 1)   (the converter would emit RELU_0_TO_1)
  PixelShuffle   -> fixed TRANSPOSE_CONV    (instead of 6-D reshape/transpose)

Run: .venv-convert/bin/python -m sr.export_tflite --width 320 --height 240
"""
import argparse
from pathlib import Path

import litert_torch
import numpy as np
import torch
import torch.nn as nn

from sr import models as M

OUT_DIR = Path(__file__).resolve().parent.parent / 'export'


class Clamp01(nn.Module):
    def forward(self, x):
        return torch.relu(x) - torch.relu(x - 1.0)


class PixelShuffleConv(nn.Module):
    """PixelShuffle(r) as a transposed conv with one-hot weights (exact)."""

    def __init__(self, channels_out: int, r: int):
        super().__init__()
        cin = channels_out * r * r
        self.up = nn.ConvTranspose2d(cin, channels_out, kernel_size=r, stride=r, bias=False)
        w = torch.zeros(cin, channels_out, r, r)
        for c in range(channels_out):
            for i in range(r):
                for j in range(r):
                    w[c * r * r + i * r + j, c, i, j] = 1.0
        self.up.weight.data.copy_(w)
        self.up.weight.requires_grad_(False)

    def forward(self, x):
        return self.up(x)


def gpu_friendly(model: nn.Module) -> nn.Module:
    for name, child in model.named_children():
        if isinstance(child, nn.PixelShuffle):
            setattr(model, name, PixelShuffleConv(3, child.upscale_factor))
        elif isinstance(child, nn.Hardtanh):
            setattr(model, name, Clamp01() if name != 'clip_output' else nn.Identity())
        else:
            gpu_friendly(child)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='QuickSRNet-S', choices=list(M.SPECS))
    ap.add_argument('--width', type=int, default=320)
    ap.add_argument('--height', type=int, default=240)
    args = ap.parse_args()

    ref_model = M.load(args.model)
    model = gpu_friendly(M.load(args.model)).eval()

    x = torch.rand(1, 3, args.height, args.width)
    with torch.no_grad():
        print(f'rewritten vs original max diff: {(model(x).clamp(0, 1) - ref_model(x)).abs().max():.2e}')

    nhwc = litert_torch.to_channel_last_io(model, args=[0], outputs=[0])
    sample = torch.rand(1, args.height, args.width, 3)
    edge = litert_torch.convert(nhwc, (sample,))
    OUT_DIR.mkdir(exist_ok=True)
    tag = args.model.lower().replace('-', '_')
    out = OUT_DIR / f'{tag}_{args.width}x{args.height}.tflite'
    edge.export(str(out))

    with torch.no_grad():
        ref = ref_model(sample.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()
    got = edge(sample)
    got = np.clip(got.numpy() if hasattr(got, 'numpy') else np.asarray(got), 0, 1)
    print(f'wrote {out} ({out.stat().st_size / 1024:.1f} KB), output {got.shape}')
    print(f'tflite vs original PyTorch max abs diff: {np.abs(got - ref).max():.2e}')


if __name__ == '__main__':
    main()
