"""Export MobileIE to a TFLite model for the phone.

Input and output are float32 RGB in [0, 1], laid out NHWC (1, H, W, 3), which
is the layout Android camera/GPU code works with. The default size matches the
call's 640x480 capture.

Run with the converter environment (it has litert-torch):
  .venv-convert/bin/python -m llie.export_tflite
  .venv-convert/bin/python -m llie.export_tflite --height 480 --width 640 --weights lolv1
"""
import argparse
from pathlib import Path

import litert_torch
import numpy as np
import torch
import torch.nn as nn

from .models import MobileIE

OUT_DIR = Path(__file__).resolve().parent.parent / 'export'


def _scaled_conv(conv, scale):
    """Copy of `conv` whose output is multiplied by `scale`."""
    out = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding)
    with torch.no_grad():
        out.weight.copy_(conv.weight * scale)
        out.bias.copy_(conv.bias * scale)
    return out


class _FoldedSquare(nn.Module):
    """MobileIE's FSTS block, (w1*y)*(w2*y) + b, with w1*w2 folded into the
    conv that produces y: sign * y'^2 + b. Same math, fewer full-size ops."""

    def __init__(self, conv, w1, w2, bias):
        super().__init__()
        s = float(w1 * w2)
        self.sign = 1.0 if s >= 0 else -1.0
        self.conv = _scaled_conv(conv, abs(s) ** 0.5)
        self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

    def forward(self, x):
        y = self.conv(x)
        return self.sign * (y * y) + self.bias


class MobileIEFolded(nn.Module):
    """Inference-optimized MobileIE: same output as MobileIE minus the final
    clamp (the app clamps when converting to 8-bit pixels; the GPU delegate
    does not support the clamp op)."""

    def __init__(self, src, gl_friendly=False):
        super().__init__()
        self.gl_friendly = gl_friendly
        h, b = src.head, src.body
        self.conv5 = h.block1[0]
        self.prelu = h.block1[1]
        self.head = _FoldedSquare(h.block1[2], h.weight1, h.weight2, h.bias)
        self.body = _FoldedSquare(b.block1, b.weight1, b.weight2, b.bias)
        self.att = src.att
        self.att1 = src.att1
        self.tail = src.tail

    def forward(self, x):
        x0 = self.head(self.prelu(self.conv5(x)))
        x1 = self.body(x0)
        y = self.att(x1) * x1
        if self.gl_friendly:
            # Chain of element-wise maximums: same result as torch.max(dim=1),
            # and runs on the OpenGL GPU backend, but slower on CPU.
            ch = torch.split(y, 1, dim=1)
            m = ch[0]
            for c in ch[1:]:
                m = torch.maximum(m, c)
        else:
            m, _ = torch.max(y, dim=1, keepdim=True)
        return self.tail(self.att1(m) * y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--weights', default='lolv1', choices=['lolv1', 'lolv2_real'])
    ap.add_argument('--gl-friendly', action='store_true', help='avoid REDUCE_MAX (for the OpenGL GPU backend)')
    args = ap.parse_args()

    original = MobileIE.pretrained(args.weights).eval()
    folded = MobileIEFolded(original, args.gl_friendly).eval()

    # 1. Folding must not change the output.
    x = torch.rand(1, 3, args.height, args.width)
    with torch.no_grad():
        diff = (folded(x).clamp(0, 1) - original(x)).abs().max().item()
    print(f'folded vs original max abs diff: {diff:.2e}')

    # 2. Convert with NHWC input/output (Android's native layout) so the
    #    converter can drop layout transposes instead of adding them.
    nhwc = litert_torch.to_channel_last_io(folded, args=[0], outputs=[0])
    sample = torch.rand(1, args.height, args.width, 3)
    edge = litert_torch.convert(nhwc, (sample,))
    OUT_DIR.mkdir(exist_ok=True)
    suffix = '_gl' if args.gl_friendly else ''
    out = OUT_DIR / f'mobileie_{args.weights}_{args.width}x{args.height}{suffix}.tflite'
    edge.export(str(out))

    with torch.no_grad():
        ref = original(sample.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()
    got = edge(sample)
    got = np.clip(got.numpy() if hasattr(got, 'numpy') else np.asarray(got), 0, 1)
    print(f'wrote {out} ({out.stat().st_size / 1024:.1f} KB)')
    print(f'tflite vs original PyTorch max abs diff: {np.abs(got - ref).max():.2e}')


if __name__ == '__main__':
    main()
