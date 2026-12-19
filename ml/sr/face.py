"""Face-only enhancement: detect faces, enhance just those crops, paste back.

    frame (small, compressed)
      -> YuNet face detector (MIT licence)          boxes
      -> smoothed, expanded square box per face     crop (native pixels)
      -> FaceSRNet: 2x upscale + remove compression  face crop x2
      -> rest of frame: plain bicubic 2x
      -> paste faces back with feathered edges
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
YUNET = ROOT / 'third_party' / 'yunet' / 'face_detection_yunet_2023mar.onnx'

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class FaceSRNet(nn.Module):
    """Small 2x face enhancer. Learns a correction on top of bicubic upscaling,
    so at the start of training it already behaves like a plain resize.

    Plain 3x3 convs + ReLU + pixel shuffle: the kind of graph phone GPUs and
    NPUs (int8) run fast. Input/output: RGB [0, 1], NCHW.
    """

    def __init__(self, channels: int = 32, layers: int = 8, scale: int = 2):
        super().__init__()
        self.scale = scale
        body = [nn.Conv2d(3, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(layers - 2):
            body += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True)]
        body += [nn.Conv2d(channels, 3 * scale * scale, 3, padding=1)]
        self.body = nn.Sequential(*body)
        self.shuffle = nn.PixelShuffle(scale)
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode='bicubic', align_corners=False)
        return base + self.shuffle(self.body(x))


def macs_per_input_pixel(m: FaceSRNet) -> int:
    return sum(c.in_channels * c.out_channels * 9 for c in m.body if isinstance(c, nn.Conv2d))


# ---------------------------------------------------------------------------
# Detection and box tracking
# ---------------------------------------------------------------------------


class FaceDetector:
    def __init__(self, score: float = 0.6):
        self.det = cv2.FaceDetectorYN.create(str(YUNET), '', (320, 240), score, 0.3, 5)

    def __call__(self, rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
        h, w = rgb.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if faces is None:
            return []
        return [tuple(float(v) for v in f[:4]) for f in faces]


@dataclass
class Track:
    cx: float
    cy: float
    size: float
    misses: int = 0


class FaceTracker:
    """Keeps a steady square box per face: smooths centre and size over frames
    (so the enhanced patch doesn't jitter) and keeps a face for a few frames if
    the detector misses it once."""

    def __init__(self, expand: float = 1.7, smooth: float = 0.35, max_faces: int = 2, keep: int = 5):
        self.expand, self.smooth, self.max_faces, self.keep = expand, smooth, max_faces, keep
        self.tracks: list[Track] = []

    def update(self, boxes):
        dets = sorted(boxes, key=lambda b: -b[2] * b[3])[: self.max_faces]
        dets = [(x + w / 2, y + h / 2, max(w, h) * self.expand) for x, y, w, h in dets]
        used = set()
        for t in self.tracks:
            best, bd = None, 1e9
            for i, (cx, cy, s) in enumerate(dets):
                d = np.hypot(cx - t.cx, cy - t.cy)
                if i not in used and d < bd and d < t.size * 0.6:
                    best, bd = i, d
            if best is None:
                t.misses += 1
                continue
            used.add(best)
            cx, cy, s = dets[best]
            a = self.smooth
            t.cx += a * (cx - t.cx)
            t.cy += a * (cy - t.cy)
            t.size += a * (s - t.size)
            t.misses = 0
        self.tracks = [t for t in self.tracks if t.misses <= self.keep]
        for i, (cx, cy, s) in enumerate(dets):
            if i not in used and len(self.tracks) < self.max_faces:
                self.tracks.append(Track(cx, cy, s))
        return self.tracks


def crop_box(t: Track, w: int, h: int, multiple: int = 4) -> tuple[int, int, int, int]:
    """Integer square box (x0, y0, size) clipped to the frame, size a multiple of 4."""
    s = int(round(t.size / multiple)) * multiple
    s = max(16, min(s, (min(w, h) // multiple) * multiple))
    x0 = int(round(t.cx - s / 2))
    y0 = int(round(t.cy - s / 2))
    x0 = min(max(0, x0), w - s)
    y0 = min(max(0, y0), h - s)
    return x0, y0, s, s


# ---------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------


def _feather(size: int, edge: float = 0.18) -> np.ndarray:
    """Soft square mask: 1 in the middle, fading to 0 at the borders."""
    r = np.minimum(np.arange(size), np.arange(size)[::-1]) / max(1.0, size * edge)
    m = np.clip(r, 0, 1)
    m = m * m * (3 - 2 * m)  # smoothstep
    return np.outer(m, m)[..., None].astype(np.float32)


class FaceEnhancer:
    def __init__(self, model: nn.Module | None, scale: int = 2):
        self.model, self.scale = model, scale
        self.detector = FaceDetector()
        self.tracker = FaceTracker()
        self.last_crops: list[tuple[int, int, int, int]] = []

    @torch.no_grad()
    def __call__(self, lr_rgb: np.ndarray) -> np.ndarray:
        """lr_rgb: uint8 HxWx3 (received frame). Returns uint8 (2H)x(2W)x3."""
        h, w = lr_rgb.shape[:2]
        s = self.scale
        x = torch.from_numpy(lr_rgb).permute(2, 0, 1)[None].float() / 255
        out = F.interpolate(x, scale_factor=s, mode='bicubic', align_corners=False).clamp(0, 1)
        out = out[0].permute(1, 2, 0).numpy().copy()
        tracks = self.tracker.update(self.detector(lr_rgb))
        self.last_crops = []
        if self.model is None:
            return (out * 255 + 0.5).astype(np.uint8)
        for t in tracks:
            x0, y0, cw, ch = crop_box(t, w, h)
            self.last_crops.append((x0, y0, cw, ch))
            patch = x[:, :, y0:y0 + ch, x0:x0 + cw]
            enh = self.model(patch).clamp(0, 1)[0].permute(1, 2, 0).numpy()
            m = _feather(cw * s)
            ys, xs = slice(y0 * s, (y0 + ch) * s), slice(x0 * s, (x0 + cw) * s)
            out[ys, xs] = m * enh + (1 - m) * out[ys, xs]
        return (out * 255 + 0.5).astype(np.uint8)
