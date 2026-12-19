"""Build face training pairs from ANY videos (phone recordings, CC-BY talking
heads, ...). Used locally and in the Colab notebook.

For each video:
  1. read up to `seconds` of it at 15 fps, centre-crop to 4:3 and scale to
     640x480 (480x640 for portrait videos): the clean "original" the sender's
     camera saw
  2. shrink to 320x240 and send it through a real codec like a weak call:
     random VP8 / H.264, random bitrate 80-350 kbps, sometimes with sensor
     noise added first (dark rooms) -- twice, with different settings
  3. find faces on the clean frames (YuNet) and cut matching crops:
     LR 96x96 from the received video, HR 192x192 from the original
     (+ ~15% random background crops so the model doesn't break off-face)

Writes {out}/{video_name}_lr.npy and _hr.npy (uint8). Training reads them
with mmap, so the dataset can be bigger than RAM.

Run: python -m sr.face_dataset OUT_DIR VIDEO [VIDEO ...] [--seconds 30]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

from sr.face import FaceDetector

W, H = 640, 480
LR_CROP = 96  # LR crop size; HR crop is 2x


def ffmpeg_exe() -> str:
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


FF = None


def _ff():
    global FF
    if FF is None:
        FF = ffmpeg_exe()
    return FF


def is_portrait(path) -> bool:
    """Orientation as displayed (ffmpeg applies the phone's rotation flag)."""
    import cv2
    png = subprocess.run([_ff(), '-hide_banner', '-loglevel', 'error', '-i', str(path), '-frames:v', '1',
                          '-f', 'image2pipe', '-vcodec', 'png', '-'], check=True, capture_output=True).stdout
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    return img.shape[0] > img.shape[1]


def read_frames(path, seconds=30.0, fps=15, start=0.0, w=W, h=H) -> np.ndarray:
    """Clean frames, uint8 (N, h, w, 3). Portrait videos come out with w and h
    swapped (480 wide, 640 tall), like a phone call held upright."""
    if is_portrait(path):
        w, h = h, w
    vf = (f'fps={fps},crop=\'min(iw\\,ih*{w}/{h})\':\'min(ih\\,iw*{h}/{w})\','
          f'scale={w}:{h}:flags=area,format=rgb24')
    cmd = [_ff(), '-hide_banner', '-loglevel', 'error']
    if start > 0:
        cmd += ['-ss', str(start)]
    cmd += ['-i', str(path), '-t', str(seconds), '-vf', vf, '-f', 'rawvideo', '-']
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).copy()


def downscale(frames: np.ndarray) -> np.ndarray:
    import cv2
    h, w = frames.shape[1] // 2, frames.shape[2] // 2
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames])


def codec_args(codec: str, kbps: int):
    br = f'{kbps}k'
    if codec == 'vp8':
        return ['-c:v', 'libvpx', '-deadline', 'realtime', '-cpu-used', '8', '-lag-in-frames', '0',
                '-error-resilient', '1', '-auto-alt-ref', '0', '-g', '9999',
                '-b:v', br, '-minrate', br, '-maxrate', br, '-bufsize', br, '-f', 'webm']
    return ['-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-profile:v', 'baseline',
            '-g', '9999', '-b:v', br, '-maxrate', br, '-bufsize', br, '-x264-params', 'nal-hrd=cbr',
            '-f', 'h264']


def send_like_call(small: np.ndarray, codec: str, kbps: int, fps=15) -> np.ndarray:
    """Encode + decode like a WebRTC call. Returns decoded frames (same shape)."""
    n, h, w, _ = small.shape
    enc = subprocess.run([_ff(), '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-pix_fmt', 'yuv420p',
                          *codec_args(codec, kbps), '-'],
                         input=small.tobytes(), check=True, capture_output=True).stdout
    dec = subprocess.run([_ff(), '-hide_banner', '-loglevel', 'error', '-f', 'webm' if codec == 'vp8' else 'h264',
                          '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         input=enc, check=True, capture_output=True).stdout
    out = np.frombuffer(dec, np.uint8).reshape(-1, h, w, 3)
    if len(out) < n:  # pad if the decoder dropped trailing frames
        out = np.concatenate([out, np.repeat(out[-1:], n - len(out), 0)])
    return out[:n]


def _crop(img, cx, cy, size):
    h, w = img.shape[:2]
    x0 = int(np.clip(round(cx - size / 2), 0, w - size))
    y0 = int(np.clip(round(cy - size / 2), 0, h - size))
    return x0, y0


def build_one(path, out_dir, det: FaceDetector, rng, seconds=30.0, start=0.0, rounds=2,
              crop_every=2, bg_prob=0.15, name=None) -> int:
    name = name or Path(path).stem
    clean = read_frames(path, seconds, start=start)
    if len(clean) < 8:
        return 0
    small = downscale(clean)
    faces = [det(f) for f in small]
    lrs, hrs = [], []
    for _ in range(rounds):
        codec = 'vp8' if rng.random() < 0.5 else 'h264'
        kbps = int(np.exp(rng.uniform(np.log(80), np.log(350))))
        src = small
        if rng.random() < 0.3:  # dim-room sensor noise before encoding
            sigma = rng.uniform(2, 7)
            src = np.clip(small + rng.normal(0, sigma, small.shape), 0, 255).astype(np.uint8)
        recv = send_like_call(src, codec, kbps)
        for i in range(0, len(small), crop_every):
            boxes = sorted(faces[i], key=lambda b: -b[2] * b[3])[:2]
            centres = [(x + bw / 2, y + bh / 2) for x, y, bw, bh in boxes]
            if rng.random() < bg_prob:
                centres.append((rng.uniform(0, small.shape[2]), rng.uniform(0, small.shape[1])))
            for cx, cy in centres:
                x0, y0 = _crop(recv[i], cx, cy, LR_CROP)
                lrs.append(recv[i, y0:y0 + LR_CROP, x0:x0 + LR_CROP])
                hrs.append(clean[i, y0 * 2:(y0 + LR_CROP) * 2, x0 * 2:(x0 + LR_CROP) * 2])
    if not lrs:
        return 0
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f'{name}_lr.npy', np.stack(lrs))
    np.save(out_dir / f'{name}_hr.npy', np.stack(hrs))
    return len(lrs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('videos', nargs='+')
    ap.add_argument('--seconds', type=float, default=30)
    ap.add_argument('--start', type=float, default=0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    det = FaceDetector(score=0.7)
    rng = np.random.default_rng(a.seed)
    total = 0
    for v in a.videos:
        name = Path(v).name.split('.')[0]
        if (Path(a.out) / f'{name}_lr.npy').exists():
            print('skip (done)', name)
            continue
        try:
            n = build_one(v, a.out, det, rng, a.seconds, a.start, name=name)
        except subprocess.CalledProcessError as e:
            print('failed', v, e.stderr[-300:] if e.stderr else e)
            continue
        total += n
        print(f'{name}: {n} crops (total {total})', flush=True)


if __name__ == '__main__':
    main()
