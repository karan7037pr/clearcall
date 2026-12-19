"""Training data for the face enhancer, from the training clips only
(third_party/clips_train; the test clips in third_party/clips are never used).

For each clip: 640x480 reference frames at 15 fps (two frame phases), each
sequence sent at 320x240 like a weak call (VP8 / H.264 at 100 and 200 kbps),
decoded, plus face boxes found on the clean reference.

Writes results/sr/facedata/{lr.npy, hr.npy, boxes.json}.
Run: .venv/bin/python -m sr.face_data
"""
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from sr.face import FaceDetector

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / 'third_party' / 'clips_train'
OUT = ROOT / 'results' / 'sr' / 'facedata'
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def codec_opts(codec, br):
    if codec == 'vp8':
        return ['-c:v', 'libvpx', '-deadline', 'realtime', '-cpu-used', '8', '-lag-in-frames', '0',
                '-error-resilient', '1', '-auto-alt-ref', '0', '-g', '9999',
                '-b:v', br, '-minrate', br, '-maxrate', br, '-bufsize', br]
    return ['-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-profile:v', 'baseline',
            '-g', '9999', '-b:v', br, '-maxrate', br, '-bufsize', br, '-x264-params', 'nal-hrd=cbr']


def ff(*args):
    subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', *args], check=True)


def read_dir(d):
    return [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in sorted(Path(d).glob('*.png'))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    det = FaceDetector(score=0.7)
    lr_all, hr_index, hr_all, boxes_all = [], [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for src in sorted(CLIPS.glob('*.y4m.part')):
            name = src.name.split('.')[0]
            for phase in (0, 2):
                gt_dir = tmp / f'{name}_{phase}_gt'
                gt_dir.mkdir()
                # 60 fps -> every 4th frame starting at `phase` = 15 fps
                ff('-f', 'yuv4mpegpipe', '-i', str(src),
                   '-vf', f"select='eq(mod(n\\,4)\\,{phase})',crop=960:720,scale=640:480:flags=area",
                   '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24', str(gt_dir / '%03d.png'))
                gts = read_dir(gt_dir)
                base = len(hr_all)
                hr_all += gts
                # faces on the clean frame, in 320x240 coordinates
                for g in gts:
                    small = cv2.resize(g, (320, 240), interpolation=cv2.INTER_AREA)
                    boxes_all.append(det(small))
                for codec in ('vp8', 'h264'):
                    for br in ('100k', '200k'):
                        video = tmp / f'v.{"webm" if codec == "vp8" else "mp4"}'
                        ff('-framerate', '15', '-i', str(gt_dir / '%03d.png'), '-vf', 'scale=320:240:flags=area',
                           '-pix_fmt', 'yuv420p', *codec_opts(codec, br), str(video))
                        dec = tmp / 'dec'
                        dec.mkdir(exist_ok=True)
                        for p in dec.glob('*.png'):
                            p.unlink()
                        ff('-i', str(video), '-pix_fmt', 'rgb24', str(dec / '%03d.png'))
                        lrs = read_dir(dec)
                        n = min(len(lrs), len(gts))
                        lr_all += lrs[:n]
                        hr_index += list(range(base, base + n))
                        print(f'{name} phase {phase} {codec} {br}: {n} frames, '
                              f'{sum(len(b) for b in boxes_all[base:base + n])} faces')
    np.save(OUT / 'lr.npy', np.stack(lr_all))
    np.save(OUT / 'hr.npy', np.stack(hr_all))
    (OUT / 'boxes.json').write_text(json.dumps({'hr_index': hr_index, 'boxes': boxes_all}))
    print('lr', np.stack(lr_all).shape, 'hr', np.stack(hr_all).shape)


if __name__ == '__main__':
    main()
