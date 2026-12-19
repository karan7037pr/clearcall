"""Face-only enhancement vs whole-frame upscaling vs plain resize, on the TEST
clips (results/sr/data; never used for training).

Scores are measured on the face area (boxes found on the clean frame) and on
the whole frame. Writes results/sr/face/{summary.json, *_face.jpg}.
Run: .venv/bin/python -m sr.face_compare [checkpoint.pt]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

from sr import models as M
from sr.face import FaceDetector, FaceEnhancer, FaceSRNet

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'results' / 'sr' / 'data'
OUT = ROOT / 'results' / 'sr' / 'face'
CLIPS = ['Johnny', 'KristenAndSara', 'FourPeople']
CODECS = ['vp8_240', 'h264_240']


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / max(mse, 1e-10))


def rgb(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def load_face_model(path):
    """Loads either a plain state_dict (CPU run) or a Colab checkpoint
    {'channels', 'layers', 'state_dict'}."""
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if 'state_dict' in ck:
        m = FaceSRNet(ck['channels'], ck['layers'])
        m.load_state_dict(ck['state_dict'])
    else:
        m = FaceSRNet()
        m.load_state_dict(ck)
    return m.eval()


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    face_model = load_face_model(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'export' / 'facesr.pt')
    whole = M.load('QuickSRNet-S')
    det = FaceDetector(score=0.7)
    methods = ['Plain resize', 'Whole frame AI (QuickSRNet-S)', 'Face-only AI (ours)']
    res = {}
    for clip in CLIPS:
        for codec in CODECS:
            fe = FaceEnhancer(face_model)
            sc = {m: {'face': [], 'frame': [], 'face_ssim': []} for m in methods}
            frames = sorted((DATA / clip / 'gt').glob('*.png'))
            show = None
            for f in frames:
                gt = rgb(f)
                lr = rgb(DATA / clip / codec / f.name)
                x = torch.from_numpy(lr).permute(2, 0, 1)[None].float() / 255
                outs = {
                    'Plain resize': (M.bicubic(x)[0].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8),
                    'Whole frame AI (QuickSRNet-S)':
                        (whole(x).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8),
                    'Face-only AI (ours)': fe(lr),
                }
                faces = det(cv2.resize(gt, (320, 240), interpolation=cv2.INTER_AREA))
                for m, o in outs.items():
                    sc[m]['frame'].append(psnr(o, gt))
                    for bx, by, bw, bh in faces:
                        x0, y0 = max(0, int(bx * 2)), max(0, int(by * 2))
                        x1, y1 = int((bx + bw) * 2), int((by + bh) * 2)
                        sc[m]['face'].append(psnr(o[y0:y1, x0:x1], gt[y0:y1, x0:x1]))
                        sc[m]['face_ssim'].append(ssim(o[y0:y1, x0:x1], gt[y0:y1, x0:x1], channel_axis=2,
                                                       data_range=255))
                if f.name == '030.png' and faces:
                    bx, by, bw, bh = max(faces, key=lambda b: b[2] * b[3])
                    cx, cy, s = (bx + bw / 2) * 2, (by + bh / 2) * 2, max(bw, bh) * 2 * 1.5
                    x0 = int(np.clip(cx - s / 2, 0, 640 - s))
                    y0 = int(np.clip(cy - s / 2, 0, 480 - s))
                    s = int(s)
                    tiles = []
                    for label, im in [('Received (weak network)',
                                       cv2.resize(lr, (640, 480), interpolation=cv2.INTER_NEAREST)),
                                      *outs.items(), ('Original', gt)]:
                        t = cv2.resize(im[y0:y0 + s, x0:x0 + s], (300, 300), interpolation=cv2.INTER_CUBIC)
                        t = cv2.cvtColor(t, cv2.COLOR_RGB2BGR)
                        bar = np.zeros((26, 300, 3), np.uint8)
                        cv2.putText(bar, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                                    cv2.LINE_AA)
                        tiles.append(np.vstack([bar, t]))
                    show = np.hstack(tiles)
            if show is not None:
                cv2.imwrite(str(OUT / f'{clip}_{codec}_face.jpg'), show, [cv2.IMWRITE_JPEG_QUALITY, 92])
            res[f'{clip}/{codec}'] = {m: {k: float(np.mean(v)) if v else None for k, v in d.items()}
                                      for m, d in sc.items()}
            line = ' | '.join(f'{m.split(" (")[0]}: face {res[f"{clip}/{codec}"][m]["face"]:.2f} dB'
                              for m in methods)
            print(f'{clip:15s} {codec:9s} {line}', flush=True)
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1))
    for m in methods:
        f = np.mean([r[m]['face'] for r in res.values()])
        s = np.mean([r[m]['face_ssim'] for r in res.values()])
        w = np.mean([r[m]['frame'] for r in res.values()])
        print(f'AVERAGE {m:32s} face {f:.2f} dB  face SSIM {s:.4f}  whole frame {w:.2f} dB')


if __name__ == '__main__':
    main()
