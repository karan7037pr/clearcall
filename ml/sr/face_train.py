"""Train FaceSRNet on face crops from results/sr/facedata (training clips only).

Patches are cut around the faces (with random jitter in position and size) so
the model specialises in faces; 15% are random patches so it doesn't break on
background. Loss: L1 + edge (gradient) L1, which rewards sharp edges.
Run: .venv/bin/python -m sr.face_train [steps]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sr.face import FaceSRNet

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'results' / 'sr' / 'facedata'
OUT = ROOT / 'export' / 'facesr.pt'
P = 48  # LR patch size (HR = 96)


def grad(x):
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def main(steps=4000, batch=24, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    lr = np.load(DATA / 'lr.npy')
    hr = np.load(DATA / 'hr.npy')
    meta = json.loads((DATA / 'boxes.json').read_text())
    hr_index, boxes = meta['hr_index'], meta['boxes']
    faces = [(i, b) for i, hi in enumerate(hr_index) for b in boxes[hi]]
    print(f'{len(lr)} frames, {len(faces)} face samples', flush=True)

    def sample():
        if rng.random() < 0.15:
            i = int(rng.integers(len(lr)))
            x0, y0 = int(rng.integers(0, 320 - P)), int(rng.integers(0, 240 - P))
        else:
            i, (bx, by, bw, bh) = faces[int(rng.integers(len(faces)))]
            cx = bx + bw / 2 + rng.normal(0, bw * 0.25)
            cy = by + bh / 2 + rng.normal(0, bh * 0.25)
            x0 = int(np.clip(round(cx - P / 2), 0, 320 - P))
            y0 = int(np.clip(round(cy - P / 2), 0, 240 - P))
        a = lr[i, y0:y0 + P, x0:x0 + P]
        b = hr[hr_index[i], y0 * 2:(y0 + P) * 2, x0 * 2:(x0 + P) * 2]
        if rng.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        return a, b

    model = FaceSRNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-5)
    t0, run = time.time(), 0.0
    for step in range(1, steps + 1):
        pairs = [sample() for _ in range(batch)]
        x = torch.from_numpy(np.stack([p[0] for p in pairs])).permute(0, 3, 1, 2).float() / 255
        y = torch.from_numpy(np.stack([p[1] for p in pairs])).permute(0, 3, 1, 2).float() / 255
        out = model(x)
        gx, gy = grad(out)
        tx, ty = grad(y)
        loss = F.l1_loss(out, y) + 0.5 * (F.l1_loss(gx, tx) + F.l1_loss(gy, ty))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if step % 200 == 0:
            el = time.time() - t0
            print(f'step {step}/{steps} loss {run / 200:.4f}  {el / step:.2f} s/step, '
                  f'~{el / step * (steps - step) / 60:.0f} min left', flush=True)
            run = 0.0
            OUT.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), OUT)
    torch.save(model.state_dict(), OUT)
    print('saved', OUT, flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4000)
