"""Train the face enhancer on a GPU (Colab) from sr.face_dataset output.

Loss, in three parts:
  * L1 to the original           -> stay faithful (don't change the person)
  * perceptual (VGG16 features)  -> textures and edges look right, not blurry
  * GAN (small patch critic)     -> crisp, realistic detail; switched on only
                                    after `gan_start` of training, low weight
Validation uses whole videos held out from training (split by video).

Saves to OUT:  best_psnr.pt (most faithful), pre_gan.pt, last.pt,
               samples_XXXXX.jpg (received | plain resize | ours | original),
               log.csv
Each .pt holds {'channels', 'layers', 'state_dict'} for FaceSRNet.

Run: python -m sr.face_train_gpu DATA_DIR OUT_DIR [--steps 40000]
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sr.face import FaceSRNet

P = 64  # LR training patch (HR 128), cut from the 96x96 crops


# ---------------------------------------------------------------- data
def list_videos(data_dir):
    return sorted(p.name[:-7] for p in Path(data_dir).glob('*_lr.npy'))


def is_val(name, frac):
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 1000 < frac * 1000


class Crops:
    def __init__(self, data_dir, names):
        self.lr = [np.load(Path(data_dir) / f'{n}_lr.npy', mmap_mode='r') for n in names]
        self.hr = [np.load(Path(data_dir) / f'{n}_hr.npy', mmap_mode='r') for n in names]
        sizes = np.array([len(a) for a in self.lr], np.float64)
        self.p = sizes / sizes.sum()
        self.total = int(sizes.sum())

    def batch(self, rng, n):
        xs, ys = [], []
        for v in rng.choice(len(self.lr), n, p=self.p):
            i = rng.integers(len(self.lr[v]))
            ox, oy = rng.integers(0, 96 - P + 1, 2)
            x = self.lr[v][i, oy:oy + P, ox:ox + P]
            y = self.hr[v][i, oy * 2:(oy + P) * 2, ox * 2:(ox + P) * 2]
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            xs.append(x)
            ys.append(y)
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a))).permute(0, 3, 1, 2).float() / 255
        return to_t(xs), to_t(ys)

    def fixed(self, n, seed=123):
        """Deterministic centre crops for validation."""
        rng = np.random.default_rng(seed)
        o = (96 - P) // 2
        xs, ys = [], []
        for _ in range(n):
            v = rng.choice(len(self.lr), p=self.p)
            i = rng.integers(len(self.lr[v]))
            xs.append(self.lr[v][i, o:o + P, o:o + P])
            ys.append(self.hr[v][i, o * 2:(o + P) * 2, o * 2:(o + P) * 2])
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a))).permute(0, 3, 1, 2).float() / 255
        return to_t(xs), to_t(ys)


# ---------------------------------------------------------------- losses
class VGGLoss(nn.Module):
    """L1 between VGG16 features (relu1_2, relu2_2, relu3_3)."""

    def __init__(self):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        f = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in f.parameters():
            p.requires_grad_(False)
        self.f = f
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, a, b):
        a, b = (a - self.mean) / self.std, (b - self.mean) / self.std
        loss = 0.0
        for i, layer in enumerate(self.f):
            a, b = layer(a), layer(b)
            if i in (3, 8, 15):
                loss = loss + F.l1_loss(a, b)
        return loss


class Critic(nn.Module):
    """Small patch discriminator: real vs enhanced, per 16x16-ish patch."""

    def __init__(self, c=64):
        super().__init__()
        sn = nn.utils.spectral_norm
        act = lambda: nn.LeakyReLU(0.2, inplace=True)
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, c, 3, 1, 1)), act(),
            sn(nn.Conv2d(c, c, 4, 2, 1)), act(),
            sn(nn.Conv2d(c, c * 2, 3, 1, 1)), act(),
            sn(nn.Conv2d(c * 2, c * 2, 4, 2, 1)), act(),
            sn(nn.Conv2d(c * 2, c * 4, 3, 1, 1)), act(),
            sn(nn.Conv2d(c * 4, 1, 3, 1, 1)))

    def forward(self, x):
        return self.net(x * 2 - 1)


def psnr(a, b):
    mse = ((a.clamp(0, 1) - b) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return (10 * torch.log10(1 / mse)).mean().item()


def save(model, path, ch, layers):
    torch.save({'channels': ch, 'layers': layers, 'state_dict': model.state_dict()}, path)


# ---------------------------------------------------------------- train
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=40000)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--channels', type=int, default=40)
    ap.add_argument('--layers', type=int, default=10)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--w_vgg', type=float, default=0.1)
    ap.add_argument('--w_gan', type=float, default=0.005)
    ap.add_argument('--gan_start', type=float, default=0.5, help='fraction of steps before the GAN loss starts')
    ap.add_argument('--val_frac', type=float, default=0.1)
    ap.add_argument('--eval_every', type=int, default=2000)
    ap.add_argument('--resume', default='')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    names = list_videos(a.data)
    val_names = [n for n in names if is_val(n, a.val_frac)] or names[-1:]
    train_names = [n for n in names if n not in val_names] or names
    train, val = Crops(a.data, train_names), Crops(a.data, val_names)
    print(f'{dev}: train {len(train_names)} videos / {train.total} crops, '
          f'val {len(val_names)} videos / {val.total} crops', flush=True)
    vx, vy = val.fixed(min(512, val.total))
    vx, vy = vx.to(dev), vy.to(dev)
    base = psnr(F.interpolate(vx, scale_factor=2, mode='bicubic', align_corners=False), vy)
    print(f'validation: plain resize {base:.2f} dB', flush=True)

    model = FaceSRNet(a.channels, a.layers).to(dev)
    if a.resume:
        model.load_state_dict(torch.load(a.resume, map_location=dev, weights_only=True)['state_dict'])
    n_params = sum(p.numel() for p in model.parameters())
    print(f'FaceSRNet {a.channels}ch x {a.layers} layers: {n_params / 1e3:.0f}k params', flush=True)
    vgg = VGGLoss().to(dev) if a.w_vgg > 0 else None
    critic = Critic().to(dev) if a.w_gan > 0 else None
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.02)
    opt_d = torch.optim.Adam(critic.parameters(), lr=a.lr, betas=(0.5, 0.999)) if critic else None
    gan_from = int(a.steps * a.gan_start)

    best = -1e9
    log = open(out / 'log.csv', 'a')
    t0 = time.time()
    acc = {}
    for step in range(1, a.steps + 1):
        x, y = train.batch(rng, a.batch)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        o = model(x)
        losses = {'l1': F.l1_loss(o, y)}
        if vgg is not None:
            losses['vgg'] = a.w_vgg * vgg(o, y)
        use_gan = critic is not None and step > gan_from
        if use_gan:
            losses['gan'] = a.w_gan * F.softplus(-critic(o)).mean()
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if use_gan:
            d = F.softplus(-critic(y)).mean() + F.softplus(critic(o.detach())).mean()
            opt_d.zero_grad(set_to_none=True)
            d.backward()
            opt_d.step()
            losses['critic'] = d
        for k, v in losses.items():
            acc[k] = acc.get(k, 0.0) + v.item()
        if step == gan_from and critic is not None:
            save(model, out / 'pre_gan.pt', a.channels, a.layers)
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                vo = torch.cat([model(vx[i:i + 64]) for i in range(0, len(vx), 64)])
                vp = psnr(vo, vy)
                vv = vgg(vo.clamp(0, 1), vy).item() if vgg is not None else float('nan')
                vb = vgg(F.interpolate(vx, scale_factor=2, mode='bicubic', align_corners=False).clamp(0, 1),
                         vy).item() if vgg is not None else float('nan')
            model.train()
            el = time.time() - t0
            msg = ' '.join(f'{k} {v / a.eval_every:.4f}' for k, v in acc.items())
            print(f'step {step}/{a.steps} | {msg} | val {vp:.2f} dB (resize {base:.2f}, +{vp - base:.2f}) '
                  f'vgg {vv:.3f} (resize {vb:.3f}) | {el / step * 1000:.0f} ms/step, '
                  f'~{el / step * (a.steps - step) / 60:.0f} min left', flush=True)
            log.write(f'{step},{vp:.4f},{base:.4f},{vv:.4f},{vb:.4f}\n')
            log.flush()
            acc = {}
            if vp > best:
                best = vp
                save(model, out / 'best_psnr.pt', a.channels, a.layers)
            save(model, out / 'last.pt', a.channels, a.layers)
            _samples(vx[:6], vo[:6], vy[:6], out / f'samples_{step:06d}.jpg')
    print(f'done. best val {best:.2f} dB vs resize {base:.2f} dB', flush=True)


def _samples(x, o, y, path):
    import cv2
    up = F.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False)
    near = F.interpolate(x, scale_factor=2, mode='nearest')
    rows = []
    for i in range(len(x)):
        row = torch.cat([near[i], up[i], o[i], y[i]], dim=2).clamp(0, 1)
        rows.append(row)
    img = (torch.cat(rows, dim=1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    img = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == '__main__':
    main()
