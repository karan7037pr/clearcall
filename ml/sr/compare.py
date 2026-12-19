"""Compare 2x upscalers on simulated weak-network call frames.

Inputs come from sr.make_frames. For every clip / codec:
  "Sent 640x480"     : full-size video at the same 150 kbps (no AI, today's app)
  "240p + bicubic"   : 320x240 video, plain resize to 640x480
  "240p + <model>"   : 320x240 video, AI upscale to 640x480
Plus a "clean" condition (320x240 with no compression) as a sanity check
that the models work as published.

Metrics against the 640x480 reference: PSNR (RGB), SSIM (luma), and flicker
(how much frame-to-frame change differs from the reference; lower = steadier).

Run: .venv/bin/python -m sr.compare
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity

from sr import models as M

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'results' / 'sr' / 'data'
OUT = ROOT / 'results' / 'sr'
CODECS = ['vp8', 'h264', 'clean']
SHOW_FRAME = 30
# Face close-ups (x, y, w, h) on the 640x480 frame.
CROPS = {'FourPeople': (380, 120, 160, 120), 'Johnny': (200, 60, 200, 150), 'KristenAndSara': (430, 115, 180, 135)}

torch.set_num_threads(4)


def read(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def to_t(img):
    return torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255


def to_img(t):
    return (t[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 10 * np.log10(255 ** 2 / max(mse, 1e-10))


def luma(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[..., 0]


def macs(model, shape=(1, 3, 240, 320)):
    total = 0

    def hook(m, i, o):
        nonlocal total
        total += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    with torch.no_grad():
        model(torch.zeros(shape))
    for h in hs:
        h.remove()
    return total


def main():
    models = {n: M.load(n) for n in M.SPECS}
    methods = ['Sent 640x480', '240p + bicubic'] + [f'240p + {n}' for n in models]

    info = {}
    x = torch.rand(1, 3, 240, 320)
    for n, m in models.items():
        with torch.no_grad():
            for _ in range(3):
                m(x)
            t = time.perf_counter()
            for _ in range(10):
                m(x)
        info[n] = {'params': M.count_params(m), 'gmacs': macs(m) / 1e9,
                   'laptop_cpu_ms': (time.perf_counter() - t) / 10 * 1000}
        print(n, info[n])

    results = {}  # clip -> codec -> method -> metrics
    for clip_dir in sorted(p for p in DATA.iterdir() if p.is_dir()):
        clip = clip_dir.name
        gts = sorted((clip_dir / 'gt').glob('*.png'))
        results[clip] = {}
        for codec in CODECS:
            acc = {k: {'psnr': [], 'ssim': [], 'flicker': []} for k in methods}
            prev = {}
            show = {}
            for f in gts:
                gt = read(f)
                if codec == 'clean':
                    small = cv2.resize(gt, (320, 240), interpolation=cv2.INTER_AREA)
                    full = None
                else:
                    small = read(clip_dir / f'{codec}_240' / f.name)
                    full = read(clip_dir / f'{codec}_480' / f.name)
                xt = to_t(small)
                outs = {'Sent 640x480': full, '240p + bicubic': to_img(M.bicubic(xt))}
                with torch.no_grad():
                    for n, m in models.items():
                        outs[f'240p + {n}'] = to_img(m(xt))
                for k, o in outs.items():
                    if o is None:
                        continue
                    a = acc[k]
                    a['psnr'].append(psnr(o, gt))
                    a['ssim'].append(structural_similarity(luma(o), luma(gt), data_range=255))
                    if k in prev:
                        po, pg = prev[k]
                        d = (o.astype(np.float32) - po) - (gt.astype(np.float32) - pg)
                        a['flicker'].append(float(np.abs(d).mean()))
                    prev[k] = (o.astype(np.float32), gt.astype(np.float32))
                if f.stem == f'{SHOW_FRAME:03d}':
                    show = {'Reference (what the camera saw)': gt, **outs}
            results[clip][codec] = {k: {mk: float(np.mean(v)) for mk, v in a.items() if v}
                                    for k, a in acc.items() if a['psnr']}
            if codec != 'clean':
                save_panel(clip, codec, show)
            print(clip, codec, {k: round(v['psnr'], 2) for k, v in results[clip][codec].items()})

    (OUT / 'summary.json').write_text(json.dumps({'models': info, 'results': results}, indent=2))
    write_html(info, results, methods)


def save_panel(clip, codec, show):
    x, y, w, h = CROPS[clip]
    tiles = []
    for label, img in show.items():
        if img is None:
            continue
        crop = cv2.resize(img[y:y + h, x:x + w], (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
        bar = np.full((26, crop.shape[1], 3), 20, np.uint8)
        cv2.putText(bar, label.replace('240p + ', '320x240 + '), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, crop]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    panel = np.vstack(rows)
    cv2.imwrite(str(OUT / f'{clip}_{codec}.jpg'), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92])


def write_html(info, results, methods):
    clips = list(results)

    def avg(codec, method, metric):
        vals = [results[c][codec][method][metric] for c in clips
                if method in results[c][codec] and metric in results[c][codec][method]]
        return np.mean(vals) if vals else None

    def table(codec):
        base = avg(codec, '240p + bicubic', 'psnr')
        rows = []
        for m in methods:
            p = avg(codec, m, 'psnr')
            if p is None:
                continue
            s, fl = avg(codec, m, 'ssim'), avg(codec, m, 'flicker')
            n = m.replace('240p + ', '')
            extra = info.get(n)
            cost = f"{extra['params']:,} / {extra['gmacs']:.2f}" if extra else '–'
            rows.append(f'<tr><td>{m}</td><td>{p:.2f}</td><td>{p - base:+.2f}</td><td>{s:.4f}</td>'
                        f'<td>{fl:.2f}</td><td>{cost}</td></tr>')
        return ('<table><tr><th>Method</th><th>PSNR dB ↑</th><th>vs bicubic</th><th>SSIM ↑</th>'
                '<th>Flicker ↓</th><th>Params / GMACs (320×240)</th></tr>' + ''.join(rows) + '</table>')

    sections = []
    for codec, title in (('vp8', 'VP8 at 150 kbps (browser / WebRTC software)'),
                         ('h264', 'H.264 at 150 kbps (phone hardware)'),
                         ('clean', 'Sanity check: clean 320×240, no compression')):
        imgs = ''.join(f'<h3>{c}</h3><img src="{c}_{codec}.jpg">' for c in clips) if codec != 'clean' else ''
        sections.append(f'<h2>{title}</h2><p>Average over {len(clips)} clips, 15 fps.</p>{table(codec)}{imgs}')

    html = f'''<!doctype html><meta charset="utf-8"><title>ClearCall · upscaling test</title>
<style>body{{font:15px system-ui;background:#111;color:#ddd;max-width:1400px;margin:24px auto;padding:0 16px}}
table{{border-collapse:collapse;margin:8px 0 16px}}td,th{{border:1px solid #333;padding:5px 10px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}img{{max-width:100%;border:1px solid #333}}h2{{margin-top:40px}}</style>
<h1>Weak-network upscaling test</h1>
<p>Clips: standard video-conference test sequences, cropped to 640×480 at 15 fps. The call sends at 150 kbps.
Close-ups are frame {SHOW_FRAME}, zoomed 2×.</p>
{''.join(sections)}'''
    (OUT / 'index.html').write_text(html)
    print('wrote', OUT / 'index.html')


if __name__ == '__main__':
    main()
