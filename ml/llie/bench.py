"""Compare low-light enhancement models on the same dark images.

Produces:
  results/llie/index.html   side-by-side gallery (open in a browser)
  results/llie/summary.json speed + image statistics per method

Run from the ml/ folder:
  .venv/bin/python -m llie.bench
  .venv/bin/python -m llie.bench --images path/to/your/dark/photos

On the LOL set (dark photos with matching normal-light references) it also
scores accuracy: PSNR (dB, higher is better) and SSIM (0-1, higher is better).
"""
import argparse
import html
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import estimate_sigma

from .models import THIRD_PARTY, LiteIE, MobileIE, SCI, count_params

ML_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ML_DIR / 'results' / 'llie'
MAX_SIDE = 640  # video-call sized frames
SPEED_SIZE = (640, 480)  # (w, h) of our call's capture resolution

# (dark image folder, matching normal-light reference folder or None)
LOL_DARK = THIRD_PARTY / 'LiteIE' / 'data' / 'test_data' / 'LOL'
LOL_REF = THIRD_PARTY / 'LiteIE' / 'data' / 'LOL'  # LOL eval15 ground truth
DEFAULT_SETS = [
    (LOL_DARK, LOL_REF),
    (THIRD_PARTY / 'SCI' / 'CVPR' / 'data' / 'easy', None),
    (THIRD_PARTY / 'SCI' / 'CVPR' / 'data' / 'medium', None),
    (THIRD_PARTY / 'SCI' / 'CVPR' / 'data' / 'difficult', None),
]
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp'}
REF = 'Reference (real normal light)'


# --------------------------------------------------------------------------
# Methods. Each takes and returns an RGB uint8 HxWx3 numpy image.
# --------------------------------------------------------------------------
def torch_method(net):
    def run(rgb):
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        with torch.inference_mode():
            y = net(x)
        return (y[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255 + 0.5).astype(np.uint8)
    return run


def clahe(rgb):
    """Classic (non-AI) baseline: contrast-limited histogram equalization on
    lightness, plus a gamma lift so very dark images actually get brighter."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = (np.power(l / 255.0, 0.5) * 255).astype(np.uint8)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def build_methods():
    nets = {
        'SCI': SCI.pretrained('medium'),
        'LiteIE': LiteIE.pretrained(),
        'MobileIE (LOL v1)': MobileIE.pretrained('lolv1'),
        'MobileIE (LOL v2 real)': MobileIE.pretrained('lolv2_real'),
    }
    methods = {'CLAHE (classic, no AI)': clahe}
    params = {'CLAHE (classic, no AI)': 0}
    for name, net in nets.items():
        methods[name] = torch_method(net)
        params[name] = count_params(net)
    return methods, params


# --------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------
def load_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def image_stats(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        'brightness': float(gray.mean()),  # 0-255
        'noise': float(estimate_sigma(rgb / 255.0, channel_axis=-1, average_sigmas=True) * 255),
        'clipped_pct': float((gray >= 250).mean() * 100),  # blown-out highlights
    }


def time_method(fn, rgb, runs=30, warmup=5):
    for _ in range(warmup):
        fn(rgb)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn(rgb)
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def speed_test(methods, sample):
    frame = cv2.resize(sample, SPEED_SIZE, interpolation=cv2.INTER_AREA)
    results = {}
    for threads in (1, 4):
        torch.set_num_threads(threads)
        cv2.setNumThreads(threads)
        for name, fn in methods.items():
            results.setdefault(name, {})[f'ms_{threads}_thread'] = round(time_method(fn, frame), 2)
    return results


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def write_gallery(rows, method_names, summary):
    cols = ['Input (dark)'] + method_names + [REF]
    head = ''.join(f'<th>{html.escape(c)}</th>' for c in cols)

    body = []
    for row in rows:
        cells = []
        for c in cols:
            rel = row['files'].get(c)
            if rel is None:
                cells.append('<td></td>')
                continue
            st = row['stats'][c]
            cap = f"bright {st['brightness']:.0f} · noise {st['noise']:.1f}"
            if 'psnr' in st and c != REF:
                cap += f"<br>PSNR {st['psnr']:.1f} · SSIM {st['ssim']:.2f}"
            cells.append(
                f'<td><a href="{rel}" target="_blank"><img src="{rel}" loading="lazy" alt="{html.escape(c)}"></a>'
                f'<div class="cap">{cap}</div></td>'
            )
        body.append(f'<tr><th class="name">{html.escape(row["name"])}</th>{"".join(cells)}</tr>')

    srows = []
    for name in ['Input (dark)'] + method_names:
        s = summary['methods'][name]
        speed1 = s.get('ms_1_thread')
        speed4 = s.get('ms_4_thread')
        srows.append(
            '<tr>'
            f'<td>{html.escape(name)}</td>'
            f'<td>{s["params"] if s["params"] is not None else "—"}</td>'
            f'<td>{"—" if speed1 is None else f"{speed1:.1f}"}</td>'
            f'<td>{"—" if speed4 is None else f"{speed4:.1f}"}</td>'
            f'<td>{s["brightness"]:.0f}</td>'
            f'<td>{s["noise"]:.2f}</td>'
            f'<td>{s["clipped_pct"]:.2f}</td>'
            f'<td>{fmt(s.get("psnr"), 2)}</td>'
            f'<td>{fmt(s.get("ssim"), 3)}</td>'
            '</tr>'
        )

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Low-light model comparison</title>
<style>
  body {{ font: 14px/1.4 system-ui, sans-serif; margin: 24px; background: #0e1116; color: #f2f4f7; }}
  h1 {{ font-size: 24px; margin: 0 0 4px; }} p {{ color: #8b94a3; margin: 0 0 16px; max-width: 900px; }}
  table {{ border-collapse: collapse; }}
  .summary td, .summary th {{ padding: 6px 12px; border-bottom: 1px solid #2a303a; text-align: right; }}
  .summary td:first-child, .summary th:first-child {{ text-align: left; }}
  .gallery {{ margin-top: 28px; }}
  .gallery th {{ position: sticky; top: 0; background: #0e1116; padding: 8px; font-size: 13px; z-index: 1; }}
  .gallery td {{ padding: 4px; vertical-align: top; }}
  .gallery th.name {{ position: static; font-weight: 400; color: #8b94a3; writing-mode: vertical-rl; transform: rotate(180deg); }}
  img {{ width: 260px; display: block; border-radius: 6px; }}
  .cap {{ color: #8b94a3; font-size: 11px; font-variant-numeric: tabular-nums; }}
</style></head><body>
<h1>Low-light enhancement: model comparison</h1>
<p>{len(rows)} images, each resized to at most {MAX_SIDE}px. Speed is the median time for one
{SPEED_SIZE[0]}×{SPEED_SIZE[1]} frame on this laptop's CPU (PyTorch), not the phone, so use it to rank models,
not as the phone number. Brightness is 0–255; noise is an estimate of grain (lower is cleaner);
"clipped" is the % of blown-out white pixels. PSNR/SSIM compare against the real normal-light photo
for the {summary['paired']} LOL images (higher = closer to reality). Click any image to open it full size.</p>
<table class="summary">
<tr><th>Method</th><th>Parameters</th><th>ms / frame (1 thread)</th><th>ms / frame (4 threads)</th>
<th>Avg brightness</th><th>Avg noise</th><th>Clipped %</th>
<th>PSNR on LOL (dB) ↑</th><th>SSIM on LOL ↑</th></tr>
{''.join(srows)}
</table>
<table class="gallery"><tr><th></th>{head}</tr>
{''.join(body)}
</table></body></html>"""
    (OUT_DIR / 'index.html').write_text(page)


def fmt(v, nd):
    return '—' if v is None else f'{v:.{nd}f}'


def collect(sets):
    items = []
    for dark_dir, ref_dir in sets:
        for p in sorted(Path(dark_dir).iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                ref = Path(ref_dir) / p.name if ref_dir else None
                items.append((p, ref if ref and ref.exists() else None))
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', nargs='*', type=Path, help='folders of dark images (default: bundled samples)')
    args = ap.parse_args()

    sets = [(d, None) for d in args.images] if args.images else DEFAULT_SETS
    items = collect(sets)
    if not items:
        raise SystemExit('No images found.')

    methods, params = build_methods()
    names = list(methods)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    rows = []
    all_stats = {n: [] for n in ['Input (dark)'] + names}
    for i, (path, ref_path) in enumerate(items):
        rgb = load_rgb(path)
        if rgb is None:
            print(f'skip unreadable {path}')
            continue
        key = f'{i:03d}_{path.parent.name}_{path.stem}'
        img_dir = OUT_DIR / 'images' / key
        img_dir.mkdir(parents=True, exist_ok=True)

        outputs = {'Input (dark)': rgb}
        for name, fn in methods.items():
            outputs[name] = fn(rgb)
        ref = load_rgb(ref_path) if ref_path else None
        if ref is not None and ref.shape != rgb.shape:
            ref = cv2.resize(ref, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)

        files, stats = {}, {}
        for name, out in list(outputs.items()) + ([(REF, ref)] if ref is not None else []):
            fname = ''.join(ch if ch.isalnum() else '_' for ch in name).strip('_') + '.jpg'
            cv2.imwrite(str(img_dir / fname), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            files[name] = f'images/{key}/{fname}'
            stats[name] = image_stats(out)
            if ref is not None and name != REF:
                stats[name]['psnr'] = float(peak_signal_noise_ratio(ref, out, data_range=255))
                stats[name]['ssim'] = float(structural_similarity(ref, out, channel_axis=-1, data_range=255))
            if name != REF:
                all_stats[name].append(stats[name])
        rows.append({'name': f'{path.parent.name}/{path.name}', 'files': files, 'stats': stats})
        print(f'[{i + 1}/{len(items)}] {path.parent.name}/{path.name}')

    print('timing...')
    speeds = speed_test(methods, load_rgb(items[0][0]))

    paired = sum(1 for r in rows if REF in r['files'])
    summary = {'images': len(rows), 'paired': paired, 'speed_frame': list(SPEED_SIZE), 'methods': {}}
    for name in ['Input (dark)'] + names:
        st = all_stats[name]
        agg = {k: round(statistics.mean(x[k] for x in st), 3) for k in ('brightness', 'noise', 'clipped_pct')}
        scored = [x for x in st if 'psnr' in x]
        if scored:
            agg['psnr'] = round(statistics.mean(x['psnr'] for x in scored), 3)
            agg['ssim'] = round(statistics.mean(x['ssim'] for x in scored), 4)
        agg['params'] = params.get(name)
        agg.update(speeds.get(name, {}))
        summary['methods'][name] = agg
    (OUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2))
    write_gallery(rows, names, summary)

    print(f"\n{'method':26s} {'params':>6s} {'ms@1t':>7s} {'ms@4t':>7s} {'bright':>6s} {'noise':>5s} {'clip%':>5s} {'PSNR':>6s} {'SSIM':>5s}")
    for name, s in summary['methods'].items():
        p = '-' if s['params'] is None else str(s['params'])
        print(f"{name:26s} {p:>6s} {s.get('ms_1_thread', '-')!s:>7s} {s.get('ms_4_thread', '-')!s:>7s} "
              f"{s['brightness']:6.1f} {s['noise']:5.2f} {s['clipped_pct']:5.2f} {fmt(s.get('psnr'), 2):>6s} {fmt(s.get('ssim'), 3):>5s}")
    print(f'\nGallery: {OUT_DIR / "index.html"}')


if __name__ == '__main__':
    main()
