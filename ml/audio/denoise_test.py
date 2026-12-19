"""Offline noise-removal test: DeepFilterNet 3 on noisy speech.

Test audio: VCTK + DEMAND noisy speech test set (Valentini et al., CC BY 4.0),
48 kHz, real recorded noise (cafe, street, bus, office, living room...).
Conditions:
  normal : the set as published (SNR 2.5-17.5 dB, i.e. moderately noisy)
  hard   : same speech + same noise, remixed at 0 dB SNR (noise as loud as voice)
Methods:
  noisy        : what the call sends today (WebRTC's basic filter is not applied here)
  DFN3 gentle  : DeepFilterNet 3, noise turned down by at most 15 dB (keeps a natural bit of room)
  DFN3 full    : DeepFilterNet 3, full removal
Scores (higher is better):
  STOI      0-1, how understandable the words are (vs the clean recording)
  SI-SDR    dB, how close the waveform is to the clean recording
  DNSMOS    1-5, Microsoft's AI listener (CC BY 4.0): SIG voice quality,
            BAK how quiet/clean the background is, OVRL overall
Writes results/audio/{index.html, summary.json, wav/...}.
Run (from ml/): .venv/bin/python -I audio/denoise_test.py
"""
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from pystoi import stoi
from scipy.signal import resample_poly

ML = Path(__file__).resolve().parent.parent
SRC = ML / 'third_party' / 'vctk_test'
DF = ML / 'third_party' / 'deepfilter' / 'deep-filter'
DNSMOS = ML / 'third_party' / 'dnsmos' / 'sig_bak_ovr.onnx'
OUT = ML / 'results' / 'audio'
N_CLIPS = 30
LISTEN = 6  # clips on the listening page


def si_sdr(est, ref):
    n = min(len(est), len(ref))
    est, ref = est[:n] - est[:n].mean(), ref[:n] - ref[:n].mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return 10 * np.log10(np.sum(t ** 2) / (np.sum((est - t) ** 2) + 1e-12))


class DnsMos:
    """No-reference quality (DNSMOS P.835), as in microsoft/DNS-Challenge dnsmos_local.py."""

    def __init__(self):
        self.s = ort.InferenceSession(str(DNSMOS), providers=['CPUExecutionProvider'])
        self.p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        self.p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        self.p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

    def __call__(self, audio48):
        a = resample_poly(audio48, 1, 3).astype(np.float32)
        need = int(9.01 * 16000)
        while len(a) < need:
            a = np.append(a, a)
        hops = int(np.floor(len(a) / 16000) - 9.01) + 1
        r = []
        for i in range(hops):
            seg = a[i * 16000:i * 16000 + need][None]
            sig, bak, ovr = self.s.run(None, {'input_1': seg})[0][0]
            r.append((self.p_sig(sig), self.p_bak(bak), self.p_ovr(ovr)))
        return np.mean(r, axis=0)


def run_dfn(in_dir, out_dir, atten=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in in_dir.glob('*.wav'))
    cmd = ['taskset', '-c', '0', str(DF), '-D', '-o', str(out_dir)]  # one CPU core, like a phone audio thread
    if atten:
        cmd += ['-a', str(atten)]
    t = time.time()
    subprocess.run(cmd + files, check=True, capture_output=True)
    return time.time() - t


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    names = sorted(p.name for p in (SRC / 'clean_testset_wav').glob('*.wav'))
    names = [names[i] for i in np.linspace(0, len(names) - 1, N_CLIPS).astype(int)]
    rng = np.random.default_rng(0)
    dirs = {}
    for cond in ('normal', 'hard'):
        d = OUT / 'wav' / cond
        for sub in ('clean', 'noisy'):
            (d / sub).mkdir(parents=True, exist_ok=True)
        for n in names:
            clean, sr = sf.read(SRC / 'clean_testset_wav' / n)
            noisy, _ = sf.read(SRC / 'noisy_testset_wav' / n)
            m = min(len(clean), len(noisy))
            clean, noisy = clean[:m], noisy[:m]
            if cond == 'hard':  # 0 dB: noise as loud as the voice
                noise = noisy - clean
                noise *= np.sqrt(np.sum(clean ** 2) / (np.sum(noise ** 2) + 1e-12))
                noisy = clean + noise
                peak = np.abs(noisy).max()
                if peak > 0.99:
                    clean, noisy = clean * 0.99 / peak, noisy * 0.99 / peak
            sf.write(d / 'clean' / n, clean, sr)
            sf.write(d / 'noisy' / n, noisy, sr)
        dirs[cond] = d
    total_sec = sum(sf.info(dirs['normal'] / 'clean' / n).duration for n in names)

    speed = {}
    for cond, d in dirs.items():
        speed[f'{cond} gentle'] = run_dfn(d / 'noisy', d / 'dfn_gentle', atten=15)
        speed[f'{cond} full'] = run_dfn(d / 'noisy', d / 'dfn_full')
    rtf = np.mean(list(speed.values())) / total_sec

    mos = DnsMos()
    methods = {'Noisy (today)': 'noisy', 'DFN3 gentle': 'dfn_gentle', 'DFN3 full': 'dfn_full',
               'Clean (reference)': 'clean'}
    res = {}
    for cond, d in dirs.items():
        res[cond] = {}
        for label, sub in methods.items():
            s = {'stoi': [], 'sisdr': [], 'sig': [], 'bak': [], 'ovrl': []}
            for n in names:
                ref, sr = sf.read(d / 'clean' / n)
                x, _ = sf.read(d / sub / n)
                k = min(len(ref), len(x))
                s['stoi'].append(stoi(ref[:k], x[:k], sr, extended=False))
                s['sisdr'].append(si_sdr(x, ref))
                sig, bak, ovr = mos(x)
                s['sig'].append(sig)
                s['bak'].append(bak)
                s['ovrl'].append(ovr)
            res[cond][label] = {k: float(np.mean(v)) for k, v in s.items()}
            r = res[cond][label]
            print(f'{cond:6s} {label:18s} STOI {r["stoi"]:.3f}  SI-SDR {r["sisdr"]:6.2f} dB  '
                  f'DNSMOS sig {r["sig"]:.2f} bak {r["bak"]:.2f} ovrl {r["ovrl"]:.2f}', flush=True)
    print(f'speed: {total_sec:.0f} s of audio per run; one core: {rtf * 1000 / 100:.2f} ms per 10 ms '
          f'of audio (real-time factor {rtf:.3f})')
    (OUT / 'summary.json').write_text(json.dumps({'results': res, 'rtf_one_core_laptop': rtf,
                                                  'clips': names}, indent=1))
    write_page(res, names[:: max(1, N_CLIPS // LISTEN)][:LISTEN], rtf)


def write_page(res, listen, rtf):
    def table(cond):
        rows = ''.join(
            f'<tr><td>{m}</td><td>{r["stoi"]:.3f}</td><td>{r["sisdr"]:.1f}</td><td>{r["sig"]:.2f}</td>'
            f'<td>{r["bak"]:.2f}</td><td><b>{r["ovrl"]:.2f}</b></td></tr>' for m, r in res[cond].items())
        return ('<table><tr><th></th><th>STOI ↑</th><th>SI-SDR dB ↑</th><th>Voice (SIG) ↑</th>'
                f'<th>Background (BAK) ↑</th><th>Overall ↑</th></tr>{rows}</table>')

    def players(cond):
        h = '<table class="p"><tr><th>Clip</th><th>Noisy (today)</th><th>DFN3 gentle</th><th>DFN3 full</th>' \
            '<th>Clean original</th></tr>'
        for n in listen:
            h += f'<tr><td>{n[:-4]}</td>' + ''.join(
                f'<td><audio controls preload="none" src="wav/{cond}/{s}/{n}"></audio></td>'
                for s in ('noisy', 'dfn_gentle', 'dfn_full', 'clean')) + '</tr>'
        return h + '</table>'

    html = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>ClearCall noise removal test</title>
<style>body{{font:15px system-ui,sans-serif;max-width:1150px;margin:24px auto;padding:0 16px;color:#1b2028}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #ccd;padding:5px 9px;text-align:left}}
th{{background:#eef2f6}}audio{{width:190px;height:32px}}.note{{color:#555}}</style></head><body>
<h1>ClearCall: DeepFilterNet 3 noise removal</h1>
<p class="note">{N_CLIPS} sentences from the VCTK + DEMAND noisy speech test set (CC BY 4.0), real recorded noise:
cafe, street, bus, office, living room. Speed: <b>{rtf * 10:.2f} ms per 10 ms of audio on one laptop core</b>
(real-time factor {rtf:.3f}).</p>
<h2>1. Normal noise (noise 2.5–17.5 dB quieter than the voice)</h2>{players('normal')}{table('normal')}
<h2>2. Loud noise (noise as loud as the voice, 0 dB)</h2>{players('hard')}{table('hard')}
<p class="note">Use headphones. "Gentle" turns noise down by up to 15 dB and keeps a little room sound;
"full" removes as much as it can.</p></body></html>'''
    (OUT / 'index.html').write_text(html)
    print('wrote', OUT / 'index.html')


if __name__ == '__main__':
    main()
