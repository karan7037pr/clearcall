"""Which caption model works best on Indian-accented English?

Test audio: Common Voice (CC0), Indian / South Asian accent, one clip per speaker.
Conditions: as recorded, and "like your phone" (treble cut the way the
ClearCall phone's mic audio measured: -15 dB above 4 kHz).
Also transcribes the real phrases the phone saved (argv[2], optional).
Run (from ml/): .venv/bin/python -I audio/asr_indian.py N [phrases_dir]
"""
import glob
import io
import re
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import pyarrow.parquet as pq
import sherpa_onnx
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

ML = Path(__file__).resolve().parent.parent
ASR = ML / 'third_party' / 'asr'


def norm(s):
    s = s.lower().replace('-', ' ')
    s = re.sub(r"[^a-z0-9' ]", ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def load_cv(n):
    t = pq.read_table(ML / 'third_party/cv_indian/shard0.parquet').to_pandas()
    t = t[(t.up_votes >= 2) & (t.down_votes == 0) & (t.accents.str.startswith('India'))]
    t = t.drop_duplicates('client_id').sample(n, random_state=0)
    out = []
    for _, r in t.iterrows():
        a, sr = sf.read(io.BytesIO(r.audio['bytes']), dtype='float32')
        if a.ndim > 1:
            a = a.mean(1)
        a = resample_poly(a, 16000, sr).astype(np.float32)
        out.append((a, norm(r.sentence)))
    return out


def phone_like(x):
    sos = butter(2, 4000, 'low', fs=16000, output='sos')
    lo = sosfilt(sos, x)
    return (lo + 0.18 * (x - lo)).astype(np.float32)  # keep ~-15 dB of the treble


def offline_runner(rec):
    def run(x):
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        rec.decode_stream(s)
        return s.result.text
    return run


def models():
    A = ASR
    m = {}
    m['moonshine-tiny (now, 43MB)'] = lambda: offline_runner(sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
        encoder=str(A / 'sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27/encoder_model.ort'),
        decoder=str(A / 'sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27/decoder_model_merged.ort'),
        tokens=str(A / 'sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27/tokens.txt'), num_threads=1))
    m['moonshine-base (141MB)'] = lambda: offline_runner(sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
        encoder=str(A / 'sherpa-onnx-moonshine-base-en-quantized-2026-02-27/encoder_model.ort'),
        decoder=str(A / 'sherpa-onnx-moonshine-base-en-quantized-2026-02-27/decoder_model_merged.ort'),
        tokens=str(A / 'sherpa-onnx-moonshine-base-en-quantized-2026-02-27/tokens.txt'), num_threads=1))
    for name, d in [('parakeet-110m (135MB)', 'sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8'),
                    ('fastconformer-en (135MB)', 'sherpa-onnx-nemo-fast-conformer-transducer-en-24500-int8'),
                    ('parakeet-0.6b-v2 (660MB)', 'sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8')]:
        m[name] = (lambda d=d: offline_runner(sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(A / d / 'encoder.int8.onnx'), decoder=str(A / d / 'decoder.int8.onnx'),
            joiner=str(A / d / 'joiner.int8.onnx'), tokens=str(A / d / 'tokens.txt'),
            model_type='nemo_transducer', num_threads=1)))
    m['whisper-small.en (374MB)'] = lambda: offline_runner(sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(A / 'sherpa-onnx-whisper-small.en/small.en-encoder.int8.onnx'),
        decoder=str(A / 'sherpa-onnx-whisper-small.en/small.en-decoder.int8.onnx'),
        tokens=str(A / 'sherpa-onnx-whisper-small.en/small.en-tokens.txt'), language='en', num_threads=1))
    m['whisper-turbo (1035MB)'] = lambda: offline_runner(sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(A / 'sherpa-onnx-whisper-turbo/turbo-encoder.int8.onnx'),
        decoder=str(A / 'sherpa-onnx-whisper-turbo/turbo-decoder.int8.onnx'),
        tokens=str(A / 'sherpa-onnx-whisper-turbo/turbo-tokens.txt'), language='en', num_threads=1))
    return m


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    data = load_cv(n)
    refs = [r for _, r in data]
    secs = sum(len(a) for a, _ in data) / 16000
    phrases = sorted(glob.glob(sys.argv[2] + '/*.wav')) if len(sys.argv) > 2 and sys.argv[2] != '-' else []
    print(f'{n} Indian-accent clips from {n} speakers, {secs:.0f} s of speech', flush=True)
    said = {}
    for name, make in models().items():
        if only and not any(o in name for o in only):
            continue
        run = make()
        res = []
        for cond in ('as recorded', 'like your phone'):
            t = time.time()
            hyps = [norm(run(a if cond == 'as recorded' else phone_like(a))) for a, _ in data]
            res.append(f'{cond}: WER {jiwer.wer(refs, hyps) * 100:5.1f}%')
            if cond == 'as recorded':
                speed = (time.time() - t) / secs * 1000
        print(f'{name:26s} | ' + ' | '.join(res) + f' | {speed:.0f} ms per s of audio (1 laptop core)', flush=True)
        said[name] = [run(sf.read(p, dtype='float32')[0]).strip() for p in phrases]
    if phrases:
        print('\nYour real phrases from the phone:')
        for i, p in enumerate(phrases):
            print(f'  {Path(p).stem}:')
            for name, outs in said.items():
                print(f'     {name:26s} {outs[i]}')


if __name__ == '__main__':
    main()
