"""Word error rate of the caption models on real accented speech.

Test audio: VCTK test set (CC BY 4.0), 2 British speakers, clean + noisy.
Models (sherpa-onnx):
  zipformer-20M : streaming Zipformer, the first captions model (LibriSpeech)
  moonshine-tiny: Moonshine v2 English tiny, int8 (MIT)
  moonshine-base: Moonshine v2 English base, int8 (MIT)
Run (from ml/): .venv/bin/python -I audio/asr_compare.py [N]
"""
import re
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly

ML = Path(__file__).resolve().parent.parent
ASR = ML / 'third_party' / 'asr'
VCTK = ML / 'third_party' / 'vctk_test'


def norm(s):
    s = s.lower().replace('-', ' ')
    s = re.sub(r"[^a-z0-9' ]", ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def zipformer():
    d = ASR / 'sherpa-onnx-streaming-zipformer-en-20M-2023-02-17-mobile'
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / 'tokens.txt'), encoder=str(d / 'encoder-epoch-99-avg-1.int8.onnx'),
        decoder=str(d / 'decoder-epoch-99-avg-1.onnx'), joiner=str(d / 'joiner-epoch-99-avg-1.int8.onnx'),
        num_threads=1)

    def run(x):
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        s.accept_waveform(16000, np.zeros(8000, np.float32))
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        return rec.get_result(s)
    return run


def moonshine(size):
    d = ASR / f'sherpa-onnx-moonshine-{size}-en-quantized-2026-02-27'
    rec = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
        encoder=str(d / 'encoder_model.ort'), decoder=str(d / 'decoder_model_merged.ort'),
        tokens=str(d / 'tokens.txt'), num_threads=1) if hasattr(sherpa_onnx.OfflineRecognizer, 'from_moonshine_v2') \
        else None
    if rec is None:
        raise SystemExit('this sherpa-onnx python package lacks from_moonshine_v2')

    def run(x):
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        rec.decode_stream(s)
        return s.result.text
    return run


def main(n=80):
    names = sorted(p.stem for p in (VCTK / 'clean_testset_wav').glob('*.wav'))
    names = [names[i] for i in np.linspace(0, len(names) - 1, n).astype(int)]
    refs = [norm((VCTK / 'testset_txt' / f'{x}.txt').read_text()) for x in names]
    audio = {}
    for cond in ('clean', 'noisy'):
        audio[cond] = []
        for x in names:
            a, sr = sf.read(VCTK / f'{cond}_testset_wav' / f'{x}.wav', dtype='float32')
            audio[cond].append(resample_poly(a, 1, 3).astype(np.float32))
    total_sec = sum(len(a) for a in audio['clean']) / 16000
    models = {'zipformer-20M (current)': zipformer, 'moonshine-tiny': lambda: moonshine('tiny'),
              'moonshine-base': lambda: moonshine('base')}
    print(f'{n} sentences, {total_sec:.0f} s of speech per condition')
    for name, make in models.items():
        run = make()
        line = f'{name:25s}'
        for cond in ('clean', 'noisy'):
            t = time.time()
            hyps = [norm(run(a)) for a in audio[cond]]
            el = time.time() - t
            wer = jiwer.wer(refs, hyps)
            line += f' | {cond}: WER {wer * 100:5.1f}%  ({el / total_sec * 1000:.0f} ms per s of audio, 1 core)'
            if cond == 'clean':
                ex = [(r, h) for r, h in zip(refs, hyps) if r != h][:2]
        print(line, flush=True)
        for r, h in ex:
            print(f'      said: {r}\n     heard: {h}')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 80)
