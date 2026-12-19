"""Build ClearCall_face_training.ipynb from the code in ml/sr, so the notebook
always carries the same code we test locally.

Run: python colab/make_notebook.py   (from ml/)
"""
import json
from pathlib import Path

ML = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / 'ClearCall_face_training.ipynb'
FILES = ['sr/__init__.py', 'sr/face.py', 'sr/face_dataset.py', 'sr/face_train_gpu.py']

cells = []


def md(text):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')})


def code(text):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': text.strip('\n')})


md('''
# ClearCall — train the face enhancer on a GPU

Trains the face-only enhancer used by ClearCall: it takes a face from a small,
blocky weak-network call frame (320×240) and makes it 2× sharper and cleaner.

**Before you start:** `Runtime → Change runtime type → T4 GPU` (free tier is fine).

**Steps:** 1 settings → 2 code → 3a your own videos and/or 3b CC-BY talking-head videos → 4 build training data → 5 train → 6 look at results.
Everything is saved in your Google Drive (`MyDrive/clearcall/`), so a disconnected
session can pick up where it stopped.

**Rough time on a T4:** data ≈ 5–10 s per video · training 40k steps ≈ 1–2 h.
''')

md('## 1. Settings and Google Drive')
code('''
!nvidia-smi -L || echo "No GPU: Runtime -> Change runtime type -> T4 GPU"
from google.colab import drive
drive.mount('/content/drive')

BASE      = '/content/drive/MyDrive/clearcall'
MY_VIDEOS = f'{BASE}/videos'        # put your own phone recordings here (any format)
DATA      = f'{BASE}/facedata'      # training crops (built in step 4)
RUN       = f'{BASE}/runs/face_v1'  # checkpoints, samples, logs

import os
for d in (MY_VIDEOS, DATA, RUN):
    os.makedirs(d, exist_ok=True)
print('Drive folder ready:', BASE)
''')

md('## 2. Code (same as `ml/sr` in the ClearCall repo)')
code('!mkdir -p /content/clearcall_ml/sr /content/clearcall_ml/third_party/yunet')
for f in FILES:
    src = (ML / f).read_text()
    code(f'%%writefile /content/clearcall_ml/{f}\n{src}')
code('''
%cd /content/clearcall_ml
!mkdir -p third_party/yunet
# YuNet face detector, MIT licence (OpenCV Zoo)
!wget -q -O third_party/yunet/face_detection_yunet_2023mar.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
import cv2, torch
print('OpenCV', cv2.__version__, '| torch', torch.__version__, '| GPU:', torch.cuda.is_available())
''')

md('''
## 3a. Your own videos (recommended)

Record a few short clips of people talking to the phone camera, the way they'd
sit in a call: different rooms, dim and bright light, front and back camera,
different people (with their permission). 10–30 clips of 30–60 s each is a good
start. Upload them to **`MyDrive/clearcall/videos`**. Any format (mp4, mov, webm).
''')
code('''
import glob
mine = sorted(glob.glob(f'{MY_VIDEOS}/*'))
print(len(mine), 'videos in', MY_VIDEOS)
for v in mine[:10]: print(' ', os.path.basename(v))
''')

md('''
## 3b. Optional: CC-BY talking-head videos (TalkingHead-1KH list)

[TalkingHead-1KH](https://github.com/tcwang0509/TalkingHead-1KH) lists YouTube videos
published under **Creative Commons BY 3.0** (its scripts and list are MIT). This cell
downloads a 30-second piece of `N_VIDEOS` of them at ≤720p, **re-checks each video's
licence on YouTube** and skips any that is no longer Creative Commons, and writes
`credits.csv` (channel, title, link): CC BY requires attribution if you ship
something trained on them. Get legal advice before commercial release.

YouTube sometimes blocks downloads from Colab ("Sign in to confirm you're not a bot").
If most downloads fail, skip this cell and use your own videos.
''')
code('''
N_VIDEOS = 300          # more = better model, ~10-20 s each to download
THK = f'{BASE}/thk_videos'
os.makedirs(THK, exist_ok=True)
!pip -q install -U yt-dlp
!wget -q -nc -O /content/thk_list.zip https://github.com/tcwang0509/TalkingHead-1KH/raw/master/data_list.zip
!unzip -q -o /content/thk_list.zip -d /content/thk_list

import csv, random, subprocess, json
ids = open('/content/thk_list/data_list/train_video_ids.txt').read().split()
random.Random(0).shuffle(ids)
credits_path = f'{THK}/credits.csv'
done = {r['id'] for r in csv.DictReader(open(credits_path))} if os.path.exists(credits_path) else set()
new_file = not os.path.exists(credits_path)
cf = open(credits_path, 'a', newline='')
w = csv.DictWriter(cf, ['id', 'channel', 'title', 'url', 'license'])
if new_file: w.writeheader()
got, tried = len(done), 0
for vid in ids:
    if got >= N_VIDEOS: break
    if vid in done: continue
    tried += 1
    url = f'https://www.youtube.com/watch?v={vid}'
    r = subprocess.run(['yt-dlp', '-J', '--skip-download', url], capture_output=True, text=True)
    if r.returncode: print('x', vid, r.stderr.strip().splitlines()[-1][:120] if r.stderr else ''); continue
    info = json.loads(r.stdout)
    lic = info.get('license') or ''
    if 'creative commons' not in lic.lower():
        print('skip (licence now:', lic or 'standard', ')', vid); continue
    dur = info.get('duration') or 120
    start = int(dur * random.Random(vid).uniform(0.15, 0.6))
    out = f'{THK}/{vid}.mp4'
    r = subprocess.run(['yt-dlp', '-q', '-f', 'bv*[height<=720][ext=mp4]/bv*[height<=720]',
                        '--download-sections', f'*{start}-{start + 30}', '-o', out, url],
                       capture_output=True, text=True)
    if r.returncode or not os.path.exists(out):
        print('x', vid, (r.stderr or '').strip()[-120:]); continue
    w.writerow({'id': vid, 'channel': info.get('channel') or info.get('uploader'),
                'title': info.get('title'), 'url': url, 'license': lic}); cf.flush()
    got += 1
    print(f'{got}/{N_VIDEOS} {vid} ({info.get("channel")})')
cf.close()
print('done:', got, 'videos;', tried, 'tried this run')
''')

md('''
## 4. Build training data

Each video → clean 640×480 frames → sent like a weak call (random VP8/H.264,
80–350 kbps, sometimes with dark-room noise) → face crops. Already-built videos
are skipped, so you can re-run this after adding videos.
''')
code('''
import glob, numpy as np
from sr import face_dataset as fd
from sr.face import FaceDetector

det = FaceDetector(score=0.7)
rng = np.random.default_rng(0)
jobs = []
# own videos: several 30 s pieces per video (up to 3 minutes)
for v in sorted(glob.glob(f'{MY_VIDEOS}/*')):
    for k, start in enumerate(range(0, 180, 30)):
        jobs.append((v, start, f'mine_{os.path.splitext(os.path.basename(v))[0]}_{k}'))
for v in sorted(glob.glob(f'{BASE}/thk_videos/*.mp4')):
    jobs.append((v, 0, f'thk_{os.path.splitext(os.path.basename(v))[0]}'))

total = 0
for i, (v, start, name) in enumerate(jobs):
    if os.path.exists(f'{DATA}/{name}_lr.npy'): continue
    try:
        n = fd.build_one(v, DATA, det, rng, seconds=30, start=start, name=name)
    except Exception as e:
        print('failed', name, str(e)[-150:]); continue
    total += n
    if n: print(f'[{i + 1}/{len(jobs)}] {name}: {n} crops')
print('new crops:', total, '| videos in dataset:', len(glob.glob(f'{DATA}/*_lr.npy')))
''')

md('''
## 5. Train

* `--channels/--layers` set the model size: 40×10 ≈ 121k params ≈ 2.6 GMAC per
  face on the phone (fits 25 fps on the phone's NPU). Try 48×12 for more quality.
* `--w_gan` adds crisp detail; set `--w_gan 0` for the most faithful, softer result.
* If Colab disconnects, re-run steps 1, 2 and this cell with
  `--resume {RUN}/last.pt` (training restarts its schedule from that model).
''')
code('''
!python -m sr.face_train_gpu "{DATA}" "{RUN}" --steps 40000 --batch 32 --channels 40 --layers 10
''')

md('''
## 6. Results

Each sample row: **received (weak network) | plain resize | our model | original**.
`best_psnr.pt` is the most faithful model; `last.pt` has the most GAN detail;
`pre_gan.pt` is the moment before GAN training started.
Download the `.pt` you like (or keep it in Drive) and put it in
`ml/export/` on your laptop.
''')
code('''
import glob
from IPython.display import Image, display
print(open(f'{RUN}/log.csv').read()[-800:])
s = sorted(glob.glob(f'{RUN}/samples_*.jpg'))
if s: print(s[-1]); display(Image(s[-1]))
''')

nb = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'T4'},
                                   'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}},
      'nbformat': 4, 'nbformat_minor': 0}
for c in nb['cells']:  # ipynb wants a list of lines
    c['source'] = [l + '\n' for l in c['source'].split('\n')]
    c['source'][-1] = c['source'][-1].rstrip('\n')
OUT.write_text(json.dumps(nb, indent=1))
print('wrote', OUT, len(cells), 'cells')
