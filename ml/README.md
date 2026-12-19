# ClearCall ML

On-device AI models for ClearCall. First up: **low-light enhancement**.

## Setup

```bash
cd ml
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/pip install -r requirements.txt
mkdir -p third_party && cd third_party
git clone --depth 1 https://github.com/AVC2-UESTC/MobileIE.git   # Apache-2.0
git clone --depth 1 https://github.com/mubaisam/LiteIE.git       # Apache-2.0
git clone --depth 1 https://github.com/vis-opt-group/SCI.git     # MIT
```

## Low-light model comparison

```bash
.venv/bin/python -m llie.bench                                # bundled sample images
.venv/bin/python -m llie.bench --images ~/Pictures/dark-shots   # your own photos
```

Writes `results/llie/index.html` (side-by-side gallery) and `results/llie/summary.json`.

- `llie/models.py`: inference-only copies of MobileIE, LiteIE and SCI
  (verified to give identical output to the official code).
- `llie/bench.py`: runs every model on the same images, measures speed on a
  640×480 frame, brightness, noise and blown-out highlights, and PSNR/SSIM
  against real normal-light photos on the LOL set.
