"""Small phone-class 2x upscalers (Qualcomm AIMET model zoo, BSD-3-Clause).

All take RGB float [0, 1] NCHW and return 2x the size, also [0, 1].
"""
import collections
import pickle
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'third_party' / 'aimet-model-zoo' / 'aimet_zoo_torch' / 'common'))
from super_resolution import models as zoo  # noqa: E402

WEIGHTS = ROOT / 'third_party' / 'sr_weights'

# name -> (constructor, checkpoint file)
SPECS = {
    'XLSR': (lambda: zoo.XLSRRelease(scaling_factor=2), 'xlsr_2x'),
    'QuickSRNet-S': (lambda: zoo.QuickSRNetSmall(scaling_factor=2), 'quicksrnet_small_2x'),
    'QuickSRNet-M': (lambda: zoo.QuickSRNetMedium(scaling_factor=2), 'quicksrnet_medium_2x'),
    'SESR-M5': (lambda: zoo.SESRRelease_M5(scaling_factor=2), 'sesr_m5_2x'),
}

class _Ignored:
    """Stand-in for objects we don't need (the saved training optimizer)."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass


class _StrictUnpickler(pickle.Unpickler):
    """Only rebuilds tensors and plain containers; anything else is refused.

    The checkpoints contain a pickled torch.optim.Adam (and a defaultdict that
    torch's weights_only mode can't rebuild), so we can't use weights_only=True.
    """

    ALLOWED = {
        ('collections', 'OrderedDict'): collections.OrderedDict,
        ('collections', 'defaultdict'): collections.defaultdict,
        ('builtins', 'dict'): dict,
        ('__builtin__', 'dict'): dict,
        ('torch._utils', '_rebuild_tensor_v2'): torch._utils._rebuild_tensor_v2,
        ('torch._utils', '_rebuild_parameter'): torch._utils._rebuild_parameter,
        ('torch', 'FloatStorage'): torch.FloatStorage,
        ('torch.optim.adam', 'Adam'): _Ignored,
    }

    def find_class(self, module, name):
        try:
            return self.ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f'refusing to load {module}.{name}') from None


class _strict_pickle:  # module-like object for torch.load(pickle_module=...)
    Unpickler = _StrictUnpickler
    load = staticmethod(pickle.load)
    __name__ = 'strict_pickle'


def load(name: str) -> torch.nn.Module:
    build, ck = SPECS[name]
    state = torch.load(WEIGHTS / f'{ck}_checkpoint_float32.pth.tar', map_location='cpu',
                       weights_only=False, pickle_module=_strict_pickle)
    model = build()
    model.load_state_dict(state['state_dict'] if 'state_dict' in state else state)
    if hasattr(model, 'collapse'):  # SESR: fold training-time blocks into single convs
        model.collapse()
    return model.eval()


def bicubic(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False).clamp(0, 1)


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
