"""Lossless optional solid containers; legacy NPZ reading remains unchanged.

Only explicitly versioned producers write ``.npz.xz``. The stored NPZ contains
the original arrays, including their dtype, shape, order and float bit patterns.
"""
from contextlib import contextmanager
import io
import lzma
from pathlib import Path

import numpy as np


def save_solid_npz(path, **arrays):
    """Write one ZIP_STORED NPZ inside an XZ level-1 stream, exclusively."""
    path = Path(path)
    if not path.name.endswith('.npz.xz'):
        raise ValueError('solid NPZ requires an explicit .npz.xz filename')
    if any(np.asanyarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError('object arrays are not supported in physical evidence')
    stored = io.BytesIO()
    np.savez(stored, **arrays)
    packed = lzma.compress(stored.getvalue(), preset=1)
    with path.open('xb') as stream:
        stream.write(packed)


@contextmanager
def load_npz(path):
    """Read original NPZ or its explicitly named lossless solid wrapper."""
    path = Path(path)
    source = (io.BytesIO(lzma.decompress(path.read_bytes()))
              if path.name.endswith('.npz.xz') else path)
    with np.load(source, allow_pickle=False) as arrays:
        yield arrays
