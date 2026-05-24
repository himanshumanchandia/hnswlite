"""Load local benchmark arrays, including standard fvecs datasets."""
from pathlib import Path
import numpy as np


def load_vectors(path):
    path = Path(path)
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    elif path.suffix == ".fvecs":
        raw = np.fromfile(path, dtype="<i4")
        if not raw.size or raw[0] <= 0 or raw.size % (int(raw[0]) + 1):
            raise ValueError("invalid fvecs file length or dimension")
        rows = raw.reshape(-1, int(raw[0]) + 1)
        if not np.all(rows[:, 0] == raw[0]):
            raise ValueError("inconsistent fvecs dimensions")
        values = rows[:, 1:].view("<f4")
    else:
        raise ValueError("expected .npy or .fvecs")
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("expected a nonempty matrix")
    values = np.ascontiguousarray(values, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("non-finite dataset values")
    return values
