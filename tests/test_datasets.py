import unittest
import tempfile
from pathlib import Path
import numpy as np
from benchmarks.datasets import load_vectors


class DatasetTests(unittest.TestCase):
    def test_fvecs_and_npy(self):
        with tempfile.TemporaryDirectory() as tmp:
            x = np.array([[1.5, -2], [3, 4]], dtype="<f4")
            f = Path(tmp) / "sample.fvecs"
            np.column_stack((np.full(2, 2, dtype="<i4"), x.view("<i4"))).astype("<i4").tofile(f)
            np.testing.assert_array_equal(load_vectors(f), x)
            p = Path(tmp) / "sample.npy"
            np.save(p, x)
            np.testing.assert_array_equal(load_vectors(p), x)
