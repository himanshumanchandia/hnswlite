import tempfile
import unittest
from pathlib import Path
import numpy as np
from hnswlite import HNSW


class StorageTests(unittest.TestCase):
    def test_roundtrip_and_append(self):
        index = HNSW(4, M=4, ef_construction=32, seed=11)
        data = np.random.default_rng(8).normal(size=(50, 4))
        index.add_items(data)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.npz"
            index.save(path)
            loaded = HNSW.load(path)
            self.assertEqual(index.query_items(data[:8], 5), loaded.query_items(data[:8], 5))
            self.assertEqual(index.stats(), loaded.stats())
            index.add([1, 2, 3, 4])
            loaded.add([1, 2, 3, 4])
            self.assertEqual(index.stats(), loaded.stats())
            self.assertEqual(index.query([1, 2, 3, 4]), loaded.query([1, 2, 3, 4]))

    def test_empty_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.npz"
            HNSW(2).save(path)
            self.assertEqual(len(HNSW.load(path)), 0)
