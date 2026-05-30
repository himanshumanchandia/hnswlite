import unittest
import numpy as np
from hnswlite import HNSW
from benchmarks.benchmark import exact_topk, recall_at_k


class RecallTests(unittest.TestCase):
    def test_seeded_graph_recall(self):
        rng = np.random.default_rng(17)
        data = rng.normal(size=(250, 12)).astype(np.float32)
        queries = rng.normal(size=(20, 12)).astype(np.float32)
        index = HNSW(12, M=8, ef_construction=50, ef_search=60, seed=17)
        index.add_items(data)
        index.validate_graph()
        predicted = [[i for i, _ in row] for row in index.query_items(queries, 10)]
        self.assertGreaterEqual(recall_at_k(predicted, exact_topk(data, queries, 10), 10), 0.9)

    def test_recall_metric_known_overlap(self):
        self.assertEqual(recall_at_k([[0, 1], [2, 4]], [[0, 2], [2, 4]], 2), .75)
