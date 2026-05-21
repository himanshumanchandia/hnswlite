import unittest
import numpy as np
from hnswlite import HNSW


class IndexTests(unittest.TestCase):
    def test_empty_index(self):
        self.assertEqual(HNSW(3).query([0, 0, 0]), [])

    def test_nearest_vector(self):
        index = HNSW(2, M=4, ef_construction=30, ef_search=20, seed=7)
        index.add_items([[0, 0], [10, 10], [1, 1], [20, 20]])
        self.assertEqual(index.query([0.9, 0.9], k=1)[0][0], 2)

    def test_cosine(self):
        index = HNSW(2, metric="cosine", M=4, ef_construction=20)
        index.add_items([[1, 0], [0, 1], [-1, 0]])
        self.assertEqual(index.query([0.9, 0.1], k=1)[0][0], 0)

    def test_wrong_dimension(self):
        with self.assertRaises(ValueError):
            HNSW(3).add([1, 2])

    def test_nonfinite_insert(self):
        with self.assertRaises(ValueError):
            HNSW(2).add([float("nan"), 1])

    def test_nonfinite_query(self):
        index = HNSW(2)
        index.add([0, 1])
        with self.assertRaises(ValueError):
            index.query([np.inf, 1])

    def test_reject_nested_vector(self):
        with self.assertRaises(ValueError):
            HNSW(2).add([[1, 2]])

    def test_empty_index_still_validates(self):
        with self.assertRaises(ValueError):
            HNSW(2).query([1])

    def test_invalid_search_parameters(self):
        index = HNSW(2)
        for kwargs in ({"k": 0}, {"k": 2.5}, {"ef_search": 0}):
            with self.assertRaises(ValueError):
                index.query([0, 0], **kwargs)

    def test_get_vector_is_defensive(self):
        index = HNSW(2)
        value = np.array([1, 2], dtype=np.float32)
        index.add(value)
        value[:] = 0
        index.get_vector(0)[:] = 9
        np.testing.assert_array_equal(index.get_vector(0), [1, 2])
        with self.assertRaises(IndexError):
            index.get_vector(-1)

    def test_invalid_batch_does_not_mutate_index(self):
        index = HNSW(2)
        with self.assertRaises(ValueError):
            index.add_items([[1, 2], [np.nan, 3]])
        self.assertEqual(len(index), 0)

    def test_zero_cosine_distance(self):
        index = HNSW(2, metric="cosine")
        index.add_items([[0, 0], [1, 0]])
        self.assertEqual(index.query([0, 0], 2), [(0, 0.0), (1, 1.0)])

    def test_large_vectors_have_finite_distance(self):
        index = HNSW(2)
        index.add([1e30, 0])
        self.assertTrue(np.isfinite(index.query([-1e30, 0])[0][1]))

    def test_duplicate_vectors_tie_by_id(self):
        index = HNSW(2, M=4)
        index.add_items(np.zeros((6, 2)))
        self.assertEqual(index.query([0, 0], 3), [(0, 0.0), (1, 0.0), (2, 0.0)])

    def test_diverse_selection_keeps_different_directions(self):
        index = HNSW(2, M=2, selection="diverse")
        index.add_items([[1, 0], [2, 0], [0, 3]])
        self.assertEqual(index._select_neighbors(np.zeros(2), [(1, 0), (4, 1), (9, 2)], 2), [0, 2])

    def test_degree_limits(self):
        index = HNSW(4, M=3, ef_construction=20)
        index.add_items(np.random.default_rng(4).normal(size=(80, 4)))
        for node in index.nodes:
            for level, links in enumerate(node.neighbors):
                self.assertLessEqual(len(links), 6 if level == 0 else 3)

    def test_batch_query_matches_individual_search(self):
        index = HNSW(2)
        index.add_items([[0, 1], [2, 3], [4, 5]])
        q = [[0, 0], [3, 3]]
        self.assertEqual(index.query_items(q, 2), [index.query(row, 2) for row in q])

    def test_stats(self):
        index = HNSW(3)
        index.add_items(np.ones((4, 3)))
        stats = index.stats()
        self.assertEqual(stats["nodes_per_layer"][0], 4)
        self.assertEqual(stats["vector_bytes"], 48)

    def test_graph_validation_detects_self_loop(self):
        index = HNSW(2)
        index.add([1, 2])
        index.validate_graph()
        index.nodes[0].neighbors[0].add(0)
        with self.assertRaises(ValueError):
            index.validate_graph()

    def test_vectorized_distances_match_scalar(self):
        for metric in ("l2", "cosine"):
            index = HNSW(2, metric=metric)
            index.add_items([[0, 0], [1, 2], [-1, -2]])
            for q in ([0, 0], [4, 3]):
                query = np.asarray(q)
                np.testing.assert_allclose(index._distances(query, [0, 1, 2]),
                    [index._distance(query, n.vector) for n in index.nodes], atol=1e-12)
