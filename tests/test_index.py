import numpy as np
import pytest
from hnswlite import HNSW


def test_empty_index_returns_no_results():
    index = HNSW(3)
    assert index.query([0, 0, 0]) == []


def test_nearest_vector_is_found():
    data = np.array([[0, 0], [10, 10], [1, 1], [20, 20]], dtype=np.float32)
    index = HNSW(2, M=4, ef_construction=30, ef_search=20, seed=7)
    index.add_items(data)
    ids = [item_id for item_id, _ in index.query([0.9, 0.9], k=1)]
    assert ids == [2]


def test_cosine_metric():
    index = HNSW(2, metric="cosine", M=4, ef_construction=20, seed=3)
    index.add_items(np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32))
    ids = [i for i, _ in index.query([0.9, 0.1], k=1)]
    assert ids == [0]


def test_rejects_wrong_dimension():
    index = HNSW(3)
    with pytest.raises(ValueError):
        index.add([1, 2])


def test_rejects_non_finite_values():
    index = HNSW(2)
    with pytest.raises(ValueError):
        index.add([float("nan"), 1])
