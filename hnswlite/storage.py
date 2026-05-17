"""Versioned, non-pickle index storage."""
import json
import numpy as np

FORMAT_VERSION = 1


def save_index(index, path):
    index.validate_graph()
    vectors = np.array([n.vector for n in index.nodes], dtype=np.float32).reshape(-1, index.dim)
    meta = {"version": FORMAT_VERSION, "dim": index.dim, "M": index.M,
            "ef_construction": index.ef_construction, "ef_search": index.ef_search,
            "metric": index.metric, "selection": index.selection,
            "entry_point": index.entry_point, "max_level": index.max_level,
            "rng_state": index._rng.bit_generator.state,
            "links": [[sorted(layer) for layer in n.neighbors] for n in index.nodes]}
    with open(path, "wb") as stream:
        np.savez_compressed(stream, vectors=vectors, metadata=json.dumps(meta))
