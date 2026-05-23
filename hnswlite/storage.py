"""Versioned, non-pickle index storage."""
import json
import os
import tempfile
from pathlib import Path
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
    target = Path(path)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temp = Path(stream.name)
            np.savez_compressed(stream, vectors=vectors, metadata=json.dumps(meta))
        os.replace(temp, target)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def load_index(path, cls):
    from .index import Node
    with np.load(path, allow_pickle=False) as archive:
        vectors = archive["vectors"]
        meta = json.loads(archive["metadata"].item())
    if meta["version"] != FORMAT_VERSION:
        raise ValueError("unsupported index version")
    index = cls(meta["dim"], M=meta["M"], ef_construction=meta["ef_construction"],
                ef_search=meta["ef_search"], metric=meta["metric"], selection=meta["selection"])
    if vectors.ndim != 2 or vectors.shape != (len(meta["links"]), index.dim):
        raise ValueError("stored vector shape does not match metadata")
    for vector, layers in zip(vectors, meta["links"]):
        vector = index._validate_vector(vector).copy()
        vector.flags.writeable = False
        if not isinstance(layers, list) or not layers or any(
            not isinstance(layer, list) or any(type(j) is not int for j in layer)
            or len(set(layer)) != len(layer) for layer in layers
        ):
            raise ValueError("invalid stored adjacency lists")
        index.nodes.append(Node(vector, len(layers) - 1, [set(layer) for layer in layers]))
    index.entry_point = meta["entry_point"]
    index.max_level = meta["max_level"]
    index._rng.bit_generator.state = meta["rng_state"]
    index.validate_graph()
    return index
