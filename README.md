# hnswlite

A compact educational implementation of Hierarchical Navigable Small World
(HNSW) approximate nearest-neighbor search, built from scratch in Python and
NumPy. An index stores float32 vectors and traverses a graph instead of
scanning every vector for each query.

## Install and run

Requires Python 3.10+ and NumPy.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/quickstart.py
```

## Quick start

```python
import numpy as np
from hnswlite import HNSW

vectors = np.random.default_rng(7).normal(size=(300, 16)).astype(np.float32)
index = HNSW(dim=16, M=8, ef_construction=50, ef_search=40)
ids = index.add_items(vectors)
print(index.query(vectors[13], k=5))  # (ID, squared L2 distance)
print(index.query_items(vectors[:3], k=5))
print(index.stats())

index.save("vectors.npz")
restored = HNSW.load("vectors.npz")
assert restored.query(vectors[13]) == index.query(vectors[13])
```

## How it works

1. Sample a geometric random level for each inserted vector.
2. Descend the upper layers by greedily moving closer to the new vector.
3. Search each remaining layer with a bounded candidate heap.
4. Connect to locally diverse neighbors; prune overloaded adjacency lists.
5. For queries, descend from the entry point and perform best-first search
   at the base layer, returning the closest candidates.

The distance functions support squared L2 and cosine distance
(0 for two zero vectors, 1 for a single zero vector). Neighborhood distance
batches use NumPy. A fixed seed and deterministic tie ordering make results
reproducible.

| Option | Effect |
|---|---|
| M | Upper-layer degree limit; base layer allows 2M |
| ef_construction | Insertion candidate budget |
| ef_search | Query candidate budget; effective value is at least k |
| selection | Diverse or nearest-first neighbor selection |
| metric | l2 or cosine |

Higher budgets generally trade more computation for better recall. Graph links
are directed after pruning. IDs are contiguous insertion-order integers.

## Benchmarks

```bash
python benchmarks/benchmark.py --n 1000 --dim 32 --queries 50 --M 8 --ef-construction 50 --ef-search 50 --output results.json
python benchmarks/sweep.py --n 1000 --dim 32 --queries 50
```

Recall@k is the mean fraction of true nearest neighbors retrieved, using a
NumPy exact search for ground truth. The first 200 queries are used for
ground truth when more are provided. Latency is measured per query rather
than dividing a batch search time.

Install optional FAISS support with `python -m pip install -e ".[benchmark]"`.
The harness then compares FAISS IndexFlatL2 and IndexHNSWFlat using one thread
and matching M/ef settings. Different implementations have different graph
construction and pruning details, so equal settings do not imply equal recall.

To benchmark public SIFT-style vector data obtained separately, supply local
fvecs base and query files (or NPY matrices):

```bash
python benchmarks/benchmark.py --base sift_base.fvecs --query-file sift_query.fvecs --n 10000 --queries 100 --output sift-results.json
```

Only datasets actually tested should be reported as measured results. See
[BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) for the verified local run.
Million-vector runs can be slow and memory-intensive; this is not a performance
claim or production index.

## Limitations

- Single-threaded Python graph traversal; no deletion or concurrent writes.
- In-memory Python adjacency sets incur substantial overhead.
- Persistence stores a versioned JSON adjacency structure and NumPy vector
  matrix without pickle; only open trusted index files.
- Approximate graph search may miss true nearest neighbors.
- FAISS is optional; public dataset files are not bundled.

## License

MIT. See LICENSE.
