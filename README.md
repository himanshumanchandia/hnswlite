# hnswlite

A compact, readable implementation of **Hierarchical Navigable Small World (HNSW)** approximate nearest-neighbor search in Python and NumPy.

> Status: educational implementation. It is designed to make the core graph-search ideas understandable, not to replace production vector databases. Benchmark numbers must be generated on the machine running the benchmark.

## Features

- Multi-layer proximity graph with randomized node levels
- Greedy navigation through upper layers
- Best-first candidate search at the base layer
- Incremental insertion and configurable `M`, `ef_construction`, and `ef_search`
- Squared L2 and cosine distance
- Reproducible random-level generation via a seed
- Unit tests and a benchmark against exact search, with optional FAISS timing

## Install

```bash
git clone https://github.com/YOUR_USERNAME/hnswlite.git
cd hnswlite
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[test,benchmark]"
```

For a minimal install, use `pip install -e .`. FAISS is optional; on some platforms its package availability may vary.

## Quick start

```python
import numpy as np
from hnswlite import HNSW

vectors = np.random.default_rng(7).normal(size=(5_000, 64)).astype(np.float32)
index = HNSW(dim=64, M=16, ef_construction=200, ef_search=80, metric="l2")
index.add_items(vectors)

query = vectors[17] + 0.01
for item_id, distance in index.query(query, k=10):
    print(item_id, distance)
```

IDs are assigned in insertion order. Distances are squared L2 values for `metric="l2"` and `1 - cosine_similarity` for `metric="cosine"`.

## Parameters

| Parameter | Meaning | Typical trade-off |
|---|---|---|
| `M` | Maximum neighbors retained per node on upper layers | Higher values use more memory and can improve recall |
| `ef_construction` | Candidate-list size during insertion | Higher values generally improve graph quality but slow building |
| `ef_search` | Default candidate-list size during queries | Higher values generally improve recall but increase latency |
| `metric` | `l2` or `cosine` | Must match the intended similarity measure |

The implementation uses a simplified nearest-first neighbor selection policy. Production HNSW implementations commonly use a diversity heuristic when pruning connections, along with optimized memory layouts and vectorized distance calculations. Those differences matter for large-scale performance.

## Tests

```bash
pytest -q
```

## Benchmark

```bash
python benchmarks/benchmark.py --n 10000 --dim 64 --queries 200 --k 10
```

Scale up with `--n 100000` or `--n 1000000`. Exact ground-truth calculation is quadratic in the number of vectors and can become expensive, so use a representative query subset for very large datasets. The script prints build time, mean query latency, and recall@k. If `faiss-cpu` is installed, it also reports exact FAISS query latency.

For a fair comparison, record the CPU, RAM, Python/NumPy/FAISS versions, vector count, dimensions, metric, and all HNSW parameters. Compare approximate HNSW recall against exact ground truth; comparing HNSW only with FAISS `IndexFlatL2` latency is not an apples-to-apples approximate-index comparison. A stronger follow-up experiment is to compare with FAISS `IndexHNSWFlat` using matched graph/search parameters.

## Limitations

- In-memory index; no persistence or deletion API yet.
- Single-threaded Python implementation.
- Simplified neighbor selection and no SIMD acceleration.
- Intended as an algorithm-learning project, not a production database.

## License

MIT. See `LICENSE`.
