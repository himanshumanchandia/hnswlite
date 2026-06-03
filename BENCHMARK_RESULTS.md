# Reproducible benchmark results

Benchmark measured in December 2026.

## Local synthetic dataset

```bash
python benchmarks/benchmark.py --n 1000 --dim 32 --queries 50 --M 8 --ef-construction 50 --ef-search 50 --output results.json
```

| Metric | Observed value |
|---|---:|
| Vectors | 1,000 |
| Dimensions | 32 |
| Queries | 50 |
| Build time | 4.266 s |
| Mean query latency | 0.701 ms |
| p95 query latency | 0.824 ms |
| Recall@10 | 0.984 |

The dataset is seeded Gaussian data, not a public million-vector dataset.
The JSON report in this directory records runtime and parameter details.

## Search breadth experiment

```bash
python benchmarks/sweep.py --n 500 --dim 16 --queries 20
```

| ef_search | Recall@10 | Mean latency (ms) |
|---:|---:|---:|
| 10 | 0.970 | 0.4956 |
| 25 | 0.995 | 0.7773 |
| 50 | 1.000 | 1.3828 |
| 100 | 1.000 | 1.7295 |

These are machine-specific measurements, not universal performance bounds.

## Limitations

FAISS installation timed out in the build environment, so its comparison
was not executed. The CLI supports optional FAISS flat and HNSW comparisons
and local public datasets, but neither public dataset results nor
million-vector performance have been verified. No FAISS performance ratio
is claimed.
