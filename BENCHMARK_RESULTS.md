# Local benchmark snapshot

Command run in the project checkout:

```bash
python benchmarks/benchmark.py --n 3000 --dim 32 --queries 50 --k 10
```

Observed output on the build environment:

| Measurement | Result |
|---|---:|
| Vectors | 3,000 |
| Dimensions | 32 |
| Queries | 50 |
| Index build time | 12.478 s |
| Mean query latency | 2.024 ms |
| Recall@10 | 0.9860 |
| FAISS comparison | Not run; `faiss-cpu` was not installed |

These are a small local smoke-test result, not a million-vector benchmark or a claim about other machines. Re-run the benchmark on the target hardware before publishing performance claims. The current pure-Python build path is intentionally readable and is not optimized for million-vector indexing.
