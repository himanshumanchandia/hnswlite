"""Measure recall-latency tradeoffs at several ef_search settings."""
import argparse
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hnswlite import HNSW
from benchmarks.benchmark import exact_topk, recall_at_k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--ef", type=int, nargs="+", default=[10, 25, 50, 100])
    args = parser.parse_args()
    if args.n < 10 or min(args.dim, args.queries, *args.ef) <= 0:
        parser.error("need at least 10 vectors and positive parameters")
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(args.n, args.dim)).astype(np.float32)
    queries = rng.normal(size=(args.queries, args.dim)).astype(np.float32)
    truth = exact_topk(vectors, queries, 10)
    index = HNSW(args.dim, ef_construction=64)
    index.add_items(vectors)
    print("ef_search,recall_at_10,mean_ms")
    for ef in args.ef:
        start = time.perf_counter()
        results = index.query_items(queries, 10, ef_search=ef)
        mean_ms = (time.perf_counter() - start) * 1000 / len(queries)
        ids = [[i for i, _ in row] for row in results]
        print(f"{ef},{recall_at_k(ids, truth, 10):.4f},{mean_ms:.4f}")


if __name__ == "__main__":
    main()
