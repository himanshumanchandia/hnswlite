"""Benchmark HNSW against exact NumPy search and optionally FAISS.

Example: python benchmarks/benchmark.py --n 10000 --dim 64 --queries 200
For the requested million-vector experiment, increase --n to 1000000.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Allow running this file directly from a source checkout without installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hnswlite import HNSW
from benchmarks.datasets import load_vectors


def exact_topk(data, queries, k):
    out = []
    for q in queries:
        distances = np.sum((data - q) ** 2, axis=1)
        out.append(np.argpartition(distances, k - 1)[:k])
    return out


def recall_at_k(predicted, truth, k):
    scores = [len(set(p[:k]) & set(t[:k])) / k for p, t in zip(predicted, truth)]
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", help="local .npy or .fvecs base vectors")
    parser.add_argument("--query-file", help="local .npy or .fvecs queries")
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=100)
    parser.add_argument("--ef-search", type=int, default=100)
    parser.add_argument("--selection", choices=["nearest", "diverse"], default="diverse")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    if min(args.n, args.dim, args.queries, args.k) < 1:
        parser.error("sizes and k must be positive")
    if bool(args.base) != bool(args.query_file):
        parser.error("provide both --base and --query-file")
    data = load_vectors(args.base)[:args.n] if args.base else rng.normal(size=(args.n, args.dim)).astype(np.float32)
    queries = load_vectors(args.query_file)[:args.queries] if args.query_file else rng.normal(size=(args.queries, args.dim)).astype(np.float32)
    args.n, args.dim = data.shape
    args.queries = len(queries)
    if queries.shape[1] != args.dim or args.k > args.n:
        parser.error("dataset dimension mismatch or k exceeds vector count")

    index = HNSW(args.dim, M=args.M, ef_construction=args.ef_construction, ef_search=args.ef_search, seed=args.seed, selection=args.selection)
    start = time.perf_counter()
    index.add_items(data)
    build_s = time.perf_counter() - start

    start = time.perf_counter()
    predicted = [index.query(q, args.k) for q in queries]
    query_s = time.perf_counter() - start
    predicted_ids = [[i for i, _ in row] for row in predicted]

    # Exact ground truth is intentionally computed after indexing and can be
    # expensive for large N. Use a representative subset for million-scale runs.
    truth_data = data
    truth_queries = queries[:min(len(queries), 200)]
    truth = exact_topk(truth_data, truth_queries, args.k)
    recall = recall_at_k(predicted_ids[:len(truth)], truth, args.k)

    print(f"vectors={args.n:,} dim={args.dim} queries={args.queries}")
    print(f"build_seconds={build_s:.3f}")
    print(f"mean_query_ms={1000 * query_s / args.queries:.3f}")
    print(f"recall@{args.k}={recall:.4f}")

    try:
        import faiss
    except ImportError:
        print("FAISS comparison skipped (install faiss-cpu to enable).")
        return
    baseline = faiss.IndexFlatL2(args.dim)
    baseline.add(data)
    start = time.perf_counter()
    baseline.search(queries, args.k)
    faiss_ms = 1000 * (time.perf_counter() - start) / args.queries
    print(f"faiss_exact_mean_query_ms={faiss_ms:.3f}")


if __name__ == "__main__":
    main()
