"""Benchmark HNSW against exact NumPy search and optionally FAISS.

Example: python benchmarks/benchmark.py --n 10000 --dim 64 --queries 200
For the requested million-vector experiment, increase --n to 1000000.
"""
import argparse
import json
import platform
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
    parser.add_argument("--output", type=Path, help="write JSON benchmark report")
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

    samples, predicted = [], []
    for q in queries:
        start = time.perf_counter()
        predicted.append(index.query(q, args.k))
        samples.append(1000 * (time.perf_counter() - start))
    query_s = sum(samples) / 1000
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
    result = {"vectors": args.n, "dimension": args.dim, "queries": args.queries,
              "k": args.k, "M": args.M, "ef_construction": args.ef_construction,
              "ef_search": args.ef_search, "selection": args.selection, "seed": args.seed,
              "dataset": str(args.base or "synthetic Gaussian"), "build_seconds": build_s,
              "mean_query_ms": float(np.mean(samples)), "p50_query_ms": float(np.median(samples)),
              "p95_query_ms": float(np.percentile(samples, 95)), "recall": recall,
              "ground_truth_queries": len(truth), "python": platform.python_version(),
              "numpy": np.__version__, "platform": platform.platform(), "graph": index.stats()}
    print(f"p95_query_ms={result['p95_query_ms']:.3f}")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    try:
        import faiss
    except ImportError:
        print("FAISS comparison skipped (install faiss-cpu to enable).")
        return
    faiss.omp_set_num_threads(1)
    exact = faiss.IndexFlatL2(args.dim)
    exact.add(data)
    approx = faiss.IndexHNSWFlat(args.dim, args.M)
    approx.hnsw.efConstruction = args.ef_construction
    approx.hnsw.efSearch = args.ef_search
    start = time.perf_counter()
    approx.add(data)
    faiss_build = time.perf_counter() - start

    def measure(baseline):
        predictions, durations = [], []
        for row in queries:
            start = time.perf_counter()
            _, ids = baseline.search(row.reshape(1, -1), args.k)
            durations.append(1000 * (time.perf_counter() - start))
            predictions.append(ids[0])
        return {"mean_query_ms": float(np.mean(durations)),
                "p95_query_ms": float(np.percentile(durations, 95)),
                "recall": recall_at_k(predictions[:len(truth)], truth, args.k)}

    result["faiss_version"] = faiss.__version__
    result["faiss_exact"] = measure(exact)
    result["faiss_hnsw"] = {"build_seconds": faiss_build, **measure(approx)}
    print(json.dumps({"faiss_exact": result["faiss_exact"], "faiss_hnsw": result["faiss_hnsw"]}, indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
