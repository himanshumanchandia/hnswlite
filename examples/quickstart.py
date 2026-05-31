"""Build a small index, query it, and reload the same graph."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hnswlite import HNSW

def main():
    vectors = np.random.default_rng(7).normal(size=(300, 16)).astype(np.float32)
    index = HNSW(16, M=8, ef_construction=50, ef_search=40)
    index.add_items(vectors)
    results = index.query(vectors[13], k=5)
    print("Nearest IDs:", [item for item, _ in results])
    print("Graph:", index.stats())
    with TemporaryDirectory() as directory:
        path = Path(directory) / "vectors.npz"
        index.save(path)
        restored = HNSW.load(path)
        assert restored.query(vectors[13], k=5) == results
        print("Reload produced identical results.")

if __name__ == "__main__":
    main()
