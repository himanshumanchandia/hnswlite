"""A compact, educational implementation of HNSW for cosine or L2 search."""
from __future__ import annotations

import heapq
import math
from numbers import Integral
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass
class Node:
    vector: np.ndarray
    level: int
    neighbors: list[set[int]] = field(default_factory=list)


class HNSW:
    """Hierarchical Navigable Small World approximate nearest-neighbor index.

    IDs are insertion-order integers. Vectors are stored as float32. The index
    supports L2 distance and cosine distance (1 - cosine similarity).
    """

    def __init__(self, dim: int, *, M: int = 16, ef_construction: int = 200,
                 ef_search: int = 50, metric: str = "l2", seed: int = 42,
                 selection: str = "diverse"):
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (dim, M, ef_construction, ef_search)):
            raise ValueError("index parameters must be integers")
        if dim <= 0 or M < 2 or ef_construction < M or ef_search < 1:
            raise ValueError("Require dim>0, M>=2, ef_construction>=M, ef_search>=1")
        if metric not in {"l2", "cosine"}:
            raise ValueError("metric must be 'l2' or 'cosine'")
        self.dim = dim
        self.M = M
        self.M0 = 2 * M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.metric = metric
        if selection not in {"nearest", "diverse"}:
            raise ValueError("selection must be nearest or diverse")
        self.selection = selection
        self._rng = np.random.default_rng(seed)
        self.nodes: list[Node] = []
        self.entry_point: int | None = None
        self.max_level = -1

    def __len__(self) -> int:
        return len(self.nodes)

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        # Promote before arithmetic so finite float32 extremes cannot overflow.
        a = a.astype(np.float64, copy=False)
        b = b.astype(np.float64, copy=False)
        if self.metric == "l2":
            delta = a - b
            return float(np.dot(delta, delta))
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 1.0 if np.any(a != b) else 0.0
        return 1.0 - float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))

    def _random_level(self) -> int:
        return int(-math.log(max(float(self._rng.random()), 1e-15)) / math.log(self.M))

    def _greedy(self, query: np.ndarray, current: int, level: int) -> int:
        current_dist = self._distance(query, self.nodes[current].vector)
        changed = True
        while changed:
            changed = False
            neighbors = sorted(self.nodes[current].neighbors[level])
            for neighbor, d in zip(neighbors, self._distances(query, neighbors)):
                if d < current_dist:
                    current, current_dist, changed = neighbor, float(d), True
        return current

    def _search_layer(self, query: np.ndarray, entries: Iterable[int], ef: int,
                      level: int) -> list[tuple[float, int]]:
        visited: set[int] = set()
        candidates: list[tuple[float, int]] = []  # min heap
        best: list[tuple[float, int]] = []        # max heap via negative distance
        for entry in dict.fromkeys(entries):
            d = self._distance(query, self.nodes[entry].vector)
            heapq.heappush(candidates, (d, entry))
            heapq.heappush(best, (-d, -entry))
            visited.add(entry)
            if len(best) > ef:
                heapq.heappop(best)
        while candidates:
            dist, current = heapq.heappop(candidates)
            worst_best = -best[0][0]
            if len(best) >= ef and dist > worst_best:
                break
            neighbors = sorted(self.nodes[current].neighbors[level] - visited)
            visited.update(neighbors)
            for neighbor, d in zip(neighbors, self._distances(query, neighbors)):
                d = float(d)
                if len(best) < ef or (d, neighbor) < (-best[0][0], -best[0][1]):
                    heapq.heappush(candidates, (d, neighbor))
                    heapq.heappush(best, (-d, -neighbor))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted([(-d, -idx) for d, idx in best])

    def _select_neighbors(self, query: np.ndarray, candidates: list[tuple[float, int]],
                          limit: int) -> list[int]:
        ordered = sorted(candidates)
        if self.selection == "nearest":
            return [idx for _, idx in ordered[:limit]]
        selected, rejected = [], []
        for distance, idx in ordered:
            vector = self.nodes[idx].vector
            if all(self._distance(vector, self.nodes[j].vector) >= distance for j in selected):
                selected.append(idx)
                if len(selected) == limit:
                    break
            else:
                rejected.append(idx)
        return (selected + rejected)[:limit]

    def _connect(self, node_id: int, candidates: list[tuple[float, int]], level: int) -> None:
        limit = self.M0 if level == 0 else self.M
        selected = self._select_neighbors(self.nodes[node_id].vector, candidates, limit)
        self.nodes[node_id].neighbors[level].update(selected)
        for neighbor_id in selected:
            links = self.nodes[neighbor_id].neighbors[level]
            links.add(node_id)
            if len(links) > limit:
                ranked = sorted((self._distance(self.nodes[neighbor_id].vector,
                                                self.nodes[j].vector), j) for j in links)
                keep = set(self._select_neighbors(self.nodes[neighbor_id].vector, ranked, limit))
                links.intersection_update(keep)

    def add(self, vector: np.ndarray | list[float]) -> int:
        v = self._validate_vector(vector)
        v = v.copy()
        level = self._random_level()
        node_id = len(self.nodes)
        # Read-only vector storage prevents accidental internal mutations.
        v.flags.writeable = False
        self.nodes.append(Node(v, level, [set() for _ in range(level + 1)]))
        if self.entry_point is None:
            self.entry_point, self.max_level = node_id, level
            return node_id

        entry = self.entry_point
        for layer in range(self.max_level, level, -1):
            entry = self._greedy(v, entry, layer)
        entries = [entry]
        for layer in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(v, entries, self.ef_construction, layer)
            self._connect(node_id, candidates, layer)
            if candidates:
                entries = [candidate_id for _, candidate_id in candidates]
        if level > self.max_level:
            self.entry_point, self.max_level = node_id, level
        return node_id

    def add_items(self, vectors: np.ndarray) -> list[int]:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"expected a 2D array with shape (n, {self.dim})")
        if not np.all(np.isfinite(arr)):
            raise ValueError("batch contains non-finite values")
        return [self.add(row) for row in arr]

    def query(self, vector: np.ndarray | list[float], k: int = 10,
              *, ef_search: int | None = None) -> list[tuple[int, float]]:
        q = self._validate_vector(vector)
        if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
            raise ValueError("k must be a positive integer")
        if ef_search is not None and (isinstance(ef_search, bool) or not isinstance(ef_search, Integral) or ef_search < 1):
            raise ValueError("ef_search must be a positive integer")
        if not self.nodes:
            return []
        entry = self.entry_point
        assert entry is not None
        for layer in range(self.max_level, 0, -1):
            entry = self._greedy(q, entry, layer)
        ef = max(k, ef_search if ef_search is not None else self.ef_search)
        results = self._search_layer(q, [entry], ef, 0)
        return [(idx, dist) for dist, idx in results[:k]]

    def get_vector(self, item_id: int) -> np.ndarray:
        if isinstance(item_id, bool) or not isinstance(item_id, Integral) or not 0 <= item_id < len(self):
            raise IndexError("item ID is out of range")
        return self.nodes[item_id].vector.copy()

    def _validate_vector(self, vector):
        arr = np.asarray(vector, dtype=np.float32)
        if arr.shape != (self.dim,):
            raise ValueError(f"expected a vector with shape ({self.dim},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("vectors must contain only finite values")
        return arr

    def query_items(self, vectors, k=10, *, ef_search=None):
        """Search a matrix of queries; return one ranked list per row."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"expected query matrix with {self.dim} columns")
        if not np.all(np.isfinite(arr)):
            raise ValueError("query matrix contains non-finite values")
        return [self.query(row, k, ef_search=ef_search) for row in arr]

    def stats(self):
        """Return graph counts, degree and vector storage size."""
        level_counts = [sum(n.level >= layer for n in self.nodes)
                        for layer in range(self.max_level + 1)]
        links = [sum(len(n.neighbors[layer]) for n in self.nodes if n.level >= layer)
                 for layer in range(self.max_level + 1)]
        return {"size": len(self), "dimension": self.dim, "max_level": self.max_level,
                "nodes_per_layer": level_counts, "links_per_layer": links,
                "vector_bytes": sum(n.vector.nbytes for n in self.nodes)}

    def validate_graph(self):
        """Raise ValueError if graph structure is inconsistent."""
        if not self.nodes:
            if self.entry_point is not None or self.max_level != -1:
                raise ValueError("invalid empty graph")
            return
        if self.entry_point is None or not 0 <= self.entry_point < len(self):
            raise ValueError("invalid entry point")
        if self.max_level != max(n.level for n in self.nodes) or self.nodes[self.entry_point].level != self.max_level:
            raise ValueError("invalid maximum graph level")
        for i, node in enumerate(self.nodes):
            if len(node.neighbors) != node.level + 1:
                raise ValueError("invalid node layer count")
            for layer, links in enumerate(node.neighbors):
                if len(links) > (self.M0 if layer == 0 else self.M):
                    raise ValueError("degree exceeds limit")
                for j in links:
                    if j == i or not 0 <= j < len(self) or self.nodes[j].level < layer:
                        raise ValueError("invalid graph edge")

    def save(self, path):
        """Write the graph and vectors to a compressed NumPy archive."""
        from .storage import save_index
        save_index(self, path)

    @classmethod
    def load(cls, path):
        """Restore an index saved with save()."""
        from .storage import load_index
        return load_index(path, cls)

    def _distances(self, query, ids):
        """Compute a neighborhood's distances in one NumPy operation."""
        if not ids:
            return np.empty(0, dtype=np.float64)
        matrix = np.asarray([self.nodes[j].vector for j in ids], dtype=np.float64)
        q = np.asarray(query, dtype=np.float64)
        if self.metric == "l2":
            delta = matrix - q
            return np.einsum("ij,ij->i", delta, delta)
        norms = np.linalg.norm(matrix, axis=1)
        qnorm = np.linalg.norm(q)
        if qnorm == 0:
            return (norms != 0).astype(np.float64)
        similarity = np.divide(matrix @ q, norms * qnorm,
                               out=np.zeros(len(ids)), where=norms != 0)
        return 1 - np.clip(similarity, -1, 1)
