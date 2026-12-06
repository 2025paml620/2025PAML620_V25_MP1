"""
A small HNSW index (Malkov & Yashunin, 2018) in NumPy, for Task 5(b).

Written for this project because the compiled HNSW packages (hnswlib, FAISS)
cannot be loaded on the benchmark machine. Vectors are L2-normalised and the
distance is cosine distance, 1 - dot(a, b).

Structure
  * Each node gets a random level  floor(-ln(U) * mL),  mL = 1 / ln(M).
  * Level 0 keeps up to M0 = 2*M links per node; higher levels keep up to M.
  * Insert: greedy descent (ef = 1) from the entry point down to the node's
    level, then a beam search with ef_construction on each lower level; the
    neighbours are chosen with the "heuristic" rule (keep a candidate only if
    it is closer to the new node than to every neighbour already kept), and
    each neighbour's list is pruned back to its maximum with the same rule.
  * Query: greedy descent to level 1, then a beam search with ef_search on
    level 0; return the k closest.
"""

import heapq
import math

import numpy as np


class HNSWIndex:
    def __init__(self, dim, max_elements, M=16, ef_construction=100, seed=25):
        if M < 2:
            raise ValueError("M must be at least 2")
        self.dim = int(dim)
        self.M = int(M)
        self.M0 = 2 * int(M)
        self.ef_construction = int(ef_construction)
        self.mL = 1.0 / math.log(self.M)
        self.rng = np.random.default_rng(seed)
        self.vectors = np.zeros((int(max_elements), self.dim), dtype=np.float32)
        self.count = 0
        self.levels = []
        # links[level] maps node id -> list of neighbour ids
        self.links = [dict()]
        self.entry_point = None
        self.max_level = -1
        self.ef_search = 50
        self.distance_evaluations = 0

    # ---------------------------------------------------------------- helpers
    def _distances(self, query, ids):
        self.distance_evaluations += len(ids)
        return 1.0 - self.vectors[ids] @ query

    def _search_layer(self, query, entry_points, ef, level):
        """Beam search on one level. Returns a list of (distance, id), closest first."""
        visited = set(entry_points)
        dists = self._distances(query, list(entry_points))
        candidates = [(float(d), node) for d, node in zip(dists, entry_points)]
        heapq.heapify(candidates)
        results = [(-d, node) for d, node in candidates]  # max-heap by distance
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)
        layer = self.links[level]

        while candidates:
            dist, node = heapq.heappop(candidates)
            if dist > -results[0][0] and len(results) >= ef:
                break
            fresh = [n for n in layer.get(node, ()) if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            neighbour_dists = self._distances(query, fresh)
            worst = -results[0][0]
            for d, n in zip(neighbour_dists.tolist(), fresh):
                if len(results) < ef or d < worst:
                    heapq.heappush(candidates, (d, n))
                    heapq.heappush(results, (-d, n))
                    if len(results) > ef:
                        heapq.heappop(results)
                    worst = -results[0][0]
        return sorted((-d, n) for d, n in results)

    def _select_heuristic(self, base_vector, candidates, limit):
        """candidates: list of (distance_to_base, id) sorted ascending."""
        if len(candidates) <= 1:
            return [n for _, n in candidates]
        ids = [n for _, n in candidates]
        vecs = self.vectors[ids]
        gram = vecs @ vecs.T  # pairwise similarity among candidates
        selected = []
        for i, (dist, node) in enumerate(candidates):
            # Keep it only if it is closer to the base than to any kept neighbour.
            if all((1.0 - gram[i, j]) > dist for j in selected):
                selected.append(i)
                if len(selected) >= limit:
                    break
        return [ids[i] for i in selected]

    def _shrink(self, node, level):
        limit = self.M0 if level == 0 else self.M
        neighbours = self.links[level][node]
        if len(neighbours) <= limit:
            return
        dists = 1.0 - self.vectors[neighbours] @ self.vectors[node]
        ordered = sorted(zip(dists.tolist(), neighbours))
        self.links[level][node] = self._select_heuristic(
            self.vectors[node], ordered, limit
        )

    # ------------------------------------------------------------------- API
    def add(self, vector):
        node = self.count
        if node >= len(self.vectors):
            raise IndexError("index is full")
        self.vectors[node] = vector
        self.count += 1
        level = int(-math.log(max(self.rng.random(), 1e-12)) * self.mL)
        self.levels.append(level)
        while len(self.links) <= level:
            self.links.append(dict())
        for lvl in range(level + 1):
            self.links[lvl][node] = []

        if self.entry_point is None:
            self.entry_point, self.max_level = node, level
            return node

        query = self.vectors[node]
        entry = [self.entry_point]
        for lvl in range(self.max_level, level, -1):
            entry = [self._search_layer(query, entry, 1, lvl)[0][1]]

        for lvl in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(query, entry, self.ef_construction, lvl)
            found = [(d, n) for d, n in found if n != node]
            neighbours = self._select_heuristic(query, found, self.M)
            self.links[lvl][node] = list(neighbours)
            for n in neighbours:
                self.links[lvl][n].append(node)
                self._shrink(n, lvl)
            entry = [n for _, n in found] or entry

        if level > self.max_level:
            self.entry_point, self.max_level = node, level
        return node

    def add_items(self, vectors):
        for vector in vectors:
            self.add(vector)

    def knn_query(self, query, k=5, ef_search=None):
        ef = max(int(ef_search or self.ef_search), k)
        query = np.asarray(query, dtype=np.float32)
        entry = [self.entry_point]
        for lvl in range(self.max_level, 0, -1):
            entry = [self._search_layer(query, entry, 1, lvl)[0][1]]
        found = self._search_layer(query, entry, ef, 0)
        return [n for _, n in found[:k]], [d for d, _ in found[:k]]

    def link_count(self):
        return sum(len(v) for layer in self.links for v in layer.values())

    def memory_bytes(self):
        """Measured payload: float32 vectors + 4-byte neighbour ids."""
        return self.count * self.dim * 4 + self.link_count() * 4
