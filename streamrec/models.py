"""Retrieval models: implicit-feedback ALS, item co-visitation, popularity.

ALS (Hu, Koren & Volinsky 2008) factorises the binary preference matrix with
confidence weights c = 1 + alpha * r. It produces the user and item embeddings
used for ANN retrieval, the same role as the two towers in a two-tower model.
Each half-step is a closed-form ridge regression, so training is fast and
deterministic.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


class ImplicitALS:
    def __init__(self, factors: int = 32, reg: float = 0.1, alpha: float = 20.0, iterations: int = 12, seed: int = 0) -> None:
        self.factors, self.reg, self.alpha, self.iterations, self.seed = factors, reg, alpha, iterations, seed
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def fit(self, n_users: int, n_items: int, events: np.ndarray) -> ImplicitALS:
        rng = np.random.default_rng(self.seed)
        U = rng.normal(0, 0.01, (n_users, self.factors))
        V = rng.normal(0, 0.01, (n_items, self.factors))
        by_user: dict[int, list[int]] = defaultdict(list)
        by_item: dict[int, list[int]] = defaultdict(list)
        for u, i, *_ in events:
            by_user[int(u)].append(int(i))
            by_item[int(i)].append(int(u))
        for _ in range(self.iterations):
            U = self._half_step(U, V, by_user)
            V = self._half_step(V, U, by_item)
        self.user_factors, self.item_factors = U.astype(np.float32), V.astype(np.float32)
        return self

    def _half_step(self, X: np.ndarray, Y: np.ndarray, rows: dict[int, list[int]]) -> np.ndarray:
        YtY = Y.T @ Y
        lam = self.reg * np.eye(self.factors)
        X = X.copy()
        for r in range(X.shape[0]):
            idx = rows.get(r)
            if not idx:
                X[r] = 0
                continue
            Yi = Y[idx]
            c = 1 + self.alpha
            # (YtY + Yi^T (C-I) Yi + λI) x = Yi^T C p   with p = 1 on observed items
            A = YtY + (c - 1) * Yi.T @ Yi + lam
            b = c * Yi.sum(0)
            X[r] = np.linalg.solve(A, b)
        return X

    def fold_in(self, item_ids: list[int], weights: list[float] | None = None) -> np.ndarray:
        """Embed a user from interactions alone (new users / live sessions) with one solve."""
        V = self.item_factors
        if not item_ids:
            return np.zeros(self.factors, dtype=np.float32)
        w = np.asarray(weights if weights is not None else [1.0] * len(item_ids))
        Yi = V[item_ids]
        c = 1 + self.alpha * w
        A = V.T @ V + (Yi.T * (c - 1)) @ Yi + self.reg * np.eye(self.factors)
        b = (Yi.T * c).sum(1)
        return np.linalg.solve(A, b).astype(np.float32)


class CoVisitation:
    """Item-to-item counts of 'watched B within ``window`` events after A' (session signal)."""

    def __init__(self, window: int = 3) -> None:
        self.window = window
        self.counts: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

    def fit(self, events: np.ndarray) -> CoVisitation:
        last: dict[int, list[int]] = defaultdict(list)
        for u, i, *_ in events:
            self.update(int(u), int(i), last)
        return self

    def update(self, user: int, item: int, history: dict[int, list[int]]) -> None:
        h = history[user]
        for dist, prev in enumerate(reversed(h[-self.window:]), start=1):
            w = 1.0 / dist
            self.counts[prev][item] += w
            self.counts[item][prev] += w * 0.5
        h.append(item)

    def neighbours(self, item: int, k: int = 20) -> list[tuple[int, float]]:
        row = self.counts.get(item)
        if not row:
            return []
        return sorted(row.items(), key=lambda kv: kv[1], reverse=True)[:k]


class Popularity:
    """Time-decayed popularity (half-life in event-time units) for trending + cold start."""

    def __init__(self, half_life: float = 20_000) -> None:
        self.half_life = half_life
        self.scores: np.ndarray | None = None

    def fit(self, n_items: int, events: np.ndarray) -> Popularity:
        now = events[:, 2].max()
        decay = np.power(0.5, (now - events[:, 2]) / self.half_life)
        self.scores = np.bincount(events[:, 1], weights=decay, minlength=n_items)
        self.scores = self.scores / (self.scores.max() or 1)
        return self
