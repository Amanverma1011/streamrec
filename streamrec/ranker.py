"""Second-stage ranker: L2-regularised logistic regression on standardised features.

Deliberately simple, so it's fast (one dot product per candidate), calibrated
(outputs a click probability) and interpretable (per-feature contributions are
shown as explanations). A GBDT or DCN slots in behind the same ``score``
interface.
"""
from __future__ import annotations

import numpy as np


class LogisticRanker:
    def __init__(self, l2: float = 1e-3, lr: float = 0.5, epochs: int = 300) -> None:
        self.l2, self.lr, self.epochs = l2, lr, epochs
        self.w: np.ndarray | None = None
        self.b = 0.0
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRanker:
        self.mu = X.mean(0)
        self.sigma = X.std(0) + 1e-6
        Z = (X - self.mu) / self.sigma
        n, d = Z.shape
        w, b = np.zeros(d), 0.0
        pos_w = (len(y) - y.sum()) / max(y.sum(), 1)  # balance classes
        sw = np.where(y == 1, pos_w, 1.0)
        sw = sw / sw.mean()
        for _ in range(self.epochs):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = (p - y) * sw
            w -= self.lr * (Z.T @ g / n + self.l2 * w)
            b -= self.lr * g.mean()
        self.w, self.b = w, b
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sigma
        return 1 / (1 + np.exp(-(Z @ self.w + self.b)))

    def contributions(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mu) / self.sigma) * self.w

    def auc(self, X: np.ndarray, y: np.ndarray) -> float:
        s = self.score(X)
        order = np.argsort(s)
        ranks = np.empty(len(s))
        ranks[order] = np.arange(1, len(s) + 1)
        pos = y == 1
        n_pos, n_neg = pos.sum(), (~pos).sum()
        return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
