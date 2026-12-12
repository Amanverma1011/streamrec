"""Feature store: offline (batch) features + online (streaming) features.

Offline features are recomputed by the batch job from the training log:
item popularity, item genre vector, user genre affinity, user activity.
Online features update on every event: the user's live session (recent items,
session genre profile) and their full history for seen-filtering.

``vector()`` assembles the ranking feature vector for one (user, candidate)
pair. Training and serving call the same function, which prevents
training/serving skew.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

FEATURES = [
    "als_score",          # user·item embedding dot product
    "covisit_score",      # co-visitation strength from the live session
    "popularity",         # time-decayed popularity
    "genre_affinity",     # long-term user taste · item genres
    "session_genre",      # current session's genres · item genres
    "user_activity",      # log(1 + #events), lets the ranker trust personal signals more for heavy users
    "src_als", "src_covisit", "src_popular",  # which candidate generators proposed it
]


class FeatureStore:
    def __init__(self, item_genre: np.ndarray, session_len: int = 5) -> None:
        self.item_genre = item_genre
        self.session_len = session_len
        self.history: dict[int, list[int]] = defaultdict(list)
        self.session: dict[int, deque] = defaultdict(lambda: deque(maxlen=session_len))
        self.genre_counts: dict[int, np.ndarray] = {}

    # ----- offline batch materialisation -----
    def load_history(self, events: np.ndarray) -> None:
        for u, i, *_ in events:
            self.record(int(u), int(i))

    # ----- online update (called per event) -----
    def record(self, user: int, item: int) -> None:
        self.history[user].append(item)
        self.session[user].append(item)
        gc = self.genre_counts.get(user)
        if gc is None:
            gc = self.genre_counts[user] = np.zeros(self.item_genre.shape[1], dtype=np.float32)
        gc += self.item_genre[item]

    def seen(self, user: int) -> set[int]:
        return set(self.history.get(user, ()))

    def genre_affinity(self, user: int) -> np.ndarray:
        gc = self.genre_counts.get(user)
        if gc is None or gc.sum() == 0:
            return np.zeros(self.item_genre.shape[1], dtype=np.float32)
        return gc / gc.sum()

    def session_genres(self, user: int) -> np.ndarray:
        s = self.session.get(user)
        if not s:
            return np.zeros(self.item_genre.shape[1], dtype=np.float32)
        v = self.item_genre[list(s)].sum(0)
        return v / v.sum()

    def vector(self, user: int, item: int, als: float, covisit: float, pop: float, sources: set[str]) -> np.ndarray:
        g = self.item_genre[item]
        gn = g / (g.sum() or 1)
        return np.array([
            als,
            np.log1p(covisit),
            pop,
            float(self.genre_affinity(user) @ gn),
            float(self.session_genres(user) @ gn),
            np.log1p(len(self.history.get(user, ()))),
            "als" in sources, "covisit" in sources, "popular" in sources,
        ], dtype=np.float32)
