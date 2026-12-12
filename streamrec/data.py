"""Synthetic but structured interaction data.

Users have latent taste vectors over genres plus a popularity bias; items have
1-2 genres, a quality score and a release time. Interactions are sampled from a
softmax over (taste · item genres + quality + popularity) and include session
structure (a user's consecutive picks tend to stay in a genre), so co-visitation
and sequence signals are real, not noise. Deterministic for a given seed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Thriller", "Romance", "Animation", "Documentary", "Horror", "Fantasy"]

_ADJ = ["Silent", "Neon", "Broken", "Golden", "Last", "Hidden", "Crimson", "Electric", "Lost", "Midnight", "Paper", "Iron",
        "Velvet", "Burning", "Frozen", "Wild", "Hollow", "Quiet", "Distant", "Savage", "Glass", "Secret", "Lucky", "Final"]
_NOUN = ["Harbor", "Orbit", "Garden", "Signal", "Empire", "River", "Protocol", "Summer", "Machine", "Kingdom", "Letter",
         "Frontier", "Circus", "Witness", "Horizon", "Engine", "Theory", "Island", "Station", "Echo", "Mirror", "Code", "Road"]


@dataclass
class Item:
    id: int
    title: str
    genres: list[str]
    year: int
    quality: float


@dataclass
class Dataset:
    items: list[Item]
    n_users: int
    events: np.ndarray        # (n, 3): user, item, timestamp — sorted by time
    item_genre: np.ndarray    # (n_items, n_genres) multi-hot
    user_taste: np.ndarray    # (n_users, n_genres) ground-truth (for analysis only)

    def split(self, test_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
        """Temporal split: last ``test_frac`` of each user's history is test (no leakage from the future)."""
        train, test = [], []
        for u in range(self.n_users):
            ev = self.events[self.events[:, 0] == u]
            cut = max(1, int(len(ev) * (1 - test_frac)))
            train.append(ev[:cut])
            test.append(ev[cut:])
        return np.vstack(train), np.vstack([t for t in test if len(t)])


def generate(n_users: int = 1500, n_items: int = 400, events_per_user: tuple[int, int] = (15, 60), seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    g = len(GENRES)
    titles = set()
    items: list[Item] = []
    item_genre = np.zeros((n_items, g), dtype=np.float32)
    for i in range(n_items):
        while True:
            t = f"The {rng.choice(_ADJ)} {rng.choice(_NOUN)}" if rng.random() < 0.35 else f"{rng.choice(_ADJ)} {rng.choice(_NOUN)}"
            if t not in titles:
                titles.add(t)
                break
        k = 1 if rng.random() < 0.55 else 2
        gs = rng.choice(g, size=k, replace=False)
        item_genre[i, gs] = 1.0
        items.append(Item(i, t, [GENRES[j] for j in gs], int(rng.integers(1985, 2027)), float(rng.beta(2, 2))))
    quality = np.array([it.quality for it in items])
    popularity = rng.pareto(1.5, n_items)
    popularity = np.log1p(popularity / popularity.mean())

    # Users: sparse taste over 2-3 genres (Dirichlet with small alpha) + varying popularity bias.
    taste = rng.dirichlet(np.full(g, 0.3), n_users).astype(np.float32)
    pop_bias = rng.uniform(0.2, 1.2, n_users)
    events = []
    t = 0
    for u in range(n_users):
        n = min(int(rng.integers(*events_per_user)), n_items - 1)
        logits = 6.0 * (item_genre @ taste[u]) / np.maximum(item_genre.sum(1), 1) + 1.5 * quality + pop_bias[u] * popularity
        seen: set[int] = set()
        last_genres = None
        for _ in range(n):
            lg = logits.copy()
            if last_genres is not None:  # session continuity: lean toward the genre just watched
                lg += 1.2 * (item_genre @ last_genres)
            lg[list(seen)] = -np.inf
            p = np.exp(lg - lg[np.isfinite(lg)].max())
            p /= p.sum()
            i = int(rng.choice(n_items, p=p))
            seen.add(i)
            last_genres = item_genre[i]
            t += int(rng.integers(1, 120))
            events.append((u, i, t))
    ev = np.array(events, dtype=np.int64)
    ev = ev[np.argsort(ev[:, 2], kind="stable")]
    return Dataset(items, n_users, ev, item_genre, taste)
