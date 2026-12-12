"""Two-stage recommendation service.

    candidates (ALS ANN ∪ co-visitation ∪ trending) ─► filter seen ─► features
      ─► learned ranker ─► genre-diversity MMR ─► top-k with explanations

Online events update the feature store, co-visitation graph and the user's
embedding (ALS fold-in) immediately, so the next request reflects what the user
just watched, without retraining.
"""
from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .data import Dataset
from .features import FEATURES, FeatureStore
from .models import CoVisitation, ImplicitALS, Popularity
from .ranker import LogisticRanker

VARIANTS = {
    "popularity": {"sources": ("popular",), "rank": False, "diversity": 0.0},
    "als": {"sources": ("als",), "rank": False, "diversity": 0.0},
    "two_stage": {"sources": ("als", "covisit", "popular"), "rank": True, "diversity": 0.0},
    "two_stage_diverse": {"sources": ("als", "covisit", "popular"), "rank": True, "diversity": 0.15},
}


@dataclass
class Rec:
    item: int
    score: float
    sources: list[str]
    reason: str
    contributions: dict = field(default_factory=dict)


def assign_variant(user: int, experiment: str = "ranker_v2", split: dict[str, float] | None = None) -> str:
    """Deterministic, stateless A/B bucketing: hash(experiment, user) → [0, 1)."""
    split = split or {"two_stage": 0.5, "two_stage_diverse": 0.5}
    h = int(hashlib.sha256(f"{experiment}:{user}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for variant, frac in split.items():
        acc += frac
        if h < acc:
            return variant
    return list(split)[-1]


class RecService:
    def __init__(self, ds: Dataset, factors: int = 32, n_als: int = 100, n_covisit: int = 60, n_popular: int = 40) -> None:
        self.ds = ds
        self.n_items = len(ds.items)
        self.factors = factors
        self.n_als, self.n_covisit, self.n_popular = n_als, n_covisit, n_popular
        self.ranker: LogisticRanker | None = None
        self.metrics = defaultdict(float)

    # ------------------------------------------------------------ training
    def _fit_stage1(self, events: np.ndarray) -> None:
        self.als = ImplicitALS(self.factors).fit(self.ds.n_users, self.n_items, events)
        self.user_vec = self.als.user_factors.copy()
        self.covisit = CoVisitation().fit(events)
        self.pop = Popularity().fit(self.n_items, events)
        self.fs = FeatureStore(self.ds.item_genre)
        self.fs.load_history(events)
        self._covisit_hist: dict[int, list[int]] = defaultdict(list)
        for u, i in self.fs.history.items():
            self._covisit_hist[u] = list(i)

    def fit(self, train: np.ndarray, label_events_per_user: int = 2, negatives: int = 20, seed: int = 0) -> dict:
        """Train stage-1 on a prefix, ranker on the held-out suffix, then refit stage-1 on everything.

        Fitting the ranker on items stage-1 already saw would teach it that
        ``als_score`` is near-perfect (leakage); the prefix/suffix split avoids that.
        """
        rng = np.random.default_rng(seed)
        prefix, labels = [], []
        for u in range(self.ds.n_users):
            ev = train[train[:, 0] == u]
            k = min(label_events_per_user, max(len(ev) - 3, 0))
            prefix.append(ev[: len(ev) - k])
            if k:
                labels.append(ev[len(ev) - k:])
        prefix_ev = np.vstack(prefix)
        label_ev = np.vstack(labels)
        self._fit_stage1(prefix_ev)

        X, y = [], []
        by_user = defaultdict(set)
        for u, i, _ in label_ev:
            by_user[int(u)].add(int(i))
        for u, pos in by_user.items():
            cands = self._candidates(u, VARIANTS["two_stage"]["sources"])
            # Only candidates stage-1 actually retrieved: at serving time the ranker never sees anything else.
            hits = [i for i in pos if i in cands]
            if not hits:
                continue
            for i in hits:
                X.append(self._features(u, i, cands[i]))
                y.append(1)
            neg_pool = [c for c in cands if c not in pos]
            for i in rng.choice(neg_pool, size=min(negatives, len(neg_pool)), replace=False):
                X.append(self._features(u, int(i), cands[int(i)]))
                y.append(0)
        X, y = np.array(X), np.array(y)
        self.ranker = LogisticRanker().fit(X, y)
        auc = self.ranker.auc(X, y)
        self._fit_stage1(train)
        return {"ranker_train_auc": round(auc, 4), "ranker_samples": int(len(y)),
                "weights": dict(zip(FEATURES, np.round(self.ranker.w, 3).tolist()))}

    # ------------------------------------------------------------- serving
    def _user_embedding(self, user: int) -> np.ndarray:
        if user < len(self.user_vec) and np.any(self.user_vec[user]):
            return self.user_vec[user]
        return self.als.fold_in(self.fs.history.get(user, []))

    def _candidates(self, user: int, sources) -> dict[int, set[str]]:
        seen = self.fs.seen(user)
        out: dict[int, set[str]] = defaultdict(set)
        self._scores = {"als": {}, "covisit": defaultdict(float)}
        if "als" in sources:
            uv = self._user_embedding(user)
            s = self.als.item_factors @ uv
            for i in np.argsort(-s)[: self.n_als + len(seen)]:
                i = int(i)
                if i not in seen:
                    out[i].add("als")
            self._scores["als"] = s
        if "covisit" in sources:
            for recency, src in enumerate(reversed(list(self.fs.session.get(user, ())))):
                for j, c in self.covisit.neighbours(src, self.n_covisit // 2):
                    if j not in seen:
                        out[j].add("covisit")
                        self._scores["covisit"][j] += c / (1 + recency)
        if "popular" in sources:
            for i in np.argsort(-self.pop.scores)[: self.n_popular + len(seen)]:
                i = int(i)
                if i not in seen:
                    out[i].add("popular")
        return out

    def _features(self, user: int, item: int, sources: set[str]) -> np.ndarray:
        als = self._scores["als"]
        a = float(als[item]) if len(als) else float(self.als.item_factors[item] @ self._user_embedding(user))
        return self.fs.vector(user, item, a, self._scores["covisit"].get(item, 0.0), float(self.pop.scores[item]), sources)

    def recommend(self, user: int, k: int = 10, variant: str | None = None) -> tuple[list[Rec], dict]:
        t0 = time.perf_counter()
        variant = variant or assign_variant(user)
        cfg = VARIANTS[variant]
        cands = self._candidates(user, cfg["sources"])
        t1 = time.perf_counter()
        items = list(cands)
        if not items:
            return [], {"variant": variant, "candidates": 0}
        if cfg["rank"]:
            X = np.array([self._features(user, i, cands[i]) for i in items])
            scores = self.ranker.score(X)
        else:
            X = None
            src = cfg["sources"][0]
            scores = np.array([self.pop.scores[i] if src == "popular" else self._scores["als"][i] for i in items])
        t2 = time.perf_counter()
        order = self._diversify(items, scores, k, cfg["diversity"])
        recs = []
        for idx in order:
            i = items[idx]
            contrib = dict(zip(FEATURES, np.round(self.ranker.contributions(X[idx]), 3).tolist())) if X is not None else {}
            recs.append(Rec(i, round(float(scores[idx]), 4), sorted(cands[i]), self._explain(user, i, cands[i], contrib), contrib))
        t3 = time.perf_counter()
        self.metrics["requests"] += 1
        return recs, {"variant": variant, "candidates": len(items),
                      "timings_ms": {"retrieve": round((t1 - t0) * 1e3, 2), "rank": round((t2 - t1) * 1e3, 2),
                                     "rerank": round((t3 - t2) * 1e3, 2)}}

    def _diversify(self, items: list[int], scores: np.ndarray, k: int, lam: float) -> list[int]:
        """Greedy MMR over genre vectors: penalise genres already over-represented in the slate."""
        if lam <= 0:
            return list(np.argsort(-scores)[:k])
        G = self.ds.item_genre[items]
        s = (scores - scores.min()) / (np.ptp(scores) or 1)
        chosen: list[int] = []
        covered = np.zeros(G.shape[1])
        pool = set(range(len(items)))
        while pool and len(chosen) < k:
            best = max(pool, key=lambda j: s[j] - lam * float(G[j] @ covered) / max(len(chosen), 1))
            chosen.append(best)
            covered += G[best]
            pool.remove(best)
        return chosen

    def _explain(self, user: int, item: int, sources: set[str], contrib: dict) -> str:
        if "covisit" in sources and self.fs.session.get(user):
            best = max(self.fs.session[user], key=lambda s: self.covisit.counts.get(s, {}).get(item, 0))
            if self.covisit.counts.get(best, {}).get(item, 0) > 0:
                return f"Because you watched “{self.ds.items[best].title}”"
        aff = self.fs.genre_affinity(user)
        if aff.sum() and "als" in sources:
            g = [gn for gn in self.ds.items[item].genres]
            return f"Matches your taste for {', '.join(g)}"
        return "Trending now"

    # -------------------------------------------------------------- online
    def record_event(self, user: int, item: int) -> None:
        if not 0 <= item < self.n_items:
            raise ValueError("unknown item")
        self.fs.record(user, item)
        self.covisit.update(user, item, self._covisit_hist)
        self.pop.scores[item] = min(1.0, self.pop.scores[item] + 0.002)
        if user >= len(self.user_vec):  # brand-new user: grow the table
            grow = np.zeros((user + 1 - len(self.user_vec), self.factors), dtype=np.float32)
            self.user_vec = np.vstack([self.user_vec, grow])
        self.user_vec[user] = self.als.fold_in(self.fs.history[user])
        self.metrics["events"] += 1

    def similar_items(self, item: int, k: int = 10) -> list[tuple[int, float]]:
        V = self.als.item_factors
        norms = np.linalg.norm(V, axis=1) + 1e-9
        sims = (V @ V[item]) / (norms * norms[item])
        sims[item] = -1
        top = np.argsort(-sims)[:k]
        return [(int(i), round(float(sims[i]), 4)) for i in top]
