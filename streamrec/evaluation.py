"""Offline evaluation on a temporal split.

    python -m streamrec.evaluation

For each user, train on the first 80% of their history and predict the
remaining 20%. Reports Recall@10, NDCG@10, HitRate@10, catalogue coverage and
intra-list genre diversity for every variant.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .data import generate
from .service import VARIANTS, RecService


def evaluate(svc: RecService, test: np.ndarray, variant: str, k: int = 10, max_users: int | None = None) -> dict:
    truth: dict[int, set[int]] = {}
    for u, i, _ in test:
        truth.setdefault(int(u), set()).add(int(i))
    users = sorted(truth)[:max_users] if max_users else sorted(truth)
    rec_sum = ndcg_sum = hit_sum = div_sum = 0.0
    recommended: set[int] = set()
    lat = []
    G = svc.ds.item_genre
    for u in users:
        t = time.perf_counter()
        recs, _ = svc.recommend(u, k, variant)
        lat.append((time.perf_counter() - t) * 1000)
        ids = [r.item for r in recs]
        recommended.update(ids)
        rel = truth[u]
        hits = [1 if i in rel else 0 for i in ids]
        rec_sum += sum(hits) / min(len(rel), k)
        dcg = sum(h / math.log2(p + 2) for p, h in enumerate(hits))
        idcg = sum(1 / math.log2(p + 2) for p in range(min(len(rel), k)))
        ndcg_sum += dcg / idcg
        hit_sum += 1.0 if any(hits) else 0.0
        if len(ids) > 1:
            g = G[ids] / np.maximum(G[ids].sum(1, keepdims=True), 1)
            sim = g @ g.T
            div_sum += 1 - float(sim.sum() - np.trace(sim)) / (len(ids) * (len(ids) - 1))
    n = len(users)
    lat.sort()
    return {
        f"recall@{k}": round(rec_sum / n, 4),
        f"ndcg@{k}": round(ndcg_sum / n, 4),
        f"hit@{k}": round(hit_sum / n, 4),
        "coverage": round(len(recommended) / svc.n_items, 4),
        "diversity": round(div_sum / n, 4),
        "p50_ms": round(lat[n // 2], 2),
        "p95_ms": round(lat[int(n * 0.95)], 2),
    }


def run(n_users: int = 1500, seed: int = 42, max_users: int | None = None) -> tuple[dict, dict]:
    ds = generate(n_users=n_users, seed=seed)
    train, test = ds.split()
    svc = RecService(ds)
    info = svc.fit(train)
    return info, {v: evaluate(svc, test, v, max_users=max_users) for v in VARIANTS}


def main() -> None:
    info, results = run()
    print(f"ranker: train AUC {info['ranker_train_auc']} on {info['ranker_samples']} samples")
    print("weights:", info["weights"])
    cols = list(next(iter(results.values())))
    print(f"{'variant':<20}" + "".join(f"{c:>11}" for c in cols))
    for v, r in results.items():
        print(f"{v:<20}" + "".join(f"{r[c]:>11}" for c in cols))


if __name__ == "__main__":
    main()
