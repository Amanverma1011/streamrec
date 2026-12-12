from collections import Counter

import numpy as np
import pytest
from fastapi.testclient import TestClient

from streamrec.data import generate
from streamrec.evaluation import evaluate
from streamrec.models import CoVisitation, ImplicitALS
from streamrec.ranker import LogisticRanker
from streamrec.service import RecService, assign_variant


@pytest.fixture(scope="module")
def trained():
    ds = generate(n_users=400, n_items=200, seed=3)
    train, test = ds.split()
    svc = RecService(ds, factors=16)
    info = svc.fit(train)
    return ds, svc, train, test, info


def test_data_is_deterministic_and_time_sorted():
    a, b = generate(50, 40, seed=1), generate(50, 40, seed=1)
    assert np.array_equal(a.events, b.events)
    assert np.all(np.diff(a.events[:, 2]) >= 0)


def test_temporal_split_has_no_future_leakage():
    ds = generate(60, 50, seed=2)
    train, test = ds.split()
    for u in range(ds.n_users):
        tr, te = train[train[:, 0] == u], test[test[:, 0] == u]
        if len(tr) and len(te):
            assert tr[:, 2].max() <= te[:, 2].min()


def test_als_reconstructs_observed_preferences():
    ev = np.array([[0, 0, 0], [0, 1, 1], [1, 2, 2], [1, 3, 3], [2, 0, 4], [2, 1, 5]])
    als = ImplicitALS(factors=4, iterations=15).fit(3, 4, ev)
    s = als.user_factors @ als.item_factors.T
    assert s[0, [0, 1]].min() > s[0, [2, 3]].max()
    assert s[1, [2, 3]].min() > s[1, [0, 1]].max()
    # fold-in of a new user who watched item 2 should prefer item 3 over item 0
    v = als.fold_in([2])
    assert als.item_factors[3] @ v > als.item_factors[0] @ v


def test_covisitation_counts_sequence_neighbours():
    cv = CoVisitation(window=2).fit(np.array([[0, 1, 0], [0, 2, 1], [1, 1, 2], [1, 2, 3], [1, 3, 4]]))
    assert cv.neighbours(1, 1)[0][0] == 2


def test_ranker_learns_separable_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3))
    y = (X[:, 0] + 0.2 * rng.normal(size=2000) > 0).astype(float)
    r = LogisticRanker().fit(X, y)
    assert r.auc(X, y) > 0.95 and abs(r.w[0]) > 5 * max(abs(r.w[1]), abs(r.w[2]))


def test_ranker_training_is_meaningful(trained):
    *_, info = trained
    assert info["ranker_train_auc"] > 0.65
    assert info["weights"]["genre_affinity"] > 0


def test_two_stage_beats_baselines(trained):
    _, svc, _, test, _ = trained
    pop = evaluate(svc, test, "popularity", max_users=200)
    als = evaluate(svc, test, "als", max_users=200)
    two = evaluate(svc, test, "two_stage", max_users=200)
    assert two["recall@10"] > als["recall@10"] > pop["recall@10"]


def test_diversity_variant_increases_diversity(trained):
    _, svc, _, test, _ = trained
    a = evaluate(svc, test, "two_stage", max_users=150)
    b = evaluate(svc, test, "two_stage_diverse", max_users=150)
    assert b["diversity"] > a["diversity"]


def test_recommendations_exclude_seen_and_have_explanations(trained):
    _, svc, *_ = trained
    recs, meta = svc.recommend(5, 10, "two_stage")
    seen = svc.fs.seen(5)
    assert len(recs) == 10 and not seen & {r.item for r in recs}
    assert all(r.reason and r.sources for r in recs)
    assert meta["candidates"] >= 10


def test_realtime_event_shifts_recommendations(trained):
    ds, svc, *_ = trained
    user = 10_000  # brand-new user: cold start → popularity-driven
    cold, _ = svc.recommend(user, 10, "two_stage")
    horror = [i for i, it in enumerate(ds.items) if it.genres == ["Horror"]][:4]
    for i in horror:
        svc.record_event(user, i)
    warm, _ = svc.recommend(user, 10, "two_stage")
    count = lambda recs: sum("Horror" in ds.items[r.item].genres for r in recs)  # noqa: E731
    assert count(warm) > count(cold)
    assert not set(horror) & {r.item for r in warm}


def test_ab_assignment_is_sticky_and_balanced():
    assert assign_variant(42) == assign_variant(42)
    c = Counter(assign_variant(u) for u in range(4000))
    assert abs(c["two_stage"] - c["two_stage_diverse"]) < 300


def test_api():
    from streamrec.api import app

    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.get("/v1/recommendations/3?k=5").json()
    assert len(r["items"]) == 5 and r["variant"] in ("two_stage", "two_stage_diverse")
    assert c.post("/v1/events", json={"user_id": 3, "item_id": r["items"][0]["id"]}).status_code == 202
    assert c.post("/v1/events", json={"user_id": 3, "item_id": 99999}).status_code == 404
    assert len(c.get("/v1/items/1/similar?k=3").json()["similar"]) == 3
    assert c.get("/v1/recommendations/3?variant=bogus").status_code == 400
