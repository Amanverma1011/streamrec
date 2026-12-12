# StreamRec — Real-time Two-Stage Recommender System

[![CI](https://github.com/Amanverma1011/streamrec/actions/workflows/ci.yml/badge.svg)](https://github.com/Amanverma1011/streamrec/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-online-f472b6)](https://amanverma1011.github.io/streamrec/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

**Live demo → https://amanverma1011.github.io/streamrec/**

A recommender built on the same architecture as large streaming and e-commerce feeds: **multi-source candidate generation** (implicit ALS embeddings, session co-visitation, trending), an **online/offline feature store**, a **learned ranker**, **MMR diversity re-ranking**, **deterministic A/B bucketing** and **real-time personalisation** that updates on every event without retraining.

In the demo, pick a viewer (or start as a new visitor), click titles to "watch" them, and see the slate re-rank live. Each tile shows which retrieval sources proposed it, why it was recommended, and the ranker's top feature contributions.

---

## Results (offline, temporal split)

`python -m streamrec.evaluation`: 1,500 users, 400 titles, ~56k events; the last 20% of each user's history is held out.

| Variant | Recall@10 | NDCG@10 | Hit@10 | Coverage | Diversity |
|---|---|---|---|---|---|
| Popularity baseline | 0.063 | 0.066 | 0.388 | 5.5% | 0.886 |
| ALS only (1-stage) | 0.133 | 0.124 | 0.587 | 100% | 0.696 |
| **Two-stage ranker** | **0.188** | **0.186** | 0.693 | 95% | 0.403 |
| Two-stage + MMR diversity | 0.186 | 0.183 | **0.695** | 92% | 0.496 |

- Two-stage ranking: **+41% Recall@10 over ALS alone** and **+197% over popularity**.
- The diversity variant gives **+23% slate diversity for −1% recall**. That trade-off is decided by an online A/B test, which is why the service ships with sticky hash-based bucketing between the two.

Interactions are synthetic but structured (latent user tastes, genre affinity, popularity bias and session continuity), so the absolute numbers show how the variants compare, not production performance.

## Architecture

```mermaid
flowchart LR
  subgraph Offline [Offline batch]
    L[(Event log)] --> S[Temporal split]
    S --> ALS[Implicit ALS<br/>user + item embeddings]
    S --> CV[Co-visitation<br/>item→item table]
    S --> P[Decayed popularity]
    S --> OF[Offline features<br/>genre affinity, activity]
    S --> RT[Ranker training<br/>stage-1 on prefix,<br/>labels from suffix]
  end
  subgraph Online [Online serving]
    Q[GET /recommendations/user] --> AB[A/B bucket<br/>hash experiment,user]
    AB --> C1[ALS top-100] & C2[Co-visit of session] & C3[Trending top-40]
    C1 & C2 & C3 --> U[Union − seen]
    U --> FS[Feature store<br/>offline ⊕ online] --> R[Logistic ranker] --> D[MMR diversity] --> OUT[Slate + explanations]
    E[POST /events] --> FS
    E --> CV2[Co-visit update]
    E --> FI[ALS fold-in<br/>user vector]
  end
  ALS -.-> C1
  CV -.-> C2
  P -.-> C3
  RT -.-> R
```

| Component | File | Notes |
|---|---|---|
| Data | `streamrec/data.py` | Deterministic synthetic users/items/events with session structure; leakage-free temporal split |
| Retrieval models | `streamrec/models.py` | Implicit ALS (Hu–Koren–Volinsky, closed-form ridge steps) with **fold-in** for live users; co-visitation; decayed popularity |
| Feature store | `streamrec/features.py` | Batch features plus streaming session features. One `vector()` function serves training and inference, so there is no training/serving skew |
| Ranker | `streamrec/ranker.py` | Class-balanced logistic regression on standardised features; AUC; per-feature contributions for explanations |
| Service | `streamrec/service.py` | Candidate union → rank → MMR → explanations; online `record_event`; A/B assignment |
| Evaluation | `streamrec/evaluation.py` | Recall/NDCG/Hit@10, coverage, intra-list diversity, latency |
| API | `streamrec/api.py` | FastAPI endpoints |

Design deep-dive (scale estimates, trade-offs, failure modes): **[docs/DESIGN.md](docs/DESIGN.md)**.

## Quickstart

```bash
git clone https://github.com/Amanverma1011/streamrec && cd streamrec
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

pytest -q                          # 12 tests, including "two-stage beats baselines"
python -m streamrec.evaluation     # full offline evaluation
uvicorn streamrec.api:app          # http://localhost:8000/docs (trains on startup, ~20 s)
python scripts/export_web_model.py # re-export artefacts for the web demo
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/recommendations/{user_id}?k=10&variant=` | Slate with scores, sources and reasons. Variant defaults to the user's A/B bucket |
| `POST` | `/v1/events` | `{user_id, item_id}` → updates session, co-visitation and user embedding in real time |
| `GET` | `/v1/items/{id}/similar` | Item-to-item similarity from ALS embeddings |
| `GET` | `/v1/experiments/{user_id}` | Which A/B variant the user is in |
| `GET` | `/v1/model` | Ranker AUC, feature weights, variant configs |

```bash
curl -X POST localhost:8000/v1/events -H 'content-type: application/json' -d '{"user_id": 7, "item_id": 42}'
curl 'localhost:8000/v1/recommendations/7?k=5'
```

## Scaling to production

| Concern | Here | At 100M users / 10M items |
|---|---|---|
| Retrieval | Exact dot product over 400 items | Two-tower model + HNSW/ScaNN ANN, sharded by item ID |
| Co-visitation | In-memory dict | Spark job → top-50 neighbours per item in a KV store; streaming increments via Flink |
| Feature store | In-process | Feast-style: offline (warehouse) + online (Redis/DynamoDB) with point-in-time-correct training joins |
| Ranker | Logistic regression | GBDT or DCN/DLRM multi-task (click, watch time, completion), served on CPU with batching |
| Freshness | Fold-in per event | Same idea: user tower inference on the session sequence at request time |
| Experiments | Hash bucketing | Exposure logging → guardrail metrics → CUPED variance reduction |

## License

MIT
