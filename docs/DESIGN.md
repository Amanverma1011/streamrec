# StreamRec — System Design

## 1. Requirements

**Functional**
- Return a personalised slate of k items for a user on every home-page load.
- Reflect what the user just did (watched, clicked) on the next request.
- Handle new users and new items (cold start).
- Support A/B experiments on ranking changes.

**Non-functional (production target)**

| | Target |
|---|---|
| Users / items | 100M users, 10M items |
| Peak QPS | 50k recommendation requests/s |
| Latency | p99 < 100 ms end to end |
| Freshness | Event visible in recommendations < 1 s |
| Availability | Degrade to trending, never return an empty slate |

## 2. Capacity estimates

- **Item embeddings:** 10M × 64 dims × 4 B = **2.6 GB**. Fits in RAM on every retrieval node, so replicate rather than shard for latency (or shard ×4 with HNSW at ~1.5× overhead).
- **User embeddings:** 100M × 64 × 4 B = 25.6 GB. Better to compute at request time from the user tower plus recent events than to store and keep fresh.
- **Co-visitation table:** 10M items × top-50 neighbours × 8 B ≈ **4 GB** in a KV store.
- **Ranking cost:** 50k QPS × 500 candidates = 25M scored candidates/s. A GBDT at ~2 µs/candidate needs ~50 CPU cores; a neural ranker needs GPUs or aggressive candidate pruning. This is why candidate counts are a budgeted, tuned parameter.
- **Events:** say 2B events/day ≈ 23k/s average, ~100k/s peak → Kafka with ~50 partitions.

## 3. Architecture

**Offline (hourly/daily):** event log → temporal split → train ALS (or two-tower) → item embeddings → ANN index; co-visitation job; popularity job; offline features; ranker training → model registry.

**Nearline (streaming):** events → Kafka → stream processor updates (a) session features in the online store, (b) co-visitation increments, (c) trending counters.

**Online (per request):**
1. **A/B assignment:** `hash(experiment, user) → bucket`. Stateless and sticky; no assignment table.
2. **Candidate generation in parallel:** ANN on the user embedding (top 100–500), co-visitation of the last 5 session items, trending, and in production editorial/new-item injection.
3. **Union, dedupe, filter** already-watched and unavailable items.
4. **Feature assembly:** offline features (genre affinity, item stats) joined with online features (session genres, co-visit strength).
5. **Ranking:** score every candidate.
6. **Re-ranking:** MMR genre diversity, business rules (freshness boosts, de-duplicating franchises).
7. **Log the exposure** with features and scores, so the next ranker trains on exactly what was served.

## 4. Key decisions

### Why two stages
Scoring 10M items with a rich model per request is impossible within 100 ms. Retrieval narrows to a few hundred candidates using cheap dot products and lookups, then the ranker spends its budget where it matters. Offline results confirm the split pays off: the ranker adds +41% Recall@10 on top of the same ALS retrieval.

### Why several retrieval sources
- **ALS / two-tower:** long-term taste, but slow to react and blind to "what I'm doing right now".
- **Co-visitation:** strongly captures session intent ("people who watched X next watched Y"), but only for items with history.
- **Trending:** cold-start users and a safety net when other sources return nothing.
The ranker learns how much to trust each one through the `src_*` indicator features and the scores themselves.

### Implicit ALS with fold-in
Implicit feedback (watches, not ratings) needs a confidence-weighted objective; unobserved isn't negative, just less confident. ALS gives closed-form, deterministic updates. **Fold-in** solves one k×k system with item factors fixed, which embeds a brand-new user or updates a live user in about a millisecond, with no retraining. This is what makes the demo react on every click.

### Leakage-free ranker training
If stage-1 models are trained on the same events the ranker uses as positive labels, `als_score` looks almost perfect and the ranker over-trusts it. The fix used here: train stage-1 on each user's history *prefix*, take the next 2 events as labels, sample negatives from the candidates stage-1 actually retrieved, then refit stage-1 on the full history for serving. Positives that retrieval missed are excluded, because the ranker never sees those items at serving time. This change alone moved Recall@10 from 0.158 to 0.188.

### One feature function for training and serving
`FeatureStore.vector()` is the only place features are computed. Training/serving skew (slightly different feature logic in two code paths) is one of the most common silent failures in production recommenders.

### Diversity as an explicit, tunable step
Pure relevance ranking collapses slates into one genre (diversity 0.40). MMR with λ = 0.15 raises diversity to 0.50 for a 1% recall cost. Offline metrics can't say whether users prefer that, which is exactly what the A/B framework is for.

## 5. Evaluation

- **Temporal split per user.** A random split leaks the future into training and inflates metrics.
- **Ranking metrics:** Recall@10, NDCG@10, Hit@10.
- **Beyond accuracy:** catalogue coverage (does the system only push the head?), intra-list diversity, latency percentiles.
- **CI gate:** `test_two_stage_beats_baselines` fails the build if two-stage stops beating ALS and ALS stops beating popularity.
- **Online (production):** CTR, watch time per session, 7-day retention as the north star, with guardrails on latency and coverage.

## 6. Failure modes

| Failure | Behaviour |
|---|---|
| ANN / embedding service down | Serve co-visitation + trending; ranker still runs with `als_score` imputed |
| Feature store timeout | Use defaults for online features; offline features cached on the ranking node |
| New item, no interactions | Not reachable via ALS or co-visitation → add a content-based tower or an exploration slot |
| Feedback loop (only popular items get exposure) | Exploration slots, coverage monitoring, inverse-propensity weighting in training |
| Model regression | Shadow scoring, offline gate in CI, staged rollout behind the experiment framework |

## 7. What I'd build next

1. Two-tower neural retrieval with item content features (solves new-item cold start).
2. Sequence model (SASRec/transformer) over the session for the user tower.
3. Multi-objective ranker: click + completion + long-term satisfaction.
4. Counterfactual evaluation (IPS) from logged exposures, before running online tests.
