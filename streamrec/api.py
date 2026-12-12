"""HTTP API.

    uvicorn streamrec.api:app --reload
"""
from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__
from .data import generate
from .service import VARIANTS, RecService, assign_variant

app = FastAPI(title="StreamRec", version=__version__, description="Real-time two-stage recommender")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ds = generate()
train, _ = ds.split()
svc = RecService(ds)
TRAIN_INFO = svc.fit(train)


def _item(i: int) -> dict:
    return asdict(ds.items[i])


class Event(BaseModel):
    user_id: int = Field(ge=0, le=10_000_000)
    item_id: int = Field(ge=0)
    type: str = "watch"


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "items": svc.n_items, "users": ds.n_users}


@app.get("/v1/recommendations/{user_id}")
def recommend(user_id: int, k: int = 10, variant: str | None = None):
    if variant and variant not in VARIANTS:
        raise HTTPException(400, f"variant must be one of {list(VARIANTS)}")
    recs, meta = svc.recommend(user_id, min(max(k, 1), 50), variant)
    return {"user_id": user_id, **meta,
            "items": [{**_item(r.item), "score": r.score, "sources": r.sources, "reason": r.reason} for r in recs]}


@app.post("/v1/events", status_code=202)
def event(e: Event):
    try:
        svc.record_event(e.user_id, e.item_id)
    except ValueError as err:
        raise HTTPException(404, str(err)) from err
    return {"accepted": True, "session": list(svc.fs.session[e.user_id])}


@app.get("/v1/items/{item_id}/similar")
def similar(item_id: int, k: int = 10):
    if not 0 <= item_id < svc.n_items:
        raise HTTPException(404, "unknown item")
    return {"item": _item(item_id), "similar": [{**_item(i), "similarity": s} for i, s in svc.similar_items(item_id, k)]}


@app.get("/v1/experiments/{user_id}")
def experiment(user_id: int):
    return {"experiment": "ranker_v2", "user_id": user_id, "variant": assign_variant(user_id)}


@app.get("/v1/model")
def model_info():
    return TRAIN_INFO | {"variants": VARIANTS}
