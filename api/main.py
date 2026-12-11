import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request

from api.monitoring import Monitor
from api.schemas import ColdStartRequest, Feedback, HistoryRequest, Movie, Recommendations
from recsys.data import GENRES
from recsys.registry import build, recommend

state = {}


@asynccontextmanager
async def lifespan(app):
    ds, models = build()
    state["ds"] = ds
    state["models"] = models
    state["monitor"] = Monitor(ds.n_items)
    yield
    state.clear()


app = FastAPI(title="MovieLens Recommender API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def track(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    if "monitor" in state:
        state["monitor"].request(request.url.path, (time.perf_counter() - start) * 1000, response.status_code)
    return response


def to_movies(ds, items, scores=None):
    out = []
    for i in items:
        m = ds.describe(int(i))
        if scores is not None:
            m["score"] = round(float(scores[int(i)]), 4)
        out.append(Movie(**m))
    return out


def get_model(name):
    if name not in state["models"]:
        raise HTTPException(404, f"Unknown model '{name}'. Available: {list(state['models'])}")
    return state["models"][name]


def to_index(movie_id):
    ds = state["ds"]
    if movie_id not in ds.to_idx:
        raise HTTPException(404, f"Unknown movie_id {movie_id}")
    return ds.to_idx[movie_id]


@app.get("/")
def root():
    return {"service": "MovieLens Recommender API", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "models": list(state["models"]), "users": len(state["ds"].user_ids),
            "movies": state["ds"].n_items - 1}


@app.get("/models")
def models():
    return {"models": list(state["models"]), "default": "HSTU" if "HSTU" in state["models"] else "Hybrid"}


@app.get("/movies/{movie_id}", response_model=Movie)
def movie(movie_id: int):
    return Movie(**state["ds"].describe(to_index(movie_id)))


@app.get("/recommend/{user_id}", response_model=Recommendations)
def recommend_user(user_id: int, model: str = "HSTU", k: int = Query(10, ge=1, le=100)):
    ds = state["ds"]
    if user_id not in ds.seqs:
        raise HTTPException(404, f"Unknown user_id {user_id}. Use /recommend/cold-start for new users.")
    m = get_model(model)
    items, scores = recommend(m, [ds.seqs[user_id]], ds.n_items, k, times=[ds.times[user_id]])
    state["monitor"].recommendations(model, items[0])
    return Recommendations(model=model, user_id=user_id, items=to_movies(ds, items[0], scores[0]))


@app.post("/recommend/history", response_model=Recommendations)
def recommend_history(req: HistoryRequest):
    ds = state["ds"]
    history = np.array([to_index(m) for m in req.movie_ids])
    m = get_model(req.model)
    items, scores = recommend(m, [history], ds.n_items, req.k)
    state["monitor"].recommendations(req.model, items[0])
    return Recommendations(model=req.model, items=to_movies(ds, items[0], scores[0]))


@app.post("/recommend/cold-start", response_model=Recommendations)
def cold_start(req: ColdStartRequest):
    ds = state["ds"]
    bad = [g for g in req.genres if g not in GENRES]
    if bad:
        raise HTTPException(422, f"Unknown genres {bad}. Choose from {GENRES}")
    mask = ds.genres[:, [GENRES.index(g) for g in req.genres]].sum(1)
    scores = state["models"]["Trending"].pop * 0.3 + state["models"]["Popular"].pop
    scores = np.where(mask > 0, scores * (1 + mask), -np.inf)
    scores[0] = -np.inf
    items = np.argsort(-scores)[:req.k]
    state["monitor"].recommendations("ColdStart", items)
    return Recommendations(model="ColdStart", items=to_movies(ds, items, None))


@app.get("/similar/{movie_id}", response_model=Recommendations)
def similar(movie_id: int, k: int = Query(10, ge=1, le=100)):
    ds = state["ds"]
    idx = to_index(movie_id)
    scores = state["models"]["ItemKNN"].S[idx].copy()
    scores[[0, idx]] = -np.inf
    items = np.argsort(-scores)[:k]
    return Recommendations(model="ItemKNN", items=to_movies(ds, items, scores))


@app.get("/watched-next/{movie_id}", response_model=Recommendations)
def watched_next(movie_id: int, k: int = Query(10, ge=1, le=100)):
    ds = state["ds"]
    idx = to_index(movie_id)
    scores = state["models"]["WatchedNext"].T[idx].toarray().ravel()
    scores[[0, idx]] = -np.inf
    items = np.argsort(-scores)[:k]
    return Recommendations(model="WatchedNext", items=to_movies(ds, items, scores))


@app.get("/popular", response_model=Recommendations)
def popular(k: int = Query(10, ge=1, le=100), genre: str = None, trending: bool = False):
    ds = state["ds"]
    name = "Trending" if trending else "Popular"
    scores = state["models"][name].pop.astype(float).copy()
    if genre is not None:
        if genre not in GENRES:
            raise HTTPException(422, f"Unknown genre '{genre}'. Choose from {GENRES}")
        scores[ds.genres[:, GENRES.index(genre)] == 0] = -np.inf
    scores[0] = -np.inf
    items = np.argsort(-scores)[:k]
    return Recommendations(model=name, items=to_movies(ds, items, scores))


@app.post("/feedback")
def feedback(fb: Feedback):
    to_index(fb.movie_id)
    state["monitor"].feedback(fb.model, fb.event)
    return {"status": "recorded"}


@app.get("/monitoring")
def monitoring():
    return state["monitor"].report()
