import os
import numpy as np

from recsys.classic import (Popular, Trending, GenrePopular, WatchedNext, ContentBased, ItemKNN, UserKNN, PureSVD,
                            Hybrid, to_matrix)
from recsys.data import MovieLens, ROOT
from recsys.hstu import HSTURecommender

HSTU_PATH = os.path.join(ROOT, "artifacts", "hstu.pt")
CLASSIC = [Popular, Trending, GenrePopular, WatchedNext, ContentBased, ItemKNN, UserKNN, PureSVD, Hybrid]


def build(ds=None, stage="test", with_hstu=True):
    ds = ds or MovieLens()
    models = {}
    for cls in CLASSIC:
        m = cls().fit(ds, stage)
        models[m.name] = m
    if with_hstu and os.path.exists(HSTU_PATH):
        models["HSTU"] = HSTURecommender(path=HSTU_PATH).fit(ds, "load")
    return ds, models


def recommend(model, histories, n_items, k=10, times=None, exclude=None):
    if times is not None and isinstance(model, HSTURecommender):
        scores = model.score(histories, times)
    else:
        scores = model.score(histories)
    scores = np.asarray(scores, dtype=np.float32).copy()
    seen = to_matrix(histories, n_items)
    scores[seen.nonzero()] = -np.inf
    scores[:, 0] = -np.inf
    if exclude is not None:
        scores[:, exclude] = -np.inf
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.take_along_axis(scores, top, 1).argsort(1)[:, ::-1]
    return np.take_along_axis(top, order, 1), scores
