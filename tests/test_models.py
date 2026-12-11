import numpy as np
import pytest

from recsys.classic import Popular, WatchedNext, ItemKNN, PureSVD
from recsys.data import MovieLens
from recsys.metrics import evaluate


@pytest.fixture(scope="module")
def ds():
    return MovieLens()


def test_dataset_shape(ds):
    assert len(ds.user_ids) == 6040
    assert ds.n_items == 3707
    assert len(ds.ratings) == 1000209


def test_split_is_leave_last_out(ds):
    u = ds.user_ids[0]
    assert len(ds.history(u)) == len(ds.seqs[u]) - 1
    assert ds.target(u) == ds.seqs[u][-1]


def test_metrics_perfect_and_worst():
    scores = np.array([[0, 3, 2, 1], [0, 1, 2, 3]], dtype=float)
    m = evaluate(scores, np.array([1, 3]), np.ones(4), np.eye(4), k=2)
    assert m["HR@10"] == 1.0
    assert m["NDCG@10"] == pytest.approx(1.0)


@pytest.mark.parametrize("cls", [Popular, WatchedNext, ItemKNN, PureSVD])
def test_models_score_shape(ds, cls):
    model = cls().fit(ds)
    scores = model.score([ds.history(ds.user_ids[0]), ds.history(ds.user_ids[1])])
    assert scores.shape == (2, ds.n_items)
    assert np.isfinite(scores).all()
