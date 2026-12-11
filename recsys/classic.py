import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.preprocessing import normalize


def to_matrix(histories, n_items):
    rows = np.concatenate([np.full(len(h), i) for i, h in enumerate(histories)])
    cols = np.concatenate([np.asarray(h, dtype=int) for h in histories])
    return sp.csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(len(histories), n_items))


def minmax(s):
    lo, hi = s.min(1, keepdims=True), s.max(1, keepdims=True)
    return (s - lo) / np.maximum(hi - lo, 1e-9)


class Popular:
    name = "Popular"

    def fit(self, ds, stage="test"):
        self.n = ds.n_items
        self.pop = np.asarray(ds.matrix(stage).sum(0)).ravel().astype(np.float32)
        return self

    def score(self, histories):
        return np.tile(self.pop, (len(histories), 1))


class Trending:
    name = "Trending"

    def fit(self, ds, stage="test", days=30):
        t, items = ds.fit_times(stage)
        w = np.exp(-(t.max() - t) / (days * 86400))
        self.pop = np.bincount(items, weights=w, minlength=ds.n_items).astype(np.float32)
        return self

    def score(self, histories):
        return np.tile(self.pop, (len(histories), 1))


class GenrePopular:
    name = "GenrePopular"

    def fit(self, ds, stage="test"):
        self.n = ds.n_items
        self.genres = ds.genres
        pop = np.asarray(ds.matrix(stage).sum(0)).ravel()
        self.pop = np.log1p(pop) / np.log1p(pop).max()
        return self

    def score(self, histories):
        H = to_matrix(histories, self.n)
        profile = normalize(np.asarray(H @ self.genres), norm="l1")
        return (profile @ self.genres.T) * self.pop


class WatchedNext:
    name = "WatchedNext"

    def fit(self, ds, stage="test"):
        self.n = ds.n_items
        a = np.concatenate([ds.history(u, stage)[:-1] for u in ds.user_ids])
        b = np.concatenate([ds.history(u, stage)[1:] for u in ds.user_ids])
        self.T = sp.csr_matrix((np.ones(len(a), dtype=np.float32), (a, b)), shape=(self.n, self.n))
        self.pop = np.asarray(ds.matrix(stage).sum(0)).ravel() * 1e-6
        return self

    def score(self, histories, last=5):
        out = np.zeros((len(histories), self.n), dtype=np.float32)
        for i, h in enumerate(histories):
            recent = np.asarray(h[-last:], dtype=int)
            w = 0.5 ** np.arange(len(recent))[::-1]
            out[i] = np.asarray(self.T[recent].T @ w).ravel() + self.pop
        return out


class ContentBased:
    name = "ContentBased"

    def fit(self, ds, stage="test"):
        self.n = ds.n_items
        decades = np.clip(((ds.years - 1910) // 10).astype(int), 0, 9)
        dec = np.eye(10, dtype=np.float32)[decades] * 0.5
        self.F = normalize(np.hstack([ds.genres, dec]))
        pop = np.asarray(ds.matrix(stage).sum(0)).ravel()
        self.pop = np.log1p(pop) / np.log1p(pop).max()
        return self

    def score(self, histories):
        H = to_matrix(histories, self.n)
        profile = normalize(np.asarray(H @ self.F))
        return profile @ self.F.T + 0.05 * self.pop


class ItemKNN:
    name = "ItemKNN"

    def fit(self, ds, stage="test", neighbours=200):
        self.n = ds.n_items
        Xn = normalize(ds.matrix(stage).T.tocsr())
        S = (Xn @ Xn.T).toarray()
        np.fill_diagonal(S, 0)
        cut = -np.partition(-S, neighbours, axis=1)[:, neighbours][:, None]
        S[S < cut] = 0
        self.S = S.astype(np.float32)
        return self

    def score(self, histories):
        return np.asarray(to_matrix(histories, self.n) @ self.S)


class UserKNN:
    name = "UserKNN"

    def fit(self, ds, stage="test", neighbours=100):
        self.n = ds.n_items
        self.k = neighbours
        self.X = ds.matrix(stage)
        self.Xn = normalize(self.X)
        return self

    def score(self, histories):
        Hn = normalize(to_matrix(histories, self.n))
        sim = (Hn @ self.Xn.T).toarray()
        for row in sim:
            row[row >= 0.999] = 0
        cut = -np.partition(-sim, self.k, axis=1)[:, self.k][:, None]
        sim[sim < cut] = 0
        return np.asarray(self.X.T @ sim.T).T


class PureSVD:
    name = "PureSVD"

    def fit(self, ds, stage="test", factors=64):
        self.n = ds.n_items
        _, _, vt = svds(ds.matrix(stage), k=factors)
        self.V = vt.T.astype(np.float32)
        return self

    def score(self, histories):
        return np.asarray(to_matrix(histories, self.n) @ self.V) @ self.V.T


class Hybrid:
    name = "Hybrid"

    def __init__(self, parts=None):
        self.parts = parts or [(ItemKNN(), 0.4), (PureSVD(), 0.3), (ContentBased(), 0.1), (WatchedNext(), 0.2)]

    def fit(self, ds, stage="test"):
        for model, _ in self.parts:
            model.fit(ds, stage)
        return self

    def score(self, histories):
        return sum(w * minmax(m.score(histories)) for m, w in self.parts)
