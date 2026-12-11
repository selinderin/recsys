import os
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("ML_DIR", os.path.join(ROOT, "data", "ml-1m"))
GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


def read(name, cols):
    return pd.read_csv(os.path.join(DATA_DIR, name), sep="::", engine="python", names=cols, encoding="latin-1")


class MovieLens:
    def __init__(self):
        ratings = read("ratings.dat", ["user", "movie", "rating", "ts"])
        self.movies = read("movies.dat", ["movie", "title", "genres"])
        self.users = read("users.dat", ["user", "gender", "age", "occupation", "zip"])
        self.movie_ids = np.sort(ratings.movie.unique())
        self.n_items = len(self.movie_ids) + 1
        self.to_idx = {m: i + 1 for i, m in enumerate(self.movie_ids)}
        self.to_movie = np.concatenate([[0], self.movie_ids])
        ratings["item"] = ratings.movie.map(self.to_idx)
        ratings = ratings.sort_values(["user", "ts", "item"], kind="stable")
        self.ratings = ratings
        self.user_ids = np.sort(ratings.user.unique())
        self.seqs, self.times, self.scores = {}, {}, {}
        for u, g in ratings.groupby("user", sort=True):
            self.seqs[u] = g.item.to_numpy()
            self.times[u] = g.ts.to_numpy()
            self.scores[u] = g.rating.to_numpy()
        info = self.movies.set_index("movie").reindex(self.movie_ids)
        self.titles = np.concatenate([[""], info.title.to_numpy()])
        self.genres = np.zeros((self.n_items, len(GENRES)), dtype=np.float32)
        for i, g in enumerate(info.genres.to_numpy(), start=1):
            for name in g.split("|"):
                self.genres[i, GENRES.index(name)] = 1
        self.years = np.concatenate([[0], info.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float).fillna(1990).to_numpy()])

    def history(self, user, stage="test"):
        cut = -1 if stage == "test" else -2
        return self.seqs[user][:cut]

    def target(self, user, stage="test"):
        return self.seqs[user][-1 if stage == "test" else -2]

    def matrix(self, stage="test", weighted=False):
        rows, cols, vals = [], [], []
        for r, u in enumerate(self.user_ids):
            h = self.history(u, stage)
            rows.append(np.full(len(h), r))
            cols.append(h)
            cut = -1 if stage == "test" else -2
            vals.append(self.scores[u][:cut].astype(np.float32) if weighted else np.ones(len(h), dtype=np.float32))
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(self.user_ids), self.n_items))

    def fit_times(self, stage="test"):
        cut = -1 if stage == "test" else -2
        return np.concatenate([self.times[u][:cut] for u in self.user_ids]), np.concatenate([self.history(u, stage) for u in self.user_ids])

    def describe(self, idx):
        return {"movie_id": int(self.to_movie[idx]), "title": str(self.titles[idx]),
                "genres": [GENRES[j] for j in np.flatnonzero(self.genres[idx])]}
