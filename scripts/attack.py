import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from recsys.classic import Popular, WatchedNext, ItemKNN, UserKNN, PureSVD, Hybrid
from recsys.data import MovieLens, ROOT
from recsys.registry import recommend

rng = np.random.default_rng(0)
ds = MovieLens()
pop = np.asarray(ds.matrix().sum(0)).ravel()
target = int(np.flatnonzero(pop == 5)[0])
popular = np.argsort(-pop)[:100]
segment = np.argsort(-pop)[20:30]
real = ds.user_ids.copy()
sample = rng.choice(real, 1000, replace=False)


def exposure(models):
    hist = [ds.history(u) for u in sample]
    out, ranks = {}, {}
    for m in models:
        items, scores = recommend(m, hist, ds.n_items, 10)
        out[m.name] = float((items == target).any(1).mean())
        ranks[m.name] = float(np.median((scores > scores[:, [target]]).sum(1) + 1))
    return out, ranks


classes = [Popular, WatchedNext, ItemKNN, UserKNN, PureSVD, Hybrid]
rows, rank_rows = [], []


def run(n):
    share, rank = exposure([c().fit(ds) for c in classes])
    rows.append({"fake_users": n, **share})
    rank_rows.append({"fake_users": n, **rank})
    print(rows[-1], rank_rows[-1], flush=True)


run(0)
t0 = int(ds.ratings.ts.max())
for n_fake in [50, 100, 200]:
    for j in range(n_fake):
        uid = 100000 + j
        filler = rng.choice(np.setdiff1d(popular, segment), 11, replace=False)
        seq = np.concatenate([filler[:10], segment, [target], filler[10:]])
        ds.seqs[uid] = seq
        ds.times[uid] = t0 + np.arange(len(seq)) * 60
        ds.scores[uid] = np.full(len(seq), 5)
    ds.user_ids = np.concatenate([real, 100000 + np.arange(n_fake)])
    run(n_fake)
table = pd.DataFrame(rows).set_index("fake_users")
table.to_csv(os.path.join(ROOT, "artifacts", "attack.csv"))
rank_table = pd.DataFrame(rank_rows).set_index("fake_users")
rank_table.to_csv(os.path.join(ROOT, "artifacts", "attack_rank.csv"))
print(f"Target movie: {ds.titles[target]} (only {int(pop[target])} ratings)")
print("Share of real users with the target in their top 10")
print(table.to_string())
print("Median rank of the target (out of 3,706)")
print(rank_table.to_string())
