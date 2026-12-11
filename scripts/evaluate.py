import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from recsys.classic import to_matrix
from recsys.data import ROOT
from recsys.hstu import HSTURecommender
from recsys.metrics import evaluate
from recsys.registry import build

out_dir = os.path.join(ROOT, "artifacts")
ds, models = build()
users = ds.user_ids
hist = [ds.history(u) for u in users]
times = [ds.times[u][:-1] for u in users]
targets = np.array([ds.target(u) for u in users])
pop = np.asarray(ds.matrix().sum(0)).ravel()
seen = to_matrix(hist, ds.n_items).nonzero()
rows = []
for name, model in models.items():
    start = time.time()
    parts = []
    for i in range(0, len(users), 1000):
        if isinstance(model, HSTURecommender):
            parts.append(model.score(hist[i:i + 1000], times[i:i + 1000]))
        else:
            parts.append(model.score(hist[i:i + 1000]))
    scores = np.vstack(parts).astype(np.float32)
    scores[seen] = -np.inf
    scores[:, 0] = -np.inf
    result = evaluate(scores, targets, pop, ds.genres)
    result["Model"] = name
    result["ms/user"] = round(1000 * (time.time() - start) / len(users), 3)
    rows.append(result)
    print(name, {k: round(v, 4) for k, v in result.items() if k != "Model"}, flush=True)
table = pd.DataFrame(rows).set_index("Model").round(4)
table.to_csv(os.path.join(out_dir, "results.csv"))
print(table.to_string())
