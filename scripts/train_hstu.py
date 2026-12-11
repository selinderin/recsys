import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from recsys.data import MovieLens, ROOT
from recsys.hstu import HSTURecommender

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--out", default=os.path.join(ROOT, "artifacts", "hstu.pt"))
args = parser.parse_args()

torch.set_num_threads(os.cpu_count())
ds = MovieLens()
start = time.time()
model = HSTURecommender(path=args.out, epochs=args.epochs).fit(ds)
print(f"Training finished in {time.time() - start:.0f}s, saved to {args.out}")
with open(os.path.join(os.path.dirname(args.out), "hstu_log.json"), "w") as f:
    json.dump(model.log, f, indent=2)
