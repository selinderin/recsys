import time
from collections import defaultdict, deque

import numpy as np


class Monitor:
    def __init__(self, n_items):
        self.n_items = n_items
        self.started = time.time()
        self.requests = defaultdict(int)
        self.errors = 0
        self.latency = deque(maxlen=5000)
        self.served = defaultdict(int)
        self.clicks = defaultdict(int)
        self.watches = defaultdict(int)
        self.items_served = set()

    def request(self, path, ms, status):
        self.requests[path] += 1
        self.latency.append(ms)
        if status >= 500:
            self.errors += 1

    def recommendations(self, model, items):
        self.served[model] += len(items)
        self.items_served.update(int(i) for i in items)

    def feedback(self, model, event):
        if event == "click":
            self.clicks[model] += 1
        if event == "watch":
            self.watches[model] += 1

    def report(self):
        lat = np.array(self.latency) if self.latency else np.zeros(1)
        total = sum(self.requests.values())
        models = sorted(set(self.served) | set(self.clicks))
        return {
            "uptime_s": round(time.time() - self.started, 1),
            "requests": total,
            "error_rate": round(self.errors / total, 4) if total else 0.0,
            "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 2), "p95": round(float(np.percentile(lat, 95)), 2),
                           "p99": round(float(np.percentile(lat, 99)), 2)},
            "catalog_coverage": round(len(self.items_served) / (self.n_items - 1), 4),
            "models": {m: {"impressions": self.served[m], "clicks": self.clicks[m], "watches": self.watches[m],
                           "ctr": round(self.clicks[m] / self.served[m], 4) if self.served[m] else 0.0,
                           "watch_rate": round(self.watches[m] / self.served[m], 4) if self.served[m] else 0.0}
                       for m in models},
        }
