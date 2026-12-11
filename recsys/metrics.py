import numpy as np


def evaluate(scores, targets, item_pop, genres, k=10):
    order = np.argsort(-scores, axis=1)
    top = order[:, :k]
    target_scores = scores[np.arange(len(targets)), targets][:, None]
    ranks = (scores > target_scores).sum(1) + 1
    hits = ranks <= k
    ndcg = np.where(hits, 1 / np.log2(ranks + 1), 0)
    prob = item_pop / item_pop.sum()
    novelty = -np.log2(prob[top] + 1e-12).mean()
    g = genres[top]
    g = g / np.maximum(np.linalg.norm(g, axis=2, keepdims=True), 1e-9)
    sim = np.einsum("uid,ujd->uij", g, g)
    ild = 1 - (sim.sum((1, 2)) - k) / (k * (k - 1))
    return {"HR@10": float(hits.mean()), "NDCG@10": float(ndcg.mean()), "MRR": float((1 / ranks).mean()),
            "Coverage@10": float(len(np.unique(top)) / (scores.shape[1] - 1)), "Novelty": float(novelty),
            "Diversity": float(ild.mean())}
