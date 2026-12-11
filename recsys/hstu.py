import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HSTULayer(nn.Module):
    def __init__(self, dim, heads, max_len, buckets, dropout):
        super().__init__()
        self.heads = heads
        self.f1 = nn.Linear(dim, 4 * dim)
        self.f2 = nn.Linear(dim, dim)
        self.norm_in = nn.LayerNorm(dim)
        self.norm_attn = nn.LayerNorm(dim)
        self.pos_bias = nn.Parameter(torch.zeros(heads, 2 * max_len - 1))
        self.time_bias = nn.Embedding(buckets + 1, heads)
        nn.init.zeros_(self.time_bias.weight)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, rel_pos, time_idx):
        b, n, d = x.shape
        h = self.heads
        u, v, q, k = F.silu(self.f1(self.norm_in(x))).chunk(4, dim=-1)
        q, k, v = (t.view(b, n, h, d // h).transpose(1, 2) for t in (q, k, v))
        rab = self.pos_bias[:, rel_pos].unsqueeze(0) + self.time_bias(time_idx).permute(0, 3, 1, 2)
        att = F.silu(q @ k.transpose(-1, -2) + rab) / n
        att = att * mask.unsqueeze(1)
        out = (att @ v).transpose(1, 2).reshape(b, n, d)
        return x + self.f2(self.drop(self.norm_attn(out) * u))


class HSTU(nn.Module):
    def __init__(self, n_items, dim=64, layers=4, heads=2, max_len=200, buckets=64, dropout=0.2, temperature=0.05):
        super().__init__()
        self.max_len = max_len
        self.buckets = buckets
        self.temperature = temperature
        self.items = nn.Embedding(n_items, dim, padding_idx=0)
        nn.init.normal_(self.items.weight, std=0.02)
        self.layers = nn.ModuleList(HSTULayer(dim, heads, max_len, buckets, dropout) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        pos = torch.arange(max_len)
        self.register_buffer("rel_pos", pos[:, None] - pos[None, :] + max_len - 1, persistent=False)

    def encode(self, seq, ts):
        n = seq.shape[1]
        valid = (seq > 0).float()
        causal = torch.tril(torch.ones(n, n, device=seq.device))
        mask = causal.unsqueeze(0) * valid.unsqueeze(1) * valid.unsqueeze(2)
        gap = (ts[:, :, None] - ts[:, None, :]).abs().float()
        time_idx = (torch.log1p(gap) / 0.301).long().clamp(max=self.buckets)
        x = self.drop(self.items(seq) * math.sqrt(self.items.embedding_dim)) * valid.unsqueeze(-1)
        rel = self.rel_pos[-n:, -n:] if n < self.max_len else self.rel_pos
        for layer in self.layers:
            x = layer(x, mask, rel, time_idx) * valid.unsqueeze(-1)
        return F.normalize(self.norm(x), dim=-1)

    def logits(self, states):
        return states @ F.normalize(self.items.weight, dim=-1).T / self.temperature


def pad(seqs, times, max_len):
    max_len = max(1, min(max_len, max(len(a) for a in seqs)))
    s = np.zeros((len(seqs), max_len), dtype=np.int64)
    t = np.zeros((len(seqs), max_len), dtype=np.int64)
    for i, (a, b) in enumerate(zip(seqs, times)):
        a, b = a[-max_len:], b[-max_len:]
        if len(a):
            s[i, -len(a):] = a
            t[i, -len(b):] = b
    return torch.from_numpy(s), torch.from_numpy(t)


class HSTURecommender:
    name = "HSTU"

    def __init__(self, path=None, epochs=60, batch=128, lr=1e-3, seed=42, **kwargs):
        self.path = path
        self.epochs = epochs
        self.batch = batch
        self.lr = lr
        self.seed = seed
        self.kwargs = kwargs
        self.log = []

    def fit(self, ds, stage="test", verbose=True):
        self.n = ds.n_items
        self.ds = ds
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if self.path and stage == "load":
            state = torch.load(self.path, map_location="cpu")
            self.model = HSTU(self.n, **state["config"])
            self.model.load_state_dict(state["weights"])
            self.model.eval()
            return self
        self.model = HSTU(self.n, **self.kwargs)
        L = self.model.max_len
        cut = -2
        train_s = [ds.seqs[u][:cut][-(L + 1):] for u in ds.user_ids]
        train_t = [ds.times[u][:cut][-(L + 1):] for u in ds.user_ids]
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.0)
        best, best_state, patience, first = -1, None, 0, 0
        resume = self.path + ".resume" if self.path else None
        if resume and os.path.exists(resume):
            ck = torch.load(resume, map_location="cpu")
            self.model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            best, best_state, patience, first, self.log = ck["best"], ck["best_state"], ck["patience"], ck["epoch"], ck["log"]
            torch.manual_seed(self.seed + first)
            np.random.seed(self.seed + first)
        for epoch in range(first, self.epochs):
            self.model.train()
            order = np.random.permutation(len(train_s))
            order = order[np.argsort([len(train_s[j]) for j in order], kind="stable")]
            batches = [order[i:i + self.batch] for i in range(0, len(order), self.batch)]
            total = 0
            for b in np.random.permutation(len(batches)):
                idx = batches[b]
                s, t = pad([train_s[j] for j in idx], [train_t[j] for j in idx], L + 1)
                inp, tin, tgt = s[:, :-1], t[:, :-1], s[:, 1:]
                inp = torch.where(tgt > 0, inp, torch.zeros_like(inp))
                states = self.model.encode(inp, tin)
                keep = (tgt > 0) & (inp > 0)
                loss = F.cross_entropy(self.model.logits(states[keep]), tgt[keep])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
            if epoch % 5 == 4 or epoch == self.epochs - 1:
                val = self.validate(ds)
                self.log.append({"epoch": epoch + 1, "loss": total / len(batches), "val_ndcg": val})
                if verbose:
                    print(self.log[-1], flush=True)
                if val > best:
                    best, patience = val, 0
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                else:
                    patience += 1
                    if patience >= 3:
                        break
                if resume:
                    torch.save({"model": self.model.state_dict(), "opt": opt.state_dict(), "best": best,
                                "best_state": best_state, "patience": patience, "epoch": epoch + 1, "log": self.log}, resume)
        self.model.load_state_dict(best_state)
        self.model.eval()
        if self.path:
            cfg = dict(dim=self.model.items.embedding_dim, layers=len(self.model.layers),
                       heads=self.model.layers[0].heads, max_len=self.model.max_len,
                       buckets=self.model.buckets, temperature=self.model.temperature)
            torch.save({"config": cfg, "weights": self.model.state_dict(), "log": self.log}, self.path)
            if os.path.exists(resume):
                os.remove(resume)
        return self

    def validate(self, ds):
        hist = [ds.seqs[u][:-2] for u in ds.user_ids]
        times = [ds.times[u][:-2] for u in ds.user_ids]
        tg = np.array([ds.seqs[u][-2] for u in ds.user_ids])
        s = self.score(hist, times)
        for i, h in enumerate(hist):
            s[i, h] = -np.inf
        s[:, 0] = -np.inf
        rank = (s > s[np.arange(len(tg)), tg][:, None]).sum(1) + 1
        return float(np.where(rank <= 10, 1 / np.log2(rank + 1), 0).mean())

    @torch.no_grad()
    def score(self, histories, times=None):
        self.model.eval()
        if times is None:
            times = [np.arange(len(h)) * 60 for h in histories]
        out = []
        for i in range(0, len(histories), 512):
            s, t = pad(histories[i:i + 512], times[i:i + 512], self.model.max_len)
            states = self.model.encode(s, t)[:, -1]
            out.append(self.model.logits(states).numpy())
        return np.vstack(out)
