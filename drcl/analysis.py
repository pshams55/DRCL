"""Parameter-change statistics."""
from __future__ import annotations

import numpy as np
import torch

EPS_LIST = (0.0, 1e-3, 1e-2, 5e-2)
HIST_BINS = np.concatenate([[0.0], np.logspace(-8, 0, 49)])


class UpdateTracker:
    def __init__(self, learner, n_sample=4096, seed=0):
        self.L = learner
        d = sum(p.numel() for p, s in zip(learner.params, learner.shared) if s)
        g = torch.Generator().manual_seed(seed)
        self.idx = torch.randperm(d, generator=g)[:min(n_sample, d)].sort().values
        self.names = [n for (n, _), s in zip(learner.named, learner.shared) if s]
        self.records = []
        self.samples = []
        self.samples_dense = []

    def _flat(self, ts):
        return torch.cat([t.detach().flatten() for t, s in zip(ts, self.L.shared) if s])

    @torch.no_grad()
    def record(self, t, prev, cur):
        dprev = [c - p for c, p in zip(cur, prev)]
        d = self._flat(dprev).float()
        w = self._flat(prev).float().abs()
        ad = d.abs()
        rec = {"task": t,
               "l2": d.norm().item(),
               "mean_abs": ad.mean().item(),
               "stable": {str(e): ((ad <= e * w) if e > 0 else (ad == 0)).float().mean().item()
                          for e in EPS_LIST},
               "hist": np.histogram(ad.cpu().numpy(), bins=HIST_BINS)[0].tolist(),
               "layer_mean_abs": {}}
        for (n, p), s, dd in zip(self.L.named, self.L.shared, dprev):
            if s:
                rec["layer_mean_abs"][n] = dd.abs().mean().item()
        self.records.append(rec)
        idx = self.idx.to(d.device)
        self.samples.append(d[idx].cpu().numpy())
        dense = getattr(self.L, "dense_proposal", None)
        if dense is not None:
            self.samples_dense.append(self._flat(dense).float()[idx].cpu().numpy())
            self.L.dense_proposal = None
        else:
            self.samples_dense.append(np.full(len(self.idx), np.nan, dtype=np.float32))

    def save(self, path):
        np.savez_compressed(path, idx=self.idx.numpy(), sample=np.stack(self.samples) if self.samples else [],
                            sample_dense=np.stack(self.samples_dense) if self.samples_dense else [],
                            hist_bins=HIST_BINS)
