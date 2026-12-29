"""Diagonal Fisher importance."""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as Fnn


def diag_fisher(learner, data, t: int, n_samples: int = 1000, bs: int = 32,
                labels: str = "true") -> List[torch.Tensor]:
    """Diagonal Fisher of task t."""
    model = learner.model
    was_training = model.training
    model.eval()
    params = learner.params
    F = [torch.zeros_like(p) for p in params]
    seen = 0
    for x, y, _ in data.batches(bs, learner.device, shuffle=True, limit=n_samples):
        if len(y) < 2:
            continue
        out = learner.logits(x, t)
        if labels == "sample":
            with torch.no_grad():
                y = torch.distributions.Categorical(logits=out).sample()
        loss = Fnn.cross_entropy(out, y)
        model.zero_grad(set_to_none=True)
        loss.backward()
        for f, p in zip(F, params):
            if p.grad is not None:
                f.add_(p.grad.detach() ** 2, alpha=len(y))
        seen += len(y)
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return [f / max(seen, 1) for f in F]


def combine(F_acc, F_new, mode: str):
    """Accumulate importance over tasks."""
    if F_acc is None or mode == "last":
        return [f.clone() for f in F_new]
    if mode == "sum":
        return [a + b for a, b in zip(F_acc, F_new)]
    if mode == "max":
        return [torch.maximum(a, b) for a, b in zip(F_acc, F_new)]
    if mode == "ema":
        return [0.5 * a + 0.5 * b for a, b in zip(F_acc, F_new)]
    raise ValueError(mode)


def normalise(F, mode: str = "global", eps: float = 1e-12):
    """Normalize importance."""
    if mode == "none":
        return [f.clone() for f in F]
    if mode == "ones":
        return [torch.ones_like(f) for f in F]
    if mode == "global":
        tot = sum(f.sum() for f in F)
        n = sum(f.numel() for f in F)
        m = (tot / n).clamp(min=eps)
        return [f / m for f in F]
    if mode == "max":
        m = max(f.max() for f in F).clamp(min=eps)
        return [f / m for f in F]
    if mode == "layer":
        return [f / f.mean().clamp(min=eps) for f in F]
    raise ValueError(mode)
