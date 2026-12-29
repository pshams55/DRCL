"""Fused DRS step equals the reference step."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from drcl.prox import drs_update, drs_update_l1_fused, make_prox_g

dev = os.environ.get("DEVICE", "cpu")
g = torch.Generator().manual_seed(0)
shapes = [(64, 3, 3, 3), (64,), (128, 64, 3, 3), (128,), (512, 10), (10,)]
shared = [True, True, True, True, False, False]
for trial in range(20):
    mk = lambda s=1.0: [(torch.randn(sh, generator=g) * s).to(dev) for sh in shapes]
    xo, y = mk(), mk()
    x = [a + 1e-3 * torch.randn(a.shape, generator=g).to(dev) for a in y]
    F = [torch.rand(sh, generator=g).to(dev) for sh in shapes]
    mults = [0.5 if len(sh) == 4 else 1.0 for sh in shapes]
    gamma, lam, alpha, scale = 0.01, 1.5, [1.0, 1.3][trial % 2], [1.0, 0.37][trial // 10]
    base = make_prox_g("l1", xo, F, gamma, lam, mults)
    prox_g = lambda vs, scale=1.0: [o if s else None for o, s in zip(base(vs, scale=scale), shared)]
    z0, y0 = drs_update(y, x, prox_g, alpha=alpha, scale=scale)
    taus = [gamma * lam * m * f for f, m in zip(F, mults)]
    z1, y1 = drs_update_l1_fused(y, x, xo, taus, shared, alpha=alpha, scale=scale)
    for a, b in zip(z0 + y0, z1 + y1):
        assert torch.equal(a, b), (trial, (a - b).abs().max())
print(f"fused DRS step bit-identical on {dev}: OK")
