"""DRCL learner."""
from __future__ import annotations

import math
import time
from typing import List, Optional

import torch
import torch.nn.functional as Fnn

from . import fisher as fisher_mod
from .prox import drs_update, drs_update_l1_fused, make_prox_g, soft_threshold


class Learner:
    """Base training loop."""
    name = "base"

    def __init__(self, model, bench, args, device):
        self.model = model.to(device)
        self.bench, self.args, self.device = bench, args, device
        self.named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.params: List[torch.Tensor] = [p for _, p in self.named]
        self.shared = [not n.startswith("heads.") for n, _ in self.named]
        self.n_seen = 0
        self.task_step = 0
        self.total_steps = 0
        self.aoa_step = 0
        self.aoa_data = None
        self.prev = None
        self.log = {"curve": [], "drs": [], "aoa": {}, "train": {}}

    def head(self, t):
        return t if self.bench.scenario == "task" else 0

    def logits(self, x, t):
        out = self.model(x, self.head(t))
        if self.bench.scenario == "class":
            out = out[:, :self.n_seen]
        return out

    def lr_for(self, t):
        return self.args.lr_first if t == 0 else self.args.lr

    def make_opt(self, lr):
        return torch.optim.SGD(self.params, lr=lr, momentum=self.args.momentum, weight_decay=self.args.wd)

    @torch.no_grad()
    def get_params(self):
        return [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def set_params(self, values):
        for p, v in zip(self.params, values):
            p.copy_(v)

    def batch_loss(self, x, y, t):
        out = self.logits(x, t)
        return out, Fnn.cross_entropy(out, y)

    def extra_loss(self, t):
        return None

    def grad_hook(self, t):
        pass

    def post_step(self, t):
        pass

    def candidate(self):
        return None

    def begin_task(self, t):
        if self.bench.scenario == "class":
            self.n_seen = sum(task.n_out for task in self.bench.tasks[:t + 1])
        self.task_step = 0
        self.prev = self.get_params()

    def lr_factor(self):
        if self.args.lr_sched == "cosine" and self.total_steps > 0:
            return 0.5 * (1.0 + math.cos(math.pi * min(self.task_step, self.total_steps) / self.total_steps))
        return 1.0

    def warmup_head(self, t, data):
        """Train only the new head before the task."""
        a = self.args
        if a.head_warmup <= 0 or t == 0 or self.bench.scenario != "task":
            return
        n = int(math.ceil(a.head_warmup * data.steps_per_epoch(a.bs)))
        head = list(self.model.heads[t].parameters())
        opt = torch.optim.SGD(head, lr=self.lr_for(t) * a.head_warmup_lr_mult, momentum=a.momentum)
        src = data.stream(a.bs, self.device)
        self.model.train()
        for _ in range(n):
            x, y, _ = next(src)
            with torch.no_grad():
                feats = self.model.features(x)
            loss = Fnn.cross_entropy(self.model.heads[t](feats), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    def run_steps(self, t, source, n_steps, lr, opt=None):
        self.model.train()
        opt = opt or self.make_opt(lr)
        a = self.args
        tot_loss, tot_acc, win = 0.0, 0.0, []
        for _ in range(n_steps):
            if a.lr_sched != "const":
                for g in opt.param_groups:
                    g["lr"] = lr * self.lr_factor()
            x, y, _ = next(source)
            out, loss = self.batch_loss(x, y, t)
            total = loss
            ex = self.extra_loss(t)
            if ex is not None:
                total = total + ex
            opt.zero_grad(set_to_none=True)
            total.backward()
            self.grad_hook(t)
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(self.params, a.clip)
            opt.step()
            self.post_step(t)
            self.task_step += 1
            lv = loss.item()
            acc = (out.argmax(1) == y).float().mean().item()
            tot_loss += lv
            tot_acc += acc
            win.append(lv)
            if self.task_step % a.log_every == 0:
                self.log["curve"].append([t, self.task_step, float(sum(win) / len(win))])
                win = []
            if self.aoa_step and self.task_step == self.aoa_step and self.aoa_data is not None:
                self._aoa(t)
        n = max(n_steps, 1)
        return {"loss": tot_loss / n, "acc": tot_acc / n}

    def _aoa(self, t):
        cand = self.candidate()
        if cand is None:
            acc = self.evaluate(t, self.aoa_data)
        else:
            keep = self.get_params()
            self.set_params(cand)
            acc = self.evaluate(t, self.aoa_data)
            self.set_params(keep)
        self.log["aoa"][t] = acc
        self.model.train()

    def train_task(self, t, data, steps):
        self.total_steps = steps
        self.warmup_head(t, data)
        st = self.run_steps(t, data.stream(self.args.bs, self.device), steps, self.lr_for(t))
        self.log["train"][t] = st

    def end_task(self, t, data):
        pass

    @torch.no_grad()
    def evaluate(self, t, data, limit=None):
        self.model.eval()
        correct, n = 0, 0
        g = torch.Generator().manual_seed(1234)
        for x, y, _ in data.batches(self.args.eval_bs, self.device, shuffle=True, limit=limit, generator=g):
            correct += (self.logits(x, t).argmax(1) == y).sum().item()
            n += len(y)
        return 100.0 * correct / max(n, 1)


class _ImportanceMixin:
    """Importance F and anchor x_old."""

    def _update_importance(self, t, data):
        a = self.args
        Fn = fisher_mod.diag_fisher(self, data, t, a.fisher_samples, a.fisher_bs, a.fisher_labels)
        self.F_raw = fisher_mod.combine(self.F_raw, Fn, a.fisher_accum)
        Fp = self.F_raw if a.fisher_pow == 1.0 else [f.clamp(min=0) ** a.fisher_pow for f in self.F_raw]
        self.F = fisher_mod.normalise(Fp, a.fisher_norm)
        self.x_old = self.get_params()


class DRCL(_ImportanceMixin, Learner):
    """Douglas-Rachford continual learner (Algorithm 1)."""
    name = "drcl"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.F_raw = self.F = self.x_old = None
        self._y = self._prox_g = None

    def candidate(self):
        if self._y is None:
            return None
        z, _ = drs_update(self._y, self.get_params(), self._prox_g)
        return z

    def _flat_shared(self, ts):
        return torch.cat([v.flatten() for v, s in zip(ts, self.shared) if s])

    def train_task(self, t, data, steps):
        a = self.args
        if self.F is None or a.lam == 0:          # first task
            return super().train_task(t, data, steps)
        self.total_steps = steps
        self.warmup_head(t, data)
        gamma = a.gamma if a.gamma else a.lr      # default: gamma = eta
        mults = [a.lam_conv_mult if p.dim() == 4 else (a.lam_fc_mult if p.dim() == 2 else 1.0)
                 for p in self.params]
        prox_g = make_prox_g(a.reg, self.x_old, self.F, gamma, a.lam, mults, en_l2=a.en_l2)
        if a.drs_scope == "shared":
            # heads are trained outside the splitting
            base_prox, shared = prox_g, self.shared

            def prox_g(vs, scale=1.0, _p=base_prox):
                out = _p(vs, scale=scale)
                return [o if s else None for o, s in zip(out, shared)]
        fused = bool(a.drs_fused) and a.reg == "l1" and not a.en_l2
        if fused:
            taus = [gamma * a.lam * m * f for f, m in zip(self.F, mults)]
            split = list(self.shared) if a.drs_scope == "shared" else [True] * len(self.params)
        if a.drs_steps > 0:
            sizes = [a.drs_steps] * max(1, steps // a.drs_steps)
        else:
            K = max(1, min(a.drs_iters, steps))
            sizes = [steps // K + (1 if i < steps % K else 0) for i in range(K)]
        S = sizes[0]
        n_iter = len(sizes)
        src = data.stream(a.bs, self.device)
        y = self.get_params()                     # y_0 = x_old
        self._y, self._prox_g = y, prox_g
        xo_flat = self._flat_shared(self.x_old)
        rec = {"task": t, "S": S, "residual": [], "rel_residual": [], "frozen": [], "loss": []}
        log_every = 1 if n_iter <= 200 else max(1, n_iter // 200)
        tot_loss = tot_acc = 0.0
        z = x = None
        opt = None
        done = 0
        prop = [torch.zeros_like(v) for v in y] if a.track_dense else None
        fast_copy = fused and hasattr(torch, "_foreach_copy_")
        for k, Sk in enumerate(sizes):
            if fast_copy:
                with torch.no_grad():
                    torch._foreach_copy_([p.data for p in self.params], y)
            else:
                self.set_params(y)
            if Sk > 1 or opt is None:
                opt = self.make_opt(a.lr)
            st = self.run_steps(t, src, Sk, a.lr, opt=opt)
            tot_loss += st["loss"] * Sk
            tot_acc += st["acc"] * Sk
            done += Sk
            if fused and k < n_iter - 1 and a.drs_tol <= 0:
                x = [p.detach() for p in self.params]
            else:
                x = self.get_params()
            if prop is not None:
                with torch.no_grad():
                    for pv, xv, yv in zip(prop, x, y):
                        pv.add_(xv - yv)
            scale = self.lr_factor() if a.gamma_follow_lr else 1.0
            if fused:
                z, y_new = drs_update_l1_fused(y, x, self.x_old, taus, split, alpha=a.drs_alpha, scale=scale)
            else:
                z, y_new = drs_update(y, x, prox_g, alpha=a.drs_alpha, scale=scale)
            do_log = k % log_every == 0 or k == n_iter - 1
            if do_log or a.drs_tol > 0:
                with torch.no_grad():
                    res = torch.sqrt(sum(((u - v) ** 2).sum() for u, v in zip(y_new, y))).item()
                    ynorm = torch.sqrt(sum((v ** 2).sum() for v in y)).item()
            if do_log:
                frozen = (self._flat_shared(z) == xo_flat).float().mean().item()
                rec["residual"].append(res)
                rec["rel_residual"].append(res / max(ynorm, 1e-12))
                rec["frozen"].append(frozen)
                rec["loss"].append(st["loss"])
            y = y_new
            self._y = y
            if a.drs_tol > 0 and res / max(ynorm, 1e-12) < a.drs_tol:
                break
        rec["iters"] = k + 1
        self.log["drs"].append(rec)
        if prop is not None:
            self.dense_proposal = prop
        else:
            self.dense_proposal = [xi - xo for xi, xo in zip(x, self.x_old)]
        self.set_params(x)
        rec["acc_x"] = self.evaluate(t, data, limit=2000)
        self.set_params(z)
        rec["acc_z"] = self.evaluate(t, data, limit=2000)
        self.set_params(z if a.drs_output == "z" else x)
        self._y = None
        n = max(done, 1)
        self.log["train"][t] = {"loss": tot_loss / n, "acc": tot_acc / n}

    def end_task(self, t, data):
        self._update_importance(t, data)


def build_learner(model, bench, args, device):
    if args.method != "drcl":
        raise ValueError(f"unknown method {args.method!r}: this code provides only 'drcl'")
    return DRCL(model, bench, args, device)
