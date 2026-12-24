"""Train a continual learner on a task sequence and record the results.

Example:
    python main.py --preset rn_cifar100_20 --lam 1.5 --seed 0
Outputs (runs/<name>/seed<k>/):
    config.json, results.json (accuracy matrix R, metrics, DRS logs, timings),
    updates.npz (sampled parameter updates per task), model.pt (optional)
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np
import torch

from drcl.analysis import UpdateTracker
from drcl.config import parse_args
from drcl.data import build_benchmark
from drcl.learners import build_learner
from drcl.metrics import summary
from drcl.models import build_model


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def run_name(args):
    if args.name:
        return args.name
    base = args.preset or f"{args.dataset}_{args.n_tasks}"
    tag = args.method
    if args.method == "drcl" and args.reg == "l2":
        tag = "drcl_l2"
    return f"{base}/{tag}"


def main(argv=None):
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    set_seed(args.seed)
    out = os.path.join(args.out, run_name(args), f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    t0 = time.time()
    bench = build_benchmark(args)
    print(f"benchmark {bench.name}: {bench.n_tasks} tasks, scenario={bench.scenario}, "
          f"input {bench.in_ch}x{bench.img_size}x{bench.img_size}, heads {bench.head_sizes[:3]}... "
          f"({time.time() - t0:.0f}s)", flush=True)
    model = build_model(args, bench)
    learner = build_learner(model, bench, args, device)
    print(f"method={args.method} params={sum(p.numel() for p in learner.params) / 1e6:.2f}M out={out}", flush=True)
    tracker = UpdateTracker(learner)

    T = bench.n_tasks if args.max_tasks is None else min(args.max_tasks, bench.n_tasks)
    R = np.full((T, T), np.nan)
    times = []
    results = {"args": vars(args), "R": None}

    def save():
        results.update({"R": R.tolist(), "metrics": summary(R[:t + 1, :t + 1]), "time_per_task": times,
                        "drs": learner.log["drs"], "aoa": learner.log["aoa"], "train": learner.log["train"],
                        "curve": learner.log["curve"], "updates": tracker.records, "tasks_done": t + 1})
        with open(os.path.join(out, "results.json"), "w") as f:
            json.dump(results, f)
        tracker.save(os.path.join(out, "updates.npz"))

    for t in range(T):
        task = bench.tasks[t]
        ep = args.epochs_first if t == 0 else args.epochs
        steps = int(math.ceil(ep * task.train.steps_per_epoch(args.bs)))
        learner.begin_task(t)
        if args.aoa:
            learner.aoa_step = task.train.steps_per_epoch(args.bs)
            learner.aoa_data = task.test
        if device.type == "cuda":
            torch.cuda.synchronize()
        s = time.time()
        learner.train_task(t, task.train, steps)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.time() - s
        tracker.record(t, learner.prev, learner.get_params())
        s2 = time.time()
        learner.end_task(t, task.train)
        times.append({"train": train_time, "end_task": time.time() - s2, "steps": steps})
        for j in range(t + 1):
            R[t, j] = learner.evaluate(j, bench.tasks[j].test, args.eval_limit)
        m = summary(R[:t + 1, :t + 1])
        extra = ""
        if learner.log["drs"] and learner.log["drs"][-1]["task"] == t:
            d = learner.log["drs"][-1]
            extra = f" | DRS iters {d['iters']} frozen {100 * d['frozen'][-1]:.1f}% res {d['residual'][-1]:.3g}"
        print(f"task {t + 1:3d}/{T}  acc_t {R[t, t]:6.2f}  avg {m['acc']:6.2f}  bwt {m['bwt']:6.2f}  "
              f"time {train_time:6.1f}s{extra}", flush=True)
        save()

    if args.save_model:
        torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    print("final:", json.dumps(summary(R)), flush=True)
    return results


if __name__ == "__main__":
    main()
