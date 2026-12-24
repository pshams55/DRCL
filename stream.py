"""Long task sequences with a fixed number of SGD steps per task.

Each task is a permutation (of labels or of input pixels) of the same dataset; the model
has a single shared head (domain scenario). Recorded per task:
    online accuracy (mean training-batch accuracy while learning the task: plasticity),
    update magnitude ||x_t - x_{t-1}||_2 and mean |dx| (network stiffness),
    optionally the accuracy on all previous tasks (--eval_prev) for forgetting.

Example:
    python stream.py --preset s_tiny_label_400 --method drcl --seed 0
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from drcl.analysis import UpdateTracker
from drcl.config import parse_args
from drcl.data import build_benchmark
from drcl.learners import build_learner
from drcl.metrics import summary
from main import run_name, set_seed
from drcl.models import build_model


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
    bench = build_benchmark(args)
    learner = build_learner(build_model(args, bench), bench, args, device)
    tracker = UpdateTracker(learner)
    T = bench.n_tasks if args.max_tasks is None else min(args.max_tasks, bench.n_tasks)
    steps = args.steps_per_task
    R = np.full((T, T), np.nan) if args.eval_prev else None
    online, times = [], []
    limit = args.eval_limit or 2000
    for t in range(T):
        task = bench.tasks[t]
        learner.begin_task(t)
        s = time.time()
        learner.train_task(t, task.train, steps)
        times.append(time.time() - s)
        tracker.record(t, learner.prev, learner.get_params())
        learner.end_task(t, task.train)
        online.append(learner.log["train"][t]["acc"] * 100)
        line = f"task {t + 1:4d}/{T} online {online[-1]:6.2f}  |dx|_2 {tracker.records[-1]['l2']:.4g}"
        if R is not None:
            for j in range(t + 1):
                R[t, j] = learner.evaluate(j, bench.tasks[j].test, limit)
            m = summary(R[:t + 1, :t + 1])
            line += f"  avg {m['acc']:6.2f}  forg {m['forgetting']:6.2f}"
        print(line, flush=True)
        if (t + 1) % 10 == 0 or t == T - 1:
            res = {"args": vars(args), "online_acc": online, "time_per_task": times,
                   "updates": tracker.records, "drs": learner.log["drs"], "tasks_done": t + 1}
            if R is not None:
                res["R"] = R.tolist()
                res["metrics"] = summary(R[:t + 1, :t + 1])
            with open(os.path.join(out, "results.json"), "w") as f:
                json.dump(res, f)
            tracker.save(os.path.join(out, "updates.npz"))


if __name__ == "__main__":
    main()
