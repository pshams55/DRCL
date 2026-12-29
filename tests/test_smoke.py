"""Short end-to-end runs."""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import main as main_mod  # noqa: E402
import stream as stream_mod  # noqa: E402

def _run(extra, fn=main_mod.main):
    out = tempfile.mkdtemp()
    res = fn(["--preset", "smoke", "--device", "cpu", "--out", out] + extra)
    return res, out


def test_drcl_task_scenario():
    res, _ = _run(["--method", "drcl"])
    R = np.array(res["R"], float)
    assert np.isfinite(R[-1]).all()
    assert R[-1].mean() > 30, R


def test_drcl_variants():
    for extra in (["--reg", "l2"], ["--drs_steps", "1"], ["--drs_iters", "1"], ["--drs_tol", "1e-3"],
                  ["--scenario", "class"], ["--arch", "alexnet", "--img_size", "32", "--n_tasks", "2"],
                  ["--arch", "resnet18", "--width", "8", "--img_size", "16", "--n_tasks", "2", "--scenario", "class",
                   "--bn_stats", "running"],
                  ["--aoa"]):
        res, out = _run(["--method", "drcl"] + extra)
        assert res["drs"], extra
        d = res["drs"][-1]
        assert 0.0 <= d["frozen"][-1] <= 1.0
        assert os.path.exists(os.path.join(out, "smoke", "drcl" if "l2" not in extra else "drcl_l2",
                                           "seed0", "updates.npz"))


def test_drcl_freezes_important_params_with_huge_lambda():
    import torch
    from drcl.config import parse_args
    from drcl.data import build_benchmark
    from drcl.learners import build_learner
    from drcl.models import build_model
    args = parse_args(["--preset", "smoke", "--device", "cpu", "--method", "drcl", "--lam", "1e6"])
    torch.manual_seed(0)
    bench = build_benchmark(args)
    L = build_learner(build_model(args, bench), bench, args, torch.device("cpu"))
    for t in range(2):
        L.begin_task(t)
        L.train_task(t, bench.tasks[t].train, 30)
        if t == 1:
            n_imp = 0
            for p, xo, f in zip(L.params, x_old, F):
                imp = args.lr * args.lam * f > 0.1
                n_imp += int(imp.sum())
                assert torch.equal(p.detach()[imp], xo[imp])
            assert n_imp > 1000
        L.end_task(t, bench.tasks[t].train)
        x_old, F = L.x_old, L.F
    assert L.log["drs"][-1]["iters"] == 5


def test_stream():
    out = tempfile.mkdtemp()
    stream_mod.main(["--preset", "smoke", "--device", "cpu", "--out", out, "--perm_mode", "label",
                     "--scenario", "domain", "--n_tasks", "4", "--steps_per_task", "20", "--method", "drcl",
                     "--eval_prev"])
    p = os.path.join(out, "smoke", "drcl", "seed0", "results.json")
    r = json.load(open(p))
    assert len(r["online_acc"]) == 4 and len(r["R"]) == 4


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
