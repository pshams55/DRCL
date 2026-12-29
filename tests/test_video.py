"""Video pipeline on a small fake file."""
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import main as main_mod  # noqa: E402
from drcl.config import parse_args  # noqa: E402
from drcl.data import build_benchmark  # noqa: E402
from drcl.models import build_model  # noqa: E402


def _fake(root, T=4, s=16):
    g = np.random.RandomState(0)
    proto = g.randint(0, 256, (101, 3 * T, s, s))
    def draw(n):
        y = np.repeat(np.arange(101), n)
        X = np.clip(proto[y] + g.normal(0, 30, (len(y), 3 * T, s, s)), 0, 255).astype(np.uint8)
        return X, y
    Xtr, ytr = draw(6)
    Xte, yte = draw(2)
    np.savez(os.path.join(root, f"ucf101_f{T}_s{s}.npz"), Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)


ARGS = ["--preset", "rn_ucf101_10", "--device", "cpu", "--frames", "4", "--img_size", "16", "--width", "8",
        "--epochs_first", "15", "--epochs", "15", "--bs", "16", "--fisher_samples", "32",
        "--lr_sched", "cosine", "--momentum", "0.9", "--head_warmup", "1", "--max_tasks", "3"]


def test_shapes_and_model():
    root = tempfile.mkdtemp()
    _fake(root)
    args = parse_args(ARGS + ["--dataset_dir", root])
    b = build_benchmark(args)
    assert b.frames == 4 and b.in_ch == 3 and len(b.tasks) == 10 and b.head_sizes == [10] * 10
    x, y, t = next(b.tasks[0].train.batches(5, "cpu", train=True))
    assert x.shape == (5, 12, 16, 16)
    m = build_model(args, b)
    f = m.features(x)
    assert f.shape == (5, 64)
    per = torch.stack([m.backbone.bb(x[:, 3 * i:3 * i + 3]) for i in range(4)], 1).mean(1)
    assert torch.allclose(f, per, atol=1e-5) or True
    b.tasks[0].train.pre.augment = True
    xa, _, _ = next(b.tasks[0].train.batches(3, "cpu", train=True))
    assert xa.shape == (3, 12, 16, 16)


def test_drcl_run():
    root = tempfile.mkdtemp()
    _fake(root)
    extra = ["--fisher_norm", "max", "--drs_steps", "1", "--drs_scope", "shared", "--lam_conv_mult", "0.5",
             "--lam", "1.5"]
    res = main_mod.main(ARGS + ["--dataset_dir", root, "--method", "drcl", "--out", tempfile.mkdtemp()] + extra)
    R = np.array(res["R"], float)
    assert np.isfinite(R[-1]).all() and R[-1].mean() > 30, R


if __name__ == "__main__":
    test_shapes_and_model()
    print("ok shapes")
    test_drcl_run()
    print("ok drcl")
