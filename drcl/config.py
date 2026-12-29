"""Command-line arguments and presets."""
from __future__ import annotations

import argparse

_T2 = dict(arch="alexnet", scenario="task", bn_stats="batch", epochs_first=60, epochs=60, bs=64,
           lr_first=0.01, lr=5e-3, augment=False)
_RN = dict(arch="resnet18", bn_stats="batch", epochs_first=50, epochs=50, bs=64, lr_first=0.05, lr=5e-3,
           momentum=0.0, augment=True)

PRESETS = {
    # AlexNet
    "t2_cifar100_10": dict(_T2, dataset="cifar100", n_tasks=10),
    "t2_cifar100_20": dict(_T2, dataset="cifar100", n_tasks=20),
    "t2_tiny_20": dict(_T2, dataset="tinyimagenet", n_tasks=20),
    "t2_imagenet_100": dict(_T2, dataset="imagenet", n_tasks=100, n_classes=1000, img_size=32, epochs=30,
                            epochs_first=30),
    "t2_celeba_20": dict(_T2, dataset="celeba", n_tasks=20, img_size=64, epochs=10, epochs_first=10),
    "t2_emnist_20": dict(_T2, dataset="emnist", n_tasks=20, perm_mode="label", epochs=10, epochs_first=10),
    # ResNet-18
    "rn_cifar100_10": dict(_RN, dataset="cifar100", n_tasks=10, scenario="task"),
    "rn_cifar100_20": dict(_RN, dataset="cifar100", n_tasks=20, scenario="task"),
    "rn_tiny_20": dict(_RN, dataset="tinyimagenet", n_tasks=20, scenario="task", epochs_first=30, epochs=30),
    "rn_imagenet_100": dict(_RN, dataset="imagenet", n_tasks=100, n_classes=1000, img_size=32, scenario="task",
                            epochs_first=30, epochs=30),
    "rn_cifar10_5": dict(_RN, dataset="cifar10", n_tasks=5, scenario="task"),
    "rn_tiny_10": dict(_RN, dataset="tinyimagenet", n_tasks=10, scenario="task", epochs_first=30, epochs=30),
    "rn_ipemnist_20": dict(_RN, dataset="emnist", n_tasks=20, scenario="domain", perm_mode="input",
                           augment=False, epochs_first=2, epochs=2),
    "rn_tiny_cil": dict(_RN, dataset="tinyimagenet", n_tasks=10, scenario="class", bn_stats="running"),
    "rn_casia_100": dict(_RN, dataset="casia", n_tasks=100, classes_per_task=37, scenario="class",
                         bn_stats="running", augment=False, epochs=10, epochs_first=10, order_seed=0),
    "rn_cub_20": dict(_RN, dataset="cub200", n_tasks=20, scenario="task", img_size=64, aoa=True),
    # video
    "rn_ucf101_10": dict(_RN, dataset="ucf101", n_tasks=10, scenario="task", img_size=112, frames=8),
    "rn_ucf101_50": dict(_RN, dataset="ucf101", n_tasks=50, scenario="task", img_size=112, frames=8),
    # long streams (stream.py)
    "s_emnist_label_80": dict(arch="alexnet", dataset="emnist", perm_mode="label", n_tasks=80,
                              scenario="domain", bn_stats="running", steps_per_task=2500, bs=64,
                              lr_first=5e-3, lr=5e-3, augment=False, eval_prev=True),
    "s_pcifar10_200": dict(arch="alexnet", dataset="cifar10", perm_mode="input", n_tasks=200,
                           scenario="domain", bn_stats="running", steps_per_task=2500, bs=64,
                           lr_first=5e-3, lr=5e-3, augment=False),
    "s_tiny_label_400": dict(arch="resnet18", dataset="tinyimagenet", perm_mode="label", n_tasks=400,
                             scenario="domain", bn_stats="running", steps_per_task=2500, bs=64,
                             lr_first=5e-3, lr=5e-3, augment=False, width=32),
    # tests
    "smoke": dict(dataset="synthetic", n_tasks=3, arch="mlp", scenario="task", epochs_first=2, epochs=2,
                  bs=16, lr_first=0.05, lr=0.05, fisher_samples=64, log_every=5),
}


def get_parser():
    p = argparse.ArgumentParser(description="DRCL: Douglas-Rachford continual learning")
    a = p.add_argument
    a("--preset", default=None, choices=sorted(PRESETS))
    # data
    a("--dataset", default="cifar100")
    a("--data_root", default="./data")
    a("--dataset_dir", default=None, help="folder of the dataset (default: data_root/<dataset>)")
    a("--n_tasks", type=int, default=10)
    a("--scenario", default="task", choices=["task", "class", "domain"])
    a("--perm_mode", default="", choices=["", "label", "input"])
    a("--order_seed", type=int, default=-1, help="-1 = natural class order")
    a("--n_classes", type=int, default=None)
    a("--classes_per_task", type=int, default=None)
    a("--img_size", type=int, default=None)
    a("--frames", type=int, default=8, help="video datasets: frames per clip")
    a("--val_frac", type=float, default=0.0,
      help="validation fraction")
    a("--augment", action=argparse.BooleanOptionalAction, default=False)
    # model
    a("--arch", default="alexnet", choices=["alexnet", "resnet18", "mlp"])
    a("--width", type=int, default=64)
    a("--bn_stats", default="batch", choices=["batch", "running"])
    a("--no_dropout", action="store_true")
    a("--low_res_stem", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    a("--pretrained", default=None)
    # optimisation
    a("--method", default="drcl", choices=["drcl"])
    a("--epochs_first", type=float, default=60)
    a("--epochs", type=float, default=60)
    a("--steps_per_task", type=int, default=0, help="stream.py: SGD steps per task")
    a("--bs", type=int, default=64)
    a("--eval_bs", type=int, default=256)
    a("--lr_first", type=float, default=0.01)
    a("--lr", type=float, default=5e-3, help="eta for tasks t>=2")
    a("--momentum", type=float, default=0.0)
    a("--wd", type=float, default=0.0)
    a("--clip", type=float, default=0.0)
    # DRCL
    a("--lam", type=float, default=10.0, help="sparsity weight lambda")
    a("--gamma", type=float, default=None, help="DRS step size (default = lr)")
    a("--reg", default="l1", choices=["l1", "l2"], help="l1 = DRCL, l2 = dense DRS ablation")
    a("--drs_iters", type=int, default=5, help="K: DRS iterations per task")
    a("--drs_steps", type=int, default=0,
      help="SGD steps per DRS iteration")
    a("--drs_tol", type=float, default=0.0, help="early stop on ||y_k+1 - y_k|| / ||y_k||")
    a("--drs_output", default="z", choices=["z", "x"])
    a("--gamma_follow_lr", action="store_true", help="threshold follows the lr schedule")
    a("--lam_conv_mult", type=float, default=1.0, help="lambda multiplier for conv weights (4-D tensors)")
    a("--lam_fc_mult", type=float, default=1.0, help="lambda multiplier for linear weights (2-D tensors)")
    a("--en_l2", type=float, default=0.0, help="extra l2 weight in the stability term")
    a("--fisher_pow", type=float, default=1.0, help="importance power")
    a("--drs_alpha",type=float, default=1.0, help="relaxation of the consensus step")
    a("--lr_sched", default="const", choices=["const", "cosine"], help="within-task lr schedule")
    a("--head_warmup", type=float, default=0.0, help="epochs of head-only training before each task t>=2")
    a("--head_warmup_lr_mult", type=float, default=2.0)
    a("--drs_scope", default="all", choices=["all", "shared"],
      help="shared = heads outside the splitting")
    a("--drs_fused", type=int, default=0,
      help="1 = faster DRS step")
    # importance
    a("--fisher_samples", type=int, default=1000)
    a("--fisher_bs", type=int, default=32)
    a("--fisher_labels", default="true", choices=["true", "sample"])
    a("--fisher_accum", default="sum", choices=["sum", "max", "ema", "last"])
    a("--fisher_norm", default="global", choices=["global", "max", "layer", "none", "ones"])
    a("--track_dense", type=int, default=0,
      help="logging only")
    # run
    a("--seed", type=int, default=0)
    a("--out", default="runs")
    a("--name", default=None)
    a("--device", default="cuda")
    a("--log_every", type=int, default=50)
    a("--aoa", action="store_true", help="log after-one-epoch accuracy")
    a("--eval_prev", action="store_true", help="stream.py: evaluate all previous tasks")
    a("--eval_limit", type=int, default=None, help="max test samples per task")
    a("--max_tasks", type=int, default=None, help="stop after this many tasks (debug)")
    a("--save_model", action="store_true")
    return p


def parse_args(argv=None):
    p = get_parser()
    pre, _ = p.parse_known_args(argv)
    if pre.preset:
        p.set_defaults(**PRESETS[pre.preset])
    return p.parse_args(argv)
