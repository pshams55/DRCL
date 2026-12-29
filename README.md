# DRCL

PyTorch code for **Selective Parameter Retention for Task-Incremental Learning via Proximal Splitting**.

## Install

Python ≥ 3.9, PyTorch ≥ 2.0.

```bash
pip install -r requirements.txt
```

## Data

Set the data folder with `--data_root` (default `./data`).

| Benchmark | Folder | Source |
|---|---|---|
| CIFAR-10 / CIFAR-100 | – | downloaded by torchvision |
| TinyImageNet | `tinyimagenet/` | `scripts/slurm/get_data.sh` |
| ImageNet 32×32 | `imagenet/` | Imagenet32, or `tools/conv_in32.py` |
| UCF101 | `ucf101/` | `tools/prepare_ucf101.py` (needs ffmpeg) |

## Train

```bash
python main.py --preset rn_cifar100_20 --fisher_norm max --drs_steps 1 --drs_scope shared \
    --lr_sched cosine --momentum 0.9 --head_warmup 2 --lam_conv_mult 0.5 --lam 1.5 --seed 0
```

All benchmarks: `bash train.sh`. Each benchmark uses its own preset and λ:

| Benchmark | `--preset` | `--lam` |
|---|---|---|
| CIFAR-10 [5] | `rn_cifar10_5` | 1.5 |
| CIFAR-100 [10] | `rn_cifar100_10` | 3 |
| CIFAR-100 [20] | `rn_cifar100_20` | 1.5 |
| TinyImageNet [10] | `rn_tiny_10` | 1.5 |
| TinyImageNet [20] | `rn_tiny_20` | 3 |
| ImageNet [100] | `rn_imagenet_100` | 6 |
| UCF101 [50] | `rn_ucf101_50` | 12 |

Results are written to `runs/<name>/seed<k>/results.json`.

## Tests

```bash
python tests/test_prox.py
python tests/test_fused.py
python tests/test_smoke.py
python tests/test_video.py
```

## Citation

The BibTeX entry will be added after publication.
