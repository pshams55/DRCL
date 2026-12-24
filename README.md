# DRCL: Task Switching Without Forgetting via Proximal Decoupling


## Installation

```bash
git clone <this repository>
cd DRCL
pip install -r requirements.txt
```

Requirements: Python ≥ 3.8, PyTorch ≥ 2.0, torchvision ≥ 0.15, NumPy, Pillow. A CUDA GPU is recommended.

## Data

Give the data folder with `--data_root` (default `./data`).

| Benchmark | Folder in `data/` | How to get it |
|---|---|---|
| CIFAR-10, CIFAR-100 | – | downloaded automatically by torchvision |
| TinyImageNet | `tinyimagenet/` (the `tiny-imagenet-200` layout) | `scripts/slurm/get_data.sh` |
| ImageNet 32×32 | `imagenet/train_data_batch_*`, `imagenet/val_data` | Imagenet32 batches, or convert parquet files with `tools/conv_in32.py` |
| UCF101 | `ucf101/ucf101_f8_s112.npz` | official split 1, decoded with `tools/prepare_ucf101.py` (needs ffmpeg) |

Image folders are cached as `.npz` the first time they are loaded.

## Quick start

Train DRCL on CIFAR-100 split into 20 tasks with ResNet-18:

```bash
python main.py --preset rn_cifar100_20 --fisher_norm max --drs_steps 1 --drs_scope shared \
    --lr_sched cosine --momentum 0.9 --head_warmup 2 --lam_conv_mult 0.5 --lam 1.5 \
    --seed 0 --data_root data --out runs
```

Add `--drs_fused 1` for a faster DRS step with the same result. Any flag overrides the preset.

### Settings per benchmark

All benchmarks use the command above. Only the preset and λ change:

| Benchmark | `--preset` | `--lam` |
|---|---|---|
| CIFAR-10 [5 tasks] | `rn_cifar10_5` | 1.5 |
| CIFAR-100 [10 tasks] | `rn_cifar100_10` | 3 |
| CIFAR-100 [20 tasks] | `rn_cifar100_20` | 1.5 |
| TinyImageNet [10 tasks] | `rn_tiny_10` | 1.5 |
| TinyImageNet [20 tasks] | `rn_tiny_20` | 3 |
| ImageNet 32×32 [100 tasks] | `rn_imagenet_100` | 6 |
| UCF101 [50 tasks] | `rn_ucf101_50` | 12 |

λ was chosen on a validation split. To tune it on your own data, add `--val_frac 0.1`. This holds out 10% of
each task's training data and reports accuracy on it instead of the test set.

`configs/drcl_resnet18.txt` lists all these runs with seeds 0, 1 and 2, one run per line, in the form
`<run name>|<arguments>`.


## Tests

```bash
python tests/test_prox.py     # soft-threshold, prox operators, DRS on a convex problem
python tests/test_fused.py    # fused DRS step equals the per-tensor step
python tests/test_smoke.py    # short end-to-end runs on random data
python tests/test_video.py    # video input pipeline and a short run
```


## Citation

If you use this code, please cite our paper. The BibTeX entry will be added after publication.
