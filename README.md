# DRCL: Task Switching Without Forgetting via Proximal Decoupling

Official PyTorch implementation of **DRCL**, a continual learning method that protects old tasks with an
importance-weighted ℓ1 penalty and solves the resulting problem with Douglas–Rachford splitting (DRS).

DRCL needs no replay buffer, no extra modules and no stored data from old tasks. Its cost is linear in the
number of parameters.

## How it works

The usual quadratic penalty, as in EWC, makes every weight move a little. Over many tasks, these small changes add up to
forgetting, and the network also becomes stiff. A weighted ℓ1 penalty has a dead zone instead: a weight changes
only when the new task really needs it, and important weights stay exactly where they are.

DRCL splits each update into three steps. For every task t ≥ 2, starting from y₀ = x_old, each mini-batch runs:

```
x_{k+1} = y_k − η ∇L_t(y_k)                    plasticity step   (learn the new task)
z_{k+1} = x_old + S_τ(2 x_{k+1} − y_k − x_old)  stability step    (soft-threshold, τ_i = γ λ s_i F_i)
y_{k+1} = y_k + z_{k+1} − x_{k+1}              consensus step
```

- `F` is the diagonal Fisher information, summed over tasks and divided by its maximum.
- `s_i = 0.5` for convolution weights and `1` otherwise.
- Task heads are trained outside the splitting, after a short head warm-up.
- The parameters kept at the end of a task are `z`.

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

### Output

Each run writes `runs/<name>/seed<k>/`:

| File | Content |
|---|---|
| `config.json` | all arguments |
| `results.json` | accuracy matrix `R` (`R[t][i]` = accuracy on task i after learning task t), metrics, training curves, time per task |
| `updates.npz` | changes of a fixed random sample of shared parameters after every task |

Metrics in `results.json`:
- `acc`: average accuracy after the last task;
- `bwt`: backward transfer, mean(R[T,i] − R[i,i]);
- `forgetting`: F_T, mean(max_{j<T} R[j,i] − R[T,i]);
- `a_inc`: average incremental accuracy.

## Running on a Slurm cluster

```bash
export DRCL_ROOT=$HOME/scratch/drcl        # data/, runs/ and logs/ are kept here
N=$(wc -l < configs/drcl_resnet18.txt)
sbatch --array=0-$(( (N + 3) / 4 - 1 )) --export=ALL,LIST=configs/drcl_resnet18.txt,PACK=4 \
       scripts/slurm/list_pack.job
```

`list_pack.job` runs `PACK` lines of the list at the same time on one GPU. Before you submit, set your account,
partition and modules in the `#SBATCH` lines. `scripts/slurm/bench.job` runs a list one run at a time, alone
on a GPU, and records time per step and peak GPU memory.

## Tests

```bash
python tests/test_prox.py     # soft-threshold, prox operators, DRS on a convex problem
python tests/test_fused.py    # fused DRS step equals the per-tensor step
python tests/test_smoke.py    # short end-to-end runs on random data
python tests/test_video.py    # video input pipeline and a short run
```

All tests run on CPU.

## Repository structure

```
DRCL/
├── main.py                 train one method on one task sequence
├── stream.py               long streams with a fixed number of steps per task
├── drcl/
│   ├── prox.py             soft-threshold, weighted l1 / l2 prox, DRS update (and fused version)
│   ├── learners.py         DRCL learner (training loop, DRS iterations)
│   ├── fisher.py           diagonal Fisher, accumulation over tasks, normalisation
│   ├── models.py           AlexNet-5, ResNet-18 (3x3 stem, frame averaging for video)
│   ├── data.py             benchmarks and task splits
│   ├── metrics.py          ACC, BWT, F_T, A_Inc
│   ├── analysis.py         per-task parameter-change statistics
│   └── config.py           command-line options and presets
├── configs/                run lists
├── tools/                  data preparation (UCF101, ImageNet 32x32, CASIA)
├── scripts/slurm/          cluster job scripts
└── tests/
```

## Citation

If you use this code, please cite our paper. The BibTeX entry will be added after publication.
