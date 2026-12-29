#!/bin/bash
# Train DRCL on all benchmarks:  bash train.sh [preset ...]
set -e
DATA=${DATA:-data}
OUT=${OUT:-runs}
SEEDS=${SEEDS:-0}

ORDER="rn_cifar10_5 rn_cifar100_10 rn_cifar100_20 rn_tiny_10 rn_tiny_20 rn_imagenet_100 rn_ucf101_50"

lambda_of() {
  case "$1" in
    rn_cifar10_5)    echo 1.5 ;;
    rn_cifar100_10)  echo 3 ;;
    rn_cifar100_20)  echo 1.5 ;;
    rn_tiny_10)      echo 1.5 ;;
    rn_tiny_20)      echo 3 ;;
    rn_imagenet_100) echo 6 ;;
    rn_ucf101_50)    echo 12 ;;
    *)               echo "" ;;
  esac
}

if [ $# -gt 0 ]; then BENCHES="$*"; else BENCHES="$ORDER"; fi
for b in $BENCHES; do
  lam=$(lambda_of "$b")
  if [ -z "$lam" ]; then echo "unknown benchmark: $b (choose from: $ORDER)"; exit 1; fi
  for s in $SEEDS; do
    echo "=== $b  lambda=$lam  seed=$s"
    python main.py --preset "$b" --seed "$s" \
        --fisher_norm max --drs_steps 1 --drs_scope shared --lr_sched cosine --momentum 0.9 \
        --head_warmup 2 --lam_conv_mult 0.5 --lam "$lam" \
        --name "drcl/$b/lam$lam" --data_root "$DATA" --out "$OUT"
  done
done
