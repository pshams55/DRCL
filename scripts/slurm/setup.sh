#!/bin/bash
# Run once from the repository folder.
DRCL_ROOT=${DRCL_ROOT:-$HOME/drcl_work}; export DRCL_ROOT
set -e
mkdir -p ${DRCL_ROOT}/{data,runs,logs}
module purge
module load YOUR_PYTORCH_MODULE
python -c "import torch, torchvision; print('torch', torch.__version__, torchvision.__version__)"
python -c "import torchvision; torchvision.datasets.CIFAR100('${DRCL_ROOT}/data', download=True); torchvision.datasets.CIFAR100('${DRCL_ROOT}/data', train=False, download=True)"
python tests/test_prox.py
python tests/test_smoke.py
echo SETUP_OK
