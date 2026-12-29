#!/bin/bash
DRCL_ROOT=${DRCL_ROOT:-$HOME/drcl_work}; export DRCL_ROOT
set -e
D=${DRCL_ROOT}/data
mkdir -p $D/EMNIST/raw
cd $D/EMNIST/raw
rm -f gzip.zip
wget -q https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip -O gzip.zip
md5sum gzip.zip
module load YOUR_PYTORCH_MODULE >/dev/null 2>&1
cd ${DRCL_CODE:-$HOME/drcl}
python - <<'EOF'
import os, sys
sys.path.insert(0, ".")
from drcl.data import load_emnist, load_tinyimagenet
d = load_emnist(os.environ["DRCL_ROOT"] + "/data")
print("emnist", d[0].shape, d[2].shape, flush=True)
t = load_tinyimagenet(os.environ["DRCL_ROOT"] + "/data/tinyimagenet", 64)
print("tiny", t[0].shape, t[2].shape, flush=True)
EOF
echo ALL_DONE
