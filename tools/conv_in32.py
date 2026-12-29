"""Convert ImageNet 32x32 parquet files to Imagenet32 batches.
Usage: python conv_in32.py <raw_dir> <out_dir>"""
import glob
import io
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

raw, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)


def convert(path):
    t = pq.read_table(path)
    cols = t.column_names
    print(path, t.num_rows, cols, flush=True)
    imgs = t.column("image").to_pylist()
    labels = np.asarray(t.column("label").to_pylist(), dtype=np.int64)
    X = np.empty((len(imgs), 3, 32, 32), dtype=np.uint8)
    for i, im in enumerate(imgs):
        a = np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
        assert a.shape == (32, 32, 3), a.shape
        X[i] = a.transpose(2, 0, 1)
    return X.reshape(len(X), -1), labels


for k, f in enumerate(sorted(glob.glob(os.path.join(raw, "train-*.parquet"))), 1):
    X, y = convert(f)
    assert y.min() >= 0 and y.max() <= 999
    np.savez(os.path.join(out, f"train_data_batch_{k}.npz"), data=X, labels=y + 1)
    print("train", k, X.shape, y.min(), y.max(), len(np.unique(y)), flush=True)

X, y = convert(glob.glob(os.path.join(raw, "validation-*.parquet"))[0])
assert y.min() >= 0 and y.max() <= 999
np.savez(os.path.join(out, "val_data.npz"), data=X, labels=y + 1)
print("val", X.shape, len(np.unique(y)), np.bincount(y).min(), flush=True)
