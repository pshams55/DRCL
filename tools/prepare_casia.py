"""Convert CASIA-HWDB1.0 .gnt files to data/casia/casia_hwdb10.npz."""
import argparse
import glob
import os
import struct

import numpy as np
from PIL import Image


def read_gnt(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(10)
            if len(head) < 10:
                return
            size, = struct.unpack("<I", head[:4])
            tag = head[4:6]
            w, h = struct.unpack("<HH", head[6:10])
            bmp = np.frombuffer(f.read(w * h), dtype=np.uint8).reshape(h, w)
            yield tag, bmp


def level1(tag):
    b1, b2 = tag[0], tag[1]
    return 0xB0 <= b1 <= 0xD7 and 0xA1 <= b2 <= 0xFE and not (b1 == 0xD7 and b2 > 0xF9)


def load_dir(d, size):
    X, y = [], []
    files = sorted(glob.glob(os.path.join(d, "*.gnt")))
    for i, f in enumerate(files):
        for tag, bmp in read_gnt(f):
            if not level1(tag):
                continue
            im = 255 - bmp
            h, w = im.shape
            s = max(h, w)
            canvas = np.zeros((s, s), np.uint8)
            canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = im
            X.append(np.asarray(Image.fromarray(canvas).resize((size, size), Image.BILINEAR)))
            y.append(tag[0] << 8 | tag[1])
        print(f"{d}: {i + 1}/{len(files)} files, {len(y)} samples", flush=True)
    return np.stack(X), np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--out", default="data/casia")
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--n_drop", type=int, default=55)
    ap.add_argument("--drop_mode", default="rarest", choices=["rarest", "random"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Xtr, ctr = load_dir(a.train_dir, a.size)
    Xte, cte = load_dir(a.test_dir, a.size)
    codes, counts = np.unique(ctr, return_counts=True)
    print(f"{len(codes)} level-1 classes in training data")
    rng = np.random.RandomState(a.seed)
    if a.drop_mode == "rarest":
        order = np.lexsort((rng.rand(len(codes)), counts))
    else:
        order = rng.permutation(len(codes))
    keep = np.sort(codes[order[a.n_drop:]])
    cid = {c: i for i, c in enumerate(keep)}
    mtr, mte = np.isin(ctr, keep), np.isin(cte, keep)
    ytr = np.array([cid[c] for c in ctr[mtr]])
    yte = np.array([cid[c] for c in cte[mte]])
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "casia_hwdb10.npz"), Xtr=Xtr[mtr], ytr=ytr, Xte=Xte[mte], yte=yte,
             codes=keep, dropped=codes[order[:a.n_drop]])
    print(f"kept {len(keep)} classes: train {mtr.sum()}, test {mte.sum()} -> {a.out}")


if __name__ == "__main__":
    main()
