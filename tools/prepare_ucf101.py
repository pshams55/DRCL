"""Decode UCF101 clips (split 1) into frames.
Usage: python tools/prepare_ucf101.py --root data/ucf101"""
from __future__ import annotations

import argparse
import os
import subprocess
from multiprocessing import Pool

import numpy as np


def n_frames(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=nb_read_packets,width,height", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    return int(out[0]), int(out[1]), int(out[2])


def decode(args):
    path, T, size = args
    w, h, n = n_frames(path)
    nw = int(round(w * size / h / 2)) * 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={nw}:{size}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8)
    m = fr.size // (size * nw * 3)
    if m == 0:
        raise RuntimeError(f"no frames decoded: {path} ({n} packets)")
    fr = fr[:m * size * nw * 3].reshape(m, size, nw, 3)
    idx = np.linspace(0, m - 1, T).round().astype(int)
    l = (nw - size) // 2
    clip = fr[idx, :, l:l + size]
    return clip.transpose(0, 3, 1, 2).reshape(3 * T, size, size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--size", type=int, default=112)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--split", type=int, default=1)
    a = p.parse_args()
    lst = os.path.join(a.root, "ucfTrainTestlist")
    cls = {}
    for line in open(os.path.join(lst, "classInd.txt")):
        i, c = line.split()
        cls[c] = int(i) - 1
    out = {}
    for part, f in (("tr", f"trainlist0{a.split}.txt"), ("te", f"testlist0{a.split}.txt")):
        names = [l.split()[0] for l in open(os.path.join(lst, f)) if l.strip()]
        y = np.array([cls[n.split("/")[0]] for n in names])
        jobs = [(os.path.join(a.root, "UCF-101", n), a.frames, a.size) for n in names]
        with Pool(a.workers) as pool:
            X = np.stack(pool.map(decode, jobs, chunksize=16))
        print(part, X.shape, "classes", len(set(y.tolist())), flush=True)
        out["X" + part], out["y" + part], out["n" + part] = X, y, np.array(names)
    dst = os.path.join(a.root, f"ucf101_f{a.frames}_s{a.size}.npz")
    np.savez(dst, Xtr=out["Xtr"], ytr=out["ytr"], Xte=out["Xte"], yte=out["yte"], ntr=out["ntr"], nte=out["nte"])
    print("wrote", dst)


if __name__ == "__main__":
    main()
