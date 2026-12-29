"""Benchmarks and task splits."""
from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

import numpy as np
import torch
import torch.nn.functional as Fnn

STATS = {
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "tinyimagenet": ((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "cub200": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "celeba": ((0.5063, 0.4258, 0.3832), (0.3107, 0.2904, 0.2897)),
    "emnist": ((0.1751,), (0.3332,)),
    "casia": ((0.5,), (0.5,)),
    "synthetic": ((0.5,), (0.25,)),
    "ucf101": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


@dataclass
class Preproc:
    mean: tuple
    std: tuple
    augment: bool = False
    flip: bool = True
    pixel_perm: Optional[torch.Tensor] = None

    def __call__(self, xb: torch.Tensor) -> torch.Tensor:
        x = xb.float().div_(255.0)
        if self.augment:
            x = _random_crop_flip(x, flip=self.flip)
        if self.pixel_perm is not None:
            n, c, h, w = x.shape
            x = x.reshape(n, c, h * w)[:, :, self.pixel_perm.to(x.device)].reshape(n, c, h, w)
        m = torch.tensor(self.mean, device=x.device).view(1, -1, 1, 1)
        s = torch.tensor(self.std, device=x.device).view(1, -1, 1, 1)
        return (x - m) / s


def _random_crop_flip(x: torch.Tensor, flip: bool = True) -> torch.Tensor:
    n, c, h, w = x.shape
    pad = max(1, h // 8)
    xp = Fnn.pad(x, (pad, pad, pad, pad), mode="reflect" if h > pad else "constant")
    ox = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    oy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = (oy.view(n, 1) + torch.arange(h, device=x.device).view(1, h))  # n,h
    cols = (ox.view(n, 1) + torch.arange(w, device=x.device).view(1, w))  # n,w
    idx_n = torch.arange(n, device=x.device).view(n, 1, 1)
    out = xp.permute(0, 2, 3, 1)[idx_n, rows.view(n, h, 1), cols.view(n, 1, w)]  # n,h,w,c
    out = out.permute(0, 3, 1, 2).contiguous()
    if flip:
        m = torch.rand(n, device=x.device) < 0.5
        out[m] = out[m].flip(3)
    return out


class TaskData:
    """Data of one task."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor, tid: int, pre: Preproc,
                 idx: Optional[torch.Tensor] = None):
        self.X, self.y, self.tid, self.pre = X, y, tid, pre
        self.idx = torch.arange(len(y)) if idx is None else idx

    def __len__(self):
        return len(self.idx)

    def _gather(self, ids, device, train):
        X = self.X[ids].to(device, non_blocking=True)
        y = self.y[ids].to(device, non_blocking=True)
        pre = self.pre
        if not train and pre.augment:
            pre = Preproc(pre.mean, pre.std, False, pre.flip, pre.pixel_perm)
        return pre(X), y, torch.full_like(y, self.tid)

    def batches(self, bs: int, device, shuffle: bool = False, train: bool = False,
                limit: Optional[int] = None, generator=None) -> Iterator:
        order = self.idx[torch.randperm(len(self.idx), generator=generator)] if shuffle else self.idx
        if limit is not None:
            order = order[:limit]
        starts = list(range(0, len(order), bs))
        if len(starts) > 1 and len(order) - starts[-1] < 2:
            starts.pop()
        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else len(order)
            yield self._gather(order[s:e], device, train)

    def stream(self, bs: int, device) -> Iterator:
        """Shuffled training stream."""
        while True:
            order = self.idx[torch.randperm(len(self.idx))]
            nb = max(1, len(order) // bs)
            for b in range(nb):
                self.last_ids = order[b * bs:(b + 1) * bs]
                yield self._gather(order[b * bs:(b + 1) * bs], device, True)

    def steps_per_epoch(self, bs: int) -> int:
        return max(1, len(self) // bs)


@dataclass
class Task:
    train: TaskData
    test: TaskData
    n_out: int
    classes: list = field(default_factory=list)


@dataclass
class Benchmark:
    name: str
    tasks: List[Task]
    scenario: str              # task | class | domain
    in_ch: int
    img_size: int
    head_sizes: List[int]
    frames: int = 1

    @property
    def n_tasks(self):
        return len(self.tasks)


def _to_nchw(a: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(a))
    if t.dim() == 3:
        t = t.unsqueeze(1)
    elif t.shape[-1] in (1, 3) and t.shape[1] not in (1, 3):
        t = t.permute(0, 3, 1, 2)
    return t.contiguous()


def _load_images(paths, size, crop=None, gray=False, boxes=None):
    from PIL import Image
    out = np.zeros((len(paths), size, size, 1 if gray else 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("L" if gray else "RGB")
        if boxes is not None:
            x, y, w, h = boxes[i]
            im = im.crop((int(x), int(y), int(x + w), int(y + h)))
        if crop is not None:
            W, H = im.size
            l, t = (W - crop) // 2, (H - crop) // 2
            im = im.crop((l, t, l + crop, t + crop))
        im = im.resize((size, size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.uint8)
        out[i] = a[..., None] if gray else a
        if (i + 1) % 20000 == 0:
            print(f"  loaded {i + 1}/{len(paths)} images", flush=True)
    return out


def _cached(cache_file, builder):
    if cache_file and os.path.exists(cache_file):
        d = np.load(cache_file)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    Xtr, ytr, Xte, yte = builder()
    if cache_file:
        os.makedirs(os.path.dirname(cache_file) or ".", exist_ok=True)
        np.savez(cache_file, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def load_cifar(root, n=100):
    import torchvision
    cls = torchvision.datasets.CIFAR100 if n == 100 else torchvision.datasets.CIFAR10
    tr = cls(root, train=True, download=True)
    te = cls(root, train=False, download=True)
    return tr.data, np.array(tr.targets), te.data, np.array(te.targets)


def load_emnist(root, split="balanced"):
    import torchvision
    tr = torchvision.datasets.EMNIST(root, split=split, train=True, download=True)
    te = torchvision.datasets.EMNIST(root, split=split, train=False, download=True)
    return (tr.data.transpose(1, 2).numpy(), tr.targets.numpy(),
            te.data.transpose(1, 2).numpy(), te.targets.numpy())


def load_tinyimagenet(root, size=64):
    def build():
        wnids = sorted(os.listdir(os.path.join(root, "train")))
        cid = {w: i for i, w in enumerate(wnids)}
        trp, trl = [], []
        for w in wnids:
            for p in sorted(glob.glob(os.path.join(root, "train", w, "images", "*.JPEG"))):
                trp.append(p)
                trl.append(cid[w])
        tep, tel = [], []
        with open(os.path.join(root, "val", "val_annotations.txt")) as f:
            for line in f:
                parts = line.strip().split("\t")
                tep.append(os.path.join(root, "val", "images", parts[0]))
                tel.append(cid[parts[1]])
        return (_load_images(trp, size), np.array(trl), _load_images(tep, size), np.array(tel))
    return _cached(os.path.join(root, f"cache_{size}.npz"), build)


def load_imagenet(root, size=32, n_classes=1000):
    ds_files = sorted(glob.glob(os.path.join(root, "train_data_batch_*")))
    if ds_files:
        def read(f):
            if f.endswith(".npz"):
                d = np.load(f)
                return d["data"], d["labels"]
            import pickle
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            return d["data"], np.array(d["labels"])
        Xs, ys = zip(*[read(f) for f in ds_files])
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys) - 1
        vf = glob.glob(os.path.join(root, "val_data*"))[0]
        Xte, yte = read(vf)
        yte = yte - 1
        s = int(math.sqrt(Xtr.shape[1] // 3))
        Xtr = Xtr.reshape(-1, 3, s, s)
        Xte = Xte.reshape(-1, 3, s, s)
        keep_tr, keep_te = ytr < n_classes, yte < n_classes
        return Xtr[keep_tr], ytr[keep_tr], Xte[keep_te], yte[keep_te]

    def build():
        wnids = sorted(os.listdir(os.path.join(root, "train")))[:n_classes]
        out = []
        for split in ("train", "val"):
            ps, ls = [], []
            for i, w in enumerate(wnids):
                for p in sorted(glob.glob(os.path.join(root, split, w, "*"))):
                    ps.append(p)
                    ls.append(i)
            out += [_load_images(ps, size), np.array(ls)]
        return tuple(out)
    return _cached(os.path.join(root, f"cache_{n_classes}_{size}.npz"), build)


def load_cub(root, size=64):
    def build():
        rd = lambda f: [l.split() for l in open(os.path.join(root, f))]
        paths = {int(i): p for i, p in rd("images.txt")}
        lab = {int(i): int(c) - 1 for i, c in rd("image_class_labels.txt")}
        split = {int(i): int(s) for i, s in rd("train_test_split.txt")}
        box = {int(r[0]): tuple(map(float, r[1:])) for r in rd("bounding_boxes.txt")}
        ids = sorted(paths)
        out = []
        for flag in (1, 0):
            sel = [i for i in ids if split[i] == flag]
            out += [_load_images([os.path.join(root, "images", paths[i]) for i in sel], size,
                                 boxes=[box[i] for i in sel]),
                    np.array([lab[i] for i in sel])]
        return tuple(out)
    return _cached(os.path.join(root, f"cache_{size}.npz"), build)


def load_celeba(root, size=64):
    def build():
        import torchvision
        out = []
        for split in ("train", "test"):
            ds = torchvision.datasets.CelebA(root, split=split, target_type="attr", download=False)
            paths = [os.path.join(root, ds.base_folder, "img_align_celeba", f) for f in ds.filename]
            out += [_load_images(paths, size, crop=148), ds.attr.numpy().astype(np.int64)]
        return tuple(out)
    return _cached(os.path.join(root, f"cache_celeba_{size}.npz"), build)


def load_casia(root):
    d = np.load(os.path.join(root, "casia_hwdb10.npz"))
    return d["Xtr"], d["ytr"], d["Xte"], d["yte"]


def load_ucf101(root, frames=8, size=112):
    d = np.load(os.path.join(root, f"ucf101_f{frames}_s{size}.npz"))
    return d["Xtr"], d["ytr"], d["Xte"], d["yte"]


def make_synthetic(n_classes=10, n_per=60, size=8, ch=1, seed=0):
    g = np.random.RandomState(seed)
    protos = g.randint(0, 256, size=(n_classes, ch, size, size))

    def draw(n):
        y = np.repeat(np.arange(n_classes), n)
        X = protos[y] + g.normal(0, 40, size=(len(y), ch, size, size))
        return np.clip(X, 0, 255).astype(np.uint8), y
    Xtr, ytr = draw(n_per)
    Xte, yte = draw(max(10, n_per // 3))
    return Xtr, ytr, Xte, yte


def _class_split(name, Xtr, ytr, Xte, yte, n_tasks, scenario, pre, order_seed, classes_per_task=None,
                 class_order=None):
    Xtr, Xte = _to_nchw(Xtr), _to_nchw(Xte)
    ytr, yte = torch.as_tensor(ytr, dtype=torch.long), torch.as_tensor(yte, dtype=torch.long)
    if class_order is None:
        classes = sorted(set(ytr.tolist()))
        if order_seed is not None and order_seed >= 0:
            rng = np.random.RandomState(order_seed)
            classes = list(np.array(classes)[rng.permutation(len(classes))])
    else:
        classes = list(class_order)
    cpt = classes_per_task or len(classes) // n_tasks
    tasks, head_sizes = [], []
    gmap = torch.full((int(max(ytr.max(), yte.max())) + 1,), -1, dtype=torch.long)
    for t in range(n_tasks):
        cl = [int(c) for c in classes[t * cpt:(t + 1) * cpt]]
        lmap = gmap.clone()
        for i, c in enumerate(cl):
            lmap[c] = i if scenario == "task" else t * cpt + i
        mtr = torch.isin(ytr, torch.tensor(cl))
        mte = torch.isin(yte, torch.tensor(cl))
        tr = TaskData(Xtr, lmap[ytr].clamp(min=0), t, pre, idx=torch.nonzero(mtr).flatten())
        te = TaskData(Xte, lmap[yte].clamp(min=0), t, pre, idx=torch.nonzero(mte).flatten())
        tasks.append(Task(tr, te, cpt, cl))
        head_sizes.append(cpt)
    if scenario != "task":
        head_sizes = [cpt * n_tasks]
    c, s = Xtr.shape[1], Xtr.shape[2]
    return Benchmark(name, tasks, scenario, c, s, head_sizes)


def _joint_celeba(Xtr, Atr, Xte, Ate, n_tasks, pre, attrs=None):
    Xtr, Xte = _to_nchw(Xtr), _to_nchw(Xte)
    attrs = list(range(n_tasks)) if attrs is None else attrs
    tasks = []
    for t, a in enumerate(attrs):
        tr = TaskData(Xtr, torch.as_tensor(Atr[:, a]), t, pre)
        te = TaskData(Xte, torch.as_tensor(Ate[:, a]), t, pre)
        tasks.append(Task(tr, te, 2, [a]))
    return Benchmark("celeba", tasks, "task", Xtr.shape[1], Xtr.shape[2], [2] * len(attrs))


def _permuted(name, Xtr, ytr, Xte, yte, n_tasks, mode, scenario, pre, seed, n_train=None):
    Xtr, Xte = _to_nchw(Xtr), _to_nchw(Xte)
    ytr, yte = torch.as_tensor(ytr, dtype=torch.long), torch.as_tensor(yte, dtype=torch.long)
    n_cls = int(ytr.max()) + 1
    g = torch.Generator().manual_seed(seed)
    tasks = []
    for t in range(n_tasks):
        p = Preproc(pre.mean, pre.std, pre.augment, pre.flip, None)
        ltr, lte = ytr, yte
        if mode == "label" and t > 0:
            perm = torch.randperm(n_cls, generator=g)
            ltr, lte = perm[ytr], perm[yte]
        elif mode == "input" and t > 0:
            p.pixel_perm = torch.randperm(Xtr.shape[2] * Xtr.shape[3], generator=g)
        idx = None
        if n_train is not None:
            idx = torch.randperm(len(ytr), generator=g)[:n_train]
        tasks.append(Task(TaskData(Xtr, ltr, t, p, idx=idx), TaskData(Xte, lte, t, p), n_cls,
                          list(range(n_cls))))
    heads = [n_cls] * n_tasks if scenario == "task" else [n_cls]
    return Benchmark(name, tasks, scenario, Xtr.shape[1], Xtr.shape[2], heads)


def build_benchmark(args) -> Benchmark:
    bench = _build(args)
    if getattr(args, "val_frac", 0) > 0:
        g = torch.Generator().manual_seed(12345)
        for task in bench.tasks:
            tr = task.train
            perm = tr.idx[torch.randperm(len(tr.idx), generator=g)]
            nv = max(2, int(round(args.val_frac * len(perm))))
            task.test = TaskData(tr.X, tr.y, tr.tid, tr.pre, idx=perm[:nv].sort().values)
            task.train = TaskData(tr.X, tr.y, tr.tid, tr.pre, idx=perm[nv:].sort().values)
    return bench


def _build(args) -> Benchmark:
    name, T, sc = args.dataset, args.n_tasks, args.scenario
    root = args.dataset_dir or os.path.join(args.data_root, name)
    mean, std = STATS[name]
    flip = name not in ("emnist", "casia")
    pre = Preproc(mean, std, augment=args.augment, flip=flip)
    seed = args.order_seed

    if name == "cifar100":
        return _class_split(name, *load_cifar(args.data_root, 100), T, sc, pre, seed)
    if name == "tinyimagenet":
        if args.perm_mode:
            return _permuted(name, *load_tinyimagenet(root, args.img_size or 64), T, args.perm_mode, sc, pre,
                             seed if seed >= 0 else 0)
        return _class_split(name, *load_tinyimagenet(root, args.img_size or 64), T, sc, pre, seed)
    if name == "imagenet":
        d = load_imagenet(root, args.img_size or 32, args.n_classes or 1000)
        return _class_split(name, *d, T, sc, pre, seed)
    if name == "cub200":
        return _class_split(name, *load_cub(root, args.img_size or 64), T, sc, pre, seed)
    if name == "casia":
        Xtr, ytr, Xte, yte = load_casia(root)
        return _class_split(name, Xtr, ytr, Xte, yte, T, sc, pre, seed, classes_per_task=args.classes_per_task)
    if name == "celeba":
        return _joint_celeba(*load_celeba(root, args.img_size or 64), T, pre)
    if name == "emnist":
        d = load_emnist(args.data_root)
        if args.perm_mode:
            return _permuted(name, *d, T, args.perm_mode, sc, pre, seed if seed >= 0 else 0)
        return _class_split(name, *d, T, sc, pre, seed)
    if name == "cifar10" and not args.perm_mode and T <= 5:
        return _class_split(name, *load_cifar(args.data_root, 10), T, sc, pre, seed)
    if name == "cifar10":
        return _permuted(name, *load_cifar(args.data_root, 10), T, args.perm_mode or "input", sc, pre,
                         seed if seed >= 0 else 0)
    if name == "ucf101":
        T_f = args.frames
        pre = Preproc(tuple(mean) * T_f, tuple(std) * T_f, augment=args.augment, flip=True)
        b = _class_split(name, *load_ucf101(root, T_f, args.img_size or 112), T, sc, pre, seed)
        b.frames, b.in_ch = T_f, 3
        return b
    if name == "synthetic":
        d = make_synthetic(n_classes=args.n_classes or 2 * T, size=args.img_size or 8, seed=max(seed, 0))
        if args.perm_mode:
            return _permuted(name, *d, T, args.perm_mode, sc, pre, max(seed, 0))
        return _class_split(name, *d, T, sc, pre, seed)
    raise ValueError(f"unknown dataset {name}")
