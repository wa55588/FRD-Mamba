import csv
import hashlib
import json
import random
from collections import OrderedDict
from itertools import product
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image
from torch.nn.functional import pad
from torch.utils.data import DataLoader, Dataset


def _read(path):
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False, mmap_mode="r")
    if suffix in (".tif", ".tiff"):
        return tifffile.imread(path)
    with Image.open(path) as image:
        return np.array(image)


def _records(data, split, target):
    manifest = Path(data["manifest"]).expanduser().resolve()
    root = Path(data["root"]).expanduser() if data.get("root") else manifest.parent
    ids, files, rows = set(), {}, []
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            row = {key: value.strip() for key, value in row.items() if key and value}
            name, group = row["id"], row["split"]
            image = (root / row["optical"]).resolve()
            if name in ids or files.setdefault(image, group) != group:
                raise ValueError(f"Repeated sample or overlapping splits: {name}")
            ids.add(name)
            if split is not None and split != group:
                continue
            paths = image, root / row["elevation"], root / row[target]
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(path)
            shape = (int(row["height"]), int(row["width"]))
            if min(shape) < 1:
                raise ValueError(f"Invalid dimensions for {name}")
            rows.append((name, shape, paths, row))
    if not rows:
        raise ValueError(f"No {split} samples in {manifest}")
    return rows


def _image(path, options, shape, channels):
    x = _read(path)
    layout = options.get("layout", "auto").lower()
    if x.ndim == 2:
        x = x[None]
    elif layout == "hwc" or (layout == "auto" and x.shape == (*shape, channels)):
        x = x.transpose(2, 0, 1)
    if x.shape != (channels, *shape):
        raise ValueError(f"{path}: expected {channels} channels at {shape}, got {x.shape}")
    return x


def _normalize(x, options, region, bounds):
    rows, columns = region
    a = np.array(x[:, rows, columns], dtype=np.float32, order="C", copy=True)
    if not np.isfinite(a).all():
        fill = float(options.get("nan_fill", np.nan))
        if not np.isfinite(fill):
            raise ValueError("Non-finite image values require a finite nan_fill")
        np.nan_to_num(a, copy=False, nan=fill, posinf=fill, neginf=fill)
    if bounds is None:
        a /= float(options.get("scale", 1))
    else:
        lo, hi = bounds
        if hi == lo:
            a.fill(0)
        else:
            a -= lo
            a /= hi - lo
    a -= np.asarray(options.get("mean", 0), np.float32).reshape(-1, 1, 1)
    a /= np.asarray(options.get("std", 1), np.float32).reshape(-1, 1, 1)
    return torch.from_numpy(a)


def _size(value):
    pair = (value, value) if isinstance(value, int) else tuple(value)
    if len(pair) != 2 or min(pair) <= 0:
        raise ValueError(f"Invalid window size {value}")
    return pair


def _positions(length, size, step):
    end = max(0, length - size)
    return [*range(0, end, step), end]


def _stream(seed, epoch, purpose, index=0):
    key = ("balanced_epoch_random_crop_v1", seed, epoch, purpose, index)
    encoded = json.dumps(key, separators=(",", ":")).encode()
    return int(hashlib.sha256(encoded).hexdigest()[:16], 16)


class PairedTiles(Dataset):
    def __init__(self, config, split, training):
        self.data = config["data"]
        self.classes = config["model"]["num_classes"]
        self.ignore = self.data.get("ignore_index", 255)
        self.cache = OrderedDict()
        self.ranges = {}
        target = self.data.get("train_label_column" if training else "eval_label_column", "label")
        self.rows = _records(self.data, split, target)
        train = config.get("train", {})
        self.crop = _size(train.get("crop_size", 256)) if training else None
        self.mode = train.get("crop_mode", "random") if training else "full"
        self.aug = train.get("augment", True) if training else False
        self.seed = train.get("sampling_seed", train.get("seed", 42))
        self.epoch = 0
        self.order = list(range(len(self.rows)))
        if self.mode == "grid":
            step = _size(train.get("crop_stride") or self.crop)
            if any(s > c for s, c in zip(step, self.crop)):
                raise ValueError("Grid stride exceeds crop size")
            self.order = []
            for i, (_, shape, _, _) in enumerate(self.rows):
                axes = [_positions(*args) for args in zip(shape, self.crop, step)]
                self.order.extend(product([i], *axes))
        elif self.mode == "epoch_random_balanced":
            self.budget = train.get("samples_per_epoch", 2000)
            if self.budget < 1:
                raise ValueError("Empty sampling budget")
        elif self.mode not in ("random", "full"):
            raise ValueError(f"Unknown crop mode {self.mode}")

    def __len__(self):
        return len(self.order)

    def _load(self, i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        name, shape, paths, row = self.rows[i]
        tile = {}
        for key, path, channels in zip(("optical", "elevation"), paths, (3, 1)):
            cfg = self.data[key]
            x = tile[key] = _image(path, cfg, shape, channels)
            if cfg.get("normalization") == "tile_minmax" and (i, key) not in self.ranges:
                if row.get(key + "_min") and row.get(key + "_max"):
                    lo, hi = float(row[key + "_min"]), float(row[key + "_max"])
                else:
                    lo, hi = float(x.min()), float(x.max())
                    if not np.isfinite((lo, hi)).all() and "nan_fill" in cfg:
                        values = x[np.isfinite(x)]
                        lo = hi = float(cfg["nan_fill"])
                        if values.size:
                            lo, hi = min(lo, float(values.min())), max(hi, float(values.max()))
                if not np.isfinite((lo, hi)).all() or lo > hi:
                    raise ValueError(f"Invalid normalization range for {name}")
                self.ranges[i, key] = (lo, hi)
        mask = tile["label"] = _read(paths[-1])
        if mask.shape != shape or mask.dtype.kind not in "biu":
            raise ValueError(f"Expected a {shape} integer mask for {name}")
        self.cache[i] = tile
        if len(self.cache) > self.data.get("cache_tiles", 1):
            self.cache.popitem(last=False)
        return tile

    def __getitem__(self, index):
        rng = random
        if self.mode == "grid":
            i, y, x = self.order[index]
        else:
            i = self.order[index]
            if self.mode == "epoch_random_balanced":
                rng = random.Random(_stream(self.seed, self.epoch, "crop_and_augmentation", index))
            y = x = 0
            if self.crop:
                y, x = (rng.randrange(max(1, n - c + 1)) for n, c in zip(self.rows[i][1], self.crop))
        name, shape, _, _ = self.rows[i]
        h, w = self.crop or shape
        area = slice(y, y + h), slice(x, x + w)
        raw = self._load(i)
        batch = {key: _normalize(raw[key], self.data[key], area, self.ranges.get((i, key)))
                 for key in ("optical", "elevation")}
        label = torch.from_numpy(np.array(raw["label"][area], dtype=np.int64, copy=True))
        if "label_map" in self.data:
            mapped = torch.full_like(label, self.ignore)
            for old, new in self.data["label_map"].items():
                mapped[label == int(old)] = int(new)
            label = mapped
        if ((label != self.ignore) & ((label < 0) | (label >= self.classes))).any():
            raise ValueError(f"Invalid class in {name}")
        batch["label"] = label
        border = (0, w - label.size(1), 0, h - label.size(0))
        flips, turns = [], 0
        if self.aug:
            opts = self.aug if isinstance(self.aug, dict) else {}
            flips = [axis for axis, key in [(-1, "horizontal_flip"), (-2, "vertical_flip")]
                     if rng.random() < opts.get(key, 0.5)]
            if opts.get("rotate90", True):
                turns = rng.randrange(4) if w == h else rng.choice((0, 2))
        for key, value in batch.items():
            if any(border):
                value = pad(value, border, value=self.ignore) if key == "label" else pad(value, border, "replicate")
            if flips:
                value = value.flip(flips)
            if turns:
                value = torch.rot90(value, turns, (-2, -1))
            batch[key] = value.contiguous()
        batch["id"] = name if self.mode in ("full", "random") else f"{name}__y{y}_x{x}"
        return batch


def set_loader_epoch(loader, epoch):
    tiles = loader.dataset
    if tiles.mode == "epoch_random_balanced":
        tiles.epoch = epoch
        start = tiles.budget * epoch
        tiles.order = sorted(k % len(tiles.rows) for k in range(start, start + tiles.budget))
        random.Random(_stream(tiles.seed, epoch, "tile_order")).shuffle(tiles.order)
        loader.generator.manual_seed(_stream(tiles.seed, epoch, "loader_workers"))


def _worker_init(_):
    seed = torch.initial_seed() & 0xffffffff
    np.random.seed(seed)
    random.seed(seed)


def make_loader(config, split, training=False):
    dataset = PairedTiles(config, split, training)
    train = config.get("train", {})
    balanced = dataset.mode == "epoch_random_balanced"
    loader = DataLoader(dataset, batch_size=train.get("batch_size", 2) if training else 1,
                        shuffle=training and not balanced, num_workers=train.get("num_workers", 0),
                        generator=torch.Generator() if balanced else None,
                        worker_init_fn=_worker_init, pin_memory=torch.cuda.is_available())
    set_loader_epoch(loader, 0)
    return loader
