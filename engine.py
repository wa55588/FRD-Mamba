import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from losses import segmentation_loss
from metrics import Metrics
from models import SAFDMamba


def load_config(filename: str | Path, data_root=None, manifest=None) -> dict:
    path = Path(filename).expanduser().resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for section, name in (("data", "manifest"), ("data", "root"),
                          ("train", "output_dir"), ("model", "pretrained_weights")):
        value = cfg[section].get(name)
        if value:
            cfg[section][name] = str((path.parent / Path(value).expanduser()).resolve())
    if manifest:
        csv_path = Path(manifest).expanduser().resolve()
        cfg["data"].update(manifest=str(csv_path), root=str(csv_path.parent))
    if data_root:
        cfg["data"]["root"] = str(Path(data_root).expanduser().resolve())
    return cfg


def make_model(cfg, device, checkpoint=None, pretrained=None) -> nn.Module:
    options = cfg["model"].copy()
    if device.type == "cpu":
        options["scan_backend"] = "reference"
    if checkpoint is not None:
        options["pretrained_weights"] = None
    elif pretrained:
        options["pretrained_weights"] = pretrained
    model = SAFDMamba(**options)
    if checkpoint is not None:
        restore(model, checkpoint)
    return model.to(device)


def restore(model: nn.Module, checkpoint: str | Path) -> None:
    obj = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(obj.get("model", obj.get("state_dict", obj)), strict=True)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def adamw(model: nn.Module, options: dict):
    decay, excluded = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            exempt = (parameter.ndim < 2 or name.endswith((".bias", ".dt_projs_bias", ".dt_proj_bias"))
                      or getattr(parameter, "_no_weight_decay", False))
            (excluded if exempt else decay).append(parameter)
    groups = [{"params": decay, "weight_decay": options["weight_decay"]},
              {"params": excluded, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=options["lr"], weight_decay=0.0)


def train_epoch(model, batches, optimizer, cfg, device):
    model.train()
    train = cfg["train"]
    steps = train["accumulation_steps"]
    ignore = cfg["data"]["ignore_index"]
    weights = train["deep_supervision_weights"]
    if steps < 1:
        raise ValueError("accumulation_steps must be positive")

    def update(count):
        if count != steps:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(steps / count)
        nn.utils.clip_grad_norm_(model.parameters(), train["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    optimizer.zero_grad(set_to_none=True)
    pending = samples = 0
    total = 0.0
    interval = train.get("progress_every", 0)
    for i, batch in enumerate(batches, 1):
        labels = batch["label"].to(device)
        if not torch.any(labels != ignore):
            continue
        result = model(batch["optical"].to(device), batch["elevation"].to(device))
        loss = segmentation_loss(result, labels, weights, ignore)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        (loss / steps).backward()
        total += loss.detach().item() * len(labels)
        samples += len(labels)
        pending += 1
        if pending == steps:
            update(pending)
            pending = 0
        if interval and i % interval == 0:
            print(f"batch {i}/{len(batches)} loss={total / samples:.6f}", flush=True)
    if pending:
        update(pending)
    if not samples:
        raise ValueError("No labeled samples in training split")
    return total / samples


def starts(length, size, stride):
    if not 0 < stride <= size:
        raise ValueError("Stride must be positive and at most the tile length")
    end = max(0, length - size)
    return [*range(0, end, stride), end]


@torch.inference_mode()
def tiled_prediction(model, batch, cfg, device):
    x, z = batch["optical"], batch["elevation"]
    h, w = x.shape[-2:]
    options = cfg["inference"]
    th, tw = options["tile_size"]
    sh, sw = options["stride"]
    total = torch.zeros(len(x), cfg["model"]["num_classes"], h, w)
    visits = torch.zeros(h, w)
    for row in starts(h, th, sh):
        for col in starts(w, tw, sw):
            region = (..., slice(row, row + th), slice(col, col + tw))
            hh, ww = visits[region].shape
            inputs = [v[region].to(device) for v in (x, z)]
            if (hh, ww) != (th, tw):
                inputs = [F.pad(v, (0, tw - ww, 0, th - hh), mode="replicate") for v in inputs]
            pred = model(*inputs).float().cpu()
            if not torch.isfinite(pred).all():
                raise FloatingPointError("Non-finite logits")
            total[region].add_(pred[..., :hh, :ww])
            visits[region].add_(1)
    return total.div_(visits).argmax(1)


@torch.inference_mode()
def evaluate(model, batches, cfg, device) -> dict:
    model.eval()
    meter = Metrics(cfg["model"]["num_classes"], cfg["metrics"]["mean_classes"],
                    cfg["data"]["ignore_index"])
    for batch in batches:
        meter.update(tiled_prediction(model, batch, cfg, device), batch["label"])
    return meter.compute()
