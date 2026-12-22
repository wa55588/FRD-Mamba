import argparse
import json
from pathlib import Path

import torch

from data import make_loader, set_loader_epoch
from engine import adamw, evaluate, load_config, make_model, restore, seed_all, train_epoch


def fit(config, device, output: Path, pretrained=None):
    train = config["train"]
    split = train["selection_split"]
    interval = train.get("test_interval", 1) if split == "test" else 1
    epochs = train["epochs"]
    if split not in {"val", "test"} or interval < 1 or epochs < 1:
        raise ValueError("Invalid evaluation schedule")
    if train["optimizer"] != "adamw" or train["scheduler"] != "cosine":
        raise ValueError("Expected AdamW with cosine learning rate scheduling")
    seed_all(train["seed"])
    batches = make_loader(config, "train", training=True)
    selection = make_loader(config, split)
    model = make_model(config, device, pretrained=pretrained)
    optimizer = adamw(model, train)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    output.mkdir(parents=True, exist_ok=False)
    best_path = output / "best.pt"
    best, best_epoch = -1.0, None
    print(f"selection_split={split} interval={interval}", flush=True)
    for epoch in range(1, epochs + 1):
        set_loader_epoch(batches, epoch - 1)
        loss = train_epoch(model, batches, optimizer, config, device)
        record = {"epoch": epoch, "loss": loss, "lr": optimizer.param_groups[0]["lr"]}
        if epoch % interval == 0 or epoch == epochs:
            scores = evaluate(model, selection, config, device)
            record[split] = scores
            score = scores["miou"]
            if score is None:
                raise ValueError("No valid classes in the selection split")
            if score > best:
                best, best_epoch = score, epoch
                pending = output / "best.tmp"
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "selection_split": split, "miou": score}, pending)
                pending.replace(best_path)
        scheduler.step()
        with (output / "history.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(record, allow_nan=False), file=f)
        print(f"epoch={epoch}/{epochs} loss={loss:.6f} best_{split}_miou={best:.6f}", flush=True)
    restore(model, best_path)
    testing = selection if split == "test" else make_loader(config, "test")
    report = {"selection_split": split, "best_epoch": best_epoch, "best_miou": best,
              "test": evaluate(model, testing, config, device)}
    (output / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--data-root", type=Path)
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--pretrained", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    cfg = load_config(args.config, args.data_root, args.manifest)
    folder = args.output or Path(cfg["train"]["output_dir"])
    if folder.exists():
        cli.error(f"Choose a new --output directory: {folder} already exists")
    result = fit(cfg, torch.device(args.device), folder, args.pretrained)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
