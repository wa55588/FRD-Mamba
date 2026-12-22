import argparse
import json
from pathlib import Path

import torch

from data import make_loader
from engine import evaluate, load_config, make_model


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--data-root", type=Path)
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--split", choices=("val", "test"), default="test")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    device = torch.device(args.device)
    cfg = load_config(args.config, args.data_root, args.manifest)
    loader = make_loader(cfg, args.split)
    model = make_model(cfg, device, checkpoint=args.checkpoint)
    scores = evaluate(model, loader, cfg, device)
    result = json.dumps(dict(split=args.split, **scores), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            print(result, file=f)
    print(result)


if __name__ == "__main__":
    main()
