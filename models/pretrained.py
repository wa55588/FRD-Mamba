from pathlib import Path
import re

import torch
from torch import nn


def initialize_encoders(optical: nn.Module, auxiliary: nn.Module, path: str | Path) -> None:
    payload = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    weights = payload.get("model", payload)
    mapped = {}
    for name, tensor in weights.items():
        if name in {"norm.weight", "norm.bias", "head.weight", "head.bias"}:
            continue
        key = re.sub(r"^layers\.(\d+)\.downsample\.", r"downsamples.\1.", name)
        if key in mapped or not torch.is_tensor(tensor):
            raise ValueError(f"Invalid checkpoint entry {name}")
        mapped[key] = tensor

    def complete(branch, single_channel):
        state = branch.state_dict()
        core = {key for key in state if ".axis_local_gate." not in key}
        if core != mapped.keys():
            raise ValueError(f"Encoder checkpoint mismatch: {sorted(core ^ mapped.keys())[:4]}")
        for key, value in mapped.items():
            if single_channel and key == "patch_embed.proj.weight":
                value = value.sum(1, keepdim=True)
            if value.shape != state[key].shape:
                raise ValueError(f"Encoder weight shape mismatch at {key}")
            state[key] = value
        return state

    rgb = complete(optical, False)
    aux = complete(auxiliary, True)
    optical.load_state_dict(rgb, strict=True)
    auxiliary.load_state_dict(aux, strict=True)
