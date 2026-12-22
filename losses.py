from collections.abc import Sequence

import torch
from torch import Tensor
import torch.nn.functional as F


def segmentation_loss(output, labels: Tensor, weights: Sequence[float], ignore_index: int = 255) -> Tensor:
    if isinstance(output, Tensor):
        heads, weights = [output], [1.0]
    else:
        heads = [output["logits"], *output["aux_logits"]]
    if len(weights) != len(heads) or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError("Invalid supervision weights")
    if not torch.any(labels != ignore_index):
        return sum(head.mean() * 0 for head in heads)

    def cross_entropy(logits):
        logits = logits.float()
        if logits.shape[-2:] != labels.shape[-2:]:
            logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
        return F.cross_entropy(logits, labels, ignore_index=ignore_index)

    return sum(w * cross_entropy(h) for h, w in zip(heads, weights)) / sum(weights)
