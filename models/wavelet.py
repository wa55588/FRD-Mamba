import torch.nn.functional as F
from torch import Tensor


BANDS = ("ll", "lh", "hl", "hh")


def haar_dwt2(x: Tensor) -> dict[str, Tensor]:
    h, w = x.shape[-2:]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    top, bottom = x[..., ::2, :], x[..., 1::2, :]
    left, right = top[..., ::2], top[..., 1::2]
    low, high = left + right, left - right
    u, v = bottom[..., ::2], bottom[..., 1::2]
    return dict(zip(BANDS, (
        (low + u + v) / 2,
        (low - u - v) / 2,
        (high + u - v) / 2,
        (high - u + v) / 2,
    )))
