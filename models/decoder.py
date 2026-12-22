from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import torch
from torch import Tensor, nn


def _upsample(src: int, dst: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(src, dst, 2, stride=2)


def _join(feature: Tensor, context: Tensor) -> Tensor:
    if feature.size(0) != context.size(0) or feature.shape[2:] != context.shape[2:]:
        raise ValueError("Decoder and skip grids must agree in batch, height and width")
    return torch.cat((feature, context), dim=1)


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = max(g for g in range(1, 9) if out_channels % g == 0)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.act1 = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        if in_channels == out_channels:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.act2 = nn.LeakyReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        skip = self.projection(x)
        hidden = self.act1(self.norm1(self.conv1(x)))
        return self.act2(self.norm2(self.conv2(hidden)) + skip)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        width = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, width, 1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(width, channels, 1)
        self.gate = nn.Sigmoid()

    def scores(self, x: Tensor) -> Tensor:
        pooled = self.pool(x)
        return self.fc2(self.act(self.fc1(pooled)))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gate(self.scores(x))


class _SkipStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = _upsample(in_channels, out_channels)
        self.refine = ResidualConvBlock(out_channels * 2, out_channels)
        self.se = SqueezeExcitation(out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        merged = _join(self.up(x), skip)
        return self.se(self.refine(merged))


class SEResDecoder(nn.Module):
    def __init__(self, channels: Sequence[int] = (96, 192, 384, 768),
                 detail_channels: int = 16, num_classes: int = 6,
                 deep_supervision: bool = True) -> None:
        super().__init__()
        self.channels = tuple(channels)
        widths = (*self.channels, detail_channels, num_classes)
        if len(widths) != 6 or any(type(n) is not int or n < 1 for n in widths):
            raise ValueError("Expected four stage widths and positive detail and class counts")
        self.detail_channels = detail_channels
        self.num_classes = num_classes
        self.deep_supervision = bool(deep_supervision)
        self.stage5, self.stage6, self.stage7 = (
            _SkipStage(src, dst) for src, dst in pairwise(reversed(self.channels))
        )
        self.stage8_up1 = _upsample(self.channels[0], 32)
        self.stage8_up2 = _upsample(32, 32)
        self.stage8_refine = ResidualConvBlock(detail_channels + 32, 32)
        self.stage8_se = SqueezeExcitation(32)
        self.head = nn.Conv2d(32, num_classes, 1)
        aux_widths = self.channels[:3] if self.deep_supervision else ()
        self.aux_heads = nn.ModuleList(nn.Conv2d(n, num_classes, 1) for n in aux_widths)

    def _full_resolution(self, x: Tensor, detail: Tensor) -> Tensor:
        up = self.stage8_up2(self.stage8_up1(x))
        merged = self.stage8_refine(_join(up, detail))
        return self.head(self.stage8_se(merged))

    def forward(self, deepest: Tensor, skips: Sequence[Tensor], detail: Tensor,
                input_size: Sequence[int]) -> Tensor | dict[str, Tensor | list[Tensor]]:
        size = tuple(input_size)
        if len(size) != 2 or any(not isinstance(d, int) or d <= 0 for d in size):
            raise ValueError("Expected a positive (height, width) pair")
        if len(skips) != 3 or detail.shape[-2:] != size:
            raise ValueError("Expected skips F1 to F3 and a full-resolution detail map")
        widths = (*self.channels, self.detail_channels)
        for feature, width in zip((*skips, deepest, detail), widths):
            if feature.ndim != 4 or feature.size(1) != width:
                raise ValueError(f"Expected a BCHW tensor with {width} channels")

        x = deepest
        levels = []
        for stage, skip in zip((self.stage5, self.stage6, self.stage7), reversed(skips)):
            x = stage(x, skip)
            levels.append(x)
        logits = self._full_resolution(x, detail)
        if not self.training or not self.deep_supervision:
            return logits
        auxiliary = [head(z) for head, z in zip(self.aux_heads, reversed(levels))]
        return {"logits": logits, "aux_logits": auxiliary}
