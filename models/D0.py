# Modified for FRD-Mamba. See NOTICE.
from __future__ import annotations

from math import isfinite

import torch
from torch import Tensor, nn


def _widths(*sizes: int) -> None:
    if any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("Channel widths must be positive integers")


def _check_pair(a: Tensor, b: Tensor, widths: tuple[int, int]) -> None:
    if a.ndim != 4 or b.ndim != 4 or (a.size(1), b.size(1)) != widths:
        raise ValueError(f"Expected two BCHW tensors with channel counts {widths}")
    if a.size(0) != b.size(0) or a.shape[2:] != b.shape[2:]:
        raise ValueError("Both modalities must share a batch and image grid")


def _project(src: int, dst: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(src, dst, 1, bias=False), nn.GroupNorm(1, dst))


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int | None = None,
                 out_features: int | None = None, drop: float = 0.0) -> None:
        super().__init__()
        inner = in_features if hidden_features is None else hidden_features
        output = in_features if out_features is None else out_features
        _widths(in_features, inner, output)
        if not 0 <= drop < 1:
            raise ValueError("Expected a dropout probability in [0, 1)")
        self.fc1 = _project(in_features, inner)
        self.dwconv = nn.Sequential(
            nn.Conv2d(inner, inner, 3, padding=1, groups=inner),
            nn.ReLU6(inplace=True),
        )
        self.fc2 = _project(inner, output)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.drop(self.dwconv(self.fc1(x)))
        return self.drop(self.fc2(hidden))


class D0CascadeFusion(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, drop: float = 0.0) -> None:
        super().__init__()
        _widths(channels)
        self.channels = channels
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.catconv1 = nn.Conv2d(channels * 2, channels, 1)
        self.mlp1, self.mlp2 = (MLP(channels, channels * 4, drop=drop) for _ in range(2))
        self.catconv2 = nn.Conv2d(channels * 2, channels, 1)
        self.fc1, self.fc2 = (nn.Conv2d(channels, channels, 1) for _ in range(2))

    def _calibrate(self, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        descriptor = self.avgpool(self.catconv1(torch.cat((a, b), 1)))
        scales = self.mlp1(descriptor).sigmoid(), self.mlp2(descriptor).sigmoid()
        return a * scales[0], b * scales[1]

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        _check_pair(x1, x2, (self.channels, self.channels))
        a, b = self._calibrate(x1, x2)
        joint = self.catconv2(torch.cat((a, b), 1))
        weights = self.fc1(joint).softmax(1), self.fc2(joint).softmax(1)
        return a * weights[0] + b * weights[1]


class D0(nn.Module):
    def __init__(self, in_optical: int = 3, in_elevation: int = 1,
                 channels: int = 16, alpha: float = 1.0) -> None:
        super().__init__()
        _widths(in_optical, in_elevation, channels)
        self.in_optical, self.in_elevation = in_optical, in_elevation
        self.channels, self.alpha = channels, float(alpha)
        if not isfinite(self.alpha):
            raise ValueError("Detail scale must be finite")
        self.optical_stem, self.elevation_stem = (
            nn.Conv2d(width, channels, 3, padding=1) for width in (in_optical, in_elevation)
        )
        self.bypass = nn.Conv2d(channels * 2, channels, 1)
        self.cascade = D0CascadeFusion(channels)
        self.register_load_state_dict_pre_hook(self._upgrade_cascade_keys)

    @staticmethod
    def _upgrade_cascade_keys(module, state_dict, prefix, *args):
        old = prefix + "cfm."
        for key in tuple(state_dict):
            if key.startswith(old):
                new = prefix + "cascade." + key[len(old):]
                if new in state_dict:
                    raise RuntimeError(f"Conflicting checkpoint keys: {key} and {new}")
                state_dict[new] = state_dict.pop(key)

    def forward(self, optical: Tensor, elevation: Tensor) -> Tensor:
        _check_pair(optical, elevation, (self.in_optical, self.in_elevation))
        pair = self.optical_stem(optical), self.elevation_stem(elevation)
        base = self.bypass(torch.cat(pair, dim=1))
        return base + self.alpha * self.cascade(*pair)
