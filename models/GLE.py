from __future__ import annotations

import torch
from torch import Tensor, nn

from .decoder import SqueezeExcitation

__all__ = ["GLE", "MSAASpatialBranch"]


def _width(channels: int, reduction: int) -> int:
    if any(type(v) is not int or v < 1 for v in (channels, reduction)):
        raise ValueError("Both channels and reduction must be positive integers")
    return max(channels // reduction, 1)


def _check_input(x: Tensor, channels: int) -> None:
    if not isinstance(x, Tensor) or not x.is_floating_point():
        raise TypeError("Excitation requires a floating-point tensor")
    if x.ndim != 4 or x.size(1) != channels or not x.numel():
        raise ValueError(f"Expected a nonempty BCHW tensor with {channels} channels")


class _SpatialMask(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(1, keepdim=True)
        peak = x.amax(1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat((mean, peak), 1)))


class MSAASpatialBranch(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.channels, self.reduction = channels, reduction
        hidden = self.hidden_channels = _width(channels, reduction)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.conv3, self.conv5, self.conv7 = (
            nn.Conv2d(hidden, hidden, k, padding=k // 2) for k in (3, 5, 7)
        )
        self.spatial_attention = _SpatialMask()
        self.restore = nn.Conv2d(hidden, channels, 1)

    def compute_spatial_features(self, x: Tensor) -> Tensor:
        _check_input(x, self.channels)
        shared = self.reduce(x)
        features = self.conv3(shared) + self.conv5(shared)
        features = features + self.conv7(shared)
        return features * self.spatial_attention(features)

    def forward(self, x: Tensor) -> Tensor:
        masked = self.compute_spatial_features(x)
        return self.restore(masked)


class GLE(nn.Module):
    def __init__(self, channels: int, *, global_branch: SqueezeExcitation | None = None,
                 reduction: int = 16, spatial_reduction: int = 4,
                 zero_init_local: bool = True) -> None:
        super().__init__()
        hidden = _width(channels, reduction)
        _width(channels, spatial_reduction)
        if not isinstance(zero_init_local, bool):
            raise ValueError("zero_init_local requires a boolean")
        self.channels, self.reduction = channels, reduction
        self.spatial_reduction = spatial_reduction
        self.zero_init_local = zero_init_local

        if global_branch is None:
            global_branch = SqueezeExcitation(channels, reduction)
        elif not isinstance(global_branch, SqueezeExcitation) or any(
            (layer.in_channels, layer.out_channels) != shape
            for layer, shape in (
                (global_branch.fc1, (channels, hidden)),
                (global_branch.fc2, (hidden, channels)),
            )
        ):
            raise ValueError("Incompatible channel excitation branch")

        self.global_branch = global_branch
        local = MSAASpatialBranch(channels, spatial_reduction)
        self.local_branch = local.to(global_branch.fc1.weight)
        if zero_init_local:
            for parameter in local.restore.parameters():
                nn.init.zeros_(parameter)

    def compute_scores(self, x: Tensor) -> tuple[Tensor, Tensor]:
        _check_input(x, self.channels)
        return self.global_branch.scores(x), self.local_branch(x)

    def forward(self, x: Tensor) -> Tensor:
        channel, spatial = self.compute_scores(x)
        weights = self.global_branch.gate(channel + spatial)
        return x * weights
