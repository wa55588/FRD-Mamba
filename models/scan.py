from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ScanBackend = Literal["reference", "mamba"]


def check_backend(name: str) -> None:
    if name not in {"mamba", "reference"}:
        raise ValueError(f"Unknown scan backend: {name}")


def _validate(u, dt, A, B, C, D, z, bias) -> None:
    if u.ndim != 3 or min(u.shape) < 1 or dt.shape != u.shape:
        raise ValueError("Scan inputs require matching nonempty BCL tensors")
    batch, channels, length = u.shape
    if A.ndim != 2 or A.size(0) != channels or A.size(1) < 1:
        raise ValueError("Invalid transition matrix")
    states = A.size(1)
    for coeff in (B, C):
        if coeff.shape in ((channels, states), (batch, states, length)):
            continue
        if (coeff.ndim != 4 or coeff.size(0) != batch or coeff.shape[-2:] != (states, length)
                or not coeff.size(1) or channels % coeff.size(1)):
            raise ValueError("Invalid coefficient dimensions or group count")
    for arg, shape in ((D, (channels,)), (z, u.shape), (bias, (channels,))):
        if arg is not None and arg.shape != shape:
            raise ValueError(f"Expected {shape}, received {arg.shape}")
    for x in (u, dt, A, B, C, D, z, bias):
        if x is not None:
            if x.device != u.device:
                raise ValueError("Scan tensors must share a device")
            if not x.is_floating_point():
                raise TypeError("Scan inputs must be real floating-point tensors")


def _coefficient_reader(x: Tensor, channels: int):
    if x.ndim == 2:
        return lambda t: x
    if x.ndim == 3:
        x = x.unsqueeze(1)
    by_time = x.movedim(-1, 0)
    if x.size(1) in (1, channels):
        return by_time.__getitem__
    copies = channels // x.size(1)
    return lambda t: by_time[t].repeat_interleave(copies, 1)


def _recur(u, dt, A, B, C, D, z, bias, softplus):
    if bias is not None:
        dt = dt + bias[:, None]
    if softplus:
        dt = F.softplus(dt)
    write, read = (_coefficient_reader(w, u.size(1)) for w in (B, C))
    hidden = u.new_zeros((u.size(0), *A.shape))
    series = []
    for t, (step, signal) in enumerate(zip(dt.unbind(-1), u.unbind(-1))):
        step = step.unsqueeze(-1)
        hidden = (A * step).exp() * hidden + step * write(t) * signal.unsqueeze(-1)
        series.append((read(t) * hidden).sum(-1))
    y = torch.stack(series, -1)
    if D is not None:
        y = y + u * D[:, None]
    return (y if z is None else y * F.silu(z)), hidden


def selective_scan(
    u: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor,
    D: Tensor | None = None, z: Tensor | None = None, delta_bias: Tensor | None = None,
    delta_softplus: bool = True, return_last_state: bool = False, *,
    backend: ScanBackend = "reference",
) -> Tensor | tuple[Tensor, Tensor]:
    check_backend(backend)
    args = (u, delta, A, B, C, D, z, delta_bias)
    _validate(*args)
    double = any(t is not None and t.dtype == torch.float64 for t in args)
    if backend == "reference":
        precision = torch.float64 if double else torch.float32
        tensors = [None if t is None else t.to(precision) for t in args]
        result, last = _recur(*tensors, delta_softplus)
    else:
        if not u.is_cuda:
            raise RuntimeError("The mamba backend requires CUDA tensors")
        if double:
            raise TypeError("Use the reference backend for double precision")
        try:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        except (ImportError, RuntimeError, OSError) as e:
            raise RuntimeError("Install mamba-ssm for your CUDA and PyTorch versions") from e
        with torch.autocast("cuda", enabled=False):
            tensors = [None if t is None else t.float().contiguous() for t in args]
            native = selective_scan_fn(*tensors, delta_softplus=delta_softplus,
                                       return_last_state=return_last_state)
        result, last = native if return_last_state else (native, None)
    output = result.to(u.dtype)
    return (output, last) if return_last_state else output


def selective_scan_reference(
    u: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor,
    D: Tensor | None = None, z: Tensor | None = None, delta_bias: Tensor | None = None,
    delta_softplus: bool = True, return_last_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    return selective_scan(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)


selective_scan_ref = selective_scan_reference


def cross_scan_2d(x: Tensor) -> Tensor:
    if x.ndim != 4 or not x.numel():
        raise ValueError("Expected a nonempty BCHW image")
    rows, columns = x.flatten(2), x.transpose(-2, -1).flatten(2)
    return torch.stack([rows, columns, rows.flip(-1), columns.flip(-1)], dim=1)


def aligned_paths(paths: Tensor, height: int, width: int) -> tuple[Tensor, ...]:
    if (paths.ndim != 4 or paths.size(1) != 4 or min(height, width) < 1
            or paths.size(-1) != height * width):
        raise ValueError("Expected four paths matching the spatial grid")
    left, down, right, up = paths.unbind(1)

    def horizontal(path):
        return path.unflatten(-1, (width, height)).transpose(-2, -1).flatten(2)

    return left, right.flip(-1), horizontal(down), horizontal(up.flip(-1))


def cross_merge_2d(scanned: Tensor, height: int, width: int) -> Tensor:
    a, b, c, d = aligned_paths(scanned, height, width)
    return ((a + b) + (c + d)).unflatten(-1, (height, width)) / 4


def project_paths(paths: Tensor, projection: Tensor, steps: Tensor, states: int):
    packed = torch.einsum("bkil,koi->bkol", paths, projection)
    latent, B, C = packed.split((steps.size(-1), states, states), 2)
    dt = torch.einsum("bkil,koi->bkol", latent, steps)
    return dt.flatten(1, 2), B, C


def initial_bias(random: Tensor, low: float, high: float, floor: float) -> Tensor:
    lo = math.log(low)
    target = (random * (math.log(high) - lo) + lo).exp().clamp_min(floor)
    return target + (-torch.expm1(-target)).log()


class CrossConditionedScan2D(nn.Module):
    def __init__(self, channels: int, d_state: int = 16, dt_rank: int | str = "auto",
                 backend: ScanBackend = "mamba", *, condition_channels: int | None = None,
                 dt_min: float = 1e-3, dt_max: float = .1, dt_init_floor: float = 1e-4):
        super().__init__()
        check_backend(backend)
        source = channels if condition_channels is None else condition_channels
        rank = (channels + 15) // 16 if dt_rank == "auto" else dt_rank
        if not isinstance(rank, int) or min(rank, d_state, channels, source) < 1:
            raise ValueError("Scan dimensions must be positive")
        if not (0 < dt_min <= dt_max and 0 < dt_init_floor <= dt_max):
            raise ValueError("Invalid time-step range")
        self.channels, self.condition_channels = channels, source
        self.backend, self.d_state, self.dt_rank = backend, d_state, rank
        self.dt_min, self.dt_max, self.dt_init_floor = dt_min, dt_max, dt_init_floor
        self.x_proj_weight = nn.Parameter(torch.empty(4, rank + d_state * 2, source))
        self.dt_proj_weight = nn.Parameter(torch.empty(4, channels, rank))
        self.dt_proj_bias = nn.Parameter(torch.empty(4, channels))
        self.A_log = nn.Parameter(torch.empty(channels * 4, d_state, dtype=torch.float32))
        self.D = nn.Parameter(torch.ones(channels * 4, dtype=torch.float32))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        for matrix in self.x_proj_weight.unbind():
            nn.init.kaiming_uniform_(matrix, a=math.sqrt(5))
        bound = self.dt_rank ** -0.5
        self.dt_proj_weight.uniform_(-bound, bound)
        noise = torch.rand_like(self.dt_proj_bias, dtype=torch.float32)
        self.dt_proj_bias.copy_(initial_bias(noise, self.dt_min, self.dt_max, self.dt_init_floor))
        rates = torch.arange(1, 1 + self.d_state, dtype=torch.float32, device=self.D.device)
        self.A_log.copy_(rates.log())
        self.D.fill_(1)
        for p in (self.A_log, self.D):
            p._no_weight_decay = True
        for p in (self.A_log, self.D, self.dt_proj_weight, self.dt_proj_bias):
            p._no_reinit = True

    def forward(self, u: Tensor, condition: Tensor) -> Tensor:
        if u.ndim != 4 or u.size(1) != self.channels:
            raise ValueError("Unexpected content shape")
        n, c, h, w = u.shape
        if condition.shape != (n, self.condition_channels, h, w) or condition.device != u.device:
            raise ValueError("The conditioning map must match the scan grid and device")
        if not (u.is_floating_point() and condition.is_floating_point()):
            raise TypeError("Expected floating-point maps")
        dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
        with torch.autocast(u.device.type, enabled=False):
            paths = cross_scan_2d(u.to(dtype))
            dt, B, C = project_paths(cross_scan_2d(condition.to(dtype)), self.x_proj_weight.to(dtype),
                                     self.dt_proj_weight.to(dtype), self.d_state)
            result = selective_scan(paths.flatten(1, 2), dt, -self.A_log.to(dtype).exp(),
                                    B.contiguous(), C.contiguous(), self.D.to(dtype),
                                    delta_bias=self.dt_proj_bias.to(dtype).flatten(), backend=self.backend)
            return cross_merge_2d(result.reshape(n, 4, c, h * w), h, w).to(u.dtype)
