from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .scan import (ScanBackend, aligned_paths, check_backend, cross_scan_2d,
                   initial_bias, project_paths, selective_scan)


def _bchw(x: Tensor) -> Tensor:
    return x.movedim(-1, 1).contiguous()


class AxisLocalGate(nn.Module):
    def __init__(self, channels: int, reduction: int = 32, min_channels: int = 8, *,
                 device=None, dtype=None):
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (channels, reduction, min_channels)):
            raise ValueError("Gate dimensions must be positive integers")
        self.channels, self.reduction, self.min_channels = channels, reduction, min_channels
        size = self.hidden_channels = max(channels // reduction, min_channels)
        conv = partial(nn.Conv2d, device=device, dtype=dtype)
        self.reduce = conv(channels, size, 1)
        self.row_proj = conv(size, channels, 1)
        self.col_proj = conv(size, channels, 1)
        self.local_dw = conv(size, size, 3, groups=size, padding=1)
        self.local_act = nn.SiLU()
        self.local_proj = conv(size, channels, 1)
        nn.init.dirac_(self.local_dw.weight, groups=size)
        nn.init.zeros_(self.local_dw.bias)
        for head in (self.row_proj, self.col_proj, self.local_proj):
            for param in head.parameters():
                nn.init.zeros_(param)

    def forward(self, z: Tensor) -> Tensor:
        if z.ndim != 4 or z.size(1) != self.channels or not z.numel():
            raise ValueError("Unexpected gate input shape")
        if not z.is_floating_point():
            raise TypeError("Expected a floating-point gate input")
        features = self.reduce(z)
        rows = self.row_proj(features.mean(-1, keepdim=True))
        cols = self.col_proj(features.mean(-2, keepdim=True))
        local = self.local_proj(self.local_act(self.local_dw(features)))
        return (rows + cols + local).sigmoid() * 2


class PatchEmbed2D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)
        self.norm = nn.Identity() if norm_layer is None else norm_layer(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.proj(x).movedim(1, -1))


class PatchMerging2D(nn.Module):
    def __init__(self, dim: int, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(dim * 4, dim * 2, bias=False)
        self.norm = norm_layer(dim * 4)

    def forward(self, x: Tensor) -> Tensor:
        n, h, w, c = x.shape
        h, w = h // 2, w // 2
        cells = x[:, :2*h, :2*w].reshape(n, h, 2, w, 2, c)
        patches = cells.permute(0, 1, 3, 4, 2, 5).flatten(3)
        return self.reduction(self.norm(patches))


class SS2D(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 3, expand: float = 2,
                 dt_rank: int | str = "auto", dt_min=1e-3, dt_max=.1, dt_init="random",
                 dt_scale=1., dt_init_floor=1e-4, dropout=0., conv_bias=True, bias=False,
                 device=None, dtype=None, *, scan_backend: ScanBackend = "mamba", **kwargs):
        super().__init__()
        check_backend(scan_backend)
        self.scan_backend = scan_backend
        self.d_model, self.d_state = d_model, d_state
        self.d_conv, self.expand = d_conv, expand
        width = self.d_inner = int(d_model * expand)
        rank = self.dt_rank = (d_model + 15) // 16 if dt_rank == "auto" else int(dt_rank)
        linear = partial(nn.Linear, device=device, dtype=dtype)
        self.in_proj = linear(d_model, 2 * width, bias=bias)
        self.conv2d = nn.Conv2d(width, width, d_conv, padding=(d_conv - 1) // 2,
                                groups=width, bias=conv_bias, device=device, dtype=dtype)
        self.act = nn.SiLU()
        matrices = torch.empty(4, rank + 2 * d_state, width, device=device, dtype=dtype)
        for m in matrices:
            nn.init.kaiming_uniform_(m, a=math.sqrt(5))
        self.x_proj_weight = nn.Parameter(matrices)
        steps = []
        spread = rank ** -.5 * dt_scale
        for _ in range(4):
            proj = linear(rank, width)
            if dt_init == "constant":
                nn.init.constant_(proj.weight, spread)
            elif dt_init == "random":
                nn.init.uniform_(proj.weight, -spread, spread)
            else:
                raise ValueError(f"Unknown step initialization: {dt_init}")
            noise = torch.rand_like(proj.bias)
            steps.append((proj.weight, initial_bias(noise, dt_min, dt_max, dt_init_floor)))
        self.dt_projs_weight, self.dt_projs_bias = (nn.Parameter(torch.stack(group)) for group in zip(*steps))
        rates = torch.arange(1, d_state + 1, device=device, dtype=torch.float32)
        self.A_logs = nn.Parameter(rates.log().repeat(4 * width, 1))
        self.Ds = nn.Parameter(torch.ones(4 * width, device=device))
        self.A_logs._no_weight_decay = self.Ds._no_weight_decay = True
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = linear(width, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.axis_local_gate = self.gate_dwconv = None

    def forward_core(self, x: Tensor) -> tuple[Tensor, ...]:
        paths = cross_scan_2d(x)
        dt, write, read = project_paths(paths, self.x_proj_weight, self.dt_projs_weight, self.d_state)
        y = selective_scan(paths.flatten(1, 2).float(), dt.contiguous().float(),
                           -self.A_logs.float().exp(), write.float(), read.float(), self.Ds.float(),
                           delta_bias=self.dt_projs_bias.float().flatten(), backend=self.scan_backend)
        return aligned_paths(y.reshape_as(paths), *x.shape[-2:])

    def forward(self, x: Tensor) -> Tensor:
        content, z = self.in_proj(x).chunk(2, -1)
        a, b, c, d = self.forward_core(self.act(self.conv2d(_bchw(content))))
        merged = (a + b + c + d).transpose(1, 2).contiguous().reshape_as(z)
        gate = F.silu(z)
        if self.axis_local_gate is not None:
            gate = gate * self.axis_local_gate(_bchw(z)).movedim(1, -1).contiguous()
        return self.dropout(self.out_proj(self.out_norm(merged) * gate))


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        if not 0 <= drop_prob < 1:
            raise ValueError("Drop probability must be in [0,1)")
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if self.training and self.drop_prob:
            keep = 1 - self.drop_prob
            mask = x.new_empty([len(x)] + [1] * (x.ndim - 1)).uniform_()
            return (x / keep) * (mask + keep).floor()
        return x


class VSSBlock(nn.Module):
    def __init__(self, hidden_dim, drop_path=0., norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 attn_drop_rate=0., d_state=16, *, scan_backend="mamba", **kwargs):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(hidden_dim, d_state, dropout=attn_drop_rate,
                                   scan_backend=scan_backend, **kwargs)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        update = self.self_attention(self.ln_1(x))
        return x + self.drop_path(update)


class VSSLayer(nn.Module):
    def __init__(self, dim, depth, attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm,
                 downsample=None, use_checkpoint=False, d_state=16, *, scan_backend="mamba", **kwargs):
        super().__init__()
        self.dim, self.depth, self.use_checkpoint = dim, depth, use_checkpoint
        rates = drop_path if isinstance(drop_path, Sequence) else [drop_path] * depth
        self.blocks = nn.ModuleList(
            VSSBlock(dim, p, norm_layer, attn_drop, d_state, scan_backend=scan_backend, **kwargs)
            for p in rates
        )
        for block in self.blocks:
            nn.init.kaiming_uniform_(block.self_attention.out_proj.weight, a=math.sqrt(5))
        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample else None

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.blocks:
            x = checkpoint(layer, x, use_reentrant=True) if self.use_checkpoint else layer(x)
        return x if self.downsample is None else self.downsample(x)


class ALE(nn.Module):
    def __init__(self, patch_size: int = 4, in_chans: int = 3, depths: Sequence[int] = (2, 2, 9, 2),
                 dims: int | Sequence[int] = (96, 192, 384, 768), d_state: int | None = 16,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=.2, norm_layer=nn.LayerNorm,
                 patch_norm=True, use_checkpoint=False, *, scan_backend: ScanBackend = "mamba",
                 defer_gates: bool = False, **kwargs):
        super().__init__()
        self.dims = tuple(dims << i for i in range(4)) if isinstance(dims, int) else tuple(dims)
        self.depths = tuple(depths)
        if patch_size != 4 or len(self.dims) != 4 or len(self.depths) != 4 or min(*self.dims, *self.depths) < 1:
            raise ValueError("Expected four stages with a patch size of four")
        if any(b != 2*a for a, b in zip(self.dims, self.dims[1:])):
            raise ValueError("Each patch merge doubles the channel count")
        self.num_layers, self.in_chans = 4, in_chans
        self.embed_dim, self.num_features = self.dims[0], self.dims[-1]
        self.patch_embed = PatchEmbed2D(patch_size, in_chans, self.embed_dim, norm_layer if patch_norm else None)
        self.pos_drop = nn.Dropout(drop_rate)
        self.layers, self.downsamples = nn.ModuleList(), nn.ModuleList()
        schedule = torch.linspace(0, drop_path_rate, sum(self.depths)).split(self.depths)
        state = math.ceil(self.embed_dim / 6) if d_state is None else d_state
        for width, rates in zip(self.dims, schedule):
            stage = VSSLayer(width, len(rates), attn_drop_rate, rates.tolist(), norm_layer,
                             d_state=state, scan_backend=scan_backend, use_checkpoint=use_checkpoint)
            self.layers.append(stage)
            if width < self.num_features:
                self.downsamples.append(PatchMerging2D(width, norm_layer))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.LayerNorm):
                layer.reset_parameters()
        if not defer_gates:
            install_axis_local_gates(self)

    def forward_stages(self, x: Tensor) -> tuple[list[Tensor], list[Tensor]]:
        if x.ndim != 4 or x.size(1) != self.in_chans or any(s < 32 or s % 32 for s in x.shape[2:]):
            raise ValueError("Expected BCHW with height and width divisible by 32")
        inputs, outputs = [], []
        x = self.pos_drop(self.patch_embed(x))
        for index, stage in enumerate(self.layers):
            inputs.append(_bchw(x))
            x = stage(x)
            outputs.append(_bchw(x))
            if index < len(self.downsamples):
                x = self.downsamples[index](x)
        return inputs, outputs

    def forward(self, x: Tensor) -> list[Tensor]:
        return self.forward_stages(x)[1]


def install_axis_local_gates(encoders, *, reduction: int = 32, min_channels: int = 8):
    streams = [encoders] if isinstance(encoders, nn.Module) else encoders
    targets = [(i, j, block.self_attention) for encoder in streams
               for i, stage in enumerate(encoder.layers) for j, block in enumerate(stage.blocks)]
    if any(not isinstance(m, SS2D) or m.axis_local_gate is not None or m.gate_dwconv is not None
           for _, _, m in targets):
        raise ValueError("Only unmodulated scan blocks accept a new axis-local gate")
    with torch.random.fork_rng(devices=[]):
        for _, _, m in targets:
            weight = m.in_proj.weight
            m.axis_local_gate = AxisLocalGate(m.d_inner, reduction, min_channels,
                                              device=weight.device, dtype=weight.dtype)
    return [(i, j) for i, j, _ in targets]
