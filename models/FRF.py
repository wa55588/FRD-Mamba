import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .scan import CrossConditionedScan2D
from .wavelet import BANDS


def paired(factory) -> nn.ModuleList:
    return nn.ModuleList(factory() for _ in range(2))


def sequence(x: Tensor) -> Tensor:
    return x.flatten(2).transpose(1, 2)


class BandAlignment(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.projections = nn.ModuleDict({
            key: nn.ModuleDict({name: nn.Conv2d(channels, width, 1) for name in BANDS})
            for key in ("a", "b")
        })

    def forward(self, pair, size: tuple[int, int]):
        aligned = []
        for bands, filters in zip(pair, self.projections.values()):
            level = []
            for name, layer in filters.items():
                x = bands[name]
                if x.shape[-2:] != size:
                    x = F.interpolate(x, size, mode="bilinear", align_corners=False)
                level.append(layer(x))
            aligned.append(level)
        return aligned


class FrequencyGuide(nn.Module):
    def __init__(self, width: int, channels: int, dim: int):
        super().__init__()
        self.low_proj = paired(lambda: nn.Conv2d(width, dim, 1))
        self.high_proj = paired(lambda: nn.Conv2d(width * 3, dim, 1))
        self.value_proj = paired(lambda: nn.Conv2d(width * 4, channels, 1))
        self.band_logits = nn.Parameter(torch.zeros(2))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, pair) -> tuple[Tensor, Tensor]:
        low, high, values = [], [], []
        for i, bands in enumerate(pair):
            low.append(sequence(self.low_proj[i](bands[0])))
            high.append(sequence(self.high_proj[i](torch.cat(bands[1:], dim=1))))
            values.append(self.value_proj[i](torch.cat(bands, dim=1)))
        precision = torch.float64 if values[0].dtype == torch.float64 else torch.float32
        with torch.autocast(values[0].device.type, enabled=False):
            gain = self.log_temperature.to(precision).clamp(math.log(0.1), math.log(100)).exp()
            mix = self.band_logits.to(precision).softmax(0)

            def similarity(tokens):
                a, b = [F.normalize(t.to(precision), dim=-1, eps=1e-6) for t in tokens]
                return gain * torch.bmm(a, b.transpose(1, 2))

            def gather(score, source):
                v = sequence(source).to(precision)
                result = torch.bmm(score.softmax(-1), v)
                return result.transpose(1, 2).reshape_as(source).to(source.dtype)

            relation = mix[0] * similarity(low) + mix[1] * similarity(high)
            return gather(relation, values[1]), gather(relation.transpose(1, 2), values[0])


class ChannelNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x.movedim(1, -1)).movedim(-1, 1).contiguous()


class ChannelMLP(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 1),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Conv2d(channels * 2, channels, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class FRF(nn.Module):
    def __init__(self, channels: int, backend: str, heads: int = 4):
        super().__init__()

        def pointwise():
            return nn.Conv2d(channels, channels, kernel_size=1)

        def norm():
            return ChannelNorm(channels)

        self.local_norm = paired(norm)
        self.local_proj = paired(lambda: nn.Sequential(
            pointwise(), nn.Conv2d(channels, channels, 3, padding=1, groups=channels), nn.SiLU()
        ))
        self.condition_norm = paired(norm)
        self.scans = paired(lambda: CrossConditionedScan2D(channels, d_state=16, backend=backend))
        self.guide_proj = paired(pointwise)
        self.guide_scale = nn.Parameter(torch.full((2,), 0.1))
        self.out_norm = paired(norm)
        self.out_proj = paired(pointwise)
        self.ffn_norm = paired(norm)
        self.ffn = paired(lambda: ChannelMLP(channels))
        self.attn_norm = paired(lambda: nn.LayerNorm(channels))
        self.cross_attn = paired(lambda: nn.MultiheadAttention(channels, heads, batch_first=True))
        self.merge = nn.Conv2d(2 * channels, channels, kernel_size=1)

    def _refine(self, i, feature, local, prompt):
        context = local[1 - i] + self.guide_scale[i] * self.guide_proj[i](prompt)
        response = self.scans[i](local[i], self.condition_norm[i](context))
        x = feature + self.out_proj[i](self.out_norm[i](response))
        return sequence(x + self.ffn[i](self.ffn_norm[i](x)))

    def forward(self, features, prompts) -> Tensor:
        local = [self.local_proj[i](self.local_norm[i](x)) for i, x in enumerate(features)]
        tokens = [self._refine(i, x, local, prompts[i]) for i, x in enumerate(features)]
        queries = [norm(t) for norm, t in zip(self.attn_norm, tokens)]
        streams = []
        for i, attention in enumerate(self.cross_attn):
            memory = queries[1 - i]
            signal = attention(queries[i], memory, memory, need_weights=False)[0]
            streams.append((tokens[i] + signal).transpose(1, 2).reshape_as(features[i]))
        return self.merge(torch.cat(streams, dim=1))
