from pathlib import Path

from torch import Tensor, nn
import torch.nn.functional as F

from .ALE import ALE, install_axis_local_gates
from .D0 import D0
from .FRF import BandAlignment, FrequencyGuide, FRF
from .GLE import GLE
from .decoder import SEResDecoder
from .pretrained import initialize_encoders
from .wavelet import haar_dwt2


class SAFDMamba(nn.Module):
    widths = (96, 192, 384, 768)
    depths = (2, 2, 9, 2)

    def __init__(
        self,
        num_classes: int = 6,
        *,
        scan_backend: str = "mamba",
        pretrained_weights: str | Path | None = None,
    ):
        super().__init__()
        if num_classes < 2 or scan_backend not in ("mamba", "reference"):
            raise ValueError("Invalid class count or scan backend")
        self.num_classes = num_classes

        def encoder(channels):
            return ALE(
                in_chans=channels, dims=self.widths, depths=self.depths,
                d_state=16, drop_path_rate=0.2, scan_backend=scan_backend, defer_gates=True,
            )

        self.optical_encoder = encoder(3)
        self.elevation_encoder = encoder(1)
        self.frequency_align = nn.ModuleList(BandAlignment(c, 64) for c in self.widths)
        self.relation_guides = nn.ModuleList(FrequencyGuide(64, c, 32) for c in self.widths)
        self.stage_fusions = nn.ModuleList(FRF(c, scan_backend) for c in self.widths)
        self.detail = D0(3, 1, 16, 1.0)
        self.decoder = SEResDecoder(self.widths, 16, num_classes, True)
        dec = self.decoder
        for block, channels in zip((dec.stage5, dec.stage6, dec.stage7), self.widths[2::-1]):
            block.se = GLE(channels, global_branch=block.se)
        dec.stage8_se = GLE(32, global_branch=dec.stage8_se)
        install_axis_local_gates(self.encoders, reduction=32, min_channels=8)
        if pretrained_weights is not None:
            initialize_encoders(*self.encoders, pretrained_weights)

    @property
    def encoders(self):
        return self.optical_encoder, self.elevation_encoder

    @staticmethod
    def _inputs(optical: Tensor, auxiliary: Tensor):
        if optical.ndim != 4 or optical.shape[1] != 3 or min(optical.shape) <= 0:
            raise ValueError("Expected an optical image batch with shape (B,3,H,W)")
        b, _, h, w = optical.shape
        if auxiliary.shape != (b, 1, h, w):
            raise ValueError("Expected a registered auxiliary input with shape (B,1,H,W)")
        if optical.device != auxiliary.device or optical.dtype != auxiliary.dtype or not optical.is_floating_point():
            raise ValueError("Inputs must share a floating-point dtype and device")
        padding = (0, -w % 32, 0, -h % 32)
        return tuple(F.pad(x, padding, mode="replicate") if any(padding) else x
                     for x in (optical, auxiliary))

    def _levels(self, pair):
        encoders = self.encoders
        streams = [e.pos_drop(e.patch_embed(x)) for e, x in zip(encoders, pair)]
        for index, fusion in enumerate(self.stage_fusions):
            entries = [x.movedim(-1, 1).contiguous() for x in streams]
            bands = [haar_dwt2(x) for x in entries]
            streams = [e.layers[index](x) for e, x in zip(encoders, streams)]
            features = [x.movedim(-1, 1).contiguous() for x in streams]
            aligned = self.frequency_align[index](bands, features[0].shape[-2:])
            prompts = self.relation_guides[index](aligned)
            yield fusion(features, prompts), entries, bands, features
            if index + 1 < len(self.widths):
                streams = [e.downsamples[index](x) for e, x in zip(encoders, streams)]

    @staticmethod
    def _crop(output, size):
        h, w = size
        if isinstance(output, Tensor):
            return output[..., :h, :w]
        logits = output["logits"]
        if logits.shape[-2:] == size:
            return output
        auxiliary = [
            F.interpolate(x, size=logits.shape[-2:], mode="bilinear", align_corners=False)[..., :h, :w]
            for x in output["aux_logits"]
        ]
        return {"logits": logits[..., :h, :w], "aux_logits": auxiliary}

    def forward(self, optical: Tensor, elevation: Tensor, *, return_features: bool = False):
        inputs = self._inputs(optical, elevation)
        detail = self.detail(*inputs)
        fused, history = [], {}
        for result, entries, bands, spatial in self._levels(inputs):
            fused.append(result)
            if return_features:
                for name, items in (("stage_entries", entries), ("frequency", bands), ("spatial", spatial)):
                    for modality, value in zip(("optical", "elevation"), items):
                        history.setdefault(f"{name}_{modality}", []).append(value)
        output = self.decoder(fused[-1], fused[:-1], detail, tuple(inputs[0].shape[-2:]))
        output = self._crop(output, optical.shape[-2:])
        if return_features:
            return dict(history, output=output, fused=fused, detail=detail)
        return output
