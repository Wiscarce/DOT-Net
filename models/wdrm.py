"""Wavelet Directional Relation Mining, exactly as specified in DOF-Net V2.0."""

from typing import Any, Dict, List, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

BandTuple = Tuple[Tensor, Tensor, Tensor]


class MaskedDepthwiseConv2d(nn.Conv2d):
    """Three independent RGB kernels; the center has no computational effect."""

    def __init__(self) -> None:
        super().__init__(3, 3, 3, padding=1, groups=3, bias=False, padding_mode="reflect")
        mask = torch.ones_like(self.weight)
        mask[:, :, 1, 1] = 0
        self.register_buffer("mask", mask)
        with torch.no_grad():
            self.weight.fill_(1.0 / 8.0)
            self.weight.mul_(self.mask)

    @property
    def effective_weight(self) -> Tensor:
        return self.weight * self.mask

    def forward(self, x: Tensor) -> Tensor:
        # Multiplication belongs in the graph: center gradients are always zero,
        # including after an optimizer step or a changed raw center parameter.
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"),
                        self.effective_weight, groups=3)

    def _load_from_state_dict(self, state_dict: Dict[str, Tensor], prefix: str,
                              local_metadata: Dict[str, Any], strict: bool,
                              missing_keys: List[str], unexpected_keys: List[str],
                              error_msgs: List[str]) -> None:
        saved_mask = state_dict.get(prefix + "mask")
        if saved_mask is not None:
            expected = torch.ones_like(saved_mask)
            if saved_mask.shape == self.weight.shape:
                expected[:, :, 1, 1] = 0
            if saved_mask.shape != self.weight.shape or not torch.equal(saved_mask, expected):
                # A fixed architectural buffer must not become a learned/loaded
                # filter. Reject instead of silently enabling the center tap.
                raise RuntimeError(f"{prefix}fixed center mask must have zero centers and unit neighbors")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)


class INCR(nn.Module):
    """One band's raw coefficients concatenated with its neighborhood residual."""

    def __init__(self) -> None:
        super().__init__()
        self.predictor = MaskedDepthwiseConv2d()

    def forward(self, band: Tensor) -> Tensor:
        residual = band - self.predictor(band)
        return torch.cat((band, residual), dim=1)


class SharedBandEmbedding(nn.Module):
    """One and only one linear Conv2d instance called for all three bands."""

    def __init__(self, embedding_channels: int = 16) -> None:
        super().__init__()
        self.conv = nn.Conv2d(6, embedding_channels, kernel_size=1)

    def forward(self, bands: BandTuple) -> BandTuple:
        return tuple(self.conv(band) for band in bands)


class IDCR(nn.Module):
    """Signed positional channel correlations in LH-HL, LH-HH, HL-HH order."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        epsilon = torch.tensor(eps, dtype=torch.float32)
        if epsilon.ndim != 0 or not torch.isfinite(epsilon).item() or epsilon.item() <= 0:
            raise ValueError("IDCR eps must be finite and positive in float32")
        self.eps = eps

    def forward(self, embeddings: BandTuple) -> Tensor:
        # Normalize once per band. Add eps as written in plan section 5.3.2;
        # F.normalize uses max(norm, eps), a different near-zero convention.
        values = tuple(e.float() if e.dtype in (torch.float16, torch.bfloat16) else e
                       for e in embeddings)
        lh, hl, hh = tuple(e / (torch.linalg.vector_norm(e, dim=1, keepdim=True) + self.eps)
                           for e in values)
        correlations = torch.cat(((lh * hl).sum(1, keepdim=True),
                                  (lh * hh).sum(1, keepdim=True),
                                  (hl * hh).sum(1, keepdim=True)), dim=1)
        # Unit-vector dot products can overshoot by a few ulps in float32.
        # Enforce the mathematical cosine range, preserving signed correlation.
        return correlations.clamp(-1.0, 1.0)


class CrossBandFusion(nn.Module):
    def __init__(self, embedding_channels: int = 16, out_channels: int = 32,
                 norm_groups: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3 * embedding_channels + 3, out_channels, kernel_size=1)
        self.norm = nn.GroupNorm(norm_groups, out_channels)
        self.activation = nn.GELU()

    def forward(self, embeddings: BandTuple, correlations: Tensor) -> Tensor:
        z = torch.cat((*embeddings, correlations), dim=1)
        return self.activation(self.norm(self.conv(z)))


class WDRM(nn.Module):
    def __init__(self, embedding_channels: int = 16, out_channels: int = 32,
                 norm_groups: int = 8, eps: float = 1e-6) -> None:
        super().__init__()
        self.incr = nn.ModuleDict({name: INCR() for name in ("lh", "hl", "hh")})
        self.embedding = SharedBandEmbedding(embedding_channels)
        self.idcr = IDCR(eps)
        self.fusion = CrossBandFusion(embedding_channels, out_channels, norm_groups)

    def forward(self, lh: Tensor, hl: Tensor, hh: Tensor,
                return_intermediates: bool = False) -> Union[Tensor, Dict[str, Tensor]]:
        if lh.ndim != 4 or lh.shape[1] != 3 or min(lh.shape[-2:]) < 2:
            raise ValueError("WDRM expects [B,3,H,W] bands with H,W >= 2")
        if hl.shape != lh.shape or hh.shape != lh.shape:
            raise ValueError("All three bands must have identical shapes")
        contexts = tuple(self.incr[name](band)
                         for name, band in zip(("lh", "hl", "hh"), (lh, hl, hh)))
        embeddings = self.embedding(contexts)
        correlations = self.idcr(embeddings)
        output = self.fusion(embeddings, correlations)
        if not return_intermediates:
            return output
        result = {"output": output, "correlations": correlations}
        for name, context, embedding in zip(("lh", "hl", "hh"), contexts, embeddings):
            result[f"context_{name}"] = context
            result[f"residual_{name}"] = context[:, 3:]
            result[f"embedding_{name}"] = embedding
        return result
