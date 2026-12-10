"""Dual-Origin Forensic Network, with optional stored training-split statistics."""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
from torch import Tensor, nn

from .backbone import ResNet18Encoder
from .config import DEFAULT_CONFIG, load_config, validate_model_config
from .pixel_mapping import PixelMapping
from .wavelet import HaarDWT
from .wdrm import WDRM


class ChannelStandardization(nn.Module):
    """Fixed buffers; never estimate statistics from a forward/evaluation batch."""

    def __init__(self, channels: int, mean: Optional[list], std: Optional[list],
                 enabled: bool, eps: float) -> None:
        super().__init__()
        if not isinstance(enabled, bool):
            raise ValueError("Standardization enabled must be a boolean")
        epsilon = torch.tensor(eps, dtype=torch.float32)
        if epsilon.ndim != 0 or not torch.isfinite(epsilon).item() or epsilon.item() <= 0:
            raise ValueError("Standardization eps must be finite and positive in float32")
        if enabled and (mean is None or std is None):
            raise ValueError("Enabled normalization requires measured training-split statistics")
        if (mean is None) != (std is None):
            raise ValueError("mean and std must be supplied together")
        means = torch.zeros(channels) if mean is None else torch.tensor(mean, dtype=torch.float32)
        stds = torch.ones(channels) if std is None else torch.tensor(std, dtype=torch.float32)
        if means.shape != (channels,) or stds.shape != (channels,):
            raise ValueError(f"Expected {channels} channel means and standard deviations")
        if not torch.isfinite(means).all() or not torch.isfinite(stds).all() or (stds < 0).any():
            raise ValueError("Statistics must be finite, with nonnegative std")
        self.register_buffer("mean", means.view(1, channels, 1, 1))
        self.register_buffer("std", stds.view(1, channels, 1, 1))
        self.register_buffer("enabled", torch.tensor(enabled))
        self.register_buffer("eps", epsilon)

    def forward(self, x: Tensor) -> Tensor:
        if not self.enabled.item():
            return x
        return (x - self.mean) / (self.std + self.eps)


class DOFNet(nn.Module):
    """Input floating RGB [B,3,256,256], pixel scale 0..255; logits [B,2].

    return_features -> dict with logits, low_features, high_features,
    fused_features. return_intermediates additionally exposes preprocessing and
    WDRM tensors. Each branch is also directly accessible via encode_low/high.
    Class 0 = nature/real, class 1 = AI-generated.
    Training requires B>=2 because the specified head uses BatchNorm1d.
    Evaluation/feature extraction supports B=1 without changing normalization.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        cfg = load_config() if config is None else config
        validate_model_config(cfg)
        model_cfg, norm = cfg["model"], cfg["normalization"]
        self.input_resolution = model_cfg["input_resolution"]
        self.dwt = HaarDWT()
        self.pixel_mapping = PixelMapping()
        self.low_normalization = ChannelStandardization(
            3, norm["low_mean"], norm["low_std"], norm["enabled"], norm["eps"])
        self.high_normalization = ChannelStandardization(
            9, norm["high_mean"], norm["high_std"], norm["enabled"], norm["eps"])
        wdrm = model_cfg["wdrm"]
        self.wdrm = WDRM(wdrm["embedding_channels"], wdrm["out_channels"],
                         wdrm["norm_groups"], wdrm["eps"])
        self.low_encoder = ResNet18Encoder(3)
        self.high_encoder = ResNet18Encoder(wdrm["out_channels"])
        classifier = model_cfg["classifier"]
        self.classifier = nn.Sequential(
            nn.Linear(1024, classifier["hidden_dim"]),
            nn.BatchNorm1d(classifier["hidden_dim"]),
            nn.ReLU(), nn.Dropout(classifier["dropout"]),
            nn.Linear(classifier["hidden_dim"], classifier["num_classes"]),
        )

    @classmethod
    def from_config(cls, path: Union[str, Path] = DEFAULT_CONFIG) -> "DOFNet":
        return cls(load_config(path))

    def encode_low(self, ll: Tensor) -> Tensor:
        return self.low_encoder(self.low_normalization(self.pixel_mapping(ll / 2)))

    def encode_high(self, lh: Tensor, hl: Tensor, hh: Tensor) -> Tensor:
        bands = self.high_normalization(torch.cat((lh, hl, hh), dim=1)).chunk(3, dim=1)
        return self.high_encoder(self.wdrm(*bands))

    def forward(self, x: Tensor, return_features: bool = False,
                return_intermediates: bool = False) -> Union[Tensor, Dict[str, Any]]:
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, self.input_resolution, self.input_resolution):
            raise ValueError("DOFNet expects [B,3,256,256] floating RGB on the 0..255 scale")
        if self.training and x.shape[0] < 2:
            raise ValueError("Training BatchNorm1d requires B>=2; use eval() for B=1 inference")
        ll, lh, hl, hh = self.dwt(x)
        low_mapped = self.pixel_mapping(ll / 2)
        low_input = self.low_normalization(low_mapped)
        high_input = self.high_normalization(torch.cat((lh, hl, hh), dim=1))
        high_bands = high_input.chunk(3, dim=1)
        high_output = self.wdrm(*high_bands, return_intermediates=return_intermediates)
        high_map = high_output["output"] if return_intermediates else high_output
        low_features = self.low_encoder(low_input)
        high_features = self.high_encoder(high_map)
        fused_features = torch.cat((low_features, high_features), dim=1)
        logits = self.classifier(fused_features)
        if not (return_features or return_intermediates):
            return logits
        result = {"logits": logits, "low_features": low_features,
                  "high_features": high_features, "fused_features": fused_features}
        if return_intermediates:
            result["intermediates"] = {
                "ll": ll, "lh": lh, "hl": hl, "hh": hh,
                "low_mapped": low_mapped, "low_input": low_input,
                "high_input": high_input, "wdrm": high_output,
            }
        return result
