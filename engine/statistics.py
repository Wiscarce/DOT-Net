"""Streaming population moments of PM(LL/2) and raw signed Haar high bands."""

import copy

import torch
from torch.utils.data import DataLoader

from datasets.genimage import GenImageDataset
from datasets.manifest import digest, validate_manifest
from models.pixel_mapping import PixelMapping
from models.wavelet import HaarDWT


class ChannelMoments:
    def __init__(self) -> None:
        self.count = 0
        self.mean = None
        self.m2 = None

    def update(self, values: torch.Tensor) -> None:
        values = values.double()
        variance, mean = torch.var_mean(values, dim=(0, 2, 3), correction=0)
        count = values.shape[0] * values.shape[2] * values.shape[3]
        if self.mean is None:
            self.mean, self.m2, self.count = mean, variance * count, count
            return
        delta = mean - self.mean
        total = self.count + count
        self.m2 += variance * count + delta.square() * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    def result(self) -> tuple:
        if self.count == 0:
            raise ValueError("No training pixels were provided")
        return self.mean.tolist(), (self.m2 / self.count).clamp_min(0).sqrt().tolist()


def fit_statistics(dataset: GenImageDataset, batch_size: int = 2, num_workers: int = 0) -> dict:
    validate_manifest(dataset.manifest)
    if dataset.split != "train" or dataset.transform.training:
        raise ValueError("Statistics require the unaugmented training split only")
    low, high = ChannelMoments(), ChannelMoments()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                        num_workers=num_workers, generator=torch.Generator().manual_seed(0))
    dwt, mapping = HaarDWT(), PixelMapping()
    with torch.inference_mode():
        for batch in loader:
            ll, lh, hl, hh = dwt(batch["image"])
            low.update(mapping(ll / 2))
            high.update(torch.cat((lh, hl, hh), dim=1))
    low_mean, low_std = low.result()
    high_mean, high_std = high.result()
    result = {"version": 1, "manifest_fingerprint": dataset.manifest["fingerprint"],
              "training_rows_sha256": digest(dataset.records), "preprocessing": dataset.transform.config,
              "fit_split": "train", "augmentation": False, "population_variance": True,
              "sample_count": len(dataset), "pixels_per_channel": low.count,
              "low_mean": low_mean, "low_std": low_std, "high_mean": high_mean, "high_std": high_std,
              "high_order": [f"{band}_{channel}" for band in ("LH", "HL", "HH") for channel in ("R", "G", "B")]}
    result["fingerprint"] = digest(result)
    return result


def config_with_statistics(config: dict, manifest: dict, statistics: dict) -> dict:
    if statistics.get("fingerprint") != digest({k: v for k, v in statistics.items() if k != "fingerprint"}):
        raise ValueError("Statistics fingerprint mismatch")
    high_order = [f"{band}_{channel}" for band in ("LH", "HL", "HH") for channel in ("R", "G", "B")]
    expected_pixels = len(manifest["splits"]["train"]) * (config["model"]["input_resolution"] // 2) ** 2
    if (statistics.get("version") != 1 or statistics.get("fit_split") != "train" or statistics.get("augmentation") is not False
            or statistics.get("population_variance") is not True or statistics.get("high_order") != high_order
            or statistics.get("pixels_per_channel") != expected_pixels
            or statistics.get("manifest_fingerprint") != manifest["fingerprint"]
            or statistics.get("training_rows_sha256") != digest(manifest["splits"]["train"])
            or statistics.get("preprocessing") != config["data"]["preprocessing"]
            or statistics.get("sample_count") != len(manifest["splits"]["train"])):
        raise ValueError("Statistics must match this fold's training split and preprocessing")
    resolved = copy.deepcopy(config)
    resolved["normalization"].update({key: statistics[key] for key in ("low_mean", "low_std", "high_mean", "high_std")})
    resolved["normalization"]["enabled"] = True
    return resolved
