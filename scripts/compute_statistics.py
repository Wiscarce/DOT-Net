"""Fit DOF-Net normalization on the complete, unaugmented training manifest."""

import argparse
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.genimage import GenImageDataset
from datasets.manifest import load_manifest, write_json
from engine.statistics import fit_statistics
from models.config import DEFAULT_CONFIG, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    torch.set_num_threads(config["training"]["cpu_threads"])
    data = config["data"]
    manifest = load_manifest(Path(data["manifest_path"]))
    dataset = GenImageDataset(Path(data["genimage_root"]), manifest, "train", data["preprocessing"],
                              verify_content=data["verify_content"])
    statistics = fit_statistics(dataset, data["statistics_batch_size"], data["num_workers"])
    write_json(Path(data["statistics_path"]), statistics)
    print(f"Saved {data['statistics_path']}: {statistics['sample_count']} unique training images; "
          f"{statistics['pixels_per_channel']} pixels/channel")


if __name__ == "__main__":
    main()
