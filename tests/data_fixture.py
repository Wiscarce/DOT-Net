from pathlib import Path

from datasets.genimage import GenImageDataset
from datasets.manifest import build_index, build_logo_manifest
from engine.statistics import fit_statistics
from models.config import load_config
from scripts.synthetic_data import create_synthetic_genimage


def fixture(root: Path) -> tuple:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "logo.yaml")
    config["data"]["genimage_root"] = str(root / "GenImage")
    config["data"]["num_workers"] = 0
    create_synthetic_genimage(Path(config["data"]["genimage_root"]))
    index = build_index(Path(config["data"]["genimage_root"]))
    manifest = build_logo_manifest(index, "ADM", .1, 42)
    return config, index, manifest


def statistics_for(config: dict, manifest: dict) -> dict:
    dataset = GenImageDataset(Path(config["data"]["genimage_root"]), manifest,
                              "train", config["data"]["preprocessing"])
    return fit_statistics(dataset, batch_size=7)
