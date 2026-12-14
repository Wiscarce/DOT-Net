"""RGB preprocessing on the original 0..255 scale, without torchvision."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .manifest import digest, pixel_digest, resolve_image


class ImageTransform:
    def __init__(self, config: dict, training: bool = False, seed: int = 42) -> None:
        self.config = dict(config)
        self.training, self.seed, self.epoch = training, seed, 0
        if config["crop_size"] != 256 or config["resize_shorter"] < 256:
            raise ValueError("Preprocessing needs crop_size=256 and resize_shorter>=256")
        if config["interpolation"] not in ("bilinear", "bicubic", "lanczos"):
            raise ValueError("Unsupported resize interpolation")
        if not 0 <= config["horizontal_flip_probability"] <= 1:
            raise ValueError("Flip probability must lie in [0,1]")

    def __call__(self, image: Image.Image, sample_id: str) -> torch.Tensor:
        image = image.convert("RGB")
        width, height = image.size
        shorter = self.config["resize_shorter"]
        size = (shorter, int(height * shorter / width)) if width <= height else (int(width * shorter / height), shorter)
        interpolation = getattr(Image.Resampling, self.config["interpolation"].upper())
        if image.size != size:
            image = image.resize(size, interpolation)
        crop = self.config["crop_size"]
        left, top = (image.width - crop) // 2, (image.height - crop) // 2
        image = image.crop((left, top, left + crop, top + crop))
        # Stateless augmentation is stable across worker counts and epoch resume.
        random_value = int(digest([self.seed, self.epoch, sample_id])[:16], 16) / 2**64
        if self.training and random_value < self.config["horizontal_flip_probability"]:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        pixels = np.array(image, dtype=np.float32, copy=True)
        return torch.from_numpy(pixels.transpose(2, 0, 1).copy())


class GenImageDataset(Dataset):
    def __init__(self, root: Path, manifest: dict, split: str, preprocessing: dict,
                 training: bool = False, seed: int = 42, verify_content: bool = True) -> None:
        test_generator = split[5:] if split.startswith("test/") else None
        valid = split in manifest["splits"] or test_generator in manifest.get("tests", {})
        if not valid or (training and split != "train"):
            raise ValueError("Augmentation is restricted to the training split")
        self.root, self.manifest, self.split = Path(root), manifest, split
        self.records = manifest["tests"][test_generator] if test_generator is not None else manifest["splits"][split]
        self.transform = ImageTransform(preprocessing, training, seed)
        self.verify_content = verify_content

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        self.transform.epoch = epoch

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        path = resolve_image(self.root, record["path"])
        try:
            with Image.open(path) as source:
                source.load()
                image = source.convert("RGB")
                if self.verify_content and pixel_digest(image) != record["pixels_sha256"]:
                    raise ValueError("Decoded image content changed since indexing")
                tensor = self.transform(image, record["path"])
        except (OSError, ValueError) as error:
            raise ValueError(f"Failed to load {path}: {error}") from error
        return {"image": tensor, "label": record["label"], "path": record["path"], "generator": record["generator"]}


def balanced_weights(records: list, generators: list) -> torch.Tensor:
    """Uniform generator/class pools, then uniform unique image in each pool.

    A deduplicated real image may belong to several original generator pools.
    Its weight is the sum of its memberships, without duplicating its file row.
    Sampling is in expectation (with replacement), not exact per minibatch.
    """
    counts = {(g, label): sum(g in r["generators"] and r["label"] == label for r in records)
              for g in generators for label in (0, 1)}
    if any(count == 0 for count in counts.values()):
        raise ValueError("Balanced sampling requires a nonempty pool for every generator/class")
    return torch.tensor([sum(1 / counts[g, r["label"]] for g in r["generators"]) / (2 * len(generators))
                         for r in records], dtype=torch.float64)
