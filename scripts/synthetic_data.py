"""Small, deterministic, eight-generator image fixture; contains no real data."""

from pathlib import Path

import numpy as np
from PIL import Image

from datasets.manifest import CLASS_TO_IDX, GENERATORS


def create_synthetic_genimage(root: Path, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    for generator, (directory, internal) in GENERATORS.items():
        for split, count in (("train", 4), ("val", 2)):
            for category in CLASS_TO_IDX:
                folder = Path(root) / directory / internal / split / category
                folder.mkdir(parents=True, exist_ok=True)
                for i in range(count):
                    # Vary both aspect ratio and image content; no label-coded
                    # rule is used or claimed as an AI detection benchmark.
                    shape = (270, 300, 3) if i % 2 else (300, 270, 3)
                    pixels = rng.integers(0, 256, shape, dtype=np.uint8)
                    Image.fromarray(pixels).save(folder / f"sample_{i}.png")
