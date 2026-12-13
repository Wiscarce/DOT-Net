"""Read-only GenImage indexing and group-disjoint LOGO split construction."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, Optional

import numpy as np
from PIL import Image

GENERATORS = {
    "ADM": ("ADM", "imagenet_ai_0508_adm"),
    "BigGAN": ("BigGAN", "imagenet_ai_0419_biggan"),
    "Midjourney": ("Midjourney", "imagenet_midjourney"),
    "VQDM": ("VQDM", "imagenet_ai_0419_vqdm"),
    "GLIDE": ("glide", "imagenet_glide"),
    "SD1.4": ("stable_diffusion_v_1_4", "imagenet_ai_0419_sdv4"),
    "SD1.5": ("stable_diffusion_v_1_5", "imagenet_ai_0424_sdv5"),
    "Wukong": ("wukong", "imagenet_ai_0424_wukong"),
}
CLASS_TO_IDX = {"nature": 0, "ai": 1}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resolve_image(root: Path, relative: str) -> Path:
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Image path must be relative to dataset root: {relative}")
    root = Path(root).resolve()
    target = (root / Path(*rel.parts)).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Image path escapes dataset root: {relative}")
    return target


def validate_zero_byte_exclusions(root: Path, generators: Iterable[str], exclusions: dict) -> None:
    """Only explicitly listed, existing zero-byte images can be excluded."""
    if not isinstance(exclusions, dict):
        raise ValueError("Zero-byte exclusions must map relative image paths to reasons")
    prefixes = tuple(f"{GENERATORS[g][0]}/{GENERATORS[g][1]}/{split}/{category}/"
                     for g in generators for split in ("train", "val") for category in CLASS_TO_IDX)
    for relative, reason in exclusions.items():
        if not isinstance(relative, str) or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Zero-byte exclusions require string paths and nonempty reasons")
        path = resolve_image(root, relative)
        if (PurePosixPath(relative).as_posix() != relative or not relative.startswith(prefixes)
                or path.suffix.lower() not in EXTENSIONS):
            raise ValueError(f"Exclusion is outside selected image directories: {relative}")
        if not path.is_file():
            raise FileNotFoundError(f"Excluded image is missing: {path}")
        if path.stat().st_size != 0:
            raise ValueError(f"Excluded image is no longer zero bytes; review the exclusion: {path}")


def pixel_digest(image: Image.Image) -> str:
    """RGB decoded content hash: same pixels in differently encoded files deduplicate."""
    return hashlib.sha256(str(image.size).encode("ascii") + image.tobytes()).hexdigest()


def phash64(image: Image.Image) -> int:
    """32x32 grayscale DCT, top-left 8x8, median excluding DC; 64 bits.

    This is a perceptual grouping heuristic, not a proof of common image source.
    No SciPy/imagehash dependency is required.
    """
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    k = np.arange(32)[:, None]
    n = np.arange(32)[None, :]
    basis = np.cos(np.pi * (2 * n + 1) * k / 64)
    basis[0] /= np.sqrt(2)
    low = (basis @ gray @ basis.T)[:8, :8].reshape(-1)
    bits = low > np.median(low[1:])
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


class HashTree:
    """BK-tree of unique perceptual hashes; query Hamming-radius neighbors."""

    def __init__(self) -> None:
        self.nodes: Dict[int, Dict[int, int]] = {}
        self.root: Optional[int] = None

    def query(self, value: int, radius: int) -> Iterable[int]:
        pending = [] if self.root is None else [self.root]
        while pending:
            node = pending.pop()
            distance = (node ^ value).bit_count()
            if distance <= radius:
                yield node
            pending.extend(child for edge, child in self.nodes[node].items()
                           if distance - radius <= edge <= distance + radius)

    def add(self, value: int) -> None:
        if value in self.nodes:
            return
        self.nodes[value] = {}
        if self.root is None:
            self.root = value
            return
        node = self.root
        while True:
            distance = (node ^ value).bit_count()
            if distance not in self.nodes[node]:
                self.nodes[node][distance] = value
                return
            node = self.nodes[node][distance]


def build_index(root: Path, generators: Iterable[str] = GENERATORS,
                hamming_threshold: int = 4, source_groups: Optional[Dict[str, str]] = None,
                zero_byte_exclusions: Optional[Dict[str, str]] = None) -> dict:
    """Scan original files without moving/deleting any image. Fail on unreadable files."""
    generators = list(generators)
    if not generators or len(set(generators)) != len(generators) or set(generators) - GENERATORS.keys():
        raise ValueError("Select unique known GenImage generator names")
    if not isinstance(hamming_threshold, int) or not 0 <= hamming_threshold <= 8:
        raise ValueError("phash Hamming threshold must be an integer in [0,8]")
    root = Path(root).resolve()
    exclusions = {} if zero_byte_exclusions is None else zero_byte_exclusions
    validate_zero_byte_exclusions(root, generators, exclusions)
    records = []
    excluded = []
    for generator in generators:
        directory, internal = GENERATORS[generator]
        for split in ("train", "val"):
            for category, label in CLASS_TO_IDX.items():
                folder = root / directory / internal / split / category
                if not folder.is_dir():
                    raise FileNotFoundError(folder)
                files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
                if not files:
                    raise ValueError(f"No supported images: {folder}")
                usable = 0
                for path in files:
                    relative = path.relative_to(root).as_posix()
                    resolve_image(root, relative)
                    if relative in exclusions:
                        if path.stat().st_size != 0:
                            raise ValueError(f"Excluded image is no longer zero bytes: {path}")
                        excluded.append({"path": relative, "generator": generator, "label": label,
                                         "official_split": split, "size_bytes": 0,
                                         "reason": exclusions[relative]})
                        continue
                    md5 = hashlib.md5()
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            md5.update(chunk)
                    try:
                        with Image.open(path) as source:
                            source.load()
                            image = source.convert("RGB")
                            record = {"path": relative, "generator": generator, "label": label,
                                      "official_split": split, "md5": md5.hexdigest(),
                                      "pixels_sha256": pixel_digest(image),
                                      "phash": f"{phash64(image):016x}" if label == 0 else None}
                    except (OSError, ValueError) as error:
                        raise ValueError(f"Unreadable image {path}: {error}") from error
                    records.append(record)
                    usable += 1
                if usable == 0:
                    raise ValueError(f"No usable images after zero-byte exclusions: {folder}")
        print(f"Indexed {generator}: {len(records)} cumulative images", flush=True)
    source_groups = source_groups or {}
    if set(exclusions) != {r["path"] for r in excluded}:
        raise ValueError("Not all zero-byte exclusions were encountered during indexing")
    if set(source_groups) - {r["path"] for r in records} - set(exclusions):
        raise ValueError("Source-group map contains paths outside the scanned index")
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    exact, sources, perceptual = {}, {}, {}
    tree = HashTree()
    for i, record in enumerate(records):
        key = record["pixels_sha256"]
        if key in exact:
            j = exact[key]
            if records[j]["label"] != record["label"]:
                raise ValueError(f"Same decoded image has conflicting labels: {records[j]['path']} / {record['path']}")
            union(i, j)
        exact[key] = i
        source = source_groups.get(record["path"])
        if source is not None:
            if not isinstance(source, str) or not source:
                raise ValueError("Source group IDs must be nonempty strings")
            if source in sources:
                union(i, sources[source])
            sources[source] = i
        if record["phash"] is not None:
            value = int(record["phash"], 16)
            for neighbor in tree.query(value, hamming_threshold):
                union(i, perceptual[neighbor])
            tree.add(value)
            perceptual[value] = i
    group_paths = defaultdict(list)
    for i, record in enumerate(records):
        group_paths[find(i)].append(record["path"])
    group_ids = {key: digest(sorted(paths)) for key, paths in group_paths.items()}
    for i, record in enumerate(records):
        record["group"] = group_ids[find(i)]
    result = {"version": 1, "generators": generators,
              "grouping": {"exact": "MD5 files + SHA256 decoded RGB", "perceptual": "phash64_dct32",
                           "hamming_threshold": hamming_threshold, "source_groups_sha256": digest(source_groups),
                           "zero_byte_exclusions_sha256": digest(exclusions)},
              "excluded_images": excluded, "records": records}
    result["fingerprint"] = digest(result)
    return result


def collapse_duplicates(records: list) -> list:
    grouped = {}
    for record in sorted(records, key=lambda r: r["path"]):
        key = record["pixels_sha256"]
        if key not in grouped:
            grouped[key] = dict(record, generators=[], aliases=[])
        grouped[key]["generators"] = sorted(set(grouped[key]["generators"]) | {record["generator"]})
        grouped[key]["aliases"].append(record["path"])
    return list(grouped.values())


def build_logo_manifest(index: dict, held_out: str, validation_fraction: float = .1, seed: int = 42) -> dict:
    if index.get("fingerprint") != digest({k: v for k, v in index.items() if k != "fingerprint"}):
        raise ValueError("Index fingerprint mismatch")
    if held_out not in index["generators"] or len(index["generators"]) < 2:
        raise ValueError("LOGO needs a held-out generator and at least one seen generator")
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0,1)")
    seen = sorted(set(index["generators"]) - {held_out})
    candidates = [r for r in index["records"] if r["generator"] in seen and r["official_split"] == "train"]
    tests = [r for r in index["records"] if r["generator"] == held_out and r["official_split"] == "val"]
    overlaps = {r["group"] for r in candidates} & {r["group"] for r in tests}
    if overlaps:
        paths = [r["path"] for r in candidates + tests if r["group"] in overlaps]
        raise ValueError(f"Official train/test group conflict; inspect duplicates/source groups before proceeding: {paths[:10]}")
    unique = collapse_duplicates(candidates)
    val_groups = set()
    for generator in seen:
        for label in (0, 1):
            groups = {r["group"] for r in unique if generator in r["generators"] and r["label"] == label}
            if len(groups) < 2:
                raise ValueError(f"Need >=2 independent groups for {generator}/label={label}")
            ordered = sorted(groups, key=lambda group: digest([seed, group]))
            count = max(1, min(len(ordered) - 1, round(len(ordered) * validation_fraction)))
            val_groups.update(ordered[:count])
    splits = {"train": [r for r in unique if r["group"] not in val_groups],
              "validation": [r for r in unique if r["group"] in val_groups],
              "test": collapse_duplicates(tests)}
    for name in ("train", "validation"):
        for generator in seen:
            for label in (0, 1):
                if not any(generator in r["generators"] and r["label"] == label for r in splits[name]):
                    raise ValueError(f"Grouping leaves empty {name}/{generator}/{label}; inspect groups or split settings")
    result = {"version": 1, "protocol": "logo_seen_train_group_validation_heldout_official_val_test",
              "held_out": held_out, "seen_generators": seen, "split_seed": seed,
              "validation_fraction": validation_fraction, "index_fingerprint": index["fingerprint"],
              "grouping": index["grouping"], "class_to_idx": CLASS_TO_IDX,
              "excluded_images": index.get("excluded_images", []),
              "removed_exact_training_duplicates": len(candidates) - len(unique), "splits": splits}
    result["fingerprint"] = digest(result)
    validate_manifest(result)
    return result


def validate_manifest(manifest: dict) -> None:
    unsigned = {k: v for k, v in manifest.items() if k != "fingerprint"}
    if digest(unsigned) != manifest.get("fingerprint") or manifest.get("class_to_idx") != CLASS_TO_IDX:
        raise ValueError("Manifest fingerprint or class mapping mismatch")
    all_groups, all_pixels, all_paths = set(), set(), set()
    for name in ("train", "validation", "test"):
        rows = manifest["splits"][name]
        if not rows or {r["label"] for r in rows} != {0, 1}:
            raise ValueError(f"{name} must contain both classes")
        groups, pixels, paths = {r["group"] for r in rows}, {r["pixels_sha256"] for r in rows}, {r["path"] for r in rows}
        if groups & all_groups or pixels & all_pixels or paths & all_paths:
            raise ValueError("Data leakage: groups, decoded images or paths overlap between splits")
        all_groups.update(groups)
        all_pixels.update(pixels)
        all_paths.update(paths)
        for row in rows:
            if name == "test":
                valid = row["official_split"] == "val" and row["generators"] == [manifest["held_out"]]
            else:
                valid = row["official_split"] == "train" and set(row["generators"]) <= set(manifest["seen_generators"])
            if not valid:
                raise ValueError(f"Invalid generator/official split in {name}: {row['path']}")


def load_manifest(path: Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate_manifest(manifest)
    return manifest
