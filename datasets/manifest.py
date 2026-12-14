"""Read-only GenImage indexing, single-source and supplementary LOGO protocols."""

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


def build_logo_manifest(index: dict, held_out: str, validation_fraction: float = .1, seed: int = 42,
                        *, exclude_overlap_from_seen: bool = False) -> dict:
    """Keep the held-out test pool fixed. Only opt in to filtering after reviewing conflicts."""
    if index.get("fingerprint") != digest({k: v for k, v in index.items() if k != "fingerprint"}):
        raise ValueError("Index fingerprint mismatch")
    if held_out not in index["generators"] or len(index["generators"]) < 2:
        raise ValueError("LOGO needs a held-out generator and at least one seen generator")
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0,1)")
    seen = sorted(set(index["generators"]) - {held_out})
    candidates = [r for r in index["records"] if r["generator"] in seen and r["official_split"] == "train"]
    tests = [r for r in index["records"] if r["generator"] == held_out and r["official_split"] == "val"]
    test_groups = {r["group"] for r in tests}
    conflicts = [r for r in candidates if r["group"] in test_groups]
    if conflicts and not exclude_overlap_from_seen:
        paths = [r["path"] for r in conflicts[:10]]
        raise ValueError(f"Official train/test group conflict; inspect duplicates/source groups before proceeding: {paths}")
    if exclude_overlap_from_seen:
        test_pixels = {r["pixels_sha256"] for r in tests}
        excluded = [{"path": r["path"], "generator": r["generator"], "label": r["label"],
                     "group": r["group"], "pixels_sha256": r["pixels_sha256"],
                     "reason": "exact_pixels" if r["pixels_sha256"] in test_pixels else "group_only"}
                    for r in conflicts]
        exact = sum(r["reason"] == "exact_pixels" for r in excluded)
        audit = {"policy": "exclude_overlap_from_seen", "candidate_records": len(candidates),
                 "test_records_before_dedup": len(tests),
                 "overlap_groups": len({r["group"] for r in conflicts}),
                 "excluded_records": len(excluded), "exact_pixels": exact, "group_only": len(excluded) - exact,
                 "remaining_before_dedup": len(candidates) - len(excluded), "excluded": excluded}
        candidates = [r for r in candidates if r["group"] not in test_groups]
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
    if exclude_overlap_from_seen:
        result["test_overlap_audit"] = audit
    result["fingerprint"] = digest(result)
    validate_manifest(result)
    return result


def validate_manifest(manifest: dict) -> None:
    if manifest.get("protocol") == "single_source":
        validate_single_source_manifest(manifest)
        return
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


def build_single_source_manifest(index: dict, training_generator: str = "SD1.4",
                                 validation_fraction: float = .1, seed: int = 42,
                                 evaluation_generators: Optional[list] = None) -> dict:
    """Freeze source-only fitting splits against the union of all evaluation groups."""
    if index.get("fingerprint") != digest({k: v for k, v in index.items() if k != "fingerprint"}):
        raise ValueError("Index fingerprint mismatch")
    evaluation = list(index["generators"]) if evaluation_generators is None else list(evaluation_generators)
    if (training_generator not in index["generators"] or not evaluation
            or len(set(evaluation)) != len(evaluation) or set(evaluation) - set(index["generators"])
            or training_generator not in evaluation):
        raise ValueError("Select an indexed source and unique evaluation generators including the source")
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0,1)")
    candidates = [r for r in index["records"]
                  if r["generator"] == training_generator and r["official_split"] == "train"]
    pools = {g: [] for g in evaluation}
    for row in index["records"]:
        if row["generator"] in pools and row["official_split"] == "val":
            pools[row["generator"]].append(row)
    test_groups, test_pixels = set(), set()
    for rows in pools.values():
        test_groups.update(r["group"] for r in rows)
        test_pixels.update(r["pixels_sha256"] for r in rows)
    excluded = []
    retained = []
    for row in candidates:
        if row["group"] in test_groups or row["pixels_sha256"] in test_pixels:
            excluded.append(dict(row, reason="exact_pixels" if row["pixels_sha256"] in test_pixels else "group_only"))
        else:
            retained.append(row)
    unique = collapse_duplicates(retained)
    val_groups = set()
    for label in (0, 1):
        groups = {r["group"] for r in unique if r["label"] == label}
        if len(groups) < 2:
            raise ValueError(f"Need >=2 independent source groups for label={label}")
        ordered = sorted(groups, key=lambda group: digest([seed, group]))
        count = max(1, min(len(ordered) - 1, round(len(ordered) * validation_fraction)))
        val_groups.update(ordered[:count])
    exact = sum(r["reason"] == "exact_pixels" for r in excluded)
    manifest = {
        "version": 2, "protocol": "single_source", "training_generator": training_generator,
        "seen_generators": [training_generator], "evaluation_generators": evaluation,
        "experiment_id": f"{training_generator.replace('.', '').lower()}_single_source",
        "split_seed": seed, "validation_fraction": validation_fraction,
        "index_fingerprint": index["fingerprint"], "grouping": index["grouping"],
        "class_to_idx": CLASS_TO_IDX, "excluded_images": index.get("excluded_images", []),
        "test_overlap_audit": {
            "policy": "exclude_source_candidates_against_all_test_groups",
            "candidate_records": len(candidates), "excluded_records": len(excluded),
            "exact_pixels": exact, "group_only": len(excluded) - exact,
            "overlap_groups": len({r["group"] for r in excluded}),
            "remaining_before_dedup": len(retained), "excluded": excluded},
        "removed_exact_training_duplicates": len(retained) - len(unique),
        "splits": {"train": [r for r in unique if r["group"] not in val_groups],
                   "validation": [r for r in unique if r["group"] in val_groups]},
        "tests": {g: collapse_duplicates(rows) for g, rows in pools.items()},
        "test_records_before_dedup": {g: len(rows) for g, rows in pools.items()},
    }
    manifest["fingerprint"] = digest(manifest)
    validate_manifest(manifest)
    return manifest


def validate_single_source_manifest(manifest: dict) -> None:
    if (manifest.get("fingerprint") != digest({k: v for k, v in manifest.items() if k != "fingerprint"})
            or manifest.get("class_to_idx") != CLASS_TO_IDX):
        raise ValueError("Manifest fingerprint or class mapping mismatch")
    source, evaluation = manifest["training_generator"], manifest["evaluation_generators"]
    if (source not in GENERATORS or manifest["seen_generators"] != [source] or source not in evaluation
            or len(set(evaluation)) != len(evaluation) or set(evaluation) - GENERATORS.keys()
            or set(manifest["tests"]) != set(evaluation) or set(manifest["splits"]) != {"train", "validation"}):
        raise ValueError("Invalid single-source generator/split identity")
    fitted_groups, fitted_pixels, fitted_paths = set(), set(), set()
    def identifiers(rows):
        if not rows or {r["label"] for r in rows} != {0, 1}:
            raise ValueError("Every split/test generator must contain both classes")
        return ({r["group"] for r in rows}, {r["pixels_sha256"] for r in rows},
                {p for r in rows for p in r.get("aliases", [r["path"]])})
    for name in ("train", "validation"):
        rows = manifest["splits"][name]
        groups, pixels, paths = identifiers(rows)
        if groups & fitted_groups or pixels & fitted_pixels or paths & fitted_paths:
            raise ValueError("Data leakage between training and validation")
        if any(r["official_split"] != "train" or r["generator"] != source
               or r["generators"] != [source] for r in rows):
            raise ValueError("Single-source fitting splits must use source official train only")
        fitted_groups.update(groups)
        fitted_pixels.update(pixels)
        fitted_paths.update(paths)
    # Shared samples between different official test subsets are permitted.
    for generator, rows in manifest["tests"].items():
        groups, pixels, paths = identifiers(rows)
        if groups & fitted_groups or pixels & fitted_pixels or paths & fitted_paths:
            raise ValueError("Data leakage between fitting splits and evaluation generators")
        if any(r["official_split"] != "val" or r["generator"] != generator
               or r["generators"] != [generator] for r in rows):
            raise ValueError("Tests must use the corresponding generator official val only")


def validate_experiment_config(config: dict, manifest: dict) -> None:
    data = config["data"]
    single = data.get("protocol", "logo") == "single_source"
    if single:
        identity = (manifest.get("protocol") == "single_source"
                    and data["training_generator"] == manifest.get("training_generator")
                    and data["evaluation_generators"] == manifest.get("evaluation_generators")
                    and set(data["generators"]) == set(manifest.get("evaluation_generators", [])))
    else:
        identity = (data.get("protocol", "logo") == "logo"
                    and manifest.get("protocol") == "logo_seen_train_group_validation_heldout_official_val_test"
                    and data["held_out_generator"] == manifest.get("held_out")
                    and set(data["generators"]) == set(manifest["seen_generators"]) | {manifest["held_out"]})
    if (not identity or data["split_seed"] != manifest["split_seed"]
            or data["validation_fraction"] != manifest["validation_fraction"]
            or data["perceptual_hamming_threshold"] != manifest["grouping"]["hamming_threshold"]
            or data["class_to_idx"] != CLASS_TO_IDX):
        raise ValueError("Configured protocol/fold/generators/class mapping do not match the manifest")
