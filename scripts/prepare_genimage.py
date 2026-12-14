"""Reuse a GenImage index to prepare single-source or supplementary LOGO manifests."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.manifest import (build_index, build_logo_manifest, build_single_source_manifest, digest,
                              validate_zero_byte_exclusions, write_json)
from models.config import DEFAULT_CONFIG, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reindex", action="store_true", help="Explicitly rescan image contents rather than reuse the index")
    mode.add_argument("--exclude-overlap-from-seen", action="store_true",
                      help="Use an existing index and exclude seen train candidates in held-out test groups")
    args = parser.parse_args()
    config = load_config(args.config)
    data = config["data"]
    path = Path(data["index_path"])
    if (args.exclude_overlap_from_seen or data.get("require_existing_index", False)) and not args.reindex and not path.is_file():
        parser.error(f"Conflict resolution requires the existing index: {path}")
    sources = json.loads(Path(data["source_groups_file"]).read_text(encoding="utf-8-sig")) if data["source_groups_file"] else None
    exclusions_path = data.get("zero_byte_exclusions_file")
    exclusions = json.loads(Path(exclusions_path).read_text(encoding="utf-8-sig")) if exclusions_path else {}
    validate_zero_byte_exclusions(Path(data["genimage_root"]), data["generators"], exclusions)
    if path.exists() and not args.reindex:
        index = json.loads(path.read_text(encoding="utf-8-sig"))
        # Each manifest builder checks the complete index fingerprint before using records.
        if set(index["generators"]) != set(data["generators"]) or index["grouping"]["hamming_threshold"] != data["perceptual_hamming_threshold"]:
            raise ValueError("Index does not match configured generators/grouping; use a new index path or --reindex")
        if index["grouping"]["source_groups_sha256"] != digest(sources or {}):
            raise ValueError("Source-group map changed; use a new index path or --reindex")
        if index["grouping"].get("zero_byte_exclusions_sha256", digest({})) != digest(exclusions):
            raise ValueError("Zero-byte exclusions changed; use a new index path or --reindex")
    else:
        index = build_index(Path(data["genimage_root"]), data["generators"], data["perceptual_hamming_threshold"],
                            sources, zero_byte_exclusions=exclusions)
        write_json(path, index)
    protocol = data.get("protocol", "logo")
    if protocol == "single_source":
        if args.exclude_overlap_from_seen:
            parser.error("Single-source filtering already uses the union of all test groups")
        manifest = build_single_source_manifest(index, data["training_generator"],
                    data["validation_fraction"], data["split_seed"], data["evaluation_generators"])
    elif protocol == "logo":
        manifest = build_logo_manifest(index, data["held_out_generator"], data["validation_fraction"], data["split_seed"],
                    exclude_overlap_from_seen=args.exclude_overlap_from_seen or data.get("exclude_test_overlap", False))
    else:
        parser.error(f"Unknown data protocol: {protocol}")
    write_json(Path(data["manifest_path"]), manifest)
    summary = {"manifest": data["manifest_path"], "fingerprint": manifest["fingerprint"],
               "index_fingerprint": manifest["index_fingerprint"],
               "excluded_zero_byte_images": len(index.get("excluded_images", [])),
               "removed_exact_training_duplicates": manifest["removed_exact_training_duplicates"],
               "sizes": {name: len(rows) for name, rows in manifest["splits"].items()}}
    if "tests" in manifest:
        summary["test_sizes"] = {g: len(rows) for g, rows in manifest["tests"].items()}
        summary["protocol"] = manifest["protocol"]
        summary["training_generator"] = manifest["training_generator"]
    if "test_overlap_audit" in manifest:
        summary["test_overlap_audit"] = {k: v for k, v in manifest["test_overlap_audit"].items() if k != "excluded"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
