"""Index original GenImage and prepare a frozen group-disjoint LOGO manifest."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.manifest import (build_index, build_logo_manifest, digest,
                              validate_zero_byte_exclusions, write_json)
from models.config import DEFAULT_CONFIG, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--reindex", action="store_true", help="Explicitly rescan image contents rather than reuse the index")
    args = parser.parse_args()
    config = load_config(args.config)
    data = config["data"]
    path = Path(data["index_path"])
    sources = json.loads(Path(data["source_groups_file"]).read_text(encoding="utf-8-sig")) if data["source_groups_file"] else None
    exclusions_path = data.get("zero_byte_exclusions_file")
    exclusions = json.loads(Path(exclusions_path).read_text(encoding="utf-8-sig")) if exclusions_path else {}
    validate_zero_byte_exclusions(Path(data["genimage_root"]), data["generators"], exclusions)
    if path.exists() and not args.reindex:
        index = json.loads(path.read_text(encoding="utf-8-sig"))
        if index["fingerprint"] != digest({k: v for k, v in index.items() if k != "fingerprint"}):
            raise ValueError("Index fingerprint mismatch")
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
    manifest = build_logo_manifest(index, data["held_out_generator"], data["validation_fraction"], data["split_seed"])
    write_json(Path(data["manifest_path"]), manifest)
    print(json.dumps({"manifest": data["manifest_path"], "fingerprint": manifest["fingerprint"],
                      "excluded_zero_byte_images": len(index.get("excluded_images", [])),
                      "sizes": {name: len(rows) for name, rows in manifest["splits"].items()}}, indent=2))


if __name__ == "__main__":
    main()
