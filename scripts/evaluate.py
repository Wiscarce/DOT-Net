"""Report per-generator test metrics using a checkpoint selected on source validation."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.manifest import load_manifest, write_json
from engine.evaluation import evaluate_checkpoint
from engine.runtime import add_runtime_arguments, runtime_from_arguments
from models.config import DEFAULT_CONFIG, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    add_runtime_arguments(parser)
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = load_manifest(Path(config["data"]["manifest_path"]))
    report = evaluate_checkpoint(config, manifest, args.checkpoint, args.device,
                                 runtime=runtime_from_arguments(args))
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
