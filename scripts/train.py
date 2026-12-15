"""DOF-Net training entry; --synthetic-smoke touches only generated fixtures."""

import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.genimage import GenImageDataset
from datasets.manifest import build_index, build_logo_manifest, build_single_source_manifest, load_manifest, write_json
from engine.statistics import fit_statistics
from engine.evaluation import evaluate_checkpoint
from engine.trainer import train_run
from engine.runtime import add_runtime_arguments, runtime_from_arguments
from models.config import DEFAULT_CONFIG, load_config
from scripts.synthetic_data import create_synthetic_genimage


def synthetic_smoke(config: dict, output: Path) -> dict:
    """Two optimizer updates of the full 22.9M-parameter model, with restart."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["training"]["cpu_threads"])
    # All disposable data/checkpoints are owned by this verified output directory.
    # Keep only the small diagnostic summary; never leave synthetic weights under
    # a filename that could be mistaken for a real GenImage training checkpoint.
    with tempfile.TemporaryDirectory(prefix="synthetic-", dir=output) as temporary:
        work = Path(temporary).resolve()
        if not work.is_relative_to(output):
            raise ValueError("Synthetic workspace must stay inside the output directory")
        resolved = copy.deepcopy(config)
        overrides = config["smoke"]
        for name in ("epochs", "batch_size", "evaluation_batch_size", "accumulation_steps", "warmup_epochs", "mixed_precision"):
            resolved["training"][name] = overrides[name]
        resolved["data"].update(genimage_root=str(work / "GenImage"), num_workers=0, pin_memory=False,
                               zero_byte_exclusions_file=None)
        resolved["paths"].update(checkpoint_dir=str(work / "checkpoints"), log_dir=str(work / "logs"))
        create_synthetic_genimage(Path(resolved["data"]["genimage_root"]), overrides["seed"])
        data = resolved["data"]
        index = build_index(Path(data["genimage_root"]), data["generators"], data["perceptual_hamming_threshold"])
        if data.get("protocol", "logo") == "single_source":
            manifest = build_single_source_manifest(index, data["training_generator"], data["validation_fraction"],
                                                   data["split_seed"], data["evaluation_generators"])
        else:
            manifest = build_logo_manifest(index, data["held_out_generator"], data["validation_fraction"], data["split_seed"],
                                           exclude_overlap_from_seen=data.get("exclude_test_overlap", False))
        dataset = GenImageDataset(Path(data["genimage_root"]), manifest, "train", data["preprocessing"])
        statistics = fit_statistics(dataset, data["statistics_batch_size"])
        first = train_run(resolved, manifest, statistics, "cpu", stop_after_epoch=1, run_kind="synthetic_smoke")
        checkpoint = Path(first["checkpoint_dir"]) / "latest.pt"
        final = train_run(resolved, manifest, statistics, "cpu", resume=checkpoint, run_kind="synthetic_smoke")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        evaluation = evaluate_checkpoint(resolved, manifest, Path(final["checkpoint_dir"]) / "best.pt", "cpu")
        assert state["next_epoch"] == overrides["epochs"]
        assert state["model"]["low_normalization.enabled"].item()
        assert state["model"]["high_normalization.enabled"].item()
        summary = {"kind": "synthetic_smoke_only", "real_data_used": False, "model_parameters": final["parameters"],
                   "manifest_fingerprint": manifest["fingerprint"], "statistics_fingerprint": statistics["fingerprint"],
                   "split_sizes": {name: len(rows) for name, rows in manifest["splits"].items()},
                   "test_evaluation": evaluation,
                   "statistics_sample_count": statistics["sample_count"], "normalization_enabled": True,
                   "checkpoint_resume_completed": True, "next_epoch": state["next_epoch"],
                   "history": final["history"], "torch": torch.__version__, "device": "cpu",
                   "synthetic_metrics_are_detection_results": False,
                   "temporary_images_and_checkpoints_removed_after_run": True}
        write_json(output / "statistics.synthetic.json", statistics)
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--smoke-output", type=Path, default=Path("outputs/synthetic_smoke"))
    add_runtime_arguments(parser)
    args = parser.parse_args()
    runtime = runtime_from_arguments(args)
    config = load_config(args.config)
    if args.synthetic_smoke:
        if args.num_workers is not None or args.pin_memory is not None or args.prefetch_factor != 2:
            parser.error("Synthetic smoke owns its loader settings; use unit tests for worker equivalence")
        if args.resume is not None or args.device != "cpu":
            raise ValueError("Synthetic smoke manages its own CPU checkpoint restart")
        summary = synthetic_smoke(config, args.smoke_output)
        print(json.dumps(summary, indent=2))
        return
    data = config["data"]
    manifest = load_manifest(Path(data["manifest_path"]))
    statistics = json.loads(Path(data["statistics_path"]).read_text(encoding="utf-8-sig"))
    result = train_run(config, manifest, statistics, args.device, args.resume, runtime=runtime)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
