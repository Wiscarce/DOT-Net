"""Bounded real-training throughput probe; never loads/saves a training checkpoint.

Run on an otherwise idle GPU. Each profile creates fresh weights and optimizer,
uses the same seeds and samples, and keeps all normal content/finite checks.
The measurements are diagnostics, not detection results.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.genimage import GenImageDataset
from datasets.manifest import load_manifest, validate_experiment_config, validate_manifest, write_json
from engine.runtime import RuntimeOptions, make_grad_scaler
from engine.statistics import config_with_statistics
from engine.trainer import make_loader, seed_everything, train_epoch
from models import DOFNet
from models.config import DEFAULT_CONFIG, load_config


def benchmark(config: dict, manifest: dict, statistics: dict, device_name: str,
              profiles: list, batches: int, warmup_batches: int,
              model_factory=DOFNet) -> dict:
    if batches < 1 or warmup_batches < 1:
        raise ValueError("Measured and warmup batch counts must be positive")
    validate_manifest(manifest)
    validate_experiment_config(config, manifest)
    resolved = config_with_statistics(config, manifest, statistics)
    settings = resolved["training"]
    device = torch.device(device_name)
    precision = settings["mixed_precision"]
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU benchmark requires explicit fp32 configuration")
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is not supported")
    if settings["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(settings["cpu_threads"])
    dataset = GenImageDataset(Path(resolved["data"]["genimage_root"]), manifest, "train",
                              resolved["data"]["preprocessing"], True, settings["random_seed"],
                              resolved["data"]["verify_content"])
    results = []
    for runtime in profiles:
        seed_everything(settings["random_seed"], settings["deterministic"])
        model = model_factory(resolved).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                      weight_decay=settings["weight_decay"])
        scaler = make_grad_scaler(device.type == "cuda" and precision == "fp16")
        warmup = make_loader(dataset, resolved, 0, True, runtime)
        if max(batches, warmup_batches) > len(warmup):
            raise ValueError("Requested benchmark exceeds the training loader; use fewer batches")
        print(json.dumps({"event": "benchmark_start", "runtime": runtime.to_dict()}), flush=True)
        train_epoch(model, warmup, optimizer, scaler, device, precision, settings["accumulation_steps"],
                    max_batches=warmup_batches)
        measured = make_loader(dataset, resolved, 1, True, runtime)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        timing = {}
        training = train_epoch(model, measured, optimizer, scaler, device, precision, settings["accumulation_steps"],
                               max_batches=batches, performance=timing)
        result = {"runtime": runtime.to_dict(), "training": training, "performance": timing,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
        results.append(result)
        print(json.dumps({"event": "benchmark_result", **result}), flush=True)
        del model, optimizer, scaler, warmup, measured
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {"kind": "bounded_throughput_probe", "detection_results": False,
            "training_checkpoint_read_or_written": False, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__, "python": platform.python_version(),
            "manifest_fingerprint": manifest["fingerprint"], "statistics_fingerprint": statistics["fingerprint"],
            "warmup_batches": warmup_batches, "measured_batches": batches,
            "batch_size": settings["batch_size"], "precision": precision,
            "verify_content": resolved["data"]["verify_content"], "profiles": results,
            "timing_scope": "loader startup, input, transfer, compute, optimizer, worker shutdown; CUDA synchronized",
            "caveat": "Filesystem cache and profile order affect results; repeat on an idle GPU"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4, 8])
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--warmup-batches", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Benchmark output already exists; choose a new filename")
    # Prevent accidentally overwriting a config, manifest, statistics or checkpoint.
    if args.output.suffix != ".json" or not args.output.resolve().is_relative_to(Path("outputs/benchmarks").resolve()):
        parser.error("Output must be a new .json file inside outputs/benchmarks")
    config = load_config(args.config)
    manifest = load_manifest(Path(config["data"]["manifest_path"]))
    statistics = json.loads(Path(config["data"]["statistics_path"]).read_text(encoding="utf-8-sig"))
    # First profile mirrors YAML loader settings; the rest test pinned input.
    profiles = [RuntimeOptions(progress_every=0)]
    profiles.extend(RuntimeOptions(w, True, args.prefetch_factor, 0) for w in args.workers)
    report = benchmark(config, manifest, statistics, args.device, profiles, args.batches, args.warmup_batches)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
