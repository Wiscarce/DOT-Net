"""Evaluate a frozen checkpoint after validation-only model selection."""

import os
from pathlib import Path

import torch

from datasets.genimage import GenImageDataset
from datasets.manifest import digest, validate_experiment_config, validate_manifest
from engine.statistics import config_with_statistics
from engine.runtime import RuntimeOptions
from engine.trainer import evaluate, make_loader, seed_everything
from models import DOFNet


def evaluate_checkpoint(config: dict, manifest: dict, checkpoint: Path,
                        device_name: str = "cpu", model_factory=DOFNet,
                        runtime: RuntimeOptions = None) -> dict:
    runtime = runtime or RuntimeOptions()
    validate_manifest(manifest)
    validate_experiment_config(config, manifest)
    # Training checkpoints contain RNG state. Use checkpoints from a trusted run.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    resolved = state["resolved_config"]
    if (state["manifest_fingerprint"] != manifest["fingerprint"]
            or state["config_fingerprint"] != digest(resolved)
            or state["model_kind"] != model_factory.__qualname__):
        raise ValueError("Checkpoint configuration/model/manifest identity mismatch")
    validate_experiment_config(resolved, manifest)
    if (resolved["data"]["preprocessing"] != config["data"]["preprocessing"]
            or state["statistics_fingerprint"] != state["statistics"]["fingerprint"]):
        raise ValueError("Checkpoint preprocessing/statistics mismatch")
    expected = config_with_statistics(resolved, manifest, state["statistics"])["normalization"]
    if resolved["normalization"] != expected:
        raise ValueError("Checkpoint must use its training-split normalization")
    device = torch.device(device_name)
    precision = resolved["training"]["mixed_precision"]
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Evaluation requires an available cpu/cuda device")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU evaluation requires an explicit FP32 checkpoint configuration")
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("Selected GPU does not support BF16")
    if resolved["training"]["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(resolved["training"]["random_seed"], resolved["training"]["deterministic"])
    torch.set_num_threads(resolved["training"]["cpu_threads"])
    model = model_factory(resolved).to(device)
    model.load_state_dict(state["model"])
    tests = ({g: f"test/{g}" for g in manifest["evaluation_generators"]}
             if manifest["protocol"] == "single_source" else {manifest["held_out"]: "test"})
    results = {}
    for generator, split in tests.items():
        dataset = GenImageDataset(Path(config["data"]["genimage_root"]), manifest, split,
                                  resolved["data"]["preprocessing"],
                                  verify_content=config["data"]["verify_content"])
        results[generator] = evaluate(model, make_loader(dataset, resolved, 0, False, runtime), device, precision,
                                      progress_every=runtime.progress_every)
    keys = ("acc", "ap", "auc", "balanced_accuracy", "real_acc", "fake_acc")
    def macro(generators):
        return {key: sum(results[g][key] for g in generators) / len(generators) for key in keys} if generators else None
    seen = [g for g in tests if g in manifest["seen_generators"]]
    unseen = [g for g in tests if g not in manifest["seen_generators"]]
    return {"protocol": manifest["protocol"], "checkpoint": str(checkpoint),
            "checkpoint_next_epoch": state["next_epoch"], "manifest_fingerprint": manifest["fingerprint"],
            "index_fingerprint": manifest["index_fingerprint"], "statistics_fingerprint": state["statistics_fingerprint"],
            "threshold": .5, "selection_split": "validation", "seen_generators": seen, "unseen_generators": unseen,
            "by_generator": results, "macro_all": macro(list(tests)), "macro_seen": macro(seen),
            "macro_unseen": macro(unseen), "metric_scale": "0_to_1", "aggregation": "unweighted_generator_macro",
            "runtime_options": runtime.to_dict()}
