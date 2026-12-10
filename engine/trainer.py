"""Single-device AdamW training; epoch-boundary restart; no model alterations."""

import contextlib
import json
import math
import os
import platform
import random
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from datasets.genimage import GenImageDataset, balanced_weights
from datasets.manifest import CLASS_TO_IDX, digest, validate_manifest, write_json
from engine.metrics import binary_metrics
from engine.statistics import config_with_statistics
from models import DOFNet


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic


def make_loader(dataset: GenImageDataset, config: dict, epoch: int, training: bool) -> DataLoader:
    seed = config["training"]["random_seed"] + epoch
    generator = torch.Generator().manual_seed(seed)
    batch = config["training"]["batch_size"] if training else config["training"]["evaluation_batch_size"]
    sampler = None
    if training:
        if batch < 2:
            raise ValueError("Training batch_size must be >=2 for BatchNorm1d")
        dataset.set_epoch(epoch)
        weights = balanced_weights(dataset.records, dataset.manifest["seen_generators"])
        count = config["training"]["samples_per_epoch"] or len(dataset)
        sampler = WeightedRandomSampler(weights, count, replacement=True, generator=generator)
    loader = DataLoader(dataset, batch_size=batch, sampler=sampler, shuffle=False,
                        drop_last=training, num_workers=config["data"]["num_workers"],
                        pin_memory=config["data"]["pin_memory"], persistent_workers=False,
                        generator=torch.Generator().manual_seed(seed + 100_000))
    if len(loader) == 0:
        raise ValueError("No complete training batch; reduce batch_size or inspect the manifest")
    return loader


def amp_context(device: torch.device, precision: str):
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type,
                          dtype=torch.float16 if precision == "fp16" else torch.bfloat16)


def train_epoch(model: torch.nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                scaler, device: torch.device, precision: str, accumulation_steps: int,
                max_batches: Optional[int] = None) -> dict:
    model.train()
    consumed, steps, total_loss, group = 0, 0, 0., []
    count = len(loader) if max_batches is None else min(len(loader), max_batches)
    if accumulation_steps < 1 or count < 1:
        raise ValueError("accumulation_steps and processed batch count must be positive")

    def update(batches: list) -> None:
        nonlocal consumed, steps, total_loss
        optimizer.zero_grad(set_to_none=True)
        size = sum(len(batch["label"]) for batch in batches)
        for batch in batches:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with amp_context(device, precision):
                logits = model(x)
                loss_sum = F.cross_entropy(logits.float(), y, reduction="sum")
            if not torch.isfinite(loss_sum):
                raise RuntimeError("Nonfinite training loss")
            scaler.scale(loss_sum / size).backward()
            consumed += len(y)
            total_loss += loss_sum.detach().item()
        scaler.unscale_(optimizer)
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
                raise RuntimeError(f"Missing or nonfinite gradient: {name}")
        scaler.step(optimizer)
        scaler.update()
        steps += 1

    for i, batch in enumerate(loader):
        if i >= count:
            break
        group.append(batch)
        if len(group) == accumulation_steps or i + 1 == count:
            update(group)
            group = []
    return {"loss": total_loss / consumed, "samples": consumed, "optimizer_steps": steps,
            "batches": count, "nominal_effective_batch_size": loader.batch_size * accumulation_steps,
            "sampler_draws_per_epoch": len(loader.sampler),
            "drop_last_draws_per_epoch": len(loader.sampler) % loader.batch_size,
            "partial_epoch": count < len(loader)}


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, precision: str,
             max_batches: Optional[int] = None) -> dict:
    model.eval()
    labels, scores, total_loss = [], [], 0.
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = batch["image"].to(device), batch["label"].to(device)
        with amp_context(device, precision):
            logits = model(x).float()
            loss = F.cross_entropy(logits, y, reduction="sum")
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise RuntimeError("Nonfinite evaluation outputs")
        total_loss += loss.item()
        labels.extend(y.cpu().tolist())
        scores.extend(logits.softmax(1)[:, 1].cpu().tolist())
    result = binary_metrics(labels, scores)
    result["loss"] = total_loss / len(labels)
    return result


def capture_rng() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise ValueError("CUDA checkpoint requires its original CUDA runtime")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train_run(config: dict, manifest: dict, statistics: dict, device_name: str = "cpu",
              resume: Optional[Path] = None, stop_after_epoch: Optional[int] = None,
              run_kind: str = "training", model_factory: Callable = DOFNet) -> dict:
    """Run only when explicitly called; training/validation loaders never read test images.

    stop_after_epoch is an epoch-boundary interruption hook for smoke/restart tests.
    Synthetic limits are allowed only in a run labelled synthetic_smoke.
    """
    validate_manifest(manifest)
    if (config["data"]["held_out_generator"] != manifest["held_out"]
            or set(config["data"]["generators"]) != set(manifest["seen_generators"]) | {manifest["held_out"]}
            or config["data"]["split_seed"] != manifest["split_seed"]
            or config["data"]["validation_fraction"] != manifest["validation_fraction"]
            or config["data"]["perceptual_hamming_threshold"] != manifest["grouping"]["hamming_threshold"]
            or config["data"]["class_to_idx"] != CLASS_TO_IDX):
        raise ValueError("Configured fold/generators/class mapping do not match the manifest")
    resolved = config_with_statistics(config, manifest, statistics)
    settings = resolved["training"]
    if settings["deterministic"]:
        # Process-local setting required by deterministic CUDA BLAS; no package
        # or persistent server/Conda environment is modified.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if (settings["optimizer"] != "AdamW" or settings["loss"] != "cross_entropy"
            or settings["scheduler"] != "cosine" or settings["selection_metric"] != "validation_ap"):
        raise ValueError("Training must use the planned AdamW/CE/cosine/validation AP protocol")
    epochs, warmup = settings["epochs"], settings["warmup_epochs"]
    accumulation = settings["accumulation_steps"]
    if epochs < 1 or not 0 <= warmup < epochs or accumulation < 1 or settings["early_stopping_patience"] < 1:
        raise ValueError("Invalid epoch, warmup, accumulation or patience settings")
    limits = resolved.get("smoke", {}) if run_kind == "synthetic_smoke" else {}
    device = torch.device(device_name)
    precision = settings["mixed_precision"]
    if precision not in ("fp32", "fp16", "bf16") or device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu/cuda and fp32/fp16/bf16 precision")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available in the selected environment")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training smoke uses explicit fp32; CUDA AMP is not silently disabled")
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("Selected CUDA device does not support BF16")
    torch.set_num_threads(settings["cpu_threads"])
    seed_everything(settings["random_seed"], settings["deterministic"])
    root = Path(resolved["data"]["genimage_root"])
    train_data = GenImageDataset(root, manifest, "train", resolved["data"]["preprocessing"], True,
                                settings["random_seed"], resolved["data"]["verify_content"])
    validation_data = GenImageDataset(root, manifest, "validation", resolved["data"]["preprocessing"],
                                     verify_content=resolved["data"]["verify_content"])
    validation_loader = make_loader(validation_data, resolved, 0, False)
    model = model_factory(resolved).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])

    def lr_factor(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / warmup
        return .5 * (1 + math.cos(math.pi * min(epoch - warmup, epochs - warmup) / (epochs - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    # This API exists in both the checked local torch 2.2 and target torch 2.5.
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and precision == "fp16")
    run_name = f"{manifest['held_out']}_seed{settings['random_seed']}"
    checkpoint_dir = Path(resolved["paths"]["checkpoint_dir"]) / run_name
    log_dir = Path(resolved["paths"]["log_dir"]) / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    config_fingerprint = digest(resolved)
    start, best_ap, bad_epochs, history = 0, -1., 0, []
    if resume is not None:
        # Full training checkpoints contain RNG states; load only your own trusted
        # locally generated files. Model-only exports can use weights_only=True.
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if (state["config_fingerprint"] != config_fingerprint or state["statistics_fingerprint"] != statistics["fingerprint"]
                or state["manifest_fingerprint"] != manifest["fingerprint"] or state["run_kind"] != run_kind
                or state["device_type"] != device.type or state["model_kind"] != model_factory.__qualname__):
            raise ValueError("Resume configuration, data, statistics, model or runtime identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best_ap, bad_epochs, history = state["next_epoch"], state["best_ap"], state["bad_epochs"], state["history"]
        restore_rng(state["rng"])
    elif (checkpoint_dir / "latest.pt").exists() or (log_dir / "history.jsonl").exists():
        raise FileExistsError("Run already exists; choose new output paths or resume its checkpoint")
    (log_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False), encoding="utf-8")
    write_json(log_dir / "run_metadata.json", {"run_kind": run_kind, "config_fingerprint": config_fingerprint,
        "manifest_fingerprint": manifest["fingerprint"], "statistics_fingerprint": statistics["fingerprint"],
        "normalization_enabled": True, "torch": torch.__version__, "python": platform.python_version(),
        "device": str(device), "cuda_build": torch.version.cuda, "selection_split": "validation",
        "selection_metric": "ap", "test_split_used": False})
    for epoch in range(start, epochs):
        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            break
        if bad_epochs >= settings["early_stopping_patience"]:
            break
        loader = make_loader(train_data, resolved, epoch, True)
        used_lr = optimizer.param_groups[0]["lr"]
        train_result = train_epoch(model, loader, optimizer, scaler, device, precision, accumulation,
                                   limits.get("max_train_batches"))
        validation = evaluate(model, validation_loader, device, precision, limits.get("max_validation_batches"))
        improved = validation["ap"] > best_ap
        best_ap, bad_epochs = (validation["ap"], 0) if improved else (best_ap, bad_epochs + 1)
        history.append({"epoch": epoch, "learning_rate": used_lr, "train": train_result, "validation": validation})
        scheduler.step()
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "rng": capture_rng(), "next_epoch": epoch + 1, "best_ap": best_ap,
                 "bad_epochs": bad_epochs, "history": history, "config_fingerprint": config_fingerprint,
                 "manifest_fingerprint": manifest["fingerprint"], "statistics_fingerprint": statistics["fingerprint"],
                 "resolved_config": resolved, "statistics": statistics, "run_kind": run_kind,
                 "model_kind": model_factory.__qualname__, "device_type": device.type}
        save_checkpoint(checkpoint_dir / "latest.pt", state)
        if improved:
            save_checkpoint(checkpoint_dir / "best.pt", state)
        (log_dir / "history.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8")
        print(json.dumps(history[-1]), flush=True)
    return {"history": history, "best_validation_ap": best_ap, "checkpoint_dir": str(checkpoint_dir),
            "log_dir": str(log_dir), "parameters": sum(p.numel() for p in model.parameters()), "run_kind": run_kind}
