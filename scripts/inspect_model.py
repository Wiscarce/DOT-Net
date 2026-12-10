"""Random-input model statistics and optional backward smoke test, no datasets."""

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
from torch import nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import DOFNet
from models.config import DEFAULT_CONFIG, load_config


def tensor_shapes(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise RuntimeError("Nonfinite intermediate tensor")
        return list(value.shape)
    return {key: tensor_shapes(item) for key, item in value.items()}


def inspect(args: argparse.Namespace) -> Dict[str, Any]:
    config = load_config(args.config)
    options = config["inspection"]
    batch = options["batch_size"] if args.batch_size is None else args.batch_size
    repeats = options["repeats"] if args.repeats is None else args.repeats
    warmup = options["warmup"] if args.warmup is None else args.warmup
    threads = options["cpu_threads"] if args.cpu_threads is None else args.cpu_threads
    if batch < 1 or repeats < 1 or warmup < 0 or threads < 1:
        raise ValueError("batch, repeats, threads must be positive; warmup must be nonnegative")
    if args.backward and batch < 2:
        raise ValueError("--backward needs batch-size >=2 for the specified BatchNorm1d head")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Inspection supports cpu or cuda devices")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected Python environment")
    torch.set_num_threads(threads)
    seed = config["training"]["random_seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = DOFNet(config).to(device).eval()
    resolution = config["model"]["input_resolution"]
    x = torch.randint(0, 256, (batch, 3, resolution, resolution), device=device).float()

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Count actual Conv2d/Linear calls, including the three calls to the shared
    # embedding. Functional arithmetic, BN/GN, activations and pooling excluded.
    macs = 0

    def count_ops(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            macs += output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        elif isinstance(module, nn.Linear):
            macs += output.numel() * module.in_features

    hooks = [m.register_forward_hook(count_ops) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        with torch.inference_mode():
            result = model(x, return_intermediates=True)
            shapes = tensor_shapes(result)
    finally:
        for hook in hooks:
            hook.remove()
    del result
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        synchronize()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(repeats):
            synchronize()
            start = time.perf_counter()
            model(x)
            synchronize()
            times.append((time.perf_counter() - start) * 1000)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    backward_report = None
    if args.backward:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        logits = model(x)
        loss = F.cross_entropy(logits, torch.arange(batch, device=device) % 2)
        loss.backward()
        bad = [name for name, p in model.named_parameters() if p.requires_grad and
               (p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().any())]
        if bad:
            raise RuntimeError(f"Missing, nonfinite or all-zero parameter gradients: {bad}")
        backward_report = {"loss": loss.item(), "all_parameter_tensors_have_finite_nonzero_gradient": True,
                           "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    modules = {name: {"total": sum(p.numel() for p in module.parameters()),
                      "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad)}
               for name, module in model.named_children()}
    return {
        "environment": {"python": platform.python_version(), "python_executable": sys.executable,
                        "platform": platform.platform(), "torch": torch.__version__,
                        "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                        "device": str(device), "cpu_threads": threads,
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "config": str(Path(args.config).resolve()), "seed": seed,
        "normalization_enabled": config["normalization"]["enabled"],
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "masked_parameter_elements": sum(int((m.mask == 0).sum()) for m in model.modules() if hasattr(m, "mask")),
        "module_parameters": modules, "input_shape": list(x.shape), "output_shapes": shapes,
        "conv_linear_macs_per_batch": macs, "conv_linear_macs_per_image": macs // batch,
        "conv_linear_flops_per_image": 2 * macs // batch,
        "flop_scope": "Conv2d+Linear only; multiply/add=2 FLOPs. Dense 3x3 masked kernels counted; excludes all other ops. Not full-model FLOPs.",
        "eval_forward_ms": times, "eval_forward_mean_ms": sum(times) / repeats,
        "cuda_eval_peak_allocated_bytes": peak, "backward": backward_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--output", type=Path, help="Optional JSON report, relative to current directory")
    args = parser.parse_args()
    report = inspect(args)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
