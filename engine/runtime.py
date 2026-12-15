"""Execution-only tuning and timing, separate from the experiment configuration."""

import argparse
from dataclasses import asdict, dataclass
import time
from typing import Optional

import torch


@dataclass(frozen=True)
class RuntimeOptions:
    # None preserves the existing YAML value and old checkpoint identity.
    num_workers: Optional[int] = None
    pin_memory: Optional[bool] = None
    prefetch_factor: int = 2
    progress_every: int = 200

    def __post_init__(self):
        if self.num_workers is not None and self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative")
        if self.prefetch_factor < 1 or self.progress_every < 0:
            raise ValueError("prefetch_factor must be positive; progress_every must be nonnegative")

    def loader_kwargs(self, data: dict) -> dict:
        workers = data["num_workers"] if self.num_workers is None else self.num_workers
        pin = data["pin_memory"] if self.pin_memory is None else self.pin_memory
        if workers < 0:
            raise ValueError("num_workers must be nonnegative")
        result = {"num_workers": workers, "pin_memory": pin, "persistent_workers": False}
        if workers:
            result.update(prefetch_factor=self.prefetch_factor, worker_init_fn=initialize_worker)
        return result

    def to_dict(self) -> dict:
        return asdict(self)


def initialize_worker(worker_id: int) -> None:
    # DataLoader seeds each worker; image flips use seed/epoch/path instead.
    # Avoid each decoding worker starting a full CPU thread pool.
    torch.set_num_threads(1)


def add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Execution-only override; start with 4 on the recorded server")
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prefetch-factor", type=int, default=2,
                        help="Batches prefetched per worker; used only with workers > 0")
    parser.add_argument("--progress-every", type=int, default=200,
                        help="Log every N train/validation batches; 0 disables progress")


def runtime_from_arguments(args: argparse.Namespace) -> RuntimeOptions:
    return RuntimeOptions(args.num_workers, args.pin_memory, args.prefetch_factor, args.progress_every)


def make_grad_scaler(enabled: bool):
    # torch.amp.GradScaler is available on the server (2.7), but not local 2.2.
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class BatchTimer:
    """Synchronized stage wall time, plus host time waiting for DataLoader.

    data_wait_seconds includes iterator/worker startup and next(iterator).
    It is host wait, NOT a CUDA-event measurement or a pure disk-I/O profile.
    """

    def __init__(self, loader, device: torch.device, count: int):
        self.loader, self.device, self.count = loader, device, count
        self.data_wait_seconds = 0.
        self.started = None

    def __iter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.started = time.perf_counter()
        before = time.perf_counter()
        iterator = iter(self.loader)
        self.data_wait_seconds += time.perf_counter() - before
        try:
            for _ in range(self.count):
                before = time.perf_counter()
                batch = next(iterator)
                self.data_wait_seconds += time.perf_counter() - before
                yield batch
        finally:
            # Release nonpersistent workers, including on a bounded benchmark.
            del iterator

    def snapshot(self, samples: int) -> dict:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - self.started
        return {"wall_seconds": seconds, "data_wait_seconds": self.data_wait_seconds,
                "data_wait_fraction": self.data_wait_seconds / seconds,
                "samples_per_second": samples / seconds}
