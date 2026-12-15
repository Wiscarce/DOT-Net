"""Verify that throughput changes preserve samples, updates and resume identity."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from datasets.genimage import GenImageDataset
from engine.runtime import RuntimeOptions, make_grad_scaler
from engine.trainer import check_gradients, evaluate, make_loader, train_epoch, train_run
from scripts.benchmark_training import benchmark
from tests.data_fixture import fixture, statistics_for
from tests.helpers import configure_test_runtime
from tests.test_training import TinyClassifier


class TestPerformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_test_runtime()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temporary.name)
        cls.config, _, cls.manifest = fixture(cls.base)
        cls.statistics = statistics_for(cls.config, cls.manifest)
        cls.config["training"].update(epochs=2, warmup_epochs=0, batch_size=2, evaluation_batch_size=5,
                                      samples_per_epoch=8, mixed_precision="fp32")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def config_for(self, name):
        config = copy.deepcopy(self.config)
        config["paths"].update(checkpoint_dir=str(self.base / name / "checkpoints"),
                               log_dir=str(self.base / name / "logs"))
        return config

    def test_runtime_preserves_samples_and_flips_across_workers_epochs(self):
        config = self.config_for("loader")
        original = copy.deepcopy(config)
        dataset = GenImageDataset(Path(config["data"]["genimage_root"]), self.manifest, "train",
                                  config["data"]["preprocessing"], True, 42)
        for epoch in (0, 1, 4):
            reference = list(make_loader(dataset, config, epoch, True, RuntimeOptions(0, False, 2, 0)))
            actual = list(make_loader(dataset, config, epoch, True, RuntimeOptions(1, False, 3, 0)))
            self.assertEqual([b["path"] for b in actual], [b["path"] for b in reference])
            for a, b in zip(actual, reference):
                torch.testing.assert_close(a["image"], b["image"], rtol=0, atol=0)
                torch.testing.assert_close(a["label"], b["label"], rtol=0, atol=0)
        self.assertEqual(config, original)
        self.assertNotIn("prefetch_factor", RuntimeOptions(0).loader_kwargs(config["data"]))
        for kwargs in ({"num_workers": -1}, {"prefetch_factor": 0}, {"progress_every": -1}):
            with self.assertRaises(ValueError):
                RuntimeOptions(**kwargs)

    def test_resume_can_change_loader_runtime_without_changing_updates(self):
        full_config, restart_config = self.config_for("full"), self.config_for("restart")
        full = train_run(full_config, self.manifest, self.statistics, model_factory=TinyClassifier,
                         runtime=RuntimeOptions(0, False, 2, 0))
        first = train_run(restart_config, self.manifest, self.statistics, model_factory=TinyClassifier,
                          stop_after_epoch=1, runtime=RuntimeOptions(0, False, 2, 0))
        checkpoint = Path(first["checkpoint_dir"]) / "latest.pt"
        before = torch.load(checkpoint, weights_only=False)
        restarted = train_run(restart_config, self.manifest, self.statistics, model_factory=TinyClassifier,
                              resume=checkpoint, runtime=RuntimeOptions(1, False, 2, 0))
        a = torch.load(Path(full["checkpoint_dir"]) / "latest.pt", weights_only=False)
        b = torch.load(checkpoint, weights_only=False)
        self.assertEqual(full["history"], restarted["history"])
        self.assertEqual(before["config_fingerprint"], b["config_fingerprint"])
        self.assertEqual(a["scheduler"], b["scheduler"])
        for name in a["model"]:
            torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
        performance = [json.loads(line) for line in (Path(first["log_dir"]) / "performance.jsonl").read_text().splitlines()]
        self.assertEqual(len(performance), 2)
        self.assertGreater(performance[-1]["train"]["samples_per_second"], 0)

    def test_gradient_failures_still_prevent_optimizer_update(self):
        model = torch.nn.Linear(3, 2)
        x, y = torch.randn(2, 3), torch.tensor([0, 1])
        loader = torch.utils.data.DataLoader([{"image": a, "label": b} for a, b in zip(x, y)], batch_size=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        handle = model.weight.register_hook(lambda gradient: gradient * float("nan"))
        before = copy.deepcopy(model.state_dict())
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            with self.assertRaisesRegex(RuntimeError, "nonfinite gradient.*weight"):
                train_epoch(model, loader, optimizer, make_grad_scaler(False), torch.device("cpu"), "fp32", 1)
            step.assert_not_called()
        handle.remove()
        for name in before:
            torch.testing.assert_close(before[name], model.state_dict()[name], rtol=0, atol=0)
        model.zero_grad(set_to_none=True)
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            check_gradients(model)

    def test_evaluation_matches_direct_reference_including_short_last_batch(self):
        torch.manual_seed(99)
        model = torch.nn.Linear(3, 2).eval()
        x, y = torch.randn(7, 3), torch.tensor([0, 1, 0, 1, 1, 0, 1])
        loader = torch.utils.data.DataLoader([{"image": a, "label": b} for a, b in zip(x, y)], batch_size=3)
        from engine.metrics import binary_metrics
        with torch.no_grad():
            logits = [model(x[i:i + 3]) for i in range(0, 7, 3)]
            reference = binary_metrics(y.tolist(), torch.cat(logits).softmax(1)[:, 1].tolist())
            reference["loss"] = sum(F.cross_entropy(z, y[i:i + 3], reduction="sum").item()
                                    for z, i in zip(logits, range(0, 7, 3))) / 7
        timing = {}
        actual = evaluate(model, loader, torch.device("cpu"), "fp32", performance=timing)
        self.assertEqual(actual, reference)
        self.assertGreater(timing["wall_seconds"], 0)

    def test_benchmark_is_bounded_and_does_not_write_checkpoints(self):
        config = self.config_for("benchmark")
        report = benchmark(config, self.manifest, self.statistics, "cpu",
                           [RuntimeOptions(0, False, 2, 0), RuntimeOptions(1, False, 2, 0)],
                           batches=2, warmup_batches=1, model_factory=TinyClassifier)
        self.assertFalse(report["training_checkpoint_read_or_written"])
        self.assertFalse(Path(config["paths"]["checkpoint_dir"]).exists())
        a, b = report["profiles"]
        self.assertEqual(a["training"], b["training"])
        self.assertEqual(a["training"]["samples"], 4)
        self.assertEqual(a["training"]["optimizer_steps"], 2)
        self.assertGreater(b["performance"]["samples_per_second"], 0)


if __name__ == "__main__":
    unittest.main()
