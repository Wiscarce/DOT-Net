import copy
import tempfile
import unittest
from pathlib import Path

import torch

from datasets.genimage import GenImageDataset
from engine.metrics import binary_metrics
from engine.trainer import make_loader, train_epoch, train_run
from tests.data_fixture import fixture, statistics_for
from tests.helpers import configure_test_runtime


class TinyClassifier(torch.nn.Module):
    """Trainer-only restart oracle; full DOF-Net is exercised by CLI smoke."""
    def __init__(self, config):
        super().__init__()
        self.head = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(3,2))

    def forward(self, x):
        return self.head(x.mean((2,3))/255)


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_test_runtime()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temporary.name)
        cls.config, _, cls.manifest = fixture(cls.base)
        cls.statistics = statistics_for(cls.config, cls.manifest)
        cls.config["training"].update(epochs=3,warmup_epochs=1,batch_size=2,evaluation_batch_size=7,
                                     accumulation_steps=2,samples_per_epoch=6,mixed_precision="fp32")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def run_config(self, name):
        config = copy.deepcopy(self.config)
        config["paths"].update(checkpoint_dir=str(self.base/name/"checkpoints"),log_dir=str(self.base/name/"logs"))
        return config

    def test_metrics_ties_and_known_answers(self) -> None:
        perfect = binary_metrics([0,1,0,1],[.1,.9,.2,.8])
        self.assertEqual(perfect["ap"],1)
        self.assertEqual(perfect["auc"],1)
        tied = binary_metrics([0,1,0,1],[.5]*4)
        self.assertEqual(tied["ap"],.5)
        self.assertEqual(tied["auc"],.5)
        self.assertEqual(tied["acc"],.5)
        reversed_scores = binary_metrics([0,1],[.9,.1])
        self.assertEqual(reversed_scores["auc"],0)
        self.assertEqual(reversed_scores["ap"],.5)

    def test_sampler_order_and_flip_reproduce_at_epoch_boundary(self) -> None:
        config = self.run_config("loader")
        dataset = GenImageDataset(Path(config["data"]["genimage_root"]),self.manifest,"train",
                                  config["data"]["preprocessing"],True,42)
        a = list(make_loader(dataset,config,3,True))
        b = list(make_loader(dataset,config,3,True))
        self.assertEqual([batch["path"] for batch in a],[batch["path"] for batch in b])
        for x,y in zip(a,b):
            torch.testing.assert_close(x["image"],y["image"],rtol=0,atol=0)
        config["data"]["num_workers"] = 1
        worker_batches = list(make_loader(dataset,config,3,True))
        self.assertEqual([batch["path"] for batch in a],[batch["path"] for batch in worker_batches])
        for x,y in zip(a,worker_batches):
            torch.testing.assert_close(x["image"],y["image"],rtol=0,atol=0)

    def test_epoch_resume_equals_uninterrupted_and_skips_test_files(self) -> None:
        # Removing a test image must not affect fitting or validation.
        test_image = Path(self.config["data"]["genimage_root"])/self.manifest["splits"]["test"][0]["path"]
        payload = test_image.read_bytes()
        test_image.unlink()
        try:
            a_config = self.run_config("continuous")
            full = train_run(a_config,self.manifest,self.statistics,model_factory=TinyClassifier)
            b_config = self.run_config("restarted")
            first = train_run(b_config,self.manifest,self.statistics,stop_after_epoch=1,model_factory=TinyClassifier)
            checkpoint = Path(first["checkpoint_dir"])/"latest.pt"
            restarted = train_run(b_config,self.manifest,self.statistics,resume=checkpoint,model_factory=TinyClassifier)
        finally:
            test_image.write_bytes(payload)
        state_a = torch.load(Path(full["checkpoint_dir"])/"latest.pt",weights_only=False)
        state_b = torch.load(Path(restarted["checkpoint_dir"])/"latest.pt",weights_only=False)
        self.assertEqual(full["history"],restarted["history"])
        for name, value in state_a["model"].items():
            torch.testing.assert_close(value,state_b["model"][name],rtol=0,atol=0)
        self.assertEqual(state_a["scheduler"],state_b["scheduler"])
        self.assertEqual(state_a["next_epoch"],3)
        self.assertEqual(full["history"][0]["train"]["optimizer_steps"],2)  # final partial accumulation group
        self.assertTrue((Path(full["checkpoint_dir"])/"best.pt").exists())
        self.assertEqual(state_a["best_ap"],max(row["validation"]["ap"] for row in full["history"]))

    def test_resume_rejects_changed_settings(self) -> None:
        config = self.run_config("identity")
        first = train_run(config,self.manifest,self.statistics,stop_after_epoch=1,model_factory=TinyClassifier)
        changed = copy.deepcopy(config)
        changed["training"]["learning_rate"] *= 2
        with self.assertRaisesRegex(ValueError,"mismatch"):
            train_run(changed,self.manifest,self.statistics,resume=Path(first["checkpoint_dir"])/"latest.pt",model_factory=TinyClassifier)

    def test_early_stopping_and_fold_validation(self) -> None:
        config = self.run_config("early")
        config["training"].update(epochs=8,early_stopping_patience=1,learning_rate=0.,weight_decay=0.)
        result = train_run(config,self.manifest,self.statistics,model_factory=TinyClassifier)
        self.assertEqual(len(result["history"]),2)
        config["data"]["held_out_generator"] = "BigGAN"
        with self.assertRaisesRegex(ValueError,"fold"):
            train_run(config,self.manifest,self.statistics,model_factory=TinyClassifier)

    def test_two_epoch_warmup_and_cosine_learning_rates(self) -> None:
        config = self.run_config("schedule")
        config["training"].update(epochs=4,warmup_epochs=2)
        result = train_run(config,self.manifest,self.statistics,model_factory=TinyClassifier)
        self.assertEqual([row["learning_rate"] for row in result["history"]],[5e-5,1e-4,1e-4,5e-5])

    def test_accumulation_matches_sgd_with_short_final_group(self) -> None:
        x = torch.randn(6,3,1,1)
        y = torch.tensor([0,1,1,0,0,1])
        module = torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(3,2))
        reference = copy.deepcopy(module)
        loader = torch.utils.data.DataLoader([{"image":image,"label":label} for image,label in zip(x,y)],batch_size=2)
        optimizer = torch.optim.SGD(module.parameters(),lr=.1)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        train_epoch(module,loader,optimizer,scaler,torch.device("cpu"),"fp32",2)
        reference_optimizer = torch.optim.SGD(reference.parameters(),lr=.1)
        for sl in (slice(0,4),slice(4,6)):
            reference_optimizer.zero_grad()
            torch.nn.functional.cross_entropy(reference(x[sl]),y[sl]).backward()
            reference_optimizer.step()
        for actual, expected in zip(module.parameters(),reference.parameters()):
            torch.testing.assert_close(actual,expected)
