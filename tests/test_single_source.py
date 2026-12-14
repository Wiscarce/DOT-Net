import copy
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from datasets.genimage import GenImageDataset
from datasets.manifest import (build_index, build_logo_manifest, build_single_source_manifest,
                               digest, validate_manifest)
from engine.evaluation import evaluate_checkpoint
from engine.statistics import fit_statistics
from engine.trainer import train_run
from models.config import load_config
from scripts.prepare_genimage import main as prepare_main
from scripts.synthetic_data import create_synthetic_genimage
from tests.helpers import configure_test_runtime
from tests.test_training import TinyClassifier


class TestSingleSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_test_runtime()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.work = Path(cls.temporary.name)
        cls.config = load_config()
        cls.root = cls.work / "GenImage"
        create_synthetic_genimage(cls.root)
        cls.index = build_index(cls.root)
        cls.manifest = build_single_source_manifest(cls.index, evaluation_generators=cls.config["data"]["evaluation_generators"])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_source_only_fitting_and_eight_official_tests(self):
        self.assertEqual({k: len(v) for k, v in self.manifest["splits"].items()}, {"train": 6, "validation": 2})
        self.assertEqual(set(self.manifest["tests"]), set(self.index["generators"]))
        for rows in self.manifest["splits"].values():
            self.assertTrue(all(r["generator"] == "SD1.4" and r["official_split"] == "train" for r in rows))
        for generator, rows in self.manifest["tests"].items():
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["generator"] == generator and r["official_split"] == "val" for r in rows))
        self.assertEqual(self.manifest, build_single_source_manifest(self.index))

    def test_all_tests_block_source_candidates_and_tests_can_share_groups(self):
        index = copy.deepcopy(self.index)
        source = [r for r in index["records"] if r["generator"] == "SD1.4"
                  and r["official_split"] == "train" and r["label"] == 0]
        adm = next(r for r in index["records"] if r["generator"] == "ADM"
                   and r["official_split"] == "val" and r["label"] == 0)
        # One exact and one conservatively grouped source candidate conflict with ADM.
        source[0].update(group=adm["group"], pixels_sha256=adm["pixels_sha256"])
        source[1].update(group=adm["group"])
        biggan = next(r for r in index["records"] if r["generator"] == "BigGAN"
                      and r["official_split"] == "val" and r["label"] == 0)
        biggan.update(group=adm["group"], pixels_sha256=adm["pixels_sha256"])
        index["fingerprint"] = digest({k: v for k, v in index.items() if k != "fingerprint"})
        before = copy.deepcopy(index)
        manifest = build_single_source_manifest(index)
        self.assertEqual(index, before)
        audit = manifest["test_overlap_audit"]
        self.assertEqual((audit["excluded_records"], audit["exact_pixels"], audit["group_only"]), (2, 1, 1))
        excluded = {r["path"] for r in audit["excluded"]}
        self.assertTrue(all(r["path"] not in excluded for rows in manifest["splits"].values() for r in rows))
        self.assertEqual(sum(len(rows) for rows in manifest["tests"].values()), 32)
        validate_manifest(manifest)

    def test_leakage_wrong_source_and_wrong_test_labels_are_rejected(self):
        for kind in ("leak", "source", "test"):
            damaged = copy.deepcopy(self.manifest)
            if kind == "leak":
                damaged["tests"]["ADM"][0]["group"] = damaged["splits"]["train"][0]["group"]
            elif kind == "source":
                damaged["splits"]["train"][0]["generators"] = ["ADM"]
            else:
                damaged["tests"]["ADM"][0]["official_split"] = "train"
            damaged["fingerprint"] = digest({k: v for k, v in damaged.items() if k != "fingerprint"})
            with self.assertRaises(ValueError):
                validate_manifest(damaged)

    def test_cli_reuses_original_index_without_image_reads(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            config = copy.deepcopy(self.config)
            config["data"].update(genimage_root=str(self.root), zero_byte_exclusions_file=None,
                                  index_path=str(folder / "index.json"), manifest_path=str(folder / "main.json"))
            settings = folder / "settings.yaml"
            settings.write_text(yaml.safe_dump(config), encoding="utf-8")
            index_path = Path(config["data"]["index_path"])
            index_path.write_text(json.dumps(self.index), encoding="utf-8")
            before = index_path.read_bytes()
            with patch("sys.argv", ["prepare_genimage", "--config", str(settings)]):
                with patch("scripts.prepare_genimage.build_index") as scan, patch("PIL.Image.open") as decode:
                    with contextlib.redirect_stdout(io.StringIO()):
                        prepare_main()
                    scan.assert_not_called()
                    decode.assert_not_called()
            self.assertEqual(index_path.read_bytes(), before)
            manifest = json.loads(Path(config["data"]["manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["fingerprint"], self.manifest["fingerprint"])
            index_path.unlink()
            with patch("sys.argv", ["prepare_genimage", "--config", str(settings)]), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    prepare_main()

    def test_train_resume_never_reads_tests_then_evaluation_reports_macro(self):
        config = copy.deepcopy(self.config)
        config["data"].update(genimage_root=str(self.root), zero_byte_exclusions_file=None)
        config["training"].update(epochs=2, warmup_epochs=0, batch_size=2, evaluation_batch_size=4,
                                  mixed_precision="fp32", samples_per_epoch=4)
        with tempfile.TemporaryDirectory() as work:
            config["paths"].update(checkpoint_dir=str(Path(work) / "checkpoints"), log_dir=str(Path(work) / "logs"))
            dataset = GenImageDataset(self.root, self.manifest, "train", config["data"]["preprocessing"])
            stats = fit_statistics(dataset, 2)
            self.assertEqual(stats["sample_count"], 6)
            first = self.root / self.manifest["tests"]["ADM"][0]["path"]
            payload = first.read_bytes()
            first.unlink()
            try:
                result = train_run(config, self.manifest, stats, model_factory=TinyClassifier, stop_after_epoch=1)
                checkpoint = Path(result["checkpoint_dir"]) / "latest.pt"
                resumed = train_run(config, self.manifest, stats, model_factory=TinyClassifier, resume=checkpoint)
                self.assertEqual(len(resumed["history"]), 2)
                with self.assertRaises(ValueError):
                    evaluate_checkpoint(config, self.manifest, checkpoint, model_factory=TinyClassifier)
            finally:
                first.write_bytes(payload)
            report = evaluate_checkpoint(config, self.manifest, Path(result["checkpoint_dir"]) / "best.pt",
                                         model_factory=TinyClassifier)
            self.assertEqual(len(report["by_generator"]), 8)
            self.assertEqual(report["seen_generators"], ["SD1.4"])
            self.assertEqual(len(report["unseen_generators"]), 7)
            for key in ("acc", "ap", "auc"):
                expected = sum(report["by_generator"][g][key] for g in report["unseen_generators"]) / 7
                self.assertAlmostEqual(report["macro_unseen"][key], expected)
            changed = build_logo_manifest(self.index, "ADM")
            with self.assertRaises(ValueError):
                evaluate_checkpoint(config, changed, checkpoint, model_factory=TinyClassifier)
            altered = copy.deepcopy(config)
            altered["data"]["training_generator"] = "ADM"
            with self.assertRaisesRegex(ValueError, "protocol"):
                train_run(altered, self.manifest, stats, model_factory=TinyClassifier)


if __name__ == "__main__":
    unittest.main()
