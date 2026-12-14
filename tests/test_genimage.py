import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from PIL import Image

from datasets.genimage import GenImageDataset, ImageTransform, balanced_weights
from datasets.manifest import build_index, build_logo_manifest, digest, phash64, resolve_image, validate_manifest
from scripts.prepare_genimage import main as prepare_main
from tests.data_fixture import fixture
from tests.helpers import configure_test_runtime


class TestGenImage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_test_runtime()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.config, cls.index, cls.manifest = fixture(Path(cls.temporary.name))
        cls.root = Path(cls.config["data"]["genimage_root"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_all_eight_generators_labels_and_group_disjoint_logo(self) -> None:
        self.assertEqual(len(self.index["generators"]), 8)
        self.assertEqual(len(self.index["records"]), 96)
        self.assertEqual({k: len(v) for k, v in self.manifest["splits"].items()},
                         {"train": 42, "validation": 14, "test": 4})
        groups = [{r["group"] for r in self.manifest["splits"][name]} for name in ("train", "validation", "test")]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        for name, rows in self.manifest["splits"].items():
            self.assertEqual({r["label"] for r in rows}, {0, 1})
            self.assertTrue(all((r["generator"] == "ADM") == (name == "test") for r in rows))

    def test_split_is_reproducible_and_rejects_leakage(self) -> None:
        self.assertEqual(build_logo_manifest(self.index, "ADM", .1, 42), self.manifest)
        damaged = copy.deepcopy(self.index)
        candidate = next(r for r in damaged["records"] if r["generator"] == "BigGAN" and r["official_split"] == "train")
        held = next(r for r in damaged["records"] if r["generator"] == "ADM" and r["official_split"] == "val")
        held["group"] = candidate["group"]
        damaged["fingerprint"] = digest({k: v for k, v in damaged.items() if k != "fingerprint"})
        with self.assertRaisesRegex(ValueError, "Official train/test group conflict"):
            build_logo_manifest(damaged, "ADM")
        invalid = copy.deepcopy(self.manifest)
        invalid["splits"]["validation"][0] = dict(invalid["splits"]["train"][0])
        invalid["fingerprint"] = digest({k: v for k, v in invalid.items() if k != "fingerprint"})
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_manifest(invalid)

    def test_exact_real_dedup_keeps_generator_membership(self) -> None:
        index = copy.deepcopy(self.index)
        source = next(r for r in index["records"] if r["generator"] == "BigGAN" and r["label"] == 0 and r["official_split"] == "train")
        duplicate = dict(source, path=source["path"].replace("sample_0", "duplicate_0"))
        index["records"].append(duplicate)
        index["fingerprint"] = digest({k: v for k, v in index.items() if k != "fingerprint"})
        manifest = build_logo_manifest(index, "ADM")
        self.assertEqual(manifest["removed_exact_training_duplicates"], 1)
        self.assertEqual(len(manifest["splits"]["train"]) + len(manifest["splits"]["validation"]), 56)
        original = [r for rows in manifest["splits"].values() for r in rows if r["pixels_sha256"] == source["pixels_sha256"]][0]
        self.assertEqual(len(original["aliases"]), 2)

    def test_reviewed_overlap_preserves_test_and_filters_before_dedup(self) -> None:
        index = copy.deepcopy(self.index)
        test = next(r for r in index["records"] if r["generator"] == "ADM"
                    and r["official_split"] == "val" and r["label"] == 0)
        exact, near = [r for r in index["records"] if r["generator"] == "BigGAN"
                       and r["official_split"] == "train" and r["label"] == 0][:2]
        exact.update(group=test["group"], pixels_sha256=test["pixels_sha256"])
        near.update(group=test["group"])
        alias = dict(exact, path=exact["path"].replace("sample_0", "copy_0"))
        index["records"].append(alias)
        index["fingerprint"] = digest({k: v for k, v in index.items() if k != "fingerprint"})
        original = copy.deepcopy(index)
        with self.assertRaisesRegex(ValueError, "Official train/test group conflict"):
            build_logo_manifest(index, "ADM")
        manifest = build_logo_manifest(index, "ADM", exclude_overlap_from_seen=True)
        self.assertEqual(index, original)
        self.assertEqual(manifest["index_fingerprint"], original["fingerprint"])
        self.assertEqual(manifest["splits"]["test"], self.manifest["splits"]["test"])
        audit = manifest["test_overlap_audit"]
        self.assertEqual((audit["overlap_groups"], audit["exact_pixels"], audit["group_only"]), (1, 2, 1))
        self.assertEqual((audit["candidate_records"], audit["remaining_before_dedup"]), (57, 54))
        self.assertEqual(manifest["removed_exact_training_duplicates"], 0)
        self.assertEqual({r["path"]: r["reason"] for r in audit["excluded"]},
                         {exact["path"]: "exact_pixels", alias["path"]: "exact_pixels", near["path"]: "group_only"})
        remaining = [r for name in ("train", "validation") for r in manifest["splits"][name]]
        self.assertEqual(len(remaining), 54)
        self.assertNotIn(test["group"], {r["group"] for r in remaining})
        self.assertEqual(manifest, build_logo_manifest(index, "ADM", exclude_overlap_from_seen=True))

    def test_overlap_cli_only_reuses_a_verified_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config = copy.deepcopy(self.config)
            path, output = folder / "index.json", folder / "ADM.json"
            config["data"].update(index_path=str(path), manifest_path=str(output), zero_byte_exclusions_file=None, require_existing_index=False)
            settings = folder / "config.yaml"
            settings.write_text(yaml.safe_dump(config), encoding="utf-8")
            args = ["prepare_genimage", "--config", str(settings), "--exclude-overlap-from-seen"]
            with patch("sys.argv", args), patch("scripts.prepare_genimage.build_index") as scan:
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    prepare_main()
                broken = dict(self.index, fingerprint="invalid")
                path.write_text(json.dumps(broken), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Index fingerprint mismatch"):
                    prepare_main()
                self.assertFalse(output.exists())
                source = json.dumps(self.index)
                path.write_text(source, encoding="utf-8")
                prepare_main()
                scan.assert_not_called()
            self.assertEqual(path.read_text(encoding="utf-8"), source)
            manifest = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(manifest["splits"], self.manifest["splits"])
            self.assertEqual(manifest["test_overlap_audit"]["excluded_records"], 0)

    def test_balancing_weights_account_for_shared_real_images(self) -> None:
        rows = [{"label": 0, "generators": ["a", "b"]},
                {"label": 1, "generators": ["a"]},
                {"label": 1, "generators": ["b"]},
                {"label": 1, "generators": ["b"]}]
        torch.testing.assert_close(balanced_weights(rows, ["a", "b"]),
                                   torch.tensor([.5, .25, .125, .125], dtype=torch.float64))
        weights = balanced_weights(self.manifest["splits"]["train"], self.manifest["seen_generators"])
        self.assertAlmostEqual(weights.sum().item(), 1)
        for label in (0, 1):
            self.assertAlmostEqual(sum(float(w) for w, r in zip(weights, self.manifest["splits"]["train"]) if r["label"] == label), .5)

    def test_resize_crop_range_rgb_and_stateless_flip(self) -> None:
        settings = dict(self.config["data"]["preprocessing"], horizontal_flip_probability=1.)
        array = np.zeros((256, 300, 3), dtype=np.uint8)
        array[:, :, 0] = np.arange(300, dtype=np.uint16)[None, :] % 256
        image = Image.fromarray(array)
        evaluation = ImageTransform(settings)
        training = ImageTransform(settings, True, 42)
        expected = torch.from_numpy(array[:, 22:278].astype(np.float32).transpose(2, 0, 1).copy())
        torch.testing.assert_close(evaluation(image, "a"), expected, rtol=0, atol=0)
        torch.testing.assert_close(training(image, "a"), expected.flip(-1), rtol=0, atol=0)
        self.assertEqual(expected.shape, (3, 256, 256))
        self.assertGreater(expected.max().item(), 1)
        grayscale = Image.new("L", (512, 256), color=255)
        torch.testing.assert_close(evaluation(grayscale, "b"), torch.full((3, 256, 256), 255.))

    def test_dataset_rejects_changed_images_and_paths(self) -> None:
        dataset = GenImageDataset(self.root, self.manifest, "train", self.config["data"]["preprocessing"])
        row = dataset.records[0]
        path = resolve_image(self.root, row["path"])
        original = path.read_bytes()
        try:
            Image.new("RGB", (256, 256)).save(path)
            with self.assertRaisesRegex(ValueError, "content changed"):
                dataset[0]
        finally:
            path.write_bytes(original)
        for relative in ("../escape.png", "/absolute.png", "C:/image.png", "a\\b.png"):
            with self.assertRaises(ValueError):
                resolve_image(self.root, relative)
        with self.assertRaises(ValueError):
            GenImageDataset(self.root, self.manifest, "test", self.config["data"]["preprocessing"], training=True)

    def test_perceptual_hash_captures_near_duplicates_and_sources(self) -> None:
        row = next(r for r in self.index["records"] if r["label"] == 0)
        with Image.open(self.root / row["path"]) as image:
            reference = phash64(image.convert("RGB"))
            self.assertEqual(reference, int(row["phash"], 16))
            resized = image.resize((image.width // 2, image.height // 2)).resize(image.size)
            self.assertLessEqual((reference ^ phash64(resized)).bit_count(), 8)

    def test_raw_file_duplicates_and_label_conflicts_are_detected(self) -> None:
        source = next(r for r in self.index["records"] if r["generator"] == "BigGAN" and r["official_split"] == "train" and r["label"] == 0)
        target = next(r for r in self.index["records"] if r["generator"] == "ADM" and r["official_split"] == "val" and r["label"] == 0)
        path = self.root / target["path"]
        original = path.read_bytes()
        try:
            path.write_bytes((self.root / source["path"]).read_bytes())
            index = build_index(self.root)
            with self.assertRaisesRegex(ValueError, "Official train/test group conflict"):
                build_logo_manifest(index, "ADM")
        finally:
            path.write_bytes(original)
        target = next(r for r in self.index["records"] if r["generator"] == "BigGAN" and r["official_split"] == "train" and r["label"] == 1)
        path = self.root / target["path"]
        original = path.read_bytes()
        try:
            path.write_bytes((self.root / source["path"]).read_bytes())
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                build_index(self.root)
        finally:
            path.write_bytes(original)

    def test_source_metadata_prevents_cross_split_leakage(self) -> None:
        source = next(r for r in self.index["records"] if r["generator"] == "BigGAN" and r["official_split"] == "train")
        held = next(r for r in self.index["records"] if r["generator"] == "ADM" and r["official_split"] == "val")
        sources = {source["path"]: "same-prompt-or-original", held["path"]: "same-prompt-or-original"}
        index = build_index(self.root, source_groups=sources)
        with self.assertRaisesRegex(ValueError, "Official train/test group conflict"):
            build_logo_manifest(index, "ADM")
