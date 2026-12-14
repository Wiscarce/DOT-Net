import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from PIL import Image

from datasets.manifest import build_index, build_logo_manifest, digest, validate_zero_byte_exclusions
from models.config import load_config
from scripts.prepare_genimage import main as prepare_main
from scripts.synthetic_data import create_synthetic_genimage


class TestZeroByteExclusions(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        self.root = self.work / "GenImage"
        create_synthetic_genimage(self.root)
        self.relative = "BigGAN/imagenet_ai_0419_biggan/train/ai/empty.png"
        self.path = self.root / self.relative
        self.path.touch()
        self.exclusions = {self.relative: "zero-byte file and archive entry verified in test fixture"}

    def test_only_listed_empty_image_is_excluded_and_audited(self) -> None:
        index = build_index(self.root, zero_byte_exclusions=self.exclusions)
        self.assertEqual(len(index["records"]), 96)
        self.assertTrue(self.path.is_file())
        self.assertEqual(self.path.stat().st_size, 0)
        self.assertEqual(index["grouping"]["zero_byte_exclusions_sha256"], digest(self.exclusions))
        excluded = index["excluded_images"]
        self.assertEqual(excluded, [{"path": self.relative, "generator": "BigGAN", "label": 1,
                                     "official_split": "train", "size_bytes": 0,
                                     "reason": self.exclusions[self.relative]}])
        manifest = build_logo_manifest(index, "ADM")
        self.assertEqual(manifest["excluded_images"], excluded)
        self.assertNotIn(self.relative, [r["path"] for rows in manifest["splits"].values() for r in rows])

    def test_unlisted_empty_image_still_stops_indexing(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unreadable image"):
            build_index(self.root)

    def test_nonempty_corrupt_image_still_stops_indexing(self) -> None:
        other = self.path.with_name("corrupt.png")
        other.write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "Unreadable image"):
            build_index(self.root, zero_byte_exclusions=self.exclusions)

    def test_restored_missing_or_unsafe_exclusion_is_rejected(self) -> None:
        Image.new("RGB", (16, 16)).save(self.path)
        with self.assertRaisesRegex(ValueError, "no longer zero bytes"):
            build_index(self.root, zero_byte_exclusions=self.exclusions)
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            validate_zero_byte_exclusions(self.root, ["BigGAN"], self.exclusions)
        with self.assertRaises(ValueError):
            validate_zero_byte_exclusions(self.root, ["BigGAN"], {"../escape.png": "invalid"})

    def test_excluding_entire_category_is_rejected(self) -> None:
        exclusions = dict(self.exclusions)
        for path in self.path.parent.glob("sample_*.png"):
            path.write_bytes(b"")
            exclusions[path.relative_to(self.root).as_posix()] = "fixture zero bytes"
        with self.assertRaisesRegex(ValueError, "No usable images after zero-byte exclusions"):
            build_index(self.root, zero_byte_exclusions=exclusions)

    def test_cli_cache_rejects_changed_policy_and_restored_file(self) -> None:
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "logo.yaml")
        exclusions_path = self.work / "exclusions.json"
        exclusions_path.write_text(json.dumps(self.exclusions), encoding="utf-8")
        config["data"].update(genimage_root=str(self.root),
                              index_path=str(self.work / "index.json"),
                              manifest_path=str(self.work / "ADM.json"),
                              zero_byte_exclusions_file=str(exclusions_path), require_existing_index=False)
        config_path = self.work / "config.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

        def prepare(*arguments):
            output = io.StringIO()
            with patch.object(sys, "argv", ["prepare_genimage", "--config", str(config_path), *arguments]):
                with contextlib.redirect_stdout(output):
                    prepare_main()
            return output.getvalue()

        self.assertIn('"excluded_zero_byte_images": 1', prepare())
        cached = (self.work / "index.json").read_bytes()
        self.assertIn('"excluded_zero_byte_images": 1', prepare())
        changed = {self.relative: "reviewed new reason"}
        exclusions_path.write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Zero-byte exclusions changed"):
            prepare()
        self.assertEqual((self.work / "index.json").read_bytes(), cached)
        prepare("--reindex")
        self.assertNotEqual((self.work / "index.json").read_bytes(), cached)
        Image.new("RGB", (16, 16)).save(self.path)
        with self.assertRaisesRegex(ValueError, "no longer zero bytes"):
            prepare()
