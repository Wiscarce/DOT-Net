import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from datasets.genimage import GenImageDataset
from datasets.manifest import digest
from engine.statistics import ChannelMoments, config_with_statistics, fit_statistics
from tests.data_fixture import fixture, statistics_for
from tests.helpers import configure_test_runtime


class TestStatistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_test_runtime()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.config, _, cls.manifest = fixture(Path(cls.temporary.name))
        cls.statistics = statistics_for(cls.config, cls.manifest)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def dataset(self, split="train", training=False):
        return GenImageDataset(Path(self.config["data"]["genimage_root"]), self.manifest, split,
                               self.config["data"]["preprocessing"], training)

    def test_streaming_moments_match_numpy_population_variance(self) -> None:
        values = torch.randn(5, 3, 7, 9, dtype=torch.float64) + 1e6
        moments = ChannelMoments()
        moments.update(values[:2])
        moments.update(values[2:])
        mean, std = moments.result()
        np.testing.assert_allclose(mean, values.numpy().mean((0, 2, 3)), atol=1e-8, rtol=0)
        np.testing.assert_allclose(std, values.numpy().std((0, 2, 3)), atol=1e-8, rtol=0)

    def test_statistics_match_direct_numpy_haar_mapping_reference(self) -> None:
        low_sum, low_square, high_sum, high_square, count = np.zeros(3), np.zeros(3), np.zeros(9), np.zeros(9), 0
        for item in self.dataset():
            x = item["image"].numpy()
            a,b,c,d = x[:,::2,::2], x[:,::2,1::2], x[:,1::2,::2], x[:,1::2,1::2]
            ll = (a+b+c+d)/2
            v = (ll/2).astype(np.float64)
            low = (v-256*np.round(v/256,2)).astype(np.float32).astype(np.float64)
            high = np.concatenate(((a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2)).astype(np.float64)
            low_sum += low.sum((1,2)); low_square += (low**2).sum((1,2))
            high_sum += high.sum((1,2)); high_square += (high**2).sum((1,2))
            count += low.shape[1]*low.shape[2]
        for key, sums, squares in (("low",low_sum,low_square),("high",high_sum,high_square)):
            expected_mean = sums/count
            expected_std = np.sqrt(squares/count-expected_mean**2)
            np.testing.assert_allclose(self.statistics[key+"_mean"], expected_mean, atol=1e-10, rtol=0)
            np.testing.assert_allclose(self.statistics[key+"_std"], expected_std, atol=1e-9, rtol=0)
        self.assertEqual(self.statistics["sample_count"], 42)
        self.assertEqual(self.statistics["pixels_per_channel"], 42*128*128)

    def test_only_unaugmented_training_split_is_accepted(self) -> None:
        for split, training in (("validation",False),("test",False),("train",True)):
            with self.assertRaisesRegex(ValueError, "unaugmented training"):
                fit_statistics(self.dataset(split, training))

    def test_statistics_binding_and_enabling_normalization(self) -> None:
        resolved = config_with_statistics(self.config, self.manifest, self.statistics)
        self.assertTrue(resolved["normalization"]["enabled"])
        self.assertFalse(self.config["normalization"]["enabled"])
        changed = copy.deepcopy(self.config)
        changed["data"]["preprocessing"]["interpolation"] = "bilinear"
        with self.assertRaisesRegex(ValueError, "match"):
            config_with_statistics(changed, self.manifest, self.statistics)
        wrong = copy.deepcopy(self.statistics)
        wrong["fit_split"] = "test"
        wrong["fingerprint"] = digest({k:v for k,v in wrong.items() if k != "fingerprint"})
        with self.assertRaisesRegex(ValueError, "match"):
            config_with_statistics(self.config, self.manifest, wrong)
        for field, bad_value in (("high_order", list(reversed(self.statistics["high_order"]))),
                                 ("pixels_per_channel", 1), ("population_variance", False)):
            wrong = copy.deepcopy(self.statistics)
            wrong[field] = bad_value
            wrong["fingerprint"] = digest({k:v for k,v in wrong.items() if k != "fingerprint"})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "match"):
                config_with_statistics(self.config, self.manifest, wrong)
