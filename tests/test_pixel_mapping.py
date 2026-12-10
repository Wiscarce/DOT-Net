import unittest

import numpy as np
import torch

from models.pixel_mapping import PixelMapping
from tests.helpers import configure_test_runtime


class TestPixelMapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_test_runtime()

    def test_all_integer_and_quarter_pixel_values_against_numpy(self) -> None:
        # LL/2 of uint8 pixels lies on this grid; LUTs for only 256 integers fail it.
        values = np.arange(1021, dtype=np.float64) / 4
        for dtype in (torch.float32, torch.float64):
            x = torch.from_numpy(values).to(dtype).view(1, 1, 1, -1).repeat(2, 3, 1, 1)
            actual = PixelMapping()(x)
            reference = values - 256 * np.round(values / 256, decimals=2)
            expected = torch.from_numpy(reference).to(dtype).view(1, 1, 1, -1).expand_as(actual)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertLessEqual(actual.abs().max().item(), 1.280001)

    def test_half_to_even_and_adjacent_float64_values(self) -> None:
        # 32/256=.125 -> .12 (even); 96/256=.375 -> .38 (even).
        centers = np.array([1.28, 3.84, 32., 96., 160., 224.], dtype=np.float64)
        values = np.concatenate([np.nextafter(centers, -np.inf), centers,
                                 np.nextafter(centers, np.inf)])
        x = torch.from_numpy(values).reshape(1, 1, 1, -1).expand(1, 3, 1, -1)
        reference = torch.from_numpy(values - 256 * np.round(values / 256, 2)).reshape(1, 1, 1, -1)
        torch.testing.assert_close(PixelMapping()(x), reference.expand_as(x), rtol=0, atol=0)
        y = PixelMapping()(torch.tensor([32., 96.], dtype=torch.float64).view(1, 1, 1, 2).expand(1, 3, 1, 2))
        torch.testing.assert_close(y[0, 0, 0], torch.tensor([1.28, -1.28], dtype=torch.float64))

    def test_fractional_values_preserve_negative_outputs_and_gradients(self) -> None:
        x = torch.tensor([0., .25, 1.5, 255.], dtype=torch.float64).reshape(1, 1, 1, 4)
        x = x.repeat(2, 3, 1, 1).requires_grad_()
        y = PixelMapping()(x)
        torch.testing.assert_close(y[0, 0, 0], torch.tensor([0., .25, -1.06, -1.], dtype=torch.float64))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_dtype_promotion_and_invalid_input(self) -> None:
        x = torch.full((2, 3, 2, 2), 255., dtype=torch.float16)
        torch.testing.assert_close(PixelMapping()(x), -torch.ones_like(x, dtype=torch.float32))
        with self.assertRaises(TypeError):
            PixelMapping()(x.to(torch.uint8))
        with self.assertRaises(ValueError):
            PixelMapping()(x[:, :1])

    def test_continuous_values_and_every_rounding_boundary(self) -> None:
        rng = np.random.default_rng(2026)
        for numpy_dtype, torch_dtype in ((np.float32, torch.float32), (np.float64, torch.float64)):
            boundaries = ((np.arange(100, dtype=np.float64) + .5) * 256 / 100).astype(numpy_dtype)
            values = np.concatenate((rng.uniform(0, 255, 100_000).astype(numpy_dtype),
                boundaries, np.nextafter(boundaries, -np.inf), np.nextafter(boundaries, np.inf)))
            x = torch.from_numpy(values).view(1, 1, 1, -1).expand(2, 3, 1, -1)
            v = values.astype(np.float64)
            expected = torch.from_numpy(v - 256 * np.round(v / 256, 2)).to(torch_dtype)
            torch.testing.assert_close(PixelMapping()(x), expected.view(1, 1, 1, -1).expand_as(x),
                                       rtol=0, atol=0)

    def test_mapping_is_mode_and_autocast_invariant(self) -> None:
        x = torch.arange(1021).float().view(1, 1, 1, -1).expand(2, 3, 1, -1) / 4
        mapping = PixelMapping()
        reference = mapping.eval()(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = mapping.train()(x)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
