import unittest

import torch
from torch.nn import functional as F

from models.wavelet import HaarDWT
from tests.helpers import configure_test_runtime


class TestHaarDWT(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_test_runtime()

    def test_shapes_rgb_and_no_parameters(self) -> None:
        dwt = HaarDWT()
        self.assertEqual(sum(p.numel() for p in dwt.parameters()), 0)
        for batch in (1, 2, 3):
            with self.subTest(batch=batch):
                bands = dwt(torch.rand(batch, 3, 256, 256) * 255)
                self.assertEqual(len(bands), 4)
                self.assertTrue(all(b.shape == (batch, 3, 128, 128) for b in bands))

    def test_direction_signs_on_known_patterns(self) -> None:
        # Independent constant, vertical edge, horizontal edge, diagonal fixtures.
        cases = [([[1., 1.], [1., 1.]], [2., 0., 0., 0.]),
                 ([[1., -1.], [1., -1.]], [0., 2., 0., 0.]),
                 ([[1., 1.], [-1., -1.]], [0., 0., 2., 0.]),
                 ([[1., -1.], [-1., 1.]], [0., 0., 0., 2.]),
                 ([[1., 2.], [3., 4.]], [5., -1., -2., 0.])]
        for pixels, expected in cases:
            x = torch.tensor(pixels).reshape(1, 1, 2, 2).repeat(1, 3, 1, 1)
            for actual, scalar in zip(HaarDWT()(x), expected):
                torch.testing.assert_close(actual, torch.full_like(actual, scalar))

    def test_reconstruction_energy_and_rgb_independence(self) -> None:
        x = torch.randn(2, 3, 14, 18, dtype=torch.float64, requires_grad=True)
        ll, lh, hl, hh = HaarDWT()(x)
        reconstructed = torch.empty_like(x)
        reconstructed[..., 0::2, 0::2] = (ll + lh + hl + hh) / 2
        reconstructed[..., 0::2, 1::2] = (ll - lh + hl - hh) / 2
        reconstructed[..., 1::2, 0::2] = (ll + lh - hl - hh) / 2
        reconstructed[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2
        torch.testing.assert_close(reconstructed, x)
        energy = sum(b.square().sum() for b in (ll, lh, hl, hh))
        torch.testing.assert_close(energy, x.square().sum())
        torch.testing.assert_close(ll / 2, F.avg_pool2d(x, 2))
        energy.backward()
        torch.testing.assert_close(x.grad, 2 * x.detach())
        only_red = torch.zeros(1, 3, 8, 8)
        only_red[:, 0] = 255
        for band in HaarDWT()(only_red):
            self.assertEqual(torch.count_nonzero(band[:, 1:]).item(), 0)

    def test_boundary_dtype_and_invalid_inputs(self) -> None:
        for shape in ((1, 3, 255, 256), (1, 3, 256, 255), (1, 1, 4, 4), (0, 3, 4, 4)):
            with self.assertRaises(ValueError):
                HaarDWT()(torch.zeros(shape))
        with self.assertRaises(TypeError):
            HaarDWT()(torch.zeros(1, 3, 4, 4, dtype=torch.uint8))
        self.assertEqual(HaarDWT()(torch.full((1, 3, 2, 2), 255., dtype=torch.float16)).ll.dtype,
                         torch.float32)
