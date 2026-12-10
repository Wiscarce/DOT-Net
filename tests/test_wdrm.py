import unittest

import torch
from torch.nn import functional as F

from models.wdrm import IDCR, WDRM, MaskedDepthwiseConv2d, SharedBandEmbedding
from tests.helpers import assert_finite, assert_gradients, configure_test_runtime


class TestWDRM(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_test_runtime()

    def test_shape_intermediates_and_shared_instance(self) -> None:
        model = WDRM()
        calls = []
        hook = model.embedding.conv.register_forward_hook(lambda module, args, out: calls.append(id(module)))
        try:
            result = model(*(torch.randn(2, 3, 128, 128) for _ in range(3)), return_intermediates=True)
        finally:
            hook.remove()
        self.assertEqual(result["output"].shape, (2, 32, 128, 128))
        self.assertEqual(result["correlations"].shape, (2, 3, 128, 128))
        self.assertEqual(calls, [id(model.embedding.conv)] * 3)
        self.assertEqual(len({id(layer.predictor.weight) for layer in model.incr.values()}), 3)
        for name in ("lh", "hl", "hh"):
            self.assertEqual(result[f"context_{name}"].shape, (2, 6, 128, 128))
            self.assertEqual(result[f"embedding_{name}"].shape, (2, 16, 128, 128))
        assert_finite(self, result)
        self.assertLessEqual(result["correlations"].abs().max().item(), 1)
        self.assertNotIn(torch.nn.ReLU, [type(m) for m in model.embedding.modules()])

    def test_predictor_initialization_and_reflection_boundary(self) -> None:
        model = WDRM()
        x = torch.arange(3 * 6 * 8, dtype=torch.float32).view(1, 3, 6, 8)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        # Independent shifted-neighbor oracle, including edge/corner pixels.
        expected = sum(padded[..., dy:dy + 6, dx:dx + 8]
                       for dy in range(3) for dx in range(3) if (dy, dx) != (1, 1)) / 8
        for incr in model.incr.values():
            predictor = incr.predictor
            self.assertIsNone(predictor.bias)
            self.assertEqual(predictor.groups, 3)
            self.assertEqual(predictor.weight[:, :, 1, 1].count_nonzero().item(), 0)
            neighbors = predictor.weight[predictor.mask.bool()]
            torch.testing.assert_close(neighbors, torch.full_like(neighbors, 1 / 8))
            torch.testing.assert_close(predictor(x), expected)
            torch.testing.assert_close(incr(torch.ones_like(x))[:, 3:], torch.zeros_like(x))

    def test_mask_survives_optimizer_and_raw_center_perturbation(self) -> None:
        model = WDRM()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        bands = tuple(torch.randn(2, 3, 16, 16, requires_grad=True) for _ in range(3))
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            model(*bands).square().mean().backward()
            assert_gradients(self, model)
            for incr in model.incr.values():
                self.assertEqual(incr.predictor.weight.grad[:, :, 1, 1].count_nonzero().item(), 0)
            optimizer.step()
        for incr in model.incr.values():
            predictor = incr.predictor
            self.assertFalse(predictor.mask.requires_grad)
            self.assertEqual(predictor.mask[:, :, 1, 1].count_nonzero().item(), 0)
            self.assertEqual(predictor.weight[:, :, 1, 1].count_nonzero().item(), 0)
            before = predictor(bands[0]).detach()
            with torch.no_grad():
                predictor.weight[:, :, 1, 1] = 999
            torch.testing.assert_close(predictor(bands[0]), before)
            self.assertEqual(predictor.effective_weight[:, :, 1, 1].count_nonzero().item(), 0)
        for band in bands:
            assert_finite(self, band.grad)
            self.assertGreater(band.grad.abs().sum().item(), 0)

    def test_idcr_signed_zero_and_epsilon_convention(self) -> None:
        x = torch.tensor([1., 0.] + [0.] * 14, dtype=torch.float64).view(1, 16, 1, 1)
        orthogonal = torch.roll(x, 1, dims=1)
        actual = IDCR()((x, -x, orthogonal))
        expected = torch.tensor([-1 / (1 + 1e-6) ** 2, 0., 0.], dtype=torch.float64).view(1, 3, 1, 1)
        torch.testing.assert_close(actual, expected)
        tiny = x * 1e-7
        same = IDCR()((tiny, tiny, tiny))
        torch.testing.assert_close(same, torch.full_like(same, (1e-7 / 1.1e-6) ** 2))
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            zero = torch.zeros(2, 16, 4, 4, dtype=dtype)
            result = IDCR()((zero, zero, zero))
            assert_finite(self, result)
            self.assertEqual(result.count_nonzero().item(), 0)

    def test_full_resolution_backward_all_trainable_tensors(self) -> None:
        model = WDRM()
        bands = tuple(torch.randn(2, 3, 128, 128) for _ in range(3))
        model(*bands).square().mean().backward()
        assert_gradients(self, model)

    def test_identical_large_vectors_obey_strict_cosine_bounds(self) -> None:
        x = (torch.randn(2, 16, 128, 128) * 255).requires_grad_()
        result = IDCR()((x, x, -x))
        self.assertLessEqual(result.max().item(), 1)
        self.assertGreaterEqual(result.min().item(), -1)
        torch.testing.assert_close(result[:, 0], torch.ones_like(result[:, 0]), atol=1e-6, rtol=0)
        torch.testing.assert_close(result[:, 1:], -torch.ones_like(result[:, 1:]), atol=1e-6, rtol=0)
        result.sum().backward()
        assert_finite(self, x.grad)

    def test_batch_sizes_and_invalid_shapes(self) -> None:
        model = WDRM()
        for batch in (1, 3):
            result = model(*(torch.randn(batch, 3, 128, 128) for _ in range(3)))
            self.assertEqual(result.shape, (batch, 32, 128, 128))
            assert_finite(self, result)
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 3, 8, 8), torch.zeros(1, 3, 7, 8), torch.zeros(1, 3, 8, 8))

    def test_shared_embedding_accumulates_three_branch_gradients(self) -> None:
        module = SharedBandEmbedding().double()
        inputs = tuple(torch.randn(2, 6, 5, 7, dtype=torch.float64, requires_grad=True)
                       for _ in range(3))
        outputs = module(inputs)
        sum((i + 1) * out.square().sum() for i, out in enumerate(outputs)).backward()
        weight_grads, bias_grads = [], []
        for i, x in enumerate(inputs):
            weight = module.conv.weight.detach().clone().requires_grad_()
            bias = module.conv.bias.detach().clone().requires_grad_()
            reference = F.conv2d(x.detach(), weight, bias)
            grad = torch.autograd.grad((i + 1) * reference.square().sum(), (weight, bias))
            weight_grads.append(grad[0])
            bias_grads.append(grad[1])
            assert_finite(self, x.grad)
            self.assertGreater(x.grad.abs().sum().item(), 0)
        torch.testing.assert_close(module.conv.weight.grad, sum(weight_grads))
        torch.testing.assert_close(module.conv.bias.grad, sum(bias_grads))

    def test_checkpoint_cannot_replace_the_fixed_mask(self) -> None:
        module = MaskedDepthwiseConv2d()
        for position, bad_value in (((1, 1), 1.), ((0, 0), 0.)):
            state = {key: value.clone() for key, value in module.state_dict().items()}
            state["mask"][:, :, position[0], position[1]] = bad_value
            with self.assertRaisesRegex(RuntimeError, "fixed.*mask"):
                module.load_state_dict(state)
        # Valid restoration preserves masking even for arbitrary raw centers.
        state = {key: value.clone() for key, value in module.state_dict().items()}
        state["weight"][:, :, 1, 1] = 999
        restored = MaskedDepthwiseConv2d()
        restored.load_state_dict(state)
        self.assertEqual(restored.effective_weight[:, :, 1, 1].count_nonzero().item(), 0)
        x = torch.randn(2, 3, 8, 8)
        restored(x).square().mean().backward()
        self.assertEqual(restored.weight.grad[:, :, 1, 1].count_nonzero().item(), 0)

    def test_wdrm_train_eval_and_cpu_bfloat16(self) -> None:
        model = WDRM()
        bands = tuple(torch.randn(2, 3, 8, 8) for _ in range(3))
        reference = model.eval()(*bands)
        torch.testing.assert_close(model.train()(*bands), reference, rtol=0, atol=0)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mixed = model(*bands, return_intermediates=True)
            loss = mixed["output"].float().square().mean()
        assert_finite(self, mixed)
        self.assertEqual(mixed["correlations"].dtype, torch.float32)
        self.assertLessEqual(mixed["correlations"].abs().max().item(), 1)
        loss.backward()
        assert_gradients(self, model)

    def test_idcr_rejects_nonfinite_epsilon(self) -> None:
        for eps in (float("nan"), float("inf"), 0., -1., 1e-100):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                IDCR(eps)
