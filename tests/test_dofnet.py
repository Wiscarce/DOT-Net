import copy
import io
import unittest

import torch
from torch.nn import functional as F

from models.backbone import BasicBlock, ResNet18Encoder
from models.config import load_config
from models.dofnet import ChannelStandardization, DOFNet
from tests.helpers import assert_finite, assert_gradients, configure_test_runtime


class TestDOFNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_test_runtime()

    def test_scratch_encoders_preserve_resnet18_structure(self) -> None:
        for channels in (3, 32):
            encoder = ResNet18Encoder(channels).eval()
            self.assertEqual(encoder.conv1.in_channels, channels)
            self.assertEqual(encoder.conv1.kernel_size, (3, 3))
            self.assertEqual(encoder.conv1.stride, (1, 1))
            self.assertEqual(sum(isinstance(m, BasicBlock) for m in encoder.modules()), 8)
            self.assertFalse(any(isinstance(m, torch.nn.MaxPool2d) for m in encoder.modules()))
            with torch.no_grad():
                self.assertEqual(encoder(torch.randn(1, channels, 128, 128)).shape, (1, 512))

    def test_shapes_all_intermediates_and_separate_features(self) -> None:
        model = DOFNet().eval()
        x = torch.randint(0, 256, (2, 3, 256, 256)).float()
        with torch.no_grad():
            result = model(x, return_features=True, return_intermediates=True)
            self.assertEqual(result["logits"].shape, (2, 2))
            self.assertEqual(result["low_features"].shape, (2, 512))
            self.assertEqual(result["high_features"].shape, (2, 512))
            self.assertEqual(result["fused_features"].shape, (2, 1024))
            inter = result["intermediates"]
            for key in ("ll", "lh", "hl", "hh", "low_mapped", "low_input"):
                self.assertEqual(inter[key].shape, (2, 3, 128, 128))
            self.assertEqual(inter["high_input"].shape, (2, 9, 128, 128))
            torch.testing.assert_close(model.encode_low(inter["ll"]), result["low_features"])
            torch.testing.assert_close(model.encode_high(inter["lh"], inter["hl"], inter["hh"]), result["high_features"])
            torch.testing.assert_close(result["fused_features"], torch.cat((result["low_features"], result["high_features"]), 1))
        assert_finite(self, result)

    def test_full_model_forward_backward_and_optimizer_step(self) -> None:
        model = DOFNet().train()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        for batch in (2, 3):
            with self.subTest(batch=batch):
                optimizer.zero_grad(set_to_none=True)
                x = torch.randint(0, 256, (batch, 3, 256, 256)).float().requires_grad_()
                result = model(x, return_intermediates=True)
                assert_finite(self, result)
                loss = F.cross_entropy(result["logits"], torch.arange(batch) % 2)
                loss.backward()
                assert_gradients(self, model)
                assert_finite(self, x.grad)
                self.assertGreater(x.grad.abs().max().item(), 0)
                before = model.wdrm.embedding.conv.weight.detach().clone()
                optimizer.step()
                self.assertFalse(torch.equal(model.wdrm.embedding.conv.weight, before))
                for incr in model.wdrm.incr.values():
                    self.assertEqual(incr.predictor.effective_weight[:, :, 1, 1].count_nonzero().item(), 0)

    def test_eval_batches_and_batchnorm_training_constraint(self) -> None:
        model = DOFNet().eval()
        with torch.no_grad():
            for batch in (1, 3):
                result = model(torch.rand(batch, 3, 256, 256) * 255)
                self.assertEqual(result.shape, (batch, 2))
                assert_finite(self, result)
        with self.assertRaisesRegex(ValueError, "B>=2"):
            model.train()(torch.rand(1, 3, 256, 256) * 255)

    def test_normalization_placement_and_checkpoint_roundtrip(self) -> None:
        config = load_config()
        config["normalization"].update(enabled=True,
            low_mean=[.1, .2, .3], low_std=[.5, .6, .7],
            high_mean=list(range(9)), high_std=[2.] * 9)
        model = DOFNet(config).eval()
        x = torch.rand(1, 3, 256, 256) * 255
        with torch.no_grad():
            output = model(x, return_intermediates=True)
            inter = output["intermediates"]
            expected_low = (model.pixel_mapping(inter["ll"] / 2) - model.low_normalization.mean) / (model.low_normalization.std + model.low_normalization.eps)
            expected_high = (torch.cat([inter[k] for k in ("lh", "hl", "hh")], 1) - model.high_normalization.mean) / (model.high_normalization.std + model.high_normalization.eps)
            torch.testing.assert_close(inter["low_input"], expected_low)
            torch.testing.assert_close(inter["high_input"], expected_high)
            torch.testing.assert_close(model.encode_low(inter["ll"]), output["low_features"])
            torch.testing.assert_close(model.encode_high(inter["lh"], inter["hl"], inter["hh"]), output["high_features"])
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = DOFNet().eval()
        restored.load_state_dict(torch.load(stream, weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(restored(x), output["logits"], rtol=0, atol=0)
        self.assertTrue(restored.low_normalization.enabled.item())

    def test_config_and_invalid_input_rejection(self) -> None:
        config = load_config()
        config["normalization"]["enabled"] = True
        with self.assertRaisesRegex(ValueError, "training-split"):
            DOFNet(config)
        config = load_config()
        changed = copy.deepcopy(config)
        changed["model"]["backbone"]["pretrained"] = True
        with self.assertRaisesRegex(ValueError, "fixed"):
            DOFNet(changed)
        model = DOFNet().eval()
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 3, 224, 224))
        with self.assertRaises(TypeError):
            model(torch.zeros(2, 3, 256, 256, dtype=torch.uint8))

    def test_random_seed_reproducible_initialization(self) -> None:
        torch.manual_seed(123)
        a = DOFNet()
        torch.manual_seed(123)
        b = DOFNet()
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)

    @staticmethod
    def normalized_config() -> dict:
        config = load_config()
        config["normalization"].update(enabled=True,
            low_mean=[.1, .2, .3], low_std=[.7, .8, .9],
            high_mean=list(range(9)), high_std=[64.] * 9)
        return config

    def test_preprocessing_and_wdrm_match_in_train_and_eval(self) -> None:
        model = DOFNet(self.normalized_config())
        statistics = {name: value.clone() for name, value in model.state_dict().items()
                      if "normalization." in name}
        x = torch.randint(0, 256, (2, 3, 256, 256)).float()
        with torch.no_grad():
            train = model.train()(x, return_intermediates=True)["intermediates"]
            eval_result = model.eval()(x, return_intermediates=True)["intermediates"]
        for key in train:
            if key == "wdrm":
                for name, value in train[key].items():
                    torch.testing.assert_close(value, eval_result[key][name], rtol=0, atol=0)
            else:
                torch.testing.assert_close(train[key], eval_result[key], rtol=0, atol=0)
        for name, value in statistics.items():
            torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
        # Encoder/head BN and head Dropout intentionally follow ordinary PyTorch
        # train/eval behavior; equal logits across those modes are not expected.
        self.assertTrue(any(int(m.num_batches_tracked) > 0 for m in model.modules()
                            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))))

    def test_eval_determinism_batch_independence_and_no_state_updates(self) -> None:
        model = DOFNet(self.normalized_config()).eval()
        x = torch.randint(0, 256, (2, 3, 256, 256)).float()
        buffers = {name: value.clone() for name, value in model.named_buffers()}
        with torch.no_grad():
            batched = model(x)
            repeated = model(x, return_features=True)["logits"]
            single = torch.cat([model(image.unsqueeze(0)) for image in x])
        torch.testing.assert_close(repeated, batched, rtol=0, atol=0)
        torch.testing.assert_close(single, batched, rtol=1e-5, atol=1e-6)
        for name, value in model.named_buffers():
            torch.testing.assert_close(value, buffers[name], rtol=0, atol=0)

    def test_return_flags_preserve_train_forward_backward(self) -> None:
        config = self.normalized_config()
        reference_model = DOFNet(config).train()
        debug_model = DOFNet(config).train()
        debug_model.load_state_dict(reference_model.state_dict())
        x = torch.randint(0, 256, (2, 3, 256, 256)).float()
        torch.manual_seed(2026)
        logits = reference_model(x)
        F.cross_entropy(logits, torch.tensor([0, 1])).backward()
        torch.manual_seed(2026)
        debug = debug_model(x, return_features=True, return_intermediates=True)
        F.cross_entropy(debug["logits"], torch.tensor([0, 1])).backward()
        torch.testing.assert_close(debug["logits"], logits, rtol=0, atol=0)
        for (name, parameter), (_, other) in zip(reference_model.named_parameters(), debug_model.named_parameters()):
            torch.testing.assert_close(parameter.grad, other.grad, rtol=0, atol=0, msg=name)

    def test_standardization_rejects_invalid_epsilon_and_enable_flags(self) -> None:
        for eps in (float("nan"), float("inf"), -1., 0., 1e-100):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                ChannelStandardization(3, [0.] * 3, [1.] * 3, True, eps)
        for enabled in (2, float("nan"), "false"):
            with self.subTest(enabled=enabled), self.assertRaisesRegex(ValueError, "boolean"):
                ChannelStandardization(3, [0.] * 3, [1.] * 3, enabled, 1e-6)
