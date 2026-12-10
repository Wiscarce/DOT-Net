from typing import Any

import torch


def configure_test_runtime() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(42)


def assert_finite(test: Any, value: Any) -> None:
    if isinstance(value, torch.Tensor):
        test.assertTrue(torch.isfinite(value).all().item())
    elif isinstance(value, dict):
        for item in value.values():
            assert_finite(test, item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            assert_finite(test, item)


def assert_gradients(test: Any, module: torch.nn.Module) -> None:
    for name, parameter in module.named_parameters():
        if parameter.requires_grad:
            test.assertIsNotNone(parameter.grad, name)
            test.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
            # Each trainable tensor must have a nonzero learning signal. Individual
            # elements (ReLU/BN biases, masked centers) may correctly have zero grad.
            test.assertGreater(parameter.grad.abs().max().item(), 0, name)
