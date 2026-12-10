"""Fixed, orthonormal, single-level Haar transform with project band ordering."""

from typing import NamedTuple

import torch
from torch import Tensor, nn


class WaveletBands(NamedTuple):
    ll: Tensor
    lh: Tensor
    hl: Tensor
    hh: Tensor


class HaarDWT(nn.Module):
    """NCHW -> (LL, LH, HL, HH), each half the spatial size.

    For [[a,b],[c,d]]: LH is left-minus-right; HL is top-minus-bottom.
    Signs and ordering follow Experiment Plan section 3.1, not a library alias.
    Even dimensions are required: no padding, cropping, or implicit extension.
    Half/bfloat16 inputs are promoted to float32 to protect forensic arithmetic.
    """

    def forward(self, x: Tensor) -> WaveletBands:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("HaarDWT expects [B,3,H,W] RGB input")
        if min(x.shape[0], x.shape[2], x.shape[3]) < 1:
            raise ValueError("Batch and spatial dimensions must be nonempty")
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("HaarDWT requires even H,W; boundary policy is no padding")
        if not x.is_floating_point():
            raise TypeError("Input must be floating point on the 0..255 pixel scale")
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
        c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
        return WaveletBands(
            (a + b + c + d) / 2,
            (a - b + c - d) / 2,
            (a + b - c - d) / 2,
            (a - b - c + d) / 2,
        )
