"""Paper Eq. 4, applied continuously to fractional LL/2 intensities."""

import torch
from torch import Tensor, nn


class PixelMapping(nn.Module):
    """phi(v) = v - 256 * round(v/256, 2), round-half-to-even.

    Paper: https://arxiv.org/html/2512.17350 (fixed mapping subsection).
    The paper specifies NumPy rounding but not its dtype. We explicitly use
    float64 arithmetic, matching np.round(float64_values / 256, decimals=2),
    then cast to the input dtype (at least float32). Do not quantize LL/2 to
    integers, use an integer LUT, clamp negatives, or normalize by 255.
    Official author code was not located; this is paper-verified, not an
    assertion of bitwise equivalence to an unavailable official implementation.
    """

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 4 or values.shape[1] != 3:
            raise ValueError("PixelMapping expects [B,3,H,W]")
        if not values.is_floating_point():
            raise TypeError("PixelMapping expects floating point pixel intensities")
        output_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        v = values.double()
        # Explicit multiply/rint/divide matches NumPy's two-decimal algorithm.
        rounded = torch.round((v / 256.0) * 100.0) / 100.0
        return (v - 256.0 * rounded).to(output_dtype)
