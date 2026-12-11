"""Signed fixed-point weighted readout for Boolean features."""

import math
from numbers import Integral

import torch
from torch.nn import functional as F


class FixedPointWeightedReduction(torch.nn.Module):
    """Train a float master copy while evaluating quantized signed coefficients.

    ``fractional_bits[j]`` sets the binary scale for output ``j``. Negative
    values are allowed. The bias uses the same scale as its output weights.
    Coefficient widths from 2 to 54 bits are supported.
    """

    def __init__(
        self, in_features, out_features, *, weight_bits=8, fractional_bits, device="cpu"
    ):
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be positive")
        if not isinstance(weight_bits, Integral) or not 2 <= weight_bits <= 54:
            raise ValueError("weight_bits must be an integer between 2 and 54")
        bits = torch.as_tensor(fractional_bits)
        if (bits.shape != (out_features,) or bits.is_complex() or bits.dtype == torch.bool
                or not torch.all(bits == bits.to(torch.int64))):
            raise ValueError("fractional_bits must contain one integer per output")
        if not torch.all((bits >= -1022) & (bits <= 1023)):
            raise ValueError("fractional_bits must give a finite, nonzero binary scale")
        self.in_features = in_features
        self.out_features = out_features
        self.weight_bits = weight_bits
        self.register_buffer("fractional_bits", bits.to(device=device, dtype=torch.int64, copy=True))
        self.weight = torch.nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=torch.float32)
        )
        self.bias = torch.nn.Parameter(
            torch.empty(out_features, device=device, dtype=torch.float32)
        )
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(in_features)
        torch.nn.init.uniform_(self.bias, -bound, bound)

    @torch.no_grad()
    def _quantized(self):
        # Float64 preserves the symmetric clamp endpoints and gives the bias
        # room to be rounded before checking its int64 export range.
        limit = (1 << (int(self.weight_bits) - 1)) - 1
        q_w = torch.ldexp(self.weight.double(), self.fractional_bits[:, None]).round()
        q_b = torch.ldexp(self.bias.double(), self.fractional_bits).round()
        return q_w.clamp(-limit, limit), q_b

    def integer_parameters(self):
        """Return signed integer weights, bias, and per-output fractional bits."""
        q_w, q_b = self._quantized()
        if not torch.isfinite(q_w).all() or not ((q_b >= -(2.0 ** 63)) & (q_b < 2.0 ** 63)).all():
            raise OverflowError("Quantized coefficients must fit in signed int64")
        return q_w.long(), q_b.long(), self.fractional_bits.clone()

    def forward(self, x):
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features")
        q_w, q_b = self._quantized()
        weight = torch.ldexp(q_w, -self.fractional_bits[:, None]).to(self.weight.dtype)
        bias = torch.ldexp(q_b, -self.fractional_bits).to(self.bias.dtype)
        if self.training:
            weight = weight + (self.weight - self.weight.detach())
            bias = bias + (self.bias - self.bias.detach())
        return F.linear(x.to(dtype=self.weight.dtype), weight, bias)
