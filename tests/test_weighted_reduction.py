import pytest
import torch

from torchlogix.layers import FixedPointWeightedReduction


def test_weighted_reduction_integer_codes_forward_and_gradients():
    layer = FixedPointWeightedReduction(4, 2, fractional_bits=[2, -1])
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.125, 0.375, -0.375, 40.0],
                                         [-300.0, 3.0, 1.0, -5.0]]))
        layer.bias.copy_(torch.tensor([32.375, -257.0]))
    weights, bias, bits = layer.integer_parameters()
    torch.testing.assert_close(weights, torch.tensor([[0, 2, -2, 127],
                                                       [-127, 2, 0, -2]]))
    torch.testing.assert_close(bias, torch.tensor([130, -128]))
    torch.testing.assert_close(bits, torch.tensor([2, -1]))
    assert weights.dtype == bias.dtype == bits.dtype == torch.int64

    x = torch.tensor([[0.0, 1.0, 1.0, 0.0]], requires_grad=True)
    expected = torch.ldexp((x.detach().long() @ weights.T + bias).float(), -bits)
    torch.testing.assert_close(layer(x), expected)
    torch.testing.assert_close(layer(x.bool()), expected)
    layer(x).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0
               for p in (x, layer.weight, layer.bias))

    restored = FixedPointWeightedReduction(4, 2, fractional_bits=[0, 0]).eval()
    restored.load_state_dict(layer.state_dict())
    torch.testing.assert_close(restored(x.bool()), expected)


def test_saturated_master_keeps_the_quantized_forward_value():
    layer = FixedPointWeightedReduction(2, 1, fractional_bits=[0])
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1e20, -1e20]]))
        layer.bias.zero_()
    x = torch.eye(2)
    expected = torch.tensor([[127.0], [-127.0]])
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    torch.testing.assert_close(layer.eval()(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("fractional_bits", [[1], [0, 1.5], [0, float("nan")], [0, 1024]])
def test_rejects_invalid_fractional_bits(fractional_bits):
    with pytest.raises(ValueError, match="fractional_bits"):
        FixedPointWeightedReduction(2, 2, fractional_bits=fractional_bits)


def test_bias_export_rejects_int64_overflow():
    layer = FixedPointWeightedReduction(1, 1, fractional_bits=[2])
    with torch.no_grad():
        layer.bias.fill_(2 ** 61)
    with pytest.raises(OverflowError, match="signed int64"):
        layer.integer_parameters()
