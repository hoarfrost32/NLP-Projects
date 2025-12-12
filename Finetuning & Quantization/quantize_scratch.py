import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn


def quantize_tensor(x, scale, zero_point, num_bits=8):
    """Quantizes a tensor."""
    q_min = -(2**(num_bits - 1))
    q_max = 2**(num_bits - 1) - 1
    x_quant = zero_point + x / scale
    x_quant = torch.clamp(x_quant.round(), q_min, q_max)
    return x_quant.to(torch.int8)

def dequantize_tensor(x_quant, scale, zero_point):
    """Dequantizes a tensor."""
    return scale * (x_quant.to(torch.float32) - zero_point)

def get_tensor_scale_and_zero_point(x, num_bits=8):
    """Computes scale and zero-point for symmetric per-tensor quantization."""
    q_min = -(2**(num_bits - 1))
    q_max = 2**(num_bits - 1) - 1
    scale = (x.abs().max()) / q_max
    zero_point = torch.tensor(0.0)
    return scale, zero_point

def get_channel_scale_and_zero_point(x, num_bits=8):
    """Computes scale and zero-point for symmetric per-channel quantization."""
    q_min = -(2**(num_bits - 1))
    q_max = 2**(num_bits - 1) - 1
    # Assuming weights are of shape (out_channels, in_channels, ...)
    # We want to quantize along the output channels dimension (dim=0)
    scale = x.abs().max(dim=1, keepdim=True)[0] / q_max
    zero_point = torch.zeros_like(scale)
    return scale, zero_point

class QuantizedLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, quantization_scheme='per_tensor'):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.quantization_scheme = quantization_scheme

        # We will store the quantized weights and the scale/zero-point
        self.register_buffer('weight_quant', torch.zeros((out_features, in_features), dtype=torch.int8))
        if bias:
            self.register_buffer('bias', torch.zeros(out_features))
        else:
            self.bias = None

        if self.quantization_scheme == 'per_tensor':
            self.register_buffer('weight_scale', torch.tensor(0.0))
            self.register_buffer('weight_zero_point', torch.tensor(0))
        elif self.quantization_scheme == 'per_channel':
            self.register_buffer('weight_scale', torch.zeros(out_features, 1))
            self.register_buffer('weight_zero_point', torch.zeros(out_features, 1))

    def forward(self, x):
        # Dequantize weights for the forward pass
        weight = dequantize_tensor(self.weight_quant, self.weight_scale, self.weight_zero_point)
        return nn.functional.linear(x, weight, self.bias)

    @classmethod
    def from_float(cls, float_module, quantization_scheme='per_tensor'):
        quant_module = cls(float_module.in_features, float_module.out_features, float_module.bias is not None, quantization_scheme)

        weight = float_module.weight.detach()

        if quantization_scheme == 'per_tensor':
            scale, zero_point = get_tensor_scale_and_zero_point(weight)
        elif quantization_scheme == 'per_channel':
            scale, zero_point = get_channel_scale_and_zero_point(weight)
        else:
            raise ValueError(f"Unknown quantization scheme: {quantization_scheme}")

        quant_module.weight_quant = quantize_tensor(weight, scale, zero_point)
        quant_module.weight_scale = scale
        quant_module.weight_zero_point = zero_point

        if float_module.bias is not None:
            quant_module.bias = float_module.bias.detach()

        return quant_module

def main():
    from transformers import AutoModelForSequenceClassification
    from src.replace_modules import replace_linear_with_quantized

    model_dir = "artifacts/baseline"
    print("Loading baseline model...")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    # Per-tensor quantization
    print("Applying per-tensor quantization...")
    model_per_tensor = AutoModelForSequenceClassification.from_pretrained(model_dir)
    replace_linear_with_quantized(model_per_tensor, quantization_scheme='per_tensor')
    model_per_tensor.save_pretrained("artifacts/quantized_scratch_per_tensor")
    print("Per-tensor quantized model saved.")

    # Per-channel quantization
    print("Applying per-channel quantization...")
    model_per_channel = AutoModelForSequenceClassification.from_pretrained(model_dir)
    replace_linear_with_quantized(model_per_channel, quantization_scheme='per_channel')
    model_per_channel.save_pretrained("artifacts/quantized_scratch_per_channel")
    print("Per-channel quantized model saved.")

if __name__ == "__main__":
    main()

