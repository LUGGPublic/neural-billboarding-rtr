"""Emulates the precision of the cooperative vector MLP in MLP.glsl, so image metrics can be computed for the
precisions the renderer runs with, FP8 included, without the GPU.

Per layer the shader does coopVecMatMulAddNV with the input vector and the matrix both interpreted as
COOP_VECTOR_TYPE (FP16 or FP8), the bias as FP16, and an FP16 result vector. The input vector arrives as FP16
(float16_t), so an FP8 layer rounds its input twice, FP32 -> FP16 -> FP8, like the shader does. Accumulation is
done in FP32 here, which is what the tensor cores do before the result is written as FP16.
"""

import torch
import torch.nn as nn

# E4M3 has no infinities, and torch turns anything past the largest value into NaN. The matrix conversion on the
# GPU saturates instead, so values are clamped first.
E4M3_MAX = 448.0

FORMATS = ("fp16", "fp8e4m3")


def quantize(x, fmt):
    """Round x to the given format and return it as FP32."""
    x = x.to(torch.float16)
    if fmt == "fp8e4m3":
        x = x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return x.to(torch.float32)


class CoopVecLinear(nn.Module):
    """nn.Linear evaluated with the rounding of one coopVecMatMulAddNV call."""

    def __init__(self, linear, fmt):
        super().__init__()
        if fmt not in FORMATS:
            raise ValueError(f"Unknown format '{fmt}', expected one of {FORMATS}")
        self.fmt = fmt
        # Weights are converted once when the model is loaded, as vkConvertCooperativeVectorMatrixNV does
        self.register_buffer("weight", quantize(linear.weight.detach(), fmt))
        self.register_buffer("bias", quantize(linear.bias.detach(), "fp16"))

    def forward(self, x):
        y = quantize(x.to(torch.float32), self.fmt) @ self.weight.T + self.bias
        return y.to(torch.float16).to(torch.float32)


def emulate_coopvec(model, fmt):
    """Replace every nn.Linear in model.network with its cooperative vector counterpart, in place.

    The encoding is left in FP32, the shader reads it as FP32 too before it is written to the FP16 input vector,
    and that rounding happens in the first layer.
    """
    for name, module in model.network.named_children():
        if isinstance(module, nn.Linear):
            setattr(model.network, name, CoopVecLinear(module, fmt))
    return model
